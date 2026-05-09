#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Orthogonal residual probe for the local tokenwise map experiment.

This is a standalone companion script for pythia_diag-Large.py:
- dynamically imports helpers from the user's pipeline file
- recollects X_l -> X_{l+1} pairs
- fits the same local diagonal PSD tokenwise map T(h_l)
- decomposes residual r = h_{l+1} - T(h_l) into:
    r_parallel  : component parallel to local tokenwise update u = T(h_l) - h_l
    r_perp      : component orthogonal to u
- evaluates output-facing KL for:
    T(h_l)
    T(h_l) + r_parallel
    T(h_l) + r_perp
    T(h_l) + r_parallel + r_perp = h_{l+1}
- saves per-sample arrays and summary stats to NPZ

Typical use:
python orthogonal_residual_probe.py \
  --pipeline ./pythia_diag-Large.py \
  --model EleutherAI/pythia-1b \
  --layer-from 3 \
  --text-source wikitext \
  --train-texts 2000 \
  --test-texts 500 \
  --seq-len 192 \
  --samples-per-text 8 \
  --batch-texts 2 \
  --anchors 2000 \
  --k-fit 128 \
  --m-interp 1 \
  --temp 0.01 \
  --device cuda \
  --dtype auto \
  --head-device cpu \
  --head-topk 20 \
  --head-temp 1.0 \
  --psd \
  --out ortho_probe_pythia1b_L3.npz
"""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
from types import ModuleType
from typing import Dict, Tuple

import numpy as np
import torch


def load_pipeline_module(path: str) -> ModuleType:
    path = str(Path(path).resolve())
    spec = importlib.util.spec_from_file_location("pipeline_mod", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import pipeline module from: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summarize(arr: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(arr, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p90": float(np.quantile(arr, 0.90)),
    }


def spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    # lightweight Spearman without scipy
    x = np.asarray(x)
    y = np.asarray(y)

    def rankdata(a):
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        n = len(a)
        i = 0
        while i < n:
            j = i + 1
            while j < n and a[order[j]] == a[order[i]]:
                j += 1
            r = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = r
            i = j
        return ranks

    rx = rankdata(x)
    ry = rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum())) + 1e-12
    return float((rx * ry).sum() / denom)


def project_parallel_perp(r: torch.Tensor, u: torch.Tensor, eps: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Decompose residual r into parallel/perpendicular parts w.r.t. vector u.
    Returns r_parallel, r_perp, cos(|r,u|).
    """
    r = r.float()
    u = u.float()
    un = torch.linalg.norm(u)
    rn = torch.linalg.norm(r)
    if float(un.item()) < eps:
        r_par = torch.zeros_like(r)
        r_perp = r.clone()
        return r_par, r_perp, float("nan")
    alpha = torch.dot(r, u) / (torch.dot(u, u) + eps)
    r_par = alpha * u
    r_perp = r - r_par
    cos = float(torch.dot(r, u) / ((rn * un) + eps))
    return r_par, r_perp, cos


@torch.no_grad()
def run_probe(args):
    P = load_pipeline_module(args.pipeline)

    # ----- setup -----
    P.set_seed(args.seed)
    device = P.resolve_device(args.device)
    model_dtype = P.resolve_dtype(args.dtype, device)
    head_device = torch.device(args.head_device)

    print(f"[info] pipeline={args.pipeline}")
    print(f"[info] model={args.model} seed={args.seed} layer_from={args.layer_from}")
    print(f"[info] device={device} model_dtype={P.dtype_name(model_dtype)} head_device={head_device}")

    tokenizer = P.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = P.AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    cfg = P.SampleConfig(
        seq_len=args.seq_len,
        token_samples_per_text=args.samples_per_text,
        include_last_token=(not args.no_last_token),
    )

    all_texts = P.load_real_texts(
        args.train_texts + args.test_texts,
        source=args.text_source,
        seed=args.seed,
    )
    train_texts = all_texts[:args.train_texts]
    test_texts = all_texts[args.train_texts:]

    # ----- collect -----
    print("[info] collecting train pairs ...")
    (X_tr, Y_tr, _, _, _), train_batch_texts = P.collect_with_backoff(
        model=model,
        tokenizer=tokenizer,
        texts=train_texts,
        cfg=cfg,
        device=device,
        layer_from=args.layer_from,
        batch_texts=args.batch_texts,
        collect_attn_proxy=False,
        collect_targets=False,
        collect_provenance=False,
    )
    print(f"[info] train pairs: N={X_tr.shape[0]} d={X_tr.shape[1]}")

    print("[info] collecting test pairs ...")
    (X_te, Y_te, _, T_te, _), test_batch_texts = P.collect_with_backoff(
        model=model,
        tokenizer=tokenizer,
        texts=test_texts,
        cfg=cfg,
        device=device,
        layer_from=args.layer_from,
        batch_texts=min(args.batch_texts, train_batch_texts),
        collect_attn_proxy=False,
        collect_targets=True,
        collect_provenance=False,
    )
    print(f"[info] test pairs: N={X_te.shape[0]} d={X_te.shape[1]}")

    # ----- fit same local tokenwise map -----
    print("[info] building diagonal anchors ...")
    X_anchor, A_anchor = P.build_anchor_dictionary_diag(
        X_tr=X_tr,
        Y_tr=Y_tr,
        n_anchors=args.anchors,
        k_fit=args.k_fit,
        use_sklearn=args.use_sklearn,
        psd=args.psd,
    )

    n, d = X_te.shape
    Yhat_T = torch.empty((n, d), dtype=X_te.dtype)
    Yhat_T_rpar = torch.empty((n, d), dtype=X_te.dtype)
    Yhat_T_rperp = torch.empty((n, d), dtype=X_te.dtype)
    Yhat_true = Y_te.clone()

    relerr_T = np.zeros(n, dtype=np.float32)
    relerr_T_rpar = np.zeros(n, dtype=np.float32)
    relerr_T_rperp = np.zeros(n, dtype=np.float32)
    relerr_true = np.zeros(n, dtype=np.float32)

    residual_norm = np.zeros(n, dtype=np.float32)
    rpar_norm = np.zeros(n, dtype=np.float32)
    rperp_norm = np.zeros(n, dtype=np.float32)
    update_norm = np.zeros(n, dtype=np.float32)
    cos_ru = np.zeros(n, dtype=np.float32)
    nn_anchor_idx = np.zeros(n, dtype=np.int64)

    print("[info] constructing orthogonal residual variants ...")
    for i in range(n):
        x = X_te[i]
        y = Y_te[i]

        a_hat, nn_idx = P.interpolate_a(
            x=x,
            X_anchor=X_anchor,
            A_anchor=A_anchor,
            m=args.m_interp,
            temperature=args.temp,
            use_sklearn=args.use_sklearn,
        )
        nn_anchor_idx[i] = int(nn_idx)

        t = a_hat * x               # T(h_l)
        u = t - x                   # tokenwise update direction
        r = y - t                   # residual relative to T(h_l)

        r_par, r_perp, cos = project_parallel_perp(r, u)

        yh_T = t
        yh_T_rpar = t + r_par
        yh_T_rperp = t + r_perp

        Yhat_T[i] = yh_T
        Yhat_T_rpar[i] = yh_T_rpar
        Yhat_T_rperp[i] = yh_T_rperp

        relerr_T[i] = P.relerr_metric1(y, yh_T)
        relerr_T_rpar[i] = P.relerr_metric1(y, yh_T_rpar)
        relerr_T_rperp[i] = P.relerr_metric1(y, yh_T_rperp)
        relerr_true[i] = P.relerr_metric1(y, y)

        residual_norm[i] = float(torch.linalg.norm(r).item())
        rpar_norm[i] = float(torch.linalg.norm(r_par).item())
        rperp_norm[i] = float(torch.linalg.norm(r_perp).item())
        update_norm[i] = float(torch.linalg.norm(u).item())
        cos_ru[i] = np.float32(cos)

    # ----- head / output-facing metrics -----
    print("[info] evaluating output-facing head metrics ...")
    met_T = P.head_metrics_topk(
        model=model, y=Y_te, yhat=Yhat_T,
        targets=T_te, topk=args.head_topk, temp=args.head_temp,
        batch=args.head_batch, device=head_device,
    )
    met_T_rpar = P.head_metrics_topk(
        model=model, y=Y_te, yhat=Yhat_T_rpar,
        targets=T_te, topk=args.head_topk, temp=args.head_temp,
        batch=args.head_batch, device=head_device,
    )
    met_T_rperp = P.head_metrics_topk(
        model=model, y=Y_te, yhat=Yhat_T_rperp,
        targets=T_te, topk=args.head_topk, temp=args.head_temp,
        batch=args.head_batch, device=head_device,
    )
    met_true = P.head_metrics_topk(
        model=model, y=Y_te, yhat=Yhat_true,
        targets=T_te, topk=args.head_topk, temp=args.head_temp,
        batch=args.head_batch, device=head_device,
    )

    # ----- deltas relative to T(h_l) -----
    kl_T = met_T["KL_TOPK"]
    kl_T_rpar = met_T_rpar["KL_TOPK"]
    kl_T_rperp = met_T_rperp["KL_TOPK"]
    kl_true = met_true["KL_TOPK"]

    dkl_rpar = kl_T - kl_T_rpar
    dkl_rperp = kl_T - kl_T_rperp

    print()
    print("=== Orthogonal Residual Probe Summary ===")
    print(f"T(h_l)               KL={summarize(kl_T)['mean']:.4f}±{summarize(kl_T)['std']:.4f}  RelErr={summarize(relerr_T)['mean']:.4f}")
    print(f"T(h_l)+r_parallel    KL={summarize(kl_T_rpar)['mean']:.4f}±{summarize(kl_T_rpar)['std']:.4f}  RelErr={summarize(relerr_T_rpar)['mean']:.4f}")
    print(f"T(h_l)+r_perp        KL={summarize(kl_T_rperp)['mean']:.4f}±{summarize(kl_T_rperp)['std']:.4f}  RelErr={summarize(relerr_T_rperp)['mean']:.4f}")
    print(f"h_(l+1)              KL={summarize(kl_true)['mean']:.4f}±{summarize(kl_true)['std']:.4f}  RelErr={summarize(relerr_true)['mean']:.4f}")
    print()
    print(f"[info] mean KL improvement from +r_parallel : {float(np.mean(dkl_rpar)):.4f}")
    print(f"[info] mean KL improvement from +r_perp     : {float(np.mean(dkl_rperp)):.4f}")
    print(f"[info] Spearman(residual_norm, KL_T)         : {spearman_np(residual_norm, kl_T):.4f}")
    print(f"[info] Spearman(rperp_norm, dKL_perp)        : {spearman_np(rperp_norm, dkl_rperp):.4f}")
    print(f"[info] Spearman(rpar_norm, dKL_par)          : {spearman_np(rpar_norm, dkl_rpar):.4f}")

    # ----- save -----
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": args.model,
        "seed": args.seed,
        "layer_from": args.layer_from,
        "layer_to": args.layer_from + 1,
        "text_source": args.text_source,
        "train_texts": args.train_texts,
        "test_texts": args.test_texts,
        "seq_len": args.seq_len,
        "samples_per_text": args.samples_per_text,
        "batch_texts": min(train_batch_texts, test_batch_texts),
        "anchors": args.anchors,
        "k_fit": args.k_fit,
        "m_interp": args.m_interp,
        "temperature": args.temp,
        "psd": args.psd,
        "head_topk": args.head_topk,
        "head_temp": args.head_temp,

        "RELERR__T": relerr_T,
        "RELERR__T_PLUS_RPAR": relerr_T_rpar,
        "RELERR__T_PLUS_RPERP": relerr_T_rperp,
        "RELERR__TRUE": relerr_true,

        "KL_TOPK__T": kl_T,
        "KL_TOPK__T_PLUS_RPAR": kl_T_rpar,
        "KL_TOPK__T_PLUS_RPERP": kl_T_rperp,
        "KL_TOPK__TRUE": kl_true,

        "TOP1__T": met_T["TOP1_AGREE"],
        "TOP1__T_PLUS_RPAR": met_T_rpar["TOP1_AGREE"],
        "TOP1__T_PLUS_RPERP": met_T_rperp["TOP1_AGREE"],
        "TOP1__TRUE": met_true["TOP1_AGREE"],

        "JACCARD__T": met_T["TOPK_JACCARD"],
        "JACCARD__T_PLUS_RPAR": met_T_rpar["TOPK_JACCARD"],
        "JACCARD__T_PLUS_RPERP": met_T_rperp["TOPK_JACCARD"],
        "JACCARD__TRUE": met_true["TOPK_JACCARD"],

        "DELTA_CE__T": met_T.get("DELTA_CE", np.zeros_like(kl_T)),
        "DELTA_CE__T_PLUS_RPAR": met_T_rpar.get("DELTA_CE", np.zeros_like(kl_T)),
        "DELTA_CE__T_PLUS_RPERP": met_T_rperp.get("DELTA_CE", np.zeros_like(kl_T)),
        "DELTA_CE__TRUE": met_true.get("DELTA_CE", np.zeros_like(kl_T)),

        "RESIDUAL_NORM": residual_norm,
        "RPAR_NORM": rpar_norm,
        "RPERP_NORM": rperp_norm,
        "UPDATE_NORM": update_norm,
        "COS_R_U": cos_ru,
        "NN_ANCHOR_IDX": nn_anchor_idx,
    }

    np.savez(out, **payload)
    print(f"[info] saved npz -> {out.resolve()}")

    summary = {
        "KL_TOPK__T": summarize(kl_T),
        "KL_TOPK__T_PLUS_RPAR": summarize(kl_T_rpar),
        "KL_TOPK__T_PLUS_RPERP": summarize(kl_T_rperp),
        "KL_TOPK__TRUE": summarize(kl_true),
        "RELERR__T": summarize(relerr_T),
        "RELERR__T_PLUS_RPAR": summarize(relerr_T_rpar),
        "RELERR__T_PLUS_RPERP": summarize(relerr_T_rperp),
        "RELERR__TRUE": summarize(relerr_true),
        "mean_dKL_parallel": float(np.mean(dkl_rpar)),
        "mean_dKL_perp": float(np.mean(dkl_rperp)),
        "spearman_residualnorm_vs_klT": spearman_np(residual_norm, kl_T),
        "spearman_rperpnorm_vs_dklperp": spearman_np(rperp_norm, dkl_rperp),
        "spearman_rparnorm_vs_dklpar": spearman_np(rpar_norm, dkl_rpar),
    }
    with open(out.with_suffix(".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[info] saved summary -> {out.with_suffix('.summary.json').resolve()}")


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", type=str, default="pythia_diag-Large.py")
    ap.add_argument("--model", type=str, default="EleutherAI/pythia-70m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer-from", type=int, default=5)

    ap.add_argument("--train-texts", type=int, default=2000)
    ap.add_argument("--test-texts", type=int, default=500)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--samples-per-text", type=int, default=12)
    ap.add_argument("--no-last-token", action="store_true")
    ap.add_argument("--batch-texts", type=int, default=4)

    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--dtype", type=str, default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    ap.add_argument("--head-device", type=str, default="cpu", choices=["cpu", "cuda"])

    ap.add_argument("--anchors", type=int, default=2000)
    ap.add_argument("--k-fit", type=int, default=128)
    ap.add_argument("--psd", action="store_true")

    ap.add_argument("--m-interp", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.01)
    ap.add_argument("--use-sklearn", action="store_true")

    ap.add_argument("--head-topk", type=int, default=20)
    ap.add_argument("--head-temp", type=float, default=1.0)
    ap.add_argument("--head-batch", type=int, default=64)

    ap.add_argument(
        "--text-source",
        type=str,
        default="wikitext",
        choices=["wikitext", "tinystories", "openwebtext", "fineweb-edu", "c4"],
    )

    ap.add_argument("--out", type=str, default="orthogonal_residual_probe.npz")
    return ap


if __name__ == "__main__":
    args = build_argparser().parse_args()
    run_probe(args)

