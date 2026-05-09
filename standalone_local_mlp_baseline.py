#!/usr/bin/env python3
"""
standalone_local_mlp_baseline.py

Completely standalone experiment script for:
  - collecting layer-pair data from a HuggingFace causal LM
  - fitting local linear baselines
  - selecting representative anchors
  - training local nonlinear tokenwise MLPs
  - comparing RelErr and KL under intervention

Example usage
-------------
python standalone_local_mlp_baseline.py \
  --model-name EleutherAI/pythia-70m \
  --layer-idx 5 \
  --num-train-texts 400 \
  --num-test-texts 100 \
  --seq-len 192 \
  --tokens-per-text 8 \
  --neighbors-k 64 \
  --num-anchors 50 \
  --hidden-dim 16 \
  --outdir runs/pythia70m_L5_localmlp

Notes
-----
- This script targets GPT-like HuggingFace causal LMs (GPT2 / Pythia / GPT-NeoX style).
- Dataset default: wikitext-103-v1 validation split.
- For speed, start with small num-train-texts / num-test-texts.
- The script computes:
    * local linear least-squares baseline
    * local MLP baseline per selected anchor
    * RelErr at anchor center
    * KL under intervention at anchor center
- Local linear baseline here is unconstrained linear least-squares with optional rank truncation.
  Set --linear-rank 64 for low-rank baseline, or omit for full-rank.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple
from typing import Iterable
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.stats import spearmanr


# ============================================================
# Repro / utils
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def rel_l2_error_np(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    num = np.linalg.norm(pred - target)
    den = max(np.linalg.norm(target), eps)
    return float(num / den)


def rel_l2_error_torch(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    num = torch.norm(pred - target, dim=-1)
    den = torch.norm(target, dim=-1).clamp_min(eps)
    return num / den


def cosine_topk_neighbors(X: np.ndarray, k: int, exclude_self: bool = True) -> np.ndarray:
    """
    Return shape (N, k) neighbor indices using cosine similarity.
    If exclude_self=True, self is removed from the neighbor set.
    """
    Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    sim = Xn @ Xn.T

    if exclude_self:
        np.fill_diagonal(sim, -np.inf)

    idx = np.argpartition(-sim, kth=min(k - 1, sim.shape[1] - 1), axis=1)[:, :k]

    row_sorted = []
    for i in range(sim.shape[0]):
        sub = idx[i]
        sub = sub[np.argsort(-sim[i, sub])]
        row_sorted.append(sub)

    return np.stack(row_sorted, axis=0)

def kl_divergence_from_logits(
    logits_ref: torch.Tensor,
    logits_new: torch.Tensor,
    topk: Optional[int] = 50,
) -> torch.Tensor:
    """
    logits_ref/logits_new: (..., vocab)
    Returns average KL over leading dims.
    """
    if topk is not None:
        _, top_idx = torch.topk(logits_ref, k=topk, dim=-1)
        logits_ref = torch.gather(logits_ref, -1, top_idx)
        logits_new = torch.gather(logits_new, -1, top_idx)

    logp_ref = F.log_softmax(logits_ref, dim=-1)
    logp_new = F.log_softmax(logits_new, dim=-1)
    p_ref = logp_ref.exp()
    kl = (p_ref * (logp_ref - logp_new)).sum(dim=-1)
    return kl.mean()

def safe_cosine_np(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def vector_angle_deg_np(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    c = safe_cosine_np(a, b, eps=eps)
    if np.isnan(c):
        return float("nan")
    c = float(np.clip(c, -1.0, 1.0))
    return float(np.degrees(np.arccos(abs(c))))  # signless angle


def top_left_singular_vectors(A: np.ndarray, m: int) -> np.ndarray:
    """
    Return top-m left singular vectors of A as columns, shape (d, m).
    """
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    m = min(m, U.shape[1])
    return U[:, :m]


def subspace_projection_fraction(v: np.ndarray, U: np.ndarray, eps: float = 1e-12) -> float:
    """
    Fraction of ||v||^2 captured by projection onto column space of U.
    U shape: (d, m), assumed orthonormal columns from SVD.
    """
    nv2 = float(np.dot(v, v))
    if nv2 < eps:
        return float("nan")
    proj = U.T @ v
    proj2 = float(np.dot(proj, proj))
    return float(proj2 / nv2)

# ============================================================
# HF block access
# ============================================================

def get_transformer_blocks(model):
    """
    Extend if needed for your architecture.
    """
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h  # GPT2-style
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers  # Pythia / GPT-NeoX style
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers  # LLaMA-like
    raise ValueError("Unsupported architecture in get_transformer_blocks().")


# ============================================================
# Data containers
# ============================================================

@dataclass
class PairRecord:
    x: np.ndarray            # h_l token vector
    y: np.ndarray            # h_{l+1} token vector
    sample_idx: int
    token_pos: int
    layer_idx: int


@dataclass
class TrainConfig:
    hidden_dim: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 50
    patience: int = 20
    val_fraction: float = 0.2
    use_skip: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0


@dataclass
class AnchorResult:
    anchor_idx: int
    regime: str
    train_size: int
    val_size: int
    relerr_linear_anchor: float
    relerr_mlp_anchor: float
    kl_linear_anchor: float
    kl_mlp_anchor: float
    relerr_val_linear_mean: float
    relerr_val_mlp_mean: float
    resid_cos_lin_mlp: float
    resid_abs_cos_lin_mlp: float
    resid_angle_lin_mlp_deg: float
    resid_norm_ratio_mlp_over_lin: float

# ============================================================
# Data collection
# ============================================================

def prepare_texts(
    dataset_name: str,
    dataset_config: str,
    split: str,
    n_texts: int,
) -> List[str]:
    ds = load_dataset(dataset_name, dataset_config, split=split)

    texts = []
    for ex in ds:
        txt = ex["text"]
        if txt is not None and txt.strip():
            texts.append(txt)
        if len(texts) >= n_texts:
            break
    return texts

def tokenize_texts(
    tokenizer,
    texts: List[str],
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns input_ids_all, attention_mask_all as numpy arrays of shape (B, T).
    """
    enc = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=seq_len,
        return_tensors="np",
    )
    input_ids_all = enc["input_ids"]
    attention_mask_all = enc["attention_mask"]
    return input_ids_all, attention_mask_all


def collect_layer_pairs(
    model,
    input_ids_all: np.ndarray,
    attention_mask_all: np.ndarray,
    layer_idx: int,
    tokens_per_text: int,
    device: str,
    seed: int,
) -> List[PairRecord]:
    """
    Collect token-level pairs (h_l, h_{l+1}) from consecutive layers.
    """
    rng = np.random.default_rng(seed)
    records: List[PairRecord] = []

    model.eval()
    for sample_idx in range(len(input_ids_all)):
        input_ids = torch.tensor(input_ids_all[sample_idx:sample_idx+1], dtype=torch.long, device=device)
        attention_mask = torch.tensor(attention_mask_all[sample_idx:sample_idx+1], dtype=torch.long, device=device)

        with torch.no_grad():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            # hidden_states[0] = embedding output
            h_l = out.hidden_states[layer_idx][0].detach().cpu().numpy()       # (T, d)
            h_next = out.hidden_states[layer_idx + 1][0].detach().cpu().numpy()  # (T, d)

        valid_pos = np.where(attention_mask_all[sample_idx] > 0)[0]
        if len(valid_pos) == 0:
            continue

        if len(valid_pos) <= tokens_per_text:
            chosen = valid_pos
        else:
            chosen = rng.choice(valid_pos, size=tokens_per_text, replace=False)

        for t in chosen:
            records.append(
                PairRecord(
                    x=h_l[t].astype(np.float32),
                    y=h_next[t].astype(np.float32),
                    sample_idx=sample_idx,
                    token_pos=int(t),
                    layer_idx=layer_idx,
                )
            )

    return records


# ============================================================
# Local linear baseline
# ============================================================

def fit_local_linear_map(
    X_local: np.ndarray,  # (k, d)
    Y_local: np.ndarray,  # (k, d)
    rank: Optional[int] = None,
) -> np.ndarray:
    """
    Fit A in Y ~= X A^T (we return matrix A such that y_hat = x @ A^T).
    Uses least squares, optionally rank-truncated.
    """
    # Solve X B = Y, where B is (d, d), then y_hat = x @ B
    B, *_ = np.linalg.lstsq(X_local, Y_local, rcond=None)  # B shape (d, d)

    if rank is not None and rank < min(B.shape):
        U, S, Vt = np.linalg.svd(B, full_matrices=False)
        S[rank:] = 0.0
        B = (U * S) @ Vt

    A = B.T
    return A


def apply_linear_map(x: np.ndarray, A: np.ndarray) -> np.ndarray:
    return x @ A.T


def compute_linear_baseline(
    X_all: np.ndarray,
    Y_all: np.ndarray,
    neighbor_idx_all: np.ndarray,
    rank: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    Returns:
      relerr_linear_all: (N,)
      yhat_linear_all:   (N, d)
      linear_maps_all:   list of A_i, each (d, d)
    """
    N = X_all.shape[0]
    relerr_linear_all = np.zeros(N, dtype=np.float32)
    yhat_linear_all = np.zeros_like(Y_all, dtype=np.float32)
    linear_maps_all: List[np.ndarray] = []

    for i in range(N):
        idx = neighbor_idx_all[i]
        X_local = X_all[idx]
        Y_local = Y_all[idx]
        A = fit_local_linear_map(X_local, Y_local, rank=rank)
        yhat = apply_linear_map(X_all[i], A)
        relerr = rel_l2_error_np(yhat, Y_all[i])

        yhat_linear_all[i] = yhat
        relerr_linear_all[i] = relerr
        linear_maps_all.append(A)

        if (i + 1) % 500 == 0:
            print(f"[linear baseline] done {i+1}/{N}")

    return relerr_linear_all, yhat_linear_all, linear_maps_all


# ============================================================
# Linear KL intervention
# ============================================================

def evaluate_linear_kl_for_anchor(
    model,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    layer_idx: int,
    token_pos: int,
    yhat_token: torch.Tensor,  # (1, d)
    device: str,
    topk: Optional[int] = 50,
) -> float:
    model.eval()
    input_ids = input_ids.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    blocks = get_transformer_blocks(model)

    with torch.no_grad():
        out_ref = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )
        logits_ref = out_ref.logits

    def hook_fn(module, inp, output):
        if isinstance(output, tuple):
            hidden = output[0]
            rest = output[1:]
        else:
            hidden = output
            rest = None

        hidden_mod = hidden.clone()
        hidden_mod[:, token_pos, :] = yhat_token

        if rest is None:
            return hidden_mod
        return (hidden_mod,) + rest

    handle = blocks[layer_idx].register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            out_new = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
            )
            logits_new = out_new.logits
    finally:
        handle.remove()

    return float(kl_divergence_from_logits(logits_ref, logits_new, topk=topk).item())


# ============================================================
# Anchor selection
# ============================================================

def stratified_anchor_selection(
    relerr_linear_all: np.ndarray,
    num_anchors: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(relerr_linear_all)
    order = np.argsort(relerr_linear_all)

    low_end = n // 3
    mid_end = 2 * n // 3

    low_pool = order[:low_end]
    mid_pool = order[low_end:mid_end]
    high_pool = order[mid_end:]

    n_low = math.ceil(num_anchors / 3)
    n_mid = num_anchors // 3
    n_high = num_anchors - n_low - n_mid

    low_sel = rng.choice(low_pool, size=min(n_low, len(low_pool)), replace=False)
    mid_sel = rng.choice(mid_pool, size=min(n_mid, len(mid_pool)), replace=False)
    high_sel = rng.choice(high_pool, size=min(n_high, len(high_pool)), replace=False)

    anchors = np.concatenate([low_sel, mid_sel, high_sel])
    rng.shuffle(anchors)
    return anchors


def classify_regime(anchor_idx: int, relerr_linear_all: np.ndarray) -> str:
    val = relerr_linear_all[anchor_idx]
    p33 = np.quantile(relerr_linear_all, 1 / 3)
    p66 = np.quantile(relerr_linear_all, 2 / 3)
    if val <= p33:
        return "low"
    if val <= p66:
        return "mid"
    return "high"


def split_local_indices(indices: np.ndarray, val_fraction: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.array(indices, copy=True)
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * val_fraction))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    if len(train_idx) == 0:
        train_idx = val_idx[:1]
        val_idx = val_idx[1:]
    return train_idx, val_idx


# ============================================================
# Local MLP
# ============================================================

class LocalMLP(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int = 16, use_skip: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.use_skip = use_skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc2(F.gelu(self.fc1(x)))
        if self.use_skip:
            out = x + out
        return out

def train_local_mlp_for_anchor(
    anchor_idx: int,
    X_all: np.ndarray,
    Y_all: np.ndarray,
    yhat_linear_all: np.ndarray,
    neighbor_idx_all: np.ndarray,
    relerr_linear_all: np.ndarray,
    kl_linear_all: np.ndarray,
    records: List[PairRecord],
    input_ids_all: np.ndarray,
    attention_mask_all: np.ndarray,
    model,
    cfg: TrainConfig,
    topk_kl: Optional[int] = 50,
) -> Tuple[nn.Module, AnchorResult]:
    device = cfg.device
    d_model = X_all.shape[1]

    local_idx = neighbor_idx_all[anchor_idx]
    train_idx, val_idx = split_local_indices(local_idx, cfg.val_fraction, cfg.seed + int(anchor_idx))

    x_train = torch.tensor(X_all[train_idx], dtype=torch.float32, device=device)
    y_train = torch.tensor(Y_all[train_idx], dtype=torch.float32, device=device)
    x_val = torch.tensor(X_all[val_idx], dtype=torch.float32, device=device)
    y_val = torch.tensor(Y_all[val_idx], dtype=torch.float32, device=device)

    mlp = LocalMLP(d_model=d_model, hidden_dim=cfg.hidden_dim, use_skip=cfg.use_skip).to(device)
    opt = torch.optim.Adam(mlp.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_state = None
    best_val = float("inf")
    bad_epochs = 0

    for _ in range(cfg.max_epochs):
        mlp.train()
        pred = mlp(x_train)
        loss = F.mse_loss(pred, y_train)

        opt.zero_grad()
        loss.backward()
        opt.step()

        mlp.eval()
        with torch.no_grad():
            val_pred = mlp(x_val)
            val_loss = F.mse_loss(val_pred, y_val).item()

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= cfg.patience:
            break

    if best_state is not None:
        mlp.load_state_dict(best_state)

    # Anchor-center RelErr
        # Anchor-center RelErr
    mlp.eval()
    with torch.no_grad():
        x_anchor = torch.tensor(X_all[anchor_idx:anchor_idx+1], dtype=torch.float32, device=device)
        y_anchor = torch.tensor(Y_all[anchor_idx:anchor_idx+1], dtype=torch.float32, device=device)
        yhat_anchor = mlp(x_anchor)

        relerr_mlp_anchor = float(rel_l2_error_torch(yhat_anchor, y_anchor).item())
        relerr_val_mlp_mean = float(rel_l2_error_torch(mlp(x_val), y_val).mean().item())

    # Residual comparison: linear vs MLP at the same anchor
    y_true_np = Y_all[anchor_idx]
    yhat_mlp_np = yhat_anchor.detach().cpu().numpy()[0]

    # yhat_linear_all is not currently passed into this function.
    # Add yhat_linear_all as an argument, then use:
    yhat_lin_np = yhat_linear_all[anchor_idx]

    r_lin = y_true_np - yhat_lin_np
    r_mlp = y_true_np - yhat_mlp_np

    resid_cos = safe_cosine_np(r_lin, r_mlp)
    resid_abs_cos = abs(resid_cos) if np.isfinite(resid_cos) else float("nan")
    resid_angle = vector_angle_deg_np(r_lin, r_mlp)

    norm_lin = np.linalg.norm(r_lin)
    norm_mlp = np.linalg.norm(r_mlp)
    resid_norm_ratio = float(norm_mlp / max(norm_lin, 1e-12))

    relerr_val_linear_mean = float(np.mean(relerr_linear_all[val_idx]))

    # KL intervention at anchor center
    rec = records[anchor_idx]
    input_ids = torch.tensor(input_ids_all[rec.sample_idx:rec.sample_idx+1], dtype=torch.long)
    attention_mask = torch.tensor(attention_mask_all[rec.sample_idx:rec.sample_idx+1], dtype=torch.long)

    model.eval()
    blocks = get_transformer_blocks(model)

    with torch.no_grad():
        out_ref = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            output_hidden_states=True,
        )
        logits_ref = out_ref.logits
        h_in = out_ref.hidden_states[rec.layer_idx]
        x_token = h_in[:, rec.token_pos, :]
        yhat_token = mlp(x_token)

    def hook_fn(module, inp, output):
        if isinstance(output, tuple):
            hidden = output[0]
            rest = output[1:]
        else:
            hidden = output
            rest = None

        hidden_mod = hidden.clone()
        hidden_mod[:, rec.token_pos, :] = yhat_token

        if rest is None:
            return hidden_mod
        return (hidden_mod,) + rest

    handle = blocks[rec.layer_idx].register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            out_new = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                output_hidden_states=False,
            )
            logits_new = out_new.logits
    finally:
        handle.remove()

    kl_mlp_anchor = float(kl_divergence_from_logits(logits_ref, logits_new, topk=topk_kl).item())

    result = AnchorResult(
        anchor_idx=int(anchor_idx),
        regime=classify_regime(anchor_idx, relerr_linear_all),
        train_size=len(train_idx),
        val_size=len(val_idx),
        relerr_linear_anchor=float(relerr_linear_all[anchor_idx]),
        relerr_mlp_anchor=relerr_mlp_anchor,
        kl_linear_anchor=float(kl_linear_all[anchor_idx]),
        kl_mlp_anchor=kl_mlp_anchor,
        relerr_val_linear_mean=relerr_val_linear_mean,
        relerr_val_mlp_mean=relerr_val_mlp_mean,
        resid_cos_lin_mlp=resid_cos,
        resid_abs_cos_lin_mlp=resid_abs_cos,
        resid_angle_lin_mlp_deg=resid_angle,
        resid_norm_ratio_mlp_over_lin=resid_norm_ratio,
    )
    return mlp, result

def compute_tangential_suppression_metrics(
    X_all: np.ndarray,
    Y_all: np.ndarray,
    yhat_linear_all: np.ndarray,
    linear_maps_all: Optional[List[np.ndarray]] = None,
    subspace_dims: Iterable[int] = (1, 4, 8),
) -> Dict[str, object]:
    """
    Compare:
      - full update      Δ = y - x
      - tokenwise update Δ_tok = yhat - x
      - residual         r = y - yhat

    Main outputs:
      - absolute-cosine / angle distributions between residual and tokenwise update
      - absolute-cosine / angle distributions between full update and tokenwise update
      - signed cosine distributions as auxiliary diagnostics
      - optional top-m tokenwise subspace projection fractions using left singular vectors of A_i
    """
    N = X_all.shape[0]

    residuals = Y_all - yhat_linear_all
    full_updates = Y_all - X_all
    tok_updates = yhat_linear_all - X_all

    signed_cos_resid_tok = np.full(N, np.nan, dtype=np.float32)
    signed_cos_full_tok = np.full(N, np.nan, dtype=np.float32)
    abs_cos_resid_tok = np.full(N, np.nan, dtype=np.float32)
    abs_cos_full_tok = np.full(N, np.nan, dtype=np.float32)
    ang_resid_tok_deg = np.full(N, np.nan, dtype=np.float32)
    ang_full_tok_deg = np.full(N, np.nan, dtype=np.float32)

    for i in range(N):
        r = residuals[i]
        dfull = full_updates[i]
        dtok = tok_updates[i]

        c_resid = safe_cosine_np(r, dtok)
        c_full = safe_cosine_np(dfull, dtok)

        signed_cos_resid_tok[i] = c_resid
        signed_cos_full_tok[i] = c_full
        abs_cos_resid_tok[i] = abs(c_resid) if np.isfinite(c_resid) else np.nan
        abs_cos_full_tok[i] = abs(c_full) if np.isfinite(c_full) else np.nan

        ang_resid_tok_deg[i] = vector_angle_deg_np(r, dtok)
        ang_full_tok_deg[i] = vector_angle_deg_np(dfull, dtok)

    def finite_stats(arr: np.ndarray) -> Dict[str, float]:
        good = arr[np.isfinite(arr)]
        if len(good) == 0:
            return {
                "mean": float("nan"),
                "median": float("nan"),
                "p10": float("nan"),
                "p90": float("nan"),
            }
        return {
            "mean": float(np.mean(good)),
            "median": float(np.median(good)),
            "p10": float(np.quantile(good, 0.10)),
            "p90": float(np.quantile(good, 0.90)),
        }

    out: Dict[str, object] = {
        "summary": {
            # Main alignment metrics
            "abs_cos_resid_tok": finite_stats(abs_cos_resid_tok),
            "abs_cos_full_tok": finite_stats(abs_cos_full_tok),
            "angle_resid_tok_deg": finite_stats(ang_resid_tok_deg),
            "angle_full_tok_deg": finite_stats(ang_full_tok_deg),

            # Auxiliary signed diagnostics
            "signed_cos_resid_tok": finite_stats(signed_cos_resid_tok),
            "signed_cos_full_tok": finite_stats(signed_cos_full_tok),

            # Useful threshold / gap summaries
            "frac_angle_resid_gt_60deg": float(np.nanmean(ang_resid_tok_deg > 60.0)),
            "frac_angle_full_gt_60deg": float(np.nanmean(ang_full_tok_deg > 60.0)),
            "abs_cos_gap_full_minus_resid_mean": float(
                np.nanmean(abs_cos_full_tok - abs_cos_resid_tok)
            ),
            "angle_gap_resid_minus_full_mean_deg": float(
                np.nanmean(ang_resid_tok_deg - ang_full_tok_deg)
            ),
            "frac_signed_cos_resid_negative": float(np.nanmean(signed_cos_resid_tok < 0.0)),
            "frac_signed_cos_full_negative": float(np.nanmean(signed_cos_full_tok < 0.0)),
        },
        "per_point": {
            "signed_cos_resid_tok": signed_cos_resid_tok,
            "signed_cos_full_tok": signed_cos_full_tok,
            "abs_cos_resid_tok": abs_cos_resid_tok,
            "abs_cos_full_tok": abs_cos_full_tok,
            "angle_resid_tok_deg": ang_resid_tok_deg,
            "angle_full_tok_deg": ang_full_tok_deg,
        }
    }

    if linear_maps_all is not None:
        subspace_dims = list(subspace_dims)
        subspace_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
        subspace_per_point: Dict[str, np.ndarray] = {}

        for m in subspace_dims:
            frac_resid = np.full(N, np.nan, dtype=np.float32)
            frac_full = np.full(N, np.nan, dtype=np.float32)
            frac_tok = np.full(N, np.nan, dtype=np.float32)

            for i in range(N):
                A = linear_maps_all[i]
                U = top_left_singular_vectors(A, m=m)

                frac_resid[i] = subspace_projection_fraction(residuals[i], U)
                frac_full[i] = subspace_projection_fraction(full_updates[i], U)
                frac_tok[i] = subspace_projection_fraction(tok_updates[i], U)

            key = f"top{m}"
            subspace_per_point[f"frac_resid_{key}"] = frac_resid
            subspace_per_point[f"frac_full_{key}"] = frac_full
            subspace_per_point[f"frac_tok_{key}"] = frac_tok

            subspace_summary[key] = {
                "frac_resid": finite_stats(frac_resid),
                "frac_full": finite_stats(frac_full),
                "frac_tok": finite_stats(frac_tok),
                "gap_full_minus_resid_mean": float(np.nanmean(frac_full - frac_resid)),
                "gap_tok_minus_resid_mean": float(np.nanmean(frac_tok - frac_resid)),
            }

        out["subspace_summary"] = subspace_summary
        out["subspace_per_point"] = subspace_per_point

    return out

def write_tangential_outputs(
    outdir: str,
    tangential: Dict[str, object],
    relerr_linear_all: np.ndarray,
    kl_linear_all: np.ndarray,
) -> Tuple[str, str, str]:
    """
    Save:
      - tangential_summary.json
      - tangential_rows.csv
      - tangential_metrics.npz
    """
    summary_path = os.path.join(outdir, "tangential_summary.json")
    rows_path = os.path.join(outdir, "tangential_rows.csv")
    npz_path = os.path.join(outdir, "tangential_metrics.npz")

    with open(summary_path, "w") as f:
        json.dump(tangential["summary"] if "subspace_summary" not in tangential else {
            **tangential["summary"],
            "subspace_summary": tangential["subspace_summary"],
        }, f, indent=2)

    per_point = tangential["per_point"]
    extra = tangential.get("subspace_per_point", {})

    N = len(relerr_linear_all)
    with open(rows_path, "w", newline="") as f:
        fieldnames = [
            "idx",
            "relerr_linear",
            "kl_linear",
            "signed_cos_resid_tok",
            "signed_cos_full_tok",
            "abs_cos_resid_tok",
            "abs_cos_full_tok",
            "angle_resid_tok_deg",
            "angle_full_tok_deg",
        ] + list(extra.keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(N):
            row = {
                "idx": i,
                "relerr_linear": float(relerr_linear_all[i]),
                "kl_linear": float(kl_linear_all[i]),
                "signed_cos_resid_tok": float(per_point["signed_cos_resid_tok"][i]),
                "signed_cos_full_tok": float(per_point["signed_cos_full_tok"][i]),
                "abs_cos_resid_tok": float(per_point["abs_cos_resid_tok"][i]),
                "abs_cos_full_tok": float(per_point["abs_cos_full_tok"][i]),
                "angle_resid_tok_deg": float(per_point["angle_resid_tok_deg"][i]),
                "angle_full_tok_deg": float(per_point["angle_full_tok_deg"][i]),
            }
            for k, arr in extra.items():
                row[k] = float(arr[i])
            writer.writerow(row)

    save_dict = {
        "relerr_linear_all": relerr_linear_all,
        "kl_linear_all": kl_linear_all,
        **per_point,
        **extra,
    }
    np.savez(npz_path, **save_dict)

    return summary_path, rows_path, npz_path

# ============================================================
# Summaries
# ============================================================

def summarize_results(results: List[AnchorResult]) -> Dict[str, Dict[str, float]]:
    groups: Dict[str, List[AnchorResult]] = {"low": [], "mid": [], "high": [], "overall": []}
    for r in results:
        groups[r.regime].append(r)
        groups["overall"].append(r)

    out: Dict[str, Dict[str, float]] = {}
    for name, arr in groups.items():
        if len(arr) == 0:
            continue

        relerr_lin = np.array([x.relerr_linear_anchor for x in arr], dtype=float)
        relerr_mlp = np.array([x.relerr_mlp_anchor for x in arr], dtype=float)
        kl_lin = np.array([x.kl_linear_anchor for x in arr], dtype=float)
        kl_mlp = np.array([x.kl_mlp_anchor for x in arr], dtype=float)
        relerr_val_lin = np.array([x.relerr_val_linear_mean for x in arr], dtype=float)
        relerr_val_mlp = np.array([x.relerr_val_mlp_mean for x in arr], dtype=float)
        resid_cos = np.array([x.resid_cos_lin_mlp for x in arr], dtype=float)
        resid_abs_cos = np.array([x.resid_abs_cos_lin_mlp for x in arr], dtype=float)
        resid_angle = np.array([x.resid_angle_lin_mlp_deg for x in arr], dtype=float)
        resid_norm_ratio = np.array([x.resid_norm_ratio_mlp_over_lin for x in arr], dtype=float)

        out[name] = {
            "n": len(arr),
            "relerr_linear_mean": float(relerr_lin.mean()),
            "relerr_mlp_mean": float(relerr_mlp.mean()),
            "delta_relerr_mean": float((relerr_lin - relerr_mlp).mean()),
            "kl_linear_mean": float(kl_lin.mean()),
            "kl_mlp_mean": float(kl_mlp.mean()),
            "delta_kl_mean": float((kl_lin - kl_mlp).mean()),
            "relerr_val_linear_mean": float(relerr_val_lin.mean()),
            "relerr_val_mlp_mean": float(relerr_val_mlp.mean()),
        }
        out[name].update({
            "resid_cos_lin_mlp_mean": float(np.nanmean(resid_cos)),
            "resid_abs_cos_lin_mlp_mean": float(np.nanmean(resid_abs_cos)),
            "resid_angle_lin_mlp_deg_mean": float(np.nanmean(resid_angle)),
            "resid_norm_ratio_mlp_over_lin_mean": float(np.nanmean(resid_norm_ratio)),
        })

    return out


# ============================================================
# Main runner
# ============================================================

def run(args):
    ensure_dir(args.outdir)
    set_seed(args.seed)

    device = args.device
    print(f"[info] device={device}")

    # Load model/tokenizer
    print(f"[info] loading model {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    model.eval()

    # Load texts
    n_total = args.num_train_texts + args.num_test_texts
    print(f"[info] loading {n_total} texts from {args.dataset_name}:{args.dataset_split}")
    texts = prepare_texts(
        args.dataset_name,
        args.dataset_config,
        args.dataset_split,
        n_total,
    )

    train_texts = texts[:args.num_train_texts]
    test_texts = texts[args.num_train_texts: args.num_train_texts + args.num_test_texts]

    # Tokenize
    print("[info] tokenizing train texts")
    train_input_ids_all, train_attention_mask_all = tokenize_texts(tokenizer, train_texts, args.seq_len)

    print("[info] tokenizing test texts")
    test_input_ids_all, test_attention_mask_all = tokenize_texts(tokenizer, test_texts, args.seq_len)

    # Collect train/test pairs
    print("[info] collecting train layer pairs")
    train_records = collect_layer_pairs(
        model=model,
        input_ids_all=train_input_ids_all,
        attention_mask_all=train_attention_mask_all,
        layer_idx=args.layer_idx,
        tokens_per_text=args.tokens_per_text,
        device=device,
        seed=args.seed,
    )
    print(f"[info] collected {len(train_records)} train token pairs")

    print("[info] collecting test layer pairs")
    test_records = collect_layer_pairs(
        model=model,
        input_ids_all=test_input_ids_all,
        attention_mask_all=test_attention_mask_all,
        layer_idx=args.layer_idx,
        tokens_per_text=args.tokens_per_text,
        device=device,
        seed=args.seed + 1,
    )
    print(f"[info] collected {len(test_records)} test token pairs")

    # Convert test records to arrays
    X_all = np.stack([r.x for r in test_records], axis=0)
    Y_all = np.stack([r.y for r in test_records], axis=0)
    print(f"[info] X_all shape={X_all.shape}, Y_all shape={Y_all.shape}")

    # Neighbors on test tokens
    print("[info] building cosine top-k neighbors")
    neighbor_idx_all = cosine_topk_neighbors(
        X_all,
        args.neighbors_k,
        exclude_self=True,
    )

    # Linear baseline
    print("[info] computing local linear baseline")
    relerr_linear_all, yhat_linear_all, linear_maps_all = compute_linear_baseline(
        X_all=X_all,
        Y_all=Y_all,
        neighbor_idx_all=neighbor_idx_all,
        rank=args.linear_rank,
    )

    # KL for linear baseline on test anchors (all points)
    print("[info] computing KL for local linear baseline (all points)")
    kl_linear_all = np.zeros(len(test_records), dtype=np.float32)
    for i, rec in enumerate(test_records):
        input_ids = torch.tensor(test_input_ids_all[rec.sample_idx:rec.sample_idx+1], dtype=torch.long)
        attention_mask = torch.tensor(test_attention_mask_all[rec.sample_idx:rec.sample_idx+1], dtype=torch.long)

        yhat_token = torch.tensor(
            yhat_linear_all[i:i+1],
            dtype=torch.float32,
            device=device,
        )

        kl_linear_all[i] = evaluate_linear_kl_for_anchor(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            layer_idx=rec.layer_idx,
            token_pos=rec.token_pos,
            yhat_token=yhat_token,
            device=device,
            topk=args.topk_kl,
        )

        if (i + 1) % 500 == 0:
            print(f"[linear KL] done {i+1}/{len(test_records)}")
    if args.run_tangential_analysis:
        print("[info] running tangential suppression analysis")
        tangential = compute_tangential_suppression_metrics(
            X_all=X_all,
            Y_all=Y_all,
            yhat_linear_all=yhat_linear_all,
            linear_maps_all=linear_maps_all,
            subspace_dims=args.subspace_dims,
        )

        tang_summary_path, tang_rows_path, tang_npz_path = write_tangential_outputs(
            outdir=args.outdir,
            tangential=tangential,
            relerr_linear_all=relerr_linear_all,
            kl_linear_all=kl_linear_all,
        )

        print("\n[tangential summary]")
        print(json.dumps(
            tangential["summary"] if "subspace_summary" not in tangential else {
                **tangential["summary"],
                "subspace_summary": tangential["subspace_summary"],
            },
            indent=2
        ))
        print(
            f"[done tangential] wrote:\n"
            f"  {tang_summary_path}\n"
            f"  {tang_rows_path}\n"
            f"  {tang_npz_path}"
        )
    # Select anchors
    anchors = stratified_anchor_selection(
        relerr_linear_all=relerr_linear_all,
        num_anchors=args.num_anchors,
        seed=args.seed,
    )
    print(f"[info] selected {len(anchors)} anchors")

    # Local MLPs
    cfg = TrainConfig(
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.max_epochs,
        patience=args.patience,
        val_fraction=args.val_fraction,
        use_skip=not args.no_skip,
        device=device,
        seed=args.seed,
    )

    all_results: List[AnchorResult] = []
    for j, anchor_idx in enumerate(anchors):
        _, result = train_local_mlp_for_anchor(
            anchor_idx=int(anchor_idx),
            X_all=X_all,
            Y_all=Y_all,
            yhat_linear_all=yhat_linear_all,
            neighbor_idx_all=neighbor_idx_all,
            relerr_linear_all=relerr_linear_all,
            kl_linear_all=kl_linear_all,
            records=test_records,
            input_ids_all=test_input_ids_all,
            attention_mask_all=test_attention_mask_all,
            model=model,
            cfg=cfg,
            topk_kl=args.topk_kl,
        )
        all_results.append(result)

        print(
            f"[{j+1:02d}/{len(anchors)}] "
            f"anchor={result.anchor_idx} regime={result.regime} "
            f"RelErr linear={result.relerr_linear_anchor:.4f} "
            f"RelErr mlp={result.relerr_mlp_anchor:.4f} "
            f"KL linear={result.kl_linear_anchor:.4f} "
            f"KL mlp={result.kl_mlp_anchor:.4f}"
        )


    # ===== Spearman computation =====
    relerr_lin = np.array([r.relerr_linear_anchor for r in all_results], dtype=float)
    kl_lin = np.array([r.kl_linear_anchor for r in all_results], dtype=float)

    relerr_mlp = np.array([r.relerr_mlp_anchor for r in all_results], dtype=float)
    kl_mlp = np.array([r.kl_mlp_anchor for r in all_results], dtype=float)

    rho_lin, _ = spearmanr(relerr_lin, kl_lin)
    rho_mlp, _ = spearmanr(relerr_mlp, kl_mlp)

    print("\n[Spearman correlation]")
    print(f"  linear: {rho_lin:.4f}")
    print(f"  mlp   : {rho_mlp:.4f}")
    for regime in ["low", "mid", "high"]:
        subset = [r for r in all_results if r.regime == regime]
        if len(subset) < 3:
            continue

        r_lin = np.array([r.relerr_linear_anchor for r in subset])
        k_lin = np.array([r.kl_linear_anchor for r in subset])
        r_mlp = np.array([r.relerr_mlp_anchor for r in subset], dtype=float)
        k_mlp = np.array([r.kl_mlp_anchor for r in subset], dtype=float)

        rho_mlp, _ = spearmanr(r_mlp, k_mlp)
        rho, _ = spearmanr(r_lin, k_lin)
        print(f"  linear ({regime}): {rho:.4f}")
        print(f"  MLP ({regime}): {rho_mlp:.4f}")
    # Save raw anchor results
    csv_path = os.path.join(args.outdir, "anchor_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(all_results[0]).keys()))
        writer.writeheader()
        for r in all_results:
            writer.writerow(asdict(r))

    # Save summary
    summary = summarize_results(all_results)
    summary["spearman"] = {
        "linear": float(rho_lin),
        "mlp": float(rho_mlp),
    }
    summary_path = os.path.join(args.outdir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[summary]")
    print(json.dumps(summary, indent=2))
    print(f"\n[done] wrote:\n  {csv_path}\n  {summary_path}")


# ============================================================
# CLI
# ============================================================

def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", type=str, required=True)
    p.add_argument("--layer-idx", type=int, required=True)

    p.add_argument("--dataset-name", type=str, default="wikitext")
    p.add_argument("--dataset-config", type=str, default="wikitext-103-raw-v1")
    p.add_argument("--dataset-split", type=str, default="validation")
    p.add_argument("--num-train-texts", type=int, default=400)
    p.add_argument("--num-test-texts", type=int, default=100)
    p.add_argument("--seq-len", type=int, default=192)
    p.add_argument("--tokens-per-text", type=int, default=8)

    p.add_argument("--neighbors-k", type=int, default=64)
    p.add_argument("--linear-rank", type=int, default=64, help="Set <=0 for full-rank")
    p.add_argument("--num-anchors", type=int, default=50)

    p.add_argument("--hidden-dim", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--no-skip", action="store_true")

    p.add_argument("--topk-kl", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--run-tangential-analysis", action="store_true")
    p.add_argument("--subspace-dims", type=int, nargs="*", default=[1, 4, 8])
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.linear_rank <= 0:
        args.linear_rank = None

    run(args)


if __name__ == "__main__":
    main()
