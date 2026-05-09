#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, os, random, json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import math
import torch.nn.functional as F

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "fp32":
        return torch.float32
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "bf16":
        return torch.bfloat16
    # auto
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float16:
        return "fp16"
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float32:
        return "fp32"
    return str(dtype)


def safe_empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def collect_with_backoff(
    model,
    tokenizer,
    texts: List[str],
    cfg,
    device: torch.device,
    layer_from: int,
    batch_texts: int,
    collect_attn_proxy: bool,
    collect_targets: bool,
    collect_provenance: bool = False,
):
    cur = max(1, int(batch_texts))
    last_err = None
    while cur >= 1:
        try:
            return collect_pairs_layeri_layeri1(
                model=model,
                tokenizer=tokenizer,
                texts=texts,
                cfg=cfg,
                device=device,
                layer_from=layer_from,
                batch_texts=cur,
                collect_attn_proxy=collect_attn_proxy,
                collect_targets=collect_targets,
                collect_provenance=collect_provenance,
            ), cur
        except torch.cuda.OutOfMemoryError as e:
            last_err = e
            print(f"[warn] CUDA OOM at batch_texts={cur}; retrying with batch_texts={max(1, cur // 2)}")
            safe_empty_cache()
            if cur == 1:
                break
            cur = max(1, cur // 2)
    raise last_err if last_err is not None else RuntimeError("collection failed unexpectedly")


# ----------------------------
# utils
# ----------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def optimal_scalar_alpha(y: torch.Tensor, z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    y = y.float()
    z = z.float()
    return torch.dot(y, z) / (torch.dot(z, z) + eps)


def relerr_metric1(y: torch.Tensor, z: torch.Tensor, eps: float = 1e-12) -> float:
    y = y.float()
    z = z.float()
    alpha = optimal_scalar_alpha(y, z, eps=eps)
    y_hat = alpha * z
    return float((torch.linalg.norm(y - y_hat) / (torch.linalg.norm(y) + eps)).item())

def summarize(name: str, arr: np.ndarray) -> str:
    return f"{name:16s} mean={arr.mean():.4f}  median={np.median(arr):.4f}  p90={np.quantile(arr, 0.90):.4f}"


def normalize_rows(X: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return X / (torch.linalg.norm(X, dim=1, keepdim=True) + eps)


def knn_cosine_torch(
    queries: torch.Tensor, keys: torch.Tensor, k: int, chunk_q: int = 256
) -> Tuple[torch.Tensor, torch.Tensor]:
    Q, d = queries.shape
    N, _ = keys.shape
    k = min(k, N)
    qn = normalize_rows(queries)
    kn = normalize_rows(keys)

    all_idx, all_sim = [], []
    for s in range(0, Q, chunk_q):
        e = min(Q, s + chunk_q)
        sims = qn[s:e] @ kn.t()
        top_sim, top_idx = torch.topk(sims, k=k, dim=1, largest=True, sorted=True)
        all_idx.append(top_idx)
        all_sim.append(top_sim)
    return torch.cat(all_idx, dim=0), torch.cat(all_sim, dim=0)


def try_knn_sklearn(queries: np.ndarray, keys: np.ndarray, k: int):
    try:
        from sklearn.neighbors import NearestNeighbors  # type: ignore
    except Exception:
        return None
    nn = NearestNeighbors(n_neighbors=min(k, keys.shape[0]), metric="cosine", algorithm="auto")
    nn.fit(keys)
    dist, idx = nn.kneighbors(queries, return_distance=True)
    sim = 1.0 - dist
    return idx, sim


def default_texts(n: int) -> List[str]:
    base = [
        "The quick brown fox jumps over the lazy dog.",
        "In a hole in the ground there lived a hobbit.",
        "Explain diagonal scaling in one paragraph.",
        "Write a short poem about winter in Seoul.",
        "Transformers use self-attention to mix information.",
        "Define gauge freedom in linear algebra terms.",
        "Give three synonyms for 'fast' and use each in a sentence.",
        "Why do residual connections help optimization?",
        "Summarize a movie plot: a robot learns friendship.",
        "What is the difference between correlation and causation?",
    ]
    out = []
    while len(out) < n:
        out.extend(base)
    return out[:n]

def orthogonal_procrustes(X, Y, center=False):
    if center:
        X = X - X.mean(dim=0, keepdim=True)
        Y = Y - Y.mean(dim=0, keepdim=True)

    M = X.T @ Y

    if M.dtype in (torch.bfloat16, torch.float16):
        M = M.float()

    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    return U @ Vt
def proj_to_orthogonal(M: torch.Tensor) -> torch.Tensor:
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    return U @ Vt

def interpolate_U(
    x: torch.Tensor,
    X_anchor: torch.Tensor,
    U_anchor: torch.Tensor,
    m: int,
    temperature: float,
    use_sklearn: bool,
) -> Tuple[torch.Tensor, int]:
    A = X_anchor.shape[0]
    m = min(m, A)
    x2 = x.view(1, -1)

    if use_sklearn:
        res = try_knn_sklearn(queries=x2.numpy(), keys=X_anchor.numpy(), k=m)
        if res is None:
            idx, sim = knn_cosine_torch(x2, X_anchor, k=m)
            idx, sim = idx[0], sim[0]
        else:
            idx = torch.from_numpy(res[0][0]).long()
            sim = torch.from_numpy(res[1][0]).float()
    else:
        idx, sim = knn_cosine_torch(x2, X_anchor, k=m)
        idx, sim = idx[0], sim[0]

    nn_index = int(idx[0].item())
    if m == 1:
        return U_anchor[nn_index], nn_index

    tau = max(temperature, 1e-6)
    w = torch.softmax(sim / tau, dim=0)

    M = torch.zeros_like(U_anchor[0])
    for j in range(m):
        M += w[j] * U_anchor[idx[j]]
    U_hat = proj_to_orthogonal(M)
    return U_hat, nn_index


def attn_proxies_one_token(A_bhs: torch.Tensor, t: int):
    """
    A_bhs: [H, T, T] attention weights for one batch element at a chosen layer.
    For causal LM, row t attends to positions <= t.
    Returns head-averaged proxies.
    """
    # p: [H, t+1]
    p = A_bhs[:, t, : t + 1]
    p = torch.clamp(p, min=1e-12)

    # normalized entropy in [0,1]
    H = -(p * p.log()).sum(dim=-1)  # [H]
    denom = math.log(p.shape[-1]) if p.shape[-1] > 1 else 1.0
    H = H / denom

    top1 = p.max(dim=-1).values     # [H]
    nonself = 1.0 - A_bhs[:, t, t]  # [H]

    return (
        float(H.mean().item()),
        float(top1.mean().item()),
        float(nonself.mean().item()),
    )


def load_real_texts(n: int, source: str = "wikitext", seed: int = 0):
    try:
        from datasets import load_dataset
    except ImportError:
        print("[warn] datasets not installed; falling back to default_texts")
        return default_texts(n)

    texts = []

    def get_text(x):
        for key in ["text", "content"]:
            if key in x and x[key]:
                return x[key].strip()
        return ""

    # 작은 데이터셋: 기존 방식
    if source == "wikitext":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        ds = ds.shuffle(seed=seed)

    elif source == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split="train")
        ds = ds.shuffle(seed=seed)

    # 큰 데이터셋: streaming
    elif source == "openwebtext":
        ds = load_dataset("openwebtext", split="train", streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=10000)

    elif source == "fineweb-edu":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=10000)

    elif source == "c4":
        ds = load_dataset("c4", "en", split="train", streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=10000)

    else:
        raise ValueError(f"Unknown text source: {source}")

    for x in ds:
        t = get_text(x)

        if source == "openwebtext":
            cond = len(t) > 100
        elif source in ["fineweb-edu", "c4"]:
            cond = len(t) > 200
        else:
            cond = len(t) > 50

        if cond:
            texts.append(t)
        if len(texts) >= n:
            break

    if len(texts) < n:
        print(f"[warn] only got {len(texts)} texts; padding with defaults")
        texts.extend(default_texts(n - len(texts)))

    return texts[:n]

def get_lm_head_module(model):
    """
    Return a module that maps hidden -> logits.
    Works for HF AutoModelForCausalLM (GPT2, Pythia, etc.).
    """
    head = None
    if hasattr(model, "get_output_embeddings") and model.get_output_embeddings() is not None:
        head = model.get_output_embeddings()
    elif hasattr(model, "lm_head"):
        head = model.lm_head
    else:
        raise RuntimeError("Could not locate LM head / output embeddings.")
    return head

@torch.no_grad()
def head_metrics_topk(
    model,
    y: torch.Tensor,          # (N,d) true next hidden
    yhat: torch.Tensor,       # (N,d) predicted next hidden
    targets: Optional[torch.Tensor] = None,  # (N,)
    topk: int = 200,
    temp: float = 1.0,
    batch: int = 256,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute approximate distribution metrics by restricting to a per-sample candidate set:
    union(topK(logits(y)), topK(logits(yhat))).
    Returns per-sample arrays:
      - KL(p||q) on the restricted support (renormalized)
      - TOP1 agreement
      - Jaccard overlap of topK sets
      - Delta CE on teacher target (if targets provided): CE(yhat) - CE(y)
    """
    if device is None:
        device = torch.device("cpu")

    head = get_lm_head_module(model).to(device)
    head_dtype = head.weight.dtype

    y = y.to(device=device, dtype=head_dtype)
    yhat = yhat.to(device=device, dtype=head_dtype)
    if targets is not None:
        targets = targets.to(device)

    N = y.shape[0]
    k = int(topk)

    out_kl = torch.empty((N,), device="cpu", dtype=torch.float32)
    out_top1 = torch.empty((N,), device="cpu", dtype=torch.float32)
    out_jac = torch.empty((N,), device="cpu", dtype=torch.float32)
    out_dce = torch.empty((N,), device="cpu", dtype=torch.float32) if targets is not None else None

    for s in range(0, N, batch):
        e = min(N, s + batch)
        yy = y[s:e]    # (B,d)
        yh = yhat[s:e] # (B,d)

        # logits
        logit_y  = head(yy) / temp   # (B,V)
        logit_h  = head(yh) / temp   # (B,V)

        # topk sets
        ky = min(k, logit_y.shape[-1])
        kh = min(k, logit_h.shape[-1])

        top_y  = torch.topk(logit_y, k=ky, dim=-1).indices   # (B,ky)
        top_h  = torch.topk(logit_h, k=kh, dim=-1).indices   # (B,kh)

        # TOP1 agreement
        top1_y = top_y[:, 0]
        top1_h = top_h[:, 0]
        out_top1[s:e] = (top1_y == top1_h).float().cpu()

        # Jaccard overlap (on topK sets; use k'=min(ky,kh))
        k2 = min(ky, kh)
        set_y = top_y[:, :k2]
        set_h = top_h[:, :k2]
        # intersection size via membership
        inter = (set_y.unsqueeze(-1) == set_h.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1)  # (B,)
        out_jac[s:e] = (inter / float(k2)).cpu()

        # Candidate support = union(top_y, top_h)
        cand = torch.cat([top_y, top_h], dim=-1)  # (B,ky+kh)
        cand = torch.unique(cand, dim=-1)         # ragged-ish but torch makes it rectangular by padding? (No)
        # torch.unique(dim=-1) keeps shape (B, <=ky+kh) but sizes can differ => not supported.
        # So we do a fixed-size union by sorting + dedup with mask trick:

        cand = torch.cat([top_y, top_h], dim=-1)          # (B, ky+kh)
        cand_sorted, _ = torch.sort(cand, dim=-1)         # (B, Ktot)
        dedup = torch.ones_like(cand_sorted, dtype=torch.bool)
        dedup[:, 1:] = cand_sorted[:, 1:] != cand_sorted[:, :-1]
        # keep up to Ktot unique; replace duplicates with first element (will be masked out by dedup)
        cand_unique = cand_sorted.clone()
        cand_unique[~dedup] = cand_sorted[:, :1].expand_as(cand_unique)[~dedup]

        # gather logits on this fixed rectangular support
        ly = torch.gather(logit_y, dim=-1, index=cand_unique)  # (B,Ktot)
        lh = torch.gather(logit_h, dim=-1, index=cand_unique)  # (B,Ktot)

        # mask out duplicates by setting -inf then renormalize
        ly = ly.masked_fill(~dedup, float("-inf"))
        lh = lh.masked_fill(~dedup, float("-inf"))

        py = F.softmax(ly, dim=-1)
        qy = F.softmax(lh, dim=-1)

        # KL(p||q) on restricted support
        # add epsilon for safety
        eps = 1e-9
        kl = (py * (torch.log(py + eps) - torch.log(qy + eps))).sum(dim=-1)
        out_kl[s:e] = kl.cpu()

        if targets is not None:
            tgt = targets[s:e]  # (B,)

            # True CE from y and approx CE from yhat, but computed on FULL vocab logits (more correct).
            # If too expensive, you can also restrict CE to the same candidate support.
            ce_y = F.cross_entropy(logit_y, tgt, reduction="none")
            ce_h = F.cross_entropy(logit_h, tgt, reduction="none")
            out_dce[s:e] = (ce_h - ce_y).cpu()

        del logit_y, logit_h, ly, lh, py, qy

    res = {
        "KL_TOPK": out_kl.numpy(),
        "TOP1_AGREE": out_top1.numpy(),
        "TOPK_JACCARD": out_jac.numpy(),
    }
    if out_dce is not None:
        res["DELTA_CE"] = out_dce.numpy()
    return res


@dataclass
class SampleConfig:
    seq_len: int = 256
    token_samples_per_text: int = 12
    include_last_token: bool = True


@dataclass
class SampleProvenance:
    text_index: int
    token_pos: int
    token_id: int
    next_token_id: int


def sample_token_positions(attn_mask_row: torch.Tensor, k: int, include_last: bool) -> List[int]:
    valid = torch.where(attn_mask_row == 1)[0].tolist()
    if not valid:
        return []
    chosen = set()
    if include_last:
        chosen.add(valid[-1])
    candidates = valid[:-1] if len(valid) > 1 else valid
    if candidates:
        kk = min(k, len(candidates))
        for t in random.sample(candidates, k=kk):
            chosen.add(t)
    return sorted(chosen)


# ----------------------------
# diagonal PSD bits (your subroutines can replace these)
# ----------------------------

def fit_diagonal_map(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-12, psd: bool = True) -> torch.Tensor:
    num = torch.sum(X * Y, dim=0)
    den = torch.sum(X * X, dim=0) + eps
    a = num / den
    if psd:
        a = torch.clamp(a, min=0.0)
    return a

def fit_linear_ridge_map(X, Y, ridge=1e-2):
    # X: (n, d), Y: (n, d)

    # CPU 선형대수는 bf16/fp16 미지원인 경우가 많아서 안전하게 fp32로
    X32 = X.float()
    Y32 = Y.float()

    A = X32.T @ X32
    d = A.shape[0]
    A = A + ridge * torch.eye(d, device=A.device, dtype=A.dtype)
    B = X32.T @ Y32

    M = torch.linalg.solve(A, B)
    return M
def lowrank_factors(M: torch.Tensor, r: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # M: (d,d)
    U, S, Vt = torch.linalg.svd(M, full_matrices=False)
    r = min(r, S.numel())
    U_r = U[:, :r].contiguous()          # (d,r)
    s_r = S[:r].contiguous()             # (r,)
    V_r = Vt[:r, :].t().contiguous()     # (d,r)  (since Vt is (d,d))
    return U_r, s_r, V_r


def apply_lowrank(x, U_r, s_r, V_r):
    x = x.float()
    U_r = U_r.float()
    s_r = s_r.float()
    V_r = V_r.float()

    t = x @ U_r
    t = t * s_r
    z = t @ V_r.t()
    return z

def build_anchor_dictionary_diag(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    n_anchors: int,
    k_fit: int,
    use_sklearn: bool,
    psd: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    N, d = X_tr.shape
    A = min(n_anchors, N)
    perm = torch.randperm(N)[:A]
    X_anchor = X_tr[perm].contiguous()

    if use_sklearn:
        res = try_knn_sklearn(queries=X_anchor.numpy(), keys=X_tr.numpy(), k=min(k_fit, N))
        if res is None:
            idx, _ = knn_cosine_torch(X_anchor, X_tr, k=min(k_fit, N))
        else:
            idx = torch.from_numpy(res[0]).long()
    else:
        idx, _ = knn_cosine_torch(X_anchor, X_tr, k=min(k_fit, N))

    a_list = []
    for i in range(A):
        nbr = idx[i]
        a_list.append(fit_diagonal_map(X_tr[nbr], Y_tr[nbr], psd=psd))
    A_anchor = torch.stack(a_list, dim=0)
    return X_anchor, A_anchor

def build_anchor_dictionary_lowrank(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    n_anchors: int,
    k_fit: int,
    use_sklearn: bool,
    rank: int,
    ridge: float,
    return_metadata: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
      X_anchor: (A,d)
      U_f: (A,d,r), s_f: (A,r), V_f: (A,d,r)
    """
    N, d = X_tr.shape
    A = min(n_anchors, N)
    perm = torch.randperm(N)[:A]
    X_anchor = X_tr[perm].contiguous()

    # neighbors for each anchor
    if use_sklearn:
        res = try_knn_sklearn(queries=X_anchor.numpy(), keys=X_tr.numpy(), k=min(k_fit, N))
        if res is None:
            idx, _ = knn_cosine_torch(X_anchor, X_tr, k=min(k_fit, N))
        else:
            idx = torch.from_numpy(res[0]).long()
    else:
        idx, _ = knn_cosine_torch(X_anchor, X_tr, k=min(k_fit, N))

    U_list, s_list, V_list = [], [], []
    nbr_list = []
    for i in range(A):
        nbr = idx[i]
        nbr_list.append(nbr.cpu())
        M = fit_linear_ridge_map(X_tr[nbr], Y_tr[nbr], ridge=ridge)   # (d,d)
        U_r, s_r, V_r = lowrank_factors(M, r=rank)
        U_list.append(U_r)
        s_list.append(s_r)
        V_list.append(V_r)

    U_f = torch.stack(U_list, dim=0)  # (A,d,r)
    s_f = torch.stack(s_list, dim=0)  # (A,r)
    V_f = torch.stack(V_list, dim=0)  # (A,d,r)
    if return_metadata:
        nbr_idx = torch.stack(nbr_list, dim=0)
        return X_anchor, U_f, s_f, V_f, perm.cpu(), nbr_idx
    return X_anchor, U_f, s_f, V_f

def build_anchor_dictionary_unitary(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    n_anchors: int,
    k_fit: int,
    use_sklearn: bool,
    center: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    N, d = X_tr.shape
    A = min(n_anchors, N)
    perm = torch.randperm(N)[:A]
    X_anchor = X_tr[perm].contiguous()

    if use_sklearn:
        res = try_knn_sklearn(queries=X_anchor.numpy(), keys=X_tr.numpy(), k=min(k_fit, N))
        if res is None:
            idx, _ = knn_cosine_torch(X_anchor, X_tr, k=min(k_fit, N))
        else:
            idx = torch.from_numpy(res[0]).long()
    else:
        idx, _ = knn_cosine_torch(X_anchor, X_tr, k=min(k_fit, N))

    U_list = []
    for i in range(A):
        nbr = idx[i]
        U_list.append(orthogonal_procrustes(X_tr[nbr], Y_tr[nbr], center=center))
    U_anchor = torch.stack(U_list, dim=0)  # (A,d,d)
    return X_anchor, U_anchor


def interpolate_a(
    x: torch.Tensor,
    X_anchor: torch.Tensor,
    A_anchor: torch.Tensor,
    m: int,
    temperature: float,
    use_sklearn: bool,
) -> Tuple[torch.Tensor, int]:
    A, d = X_anchor.shape
    m = min(m, A)
    x2 = x.view(1, -1)

    if use_sklearn:
        res = try_knn_sklearn(queries=x2.numpy(), keys=X_anchor.numpy(), k=m)
        if res is None:
            idx, sim = knn_cosine_torch(x2, X_anchor, k=m)
            idx, sim = idx[0], sim[0]
        else:
            idx = torch.from_numpy(res[0][0]).long()
            sim = torch.from_numpy(res[1][0]).float()
    else:
        idx, sim = knn_cosine_torch(x2, X_anchor, k=m)
        idx, sim = idx[0], sim[0]

    nn_index = int(idx[0].item())
    tau = max(temperature, 1e-6)
    w = torch.softmax(sim / tau, dim=0)

    a_hat = torch.zeros((d,), dtype=A_anchor.dtype)
    for i in range(m):
        a_hat += w[i] * A_anchor[idx[i]]
    return a_hat, nn_index


def eval_diag(
    X_te: torch.Tensor,
    Y_te: torch.Tensor,
    a_global: torch.Tensor,
    X_anchor: torch.Tensor,
    A_anchor: torch.Tensor,
    m_interp: int,
    temperature: float,
    use_sklearn: bool,
    # ---- optional head metrics ----
    model=None,
    targets: Optional[torch.Tensor] = None,
    add_head_metrics: bool = False,
    head_topk: int = 200,
    head_temp: float = 1.0,
    head_batch: int = 256,
    head_device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:

    n, d = X_te.shape

    out: Dict[str, np.ndarray] = {
        "LOCAL_DIAGPSD": np.zeros(n, dtype=np.float32),
        "B2_NN_DIAGPSD": np.zeros(n, dtype=np.float32),
        "B1_GLOBAL_DIAGPSD": np.zeros(n, dtype=np.float32),
        "B0_SCALE_ONLY": np.zeros(n, dtype=np.float32),
    }

    # ---- store predictions for head-metrics (only if requested) ----
    do_head = bool(add_head_metrics)
    if do_head:
        if model is None:
            raise ValueError("add_head_metrics=True requires model")
        if targets is None:
            raise ValueError("add_head_metrics=True requires targets (did you pass T_te?)")
        if targets.dtype != torch.long:
            targets = targets.long()

        # keep yhat tensors on CPU (head_metrics_topk can move internally if needed)
        Yhat_local = torch.empty((n, d), dtype=X_te.dtype, device="cpu")
        Yhat_b2    = torch.empty((n, d), dtype=X_te.dtype, device="cpu")
        Yhat_b1    = torch.empty((n, d), dtype=X_te.dtype, device="cpu")
        Yhat_b0    = torch.empty((n, d), dtype=X_te.dtype, device="cpu")

    for i in range(n):
        x = X_te[i]
        y = Y_te[i]

        # B0: scale-only baseline in your relerr metric (identity)
        yhat0 = x
        out["B0_SCALE_ONLY"][i] = relerr_metric1(y, yhat0)

        # B1: global diagonal
        yhat1 = a_global * x
        out["B1_GLOBAL_DIAGPSD"][i] = relerr_metric1(y, yhat1)

        # Local interp diagonal + NN anchor diagonal
        a_hat, nn_idx = interpolate_a(
            x=x,
            X_anchor=X_anchor,
            A_anchor=A_anchor,
            m=m_interp,
            temperature=temperature,
            use_sklearn=use_sklearn,
        )

        yhat_local = a_hat * x
        yhat_b2    = A_anchor[nn_idx] * x

        out["LOCAL_DIAGPSD"][i] = relerr_metric1(y, yhat_local)
        out["B2_NN_DIAGPSD"][i] = relerr_metric1(y, yhat_b2)

        if do_head:
            # store on CPU
            Yhat_local[i] = yhat_local.detach().to("cpu")
            Yhat_b2[i]    = yhat_b2.detach().to("cpu")
            Yhat_b1[i]    = yhat1.detach().to("cpu")
            Yhat_b0[i]    = yhat0.detach().to("cpu")

    # ---- head-space metrics (computed once per baseline) ----
    if do_head:
        if head_device is None:
            head_device = torch.device("cpu")

        # Y_te might be CPU already; keep it CPU unless head_metrics_topk expects otherwise
        # (head_metrics_topk should move stuff to `device` internally)
        print("[debug] add_head_metrics ON (eval_diag)")
        print("[debug] targets:", targets.shape, targets.dtype, "head_topk:", head_topk)

        met = head_metrics_topk(
            model=model, y=Y_te, yhat=Yhat_local,
            targets=targets, topk=head_topk, temp=head_temp,
            batch=head_batch, device=head_device,
        )
        out["KL_TOPK__LOCAL_DIAGPSD"] = met["KL_TOPK"]
        out["TOP1__LOCAL_DIAGPSD"]    = met["TOP1_AGREE"]
        out["JACCARD__LOCAL_DIAGPSD"] = met["TOPK_JACCARD"]
        if "DELTA_CE" in met:
            out["DCE__LOCAL_DIAGPSD"] = met["DELTA_CE"]

        met = head_metrics_topk(
            model=model, y=Y_te, yhat=Yhat_b2,
            targets=targets, topk=head_topk, temp=head_temp,
            batch=head_batch, device=head_device,
        )
        out["KL_TOPK__B2_NN_DIAGPSD"] = met["KL_TOPK"]
        out["TOP1__B2_NN_DIAGPSD"]    = met["TOP1_AGREE"]
        out["JACCARD__B2_NN_DIAGPSD"] = met["TOPK_JACCARD"]
        if "DELTA_CE" in met:
            out["DCE__B2_NN_DIAGPSD"] = met["DELTA_CE"]

        met = head_metrics_topk(
            model=model, y=Y_te, yhat=Yhat_b1,
            targets=targets, topk=head_topk, temp=head_temp,
            batch=head_batch, device=head_device,
        )
        out["KL_TOPK__B1_GLOBAL_DIAGPSD"] = met["KL_TOPK"]
        out["TOP1__B1_GLOBAL_DIAGPSD"]    = met["TOP1_AGREE"]
        out["JACCARD__B1_GLOBAL_DIAGPSD"] = met["TOPK_JACCARD"]
        if "DELTA_CE" in met:
            out["DCE__B1_GLOBAL_DIAGPSD"] = met["DELTA_CE"]

        met = head_metrics_topk(
            model=model, y=Y_te, yhat=Yhat_b0,
            targets=targets, topk=head_topk, temp=head_temp,
            batch=head_batch, device=head_device,
        )
        out["KL_TOPK__B0_SCALE_ONLY"] = met["KL_TOPK"]
        out["TOP1__B0_SCALE_ONLY"]    = met["TOP1_AGREE"]
        out["JACCARD__B0_SCALE_ONLY"] = met["TOPK_JACCARD"]
        if "DELTA_CE" in met:
            out["DCE__B0_SCALE_ONLY"] = met["DELTA_CE"]

    return out

def eval_lowrank_nn(
    X_te: torch.Tensor,
    Y_te: torch.Tensor,
    X_anchor: torch.Tensor,
    U_f: torch.Tensor,
    s_f: torch.Tensor,
    V_f: torch.Tensor,
    use_sklearn: bool,
    # ---- NEW (optional head metrics) ----
    model=None,
    targets: torch.Tensor | None = None,
    add_head_metrics: bool = False,
    head_topk: int = 200,
    head_temp: float = 1.0,
    head_batch: int = 256,
    head_device: torch.device | None = None,
) -> Dict[str, np.ndarray]:
    n, d = X_te.shape
    out = {"B2_NN_LR": np.zeros(n, dtype=np.float32)}

    if add_head_metrics:
        Yhat_lr = torch.empty((n, d), dtype=X_te.dtype)

    for i in range(n):
        x = X_te[i]
        y = Y_te[i]
        x2 = x.view(1, -1)

        if use_sklearn:
            res = try_knn_sklearn(queries=x2.numpy(), keys=X_anchor.numpy(), k=1)
            if res is None:
                idx, _ = knn_cosine_torch(x2, X_anchor, k=1)
                nn = int(idx[0, 0].item())
            else:
                nn = int(res[0][0, 0])
        else:
            idx, _ = knn_cosine_torch(x2, X_anchor, k=1)
            nn = int(idx[0, 0].item())

        z = apply_lowrank(x, U_f[nn], s_f[nn], V_f[nn])
        out["B2_NN_LR"][i] = relerr_metric1(y, z)

        if add_head_metrics:
            Yhat_lr[i] = z

    if add_head_metrics:
        assert model is not None, "add_head_metrics=True requires model"
        if head_device is None:
            head_device = torch.device("cpu")

        met = head_metrics_topk(
            model=model, y=Y_te, yhat=Yhat_lr,
            targets=targets, topk=head_topk, temp=head_temp,
            batch=head_batch, device=head_device,
        )
        out["KL_TOPK__B2_NN_LR"] = met["KL_TOPK"]
        out["TOP1__B2_NN_LR"]    = met["TOP1_AGREE"]
        out["JACCARD__B2_NN_LR"] = met["TOPK_JACCARD"]
        if "DELTA_CE" in met: out["DCE__B2_NN_LR"] = met["DELTA_CE"]

    return out

def eval_unitary(
    X_te: torch.Tensor,
    Y_te: torch.Tensor,
    U_global: torch.Tensor,
    X_anchor: torch.Tensor,
    U_anchor: torch.Tensor,
    m_interp: int,
    temperature: float,
    use_sklearn: bool,
    # ---- NEW (optional head metrics) ----
    model=None,
    targets: torch.Tensor | None = None,
    add_head_metrics: bool = False,
    head_topk: int = 200,
    head_temp: float = 1.0,
    head_batch: int = 256,
    head_device: torch.device | None = None,
) -> Dict[str, np.ndarray]:
    n, d = X_te.shape
    out = {
        "B1_GLOBAL_U": np.zeros(n, dtype=np.float32),
        "B2_NN_ANCHOR_U": np.zeros(n, dtype=np.float32),
        "LOCAL_INTERP_U": np.zeros(n, dtype=np.float32),
    }

    if add_head_metrics:
        Yhat_g = torch.empty((n, d), dtype=X_te.dtype)
        Yhat_b2 = torch.empty((n, d), dtype=X_te.dtype)
        Yhat_loc = torch.empty((n, d), dtype=X_te.dtype)

    for i in range(n):
        x = X_te[i]
        y = Y_te[i]

        # global
        yhat_g = U_global @ x
        out["B1_GLOBAL_U"][i] = relerr_metric1(y, yhat_g)

        # local
        U_hat, nn_idx = interpolate_U(
            x=x,
            X_anchor=X_anchor,
            U_anchor=U_anchor,
            m=m_interp,
            temperature=temperature,
            use_sklearn=use_sklearn,
        )
        yhat_loc = U_hat @ x
        yhat_b2  = U_anchor[nn_idx] @ x

        out["LOCAL_INTERP_U"][i] = relerr_metric1(y, yhat_loc)
        out["B2_NN_ANCHOR_U"][i] = relerr_metric1(y, yhat_b2)

        if add_head_metrics:
            Yhat_g[i] = yhat_g
            Yhat_b2[i] = yhat_b2
            Yhat_loc[i] = yhat_loc

    if add_head_metrics:
        assert model is not None, "add_head_metrics=True requires model"
        if head_device is None:
            head_device = torch.device("cpu")

        met = head_metrics_topk(
            model=model, y=Y_te, yhat=Yhat_loc,
            targets=targets, topk=head_topk, temp=head_temp,
            batch=head_batch, device=head_device,
        )
        out["KL_TOPK__LOCAL_INTERP_U"] = met["KL_TOPK"]
        out["TOP1__LOCAL_INTERP_U"]    = met["TOP1_AGREE"]
        out["JACCARD__LOCAL_INTERP_U"] = met["TOPK_JACCARD"]
        if "DELTA_CE" in met: out["DCE__LOCAL_INTERP_U"] = met["DELTA_CE"]

        met = head_metrics_topk(
            model=model, y=Y_te, yhat=Yhat_b2,
            targets=targets, topk=head_topk, temp=head_temp,
            batch=head_batch, device=head_device,
        )
        out["KL_TOPK__B2_NN_ANCHOR_U"] = met["KL_TOPK"]
        out["TOP1__B2_NN_ANCHOR_U"]    = met["TOP1_AGREE"]
        out["JACCARD__B2_NN_ANCHOR_U"] = met["TOPK_JACCARD"]
        if "DELTA_CE" in met: out["DCE__B2_NN_ANCHOR_U"] = met["DELTA_CE"]

        met = head_metrics_topk(
            model=model, y=Y_te, yhat=Yhat_g,
            targets=targets, topk=head_topk, temp=head_temp,
            batch=head_batch, device=head_device,
        )
        out["KL_TOPK__B1_GLOBAL_U"] = met["KL_TOPK"]
        out["TOP1__B1_GLOBAL_U"]    = met["TOP1_AGREE"]
        out["JACCARD__B1_GLOBAL_U"] = met["TOPK_JACCARD"]
        if "DELTA_CE" in met: out["DCE__B1_GLOBAL_U"] = met["DELTA_CE"]

    return out

# ----------------------------
# collection: works for distilgpt2, pythia and mamba
# ----------------------------
def collect_pairs_layeri_layeri1(
    model,
    tokenizer,
    texts: List[str],
    cfg,  # SampleConfig
    device: torch.device,
    layer_from: int,
    batch_texts: int = 16,
    collect_attn_proxy: bool = False,
    collect_targets: bool = False,
    collect_provenance: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict[str, np.ndarray]]]:
    """
    Collect (x_l, x_{l+1}) token pairs from texts.

    Returns:
      X: (N, d)
      Y: (N, d)
      proxy: (N, 3) float32 or None
        Columns: [entropy_norm, top1_mass, nonself_mass]
        If attentions unavailable, filled with NaNs.
      T: (N,) int64 next-token targets (teacher forcing) or None
    """
    xs, ys = [], []
    proxies = [] if collect_attn_proxy else None
    targets = [] if collect_targets else None
    provenance = [] if collect_provenance else None

    # some models (e.g., Mamba) may not support output_attentions
    want_attn = bool(collect_attn_proxy)

    for s in range(0, len(texts), batch_texts):
        batch = texts[s:s + batch_texts]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.seq_len,
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        # Build kwargs robustly: not all models accept all args
        fwd_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attn_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        if want_attn:
            # try; if model errors later, we'll catch and rerun without attentions
            fwd_kwargs["output_attentions"] = True

        with torch.no_grad():
            try:
                out = model(**fwd_kwargs)
            except TypeError:
                # model doesn't accept output_attentions
                fwd_kwargs.pop("output_attentions", None)
                out = model(**fwd_kwargs)
            except Exception as e:
                # if attentions caused trouble in other ways, retry without them
                if "output_attentions" in fwd_kwargs:
                    fwd_kwargs.pop("output_attentions", None)
                    out = model(**fwd_kwargs)
                else:
                    raise

        hs = out.hidden_states
        if hs is None:
            raise RuntimeError("Model did not return hidden_states; ensure output_hidden_states=True works.")

        if layer_from + 1 >= len(hs):
            raise ValueError(f"layer_from={layer_from} too large for hidden_states length={len(hs)}")

        h1 = hs[layer_from]       # (B,T,d)
        h2 = hs[layer_from + 1]   # (B,T,d)

        attns = getattr(out, "attentions", None) if collect_attn_proxy else None

        B, T, d = h1.shape
        for b in range(B):
            pos = sample_token_positions(attn_mask[b], cfg.token_samples_per_text, cfg.include_last_token)

            for t in pos:
                # teacher-forcing next token target requires t+1 valid
                if collect_targets:
                    if t + 1 >= T:
                        continue
                    if attn_mask[b, t + 1].item() == 0:
                        continue

                xs.append(h1[b, t, :].detach().cpu())
                ys.append(h2[b, t, :].detach().cpu())

                next_token_id = int(input_ids[b, t + 1].item()) if (t + 1 < T and attn_mask[b, t + 1].item() == 1) else -1
                if collect_targets:
                    targets.append(next_token_id)
                if collect_provenance:
                    provenance.append(SampleProvenance(
                        text_index=s + b,
                        token_pos=int(t),
                        token_id=int(input_ids[b, t].item()),
                        next_token_id=next_token_id,
                    ))

                if collect_attn_proxy:
                    # Default NaNs for models without attentions (e.g., Mamba)
                    ent_norm = float("nan")
                    top1 = float("nan")
                    nonself = float("nan")

                    if attns is not None and isinstance(attns, (tuple, list)) and len(attns) > 0:
                        Latt = min(max(layer_from, 0), len(attns) - 1)
                        A = attns[Latt]  # expected (B,H,T,T)

                        if A is not None and hasattr(A, "dim") and A.dim() == 4:
                            a = A[b, :, t, :]          # (H,T)
                            p = a.mean(dim=0).float()  # (T,)
                            p = p / (p.sum() + 1e-12)

                            valid_len = int(attn_mask[b].sum().item())
                            valid_len = max(valid_len, 1)
                            p_valid = p[:valid_len]
                            p_valid = p_valid / (p_valid.sum() + 1e-12)

                            ent = -(p_valid * (p_valid + 1e-12).log()).sum().item()
                            ent_norm = ent / (np.log(float(valid_len)) + 1e-12)
                            top1 = float(p_valid.max().item())

                            self_mass = float(p[t].item()) if t < p.numel() else float("nan")
                            nonself = 1.0 - self_mass if np.isfinite(self_mass) else float("nan")

                    proxies.append([ent_norm, top1, nonself])

        del out, hs, h1, h2, enc, input_ids, attn_mask
        if device.type == "cuda":
            safe_empty_cache()

    if len(xs) == 0:
        d_model = int(getattr(getattr(model, "config", None), "hidden_size", 0)) or 0
        X = torch.empty((0, d_model))
        Y = torch.empty((0, d_model))
        proxy = torch.empty((0, 3), dtype=torch.float32) if collect_attn_proxy else None
        Tt = torch.empty((0,), dtype=torch.long) if collect_targets else None
        prov = None
        if collect_provenance:
            prov = {
                "text_index": np.empty((0,), dtype=np.int64),
                "token_pos": np.empty((0,), dtype=np.int64),
                "token_id": np.empty((0,), dtype=np.int64),
                "next_token_id": np.empty((0,), dtype=np.int64),
            }
        return X, Y, proxy, Tt, prov

    X = torch.stack(xs, dim=0)
    Y = torch.stack(ys, dim=0)
    proxy = torch.tensor(proxies, dtype=torch.float32) if collect_attn_proxy else None
    Tt = torch.tensor(targets, dtype=torch.long) if collect_targets else None
    prov = None
    if collect_provenance:
        prov = {
            "text_index": np.asarray([p.text_index for p in provenance], dtype=np.int64),
            "token_pos": np.asarray([p.token_pos for p in provenance], dtype=np.int64),
            "token_id": np.asarray([p.token_id for p in provenance], dtype=np.int64),
            "next_token_id": np.asarray([p.next_token_id for p in provenance], dtype=np.int64),
        }
    return X, Y, proxy, Tt, prov


def save_lowrank_checkpoint(
    ckpt_dir: str,
    *,
    model_name: str,
    layer_from: int,
    rank: int,
    ridge: float,
    k_fit: int,
    use_sklearn: bool,
    X_anchor: torch.Tensor,
    U_lr: torch.Tensor,
    s_lr: torch.Tensor,
    V_lr: torch.Tensor,
    anchor_row_idx: Optional[np.ndarray] = None,
    anchor_neighbor_idx: Optional[np.ndarray] = None,
    train_provenance: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    ckpt = Path(ckpt_dir)
    ckpt.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "X_anchor": X_anchor.cpu(),
            "U_lr": U_lr.cpu(),
            "s_lr": s_lr.cpu(),
            "V_lr": V_lr.cpu(),
        },
        ckpt / "lowrank_tensors.pt",
    )

    meta = {
        "model_name": model_name,
        "layer_from": int(layer_from),
        "layer_to": int(layer_from + 1),
        "rank": int(rank),
        "ridge": float(ridge),
        "k_fit": int(k_fit),
        "use_sklearn": bool(use_sklearn),
        "num_anchors": int(X_anchor.shape[0]),
        "hidden_dim": int(X_anchor.shape[1]),
    }
    with open(ckpt / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    anchor_npz = {}
    if anchor_row_idx is not None:
        anchor_npz["anchor_row_idx"] = np.asarray(anchor_row_idx, dtype=np.int64)
    if anchor_neighbor_idx is not None:
        anchor_npz["anchor_neighbor_idx"] = np.asarray(anchor_neighbor_idx, dtype=np.int64)
    if train_provenance is not None and anchor_row_idx is not None:
        for key, arr in train_provenance.items():
            arr = np.asarray(arr)
            if arr.shape[0] == 0:
                continue
            anchor_npz[f"anchor_{key}"] = arr[anchor_row_idx]
    if anchor_npz:
        np.savez(ckpt / "anchors.npz", **anchor_npz)


def load_lowrank_checkpoint(ckpt_dir: str):
    ckpt = Path(ckpt_dir)
    tensors = torch.load(ckpt / "lowrank_tensors.pt", map_location="cpu")
    metadata = None
    meta_path = ckpt / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    anchors = None
    anchors_path = ckpt / "anchors.npz"
    if anchors_path.exists():
        with np.load(anchors_path) as z:
            anchors = {k: z[k] for k in z.files}
    return tensors, metadata, anchors

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="EleutherAI/pythia-70m")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--layer-from", type=int, default=5, help="use hs[layer_from] -> hs[layer_from+1]")

    # data
    ap.add_argument("--train-texts", type=int, default=2000)
    ap.add_argument("--test-texts", type=int, default=500)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--samples-per-text", type=int, default=12)
    ap.add_argument("--no-last-token", action="store_true")
    ap.add_argument("--batch-texts", type=int, default=4, help="texts per forward pass (reduced default for large models)")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--dtype", type=str, default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    ap.add_argument("--head-device", type=str, default="cpu", choices=["cpu", "cuda"], help="device for head-space metrics; cpu avoids extra GPU OOM")

    # diag PSD
    ap.add_argument("--anchors", type=int, default=2000)
    ap.add_argument("--k-fit", type=int, default=128)
    ap.add_argument("--psd", action="store_true", help="clamp a>=0")

    # Unitary
    ap.add_argument("--run-unitary", action="store_true", help="Evaluate unitary baselines (global + anchor NN/interp)")
    ap.add_argument("--center", action="store_true", help="Center vectors when fitting Procrustes")

    # Low Rank
    ap.add_argument("--run-lowrank", action="store_true", help="Evaluate local low-rank linear baseline")
    ap.add_argument("--rank", type=int, default=16, help="Rank r for low-rank linear map")
    ap.add_argument("--ridge", type=float, default=1e-2, help="Ridge lambda for local linear fit")
    ap.add_argument("--anchors-lr", type=int, default=300, help="Anchors for low-rank (keep small on laptop)")
    ap.add_argument("--save-lowrank-ckpt", type=str, default="", help="Directory to save low-rank anchors/checkpoint")
    ap.add_argument("--load-lowrank-ckpt", type=str, default="", help="Directory to load low-rank anchors/checkpoint")

    # interaction proxy (A): attention-based
    ap.add_argument("--collect-proxy", action="store_true",
                    help="Collect attention proxies per sampled token (entropy/top1/nonself) on TEST set")
    ap.add_argument("--proxy-attn-layer", type=int, default=-1,
                    help="Which attention layer index to use. -1 = infer from layer_from (default).")
    ap.add_argument("--proxy-only-test", action="store_true",
                    help="Only collect proxy on test set (default True behavior).")

    # head-space metrics (Top-K KL)
    ap.add_argument("--collect-targets", action="store_true",
                    help="Also collect teacher-forcing next-token targets for CE/KL metrics")
    # head / semantic metrics
    ap.add_argument("--head-topk", type=int, default=20)
    ap.add_argument("--head-temp", type=float, default=1.0)
    ap.add_argument("--head-batch", type=int, default=64)

    # interpolation
    ap.add_argument("--m-interp", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.07)

    # knn backend
    ap.add_argument("--use-sklearn", action="store_true")
    ap.add_argument(
        "--text-source",
        type=str,
        default="wikitext",
        choices=["wikitext", "tinystories", "openwebtext", "fineweb-edu", "c4"],
        help="Corpus used for text sampling",
    )

    ap.add_argument("--out", type=str, default="pythia_diag_metric1.npz")
    args = ap.parse_args()

    set_seed(args.seed)

    device = resolve_device(args.device)
    model_dtype = resolve_dtype(args.dtype, device)
    head_device = torch.device(args.head_device)

    print(f"[info] model={args.model}  seed={args.seed}  layer_from={args.layer_from}")
    print(f"[info] device={device}  model_dtype={dtype_name(model_dtype)}  head_device={head_device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    cfg = SampleConfig(
        seq_len=args.seq_len,
        token_samples_per_text=args.samples_per_text,
        include_last_token=(not args.no_last_token),
    )

    all_texts = load_real_texts(args.train_texts + args.test_texts, source=args.text_source, seed=args.seed)
    train_texts = all_texts[:args.train_texts]
    test_texts  = all_texts[args.train_texts:]

    # ----------------------------
    # collection
    # ----------------------------
    print("[info] collecting train pairs ...")
    if args.collect_proxy and not args.proxy_only_test:
        (X_tr, Y_tr, proxy_tr, Tt, prov_tr), train_batch_texts = collect_with_backoff(
            model, tokenizer, train_texts, cfg, device,
            layer_from=args.layer_from,
            batch_texts=args.batch_texts,
            collect_attn_proxy=True,
            collect_targets=args.collect_targets,
            collect_provenance=args.run_lowrank and bool(args.save_lowrank_ckpt),
        )
    else:
        (X_tr, Y_tr, proxy_tr, Tt, prov_tr), train_batch_texts = collect_with_backoff(
            model, tokenizer, train_texts, cfg, device,
            layer_from=args.layer_from,
            batch_texts=args.batch_texts,
            collect_attn_proxy=False,
            collect_targets=args.collect_targets,
            collect_provenance=args.run_lowrank and bool(args.save_lowrank_ckpt),
        )
        proxy_tr = None
    print(f"[info] train pairs: N={X_tr.shape[0]}  d={X_tr.shape[1]}")
    print("[info] collecting test pairs ...")

    # test collection: 반드시 targets_te를 받게
    (X_te, Y_te, proxy_te, T_te, _), test_batch_texts = collect_with_backoff(
        model, tokenizer, test_texts, cfg, device,
        layer_from=args.layer_from,
        batch_texts=min(args.batch_texts, train_batch_texts),
        collect_attn_proxy=args.collect_proxy,
        collect_targets=args.collect_targets,
        collect_provenance=False,
    )

    print(f"[info] test pairs:  N={X_te.shape[0]}  d={X_te.shape[1]}")

    # sanity: NN cosine from X_te to X_tr
    idx, sim = knn_cosine_torch(X_te[:1000], X_tr, k=1)
    print("[debug] NN cosine stats:",
          "min", float(sim.min()),
          "median", float(sim.median()),
          "max", float(sim.max()))
    print("[debug] fraction sim>0.999999:", float((sim[:, 0] > 0.999999).float().mean()))

    # ----------------------------
    # fit local models
    # ----------------------------
    print(f"[info] building anchors: A={min(args.anchors, X_tr.shape[0])}, k_fit={min(args.k_fit, X_tr.shape[0])}, psd={args.psd} ...")
    X_anchor, A_anchor = build_anchor_dictionary_diag(
        X_tr=X_tr,
        Y_tr=Y_tr,
        n_anchors=args.anchors,
        k_fit=args.k_fit,
        use_sklearn=args.use_sklearn,
        psd=args.psd,
    )

    print(f"[info] fitting global diagonal map (psd={args.psd}) ...")
    a_global = fit_diagonal_map(X_tr, Y_tr, psd=args.psd)

    U_global = None
    X_anchor_U, U_anchor = None, None

    if args.run_unitary:
        print("[info] (unitary) fitting global U ...")
        U_global = orthogonal_procrustes(X_tr, Y_tr, center=args.center)

        print(f"[info] (unitary) building anchors: A={min(args.anchors, X_tr.shape[0])}, k_fit={min(args.k_fit, X_tr.shape[0])} ...")
        X_anchor_U, U_anchor = build_anchor_dictionary_unitary(
            X_tr=X_tr,
            Y_tr=Y_tr,
            n_anchors=args.anchors,
            k_fit=args.k_fit,
            use_sklearn=args.use_sklearn,
            center=args.center,
        )

    # ----------------------------
    # eval
    # ----------------------------
    print("[info] evaluating Metric 1 (RelErr) ...")
    res = eval_diag(
        X_te=X_te,
        Y_te=Y_te,
        a_global=a_global,
        X_anchor=X_anchor,
        A_anchor=A_anchor,
        m_interp=args.m_interp,
        temperature=args.temp,
        use_sklearn=args.use_sklearn,

        # --- head metrics on/off는 collect_targets로 같이 켜도 됨 ---
        model=model,
        targets=T_te if args.collect_targets else None,
        add_head_metrics=args.collect_targets,
        head_topk=args.head_topk,
        head_temp=args.head_temp,
        head_batch=args.head_batch,
        head_device=head_device,
    )
    if args.run_unitary:
        res_u = eval_unitary(
            X_te=X_te, Y_te=Y_te,
            U_global=U_global,
            X_anchor=X_anchor_U, U_anchor=U_anchor,
        add_head_metrics=args.collect_targets,
        targets=T_te,
        model=model,
            m_interp=args.m_interp,
            temperature=args.temp,
            use_sklearn=args.use_sklearn,
        head_topk=args.head_topk,
        head_temp=args.head_temp,
        head_batch=256,
        head_device=head_device,  # cpu면 cpu, gpu면 cuda
        )

        res.update(res_u)

    if args.run_lowrank:
        anchor_row_idx = None
        anchor_neighbor_idx = None
        if args.load_lowrank_ckpt:
            print(f"[info] (lowrank) loading checkpoint from {args.load_lowrank_ckpt} ...")
            lr_tensors, lr_meta, lr_anchor_meta = load_lowrank_checkpoint(args.load_lowrank_ckpt)
            X_anchor_lr = lr_tensors["X_anchor"]
            U_lr = lr_tensors["U_lr"]
            s_lr = lr_tensors["s_lr"]
            V_lr = lr_tensors["V_lr"]
            if lr_anchor_meta is not None:
                anchor_row_idx = lr_anchor_meta.get("anchor_row_idx")
                anchor_neighbor_idx = lr_anchor_meta.get("anchor_neighbor_idx")
        else:
            print(f"[info] (lowrank) building anchors: A={min(args.anchors_lr, X_tr.shape[0])}, k_fit={min(args.k_fit, X_tr.shape[0])}, r={args.rank}, ridge={args.ridge} ...")
            X_anchor_lr, U_lr, s_lr, V_lr, anchor_row_idx_t, anchor_neighbor_idx_t = build_anchor_dictionary_lowrank(
                X_tr=X_tr,
                Y_tr=Y_tr,
                n_anchors=args.anchors_lr,
                k_fit=args.k_fit,
                use_sklearn=args.use_sklearn,
                rank=args.rank,
                ridge=args.ridge,
                return_metadata=True,
            )
            anchor_row_idx = anchor_row_idx_t.numpy()
            anchor_neighbor_idx = anchor_neighbor_idx_t.numpy()
            if args.save_lowrank_ckpt:
                save_lowrank_checkpoint(
                    args.save_lowrank_ckpt,
                    model_name=args.model,
                    layer_from=args.layer_from,
                    rank=args.rank,
                    ridge=args.ridge,
                    k_fit=args.k_fit,
                    use_sklearn=args.use_sklearn,
                    X_anchor=X_anchor_lr,
                    U_lr=U_lr,
                    s_lr=s_lr,
                    V_lr=V_lr,
                    anchor_row_idx=anchor_row_idx,
                    anchor_neighbor_idx=anchor_neighbor_idx,
                    train_provenance=prov_tr,
                )
                print(f"[info] (lowrank) saved checkpoint to {args.save_lowrank_ckpt}")

        res_lr = eval_lowrank_nn(
            X_te=X_te,
            Y_te=Y_te,
            X_anchor=X_anchor_lr,
            U_f=U_lr,
            s_f=s_lr,
            V_f=V_lr,
            use_sklearn=args.use_sklearn,
            model=model,
            targets=T_te if args.collect_targets else None,
            add_head_metrics=args.collect_targets,   # <- 또는 별도 플래그로 분리해도 됨
            head_topk=args.head_topk,
            head_temp=args.head_temp,
            head_batch=256,
            head_device=head_device,  # cpu면 cpu, gpu면 cuda
        )

        res.update(res_lr)

    # ----------------------------
    # summary prints
    # ----------------------------
    print("\n=== Metric 1 summary (lower is better) ===")
    for k in ["LOCAL_DIAGPSD", "B2_NN_DIAGPSD", "B1_GLOBAL_DIAGPSD", "B0_SCALE_ONLY"]:
        print(summarize(k, res[k]))
    if args.run_unitary:
        for k in ["LOCAL_INTERP_U", "B2_NN_ANCHOR_U", "B1_GLOBAL_U"]:
            print(summarize(k, res[k]))
    if args.run_lowrank:
        print(summarize("B2_NN_LR", res["B2_NN_LR"]))

    # ----------------------------
    # save
    # ----------------------------
    save_kwargs = dict(
        model=args.model,
        seed=args.seed,
        layer_from=args.layer_from,
        train_texts=args.train_texts,
        test_texts=args.test_texts,
        seq_len=args.seq_len,
        samples_per_text=args.samples_per_text,
        include_last_token=(not args.no_last_token),
        batch_texts=min(train_batch_texts, test_batch_texts),
        anchors=args.anchors,
        k_fit=args.k_fit,
        psd=args.psd,
        m_interp=args.m_interp,
        temperature=args.temp,
        use_sklearn=args.use_sklearn,
        run_unitary=args.run_unitary,
        run_lowrank=args.run_lowrank,
        rank=args.rank,
        ridge=args.ridge,
        anchors_lr=args.anchors_lr,
        save_lowrank_ckpt=args.save_lowrank_ckpt,
        load_lowrank_ckpt=args.load_lowrank_ckpt,
        text_source=args.text_source,
        **res,
    )

    # store proxies (aligned with X_te/Y_te sample order)
    # proxy columns: [entropy_norm, top1_mass, nonself_mass]
    if proxy_te is not None:
        save_kwargs["proxy_te"] = proxy_te.numpy()
    if proxy_tr is not None:
        save_kwargs["proxy_tr"] = proxy_tr.numpy()

    np.savez(args.out, **save_kwargs)
    print(f"\n[info] saved: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()


