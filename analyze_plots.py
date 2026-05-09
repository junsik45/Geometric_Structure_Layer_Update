#!/usr/bin/env python
import os, glob, re, json
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from collections import defaultdict
from scipy.stats import spearmanr
from typing import Optional


# =========================
# CONFIG
# =========================
BASE = os.path.expanduser("./results_v2")
OUTDIR = os.path.join(BASE, "_plots_v2")
os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 18,
    "figure.figsize": (6, 4),
    "axes.grid": True,
})

# =========================
# DATA STRUCTURE
# =========================
@dataclass
class RunInfo:
    model: str
    layer: int
    k: int
    mode: str
    rank: int | None
    seed: int
    path: str


# =========================
# PARSING
# =========================

def parse_run_info(path):
    parts = path.split(os.sep)

    # seed
    m = re.search(r"seed(\d+)\.npz$", path)
    if m is None:
        return None
    seed = int(m.group(1))

    # layer
    layer = None
    for p in parts:
        m = re.match(r"L(\d+)$", p)
        if m:
            layer = int(m.group(1))
            break
    if layer is None:
        return None

    # k
    k = None
    for p in parts:
        m = re.match(r"k(\d+)$", p)
        if m:
            k = int(m.group(1))
            break
    if k is None:
        return None

    # mode + rank
    if "diag" in parts:
        mode, rank = "diag", None
    elif "unitary" in parts:
        mode, rank = "unitary", None
    else:
        rpart = next((p for p in parts if re.match(r"r(\d+)$", p)), None)
        if rpart is None:
            return None
        mode = "lr"
        rank = int(re.match(r"r(\d+)$", rpart).group(1))

    # model (핵심 수정)
    rel = os.path.relpath(path, BASE).split(os.sep)

    model = next(
        (
            p for p in rel
            if p == "distilgpt2"
            or p.startswith("EleutherAI_")
            or p.startswith("state-spaces_")
        ),
        None
    )
    if model is None:
        return None

    return RunInfo(model, layer, k, mode, rank, seed, path)
def collect_runs(
    mode_filter: Optional[str] = None,
    rank_filter: Optional[int] = None,
    k_filter: Optional[int] = None,
    layer_filter: Optional[int] = None,
    model_filter: Optional[str] = None,
):
    rows = []
    for path in glob.glob(os.path.join(BASE, "**", "*seed*.npz"), recursive=True):
        info = parse_run_info(path)
        if info is None:
            continue

        if mode_filter is not None and info.mode != mode_filter:
            continue
        if rank_filter is not None and info.rank != rank_filter:
            continue
        if k_filter is not None and info.k != k_filter:
            continue
        if layer_filter is not None and info.layer != layer_filter:
            continue
        if model_filter is not None and info.model != model_filter:
            continue

        rows.append(info)

    return rows

# =========================
# IO
# =========================
def load_npz(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


# =========================
# METRICS
# =========================
def get_metric_pair(d, mode):
    if mode == "diag":
        xk, yk = "B2_NN_DIAGPSD", "KL_TOPK__B2_NN_DIAGPSD"
    elif mode == "lr":
        xk, yk = "B2_NN_LR", "KL_TOPK__B2_NN_LR"
    elif mode == "unitary":
        xk, yk = "LOCAL_INTERP_U", "KL_TOPK__LOCAL_INTERP_U"
    else:
        return None

    if xk not in d or yk not in d:
        return None

    x = np.asarray(d[xk]).ravel().astype(np.float64)
    y = np.asarray(d[yk]).ravel().astype(np.float64)

    n = min(len(x), len(y))
    x, y = x[:n], y[:n]

    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return None

    return x[m], y[m], xk, yk


def spearman(x, y):
    rho, p = spearmanr(x, y)
    return float(rho), float(p), int(len(x))


# =========================
# BUILD TABLE
# =========================
def build_table(runs):
    rows = []

    for run in runs:
        d = load_npz(run.path)
        pair = get_metric_pair(d, run.mode)
        if pair is None:
            continue

        x, y, xk, yk = pair
        rho, p, n = spearman(x, y)

        rows.append({
            "model": run.model,
            "layer": run.layer,
            "k": run.k,
            "mode": run.mode,
            "rank": run.rank,
            "seed": run.seed,
            "rho": rho,
            "p": p,
            "n": n,
            "path": run.path,
        })

    return rows


# =========================
# AGGREGATION
# =========================
def aggregate(rows, keys=("model",)):
    g = defaultdict(list)

    for r in rows:
        key = tuple(r[k] for k in keys)
        g[key].append(r["rho"])

    out = []
    for key, vals in g.items():
        vals = np.array(vals)
        d = dict(zip(keys, key))
        d["mean"] = float(vals.mean())
        d["std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out.append(d)

    return out


# =========================
# FIGURE A: MODEL BAR
# =========================
def figure_model_bar(rows):
    stats = aggregate(rows, ("model",))

    order = [
        "distilgpt2",
        "state-spaces_mamba-130m-hf",
        "state-spaces_mamba-370m-hf",
        "EleutherAI_pythia-70m",
        "EleutherAI_pythia-410m",
        "EleutherAI_pythia-1b",
        "EleutherAI_pythia-1.4b",
    ]

    data = {r["model"]: r for r in stats}

    xs, ys, es, labels = [], [], [], []

    for i, m in enumerate(order):
        if m not in data:
            continue
        xs.append(i)
        ys.append(data[m]["mean"])
        es.append(data[m]["std"])
        labels.append(m.replace("EleutherAI_", "").replace("state-spaces_", ""))

    plt.figure(figsize=(8, 4))
    plt.bar(xs, ys, yerr=es, capsize=4)
    plt.xticks(xs, labels, rotation=20)
    plt.ylabel("Spearman ρ")
    #plt.title("Residual vs Output Alignment")
    plt.tight_layout()

    out = os.path.join(OUTDIR, "figA_model_bar.pdf")
    plt.savefig(out)
    print("[saved]", out)


# =========================
# FIGURE B: SCATTER
# =========================
def select_best(rows, model, mode="lr"):
    cand = [r for r in rows if r["model"] == model and r["mode"] == mode]
    if not cand:
        return None
    return max(cand, key=lambda r: r["rho"])


def figure_scatter(rows, model="EleutherAI_pythia-1b"):
    best = select_best(rows, model)
    if best is None:
        print("no scatter candidate")
        return

    d = load_npz(best["path"])
    pair = get_metric_pair(d, best["mode"])
    if pair is None:
        return

    x, y, _, _ = pair

    if len(x) > 30000:
        idx = np.random.choice(len(x), 30000, replace=False)
        x, y = x[idx], y[idx]

    plt.figure()
    plt.scatter(x, y, s=6, alpha=0.25)
    plt.xlabel("Residual error")
    plt.ylabel("Output deviation (KL)")
    #plt.title(f"{model} L={best['layer']} ρ={best['rho']:.3f}")
    plt.tight_layout()

    out = os.path.join(OUTDIR, "figB_scatter.pdf")
    plt.savefig(out)
    print("[saved]", out)


# =========================
# FIGURE C: LAYER LINE
# =========================
def figure_layer_line(rows, model):
    filt = [r for r in rows if r["model"] == model and r["mode"] == "lr"]

    g = defaultdict(list)
    for r in filt:
        g[r["layer"]].append(r["rho"])

    layers = sorted(g.keys())
    means = [np.mean(g[L]) for L in layers]

    plt.figure()
    plt.plot(layers, means, marker="o")
    plt.xlabel("Layer")
    plt.ylabel("Spearman ρ")
    #plt.title(f"{model} layer-wise alignment")
    plt.tight_layout()

    out = os.path.join(OUTDIR, f"figC_layer_{model}.pdf")
    plt.savefig(out)
    print("[saved]", out)

def _get_array_safe(d, key):
    if key not in d:
        return None
    return np.asarray(d[key]).astype(np.float64).ravel()


def figure_layer_residual_multimethod(
    runs,
    model="EleutherAI_pythia-410m",
    k=64,
    rank=64,
    outdir=OUTDIR,
    use_median=False,
):
    """
    Fig D:
    layer vs residual error
    multi-method lines: diag / lr / unitary
    """

    # -------------------------
    # metric mapping
    # -------------------------
    METHOD_KEYS = {
        "diag": "B2_NN_DIAGPSD",
        "lr": "B2_NN_LR",
        "unitary": "LOCAL_INTERP_U",
    }

    # -------------------------
    # collect
    # -------------------------
    data = {
        "diag": defaultdict(list),
        "lr": defaultdict(list),
        "unitary": defaultdict(list),
    }

    for r in runs:
        if r.model != model:
            continue
        if r.k != k:
            continue

        if r.mode == "lr" and r.rank != rank:
            continue

        if r.mode not in METHOD_KEYS:
            continue

        d = load_npz(r.path)
        key = METHOD_KEYS[r.mode]

        arr = _get_array_safe(d, key)
        if arr is None:
            continue

        data[r.mode][r.layer].append(arr)

    # -------------------------
    # aggregate
    # -------------------------
    stats = {}

    for mode, layers_dict in data.items():
        stats[mode] = {}

        for L, arrs in layers_dict.items():
            x = np.concatenate(arrs)

            if len(x) < 5:
                continue

            if use_median:
                center = np.median(x)
            else:
                center = np.mean(x)

            stats[mode][L] = {
                "center": center,
                "p10": np.quantile(x, 0.1),
                "p90": np.quantile(x, 0.9),
            }

    # -------------------------
    # plotting
    # -------------------------
    plt.figure(figsize=(6, 4))

    STYLE = {
        "diag": dict(linestyle="-", marker="o", label="DiagPSD"),
        "lr": dict(linestyle="-", marker="s", label=f"Low-rank (r={rank})"),
        "unitary": dict(linestyle="--", marker="^", label="Unitary"),
    }

    for mode, layer_stats in stats.items():
        if not layer_stats:
            continue

        layers = sorted(layer_stats.keys())
        y = [layer_stats[L]["center"] for L in layers]
        ylo = [layer_stats[L]["p10"] for L in layers]
        yhi = [layer_stats[L]["p90"] for L in layers]

        style = STYLE[mode]

        plt.plot(layers, y, **style)
        plt.fill_between(layers, ylo, yhi, alpha=0.2)

    plt.xlabel("Layer")
    plt.ylabel("Residual error")
    #plt.title(f"{model}: layer-wise residual error")
    plt.legend()
    plt.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"figD_layer_residual_{model}.pdf")
    plt.savefig(out)
    print("[saved]", out)

MODEL_CONFIGS = {
    "distilgpt2": {"k":64, "rank":64},
    "state-spaces_mamba-130m-hf": {"k":64, "rank":64},
    "state-spaces_mamba-370m-hf": {"k":64, "rank":64},
    "EleutherAI_pythia-70m":  {"k": 64,  "rank": 64},
    "EleutherAI_pythia-410m": {"k": 64,  "rank": 64},
    "EleutherAI_pythia-1b":   {"k": 128, "rank": 64},
    "EleutherAI_pythia-1.4b": {"k": 128, "rank": 128},
}
def collect_runs_for_model(model: str, k: int, rank: int):
    rows = []

    # low-rank
    rows.extend(collect_runs(
        mode_filter="lr",
        rank_filter=rank,
        k_filter=k,
        model_filter=model,
    ))

    # diag
    rows.extend(collect_runs(
        mode_filter="diag",
        k_filter=k,
        model_filter=model,
    ))

    # unitary
    rows.extend(collect_runs(
        mode_filter="unitary",
        k_filter=k,
        model_filter=model,
    ))

    return rows
def collect_all_paper_runs():
    all_runs = []
    for model, cfg in MODEL_CONFIGS.items():
        model_runs = collect_runs_for_model(
            model=model,
            k=cfg["k"],
            rank=cfg["rank"],
        )
        all_runs.extend(model_runs)
    return all_runs

# =========================
# MAIN
# =========================
def main():
    print("[debug] raw npz count:", len(glob.glob(os.path.join(BASE, "**", "*.npz"), recursive=True)))

    raw = collect_runs()
    print("[debug] parsed runs:", len(raw))
    print("[debug] first parsed:", raw[:5])

    runs = collect_all_paper_runs()
    print("[debug] selected paper runs:", len(runs))
    print("[debug] first selected:", runs[:5])

    rows = build_table(runs)
    print("[debug] rows:", len(rows))
    print("[debug] first rows:", rows[:5])

    print("[1] collecting runs...")
    runs = collect_all_paper_runs()
    print("[2] building table...")
    rows = build_table(runs)

    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(rows, f, indent=2)

    print("[3] plotting figures...")
    figure_model_bar(rows)
    figure_scatter(rows)
    figure_layer_line(rows, "EleutherAI_pythia-70m")
    figure_layer_residual_multimethod(
        runs,
        model="EleutherAI_pythia-1.4b",
        k=128,
        rank=128,
    )

    print("done.")


if __name__ == "__main__":
    main()
