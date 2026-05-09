#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 18,
    "figure.figsize": (6, 4),
    "axes.grid": True,
})
def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def load_inputs(summary_json: str, rows_csv: str, metrics_npz: str):
    with open(summary_json, "r") as f:
        summary = json.load(f)

    rows = pd.read_csv(rows_csv)
    metrics = np.load(metrics_npz)

    return summary, rows, metrics


def finite_series(df: pd.DataFrame, col: str) -> np.ndarray:
    arr = df[col].to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def save_overlay_hist(
    a: np.ndarray,
    b: np.ndarray,
    label_a: str,
    label_b: str,
    xlabel: str,
    title: str,
    outpath: str,
    bins: int = 50,
    xlim: tuple[float, float] | None = None,
) -> None:
    plt.figure(figsize=(5.8, 4.0))
    plt.hist(a, bins=bins, alpha=0.6, density=True, label=label_a)
    plt.hist(b, bins=bins, alpha=0.6, density=True, label=label_b)
    plt.xlabel(xlabel)
    plt.ylabel("Density")
    #plt.title(title)
    if xlim is not None:
        plt.xlim(*xlim)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()


def save_summary_barplot(summary: dict, outpath: str) -> None:
    labels = ["Full", "Residual"]

    abs_cos_mean = [
        summary["abs_cos_full_tok"]["mean"],
        summary["abs_cos_resid_tok"]["mean"],
    ]
    abs_cos_p10 = [
        summary["abs_cos_full_tok"]["p10"],
        summary["abs_cos_resid_tok"]["p10"],
    ]
    abs_cos_p90 = [
        summary["abs_cos_full_tok"]["p90"],
        summary["abs_cos_resid_tok"]["p90"],
    ]

    angle_mean = [
        summary["angle_full_tok_deg"]["mean"],
        summary["angle_resid_tok_deg"]["mean"],
    ]
    angle_p10 = [
        summary["angle_full_tok_deg"]["p10"],
        summary["angle_resid_tok_deg"]["p10"],
    ]
    angle_p90 = [
        summary["angle_full_tok_deg"]["p90"],
        summary["angle_resid_tok_deg"]["p90"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))

    yerr_abs = np.array([
        np.array(abs_cos_mean) - np.array(abs_cos_p10),
        np.array(abs_cos_p90) - np.array(abs_cos_mean),
    ])
    axes[0].bar(labels, abs_cos_mean)
    axes[0].errorbar(labels, abs_cos_mean, yerr=yerr_abs, fmt="none", capsize=4)
    axes[0].set_ylabel("Absolute cosine")
    #axes[0].set_title("Alignment to tokenwise update")
    axes[0].set_ylim(0, 1.05)

    yerr_ang = np.array([
        np.array(angle_mean) - np.array(angle_p10),
        np.array(angle_p90) - np.array(angle_mean),
    ])
    axes[1].bar(labels, angle_mean)
    axes[1].errorbar(labels, angle_mean, yerr=yerr_ang, fmt="none", capsize=4)
    axes[1].set_ylabel("Angle (deg)")
    #axes[1].set_title("Angular deviation")
    axes[1].set_ylim(0, 90)

    plt.tight_layout()
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()


def save_subspace_bars(summary: dict, outpath: str) -> None:
    sub = summary["subspace_summary"]
    ks = [k for k in ["top1", "top4", "top8"] if k in sub]
    x = np.arange(len(ks))
    w = 0.24

    full_means = [sub[k]["frac_full"]["mean"] for k in ks]
    tok_means = [sub[k]["frac_tok"]["mean"] for k in ks]
    resid_means = [sub[k]["frac_resid"]["mean"] for k in ks]

    plt.figure(figsize=(6.2, 4.0))
    plt.bar(x - w, full_means, width=w, label="Full update")
    plt.bar(x, tok_means, width=w, label="Tokenwise update")
    plt.bar(x + w, resid_means, width=w, label="Residual")
    plt.xticks(x, [k.replace("top", "Top-") for k in ks])
    plt.ylabel("Projection fraction")
    plt.ylim(0, 1.05)
    #plt.title("Projection onto dominant tokenwise subspace")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()


def save_subspace_boxplots(rows: pd.DataFrame, outpath: str) -> None:
    # Only include the columns that actually exist.
    triplets = []
    for k in ["top1", "top4", "top8"]:
        cf = f"frac_full_{k}"
        ct = f"frac_tok_{k}"
        cr = f"frac_resid_{k}"
        if all(c in rows.columns for c in [cf, ct, cr]):
            triplets.append((k, cf, ct, cr))

    if not triplets:
        return

    fig, axes = plt.subplots(1, len(triplets), figsize=(4.2 * len(triplets), 4.0), sharey=True)
    if len(triplets) == 1:
        axes = [axes]

    for ax, (k, cf, ct, cr) in zip(axes, triplets):
        data = [
            finite_series(rows, cf),
            finite_series(rows, ct),
            finite_series(rows, cr),
        ]
        ax.boxplot(data, showfliers=False, widths=0.6)
        ax.set_xticklabels(["Full", "Tok", "Resid"])
        #ax.set_title(k.replace("top", "Top-"))
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Projection fraction")

    #fig.suptitle("Subspace projection distributions")
    plt.tight_layout()
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()


def print_key_numbers(summary: dict) -> None:
    print("[key geometric numbers]")
    print(
        f"abs cos: full={summary['abs_cos_full_tok']['mean']:.4f}, "
        f"resid={summary['abs_cos_resid_tok']['mean']:.4f}"
    )
    print(
        f"angle: full={summary['angle_full_tok_deg']['mean']:.2f} deg, "
        f"resid={summary['angle_resid_tok_deg']['mean']:.2f} deg"
    )
    print(
        f"frac angle > 60 deg: full={summary['frac_angle_full_gt_60deg']:.4f}, "
        f"resid={summary['frac_angle_resid_gt_60deg']:.4f}"
    )
    print(
        f"signed cos mean: full={summary['signed_cos_full_tok']['mean']:.4f}, "
        f"resid={summary['signed_cos_resid_tok']['mean']:.4f}"
    )
    print(
        f"frac signed cos negative: full={summary['frac_signed_cos_full_negative']:.4f}, "
        f"resid={summary['frac_signed_cos_resid_negative']:.4f}"
    )
    if "subspace_summary" in summary:
        for k in ["top1", "top4", "top8"]:
            if k in summary["subspace_summary"]:
                s = summary["subspace_summary"][k]
                print(
                    f"{k}: full={s['frac_full']['mean']:.4f}, "
                    f"tok={s['frac_tok']['mean']:.4f}, "
                    f"resid={s['frac_resid']['mean']:.4f}"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=str,
        default="runs/pythia70m_L5_localmlp",
        help="Directory containing tangential_summary.json, tangential_rows.csv, tangential_metrics.npz",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output directory for plots. Defaults to <run-dir>/plots",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    outdir = Path(args.outdir) if args.outdir is not None else run_dir / "plots"
    ensure_dir(outdir)

    summary_json = run_dir / "tangential_summary.json"
    rows_csv = run_dir / "tangential_rows.csv"
    metrics_npz = run_dir / "tangential_metrics.npz"

    summary, rows, metrics = load_inputs(summary_json, rows_csv, metrics_npz)
    print_key_numbers(summary)

    # Histograms from per-point rows.
    save_overlay_hist(
        finite_series(rows, "abs_cos_full_tok"),
        finite_series(rows, "abs_cos_resid_tok"),
        label_a="Full update",
        label_b="Residual",
        xlabel="Absolute cosine to tokenwise update",
        title="Alignment strength",
        outpath=str(outdir / "fig_geom_alignment_hist.pdf"),
        bins=50,
        xlim=(0, 1),
    )

    save_overlay_hist(
        finite_series(rows, "angle_full_tok_deg"),
        finite_series(rows, "angle_resid_tok_deg"),
        label_a="Full update",
        label_b="Residual",
        xlabel="Angle to tokenwise update (deg)",
        title="Angular deviation",
        outpath=str(outdir / "fig_geom_angle_hist.pdf"),
        bins=50,
        xlim=(0, 90),
    )

    save_overlay_hist(
        finite_series(rows, "signed_cos_full_tok"),
        finite_series(rows, "signed_cos_resid_tok"),
        label_a="Full update",
        label_b="Residual",
        xlabel="Signed cosine to tokenwise update",
        title="Signed directional bias",
        outpath=str(outdir / "fig_geom_signed_cos_hist.pdf"),
        bins=60,
        xlim=(-1, 1),
    )

    # Summary-style compact panels.
    save_summary_barplot(summary, str(outdir / "fig_geom_alignment_summary.pdf"))
    save_subspace_bars(summary, str(outdir / "fig_geom_subspace_bars.pdf"))
    save_subspace_boxplots(rows, str(outdir / "fig_geom_subspace_box.pdf"))

    print("\n[done] wrote plots to:")
    for p in sorted(outdir.glob("*.pdf")):
        print(f"  {p}")


if __name__ == "__main__":
    main()
