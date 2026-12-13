"""Directed VT multi-environment scaling plot vs. Newton/Warp BVH and HashGrid (paper §6).

Run from anywhere:
    python3 paper/figures/src/plot_directed_vt_scaling.py

Reads bench/directed_vt/results/scaling_rtx_pro_6000.csv and writes
paper/figures/directed_vt_scaling.pdf (and .png preview).
"""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import figstyle  # noqa: E402

figstyle.apply()
plt = figstyle.plt

CSV_PATH = ROOT / "bench/directed_vt/results/scaling_rtx_pro_6000.csv"
OUT_PDF = ROOT / "paper/figures/directed_vt_scaling.pdf"
OUT_PNG = ROOT / "paper/figures/directed_vt_scaling.png"

SERIES = [
    ("fcd_directed_meshlet_mask", "Directed STNC-Meshlet + AABB mask", "#007660", "-",  "o", 1.8),
    ("fcd_directed_meshlet",      "Directed STNC-Meshlet (s=6)",       "#00a887", "--", "s", 1.4),
    ("fcd_directed_bvh8",         "Directed BVH8 (VT-only)",           "#165aab", "-",  "^", 1.6),
    ("fcd_general_bvh8",          "General BVH8 (mega-mesh)",          "#7b61ff", ":",  "D", 1.4),
    ("warp_bvh",                  "Newton / Warp wp.Mesh BVH (graph)", "#be4e13", "-",  "v", 1.6),
    ("warp_hashgrid",             "Newton / Warp wp.HashGrid",         "#777777", "--", "x", 1.5),
]

WORLDS = [1, 4, 16, 32, 64, 128, 256, 512, 1024]


def load_data():
    rows = {}
    with CSV_PATH.open() as f:
        for r in csv.DictReader(f):
            rows[(r["method"], int(r["worlds"]))] = (
                float(r["batch_ms"]),
                float(r["world_steps_per_s"]) / 1000.0,  # k world-steps / s
            )
    return rows


def main():
    data = load_data()
    fig, axes = plt.subplots(
        1, 2,
        figsize=(figstyle.TEXT_IN, 2.55),
        gridspec_kw={"wspace": 0.24},
    )

    ax_ms, ax_tp = axes
    for key, label, color, ls, marker, lw in SERIES:
        ys_ms = [data[(key, w)][0] for w in WORLDS]
        ys_tp = [data[(key, w)][1] for w in WORLDS]
        ax_ms.plot(WORLDS, ys_ms, label=label, color=color, linestyle=ls,
                   marker=marker, markersize=3.8, linewidth=lw)
        ax_tp.plot(WORLDS, ys_tp, label=label, color=color, linestyle=ls,
                   marker=marker, markersize=3.8, linewidth=lw)

    for ax, title, ylabel, panel in [
        (ax_ms, "Batch GPU latency (lower is better)", "Batch GPU time (ms / step)", "(a)"),
        (ax_tp, "Aggregate throughput (higher is better)", "Throughput (k world-steps / s)", "(b)"),
    ]:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 4, 16, 64, 256, 1024])
        ax.set_xticklabels(["1", "4", "16", "64", "256", "1,024"])
        ax.set_xlabel("Parallel worlds $W$")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{panel} {title}", loc="left", fontsize=8.5, fontweight="bold", pad=5)
        ax.grid(True, which="major", linestyle="-", linewidth=0.4, alpha=0.35)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.3, alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_ms.set_ylim(0.015, 160)
    ax_tp.set_ylim(5, 4500)

    # Concise callout annotations at W = 1,024
    ax_ms.annotate(
        "69$\\times$ faster\nvs. Warp BVH",
        xy=(1024, 0.56), xytext=(280, 0.032),
        fontsize=6.8, color="#007660", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#007660", lw=0.8),
        ha="center",
    )
    ax_ms.annotate(
        "127$\\times$ vs.\nHashGrid",
        xy=(1024, 76.8), xytext=(180, 52.0),
        fontsize=6.6, color="#555555",
        arrowprops=dict(arrowstyle="->", color="#777777", lw=0.8),
        ha="center",
    )
    ax_tp.annotate(
        "1.81M w-steps/s\npeak (256w)",
        xy=(256, 1807.4), xytext=(28, 1950),
        fontsize=6.8, color="#007660", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#007660", lw=0.8),
        ha="center",
    )
    ax_tp.annotate(
        "bucket saturation\n(3.96M tris)",
        xy=(1024, 13.3), xytext=(220, 7.6),
        fontsize=6.5, color="#555555",
        arrowprops=dict(arrowstyle="->", color="#777777", lw=0.8),
        ha="center",
    )

    handles, labels = ax_ms.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.04),
        ncol=3, frameon=False, fontsize=7.0,
        columnspacing=1.0, handlelength=2.0,
    )
    fig.subplots_adjust(top=0.78, bottom=0.18, left=0.09, right=0.98)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight", pad_inches=0.04)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
