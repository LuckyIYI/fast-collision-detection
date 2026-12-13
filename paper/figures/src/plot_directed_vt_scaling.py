"""Directed VT multi-environment scaling plot vs. Warp Mesh BVH and HashGrid (paper §6).

Run from anywhere:
    python3 paper/figures/src/plot_directed_vt_scaling.py

Reads bench/directed_vt/results/scaling_rtx_pro_6000.csv and writes
paper/figures/directed_vt_scaling.pdf (and .png preview).
All callout values and target coordinates are derived directly from the CSV.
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
    ("fcd_directed_meshlet_mask", "Directed STNC-Meshlet + mask (Top-4)",          "#007660", "-",  "o", 1.8),
    ("fcd_directed_meshlet",      "Directed STNC-Meshlet (Top-4)",                 "#00a887", "--", "s", 1.3),
    ("fcd_directed_bvh8",         "Directed BVH8 (Top-4)",                         "#165aab", "-",  "^", 1.5),
    ("fcd_general_bvh8",          "General BVH8 (mega-mesh, Top-4)",               "#7b61ff", ":",  "D", 1.3),
    ("warp_bvh_packed_mask",      "Warp Mesh BVH (packed single-refit + mask, Top-1)", "#e07a16", "-", "P", 1.5),
    ("warp_bvh_per_world_mask",   "Warp Mesh BVH (per-world refit + mask, Top-1)", "#be4e13", "--", "v", 1.4),
    ("warp_hashgrid_mask",        "Warp HashGrid (batched centroid + mask, Top-1)", "#666666", "-.", "x", 1.4),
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
        figsize=(figstyle.TEXT_IN, 2.65),
        gridspec_kw={"wspace": 0.24},
    )

    ax_ms, ax_tp = axes
    for key, label, color, ls, marker, lw in SERIES:
        ys_ms = [data[(key, w)][0] for w in WORLDS]
        ys_tp = [data[(key, w)][1] for w in WORLDS]
        ax_ms.plot(WORLDS, ys_ms, label=label, color=color, linestyle=ls,
                   marker=marker, markersize=3.6, linewidth=lw)
        ax_tp.plot(WORLDS, ys_tp, label=label, color=color, linestyle=ls,
                   marker=marker, markersize=3.6, linewidth=lw)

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

    ax_ms.set_ylim(0.015, 110)
    ax_tp.set_ylim(5, 4800)

    # Derive all callout numbers and target coordinates directly from CSV rows.
    w_max = WORLDS[-1]
    fcd_ms = data[("fcd_directed_meshlet_mask", w_max)][0]
    packed_ms = data[("warp_bvh_packed_mask", w_max)][0]
    perw_ms = data[("warp_bvh_per_world_mask", w_max)][0]
    hg_ms = data[("warp_hashgrid_mask", w_max)][0]

    sp_packed = packed_ms / fcd_ms
    sp_perw = perw_ms / fcd_ms
    sp_hg = hg_ms / fcd_ms

    peak_w, peak_tp_k = max(
        ((w, data[("fcd_directed_meshlet_mask", w)][1]) for w in WORLDS),
        key=lambda item: item[1],
    )

    ax_ms.annotate(
        f"{sp_packed:.1f}$\\times$ vs. packed BVH\n({sp_hg:.1f}$\\times$ vs. HashGrid)",
        xy=(w_max, fcd_ms),
        xytext=(w_max / 2.6, fcd_ms * 0.042),
        fontsize=6.4, color="#007660", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#007660", lw=0.8),
        ha="center",
    )
    ax_ms.annotate(
        f"{sp_perw:.0f}$\\times$ vs.\nper-world refit",
        xy=(w_max, perw_ms),
        xytext=(w_max / 9.0, perw_ms * 0.85),
        fontsize=6.4, color="#be4e13",
        arrowprops=dict(arrowstyle="->", color="#be4e13", lw=0.8),
        ha="center",
    )
    ax_tp.annotate(
        f"{peak_tp_k / 1000.0:.2f}M w-steps/s\npeak ({peak_w}w)",
        xy=(peak_w, peak_tp_k),
        xytext=(peak_w / 10.0, peak_tp_k * 1.12),
        fontsize=6.6, color="#007660", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#007660", lw=0.8),
        ha="center",
    )

    handles, labels = ax_ms.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.07),
        ncol=2, frameon=False, fontsize=6.6,
        columnspacing=1.0, handlelength=2.0,
    )
    fig.subplots_adjust(top=0.73, bottom=0.17, left=0.09, right=0.98)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight", pad_inches=0.04)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
