#!/usr/bin/env python3
"""Fig. particles-saturation: 3D particle density x K saturation & speedup (Section 6, bench/particles).

Reads committed saturation CSVs from bench/particles/results/{m5,rtx_a6000}/saturation.csv,
cross-checks key table rows against paper/sections/06_evaluation.tex, and writes a 2-panel
vector PDF matching the shared ACM TOG style:
  (a) STNC all-pairs recall vs. exact Top-K capacity ceiling sum_i min(K, d_i) / sum_i d_i
  (b) Speedup over exact grid-hash across Apple M5 (Metal) and NVIDIA RTX A6000 (CUDA)

  python3 paper/figures/src/plot_particles_saturation.py
  python3 paper/figures/src/plot_particles_saturation.py --png /tmp/particles_saturation.png
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # keep paper/figures/src free of __pycache__
SRC_DIR = Path(__file__).resolve().parent
PAPER_DIR = SRC_DIR.parent.parent
REPO_ROOT = PAPER_DIR.parent
sys.path.insert(0, str(SRC_DIR))

import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


def load_saturation(path: Path) -> dict[int, list[dict[str, float]]]:
    by_k: dict[int, list[dict[str, float]]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["invalid"]) != 0:
                raise ValueError(f"Non-zero invalid count in {path}: {row}")
            k = int(row["K"])
            by_k.setdefault(k, []).append({
                "deg": float(row["actual_deg"]),
                "speedup": float(row["speedup"]),
                "crit": float(row["crit_recall"]),
                "all_exact": float(row["all_recall_exact_kcap"]),
                "all_stnc": float(row["all_recall_stnc"]),
            })
    for k in by_k:
        by_k[k].sort(key=lambda r: r["deg"])
    return by_k


def verify_against_tex(repo: Path, m5: dict[int, list[dict[str, float]]], a6000: dict[int, list[dict[str, float]]]) -> None:
    tex06 = (repo / "paper/sections/06_evaluation.tex").read_text()
    checks = [
        f"{m5[4][-1]['speedup']:.2f}$\\times$",
        f"{a6000[4][-1]['speedup']:.2f}$\\times$",
        f"{m5[16][-1]['speedup']:.2f}$\\times$",
        f"{a6000[32][-1]['speedup']:.2f}$\\times$",
        f"{m5[32][-1]['all_exact']:.1f}\\%",
    ]
    for token in checks:
        if token not in tex06:
            raise ValueError(f"Saturation table mismatch vs 06_evaluation.tex: missing {token!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER_DIR / "figures/particles_saturation.pdf"))
    ap.add_argument("--png", default=None, help="also write a PNG preview")
    args = ap.parse_args()

    figstyle.apply()

    m5 = load_saturation(REPO_ROOT / "bench/particles/results/m5/saturation.csv")
    a6000 = load_saturation(REPO_ROOT / "bench/particles/results/rtx_a6000/saturation.csv")
    verify_against_tex(REPO_ROOT, m5, a6000)

    ks = [4, 8, 16, 32]
    max_crit_diff = max(
        abs(a["crit"] - b["crit"])
        for k in ks
        for a, b in zip(m5[k], a6000[k])
    )
    max_exact_diff = max(
        abs(a["all_exact"] - b["all_exact"])
        for k in ks
        for a, b in zip(m5[k], a6000[k])
    )
    print(f"Verified 24 cells (Invalid == 0): max M5 vs A6000 crit diff = {max_crit_diff:.3f} pp, exact K-cap diff = {max_exact_diff:.3f} pp")

    series_style = {
        4:  {"color": figstyle.ORANGE, "marker": "o"},
        8:  {"color": figstyle.BLUE,   "marker": "s"},
        16: {"color": figstyle.AQUA,   "marker": "^"},
        32: {"color": figstyle.INK,    "marker": "D"},
    }

    fig, (ax_cap, ax_spd) = plt.subplots(
        1, 2,
        figsize=(figstyle.TEXT_IN, 2.35),
        gridspec_kw={"wspace": 0.28},
    )

    xticks = [2, 8, 12, 20, 30]

    # (a) All-pairs recall vs exact Top-K capacity ceiling + end-point critical recall callouts
    crit_y_offsets = {4: 0.0, 8: 0.0, 16: 0.0, 32: -1.5}
    for k in ks:
        st = series_style[k]
        xs = [r["deg"] for r in m5[k]]
        y_ex = [r["all_exact"] for r in m5[k]]
        y_st = [r["all_stnc"] for r in m5[k]]
        crit_end = m5[k][-1]["crit"]

        ax_cap.plot(
            xs, y_ex,
            color=st["color"], linestyle="--", linewidth=0.95, alpha=0.65, zorder=2,
        )
        ax_cap.plot(
            xs, y_st,
            color=st["color"], marker=st["marker"], markersize=3.6,
            linestyle="-", linewidth=1.35, zorder=3,
        )
        ax_cap.text(
            xs[-1] + 0.85, y_st[-1] + crit_y_offsets[k],
            f"$K={k}$\n({crit_end:.0f}% crit)",
            fontsize=6.0, color=st["color"], va="center", ha="left",
            linespacing=1.05,
        )

    ax_cap.set_title("(a) All-pairs recall vs. exact $K$-cap ceiling", pad=6)
    ax_cap.set_xlabel(r"Mean local degree $\bar{d}(r)$")
    ax_cap.set_ylabel("All-pairs recall (%)")
    ax_cap.set_xlim(0.8, 37.2)
    ax_cap.set_ylim(2.0, 106.0)
    ax_cap.set_xticks(xticks)
    ax_cap.set_yticks([20, 40, 60, 80, 100])
    cap_handles = [
        Line2D([0], [0], color=figstyle.INK, lw=1.35, ls="-", marker="o", ms=3.0, label="STNC (octant $s=4$)"),
        Line2D([0], [0], color=figstyle.INK, lw=0.95, ls="--", alpha=0.75, label=r"Exact $K$-cap"),
    ]
    ax_cap.legend(
        handles=cap_handles, loc="lower left",
        handlelength=1.8, borderpad=0.25, labelspacing=0.3, fontsize=6.0,
    )

    # (b) Speedup over exact grid-hash: Apple M5 (solid) & RTX A6000 (shaded band + open markers)
    ax_spd.axhline(1.0, color=figstyle.GRAY, linestyle=":", linewidth=0.75, zorder=1)
    spd_label_y = {4: 4.04, 8: 2.83, 16: 2.44, 32: 1.58}
    for k in ks:
        st = series_style[k]
        x5 = [r["deg"] for r in m5[k]]
        y5 = [r["speedup"] for r in m5[k]]
        ya = [r["speedup"] for r in a6000[k]]

        ax_spd.fill_between(
            x5, y5, ya,
            color=st["color"], alpha=0.12, linewidth=0, zorder=1,
        )
        ax_spd.plot(
            x5, y5,
            color=st["color"], marker=st["marker"], markersize=3.6,
            linestyle="-", linewidth=1.35, zorder=3,
        )
        ax_spd.plot(
            x5, ya,
            color=st["color"], marker=st["marker"], markersize=3.4,
            markerfacecolor="white", markeredgewidth=0.9,
            linestyle=":", linewidth=0.9, alpha=0.9, zorder=2,
        )
        ax_spd.text(
            x5[-1] + 0.85, spd_label_y[k],
            f"$K={k}$",
            fontsize=6.3, color=st["color"], va="center", ha="left",
        )

    ax_spd.set_title("(b) Speedup over exact grid hash", pad=6)
    ax_spd.set_xlabel(r"Mean local degree $\bar{d}(r)$")
    ax_spd.set_ylabel(r"Speedup ($\times$)")
    ax_spd.set_xlim(0.8, 34.5)
    ax_spd.set_ylim(0.75, 4.35)
    ax_spd.set_xticks(xticks)
    ax_spd.set_yticks([1, 2, 3, 4])
    gpu_handles = [
        Line2D([0], [0], color=figstyle.INK, lw=1.35, ls="-", marker="o", ms=3.4, label="Apple M5 (Metal)"),
        Line2D([0], [0], color=figstyle.INK, lw=0.9, ls=":", marker="o", mfc="white", mew=0.9, ms=3.4, label="RTX A6000 (CUDA)"),
    ]
    ax_spd.legend(
        handles=gpu_handles, loc="upper left",
        handlelength=1.9, borderpad=0.3, labelspacing=0.35, fontsize=6.2,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, metadata={"CreationDate": None})
    if args.png:
        fig.savefig(args.png, dpi=260)
    print(f"Wrote {args.out}" + (f" and {args.png}" if args.png else ""))


if __name__ == "__main__":
    main()
