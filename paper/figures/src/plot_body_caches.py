"""Render the Meshlet comparison from the checked CUDA measurements."""

import sys
from pathlib import Path

import figstyle

OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OUT.parents[1] / "bench/body_caches"))
import summarize as study

POLICIES = [
    ("global4", "Global K = 4", "#696c78", "s"),
    ("global8", "Global K = 8", "#276eba", "D"),
    ("parallel", "4 self + 4 external", "#ce540a", "o"),
]


def percent(pair):
    hit, total = pair
    return 100 * hit / total


def main():
    hits, _, _, _, slip, replay = study.load()
    figstyle.apply()
    fig, axes = figstyle.plt.subplots(
        1, 3, figsize=(figstyle.TEXT_IN, 2.08), width_ratios=[1, 1, 1.25]
    )
    fig.subplots_adjust(left=0.048, right=0.99, top=0.74, bottom=0.20, wspace=0.28)
    for ax, title in zip(
        axes,
        ("(a)  Sphere VT recall (%)", "(b)  Pinch coverage (%)", "(c)  Peak slip (mm)"),
    ):
        ax.set_title(title, weight="bold", pad=6)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0, pad=4, labelsize=7.2)
        ax.tick_params(axis="y", length=0)
    for ax, labels in zip(
        axes[:2], [("Top-4", "All critical"), ("Pad to block", "Block to pad")]
    ):
        ax.set_ylim(0, 117)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks([0, 1], labels)
        ax.spines["left"].set_visible(False)
    right = axes[2]
    right.set_yscale("log")
    right.set_ylim(0.36, 11)
    right.set_yticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    right.minorticks_off()
    right.set_xticks(study.SIZES)
    right.set_xlabel("Pad subdivisions", labelpad=1)
    for i, (mode, label, color, marker) in enumerate(POLICIES):
        sphere = [
            percent(hits["rolling_sphere", 0, "meshlet", mode, "vt", k])
            for k in ("cross", "all")
        ]
        samples = [
            percent(replay[16, "meshlet", mode, side]) for side in ("pad", "block")
        ]
        for ax, values in zip(axes, [sphere, samples]):
            xs = [x + 0.26 * (i - 1) for x in (0, 1)]
            ax.bar(xs, values, width=0.224, color=color)
            for x, value in zip(xs, values):
                ax.text(
                    x,
                    value + 2,
                    f"{value:.1f}".removesuffix(".0"),
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                )
        right.plot(
            [n + 0.16 * (i - 1) for n in study.SIZES],
            [slip[n, "meshlet", mode] for n in study.SIZES],
            label=label,
            marker=marker,
            color=color,
            markeredgewidth=0.4,
            markeredgecolor="white",
            markersize=4.1,
        )
    right.plot(
        study.SIZES,
        [slip[n, "analytic", "all"] for n in study.SIZES],
        color=figstyle.INK,
        linestyle=(0, (3, 2)),
        linewidth=0.85,
        label="Analytic (c)",
    )
    fig.legend(
        *right.get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        fontsize=8,
        handletextpad=0.45,
        borderaxespad=0.08,
        columnspacing=1.8,
    )
    fig.savefig(OUT / "body_caches.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "body_caches.png", dpi=240)


if __name__ == "__main__":
    main()
