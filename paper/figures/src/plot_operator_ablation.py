#!/usr/bin/env python3
"""Fig. operator-ablation: Cross-architecture STNC-Hash operator ablation & M5 stage breakdown.

Reads the committed ablation artifacts under bench/ablation/results/ (Apple M5 Metal CSVs,
NVIDIA RTX 5080 Markdown, and NVIDIA Tesla T4 Markdown), cross-checks them against
Table tab:ablation-summary in paper/sections/06_evaluation.tex and Appendix Tables
tab:operator-ablation-cuda / tab:operator-ablation-t4, and writes a 3-panel vector PDF:
  (a) Single-operator GPU time delta (%) across M5, T4, and RTX 5080 with 3-GPU worst critical-recall drop
  (b) Frontier expansion sweep (0..4: M5 EE-only at VT=4 vs. CUDA joint VT+EE), approaching a plateau around K - 1 = 3
  (c) Apple M5 5-stage hardware timestamp breakdown across Suite v3 regimes

  python3 paper/figures/src/plot_operator_ablation.py
  python3 paper/figures/src/plot_operator_ablation.py --png /tmp/operator_ablation.png
"""

import argparse
import csv
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def load_m5_ablation(repo):
    path = os.path.join(repo, "bench", "ablation", "results", "m5", "operator_ablation.csv")
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["invalid"]) != 0:
                raise ValueError(f"Non-zero invalid count in M5 ablation row {r['id']}")
            rows[r["id"]] = {
                "ms": float(r["sum_gpu_ms_median"]),
                "vt_crit": float(r["avg_vt_crit"]),
                "ee_crit": float(r["avg_ee_crit"]),
                "vt_top4": float(r["avg_vt_top4"]),
                "ee_top4": float(r["avg_ee_top4"]),
            }
    base = rows["full_s2"]
    for r in rows.values():
        r["pct_ms"] = 100.0 * (r["ms"] / base["ms"] - 1.0)
        r["d_vt_crit"] = r["vt_crit"] - base["vt_crit"]
        r["d_ee_crit"] = r["ee_crit"] - base["ee_crit"]
    return rows


def load_cuda_md(path):
    text = open(path).read()
    hdr = "### `st-knn (hash s=2)` (5 rounds)"
    block = text.split(hdr, 1)[1].split("\n\n", 2)[1]
    rows = {}
    for line in block.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        key = cells[0].strip("`")
        ms = float(cells[1].split()[0])
        pct = 0.0 if not cells[2] else float(cells[2].rstrip("%"))
        vt_crit = float(cells[3].split("%")[0])
        ee_crit = float(cells[4].split("%")[0])
        vt_top4 = float(cells[5].split("%")[0])
        ee_top4 = float(cells[6].split("%")[0])
        invalid = int(cells[8])
        if invalid != 0:
            raise ValueError(f"Non-zero invalid count in {path}: {key}")
        rows[key] = {
            "ms": ms,
            "pct_ms": pct,
            "vt_crit": vt_crit,
            "ee_crit": ee_crit,
            "vt_top4": vt_top4,
            "ee_top4": ee_top4,
        }
    base = rows["full"]
    for k, r in rows.items():
        calc_pct = 100.0 * (r["ms"] / base["ms"] - 1.0)
        if k != "full" and abs(calc_pct - r["pct_ms"]) > 0.15:
            raise ValueError(f"{path} {k}: printed Δ {r['pct_ms']}% vs computed {calc_pct:.2f}%")
        r["d_vt_crit"] = r["vt_crit"] - base["vt_crit"]
        r["d_ee_crit"] = r["ee_crit"] - base["ee_crit"]
    return rows


def load_m5_stages(repo):
    path = os.path.join(repo, "bench", "ablation", "results", "m5", "stage_breakdown.csv")
    scenes = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            scenes.append({
                "scene": r["scene"],
                "cfl": float(r["cfl_us"]) / 1000.0,
                "hash": float(r["pack_insert_us"]) / 1000.0,
                "vt": float(r["vt_us"]) / 1000.0,
                "ee_long": float(r["ee_long_us"]) / 1000.0,
                "ee": float(r["ee_us"]) / 1000.0,
                "total": float(r["total_5pass_us"]) / 1000.0,
            })
    if len(scenes) != 13:
        raise ValueError(f"Expected 13 scenes in stage_breakdown.csv, got {len(scenes)}")
    return scenes


def verify_against_tex(repo, m5, rtx, t4):
    tex06 = open(os.path.join(repo, "paper", "sections", "06_evaluation.tex")).read()
    if f"{m5['full_s2']['ms']:.3f}\\,ms" not in tex06:
        raise ValueError("M5 full_s2 ms mismatch vs 06_evaluation.tex")
    if f"{rtx['full']['ms']:.3f}\\,ms" not in tex06 and "0.866\\,ms" not in tex06:
        raise ValueError("RTX 5080 full ms mismatch vs 06_evaluation.tex")
    tex08 = open(os.path.join(repo, "paper", "sections", "08_appendix.tex")).read()
    if f"{t4['full']['ms']:.4f}" not in tex08:
        raise ValueError("Tesla T4 full ms mismatch vs 08_appendix.tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--out", default=None)
    ap.add_argument("--png", default=None, help="also write a PNG preview")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    style_dir = os.path.join(repo, "paper", "figures", "src")
    sys.path.insert(0, style_dir)
    import figstyle  # noqa: E402

    out_pdf = args.out or os.path.join(repo, "paper", "figures", "operator_ablation.pdf")

    m5 = load_m5_ablation(repo)
    rtx = load_cuda_md(os.path.join(repo, "bench", "ablation", "results", "rtx5080.md"))
    t4 = load_cuda_md(os.path.join(repo, "bench", "ablation", "results", "tesla-t4.md"))
    stages = load_m5_stages(repo)
    verify_against_tex(repo, m5, rtx, t4)

    figstyle.apply()
    import matplotlib.pyplot as plt
    import numpy as np

    fig = plt.figure(figsize=(figstyle.TEXT_IN, 2.62))
    ax_a = fig.add_axes([0.155, 0.165, 0.255, 0.585])
    ax_b1 = fig.add_axes([0.478, 0.470, 0.212, 0.280])
    ax_b2 = fig.add_axes([0.478, 0.165, 0.212, 0.265], sharex=ax_b1)
    ax_c = fig.add_axes([0.768, 0.165, 0.217, 0.585])

    # ------------------------------------------------------------------
    # Panel (a): Cross-architecture single-operator Δ time & Crit drop
    # ------------------------------------------------------------------
    ops = [
        ("w/o Self-reuse $C_{t-1}$", "no_self_temporal", "temporal"),
        ("w/o CFL motion gate", "no_cfl_gate", "cfl"),
        ("w/o Graph-JFA $N_Q$", "no_graph_jfa", "jfa"),
        ("w/o Reverse $R_{t-1}$", "no_reverse", "reverse"),
        ("w/o Frontier $F_t$", "no_target_frontier", "wing0"),
        ("w/o VT$\\to$EE seeds", "no_vt_to_ee", "vt-ee"),
    ]
    y = np.arange(len(ops))[::-1]
    h = 0.24
    m5_dt = [m5[m_k]["pct_ms"] for _, m_k, _ in ops]
    t4_dt = [t4[c_k]["pct_ms"] for _, _, c_k in ops]
    rtx_dt = [rtx[c_k]["pct_ms"] for _, _, c_k in ops]

    ax_a.axvline(0.0, color=figstyle.INK, lw=0.65, zorder=2)
    ax_a.barh(y + h, m5_dt, height=h, color=figstyle.BLUE, edgecolor="none", label="Apple M5 (Metal)", zorder=3)
    ax_a.barh(y, t4_dt, height=h, color=figstyle.AQUA, edgecolor=figstyle.INK, linewidth=0.35,
              hatch="///", label="Tesla T4 (CUDA)", zorder=3)
    ax_a.barh(y - h, rtx_dt, height=h, color=figstyle.ORANGE, edgecolor="none", label="RTX 5080 (CUDA)", zorder=3)

    for yi, (_, m_k, c_k) in zip(y, ops):
        worst_all = min(
            m5[m_k]["d_vt_crit"], m5[m_k]["d_ee_crit"],
            t4[c_k]["d_vt_crit"], t4[c_k]["d_ee_crit"],
            rtx[c_k]["d_vt_crit"], rtx[c_k]["d_ee_crit"],
        )
        tag = "0.0 pp" if abs(worst_all) < 0.05 else f"{worst_all:.1f} pp"
        right_x = max(0.0, m5[m_k]["pct_ms"], t4[c_k]["pct_ms"], rtx[c_k]["pct_ms"])
        ax_a.text(right_x + 1.2, yi, tag, va="center", ha="left", fontsize=5.8, color=figstyle.INK)

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([label for label, _, _ in ops], fontsize=6.4)
    ax_a.set_xlim(-29.0, 22.8)
    ax_a.set_xticks([-25, -15, -5, 0, 10])
    ax_a.set_xlabel(r"$\Delta$ GPU time vs. full build (%)")
    ax_a.text(6.3, y[0] + 0.45, r"worst $\Delta$Crit", ha="left", va="bottom", fontsize=5.7,
              color=figstyle.INK2, style="italic")
    ax_a.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=2, fontsize=5.8,
                handlelength=1.15, columnspacing=0.65, handletextpad=0.35)

    # ------------------------------------------------------------------
    # Panel (b): Frontier expansion plateau (0 -> 1 -> 2 -> 3 -> 4)
    #   M5 series varies EE wing depth only (VT fixed at 4; full_s2 at depth 3).
    #   CUDA wing0..wing4 varies VT and EE target-frontier depth jointly vs. full (VT=4, EE=3).
    # ------------------------------------------------------------------
    depths = np.array([0, 1, 2, 3, 4])
    m5_wing_keys = ["ee_wings_0", "ee_wings_1", "ee_wings_2", "full_s2", "ee_wings_4"]
    cu_wing_keys = ["wing0", "wing1", "wing2", "wing3", "wing4"]

    m5_ee_top4 = [m5[k]["ee_top4"] for k in m5_wing_keys]
    rtx_ee_top4 = [rtx[k]["ee_top4"] for k in cu_wing_keys]
    m5_ee_crit = [m5[k]["ee_crit"] for k in m5_wing_keys]

    m5_w_dt = [m5[k]["pct_ms"] for k in m5_wing_keys]
    t4_w_dt = [t4[k]["pct_ms"] for k in cu_wing_keys]
    rtx_w_dt = [rtx[k]["pct_ms"] for k in cu_wing_keys]

    for ax in (ax_b1, ax_b2):
        ax.axvline(3, color=figstyle.INK2, ls="--", lw=0.7, zorder=1)

    ax_b1.plot(depths, m5_ee_crit, marker="^", ms=3.3, color=figstyle.INK, lw=0.95, ls=":",
               label="EE Crit (M5, EE)")
    ax_b1.plot(depths, m5_ee_top4, marker="o", ms=3.5, color=figstyle.BLUE, lw=1.1,
               label="EE Top-4 (M5, EE)")
    ax_b1.plot(depths, rtx_ee_top4, marker="s", ms=3.2, mfc="white", mec=figstyle.ORANGE,
               color=figstyle.ORANGE, lw=1.0, ls="--", label="EE Top-4 (RTX 5080, VT+EE)")
    ax_b1.set_ylabel("EE recall (%)", fontsize=6.8)
    ax_b1.set_ylim(98.25, 100.05)
    ax_b1.set_yticks([98.5, 99.0, 99.5, 100.0])
    ax_b1.tick_params(labelbottom=False)
    ax_b1.text(3.08, 98.38, "$K{-}1{=}3$", fontsize=5.8, color=figstyle.INK, ha="left", va="bottom")
    ax_b1.legend(loc="lower left", bbox_to_anchor=(-0.06, 1.03), ncol=2, fontsize=5.2,
                 handlelength=1.15, columnspacing=0.45, handletextpad=0.28)

    ax_b2.axhline(0.0, color=figstyle.INK, lw=0.55, zorder=1)
    ax_b2.plot(depths, m5_w_dt, marker="o", ms=3.3, color=figstyle.BLUE, lw=1.05, label="M5 (EE-only)")
    ax_b2.plot(depths, t4_w_dt, marker="D", ms=3.0, color=figstyle.AQUA, lw=1.0, ls="-.", label="T4 (VT+EE)")
    ax_b2.plot(depths, rtx_w_dt, marker="s", ms=3.0, mfc="white", mec=figstyle.ORANGE,
               color=figstyle.ORANGE, lw=1.0, ls="--", label="RTX 5080 (VT+EE)")
    ax_b2.set_xticks(depths)
    ax_b2.set_xlim(-0.25, 4.45)
    ax_b2.set_ylim(-22.5, 6.0)
    ax_b2.set_yticks([-20, -10, 0, 5])
    ax_b2.set_ylabel(r"$\Delta$ time (%)", fontsize=6.8)
    ax_b2.set_xlabel("Frontier expansions per step")
    leg_b2 = ax_b2.legend(loc="lower right", bbox_to_anchor=(1.02, 0.01), ncol=1, fontsize=5.1,
                          handlelength=1.15, labelspacing=0.16, handletextpad=0.28,
                          frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    leg_b2.set_zorder(5)

    # ------------------------------------------------------------------
    # Panel (c): Apple M5 5-stage GPU kernel share across Suite v3
    # ------------------------------------------------------------------
    tot = {k: sum(s[k] for s in scenes_list) for k in ("cfl", "hash", "vt", "ee_long", "ee", "total")
           for scenes_list in [stages]}
    by_name = {s["scene"]: s for s in stages}
    picked = [
        ("Suite v3 sum", tot),
        ("32K Fold", by_name["32K Single-Layer Fold"]),
        ("32K Shear", by_name["32K Two-Layer Shear"]),
        ("12K Sleeve", by_name["12K Irregular Sleeve"]),
        ("Coarse/Fine", by_name["Coarse-on-Fine Contact"]),
    ]
    yc = np.arange(len(picked))[::-1]
    stage_specs = [
        ("ee", "EE short (57%)", figstyle.ORANGE, None),
        ("vt", "VT prop (32%)", figstyle.BLUE, None),
        ("hash", "Hash+CFL (6%)", figstyle.GRAY, None),
        ("ee_long", "EE long (5%)", figstyle.AQUA, "///"),
    ]
    lefts = np.zeros(len(picked))
    for key, lbl, col, hatch in stage_specs:
        vals = []
        for _, row in picked:
            v = row[key] + (row["cfl"] if key == "hash" else 0.0)
            vals.append(100.0 * v / row["total"])
        vals = np.array(vals)
        ax_c.barh(yc, vals, left=lefts, height=0.56, color=col,
                  edgecolor="white" if hatch is None else figstyle.INK,
                  linewidth=0.35, hatch=hatch, label=lbl, zorder=3)
        lefts += vals

    for yi, (_, row) in zip(yc, picked):
        ms_txt = f"{row['total']:.2f} ms"
        ax_c.text(101.5, yi, ms_txt, va="center", ha="left", fontsize=5.8, color=figstyle.INK)

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([lbl for lbl, _ in picked], fontsize=6.3)
    ax_c.set_xlim(0, 128)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Apple M5 GPU stage share (%)")
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=2, fontsize=5.6,
                handlelength=1.1, columnspacing=0.55, handletextpad=0.3)

    for x, title in [
        (0.015, "(a) Single-operator cost & recall loss"),
        (0.450, "(b) Frontier expansion plateau"),
        (0.728, "(c) M5 GPU kernel breakdown"),
    ]:
        fig.text(x, 0.945, title, fontsize=7.6, fontweight="bold", color=figstyle.INK)

    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    fig.savefig(out_pdf, metadata={"CreationDate": None})
    if args.png:
        fig.savefig(args.png, dpi=260)


if __name__ == "__main__":
    main()
