#!/usr/bin/env python3
"""Pools the samples.csv of several timing passes (TopkBench.swift --time or topk_bench --time)
into the tables used for issue #97: median ns per candidate / per query, pass-to-pass stability,
floor-subtracted costs, and the crossover K per workload.

  python3 bench/topk/analyze_topk.py bench/topk/results/m5/pass*/samples.csv > tables.md

Verdict at one K, comparing two variants X (bitonic) and Y (scalar):
  "bitonic faster"  X's median is below Y's in every pass and the pooled ratio X/Y <= 0.95
  "scalar faster"   X's median is above Y's in every pass and the pooled ratio X/Y >= 1.05
  "tie"             otherwise (inside run-to-run noise)
Crossover K = the smallest K from which the verdict is "bitonic faster" at that K and at every
larger K measured; "none up to 64" if there is no such K.

Sensitivity check, "c32, floors equalized": the 32-lane team mapping streams the candidates and
writes the K output slots faster than one thread per query, even with no list at all (nullw < null).
Part of that gap is the harness's memory layout, not list maintenance. This check moves c32 from its
own floor (nullw, also 32 lanes) onto the thread floor, X' = c32 - nullw + null (per-pass medians
for the per-pass test, pooled medians for the ratio), then applies the same rule against the best
scalar. Only c32 has a matched floor; c16/cw/e run on fewer lanes and are not adjusted. The floors
are not strict lower bounds (a2 can sit slightly below null), so cells within a few percent of the
5% threshold are not robust.
"""

import csv
import re
import statistics
import sys
from collections import defaultdict

KS = [4, 8, 16, 32, 64]
SCALAR = ["a", "a2", "b"]
BITONIC = ["c32", "c16", "cw"]
THREAD = {"null", "a", "a2", "b"}
ORDER = ["null", "a", "a2", "b", "nullw", "c32", "c16", "cw", "e"]
WORKLOAD_ORDER = ["st-knn VT", "st-knn EE", "meshlet Top-M"]


def load(paths):
    s = defaultdict(lambda: defaultdict(list))  # (workload) -> (variant, k) -> [(pass, ns_per_cand, ns_per_query)]
    meta = {}
    for pi, p in enumerate(paths):
        for r in csv.DictReader(open(p)):
            w = r["workload"]
            s[w][(r["variant"], int(r["k"]))].append((pi, float(r["ns_per_cand"]), float(r["ns_per_query"])))
            if r.get("queries") and r.get("cands"):
                meta[w] = (int(r["queries"]), int(r["cands"]))
            elif w not in meta and float(r["ns_per_cand"]) > 0:  # CUDA runner: no counts, keep the mean stream length
                meta[w] = (0, float(r["ns_per_query"]) / float(r["ns_per_cand"]))
    return s, meta


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def pass_medians(rows, col=1):
    by = defaultdict(list)
    for r in rows:
        by[r[0]].append(r[col])
    return {p: med(v) for p, v in by.items()}


def verdict(rows_x, rows_y):
    px, py = pass_medians(rows_x), pass_medians(rows_y)
    passes = sorted(set(px) & set(py))
    ratio = med([r[1] for r in rows_x]) / med([r[1] for r in rows_y])
    if passes and all(px[p] < py[p] for p in passes) and ratio <= 0.95:
        return "bitonic faster", ratio
    if passes and all(px[p] > py[p] for p in passes) and ratio >= 1.05:
        return "scalar faster", ratio
    return "tie", ratio


def verdict_eq(d, k, bt, sc):
    """Verdict with bt (c32: matched 32-lane floor) moved from the team floor (nullw) onto the thread floor (null)."""
    if not (d.get(("null", k)) and d.get(("nullw", k))):
        return "-", float("nan")
    px, py = pass_medians(d[(bt, k)]), pass_medians(d[(sc, k)])
    pn, pw = pass_medians(d[("null", k)]), pass_medians(d[("nullw", k)])
    passes = sorted(set(px) & set(py) & set(pn) & set(pw))
    shift = med([r[1] for r in d[("null", k)]]) - med([r[1] for r in d[("nullw", k)]])
    ratio = (med([r[1] for r in d[(bt, k)]]) + shift) / med([r[1] for r in d[(sc, k)]])
    xs = {p: px[p] - pw[p] + pn[p] for p in passes}
    if passes and all(xs[p] < py[p] for p in passes) and ratio <= 0.95:
        return "bitonic faster", ratio
    if passes and all(xs[p] > py[p] for p in passes) and ratio >= 1.05:
        return "scalar faster", ratio
    return "tie", ratio


def best(d, k, names):
    c = [(med([r[1] for r in d[(v, k)]]), v) for v in names if d.get((v, k))]
    return min(c)[1] if c else None


def crossover(verdicts):
    ks = sorted(verdicts)
    for i, k in enumerate(ks):
        if all(verdicts[j] == "bitonic faster" for j in ks[i:]):
            return str(k)
    return f"none up to {ks[-1]}" if ks else "-"


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit(__doc__)
    s, meta = load(paths)
    def key(w):
        if w in WORKLOAD_ORDER:
            return (WORKLOAD_ORDER.index(w), 0, 0.0, 0)
        m = re.match(r"synthetic L=(\d+) pIn=([\d.]+) (\w+)", w)
        return (9, int(m.group(1)), float(m.group(2)), {"iid": 0, "asc": 1, "desc": 2}.get(m.group(3), 3)) if m else (10, 0, 0.0, 0)
    names = sorted(s, key=key)
    npass = len(paths)
    out = []
    summary = []
    for w in names:
        d = s[w]
        q, n = meta[w]
        variants = [v for v in ORDER if any((v, k) in d for k in KS)]
        ks = [k for k in KS if any((v, k) in d for v in variants)]
        mean = n / max(1, q) if q else n
        counts = f"{q} queries, {n} candidates (mean stream {mean:.1f})" if q else f"mean stream {mean:.1f}"
        out.append(f"### {w}\n\n{counts}; {npass} passes, "
                   f"{len(d[(variants[0], ks[0])])} samples per cell.\n")
        out.append("Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.\n")
        out.append("| variant | " + " | ".join(f"K={k}" for k in ks) + " |\n|---|" + "---:|" * len(ks))
        for v in variants:
            cells = []
            for k in ks:
                rows = d.get((v, k), [])
                if not rows:
                    cells.append("-")
                    continue
                m = med([r[1] for r in rows])
                pm = list(pass_medians(rows).values())
                cells.append(f"{m:.3f} [{(max(pm) - min(pm)) / m * 100:.0f}%]")
            out.append(f"| {v} | " + " | ".join(cells) + " |")
        out.append("\nMedian ns per query:\n")
        out.append("| variant | " + " | ".join(f"K={k}" for k in ks) + " |\n|---|" + "---:|" * len(ks))
        for v in variants:
            out.append(f"| {v} | " + " | ".join(f"{med([r[2] for r in d[(v, k)]]):.2f}" if d.get((v, k)) else "-" for k in ks) + " |")
        out.append("\nAbove the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team "
                   "variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.\n")
        out.append("| variant | " + " | ".join(f"K={k}" for k in ks) + " |\n|---|" + "---:|" * len(ks))
        for v in variants:
            if v in ("null", "nullw"):
                continue
            fl = "null" if v in THREAD else "nullw"
            out.append(f"| {v} | " + " | ".join(
                f"{med([r[1] for r in d[(v, k)]]) - med([r[1] for r in d[(fl, k)]]):+.3f}" if d.get((v, k)) and d.get((fl, k)) else "-"
                for k in ks) + " |")
        # Crossovers.
        rows = []
        v_best, v_a, v_c32, v_eq = {}, {}, {}, {}
        for k in ks:
            sc, bt = best(d, k, SCALAR), best(d, k, BITONIC)
            if not sc or not bt:
                continue
            vb, rb = verdict(d[(bt, k)], d[(sc, k)])
            va, ra = verdict(d[(bt, k)], d[("a", k)]) if d.get(("a", k)) else ("-", float("nan"))
            vc, rc = verdict(d[("c32", k)], d[(sc, k)]) if d.get(("c32", k)) else ("-", float("nan"))
            ve, re_ = verdict_eq(d, k, "c32", sc) if d.get(("c32", k)) else ("-", float("nan"))
            v_best[k], v_a[k], v_c32[k], v_eq[k] = vb, va, vc, ve
            e = d.get(("e", k))
            erat = med([r[1] for r in e]) / med([r[1] for r in d[(sc, k)]]) if e else float("nan")
            rows.append(f"| {k} | {sc} {med([r[1] for r in d[(sc, k)]]):.3f} | {bt} {med([r[1] for r in d[(bt, k)]]):.3f} | "
                        f"{rb:.2f}x {vb} | {ra:.2f}x {va} | {rc:.2f}x {vc} | {re_:.2f}x {ve} | " + (f"{erat:.2f}x |" if e else "- |"))
        out.append("\n| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |")
        out.append("|---:|---|---|---|---|---|---|---:|")
        out += rows
        cb, ca, cc, ce = crossover(v_best), crossover(v_a), crossover(v_c32), crossover(v_eq)
        out.append(f"\nCrossover K: vs best scalar **{cb}**; vs (a) (StTop4 pattern) **{ca}**; c32 vs best scalar **{cc}**; "
                   f"sensitivity check, c32 floors equalized: {ce}.\n")
        sym = {"bitonic faster": "B", "scalar faster": "S", "tie": "="}
        vstr = " ".join(sym.get(v_best.get(k), "-") for k in ks)
        estr = " ".join(sym.get(v_eq.get(k), "-") for k in ks)
        summary.append(f"| {w} | {mean:.1f} | `{vstr}` | {cb} | {ca} | {cc} | `{estr}` | {ce} |")
    print("Verdicts at K = " + "/".join(str(k) for k in KS) + ", best bitonic (c32/c16/cw) vs best scalar (a/a2/b): "
          "B = bitonic faster, S = scalar faster, = = tie. The last two columns are a sensitivity check: c32 moved from "
          "the 32-lane team floor (nullw) onto the one-thread floor (null), to remove the memory-mapping gap (see analyze_topk.py).\n")
    print("| workload | mean stream | verdicts vs best scalar | crossover vs best scalar | crossover vs (a) | c32 vs best scalar | c32 verdicts, floors equalized | c32 crossover, floors equalized |")
    print("|---|---:|---|---|---|---|---|---|")
    print("\n".join(summary))
    print()
    print("\n".join(out))


if __name__ == "__main__":
    main()
