"""Summarize independent ST-kNN dispatch runs, rejecting missing or malformed data."""

import csv
import gzip
import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles

sizes = (32, 64)
counts = (8, 64, 256, 1024)
bits = (0, 1)


def require(cond, msg):
    if not cond:
        raise ValueError(str(msg))


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def filename(prefix, *args):
    return prefix + "-" + "-".join(map(str, args)) + ".csv"


def base(s, e, h):
    return dict(vertices=s * s * 2, worlds=e, shared=h)


def parse_run(path, e, g, check):
    # T rows have one record per (rollout, step). Q rows contain output
    # counts and (hits, slots) for VT, EE, critical VT and critical EE.
    d, q, mem = {}, {}, []
    with path.open() as f:
        for kind, *x in csv.reader(f):
            if kind == "T":
                r, t = map(int, x[:2])
                row = list(map(float, x[2:]))
                require(
                    len(row) == 6
                    and all(math.isfinite(y) and y > 0 for y in row)
                    and row[3] >= row[1]
                    and (r, t) not in d,
                    (path, r, t),
                )
                d[r, t] = row
            elif kind == "Q":
                w, t, p, v, f1, vt, vs, ee, es, cv, cvs, ce, ces = map(int, x)
                require(
                    (w, t) not in q
                    and p == (w + 3) % 8
                    and 0 < vt <= min(v, vs)
                    and 0 < ee <= min(f1, es)
                    and 0 <= cv <= cvs
                    and 0 <= ce <= ces
                    and cv <= vt
                    and ce <= ee,
                    (path, w, t),
                )
                q[w, t] = (v, f1, vt, vs, ee, es, cv, cvs, ce, ces)
            elif kind == "M":
                mem.append(list(map(float, x)))
            else:
                raise ValueError(kind)
    require(set(d) == set(itertools.product(range(1, 7), range(6, 30))) and len(mem) == 1, path)
    require(
        set(q) == (set(itertools.product([0, e // 2 + 1, e - 1], [6, 17, 29])) if check else set()), path
    )
    setup, ctx, created, ready, high = mem[0]
    require(
        all(math.isfinite(x) for x in mem[0])
        and high >= max(ready, created) > ctx > 0
        and ((setup > 0) if g == 1 else (setup == 0)),
        path,
    )
    rolls = []
    for r in range(1, 7):
        rows = [d[r, t] for t in range(6, 30)]
        require(len(set(tuple(x[4:]) for x in rows)) == 1, path)
        upload, host, gpu, wall = [mean(x[j] for x in rows) for j in range(4)]
        warm, cycle = rows[0][4:]
        require(cycle + 1 >= 24 * (wall + upload) + warm, path)
        rolls.append(
            dict(
                upload_us=upload,
                host_us=host,
                event_us=gpu,
                wall_us=wall,
                scheduled_us_per_world=mean(x[3] for x in rows[::2]) / e,
                other_us_per_world=mean(x[3] for x in rows[1::2]) / e,
                reset_warm_ms=warm / 1000,
                cycle_ms=cycle / 1000,
                wall_wps=e * 1e6 / wall,
                event_wps=e * 1e6 / gpu,
                cycle_wps=e * 24e6 / cycle,
            )
        )
    return (
        rolls,
        q,
        dict(
            build_ms=setup / 1000,
            ctx_mib=ctx / 2**20,
            ready_mib=(ready - ctx) / 2**20,
            sampled_mib=(high - ctx) / 2**20,
            total_sampled_mib=high / 2**20,
            mib_per_world=(high - ctx) / 2**20 / e,
        ),
    )


def measure(root):
    raw, quality, paired = {}, [], []
    summaries = []
    for s, e, h in itertools.product(sizes, counts, bits):
        for n, g in ([(1, 0)] if h else []) + [(8, 0), (8, 1)]:
            cycles = []
            mm = []
            for r in [1, 2] if n == 8 else [1]:
                key = (s, e, n, h, g, r)
                recs, q, m = parse_run(root / filename("run", *key), e, g, n == 8 and r == 1)
                raw[key] = recs, q, m
                cycles.extend(recs)
                mm.append(m)
            summary = {**base(s, e, h), "streams": n, "graph": g, "cycles": len(cycles)}
            for k in cycles[0]:
                values = [x[k] for x in cycles]
                summary[k] = median(values)
                if k in ("wall_wps", "cycle_ms", "event_us"):
                    a, _, b = quantiles(values, n=4, method="inclusive")
                    summary[k + "_p25"] = a
                    summary[k + "_p75"] = b
            for k in mm[0]:
                summary[k] = median([x[k] for x in mm])
            summaries.append(summary)
        a, b = (raw[s, e, 8, h, g, 1][1] for g in bits)
        changes = {}
        with (root / filename("diff", s, e, 8, h)).open() as f:
            for key, x, y, lost, gained in csv.reader(f):
                x, y, lost, gained = map(int, (x, y, lost, gained))
                require(key not in changes and x - lost == y - gained >= 0 and min(lost, gained) >= 0, key)
                changes[key] = (x, y, lost, gained)
        require(len(changes) == 18, (s, e, h))
        for w, t in a:
            x, y = a[w, t], b[w, t]
            require(x[3::2] == y[3::2], (s, e, h, w, t))
            z = dict(**base(s, e, h), world=w, step=t)
            for j, prefix in enumerate(("vt", "ee")):
                left, right, minus, plus = changes[f"{prefix}{w}-{t - 6}.bin"]
                require(left == x[j] and right == y[j], (left, right, w, t))
                for method, row in [("direct", x), ("graph", y)]:
                    u = 2 + 2 * j
                    z[method + "_" + prefix + "_hits"] = row[u]
                    z[method + "_" + prefix + "_miss"] = row[u + 1] - row[u]
                    z[method + "_" + prefix + "_crit_miss"] = row[u + 5] - row[u + 4]
                z[prefix + "_slots"] = x[3 + 2 * j]
                z[prefix + "_crit_slots"] = x[7 + 2 * j]
                z[prefix + "_direct_only"] = minus
                z[prefix + "_graph_only"] = plus
            quality.append(z)
        for r in (1, 2):
            A, B = (raw[s, e, 8, h, g, r] for g in bits)
            z = dict(**base(s, e, h), process_order=r)
            for k in ["host_us", "event_us", "wall_us", "cycle_ms"]:
                z[k + "_ratio"] = median(x[k] for x in A[0]) / median(x[k] for x in B[0])
            z["build_ms"] = B[2]["build_ms"]
            z["cycle_saving_ms"] = median(x["cycle_ms"] for x in A[0]) - median(x["cycle_ms"] for x in B[0])
            paired.append(z)
    save(root / "metrics.csv", summaries)
    save(root / "quality.csv", quality)
    save(root / "paired.csv", paired)
    print(root, len(summaries), "arms", len(quality), "sampled pairs")
    for k in ["vt", "ee"]:
        print(
            k,
            "critical slots",
            sum(z[k + "_crit_slots"] for z in quality),
            "misses D,G",
            *[sum(z[m + "_" + k + "_crit_miss"] for z in quality) for m in ("direct", "graph")],
            "pair changes",
            sum(z[k + "_direct_only"] + z[k + "_graph_only"] for z in quality),
        )


def timeline(path, e):
    win = {}
    kernels = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for rec, *x in csv.reader(f):
            if rec == "W":
                t, start, stop, lost = map(int, x)
                require(not lost and 0 < start < stop and t not in win, (path, t, "window or loss"))
                win[t] = (start, stop)
            elif rec == "K":
                t, a, b, stream, grid, block = map(int, x[:6])
                require(len(x) == 7 and 0 < a < b and grid > 0 and block > 0, (path, t, a, b))
                kernels[t].append((a, b, x[-1], grid, block))
            elif rec not in ("T", "M"):
                raise ValueError(rec)
    require(set(win) == set(kernels) == set(range(10, 16)), (path, "missing trace steps"))
    for t in sorted(win):
        work = sorted(kernels[t])
        lo, hi = win[t]
        require(len(work) == (4 + t % 2) * e, (path, t, len(work), "launch count"))
        end = first = work[0][0]
        busy = 0
        total = 0
        gaps = []
        types = defaultdict(list)
        for a, b, k, grid, block in work:
            require(lo <= a < b <= hi, (path, t, "outside capture window"))
            if a > end:
                gaps.append(a - end)
            busy += max(0, b - max(end, a))
            end = max(end, b)
            total += b - a
            types[k].append(b - a)
        expected = {"pack", "vt", "ee", "long"} | ({"cfl"} if t % 2 else set())
        require(set(types) == expected and all(len(v) == e for v in types.values()), (path, t, list(types)))
        span = end - first
        require(span == busy + sum(gaps) and busy > 0, path)
        yield dict(
            step=t,
            kernels=len(work),
            span_us=span / 1000,
            union_us=busy / 1000,
            gap_pct=100 * (span - busy) / span,
            max_gap_us=max(gaps, default=0) / 1000,
            overlap=total / busy,
            **{k + "_sum_pct": 100 * sum(types[k]) / total for k in ("pack", "vt", "ee", "long", "cfl")},
        )


def traces(root):
    rows = []
    for s, e, g in itertools.product(sizes, (8, 256), bits):
        for z in timeline(root / (filename("trace", s, e, 8, 1, g, 0) + ".gz"), e):
            rows.append(dict(**base(s, e, 1), graph=g, **z))
    save(root / "timeline.csv", rows)
    for s, e, g in itertools.product(sizes, (8, 256), bits):
        sub = [r for r in rows if (r["vertices"], r["worlds"], r["graph"]) == (2 * s * s, e, g)]
        print(
            2 * s * s,
            e,
            g,
            "gap% / overlap",
            *(round(median(u[k] for u in sub), 3) for k in ("gap_pct", "overlap")),
        )


def depth(root):
    rows = []
    for s, e in ((32, 256), (64, 256), (64, 1024)):
        reference = None
        for mode, name in enumerate(("direct", "graph", "record", "bounded")):
            cycles = []
            for r in (1, 2):
                runs, q, _ = parse_run(root / filename("run", s, e, 8, 1, mode, r), e, mode, r == 1)
                cycles.extend(runs)
                if r == 1:
                    slots = {k: v[3::2] for k, v in q.items()}
                    if reference is None:
                        reference = slots
                    require(reference == slots, (s, e, mode))
                    critical = sum(v[7] + v[9] - v[6] - v[8] for v in q.values())
                    missed = sum(v[3] + v[5] - v[2] - v[4] for v in q.values())
            summary = {**base(s, e, 1), "mode": name, "critical_misses": critical, "misses": missed}
            for k in cycles[0]:
                summary[k] = median(x[k] for x in cycles)
            rows.append(summary)
    save(root / "depth.csv", rows)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        p = Path(arg)
        measure(p)
        depth(p)
        if any(p.glob("trace-*.csv.gz")):
            traces(p)
