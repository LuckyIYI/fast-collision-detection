#!/usr/bin/env python3
"""Per-kernel register-spill bytes on Apple GPUs from a Metal System Trace (issue #97).

The Metal driver reports a "compiler spill event" (spilled bytes) for every command buffer that
uses a pipeline whose compiled code spills. This script records a Metal System Trace of the
Metal runner's --check pass over the edge-case workload, with a cache-busted copy of
topk_kernels.metal so every pipeline is compiled fresh inside the trace. It then exports the
`graphics-compiler-spill-events` and `metal-application-command-buffer-submissions` tables and
joins them on the command buffer id. The runner labels each command buffer `topk_<variant>_k<K>`.

  python3 bench/topk/metal_spill_trace.py BENCH_BINARY [--out spill.csv]

BENCH_BINARY is the compiled TopkBench.swift (run_topk_metal.sh builds it to $TMPDIR/bench_topk_metal).
Kernels absent from the output reported no spill.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def idmap(s):
    return dict(re.findall(r'id="(\d+)"[^>]*?fmt="([^"]*)"', s))


def cb_of(row, ids):
    m = re.search(r'<metal-command-buffer-id (?:id|ref)="(\d+)"', row)
    return ids.get(m.group(1)) if m else None


def export(trace, schema, path):
    xp = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
    with open(path, "w") as f:
        subprocess.check_call(["xcrun", "xctrace", "export", "--input", trace, "--xpath", xp], stdout=f, stderr=subprocess.DEVNULL)
    return open(path).read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="topk_spill_")
    src = os.path.join(tmp, "kernels.metal")
    with open(src, "w") as f:
        f.write(f"// cache-buster {time.time_ns()}\n" + open(os.path.join(HERE, "topk_kernels.metal")).read())
    trace = os.path.join(tmp, "spill.trace")
    subprocess.run(["xcrun", "xctrace", "record", "--template", "Metal System Trace", "--output", trace,
                    "--target-stdout", os.path.join(tmp, "bench_stdout.txt"), "--launch", "--",
                    os.path.abspath(a.bench), "--kernels", src, "--check", "--only", "edge", "--no-synthetic",
                    "--out", tmp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sub = export(trace, "metal-application-command-buffer-submissions", os.path.join(tmp, "cb.xml"))
    sids = idmap(sub)
    label = {}
    for r in sub.split("<row>")[1:]:
        labs = re.findall(r"topk_[a-z0-9]+_k\d+", r)
        if not labs:
            for ref in re.findall(r'ref="(\d+)"', r):
                m = re.search(r"topk_[a-z0-9]+_k\d+", sids.get(ref, ""))
                if m:
                    labs = [m.group(0)]
                    break
        c = cb_of(r, sids)
        if labs and c:
            label[c] = labs[0]
    sp = export(trace, "graphics-compiler-spill-events", os.path.join(tmp, "spill.xml"))
    spids = idmap(sp)
    spill = defaultdict(set)
    for r in sp.split("<row>")[1:]:
        pm = re.search(r'<process (?:id|ref)="(\d+)"', r)
        if not pm or "bench" not in spids.get(pm.group(1), ""):
            continue
        bm = re.search(r'<size-in-bytes (?:id|ref)="(\d+)"', r)
        b = spids.get(bm.group(1), "") if bm else ""
        n = re.match(r"([\d,.]+)\s*(Bytes|KiB|KB)", b)
        nbytes = int(float(n.group(1).replace(",", "")) * (1024 if n and n.group(2) != "Bytes" else 1)) if n else -1
        spill[label.get(cb_of(r, spids), "?")].add(nbytes)
    rows = []
    for k, v in spill.items():
        m = re.match(r"topk_(\w+)_k(\d+)", k)
        rows.append({"kernel": k, "variant": m.group(1) if m else "?", "k": int(m.group(2)) if m else 0,
                     "spilled_bytes": max(v)})
    rows.sort(key=lambda r: (r["k"], r["kernel"]))
    print(f"command buffers labeled: {len(label)}; kernels reporting spills: {len(rows)}", file=sys.stderr)
    w = csv.DictWriter(open(a.out, "w") if a.out else sys.stdout, fieldnames=["kernel", "variant", "k", "spilled_bytes"])
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
