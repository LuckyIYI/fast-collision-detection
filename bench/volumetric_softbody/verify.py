"""Validate archived rows and regenerate the pooled per-policy report."""
import argparse
from collections import Counter, defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import median

SCENES = ["fold", "twist", "wall_0p2", "wall_0p72", "wall_1p35"]
CPU = ["cpu-nearest", "cpu-split"]
GPU = ["bvh8", "hash-s2", "hash-s6", "meshlet-fast", "meshlet-high", "split-hash"]
METRICS = ["top", "crit", "exterior_top", "exterior_crit", "exterior", "external",
           "exposed", "opposite", "tet_link", "bilateral"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rows(directory, name):
    with (directory / name).open() as f:
        return list(csv.DictReader(f))


def verify(mode, directory):
    metal = mode == "metal"
    modes = CPU + (GPU if metal else [])
    totals = defaultdict(Counter)
    signatures = {}
    seen = set()
    geometry = rows(directory, "geometry.csv")
    check(sorted(g["scene"] for g in geometry) == SCENES, "incomplete geometry")
    for g in geometry:
        check(int(g["frames"]) == 25 and int(g["edges"])*2 == int(g["faces"])*3 and
              float(g["min_six_volume_mm3"]) > 0 and int(g["interior_boundary_links"]) > 0,
              f'invalid geometry {g}')
    for row in rows(directory, "quality.csv"):
        scene, t, k, m, q = row["scene"], int(row["frame"]), int(row["k"]), row["mode"], row["query"]
        key = (scene,t,k,m,q)
        check(key not in seen, f"duplicate {key}")
        seen.add(key)
        data = {n: int(v) for n,v in row.items() if n not in ("scene","frame","k","mode","query")}
        check(data["invalid"] == 0, f"invalid emission {key}")
        for metric in METRICS:
            check(0 <= data[metric+"_hit"] <= data[metric+"_n"], f"{key} {metric}")
        check(0 <= data["wall_filled"] <= data["external_owners"], f"wall counts {key}")
        check(data["exposed_n"] <= data["external_n"] and data["external_n"] <= data["exterior_n"] and data["crit_n"] <= data["top_n"] and
              data["top_hit"] <= data["emitted"], f"inconsistent targets {key}")
        if m in CPU:
            check(data["top_hit"] == data["top_n"] and data["crit_hit"] == data["crit_n"],
                  f"exact rank mismatch {key}")
        sig = tuple(data[n] for n in sorted(data) if n.endswith("_n") or n == "external_owners")
        check(signatures.setdefault((scene,t,k,q),sig) == sig, f"oracle drift {key}")
        totals[scene,k,m,q].update(data)
    check(seen == set(itertools.product(SCENES,range(25),(4,8),modes,("EE","VT"))), "missing quality rows")
    for k in (4,8):
        thin = totals["wall_0p2",k,"cpu-nearest","VT"]
        thick = totals["wall_1p35",k,"cpu-nearest","VT"]
        check(thin["wall_filled"] > 0 and thick["opposite_n"] == 0, "wall sweep lost contrast")
        check(totals["wall_0p2",k,"cpu-split","VT"]["external_hit"] > thin["external_hit"],
              "split control lost external recovery")
        for q in ("VT","EE"):
            targets = [totals[scene,k,"cpu-nearest",q]["exposed_n"]
                       for scene in SCENES if scene.startswith("wall")]
            check(len(set(targets)) == 1 and targets[0] > 0, "exposed patch changed across wall sweep")
        fold = totals["fold",k,"cpu-nearest","VT"]
        check(0 <= fold["bilateral_hit"] < fold["bilateral_n"] and fold["tet_link_n"] > 0,
              "fold lost bilateral or tet-ring observations")
        check(totals["twist",k,"cpu-nearest","EE"]["external_n"] > 0, "torsion lacks contact")

    timings = defaultdict(dict)
    if metal:
        for row in rows(directory, "timing.csv"):
            key = row["scene"], int(row["k"]), row["mode"]
            rep, ms = int(row["repeat"]), float(row["gpu_ms_per_step"])
            check(math.isfinite(ms) and ms > 0 and rep not in timings[key], f"invalid timing {key}")
            timings[key][rep] = ms
        check(set(timings) == set(itertools.product(SCENES,(4,8),GPU)) and
              all(set(v) == {0,1,2} for v in timings.values()), "missing timing rows")
    pooled = []
    for (scene,k,m,q), v in sorted(totals.items()):
        ratios = {metric: (v[metric+"_hit"]/v[metric+"_n"] if v[metric+"_n"] else None)
                  for metric in METRICS}
        row = dict(scene=scene,k=k,mode=m,query=q,counts=dict(v),recall=ratios)
        if metal and m in GPU:
            row["median_gpu_ms_per_step"] = median(timings[scene,k,m].values())
        pooled.append(row)
    return dict(device=(directory/"device.txt").read_text().strip() if metal else None, rows=pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cpu","metal"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--write-summary", action="store_true")
    args = parser.parse_args()
    report = verify(args.mode,args.directory)
    summary = args.directory/"summary.json"
    if args.write_summary:
        summary.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    else:
        check(json.loads(summary.read_text()) == report, "stale summary.json")
    print(f'Verified {len(report["rows"])} pooled cells.')
