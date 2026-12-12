"""Aggregate a successful segments-metal run. Uses only Python's standard library."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def average(values):
    values = list(values)
    return mean(values) if values else None


def summarize(report):
    groups = defaultdict(list)
    for row in report["samples"]:
        key = (row["scene"], row["motion"], row["mode"], row.get("padding"), row.get("budget"))
        groups[key].append(row)
    for (scene, motion, mode, padding, budget), all_rows in groups.items():
        timed = [r for r in all_rows if r["frame"] >= report["warmupFrames"]]
        baseline = groups[scene, motion, "bvh", None, None]
        baseline_ms = mean(r["gpuMs"] for r in baseline if r["frame"] >= report["warmupFrames"])
        assert len(timed) == report["timedFrames"]
        ms = mean(r["gpuMs"] for r in timed)
        failed = [r for r in timed if r["overflow"]]
        refresh = [r for r in timed if r["refreshed"]]
        reuse = [r for r in timed if not r["refreshed"] and mode != "bvh"]
        yield dict(scene=scene, motion=motion, mode=mode, padding=padding, budget=budget,
                   frames=len(timed), gpu_ms=ms,
                   speedup=baseline_ms / ms if not failed else None,
                   overflow_frames=len(failed), refresh_frames=len(refresh) if budget else None,
                   refreshed_group_pct=(100 * mean(r["refreshed"] / r["groups"] for r in timed)
                                        if budget else None),
                   refresh_step_ms=average(r["gpuMs"] for r in refresh),
                   reuse_step_ms=average(r["gpuMs"] for r in reuse),
                   discover_refresh_ms=average(r["discoverMs"] for r in refresh),
                   discover_reuse_ms=average(r["discoverMs"] for r in reuse),
                   fallback_gpu_ms=average(r["fallbackMs"] for r in failed),
                   effective_gpu_ms=mean(r["gpuMs"] + r.get("fallbackMs", 0) for r in timed),
                   rebuilt_budget=max((r["rebuiltBudget"] for r in all_rows if "rebuiltBudget" in r),
                                      default=None),
                   peak_buffer_bytes=max(r["bufferBytes"] for r in timed),
                   output_verified_frames=len(timed) - len(failed),
                   mean_exact_pairs=mean(r["exactPairs"] for r in timed))


def main(source):
    report = json.loads(source.read_text())
    rows = list(summarize(report))
    with source.with_name("sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
