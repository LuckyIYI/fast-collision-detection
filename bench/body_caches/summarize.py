"""Check full runs and reproduce the paper numbers with the standard library."""

import csv
import gzip
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SCENES = ("sliding_platen", "rolling_sphere", "squeezing_jaws")
BACKENDS = ("hash", "meshlet", "high")
MODES = ("global4", "global8", "cross4", "serial", "parallel")
SIZES = (10, 12, 14, 16, 18)
CASES = tuple(product(SCENES, range(2)))
TARGETS = ("global", "self", "cross", "all")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def read(root, name):
    path = root / (name + ".csv")
    with path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt") as source:
        yield from csv.DictReader(source)


def case(row):
    return (row["scene"], int(row["reverse"]), row["backend"], row["mode"])


def check_key(remaining, key):
    require(key in remaining, f"Unexpected or repeated observation {key}")
    remaining.remove(key)


def coverage(rows):
    remaining = set(
        product(SCENES, range(2), BACKENDS, MODES, range(3), range(48), ("vt", "ee"))
    )
    reference = {}
    counts = defaultdict(lambda: [0, 0])
    outside = 0
    for row in rows:
        group = case(row)
        t, kind = int(row["frame"]), row["type"]
        key = (*group, int(row["rep"]), t, kind)
        check_key(remaining, key)
        emitted, extra = int(row["emitted"]), int(row["outside"])
        require(0 <= extra <= emitted, key)
        outside += extra
        for target in TARGETS:
            hit, total = int(row[target + "_hit"]), int(row[target + "_total"])
            ref = (*group[:2], t, kind, target)
            require(
                reference.setdefault(ref, total) == total, f"Target changed at {key}"
            )
            require(0 <= hit <= min(total, emitted - extra), key)
            if group[3] == "cross4" and target == "self":
                require(hit == 0, key)
            acc = counts[(*group, kind, target)]
            acc[0] += hit
            acc[1] += total
        require(int(row["cross_total"]) <= int(row["all_total"]), key)
    require(not remaining, f"Missing {len(remaining)} score rows")
    for scene, t, kind in product(SCENES, range(48), ("vt", "ee")):
        require(
            reference[scene, 0, t, kind, "all"] == reference[scene, 1, t, kind, "all"],
            (scene, t, kind),
        )
    return counts, outside


def timings(rows):
    remaining = set(product(SCENES, range(2), BACKENDS, MODES, range(20)))
    times = defaultdict(list)
    memory = {}
    for row in rows:
        k = case(row)
        check_key(remaining, (*k, int(row["rep"])))
        us, size = float(row["us"]), int(row["bytes"])
        require(math.isfinite(us) and us > 0 and size > 0, k)
        require(memory.setdefault(k, size) == size, k)
        times[k].append(us)
    require(not remaining, f"Missing {len(remaining)} timings")
    for scene, order, b in product(SCENES, range(2), BACKENDS):
        require(
            memory[scene, order, b, "serial"] == memory[scene, order, b, "parallel"], b
        )
    return {k: median(v) for k, v in times.items()}, memory


def pinch(rows):
    remaining = set(product(SIZES, BACKENDS, MODES, range(-1, 5)))
    remaining.update((n, "analytic", "all", 0) for n in SIZES)
    slip = defaultdict(list)
    replay = {}
    oracle = {}
    for row in rows:
        n, b, m, r = int(row["n"]), row["backend"], row["mode"], int(row["rep"])
        key = (n, b, m)
        check_key(remaining, (*key, r))
        peak = float(row["peak_mm"])
        for field in ("release_N", "peak_mm", "penetration_mm"):
            value = float(row[field])
            require(math.isfinite(value) and value >= 0, key)
        for side in ("pad", "block"):
            hit, total = int(row[side + "_hit"]), int(row[side + "_total"])
            require(0 <= hit <= total and total > 0, key)
            if r == -1 or b == "analytic":
                require(oracle.setdefault((n, side), total) == total, key)
                if b == "analytic":
                    require(total == hit, key)
                else:
                    replay[(*key, side)] = (hit, total)
        if r >= 0:
            slip[key].append(peak)
    require(not remaining, f"Missing {len(remaining)} pinch rows")
    return {k: median(v) for k, v in slip.items()}, replay


def load(root=HERE / "results"):
    hits, outside = coverage(read(root, "score"))
    us, memory = timings(read(root, "time"))
    slip, replay = pinch(read(root, "grasp"))
    return hits, outside, us, memory, slip, replay


def pct(count):
    hit, total = count
    return f"{100 * hit / total:.2f}" if total else "—"


def summary(root):
    hits, outside, us, memory, slip, replay = load(root)
    print("# Independent contact caches\n")
    print(
        f"The audit counted {outside:,} pairs outside the frozen oracle across all scored runs.\n"
    )
    print("## Guided pinch\n")
    print(
        "Peak slip in mm (median of five closed-loop trials). The last two columns give projection coverage on a single analytic replay.\n"
    )
    print("|Grid|Backend|Policy|Peak|Pad to block (%)|Block to pad (%)|")
    print("|---:|---|---|---:|---:|---:|")
    for n in SIZES:
        print(f"|{n}|analytic|all|{slip[n, 'analytic', 'all']:.4f}|100|100|")
        for b, m in product(BACKENDS, MODES):
            k = n, b, m
            print(
                f"|{n}|{b}|{m}|{slip[k]:.4f}|{pct(replay[k + ('pad',)])}|{pct(replay[k + ('block',)])}|"
            )
    print("\n## Prescribed motion\n")
    print(
        "Critical recall in percent. Columns within VT and EE give global, self and external Top-4, then all external pairs. Each row pools 48 frames and three replays. Times are medians of 20 warmed trajectory means. Memory counts requested cudaMalloc bytes in MiB."
    )
    for scene, order in CASES:
        print(f"\n### {scene}, {'reversed' if order else 'original'} order\n")
        print(
            "|Backend|Policy|VT global|VT self|VT ext.|VT all ext.|EE global|EE self|EE ext.|EE all ext.|µs|MiB|"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b, m in product(BACKENDS, MODES):
            k = scene, order, b, m
            cells = "|".join(
                pct(hits[k + (kind, target)])
                for kind in ("vt", "ee")
                for target in TARGETS
            )
            print(f"|{b}|{m}|{cells}|{us[k]:.2f}|{memory[k] / 2**20:.2f}|")


if __name__ == "__main__":
    summary(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results")
