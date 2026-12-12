"""Run from the source root. Fresh processes, reversed second pass."""

import array
import csv
import gzip
import itertools
import os
import subprocess
import sys
import tempfile
from pathlib import Path

binary = Path(".build/cuda/scale").resolve()
tracer = binary.with_name("trace.so")


def run(out, case, folder, reps, validate, trace=False):
    s, e, n, h, g, r = case
    key = "-".join(map(str, case))
    env = os.environ.copy()
    if trace:
        env["LD_PRELOAD"] = str(tracer)
    path = out / (("trace-" if trace else "run-") + key + ".csv")
    cmd = [str(binary), *map(str, [s, e, n, h, g, reps, int(validate)])]
    print(path.name, flush=True)
    cp = subprocess.run(cmd, cwd=folder, env=env, stdout=subprocess.PIPE, check=True)
    if trace:
        with gzip.open(str(path) + ".gz", "wb") as f:
            f.write(cp.stdout)
    else:
        path.write_bytes(cp.stdout)


def compare(out, a, b, case):
    files = sorted(x.name for x in a.glob("*.bin"))
    if files != sorted(x.name for x in b.glob("*.bin")) or len(files) != 18:
        raise ValueError("missing pair outputs for " + str(case))
    with (out / ("diff-" + "-".join(map(str, case)) + ".csv")).open("w") as f:
        writer = csv.writer(f)
        for name in files:
            x, y = (set(array.array("Q", (folder / name).read_bytes())) for folder in (a, b))
            writer.writerow([name, len(x), len(y), len(x - y), len(y - x)])


def measure(out):
    cases = list(itertools.product((64, 32), (8, 64, 256, 1024), (0, 1)))
    for r in (1, 2):
        for s, e, h in cases if r == 1 else reversed(cases):
            with tempfile.TemporaryDirectory() as tmp:
                dirs = [Path(tmp) / str(i) for i in range(2)]
                first = (h + (s == 32) + (e in [64, 1024]) + r) % 2
                for g in (first, 1 - first):
                    dirs[g].mkdir()
                    run(out, (s, e, 8, h, g, r), dirs[g], 6, r == 1)
                if r == 1:
                    compare(out, *dirs, (s, e, 8, h))
    # Independent single-stream direct control for the shared-topology cases.
    for s, e in itertools.product((32, 64), (8, 64, 256, 1024)):
        with tempfile.TemporaryDirectory() as tmp:
            run(out, (s, e, 1, 1, 0, 1), tmp, 6, False)


def trace(out):
    for s, e, g in itertools.product((32, 64), (8, 256), (0, 1)):
        with tempfile.TemporaryDirectory() as tmp:
            run(out, (s, e, 8, 1, g, 0), tmp, 1, False, True)


def depth(out):
    # One process per mode: identical per-worker event placement, with/without host waits.
    for s, e in ((32, 256), (64, 256), (64, 1024)):
        for r in (1, 2):
            for g in (2, 3) if r == 1 else (3, 2):
                with tempfile.TemporaryDirectory() as tmp:
                    run(out, (s, e, 8, 1, g, r), tmp, 6, r == 1)


def smoke(out):
    from analyze_scale import parse_run

    with tempfile.TemporaryDirectory() as tmp:
        dirs = []
        for g in range(4):
            folder = Path(tmp) / str(g)
            folder.mkdir()
            dirs.append(folder)
            run(out, (32, 64, 8, 1, g, 1), folder, 6, True)
            parse_run(out / f"run-32-64-8-1-{g}-1.csv", 64, g, True)
        compare(out, *dirs[:2], (32, 64, 8, 1))


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir(exist_ok=True)
    {"measure": measure, "trace": trace, "depth": depth, "smoke": smoke}[sys.argv[2]](out)
