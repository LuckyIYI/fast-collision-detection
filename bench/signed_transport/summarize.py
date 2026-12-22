#!/usr/bin/env python3
"""Turn logs of scripts/run_signed_transport_bench.sh into Markdown tables.

    python3 bench/signed_transport/summarize.py run1.jsonl [run2.jsonl run3.jsonl]

Accuracy, streaks, refresh and recovery come from the first log that has them. Timing and setup are
the median over the logs, with the lowest and highest run in brackets.
"""
import json
import statistics
import sys
from collections import defaultdict


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def check_scenes(logs):
    """Refuse to add up logs that cover different scenes or lack a mode."""
    for kind in ("accuracy", "timing"):
        seen = {frozenset((r["scene"], r["mode"]) for r in rows if r["kind"] == kind) for rows in logs}
        seen.discard(frozenset())
        if len(seen) > 1:
            sys.exit(f"the logs hold different sets of {kind} scenes")
        for pairs in seen:
            if len(pairs) != len({s for s, _ in pairs}) * len({m for _, m in pairs}):
                sys.exit(f"a {kind} log is incomplete")


def first_with(logs, kind):
    for rows in logs:
        found = [r for r in rows if r["kind"] == kind]
        if found:
            return found
    return []


def modes_of(rows):
    return list(dict.fromkeys(r["mode"] for r in rows))


def table(title, header, rows):
    if not rows:
        return
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|---|" + "---:|" * (len(header) - 1))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")


def spread(values, digits=3, scale=1.0):
    v = [x * scale for x in values]
    mid = f"{statistics.median(v):.{digits}f}"
    return mid if len(v) == 1 else f"{mid} ({min(v):.{digits}f}–{max(v):.{digits}f})"


def percentile_of_counts(counts, q):
    """Length L such that at least a fraction q of the streaks are L steps or shorter."""
    total = sum(counts)
    seen = 0
    for length, n in enumerate(counts):
        seen += n
        if n and seen >= q * total:
            return length
    return 0


def accuracy(logs):
    rows = first_with(logs, "accuracy")
    out = []
    for m in modes_of(rows):
        for c in ("VT", "EE"):
            sel = [r for r in rows if r["mode"] == m and r["channel"] == c]
            t = {k: sum(r[k] for r in sel) for k in
                 ("poses", "expected", "missed", "critical", "critical_missed", "tied", "extra", "invalid", "duplicate")}
            worst = max(sel, key=lambda r: r["missed"] / max(1, r["expected"]))
            share = 100 * worst["missed"] / max(1, worst["expected"])
            out.append([f"`{m}`", c, t["poses"], f"{t['expected']:,}", f"{t['missed']:,}",
                        f"{100 * t['missed'] / max(1, t['expected']):.3f}%",
                        f"{t['critical_missed']:,} of {t['critical']:,}",
                        f"{share:.2f}% ({worst['scene']})" if worst["missed"] else "0",
                        f"{t['tied']:,}", t["extra"], t["invalid"], t["duplicate"]])
    table("Current-pose Top-8 against the exhaustive reference, every pose",
          ["Mode", "Channel", "Poses", "Expected", "Missed", "Missed share", "Missed below 0.5r", "Worst scene",
           "Rounding ties", "Extra", "Invalid", "Duplicate"], out)


def streaks(logs):
    rows = first_with(logs, "streak")
    out = []
    for m in modes_of(rows):
        for c in ("VT", "EE"):
            total, still, longest = defaultdict(int), 0, 0
            for r in rows:
                if r["mode"] != m or r["channel"] != c:
                    continue
                still += sum(r["open_at_end"])
                for length, n in enumerate(r["ended"]):
                    total[length] += n
                longest = max([longest] + [i for i, n in enumerate(r["ended"]) if n]
                              + [i for i, n in enumerate(r["open_at_end"]) if n])
            counts = [total[i] for i in range(max(total) + 1)] if total else []
            n = sum(counts)
            if not n:
                out.append([f"`{m}`", c, 0, "–", "–", "–", longest or "–", f"{still:,}"])
                continue
            mean = sum(i * x for i, x in enumerate(counts)) / n
            out.append([f"`{m}`", c, f"{n:,}", f"{100 * counts[1] / n:.1f}%", f"{mean:.2f}",
                        percentile_of_counts(counts, 0.95), longest, f"{still:,}"])
    table("Missed-contact streaks (consecutive steps one reference pair stays missed)",
          ["Mode", "Channel", "Ended streaks", "One step long", "Mean", "p95", "Longest, open ones included",
           "Still missed at the last step"], out)


def refresh(logs):
    rows = first_with(logs, "refresh")
    out = []
    for m in modes_of(rows):
        sel = [r for r in rows if r["mode"] == m]
        steps = "".join(r["steps"] for r in sel)
        shares = [(100 * (1 - r["steps"].count(".") / len(r["steps"])), r["scene"]) for r in sel]
        out.append([f"`{m}`", len(steps), f"{100 * steps.count('s') / len(steps):.1f}%",
                    f"{100 * steps.count('m') / len(steps):.1f}%",
                    f"{100 * (1 - steps.count('.') / len(steps)):.1f}%",
                    f"{min(shares)[0]:.0f}% ({min(shares)[1]})", f"{max(shares)[0]:.0f}% ({max(shares)[1]})"])
    table("Steps that ran spatial discovery",
          ["Mode", "Steps", "Scheduled", "Motion guard", "Total", "Lowest scene", "Highest scene"], out)


def recovery(logs):
    rows = first_with(logs, "recovery")
    for event, title in (("jump", "Recovery after a jump to the last frame"),
                         ("shift", "Recovery after every vertex moves 0.45 radius, below the motion guard")):
        out = []
        for m in modes_of(rows):
            for c in ("VT", "EE"):
                sel = [r for r in rows if r["mode"] == m and r["channel"] == c and r["event"] == event]
                expected = sum(r["expected"] for r in sel)
                curve = [sum(r["missed"][i] for r in sel) for i in range(len(sel[0]["missed"]))]
                lengths = []
                for r in sel:
                    bad = [i for i, x in enumerate(r["missed"]) if x]
                    lengths.append(bad[-1] + 1 if bad else 0)
                full = len(sel[0]["missed"])

                def show(x, full=full):
                    return f"over {full - 1}" if x >= full else f"{x:g}"
                cells = [f"{100 * curve[i] / max(1, expected):.3f}%" for i in (0, 1, 2, 5, full - 1)]
                out.append([f"`{m}`", c, *cells, f"{sum(x < full for x in lengths)} of {len(lengths)}",
                            f"{show(statistics.median_high(lengths))} / {show(max(lengths))}"])
        table(title, ["Mode", "Channel", "Missed at step 0", "Step 1", "Step 2", "Step 5", "Step 11",
                      "Runs at 0 by step 11", "First step that stays at 0, median / max"], out)


def timing(logs):
    runs = [[r for r in rows if r["kind"] == "timing"] for rows in logs]
    runs = [r for r in runs if r]
    if not runs:
        return
    scenes = len({r["scene"] for r in runs[0]})
    # The same scenes for every scheduled mode: those where each of them has both kinds of step.
    both = None
    for m in modes_of(runs[0]):
        sel = [r for r in runs[0] if r["mode"] == m]
        if any("refresh_p50_ms" in r for r in sel):
            have = {r["scene"] for r in sel if "refresh_p50_ms" in r and "quiet_p50_ms" in r}
            both = have if both is None else both & have
    both = both or set()
    out = []
    for m in modes_of(runs[0]):
        def total(key):
            return [sum(r[key] for r in rows if r["mode"] == m) for rows in runs]
        row = [f"`{m}`", spread(total("p50_ms")), spread(total("p95_ms")), spread(total("mean_ms"))]
        scheduled = both and any(r["mode"] == m and "refresh_p50_ms" in r for r in runs[0])
        for key in ("refresh_p50_ms", "quiet_p50_ms"):
            row.append(spread([sum(r[key] for r in rows if r["mode"] == m and r["scene"] in both) for rows in runs])
                       if scheduled else "–")
        out.append(row)
    table(f"GPU ms per step, summed over {scenes} scenes, {len(runs)} run(s)",
          ["Mode", "Sum of p50", "Sum of p95", "Sum of means", f"Refresh step p50, {len(both)} scenes",
           f"Quiet step p50, {len(both)} scenes"], out)


def setup(logs):
    runs = [[r for r in rows if r["kind"] == "setup"] for rows in logs]
    runs = [r for r in runs if r]
    if not runs:
        return
    out = []
    for m in modes_of(runs[0]):
        def total(key):
            return [sum(r[key] for r in rows if r["mode"] == m) for rows in runs]
        largest = max((r for r in runs[0] if r["mode"] == m), key=lambda r: r["device_bytes"])
        out.append([f"`{m}`", spread(total("create_ms"), 0), spread(total("first_step_ms"), 1),
                    f"{total('device_bytes')[0] / 2**20:.1f}",
                    f"{largest['device_bytes'] / 2**20:.1f} ({largest['scene']})"])
    table("Setup time and device memory, summed over scenes",
          ["Mode", "Create, ms", "First step, ms", "Device memory, MiB", "Largest scene, MiB"], out)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    logs = [load(p) for p in sys.argv[1:]]
    check_scenes(logs)
    for kind in ("accuracy", "timing"):
        used = [rows for rows in logs if any(r["kind"] == kind for r in rows)]
        names = {r["device"] for rows in used for r in rows if r["kind"] == "meta"}
        if names:
            print(f"{kind.capitalize()} device: {', '.join(sorted(names))}  ")
    for report in (accuracy, streaks, refresh, recovery, timing, setup):
        report(logs)


if __name__ == "__main__":
    main()
