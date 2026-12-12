# Native 1D segments on Metal

This benchmark for [#197](https://github.com/LuckyIYI/fast-collision-detection/issues/197)
compares full stateless 4-ary BVH pairs, temporal 8-segment meshlet pairs, and conservative
8×8 candidate tiles on identical moving indexed polylines. Tile time ends before narrow phase.

| Scene | Strands × edges | Radius (m) | Prescribed motion |
|---|---:|---:|---|
| Spaghetti | 16 × 512 | 0.0037 | Eccentric helices twist, drop and lose pitch as the strands pile up. |
| Short worms | 2,048 × 8 | 0.0041 | Eight layers settle and churn inside a bounded volume. |
| Routed harness | 64 × 128 | 0.0037 | A twisted 8×8 bundle bends along a common centreline. |

The harness runs twice on identical vertices, once with per-cable body IDs (cross only)
and once with nil IDs (self + cross). All three families use a shared vertex index between
adjacent edges, so adjacent edges are excluded. The trajectories are deterministic kinematics
in metres with no contact-response solver.

## Apple M3 results

Apple M3 (10 GPU cores), macOS 27.2 (26B123), Apple Swift 6.2.3, engine revision
`e9e922a8824591a308aa5533663dd3876fe967a0`. One 48-step measured trajectory per row after
four warmup steps. The table holds padding at 0.002 m and budget at 256, where both temporal
modes completed every step for every scene. Times are arithmetic mean GPU ms/step;
parentheses give speedup over the same row's BVH. Refresh is the mean fraction of groups
refreshed per step. Buffer sizes are peak MiB in BVH / pairs / tiles order.

| Scene | Motion | BVH ms | Exact pairs ms | Candidate tiles ms | Refresh | Buffer MiB |
|---|---|---:|---:|---:|---:|---:|
| Spaghetti | slow | 2.665 | 0.629 (4.24×) | 0.081 (32.75×) | 23.6% | 2.65 / 10.94 / 12.94 |
| Spaghetti | aggressive | 2.658 | 1.526 (1.74×) | 0.337 (7.89×) | 82.1% | 2.65 / 10.94 / 12.94 |
| Worms | slow | 1.196 | 0.432 (2.77×) | 0.091 (13.21×) | 25.2% | 3.32 / 19.91 / 21.91 |
| Worms | aggressive | 1.911 | 0.845 (2.26×) | 0.272 (7.02×) | 99.9% | 3.32 / 19.91 / 21.91 |
| Harness / all | slow | 1.931 | 0.895 (2.16×) | 0.126 (15.38×) | 11.2% | 2.65 / 10.94 / 12.94 |
| Harness / all | aggressive | 2.034 | 1.019 (2.00×) | 0.225 (9.04×) | 78.5% | 2.65 / 10.94 / 12.94 |
| Harness / cross | slow | 1.906 | 0.864 (2.21×) | 0.101 (18.94×) | 11.2% | 2.68 / 10.98 / 12.98 |
| Harness / cross | aggressive | 2.690 | 0.987 (2.73×) | 0.221 (12.16×) | 78.5% | 2.68 / 10.98 / 12.98 |

**Discover cost.** With aggressive worms and 0.002 m padding, 99.88% of groups refreshed
per step. Isolated discover took 0.241 ms against 0.272 ms for the full tile query. Each
refreshed group scans all 2,048 group boxes, making this a useful case for testing a
hierarchical group search. With slow worms and 0.010 m padding, 41 steps refreshed at least
one group and seven fully reused the cache. The corresponding tile times were 0.091 and
0.045 ms, with isolated discover at 0.053 and 0.004 ms. Wider envelopes also add narrow-phase
work: at 0.010 m the slow cross-only harness took 2.898 ms for exact pairs versus 1.906 ms
for BVH (0.66×), despite refreshing just 1.64% of groups per step.

**Overflow and recovery.** Budget 8 overflowed on all 48 measured steps in both motion
regimes for every scene and padding. At budget 256, aggressive spaghetti with 0.010 m
padding first overflowed at frame 5 and remained over budget for the final 47 steps.
Including stateless fallback, that exact-pair run cost 4.369 ms/step versus 2.658 ms
for BVH. Every fallback matched the reference. Across the 34 mode/configuration runs that
encountered a sentinel, the fresh 512-slot cache recovered exact pairs and covering tiles
on the first failing frame. The sweep does not test a sustained 512-slot trajectory.

**Verification.** Across both padding and budget values, all 721 successful measured
exact-pair queries matched the full BVH set and all 721 corresponding tile queries covered
every true pair (29,155,873 pair instances, zero misses). The other 815 measured queries
per temporal mode emitted a budget sentinel. All eight full-size CPU verification frames
matched BVH. The fixed-parameter table above includes 384 successful measured queries
per mode.

[Full sweep CSV](results/m3/sweep.csv) · [Raw per-frame JSON, including warmup](results/m3/frames.json)

## CPU verification frame

Independent full-scene CPU contact counts at frame 28. The two harness rows use
identical geometry. Filtering removes exactly the 8,045 slow or 8,064 aggressive
same-cable contacts.

| Scene / filter | Slow self | Slow cross | Aggressive self | Aggressive cross |
|---|---:|---:|---:|---:|
| Spaghetti | 12,253 | 32,748 | 17,548 | 93,819 |
| Worms | 0 | 10,591 | 0 | 31,151 |
| Harness / all | 8,045 | 38,344 | 8,064 | 37,387 |
| Harness / cross | 0 | 38,344 | 0 | 37,387 |

## Reproduce

From the repository root on a Metal-capable Mac with the Swift toolchain:

```sh
bash bench/segments/run_metal.sh
```

The default output is `.build/segments-benchmark/results/{frames.json,sweep.csv}`.
Pass an output directory to save elsewhere, or `--build-only` to compile.
Set `FCD_RELEASE_DIR` to reuse an existing SwiftPM release build directory.
The launcher waits for other `fcd-bench` processes before timing. It compiles the production
segment engine with optimization and loads its release resource bundle. A benchmark-only extension
exposes the cached group stamps, buffer lengths, and isolated discover dispatch. The public
library, shader and SwiftPM targets use their existing sources.

## Measurement and correctness

- The slow and aggressive replays advance trajectory time by 0.012 and 0.16 per frame.
  Each configuration starts at frame 0 with an independent engine. Frames 0–3 warm the cache,
  and frames 4–51 contribute to arithmetic means. Both temporal modes sweep the Cartesian
  product of 0.002/0.010 m padding and 8/256 neighbor slots per meshlet.
- GPU time covers one synchronous detector command buffer per frame, with full output enabled
  (262,144 pairs or tiles). CPU generation, uploads, readback, comparison and waiting are
  outside the GPU timestamp interval. These timings have a different submission cadence from
  the 120-step batched moving lattice in the issue.
- A group refresh is observed when its GPU stamp equals the current device clock. A refresh
  step has at least one such group. A separate engine replays the same frames and times eight
  back-to-back dispatches of the production discover kernel on the frame's actual buffers.
  Its per-dispatch time includes the barrier and amortized command-buffer overhead.
  Discover includes neighbor scanning **and** mask construction. The isolated time is an
  estimate of stage cost under replay, not an additive timestamp slice of the timed query.
- Buffer bytes sum the actual lengths of all engine-owned Metal buffers, including unused BVH
  storage in temporal mode, input, output, cache, and any output allocated by fallback.
  The metric excludes allocator rounding, pipelines, driver memory and the separate verifier
  and profiling engines.
- For each frame, compare the complete unordered temporal pair set to the BVH set and test
  every BVH pair against its oriented tile mask. Reject truncated output, invalid pairs, and
  duplicate exact pairs or tiles. Frame 28 of **each scene, filter and motion** also checks
  the full BVH set against independent double-precision segment distance on the CPU.
  The CPU sweep prunes only pairs whose intervals on x prove they are out of reach.
- Each budget sentinel discards the output and triggers a stateless query on the same engine
  and frame. Its exact set must match the reference. On the first sentinel of each replay,
  a fresh 512-slot engine must recover both exact pairs and covering tiles on that frame.
  The original small-budget run continues to expose subsequent overflows. The CSV suppresses
  speedup for incomplete runs and includes the actual cost of fallback in `effective_gpu_ms`.

`frames.json` contains per-frame timings, refresh counts, exact and same-strand contact
counts, verification-frame markers, fallback times and recovery events. Counts on a
successful temporal row have passed the pair-set or tile-mask checks. Missing output
counts denote the overflow sentinel. `sweep.csv` reports one row per configuration.
Regenerate it with `python3 bench/segments/summarize.py path/to/frames.json`.
