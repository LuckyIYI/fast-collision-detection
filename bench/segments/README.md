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
