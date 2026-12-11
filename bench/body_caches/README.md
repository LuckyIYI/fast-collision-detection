# Separate self and external contact caches

**Four slots per class protect contacts a grasp can use. A single list of eight can cover more critical pairs overall.** This experiment compares the two policies for CUDA STNC-Hash and both STNC-Meshlet presets. It builds on [the boundary scenes](../rigid_deformable/README.md) and [the two-sided pinch](../rigid_deformable/BUDGET.md) from [#144](https://github.com/LuckyIYI/fast-collision-detection/pull/144) and [#166](https://github.com/LuckyIYI/fast-collision-detection/pull/166). It leaves the public API, default policies and scoring oracle unchanged.

![Meshlet coverage and closed-loop slip](../../paper/figures/body_caches.png)

The figure uses standard Meshlet. The sphere has 6,916 vertices in the original body order. The replay uses 16 subdivisions per pad edge. Coverage labels are rounded. The [tables for all cases](summary.md) include a separate external-only control.

## What reaches the solver?

At 16 subdivisions per pad edge the pads provide 236,874 eligible samples on the analytic trajectory. Global K=8 covers none of them for any of the three presets. The opposite direction can still support the block.

| Preset | Policy | Pad to block | Block to pad | Median peak slip (mm) |
|---|---|---:|---:|---:|
| Hash, stride 2 | Global 8 | 0 | 63,330 | 0.992 |
| Hash, stride 2 | 4 + 4 parallel | 236,874 | 168,842 | 0.542 |
| Meshlet | Global 8 | 0 | 63,262 | 1.032 |
| Meshlet | 4 + 4 parallel | 236,872 | 168,842 | 0.540 |
| Analytic grid | All samples | 236,874 | 172,692 | 0.532 |

The two counts come from one replay of identical analytic states. A sample needs a triangle covering its normal projection. Counting arbitrary in-radius pairs would miss this distinction. Slip comes from **separate closed-loop runs**, five per cell. Each integrates 1,200 steps of 0.5 ms with the original solver, half-area weights on each side, an 80 g block and two compliant pads. The original uniform-pressure, free-fall, interpolation, force-balance and friction checks run here too.

Across five grids and three presets, median slip with the parallel split stays within 0.031 mm of the analytic result. At 12 subdivisions global K=8 is slightly closer. The external-only control gives similar slip because only external VT samples enter this solver. EE pairs and self contacts participate in detection but supply no force. This setup cannot assess a solver that depends on those contacts.

## What gets displaced?

For each fixed input we score global, self-only and external-only critical Top-4 sets independently. The frozen CPU oracle first enumerates eligible partners within 7.5 mm. Each target filters by body before ranking, then counts slots below 3.75 mm with the original tie rules. A fourth target counts **all** external critical pairs without a rank limit.

On the rolling sphere, standard Meshlet in the original order gives the following totals over three 48-frame replays.

| Policy | External VT Top-4 | All external critical VT | Self VT Top-4 | All external critical EE |
|---|---:|---:|---:|---:|
| Global 4 | 4,287 / 6,405 | 4,287 / 9,369 | 99.99% | 20.21% |
| Global 8 | 6,258 / 6,405 | 8,385 / 9,369 | 100.00% | 38.58% |
| 4 + 4 parallel | 6,405 / 6,405 | 6,405 / 9,369 | 100.00% | 20.21% |

The split buys 147 targeted VT slots but loses 1,980 external critical VT hits in total. It cannot lend idle self slots to a fifth external partner. Lower-edge-ID ownership still matters. Reversing body order raises the split's all-critical EE coverage to 68.99% at an unchanged physical denominator. Across all 18 scene/order/preset comparisons, the split covers fewer total critical external pairs than global 8 for both VT and EE. Its worst self Top-4 loss relative to global 8 is 0.16 percentage points or less.

## What can run in parallel?

| Preset | Serial time / parallel time | Global 8 time / parallel time | Parallel / global 8 allocation |
|---|---:|---:|---:|
| Hash, stride 2 | 1.59–1.67× | 0.94–1.07× | 1.38–1.41× |
| Meshlet | 1.72–1.80× | 1.18–1.24× | 1.42× |
| Meshlet, high recall | 1.69–1.75× | 1.22–1.26× | 1.46× |

Ranges span the platen, sphere and jaws at 24 subdivisions in both body orders. GPU time includes both VT and EE. Two streams reduce elapsed time in all 18 comparisons. Global 4 is faster throughout. The parallel split is consistently faster than global 8 for both Meshlet presets. Hash depends on the scene. No claim about kernel overlap on other hardware or end-to-end simulation time follows from these timings.

- **Policies.** `global4` and `global8` use unfiltered caches. `cross4` searches only across bodies. `serial` and `parallel` both run a self-only and an external-only K=4 detector, with independent discovery, history, hints, pair buffers and counters. Both see one shared read-only position buffer. Serial enqueues both updates in one stream. Parallel forks after input readiness and joins by event before reading either list or reusing positions.
- **Filtering.** The benchmark patches copies of the two K=4 CUDA kernels. Meshlet gathers labels through its vertex permutation. An edge or face takes the label of its first vertex after the host checks uniform face labels. The body test precedes candidate insertion, including temporal reuse. Same-body candidates keep the usual exclusions and close-crease exception. Different bodies cannot share an incident vertex or a topology ring here. External candidates skip these rejection tests. Both searches can still use graph neighbors for discovery. The external list is shared by all other bodies, with no per-object guarantees.
- **Audit.** Startup verifies edge indexing and capacities. Each scored frame checks counts, IDs, canonical EE ownership, per-query budgets, class membership and duplicate keys. No emitted pair fell outside the frozen oracle in 25,920 scored rows. Scoring includes frame zero, three runs starting with empty caches and no temporal scoring window. Hash updates may vary across launches.
- **Timing.** Warm up for one trajectory, then rotate and reverse policy order across 20 repeats. Record CUDA events after staging each input at a fixed address and after the join. Report the median of the 44-frame means after omitting frames 0–3 of each run. Exclude construction, resets, input copies, host readback, combining the two lists, oracle and solver. The time CSV stores µs per step.
- **Memory.** The single-threaded Linux driver intercepts dynamic CUDA runtime calls and counts live requested `cudaMalloc` bytes after a first step. This includes inputs, outputs and backend allocations. It excludes allocator rounding, context, modules, graph internals, host memory and replay storage. The two filtered libraries also declare four 64 KiB device label arrays in total, outside that measure. They support a single fixed topology of up to 16,384 vertices per loaded variant. Duplicated topology and work buffers make this a prototype. A production implementation could share immutable geometry and allow unused slots to overflow into the other list.

## Reproduce

The measured build uses Linux, GCC 11.4, CUDA 12.8.93, driver 580.159.04 and an RTX PRO 6000 Blackwell Server Edition. The base is `cc90dbd` with the eight-slot Meshlet VT uniqueness fix. Use Bash and GNU patch from the repository root. Set `FCD_CUDA_ARCH` if the native default is unsuitable.

```bash
bash bench/body_caches/build.sh
out=.build/body-caches
"$out/bench" score 3 0 > "$out/score.csv"
"$out/bench" time 20 0 > "$out/time.csv"
"$out/bench" grasp 5 0 > "$out/grasp.csv"
python3 bench/body_caches/summarize.py "$out" > "$out/summary.md"
```

The last argument selects all cases with zero. For a shorter run, score or time accepts 1–3 for the platen, sphere and jaws, then 4–6 for the reversed versions. The published scoring run used three processes, one per scene with the two orders in sequence, concatenated in case order. Timing used one process in a separate GPU run. Grasp accepts a single even grid size from 6 to 40. In its CSV, `rep=-1` denotes the analytic replay and the peak column is unused. The validator expects complete runs.

For the checked-in data, use Python 3.10+ and Matplotlib 3.6+ for the figure only.

```bash
python3 bench/body_caches/summarize.py
python3 bench/body_caches/test_summary.py
python3 paper/figures/src/plot_body_caches.py
make -C paper
```
