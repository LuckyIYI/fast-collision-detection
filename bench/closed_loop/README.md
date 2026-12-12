# Closed-loop cloth test

The scoreboard grades detectors on recorded motion. Here a missed contact changes the simulation: Newton's VBD cloth solver runs unmodified, our detector supplies its contact list, and a separate test counts the places where the cloth has passed through itself.

## Run it

```bash
bash scripts/build_cuda.sh      # NVIDIA; on a Mac, scripts/build.sh (the solver then runs on the CPU)
pip install newton==1.8.0 warp-lang==1.20.0 numpy

# 60-frame check, then the fine crumple: 12 runs each of two detectors
python bench/closed_loop/closed_loop.py --scene crumple --arm bvh8 st-knn --n 64 --frames 60
python bench/closed_loop/closed_loop.py --scene crumple --n 180 --size 0.6 --gap 0.0055 --frames 60 \
    --arm $(yes "bvh8 st-knn" | head -12)
```

Each run adds a line to `closed_loop_out/results.jsonl`. Runs differ even with the same settings, because the GPU sums contact forces in no fixed order, so repeat a detector (as above) and compare how many runs had any penetration.

| Option | What it changes |
|---|---|
| `--scene` | `crumple`: a sheet dropped on its edge. `stack`: five sheets dropped on a ball. `twist`: a sheet wrung by two ends (Newton's `cloth_twist`). |
| `--mesh` | Triangle shape: `right` (as in the Suite v3 grids), `equilateral`, `sliver` (four times longer than wide) or `graded` (three times finer in the middle of the sheet). |
| `--ratio` | Search radius as a multiple of the mean edge length, in place of `--gap`. |
| `--arm` | The detector. `newton` is the reference: Newton's own, with no limit per query. `none` is the control. |
| `--per-iteration` | Search before every solver iteration (5 times a substep) instead of twice a substep. |
| `--rounds N` | Repeat each search N times at the same positions. |
| `--timing FRAME` | Measure milliseconds per frame from that frame on (CUDA). |

`bvh8` keeps 4 pairs per query. To try 8 or 16, change `auto_k` in `core/include/fcd_core.h` and rebuild. For 8 in the other two, build with `-DFCD_ST_KNN_SLOTS=8`.

## Things to know

- **Newton's default detector skips pairs that touch a 1-ring neighbour.** On its own that lets a tight twist penetrate (623 places after 1,000 frames at 2,500 vertices), so the `newton` arm turns the filter off. `newton-default` keeps it.
- **Edge pairs have one owner.** Our detectors list each edge pair once, from the lower-numbered edge, so a query keeps its nearest higher-numbered edges.
- **Our detectors skip 1-ring neighbours too**, unless they are within 2.4 mm (`FCD_LOCAL_CREASE_R2`). To see what that costs, raise it to `(1.0f * 1.0f)` in `core/include/fcd_params.h` and `Sources/FastCollision/Resources/fcd_gpu_common.h`, and rebuild.
- **A penetration** is an edge that passes through a triangle it shares no vertex with, after any frame. One crossing fold can count as several. On a `sliver` crumple, ignore the one counted on the first frame: the sheet is still flat there, and it comes from roundoff.

Results behind the paper's tables, measured on an NVIDIA A10, are in [`results/a10.jsonl`](results/a10.jsonl) (detectors at 1b3d1d3, or at the commit a line names) and, for triangle shapes, [`results/a10_shapes.jsonl`](results/a10_shapes.jsonl) (each line names its detectors' commit, slots and whether the 1-ring filter was on).

## Reproduce the frame-time comparison

From the repository root with Matplotlib installed, run
`python3 paper/figures/src/plot_vbd.py`. It checks all rows of the Newton VBD
table against `results/a10.jsonl` before writing the vector PDF and PNG.

Each point compares the number of 60-frame fine-crumple trials with at least
one penetration (12 trials) with separately measured end-to-end milliseconds
per frame. Timing uses ten substeps per frame and starts at frame 100. Search
counts in the legend are per substep. The two K=8 STNC timing records per
configuration are combined by taking their median. K=4 timings use the original
build, excluding the later control measurements. The higher-capacity BVH8 and
native Newton comparisons remain in the table.

## Native Newton contact capacity on the sliver crumple

The A10 shape log reports 7,877 excess entries and no penetrations for the
native Newton sliver crumple at r/h = 1.2. It omits row capacity. The separate
[capacity sweep](results/sliver_capacity_rtx.jsonl) varies this setting on an
RTX PRO 6000 Blackwell Server Edition, driver 580.159.04, Python 3.11.18,
Newton 1.8.0, Warp 1.20.0 and NumPy 2.4.6, at revision `85b612a`.
The original runs store the capacity in `tag`. New runs also record `rows`.

```sh
# Start with an empty output directory. Each invocation appends three trials.
for cap in 128 512 256; do
    python3 bench/closed_loop/closed_loop.py --arm newton newton newton \
        --scene crumple --mesh sliver --ratio 1.2 --n 180 --size 1.25 \
        --frames 120 --rows "$cap" --tag "rows$cap" --device cuda:0 \
        --out sliver_capacity || exit 1
done
```

| Slots per vertex / edge | Runs with observed overflow | Sum of excess entries per trial, range | Runs with a crossing after frame 0 | Peak crossings after frame 0, range |
|---|---:|---:|---:|---:|
| 128 / 256 | 3/3 | 867,925,710–942,017,451 | 3/3 | 11,740–17,943 |
| 256 / 512 | 3/3 | 9,734,708–11,184,418 | 0/3 | 0 |
| 512 / 1024 | 0/3 | 0 | 0/3 | 0 |

All nine raw traces retain the single frame-zero count described above.
At 128 slots all three runs first show subsequent crossings at frame 22.
The other six have zero counts in frames 1–119. The overflow counter
(`dropped_contacts`) sums excess vertex and edge row entries from **the last
detection of each frame**. It can count a pair repeatedly and misses any
overflow confined to earlier detections. A zero crossing count alone cannot
verify adequate buffer capacity. These three trials per setting characterize
this scene and software stack only.

### Pure Warp arms and independent worlds

With the same Newton and Warp versions, run the solver directly against the
Warp device buffers. These arms need a CUDA device but no compiled project
library. The default arm list is unchanged. `--warp-k` only sets the Warp width.

```sh
python bench/closed_loop/closed_loop.py --device cuda:0 --scene crumple --n 64 \
    --frames 60 --warp-k 8 --arm warp-hash warp-frontier warp-meshlet warp-meshlet-high
```

To compare eight and sixteen triangles per vertex with eight targets per edge,
run this command with and without `--warp-vt-k 16`. The override requires
`--warp-k 8` and supports only `warp-hash` and `warp-frontier`. The output
records the override as `warp_vt_k`. Repeat each run because parallel hash
insertion can change the trajectory.

```sh
python bench/closed_loop/closed_loop.py --device cuda:0 --scene crumple --mesh right \
    --size 0.6 --gap 0.0055 --n 180 --frames 60 --rows 128 --arm warp-hash --warp-k 8 --warp-vt-k 16
```

For detector throughput alone, build the Suite v3 bridge with
`bash scripts/build_warp_benchmark.sh` and run

```sh
python python/bench_warp_worlds.py --backend hash --worlds 1 4 16 --streams 4
python python/bench_warp_worlds.py --backend meshlet --worlds 1 4 16 --streams 4
```

Each world has its own inputs, graph and detector. All replay the same trajectory
prefix. The median GPU time per batch step includes stream synchronization and
first discovery, excluding reset, construction, and validation. The last step
checks pair legality and reports the minimum VT or EE Jaccard similarity to
world zero. Hash insertion order can vary. Similarity measures repeatability,
not recall. These numbers exclude the Newton solver.
