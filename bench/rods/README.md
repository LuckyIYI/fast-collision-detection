# Rods, cables and worm piles on the CUDA segment API (#197)

This benchmark runs the indexed-segment queries in
[`cuda/include/fast_collision_segments.h`](../../cuda/include/fast_collision_segments.h) on rod
scenes that move like piles and cables. It compares the stateless query with the temporal pairs and
candidate tiles from #192, checks on every call that they return the same contacts, and sweeps the
padding and the budget. CUDA only. #208 covers the Metal side on an Apple M3 (`bench/segments/`).

## Running it

```bash
bash bench/rods/run_rods.sh                 # full run: ~50 min on an RTX 3090, ~16 min on a V100
bash bench/rods/run_rods.sh --quick         # small scenes, ~10 s
bash bench/rods/run_rods.sh --scene worms --csv worms.csv
```

`FCD_CUDA_ARCH` selects the target, as in `scripts/build_cuda_segments.sh`. Tables go to stdout as
Markdown and progress to stderr. `--csv` writes one row per query and setting.

## Scenes

All rods have a 1 mm radius and 4 mm segments. Each segment gets a 1.75 mm query radius, so a pair
is reported when the rods are within 3.5 mm (two radii plus a 1.5 mm margin). Each scene makes
3,000 queries, one per solver step at 1,200 Hz (2.5 s).

| Scene | Segments | What happens |
|---|---:|---|
| spaghetti 32x1024 | 32,768 | 32 strands coiled as helices drop into a 220 mm pot. From 0.6 s a 16 mm stirrer circles the pot at 0.3 m/s. |
| spaghetti 64x2048 | 131,072 | The same with 64 longer strands in a 378 mm pot. |
| worms 8192x4, 4096x8, 2048x16 | 32,768 | Short stiff rods (4, 8 or 16 segments) stacked crosswise drop into a 160 mm box. From 0.5 s the box shakes sideways (10 mm at 5 Hz, peak 1 g). |
| bundle 64x512 | 32,768 | 64 parallel cables clamped at both ends. One clamp twists at 8 rad/s and slides in at 0.2 m/s, so the sagging bundle winds up. Replayed without labels and with one `body_id` per cable. |
| spaghetti 32x1024, shuffled | 32,768 | The 32x1024 trajectory with the segments in random order. |

Segments are stored strand by strand, so each 8-segment meshlet is a piece of one rod (or two short
worms). The shuffled replay shows what happens when that is not the case.

## How it works

**Trajectories.** A small position-based rod solver moves the rods. Each step runs 12 iterations.
Stretch and bending are distance constraints solved with colored Gauss-Seidel. Rod contacts are
averaged Jacobi projections with Coulomb-style friction. The pot, box, stirrer and clamps are
kinematic. Every rod contact comes from `fcd_cuda_segments_encode` at the start of the step. A
vertex moves at most 0.75 mm per step, half the margin, so the reported pairs include every contact
the solver can reach before the next query. All positions passed to the queries stay on the GPU.

This is not a Cosserat model (no twist, simple bending), but the motion is smooth and rods rarely
sink into each other: in every scene, fewer than 0.03% of touching pairs overlap by more than half a
radius. The result files list, for each scene, the largest move per call, that share, the deepest
overlap and the largest stretch.

**Replay.** Each stored input then goes through the stateless query, temporal pairs and candidate
tiles. Each query is captured once as a CUDA graph and replayed on every input, with events around
the graph, so the times are GPU time per call without host launch overhead. Every setting runs
three times from a new handle. The tables give the median of the three means, the 95th percentile
over all calls and, separately, the first call, when every meshlet refreshes. Candidate-tile times
do not include a narrow phase.

**Checks.** A separate pass runs all three queries on every input and checks that:

- temporal pairs equal the stateless pairs on every call without a budget overflow,
- every stateless pair is covered by a set bit of a candidate tile, and
- on five calls per replay, the stateless pairs equal an independent CPU reference (the scalar
  distance from `cuda/tests/segments.cu`, with a uniform grid).

The same pass counts the meshlets that refresh on each call and the largest number of overlapping
meshlet boxes any meshlet finds ("Max neighbors", the number the budget has to hold). These come
from the handle's internal state, so the harness compiles `cuda/src/segments.cu` into itself. Timed
runs do not read them. "Cache MiB" is what `fcd_cuda_segments_enable_temporal` allocates.

Each GPU generates its own trajectories, and float atomics make them differ slightly from run to
run. The RTX 3090 and V100 tables therefore use very similar but not identical inputs.

## Results

Padding 0.5 mm, budget 512, mean GPU time per call over 2,999 calls after the first. The speedup is
over the stateless query on the same inputs. A dash means the budget overflowed on some calls. The
full tables, with the padding and budget sweeps, p95 and first-call times, are in
[`results/rtx3090.md`](results/rtx3090.md) and [`results/v100.md`](results/v100.md), with CSV next
to them. Both GPUs are in one Linux host (Ubuntu 22.04.5, CUDA 12.0, driver 580.196.07) and ran at
the same time. All timed work stays on each GPU.

| Scene | GPU | Stateless | Temporal pairs | Candidate tiles | Refreshed per call | Max neighbors | Overflow calls |
|---|---|---:|---:|---:|---:|---:|---:|
| spaghetti 32x1024 | RTX 3090 | 4.34 ms | 1.42 ms (3.1×) | 0.096 ms (45×) | 10.9% | 276 | 0 |
| | V100 | 1.33 ms | 0.247 ms (5.4×) | 0.122 ms (11×) | 10.3% | 271 | 0 |
| spaghetti 64x2048 | RTX 3090 | 14.9 ms | 6.27 ms (2.4×) | 0.334 ms (45×) | 11.9% | 350 | 0 |
| | V100 | 3.02 ms | 0.950 ms (3.2×) | 0.423 ms (7.1×) | 11.7% | 346 | 0 |
| worms 8192x4 | RTX 3090 | 4.21 ms | 1.73 ms (–) | 0.201 ms (–) | 24.6% | 605 | 680 |
| | V100 | 1.28 ms | 0.377 ms (–) | 0.235 ms (–) | 24.6% | 514 | 7 |
| worms 4096x8 | RTX 3090 | 4.05 ms | 1.60 ms (2.5×) | 0.139 ms (29×) | 24.3% | 299 | 0 |
| | V100 | 1.24 ms | 0.305 ms (4.1×) | 0.169 ms (7.3×) | 24.4% | 315 | 0 |
| worms 2048x16 | RTX 3090 | 3.86 ms | 1.59 ms (2.4×) | 0.130 ms (30×) | 23.5% | 278 | 0 |
| | V100 | 1.22 ms | 0.295 ms (4.1×) | 0.158 ms (7.7×) | 23.4% | 269 | 0 |
| bundle 64x512 | RTX 3090 | 3.60 ms | 1.44 ms (2.5×) | 0.087 ms (41×) | 28.8% | 130 | 0 |
| | V100 | 1.13 ms | 0.235 ms (4.8×) | 0.112 ms (10×) | 28.8% | 130 | 0 |
| bundle 64x512, body_ids | RTX 3090 | 3.59 ms | 1.37 ms (2.6×) | 0.091 ms (39×) | 28.8% | 130 | 0 |
| | V100 | 1.19 ms | 0.234 ms (5.1×) | 0.118 ms (10×) | 28.8% | 130 | 0 |
| spaghetti 32x1024, shuffled | RTX 3090 | 4.36 ms | – | – | 23.0% | 4,096 | 3,000 |
| | V100 | 1.39 ms | – | – | 21.0% | 4,096 | 3,000 |

## What we found

**Both temporal queries are exact here.** On both GPUs, temporal pairs matched the stateless pairs
on every call without an overflow, and every stateless pair was covered by a candidate tile. The
stateless pairs matched the CPU reference on every sampled call, about 1.1 million pairs per 32K
replay.

**Dense piles need budgets in the hundreds.** At 0.5 mm padding, the most meshlet boxes (its own
included) that one meshlet overlaps is 130 in the bundle and 270–600 in the pot and the box. Budgets
of 16 to 128 overflowed on most calls in every scene. The bundle came closest, with about 50
overflow calls at 128. A budget of 512 held everywhere except for the 4-segment worms (680 overflow
calls in the RTX 3090 run, 7 in the V100 run). At 512 the cache takes 65 MiB for 32,768 segments,
against 2.1 MiB for the stateless handle, and 260 MiB for 131,072. More padding needs more budget:
from no padding to 2 mm, the maximum grows from 110–270 to 190–880. An 8-segment meshlet here is a
32 mm piece of a 2 mm rod, so pieces of many other rods pass through its box.

**On GeForce cards the double-precision distance test dominates.** On the RTX 3090, temporal pairs
are only 2.4–3.1× faster than stateless, while candidate tiles are 29–45× faster. In nsys, `recheck`
takes 91–95% of the temporal-pair time on the 3090 and 44–55% on the V100. `traverse` takes 98% of
the stateless time on the 3090. Both kernels test distances in double, and GeForce cards run FP64 at
1/64 of the FP32 rate. The stateless query is 3.2–4.9× slower on the 3090 than on the V100, even
though the 3090 is faster at producing tiles. A float test with a conservative tolerance in front of
the double test might recover most of this. I have not tried it. In the 32K scenes on the 3090, the
pair query is fastest with no padding, because padding adds candidates (2.5 set bits per pair at 0
mm, 4.2 at 0.5 mm and 12 at 2 mm in the 32K spaghetti).

**Once the narrow phase is cheap, `discover` is the next cost.** On the V100, `discover` takes
33–44% of the temporal-pair time. In the 32K spaghetti it also takes 70% of the candidate-tile time
on the V100 and 76% on the 3090. Each refreshed meshlet scans every meshlet box. Going from 4,096 to
16,384 meshlets (spaghetti, 11–12% refreshed per call), its time per call grew 3.2× on the 3090 and
3.5× on the V100. That is where a hierarchical or hashed group refresh, as #197 suggests, would pay
off.

**A scene that moves together refreshes everything at once.** Averaged over a run, 17–46% of
meshlets refresh per call at 0.25 mm padding, 10–29% at 0.5 mm, 3–8% at 2 mm, and all of them with
no padding. The worst single call is much worse. In the pot and the bundle, some call refreshed
every meshlet at every padding, and in the worm box the worst call refreshed 62–98% of them.
Everything starts at rest and falls together, so most meshlets leave their padded boxes on the same
call.

**Segment order matters most.** With the segments shuffled, every meshlet box spans the pot and
overlaps all 4,096 meshlets, so a budget of 512 overflowed on every call. With the budget at 4,096
the queries work, but temporal pairs are slower than stateless (0.59× on the 3090, 0.41× on the
V100) and the cache takes 513 MiB.

**`body_ids` made no difference in this bundle.** No cable touched itself, so both replays produced
the same pairs in nearly the same time.

The kernel shares above come from Nsight Systems, with padding 0.5 mm and budget 512:

```bash
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    .build/rods/rods --scene "spaghetti 32x1024" --profile pairs --pad 0.5 --budget 512
nsys stats --report gpukernsum report1.nsys-rep
```

`--profile` accepts `stateless`, `pairs` or `tiles` and times a single setting without the checks.

## Not covered

- Metal. There is no Mac here; see #208.
- Warp or Newton baselines on capsules.
- Rod twist. The solver has stretch, bending, contact and friction only.
