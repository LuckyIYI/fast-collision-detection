# Signed Transport on CUDA: current-pose Top-8

These are the CUDA measurements for [#280](https://github.com/LuckyIYI/fast-collision-detection/issues/280).
The Suite v3 scoreboard checks Top-4 on a few poses. This bench replays the same 13 trajectories
(`bench/scenes.hpp`) at K=8 and compares all 380 poses with an exhaustive reference. It also measures GPU time,
setup, device memory, how often spatial discovery runs, and how long a missed pair stays missed. The engine, its
defaults, the scenes and the frozen oracle are unchanged.

## Reproduce

```sh
scripts/run_signed_transport_bench.sh --accuracy-only --check-reference --out accuracy.jsonl
for r in 1 2 3; do scripts/run_signed_transport_bench.sh --timing-only --out run$r.jsonl; done
python3 bench/signed_transport/summarize.py run1.jsonl run2.jsonl run3.jsonl accuracy.jsonl
```

| | Accuracy | Timing, H100 | Timing, T4 |
|---|---|---|---|
| GPU | H100 80GB HBM3 | H100 80GB HBM3 | Tesla T4 |
| Driver | 580.178.04 | 580.126.16 | 535.309.01 |
| CUDA toolkit | 13.1.115 | 13.1.115 | 13.1.115 |
| Runs | 1 | 3 processes, 40 repetitions each | 3 processes, 40 repetitions each |

`results/` holds the raw logs and the full tables: [H100](results/tables-h100.md), [T4](results/tables-t4.md).
The timing logs were recorded before two later edits to the tie rule. Those edits touch only the scoring.

## Accuracy

Missed pairs, out of 27,405,932 VT and 68,041,360 EE reference pairs. No mode returned an extra, invalid or
duplicate pair.

| Mode | VT missed | EE missed | Longest VT streak | Longest EE streak |
|---|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | 0 | 0 | – | – |
| `signed (cold)` | 0 | 0 | – | – |
| `signed (reuse)` | 0 | 0 | – | – |
| `st-knn (signed exact)` | 0 | 0 | – | – |
| `st-knn (signed s=2)` | 1.331% | 1.762% | 14 | 1 |
| `st-knn (signed fast s=6)` | 4.197% | 3.304% | 5 | 5 |
| `st-knn (hash s=2)` | 2.927% | 5.913% | 30 | 30 |
| `st-knn (fast, s=6)` | 6.683% | 9.200% | 30 | 30 |

- **Missed** means a pair of the exhaustive Top-8 is absent on the same pose, not within a window of steps.
- **Streak** is the number of consecutive steps one reference pair stays missed. Trajectories have up to 30 steps,
  so 30 means the pair was never found.
- **Rounding ties** (full tables) are absent pairs that FP32 rounding could move across a limit. They are counted
  apart from misses. The band is 1e-4 relative in squared distance, at the query radius, at the owner's farthest
  returned pair, and for one-ring pairs at the 2.4 mm crease limit.
- `--check-reference` compares the grid-accelerated reference with `evaluateExhaustive` on every pose of Coarse
  X-Crossing. All 332,801 pairs were identical.

## GPU time

Milliseconds per step, summed over the 13 scenes. Median of three runs.

| Mode | H100 mean | H100 p95 | T4 mean | T4 p95 | Steps with discovery |
|---|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | 1.763 | 1.968 | 7.426 | 8.238 | every step |
| `signed (cold)` | 2.575 | 2.883 | 19.570 | 21.269 | every step |
| `signed (reuse)` | 2.020 | 2.296 | 11.672 | 13.715 | every step |
| `st-knn (signed exact)` | 2.927 | 3.213 | 15.463 | 16.625 | every step |
| `st-knn (signed s=2)` | 2.401 | 3.942 | 13.948 | 24.345 | 54.2% |
| `st-knn (signed fast s=6)` | 1.970 | 3.758 | 11.083 | 23.444 | 42.4% |
| `st-knn (hash s=2)` | 1.304 | 1.566 | 6.538 | 8.445 | 54.2% |
| `st-knn (fast, s=6)` | 1.032 | 1.295 | 4.763 | 6.545 | 42.4% |

- Among the exact modes, `bvh8` has the lowest total on both cards. `signed (reuse)` takes 15% longer on the H100 and
  57% longer on the T4. It is ahead of `bvh8` on one scene, Coarse X-Crossing.
- Scheduled signed discovery misses fewer pairs than hash at the same stride, but its mean time is above exact `bvh8`
  on both cards. `st-knn (signed fast s=6)` is still faster than `bvh8` on 5 scenes on the H100 and 4 on the T4.
- Compare means for the scheduled modes. With s=2, about half the steps are refresh steps, so the p50 falls between
  two kinds of step and says little. The full tables list the two kinds separately.
- `Steps with discovery` counts scheduled refreshes and those triggered by the motion guard. The guard adds 3.9% of
  steps at s=2 and 25.3% at s=6.

Device memory held by one detector, on the largest scene (32K Two-Layer Shear): `bvh8` 15.4 MiB, `signed (cold)`
23.6, `signed (reuse)` 27.6, `st-knn` with hash 36.6, `st-knn` with signed discovery 58.5. Creation and first-step
times are in the full tables.

## Recovery after motion

Each case is repeated at 6 refresh phases on 13 scenes, then held still for 12 steps. The table gives the share of VT
pairs missed on the step of the motion, and how many of the 78 runs reach and keep 0 missed VT pairs within the 12 steps.

| Mode | Jump, first step | Jump, runs at 0 | Shift, first step | Shift, runs at 0 |
|---|---:|---:|---:|---:|
| `st-knn (signed s=2)` | 0.034% | 75 | 11.939% | 72 |
| `st-knn (signed fast s=6)` | 0.000% | 78 | 25.361% | 78 |
| `st-knn (hash s=2)` | 6.435% | 30 | 15.227% | 6 |
| `st-knn (fast, s=6)` | 9.134% | 0 | 27.084% | 0 |

- **Jump** switches from an early frame to the last one. The motion guard sees it.
- **Shift** moves every vertex by 0.45 of the query radius in a random direction, just under the guard's 0.5. It is
  synthetic and shows the worst case for a scheduled refresh.

### Why `signed s=2` does not always reach 0

All of its streaks longer than one step, and all runs that do not reach 0, are VT pairs on 12K Irregular Sleeve, a
mesh where some vertex has 8 or more edges. On such meshes the K=8 `st-knn` kernel without the fast budget may replace
the 8th face with a recently displaced leader (`top.id7 = keep` in `st_prop_vt_kernel`, `cuda/src/st_knn.cu`). It also
does this on refresh steps, where the face it drops is a true Top-8 member. The fast budget compiles this code out.

Removing that one assignment, on the same scene (the refresh-step row comes from a debug print that is not in the bench):

| 12K Irregular Sleeve, `st-knn (signed s=2)`, VT | As is | Without the assignment |
|---|---:|---:|
| Missed on scheduled refresh steps | 80 | 0 |
| Missed on all steps | 10,604 | 10,455 |
| Longest streak | 14 | 1 |
| Recovery runs that reach 0 | 3 of 12 | 12 of 12 |

The replacement was added to recover contacts around shared endpoints, so removing it everywhere may bring those misses
back. This bench does not test that.

## Limits

- The build uses `FCD_ST_KNN_SLOTS=8` with one owner per edge pair. `FCD_CUDA_NEDO=1` builds are not covered.
- Accuracy was measured on the H100 only.
- Timing uses CUDA events around each step and skips the first 5 steps of a trajectory.
- Device memory is the sum of requested bytes. It excludes the CUDA context, allocator rounding and the caller's
  output buffers.
