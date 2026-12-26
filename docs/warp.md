# Pure Warp collision detection

The detector in [`python/fast_collision_warp.py`](../python/fast_collision_warp.py) implements approximate spatio-temporal Top-K vertex-triangle and edge-edge proximity detection. GPU detection uses Warp kernels exclusively. NumPy builds fixed topology and a Morton query ordering once. The CUDA library and C++ oracle bridge are used only by the comparison benchmark.

## Use it

Run `uv sync --locked` from the repository. The locked environment uses Warp 1.20.0; Python 3.11 or newer is required. Add `python/` to `PYTHONPATH` when importing the detector from a solver.

```python
import warp as wp
from fast_collision_warp import WarpCollisionDetector

detector = WarpCollisionDetector(rest_positions, faces, query_radius=0.0075)
positions_gpu = wp.array(rest_positions, dtype=wp.vec3, device="cuda")

# Compile before capture, then start a fresh trajectory.
detector.encode(positions_gpu)
detector.reset()
with wp.ScopedCapture() as capture:
    detector.encode(positions_gpu)

# Update positions_gpu in place before each replay.
wp.capture_launch(capture.graph)

# Device outputs, ready for another kernel on the same stream:
# detector.counts[0], detector.vt_query, detector.vt_target
# detector.counts[1], detector.ee_query, detector.ee_target

# Optional synchronized readback:
vertex_triangle_pairs, edge_edge_pairs = detector.pairs()
```

`detect(numpy_positions)` uploads positions and returns NumPy pair arrays. `encode(device_positions)` enqueues detection without a host readback or synchronization. Buffers belong to the detector and are overwritten at the next detection. Use one instance per trajectory and stream. `reset()` clears results and temporal state and also works before replaying a previously captured graph.

Topology is fixed. Pass a positive `stride` to set periodic discovery (Hash defaults to 2, Meshlet to 6). Motion can trigger earlier discovery. A `query_radius` override on `encode` or `detect` lasts for one call. Changing the radius triggers discovery, including on the return to the configured radius. Meshlet virtual samples still use the construction radius. Rebuild for a substantially different sampling scale. Device input must be a contiguous `wp.vec3` array with the original vertex count, on the detector's CUDA device, with finite coordinates. Host input is checked for nonfinite values. Metadata validation rejects incompatible arrays, gradients, and invalid radii before launch. Discrete contact selection is not differentiable.

## Contact contract

- Return at most K distinct targets per vertex and per canonical edge owner.
- Preserve original face IDs. Assign undirected edge IDs by first occurrence while visiting faces and their three sides; expose this mapping as `detector.edges`.
- Emit edge pairs with the smaller original edge ID first.
- Exclude incident vertex-triangle and edge-edge pairs.
- Check every one-ring neighbor for exclusion. The first eight still serve as propagation probes. Adjacent nonincident pairs are accepted only below distance `0.0024` in input coordinate units.
- Recompute distances against the current positions before emitting any cached contact.

Hash and Meshlet candidate searches are approximate. They do not enumerate every pair within the radius, guarantee exact Top-K recall, or perform continuous collision detection. Cold starts, new contacts, rapid deformation, and dense or irregular folds can miss contacts. The report includes both the benchmark's three-frame temporal recall and single-frame recall; these are different guarantees. Results can vary slightly because hash reservoirs use atomics; reverse hints do not depend on thread order (see below).

## Implementation

The default K=4 Hash path launches four kernels per step:

1. Clear output/hash counters, advance GPU temporal state, and check displacement since the most recent hash refresh.
2. Refresh an eight-slot rotating face hash every second step, or sooner when displacement exceeds half the query radius.
3. Propagate vertex-triangle candidates from temporal contacts, neighboring vertices, face adjacency, the hash, and reverse hints. Expand the selected frontier and compact the final top four.
4. Derive edge candidates from current vertex contacts, temporal edge contacts, graph neighbors, and reverse hints; apply canonical ownership. After the four threads merge their lists, two of them expand the nearest partner and two a rotating runner-up by one edge-adjacency ring (CUDA ST-kNN's step 4), then compact the final top four.

Four threads cooperate on each query, with one thread in each of four warps. Each warp visits 32 neighboring queries along the same candidate path. Rechecked temporal candidates supply a shared distance bound before new candidates are tested. A small struct carries distance and integer ID together through selection, replacing separate general axis reductions. Fixed-length candidate loops unroll, triangle-frontier expansion uses bounding-box rejection, and a zero fourth-nearest distance skips further distance evaluations because no candidate can improve that bound. Edge reverse hints still scatter before this rejection.

Explicit register selection avoids dynamic vector indexing spills, and separate candidate loops avoid running hash loops on inactive steps. Device state is double-buffered. Reverse hints are checked against current geometry and cleared when read, so each lives one step. Writers store a key with `atomic_max`, so the surviving hint is the same whatever order threads run in; the key is a per-step scramble of the writer's edge ID or hint face ID, so no writer is always preferred. With `atomic_exch` the last writer won, and in the serial CPU reference EE critical recall moved by up to 0.3 points between query orders. Closest nonlocal vertex hits are prioritized for propagation across creases, and rotating secondary edge probes improve coverage on irregular meshes.

Two setup tables are ordered by rest geometry rather than by the caller's numbering, with the same rules as the shared C++ core (`buildVertFace2` and `buildEdgeAdj8`, PR #76). [`python/warp_rest_topology.py`](../python/warp_rest_topology.py) builds them in NumPy. Each edge's six direct neighbors alternate between its two endpoints (wing edges first, then the straightest), and its two jumps continue straight on; each vertex's two reverse-hint faces are its widest corner and the face most opposed to it. The tables equal the C++ ones entry for entry, and renumbering vertices or reordering faces does not change which neighbors are searched.

`WarpCollisionDetector(..., merged_expansion=False)` skips the step-4 expansion: fewer edge evaluations and one less cross-thread exchange, with lower EE recall. `bench_warp.py --backends warp-fast` measures that configuration.

`SerialWarpCollisionDetector` runs the same kernel source on Warp's CPU device. Each query's four lanes keep separate lists in one thread and merge in the same order as the four CUDA threads, so recall can be checked without a GPU. It is slow and is not a CPU detector.

The implementation uses the standard Warp wheel; it does not require the optional `intersection-next` branch or a native Warp rebuild.

## Reproduce the comparison

```bash
# Select the intended CUDA toolkit before building.
bash scripts/build_cuda.sh
bash scripts/score_warp.sh --json .build/cuda/warp_results.json

# Smaller batches make GPU reservations easier on shared machines.
uv run --no-sync python python/bench_warp.py --scenes 0 1 2 3 --json .build/cuda/part_a.json
uv run --no-sync python python/bench_warp.py --scenes 4 5 6 7 --json .build/cuda/part_b.json
uv run --no-sync python python/bench_warp.py --scenes 8 9 10 11 12 --json .build/cuda/part_c.json

uv run --no-sync pytest -q python/test_fast_collision_warp.py python/test_warp_geometry.py
```

On the shared Horde machine, source `/home/horde/warp-cuda/activate.sh` and wrap builds/tests with the machine's `gpu_run shared` function and measurements with `gpu_run exclusive`. The recorded measurements checked for unrelated GPU processes from inside the exclusive reservation. The scripts do not acquire a second GPU lock themselves.

The small C++ adapter includes the unchanged `cuda/bench/main.cpp` scene generator and frozen `cuda/bench/oracle.hpp`. Both backends receive identical GPU-resident frames and run on the same stream. The benchmark checks original edge ordering, illegal indices, incidence, duplicates, and canonical ownership. It scores the original evaluation frames using the original tie-aware three-frame oracle, and also records single-frame recall.

Timing is the median of three samples, each averaging five complete steady-state trajectories after the benchmark's five warmup steps. Every repetition resets the detector and replays the full warmup trajectory before the measured graph. Construction, compilation, host uploads, and output readback are excluded for both backends. First-frame GPU latency is measured separately after reset, with compilation complete. This is a device-only comparison, not Python call latency.

## Validation

The test suite checks random, parallel, and degenerate distance primitives against independent double-precision geometry, exact top-four selection on an unambiguous case, all eight adjacency slots, partial thread blocks, canonical and unique outputs, graph replay, reset, input validation, and teleporting previously contacting surfaces apart. It also proves that the off-stride hash path is skipped without motion and forced after motion. A direct cooperative-selection test covers warp boundaries, padded queries, absent contacts, ties, duplicates, and IDs too large for exact float32 representation. The existing CUDA topology and ownership regressions pass alongside these tests. Two sets of tests run without a GPU: `test_serial_reference` passes the serial CPU reference through the contact checks in both configurations, and `test_warp_rest_topology.py` checks the rest-geometry tables.

## Measurements

Measured on 2026-12-09 after rebasing onto upstream `f7bc1d9dbac4909710800a821ad99c3d38f087fe`, including its recent ST-kNN improvements and CPU oracle fixes. Hardware and software: NVIDIA L40 (48 GB), CUDA 13.4.92, host driver 570.158.01 with CUDA compatibility libraries, Warp 1.20.0, and Python 3.12.16. Warp reports both its toolkit and loaded driver API as CUDA 13.4. The container had a four-core CPU quota; its throttling counters did not increase during any of the three measurement batches. GPU work held an exclusive machine reservation.

The [complete JSON report](warp_l40_20261209.json) contains individual timing samples, first-frame latency, per-scene quality, CPU counters, source hashes, and kernel resource usage. The CUDA reference is upstream commit `f7bc1d9dbac4909710800a821ad99c3d38f087fe`, built with the repository's `-O3 --use_fast_math` settings for `sm_89`. This PR leaves the upstream scene generator, oracle, and CUDA implementations unchanged.

| Backend | Sum GPU ms/step, 12 scenes | Avg VT critical | Avg EE critical | Avg VT top-four | Avg EE top-four | Avg bloat | Invalid | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Pure Warp | 0.6512 | 99.922% | 99.147% | 99.730% | 97.745% | 0.3064 | 0 | PASS |
| CUDA ST-kNN, hash stride 2 | 0.9786 | 99.841% | 99.568% | 99.644% | 98.165% | 0.3065 | 0 | PASS |
| CUDA BVH8, stride 1 | 1.6310 | 100.000% | 99.997% | 100.000% | 99.997% | 0.3082 | 0 | PASS |

Warp is **1.50× faster than current CUDA ST-kNN** by the benchmark's sum-of-scene-times metric. Average VT recall is higher, but EE critical recall is **99.147% versus 99.568%**, and EE top-four recall is **97.745% versus 98.165%**. This is a speed–quality tradeoff, with approximately 0.42 percentage points lower average EE recall and nearly unchanged output bloat. Warp is **2.50× faster than CUDA BVH8**, with lower recall than that exhaustive baseline. All three pass the repository's published quality thresholds and emit zero invalid pairs on every scene.

These recall columns use the original three-frame scoring window. Average single-frame VT/EE critical recall is 99.918%/99.131% for Warp and 99.837%/99.561% for CUDA ST-kNN.

| Scene | Warp ms/step | CUDA ST-kNN ms/step | CUDA BVH8 ms/step | Speedup over ST-kNN |
|---|---:|---:|---:|---:|
| 8K Two-Layer Shear | 0.0355 | 0.0534 | 0.0918 | 1.50× |
| 8K Folding Impact | 0.0336 | 0.0430 | 0.0821 | 1.28× |
| 8K Single-Layer Fold | 0.0375 | 0.0641 | 0.1196 | 1.71× |
| 8K Rotated Crossing | 0.0437 | 0.0605 | 0.1013 | 1.38× |
| 32K Two-Layer Shear | 0.1050 | 0.1130 | 0.2463 | 1.08× |
| 32K Single-Layer Fold | 0.1004 | 0.1246 | 0.2269 | 1.24× |
| 8K Tight Twist | 0.0397 | 0.0629 | 0.1329 | 1.59× |
| 8K Fast Flick | 0.0330 | 0.0559 | 0.0544 | 1.69× |
| Coarse X-Crossing | 0.0282 | 0.0730 | 0.0672 | 2.59× |
| 10K Unstructured Fold | 0.0686 | 0.1102 | 0.1558 | 1.61× |
| 12K Irregular Sleeve | 0.0727 | 0.1045 | 0.1473 | 1.44× |
| Coarse-on-Fine Contact | 0.0534 | 0.1134 | 0.2054 | 2.13× |

All 12 timings beat both CUDA backends in this run. The smallest margin over ST-kNN is the **1.08×** speedup on 32K shear; these measurements do not establish hardware-independent advantages. On that scene, Warp's EE top-four recall is 98.736% versus 98.507% for ST-kNN.

The sum of first-frame GPU latencies is 0.7916 ms for Warp, 1.0888 ms for CUDA ST-kNN, and 1.9816 ms for CUDA BVH8. This excludes construction and compilation and does not establish cold-start recall. The normal quality evaluations follow the original Suite v3 evaluation schedule.

The [initial Warp report](warp_l40_20261208.json) and [optimization report](warp_l40_20261208_optimized.json) preserve the earlier comparison against upstream `7ec3dbe`. That optimization reduced summed Warp GPU time from 0.8062 to 0.6520 ms (19.1%). Those older reports use an earlier CUDA ST-kNN implementation and oracle, so their quality comparison does not describe current upstream. The Warp implementation itself is unchanged in this refresh.

The optimized selection primitive uses 3,248 bytes of shared memory per query block, compared with 14,512 bytes for the initial vertex kernel and 8,368 bytes for the initial edge kernel. The final vertex/edge kernels use 71/80 registers per thread with no local-memory allocation. These resource counts were read from the compiled CUDA kernels; the timing table comes from the unprofiled benchmark.

Validation after rebase completed with **19 tests passed and 5 subtests passed**, including both existing CUDA regression modules:

```bash
uv run --no-sync pytest -q python/test_fast_collision_warp.py python/test_warp_geometry.py \
    python/test_stknn_ring_exclusion.py python/test_bvh8_edge_topk.py
```

## Matched-width comparisons

Both `WarpCollisionDetector` and `WarpMeshletCollisionDetector` accept
`top_k=4` (default) or `top_k=8`. From the repository root on Linux:

```bash
bash scripts/score_warp.sh --top-k 8 --backends warp meshlet-warp st-knn meshlet-knn bvh8 --json .build/k8.json
```

This builds a separate canonical-owner CUDA library in `.build/cuda-k8`
and scores both implementations against the same Top-8 oracle. The usual
Top-4 path stays in `.build/cuda`. Use the script when changing widths.
The NeDO builds emit both EE orientations and are unsuitable for this comparison.
The report records K and uses width-specific recall keys. The historical
tables above measure Top-4.

At K8, Warp Meshlet uses up to eight VT candidates from each endpoint
and virtual sample to seed EE discovery and reuse. During VT reuse, it
snapshots the surviving faces before expanding neighbors. Slots 4–7
contribute up to three neighbors each for non-local faces. A face is
local if it touches the query vertex’s one-ring, or for a virtual sample,
if at least two face vertices are in the union of the endpoint rings.
The output width and crease filter stay the same.

### Increase candidate coverage at K8

Pass `retain_vt_candidates=True` to `WarpCollisionDetector` with `top_k=8`
to retry triangles that narrowly missed selection in a crowded fold.
Each of the four lanes saves the next two IDs left in its sorted list after
the first merge, before expanding the winning faces. The lanes can save
duplicates. These IDs have no guaranteed global rank. On the next search
the kernel rechecks them against the current geometry, radius and filters.
`reset()` clears them along with the ordinary history.

Retaining VT candidates adds 32 bytes per vertex. Both output limits remain eight.
The default search, K4 and the meshlet backend are unchanged. Compare
against native CUDA and standard Warp with the same oracle using

```bash
bash scripts/score_warp.sh --top-k 8 --backends st-knn warp warp-retained --json .build/retained.json
```

## Native Warp split detection

```python
from split_collision_warp import SearchConfig, WarpSplitCollisionDetector

det = WarpSplitCollisionDetector(
    rest_positions, faces, body_ids,
    self_contact=SearchConfig("meshlet", k=4, stride=6),
    external_contact=SearchConfig("hash", k=8, stride=1),
)
det.encode(positions_gpu)
external = det.external_contacts
# Consume external.counts, external.vt_query, external.vt_target,
# external.ee_query and external.ee_target on the same stream.
```

The [split API's body and budget rules](split.md) apply. Body IDs are fixed
within a trajectory. Filtering occurs before candidate insertion. Both searches
share input positions and common topology, with independent histories, backend
tables and device outputs. The submitting stream waits for the second stream
before consuming results. Pass `parallel=False` to run on one stream.
Warm up and reset before graph capture, as above. Omit one search to disable
it. `det.detect(numpy_positions)` and `det.pairs()` return two (VT, EE) pairs,
with `None` for a disabled search. No native shared library is needed.

## Accuracy options

- Hash `frontier=True` selects the closest unvisited edge and expands its
  four wings three times. It costs additional lane exchanges. The benchmark
  name is `warp-frontier`.
- Meshlet `high_recall=True` (or `meshlet_high_recall=True` on a split
  SearchConfig) uses temporal VT reuse between full EE discoveries while
  tracking a separate reversal-aware relative VT motion budget
  (`min(2 * max ||u_i||, ||max u_i - min u_i||)` computed from per-step
  componentwise extrema, accumulating the resulting scalar bound across
  steps). For symmetric opposing motion the `0.45 r`
  relative threshold corresponds to `0.225 r` travel per vertex, and pure
  uniform translation contributes zero relative travel in exact arithmetic;
  the existing absolute EE CFL (`0.45 r`) and stride checks remain active.
  Full EE discovery (initial step, stride reached, EE CFL `0.45 r` motion, or
  `query_radius` / `radius_sq` change) refreshes both VT and EE and resets EE
  discovery age, anchor positions, and the VT budget. Whenever accumulated
  relative travel exceeds `0.45 r` on an intermediate step, it triggers a
  VT-only spatial refresh and clears the VT budget without resetting EE
  discovery age or anchor positions. VT reuse steps expand propagation to 8
  direct neighbors and 4 slots per virtual endpoint, and probe up to 8
  non-incident 1-ring crease faces per same-body real vertex (opposite-edge
  wings first, then 1-ring-vertex-sharing faces) under the `0.0024`
  coordinate-unit crease threshold to improve recovery on sub-threshold folds.
  On EE discovery steps it traverses the current triangle boxes in
  rest-midpoint edge order with canonical `max_edge <= edge_id` subtree
  pruning so it can recover an edge pair even when neither endpoint supplies a
  VT seed. Both widths keep deterministic reverse-hint scatter active on
  discovery and reuse (VT slots `0–1` for K=4; slots `0–1` and `4–5` for K=8),
  while all K VT slots seed forward EE evaluation. This remains an approximate
  Tier 2 search: sub-threshold boundary crossings, previously Top-K-truncated
  candidates entering the critical band within the motion budget, one-sided
  canonical reverse-hint latency (1 frame), and unseeded mid-edge crossings
  between EE discoveries are not exhaustively guaranteed. Use
  `spatial_discovery=True, stride=1` or `WarpBVH8CollisionDetector` when
  exhaustive every-step current-pose discovery is required (subject to Top-K
  capacity and FP32 precision). Compare `meshlet-warp-high` and `meshlet-high`
  in the runner.

### Direct spatial Meshlet discovery (opt in)

`WarpMeshletCollisionDetector(..., spatial_discovery=True)` enables the Warp
port of the direct edge spatial search from Metal #233 at K=4 and K=8. It
implies `high_recall=True` for VT discovery. On EE discovery steps, it refits
current-frame edge bounds over the rest-midpoint order in 256-edge blocks.
Each original edge owner searches only boxes that can improve its current
Top-K list, respecting canonical IDs, incidence, and the
crease rule. Reuse steps consume minimum-original-ID reverse hints and refresh
EE discovery when displacement relative to vertex zero reaches `r / 8`;
existing absolute motion checks still apply. The extra edge buffers and refit
launches are allocated only when this option is enabled. This is a discrete
current-frame search on discovery steps, with temporal reuse on other steps.

The spatial path uses separate EE discovery and reuse kernels. Both read the
same device flag, so a captured graph can switch paths without a host read.
Below 128 blocks, each 256-edge block has 32 leaves of eight edges for
both K=4 and K=8. A single 32-bit mask records surviving leaves
in each block. Discovery visits the set bits in ascending order and checks
each edge against the latest Top-K bound. At 128 blocks or more, both widths
use 16-edge leaves. Discovery first tests a parent box for every eight blocks,
then checks leaves against the tightening bound. The threshold depends only on
the number of unique edges. Spatial mode skips the unused VT reuse launch.

For K=8, the spatial VT scan rechecks each masked face's bounding box
just before insertion. The cutoff may have tightened since the mask was
built, and a rounded triangle distance can be slightly smaller than its
box distance. Deferring the check avoids rereading boxes for candidates
already rejected by distance or topology. History and adjacent faces
still use the early check.

Both K=8 EE discovery kernels limit CUDA registers to 128 per thread.
On a Tesla T4 this lets more blocks reside on each SM while preserving the
near-edge distance correction. The trade-off with register spills can vary
by GPU and compiler. For the masked K=8 walk, each nonempty query reserves
one contiguous output range with an atomic add. Candidate order within
a query is preserved. Consumers should not rely on the order of queries
in the compact pair array.

```bash
bash scripts/score_warp.sh --backends meshlet-warp warp-bvh8 \
    --meshlet-spatial --current-frame --json .build/warp-spatial-k4.json
bash scripts/score_warp.sh --top-k 8 --backends meshlet-warp warp-bvh8 \
    --meshlet-spatial --current-frame --json .build/warp-spatial-k8.json
```

`--meshlet-spatial` labels the enabled detector `meshlet-warp-spatial` in the
report and includes `warp-bvh8` for comparison. The usual quality columns and
JSON fields retain the frozen three-frame Suite v3 scoring. `--current-frame`
prints the already computed single-frame VT/EE critical and Top-K recall as
separate `CURRENT` lines; it does not alter the oracle or the main scores.

When ranking nearly touching edges, the spatial path measures point-to-line
distance from the nearer endpoint. This avoids cancellation when a closest
point is near the second endpoint, as in Suite v3's 8K Rotated Crossing.
The geometry tests check both edge orientations against a double-precision
reference.

## Refitted BVH8

```python
from bvh8_warp import WarpBVH8CollisionDetector

detector = WarpBVH8CollisionDetector(rest_positions, faces, query_radius=0.0075, top_k=8)
detector.encode(positions_gpu)
```

Use the same device arrays, output buffers and graph procedure as above.
The detector groups Morton-ordered triangles and edges into separate eight-way
trees once. Every call refits both trees to current positions. Each query
traverses all nodes that could beat its current distance bound, using one
byte of pending child bits per level. There is no temporal reuse or stride.
A distorted rest ordering can increase traversal cost.

The search is exhaustive under the Warp FP32 distance and exclusion rules.
Results remain capped at K per owner. FP32 arithmetic and ties near the cutoff
can produce differences from the double-precision oracle. This is discrete
proximity detection and does not guarantee intersection-free motion.

```sh
bash scripts/score_warp.sh --top-k 4 --backends warp-bvh8 bvh8 --repeats 3
bash scripts/score_warp.sh --top-k 8 --backends warp-bvh8 bvh8 --repeats 3
```
