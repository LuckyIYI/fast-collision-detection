# FastCollision (`st-knn` vs. `bvh8` on Apple Metal)

![ST-kNN Pipeline](docs/st_knn_fig1.svg)

A standalone, zero-dependency GPU self-collision detection module & **crowdsourced open benchmark** for deformable meshes and cloth on Apple Silicon (Metal 3/4):

- **`st-knn`** (*Spatio-Temporal k-NN*): Graph-JFA Top-K temporal propagation + alternating lossy rotating spatial hash sampler. Read the 1-page mini-paper: **[docs/st_knn_paper.html](docs/st_knn_paper.html)**.
- **`bvh8`** (*Newton-Style 8-Wide BVH8*): 96-byte conservative FP16 8-wide GPU BVH8 with component-aware spatial-median splits and 3-dispatch fused refit + query.
- **`meshlet-knn`** (*2-Level FP16 Meshlet + Temporal Reuse*, Metal + CUDA, PR #58+): ≤32F/≤32V meshlets under a flat 2-level FP16 `SuperBox32`/`MeshletBox32` broadphase with CFL-gated `s=6` temporal reuse and VT-derived + Graph-JFA EE.

> **Crowdsourced Paper Experiment:** Want to become a co-author? Ship a PR that improves speed or quality of either `st-knn` or `bvh8`, adds a stronger baseline, or fixes a bug. See **[CONTRIBUTING.md](CONTRIBUTING.md)** and **[AUTHORS.md](AUTHORS.md)** — no need to DM, just paste your `bash scripts/score.sh` output in a PR!

---

## Modes & Backend Support

| Category | Mode / API | Queries | CUDA | Metal | Warp | Vulkan |
|---|---|---|:-:|:-:|:-:|:-:|
| **1. Surface Self-Collision** | `bvh8` (`exact, s=1` / `amort, s=2`) | All-pairs VT + EE | Yes (`K=4/8/16`) | Yes (`K=4/8/12`) | Yes (`K=4/8`) | Yes (`exact`) |
| *(single mesh)* | `st-knn` (`hash s=1/2` / `fast, s=6`) | All-pairs VT + EE | Yes (`K=4/8`) | Yes (`K=4`) | Yes (`K=4/8`) | — |
| | `meshlet-knn` (`s=6` / `s=6, high`) | All-pairs VT + EE | Yes (`K=4/8`) | Yes (`K=4`) | Yes (`K=4/8`) | — |
| | `grid-hash` (`exact` reference) | All-pairs VT + EE | Yes | Yes | — | — |
| **2. Split Multi-Body** | `SplitCollisionDetector` / `SplitCollisionEngine` | Separate self & external VT + EE | Yes (`K=4/8`, Linux) | Yes (`K=4`) | Yes (`K=4/8`) | — |
| **3. Directed Point-to-Surface** | `fcd_create_directed_vt` (`bvh8` / `meshlet-knn` + optional active mask) | External points → mesh VT (`W` worlds) | Yes (`K=4/8/16`) | — | — | — |
| **4. 1D Segments / Rods** | `fast_collision_segments.h` / `SegmentCollisionEngine` (stateless / temporal / tiles) | Segment–segment EE | Yes (Linux) | Yes | — | — |

### Where each mode fits best

- **Surface Self-Collision (`fcd_create`):**
  - **`bvh8`:** Best when you need `100%` exact Top-K recall every step (`exact, s=1`), large displacements/teleports, or zero temporal state; `amort, s=2` trades minor EE recall for speed.
  - **`st-knn`:** Best for cloth and deformable self-collision on small-to-medium meshes (2K–32K verts), unstructured meshes, or tight VRAM budgets (`hash s=2` for high recall, `fast, s=6` for lowest latency).
  - **`meshlet-knn`:** Best for larger coherent meshes (≥32K–512K verts) and fine-substep trajectories where CFL-gated `s=6` temporal reuse amortizes broadphase discovery (`s=6, high` for `≥99.5%` EE recall).
  - **`grid-hash`:** Exact uniform-grid spatial-hash reference baseline.
- **Split Multi-Body (`SplitCollisionDetector`):** Best for multi-body scenes where dense self-contact would otherwise exhaust external inter-body Top-K slots (or vice versa), allowing independent backend/slot budgets per channel.
- **Directed Point-to-Surface (`fcd_create_directed_vt`):** Best for batched parallel environments (`W = 1..1,024+`) and probe-based contact pipelines querying external points against a shared target surface without EE or self-contact. Use `bvh8` for minimal VRAM / rapid shear, or `meshlet-knn` (+ optional coarse-AABB active mask) for peak fine-substep throughput.
- **1D Segments / Rods (`fast_collision_segments.h` / `SegmentCollisionEngine`):** Best for cables, sutures, hair, or rod piles with no triangles. Use the stateless BVH for incoherent motion and temporal 8-segment meshlets (or broadphase `8×8` tiles) for coherent bundles.

---

## 1-Command Scoreboard (~10 seconds, Zero Dependencies)

```bash
git clone https://github.com/LuckyIYI/fast-collision-detection
cd fast-collision-detection
bash scripts/score.sh
```

Grades both `st-knn` and `bvh8` against a **frozen, independent exact CPU spatial-hash oracle** (`Sources/fcd-bench/Oracle.swift` / `cuda/bench/oracle.hpp`) across **13 dynamic over-time trajectories (Suite v3)** — 10 regular-grid stress scenes (`8K Two-Layer Shear`, `8K Folding Impact`, `8K Single-Layer Fold`, `8K Rotated Crossing`, `32K Two-Layer Shear`, `32K Single-Layer Fold`, `8K Tight Twist`, `8K Fast Flick`, `Coarse X-Crossing`, and `8K Approaching Impact` catching `> 0.5r` blind reuse windows) plus **3 unstructured, irregular-valence, ID-shuffled scenes** (`10K Unstructured Fold`, `12K Irregular Sleeve` 3D shell, `Coarse-on-Fine Contact`) — reporting median-of-3 hardware GPU `ms/step`, 3-substep temporal recall on critical near-penetration contacts (`d < 0.5r`) and Top-4 contacts (`VT` + `EE`), bloat ratio, and illegal-pair count.

### Current Scoreboard — Suite v3 (13 scenes, 3 Methods × 3 Tiers per Backend — see [LEADERBOARD.md](LEADERBOARD.md))

Official tables are **1 table per backend (3 methods × 3 tiers = 9 rows each)**, **maintainer-verified apples-to-apples** on reference hardware (**Apple M5** for Metal; the **exact same NVIDIA Tesla T4** for CUDA and Warp). Tiers are defined by **recall target, not algorithm** — **Tier 1 Exact (`100.0%`)**, **Tier 2 High-Recall (`≥ 99.5%` VT & EE crit)**, **Tier 3 Fast (`≥ 95.0%` VT & EE crit)** — so any method with tunable speed/recall configs can compete across all 3 tiers (`—` marks slots that are structurally approximate or still open).

#### 1. Metal (`Apple M5`, `bash scripts/score.sh` — Suite v3, 13 scenes)
| Method | Tier | Config | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bvh8` | Tier 1 (Exact `100%`) | `exact, s=1` | **5.547 ms** | 100.0% | 100.0% | 100.0% | 100.0% | PASS |
| `bvh8` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 3 (`≥95%`) | `amort, s=2` | **4.444 ms** | 100.0% | 98.3% | 98.9% | 97.9% | PASS |
| `st-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `st-knn` | Tier 2 (`≥99.5%`) | `hash s=2` | **4.154 ms** | 99.9% | 99.9% | 99.7% | 99.6% | PASS |
| `st-knn` | Tier 3 (`≥95%`) | `fast, s=6` | **3.105 ms** | 98.5% | 99.1% | 97.7% | 97.5% | PASS |
| `meshlet-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `meshlet-knn` | Tier 2 (`≥99.5%`) | `s=6, high` | **3.564 ms** | 99.9% | 99.6% | 99.7% | 99.0% | PASS |
| `meshlet-knn` | Tier 3 (`≥95%`) | `s=6` | **3.250 ms** | 99.9% | 99.5% | 99.7% | 98.4% | PASS |

#### 2. CUDA (`NVIDIA Tesla T4`, `bash scripts/score_cuda.sh --device-only` — Suite v3, 13 scenes)
| Method | Tier | Config | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bvh8` | Tier 1 (Exact `100%`) | `exact, s=1` | **5.712 ms** | 100.0% | 100.0% | 100.0% | 100.0% | PASS |
| `bvh8` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 3 (`≥95%`) | `amort, s=2` | **4.001 ms** | 100.0% | 98.3% | 98.9% | 97.9% | PASS |
| `st-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `st-knn` | Tier 2 (`≥99.5%`) | `hash s=2` | **4.579 ms** | 99.9% | 99.9% | 99.8% | 99.6% | PASS |
| `st-knn` | Tier 3 (`≥95%`) | `fast, s=6` | **3.041 ms** | 98.6% | 99.1% | 97.9% | 97.6% | PASS |
| `meshlet-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `meshlet-knn` | Tier 2 (`≥99.5%`) | `s=6, high` | **3.619 ms** | 99.9% | 99.8% | 99.7% | 99.1% | PASS |
| `meshlet-knn` | Tier 3 (`≥95%`) | `s=6` | **3.083 ms** | 99.9% | 99.6% | 99.7% | 98.5% | PASS |

#### 3. Warp (`NVIDIA Tesla T4`, `bash scripts/score_warp.sh` — Suite v3, 13 scenes, same T4 as CUDA)
| Method | Tier | Config | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bvh8` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 3 (`≥95%`) | — | — | — | — | — | — | *(open)* |
| `st-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `st-knn` | Tier 2 (`≥99.5%`) | `warp-fast` | **7.128 ms** | 99.9% | 99.6% | 99.8% | 99.0% | PASS |
| `st-knn` | Tier 3 (`≥95%`) | — | — | — | — | — | — | *(open)* |
| `meshlet-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `meshlet-knn` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `meshlet-knn` | Tier 3 (`≥95%`) | `s=6` | **5.163 ms** | 99.4% | 98.9% | 98.9% | 94.8% | PASS |

*(Reference baselines — `grid-hash (exact)` `17.19 ms` M5 / `15.30 ms` T4 at `100.0% / 100.0%`, `Metal Hardware RT` `42.3 ms`, `BVTT Front` `64.7 ms`, `GIPC LBVH` `299.4 ms`, `Newton / Warp` `34.8 ms` overflow-free / `68.8%` VT crit at default `16/32` slots — are listed in **[LEADERBOARD.md](LEADERBOARD.md#reference-baselines-not-hillclimb-targets)**. Contributor-reported L40 Warp numbers are in **[docs/warp.md](docs/warp.md)**.)*

> **Hillclimb vs. Reference Baselines:** Contributors should focus PRs on the active hillclimb targets (**`st-knn`**, **`bvh8`**, and **`meshlet-knn`** on Metal & CUDA). Reference baselines (`grid-hash`, `Newton/Warp`, and external academic runners under `baselines/` / `python/bench_*`) are kept as close to upstream "as-is" as possible for fair paper comparisons and are **not** hillclimb targets.

*Open challenges right now (Suite v3 — 13 scenes; **perf/recall bar:** always-on recall improvements should stay within `≤ 1–5%` runtime cost, otherwise keep the fast mode default or gate behind a budget flag):*
- **ST-kNN hackers:** `st-knn (hash s=2)` hits **`99.9% VT / 99.9% EE` crit** (`99.7–99.8% / 99.6%` Top-4 after `#83` + `#105` + `#109`!) at **`4.15 ms`** on M5 / **`4.64 ms`** on T4, and Tier 3 (`fast, s=6` after `#87`) runs at **`3.11 ms`** on M5 / **`3.15 ms`** on T4 (`98.5–98.7% VT / 99.1% EE` crit) — push Tier 2 under **`3.0 ms`** and Tier 3 under **`2.2 ms`** on M5/T4!
- **Meshlet-kNN hackers:** With the physical `0.45r` no-tunneling CFL bound + `#91` + `#111`, `meshlet-knn (s=6)` hits **`99.9% VT / 99.5% EE` crit** at **`3.25 ms`** M5 / **`3.03 ms`** T4 (and `s=6, high` hits **`99.9% / 99.6–99.8%` crit** at **`3.56 ms`** M5 / **`3.83 ms`** T4) — push Tier 2 under **`2.8 ms`** and Tier 3 under **`2.0 ms`**!
- **BVH8 hackers:** `bvh8 (exact, s=1)` leads Tier 1 Exact (`100.0%`) at **`5.55 ms`** M5 / **`5.71 ms`** T4 after `#106` + `#121` + `#123`, and `bvh8 (amort, s=2)` runs at **`4.44 ms`** M5 / **`4.00 ms`** T4 — push Tier 1 Exact under **`4.5 ms`** across all 13 scenes while preserving `100.0%` recall!
- **Shared Core (`core/` & `fcd_gpu_common.h`):** Both Metal and CUDA now share `core/src/collision_mesh.cpp`, `core/include/fcd_core.h`, and `Sources/FastCollision/Resources/fcd_gpu_common.h` (`FcdStTop4`, `FcdStVtTop4`, geometry math, reservoir sampling) to eliminate backend drift.

---

## Zero-Overhead Metal Solver Integration (SwiftPM)

Add `FastCollision` to your `Package.swift` and encode directly into your solver's existing `MTLComputeCommandEncoder` (zero extra command buffers, zero copies):

```swift
import FastCollision

let mesh = CollisionMesh(restPositions: restPos, faces: faces)
let collision = try FastCollisionEngine(
    device: device,
    queue: queue,
    mesh: mesh,
    config: CollisionConfig(backend: .stKnn, queryRadius: 0.0075, hashStride: 2)
)

// Inside your substep MTLComputeCommandEncoder:
collision.encodeDetect(
    encoder: enc,
    positions: bufPos,
    queryRadius: queryRadius,
    vtPairV: bufVtPairV,
    vtPairF: bufVtPairF,
    eePair0: bufEePair0,
    eePair1: bufEePair1,
    counters: bufCounters // atomic_uint[0] = vtCount, atomic_uint[1] = eeCount
)
```

## C99 Interface (`include/fast_collision.h`)

Build `libFastCollisionC.dylib` via `bash scripts/build.sh`:

```c
#include "fast_collision.h"

FcdConfig cfg;
fcd_default_config(FCD_BACKEND_ST_KNN, 0.0075f, &cfg);
FcdDetector* det = fcd_create(rest_pos, vertex_count, faces, face_count, &cfg);
FcdDetectStats stats;
fcd_detect(det, cur_pos, 0.0075f, vt_v, vt_f, ee_0, ee_1, &stats);
fcd_destroy(det);
```

For parallel simulations, the [multi-environment CUDA benchmark](bench/multi_env/) measures batch latency, throughput and device memory with one detector per world.

## Python Interface (`python/fast_collision.py`)

```bash
# Apple Metal (macOS)
bash scripts/build.sh
# NVIDIA CUDA (Linux)
bash scripts/build_cuda.sh
# NVIDIA CUDA (Windows PowerShell)
powershell -ExecutionPolicy Bypass -File scripts/build_cuda.ps1

python3 python/bench_temporal.py
```

```python
from fast_collision import CollisionDetector

det = CollisionDetector(rest_positions, faces, backend="st-knn", query_radius=0.0075)
vt_pairs, ee_pairs, gpu_ms = det.detect(positions)
```

### Independent self and external searches (optional Linux CUDA)

Run `bash scripts/build_cuda_split.sh --test` with nvcc and NumPy installed.
Supply one integer body label per vertex. Each triangle must belong to one body.

```python
from fast_collision import SearchConfig, SplitCollisionDetector

det = SplitCollisionDetector(
    rest_positions, faces, body_ids,
    self_contact=SearchConfig("meshlet", k=4, stride=2),
    external_contact=SearchConfig("hash", k=8, stride=1),
)
(self_vt, self_ee), (external_vt, external_ee) = det.detect(positions)
det.close()
```

Each search reserves its own four or eight slots per query. Omit either search
to disable it. See [split search usage](docs/split.md) for the CUDA stream API,
output sizes, and how labels affect exclusions.

### Directed point-to-surface batching (CUDA)

For probe-based contact or parallel RL rollouts querying external points against a shared target mesh across `W` worlds (no EE or target self-contact), use `fcd_create_directed_vt` / `fcd_cuda_encode_directed_vt` (`FCD_BACKEND_BVH8` or `FCD_BACKEND_MESHLET_KNN`). Static topology is built once and shared read-only across all worlds; an optional `d_active_queries` byte mask lets upstream coarse-AABB culling skip distant probes:

```c
#include "fast_collision_cuda.h"

FcdConfig cfg;
fcd_default_config(FCD_BACKEND_MESHLET_KNN, 0.006f, &cfg);
FcdDetector* det = fcd_create_directed_vt(
    rest_target, target_verts, faces, face_count,
    rest_queries, query_count, world_count, &cfg
);
// Zero-copy, single-step CUDA Graph capturable (d_active_queries may be NULL):
fcd_cuda_encode_directed_vt(
    det, d_target_xyz, d_query_xyz, d_active_queries,
    0.006f, d_vt_q, d_vt_f, d_counters, 0, stream
);
```

Benchmark source and RTX PRO 6000 results (`W = 1..1,024`) are in [`cuda/bench/directed_vt.cpp`](cuda/bench/directed_vt.cpp) and [`bench/directed_vt/results/rtx_pro_6000.md`](bench/directed_vt/results/rtx_pro_6000.md).

### Indexed segments (optional CUDA & Metal)

For polylines, cables, or arbitrary indexed edges (no triangles required), standalone overlap detectors are available on both **Linux CUDA** ([`cuda/include/fast_collision_segments.h`](cuda/include/fast_collision_segments.h)) and **macOS Metal** (`SegmentCollisionEngine` in `FastCollision`). Both take two vertex indices and one radius per segment, rebuild a Morton-ordered 4-ary BVH on the GPU, exclude shared endpoints, support optional per-segment body labels, and use an exact division-free narrow phase.

```bash
# Linux CUDA
bash scripts/build_cuda_segments.sh --test
```

```swift
// macOS Metal (Swift)
let segs = try SegmentCollisionEngine(
    device: device, vertexCount: vCount, endpoints: edges, radii: radii, bodyIds: cableIds
)
let result = segs.detect(positions: positions, capacity: maxPairs)
```

Link against `.build/cuda-segments/libFastCollisionSegmentsCUDA.so`. The
test compares CUDA results with a brute-force CPU reference and exercises
CUDA Graph replay, count-only queries, and output truncation.

* Create a handle with host endpoint indices, finite nonnegative radii and
  optional **per-segment** body labels. With labels, only different bodies
  interact. Segments sharing a vertex index are always excluded.
* Enqueue detection with packed, finite float XYZ positions on the device.
  The detector rebuilds a Morton-ordered bounding volume hierarchy and tests
  segment distances against the sum of the radii. Tangency counts as contact.
  Zero-length segments act as points. This is a discrete test at the supplied
  positions, with floating-point limitations near the contact threshold.
* Read the device count after stream completion. When it exceeds capacity,
  rerun with more space for the complete set. A zero-capacity call returns
  only the required size. Pair IDs refer to the original segment order.
* Create and destroy outside graph capture. Keep the handle and device
  buffers alive through graph replay. Use separate handles for concurrent
  streams and drain pending work before destruction.

#### Temporal segment queries (optional CUDA & Metal)

For repeated queries on coherently moving geometry (e.g., long tangled cables/spaghetti or piles of short rods/worms), enable motion-bounded 8-segment meshlet caching once before capture:
- **CUDA:** `fcd_cuda_segments_enable_temporal(det, padding, budget)` (`fcd_cuda_segments_encode_temporal` / `fcd_cuda_segments_candidates`)
- **Metal:** `try segs.enableTemporal(padding: padding, budget: budget)` (`encodeTemporalDetect` / `encodeCandidates`, or synchronous `detectTemporal` / `detectCandidates`)

The original stateless encoders (`fcd_cuda_segments_encode` / `encodeDetect`) remain available on the same handle.

* `fcd_cuda_segments_encode_temporal` / `encodeTemporalDetect` return the same segment-pair format and
  apply the same exact distance predicate as the stateless query.
* `fcd_cuda_segments_candidates` / `encodeCandidates` return conservative broad-phase `8×8` meshlet tiles (`FcdSegmentTile` / `SegmentTile`) for
  callers that implement their own narrow phase. For each set bit `k`, test
  segments `first + k / 8` and `second + k % 8` at their current positions.
  Tile orientation may change between calls. A set bit alone does not
  establish contact.

Store spatially related segments consecutively. Each group of eight forms
one meshlet. Its bounding boxes are padded in world units and refreshed
when any current box escapes. A refreshed group searches all other groups.
The first query and large jumps can therefore take quadratic time in the
number of groups. The stateless hierarchy may be preferable for incoherent
motion or widely scattered groups.

The budget caps the number of overlapping meshlet boxes retained per group,
including its own box and before filtering. Larger padding reduces refreshes
but increases candidate counts. The two tile buffers together use up to
`32 * ceil(segment_count / 8) * budget` bytes. An internal budget overflow
sets the count to `UINT32_MAX` for tiles or `UINT64_MAX` for pairs. Discard
that output and use the stateless query or recreate with a larger budget.
Ordinary output truncation still reports the full count.

Run `bash scripts/build_cuda_segments.sh --test` for oracle comparisons.
Use `bash scripts/build_cuda_segments.sh --bench` to time a synthetic lattice
of independently moving crossing pairs. It checks output counts and reports
CUDA event timings after warmup. Candidate timings exclude the narrow phase.
The [rod benchmark](bench/rods/) runs all three queries on closed-loop
spaghetti, worm-pile and cable-bundle trajectories and sweeps padding and budget.

## Pure Warp backend

Pure Warp supports Hash and Meshlet temporal searches, separate self and external contact budgets, and a refitted BVH8 search. All three detectors support K=4 and K=8, device arrays, CUDA Graph replay, and compact device output without a custom C++ extension. Python 3.11+ and Warp 1.20+ are required.

```bash
uv sync --locked
PYTHONPATH=python uv run python your_solver.py
# Compare against the unchanged CUDA implementations and Suite v3 oracle:
bash scripts/score_warp.sh --json .build/cuda/warp_results.json
```

```python
from fast_collision_warp import WarpCollisionDetector

det = WarpCollisionDetector(rest_positions, faces, query_radius=0.0075)
vt_pairs, ee_pairs = det.detect(positions)  # NumPy input/output
# Or enqueue directly with a contiguous wp.array[wp.vec3]:
det.encode(positions_gpu)
```

See [usage, implementation, and measured results](docs/warp.md) for graph integration, approximation limits, and benchmark methodology. Reserve the GPU when benchmarking on a shared machine.

At PR #56 time on an NVIDIA L40 with CUDA 13.4, the pure Warp implementation totaled **0.651 ms** across Suite v3 versus **0.979 ms** for CUDA ST-kNN (**1.50× faster** than pre-`#20`/`#74`/`#76` CUDA ST-kNN) and **1.631 ms** for CUDA BVH8 (**2.50× faster**). Average VT recall was slightly higher than ST-kNN's at that snapshot, while EE recall was lower (`99.15%` vs current `99.7%` after `#74`/`#76`). The full report in [docs/warp.md](docs/warp.md) includes every scene, source hashes, and the historical comparisons.

## NVIDIA CUDA Backend (`cuda/`)

Full feature-parity CUDA C++17 port of both **`st-knn`** and **`bvh8`** (96-byte conservative FP16 `__half2` nodes, warp-level prefix-sum compaction, identical C99 ABI `include/fast_collision.h`, plus zero-copy CUDA stream / CUDA Graph integration via `cuda/include/fast_collision_cuda.h`).

```bash
# Linux (auto-detects local GPU arch, or set FCD_CUDA_ARCH=sm_89)
bash scripts/score_cuda.sh                 # standalone sync C ABI (mirrors fcd-bench)
bash scripts/score_cuda.sh --device-only   # zero-copy device stream (mirrors encodeDetect)

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/score_cuda.ps1 --device-only
```

CUDA allocates ST-kNN and BVH8 workspaces at creation for the selected backend or on the first switch to that backend. Call `fcd_set_backend` outside CUDA Graph capture. Switching can allocate and synchronize, but previously selected workspaces stay allocated until `fcd_destroy`. If the first ST-kNN or BVH8 switch fails to allocate, detection returns an error. Call `fcd_set_backend` again to retry or return to the previous backend.

Zero-copy solver integration directly into an existing `cudaStream_t` (CUDA Graph capturable, zero host copies/sync):

```c
#include "fast_collision_cuda.h"

int32_t ran = fcd_cuda_encode_detect(
    det, d_positions, 0.0075f,
    d_vt_v, d_vt_f, d_ee_0, d_ee_1, d_counters,
    0, 0, stream
);
```

### Opt-in CUDA builds for contact-dense solvers

Two environment variables select separate builds for a solver that needs every in-radius pair, such as NeDO. The default build, its output directory and its scoreboard are unchanged.

```bash
FCD_CUDA_NEDO=1 bash scripts/build_cuda.sh                       # .build/cuda-nedo
FCD_CUDA_NEDO=1 FCD_ST_KNN_SLOTS=8 bash scripts/build_cuda.sh    # .build/cuda-nedo-k8
FCD_CUDA_NEDO=1 FCD_BVH_TOP_K=4 bash scripts/build_cuda.sh       # .build/cuda-nedo-bvh4 (4, 8 or 16)
```

- `FCD_CUDA_NEDO=1` admits both directions of every edge-edge pair (the default keeps one owner per pair), compiles `bvh8` with 16 slots per query (`FCD_BVH_TOP_K=16`), and adds `cuda/src/nedo_adapter.cu`, which converts the raw pairs to the solver's vertex-face and edge-edge lists: it drops pairs in the solver's 1-ring, applies an FP64 radius test, and deduplicates the two edge directions.
- `FCD_ST_KNN_SLOTS=8` (requires `FCD_CUDA_NEDO=1`) widens the `st-knn` candidate caches from 4 to 8 slots per query. It costs about 2x the `st-knn` detector time in the closed-loop scene below.
- Metal has no 8-slot `st-knn` yet. A port touches the shader-local slot count and caches in `StKnn.metal` (VT history, reverse hints, short and long EE caches, warm starts, scatter and compaction), the capacity and ping-pong allocation in `FastCollisionEngine.swift`, and the pipeline cache key in `CollisionPipelines.swift`.

`python/bench_nedo_closed_loop.py` runs NeDO's two-layers cloth scene with FastCollision as its detector and counts cloth self-crossings per run (setup steps are in its docstring). With 4 slots per query both `st-knn` and exact `bvh8` cross in nearly every run, with 8 slots `st-knn` crosses in 5 of 60 runs, and `bvh8` with 16 slots and NeDO's own grid stay crossing-free in 60 of 60 (NVIDIA H100).

## License

MIT — see [LICENSE](LICENSE).
