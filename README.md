# FastCollision

FastCollision finds nearby vertex–triangle (VT) and edge–edge (EE) pairs on deforming meshes. It also provides an open benchmark for comparing contact recall and GPU time.

## How discovery and caching fit together

**Spatial discovery** finds candidates from the current geometry. **Spatio-Temporal Neighbor Caching (STNC)** combines those proposals with earlier contacts and hints from nearby queries. Each query ranks eligible candidates by current distance, keeps up to K targets and emits pairs within the search radius. Cache order can change during propagation.

For example, a new sheet can approach a vertex whose cached triangles all belong to another fold. A spatial refresh can introduce that sheet. Between refreshes, propagation may find it through neighboring vertices or miss it until the next search.

| Configuration | Where new candidates come from | What happens between searches |
|---|---|---|
| STNC-Hash (`st-knn`, default) | Rotating spatial hash | Recheck the cache, propagate and refine candidates |
| STNC-Meshlet (`meshlet-knn`) | Two-level meshlet hierarchy | Recheck cached candidates and update edge contacts |
| STNC with Signed Transport (`st-knn`, opt-in Metal) | Directional masks over groups of triangles and edges | Same STNC update as the hash configuration |
| Standalone `signed-transport` | Search the current pose for the nearest four eligible targets | Searches every step. Optional history narrows the search radius |
| `bvh8` | Eight-way bounding volume hierarchy | Exact mode searches every step. Amortized modes can reuse pairs |
| `grid-hash` | Counting-sort uniform grid | Searches every step |

The [paper](docs/st_knn_paper.html) evaluates STNC-Hash and STNC-Meshlet. The [method](paper/sections/03_method.tex) calls the spatial discovery operator Ω. The experimental [Signed Transport option](#signed-transport-discovery-on-metal) changes that operator in `st-knn`. Hash discovery remains the default for `st-knn`.

![STNC-Hash pipeline](docs/st_knn_fig1.svg)

> **Crowdsourced Paper Experiment:** Want to become a co-author? Ship a PR that improves speed or quality of either `st-knn` or `bvh8`, adds a stronger baseline, or fixes a bug. See **[CONTRIBUTING.md](CONTRIBUTING.md)** and **[AUTHORS.md](AUTHORS.md)** — no need to DM, just paste your `bash scripts/score.sh` output in a PR!

---

## Modes & Backend Support

| Category | Mode / API | Queries | CUDA | Metal | Warp | Vulkan | Docs |
|---|---|---|:-:|:-:|:-:|:-:|---|
| **1. Surface Self-Collision** | `bvh8` (`exact, s=1` / `amort, s=2`) | All-pairs VT + EE | Yes (`K=4/8/16`) | Yes (`K=4/8/12`) | Yes (`K=4/8`) | Yes (`exact`) | [CUDA](docs/cuda.md) · [Warp](docs/warp.md) · [Vulkan](vulkan/README.md) |
| *(single mesh)* | `st-knn` (`hash s=1/2` / `fast, s=6`) | All-pairs VT + EE | Yes (`K=4/8`) | Yes (`K=4/8`) | Yes (`K=4/8`) | — | [Paper](docs/st_knn_paper.html) · [CUDA](docs/cuda.md) · [Warp](docs/warp.md) |
| | `st-knn` (`st_discovery="signed-transport"` / `"signed-transport-exact"`) | Scheduled Fast (`K=4/8`) or Exact (`K=4/8`) VT + EE | Planned (#280) | Yes (`K=4/8`) | Planned (#280) | — | [Signed Transport](#signed-transport-standalone--stnc-discovery) |
| | `meshlet-knn` (`s=6` / `s=6, high`) | All-pairs VT + EE | Yes (`K=4/8`) | Yes (`K=4/8`) | Yes (`K=4/8`) | — | [CUDA](docs/cuda.md) · [Warp](docs/warp.md) |
| | `grid-hash` (`exact` reference) | All-pairs VT + EE | Yes | Yes | — | — | — |
| | `signed-transport` (Standalone) | Current-pose Top-4/Top-8 VT + EE, optional label reuse | Planned (#280) | Yes (`K=4/8`) | Planned (#280) | — | [CPU and Metal](cpu/README.md) · [Modes](#signed-transport-standalone--stnc-discovery) |
| **2. Split Multi-Body** | `SplitCollisionDetector` / `SplitCollisionEngine` | Separate self & external VT + EE | Yes (`K=4/8`, Linux) | Yes (`K=4/8`) | Yes (`K=4/8`) | — | [docs/split.md](docs/split.md) |
| **3. Directed Point-to-Surface** | `fcd_create_directed_vt` (`bvh8` / `meshlet-knn` + optional active mask) | External points → mesh VT (`W` worlds) | Yes (`K=4/8/16`) | — | — | — | [docs/directed_vt.md](docs/directed_vt.md) |
| **4. 1D Segments / Rods** | `fast_collision_segments.h` / `SegmentCollisionEngine` (stateless / temporal / tiles) | Segment–segment EE | Yes (Linux) | Yes | — | — | [docs/segments.md](docs/segments.md) |

### Where each mode fits best

- **Surface Self-Collision (`fcd_create`):**
  - **`bvh8`:** Best when you need `100%` exact Top-K recall every step (`exact, s=1`), large displacements/teleports, or zero temporal state; `amort, s=2` trades minor EE recall for speed.
  - **`st-knn`:** Best for cloth and deformable self-collision on small-to-medium meshes (2K–32K verts), unstructured meshes, or tight VRAM budgets (`hash s=2` for high recall, `fast, s=6` for lowest latency).
  - **`meshlet-knn`:** Best for larger coherent meshes (≥32K–512K verts) and fine-substep trajectories where CFL-gated `s=6` temporal reuse amortizes broadphase discovery (`s=6, high` for `≥99.5%` EE recall).
  - **`grid-hash`:** Exact uniform-grid spatial-hash reference baseline.
  - **[`signed-transport`](cpu/README.md):** Spatial acceleration structure for candidate discovery (Top-4 and Top-8 VT + EE), usable standalone (cold or with previous-ID reuse) or inside `st-knn` as STNC's spatial discovery operator in **Fast** (scheduled refresh) or **Exact** (STNC-seeded every-pose Top-K) mode.

### Signed Transport: Standalone & STNC Discovery

Signed Transport builds a 3-level hierarchy of 32-bit directional bitmasks per axis (`outer -> bands -> fine`) so queries reject non-overlapping groups and primitives before exact projection. It can run standalone or plugged into STNC (`st-knn`):

```text
  Standalone:        pose ──► Signed Transport (cold or prev-ID reuse) ──► Exact Top-K VT/EE
  STNC + Exact:      pose ──► STNC propagate (seeds) ──► Signed Transport ──► Exact Top-K VT/EE ──► STNC cache
  STNC + Fast:       pose ──► [stride / motion / radius? Signed Transport (K fresh hits)] ──► STNC merge + propagate ──► Top-K VT/EE
```

| Python API | Execution Device | Discovery Source | Scheduling | Top-K | Tier | Reuse / Default |
|---|---|---|---|---|---|---|
| `backend="signed-transport"` | CPU (`libFastCollisionCPU`) | Signed Transport | Every pose | `4, 8` | Tier 1 Exact | `signed_transport_reuse=False` (opt-in) |
| `backend="signed-transport-metal"` | Apple Metal (`libFastCollisionC`) | Signed Transport | Every pose | `4, 8` | Tier 1 Exact | `signed_transport_reuse=False` (opt-in) |
| `backend="st-knn", st_discovery="hash"` | Metal / CUDA / Warp | Rotating spatial hash | Stride + CFL motion | `4, 8` | Tier 2 / 3 | Default (`st_discovery="hash"`) |
| `backend="st-knn", st_discovery="signed-transport"` | Apple Metal | Signed Transport (`K` hits/owner) | Stride + CFL motion | `4, 8` | Tier 2 / 3 | Opt-in Fast discovery |
| `backend="st-knn", st_discovery="signed-transport-exact"` | Apple Metal | Signed Transport (STNC-seeded) | Every pose | `4, 8` | Tier 1 Exact | Opt-in Exact discovery |

Unsupported combinations (e.g. `st_discovery != "hash"` with a non-`st-knn` backend, `top_k` outside `{4, 8}`, or requesting Metal-only modes on a CPU/CUDA library) raise `ValueError` / `RuntimeError` (or return non-zero in C) explicitly.

```python
from fast_collision import CollisionDetector

# 1. Standalone exact Top-8 on CPU or Metal (optional previous-ID reuse)
det_cpu = CollisionDetector(rest_pos, faces, backend="signed-transport", top_k=8, signed_transport_reuse=True)
det_mtl = CollisionDetector(rest_pos, faces, backend="signed-transport-metal", top_k=8, signed_transport_reuse=True)

# 2. STNC + Signed Transport Fast (scheduled refresh, full K=8 proposals per owner)
det_fast = CollisionDetector(rest_pos, faces, backend="st-knn", st_discovery="signed-transport", hash_stride=6, top_k=8)

# 3. STNC + Signed Transport Exact (STNC-seeded every-pose discrete Top-8)
det_exact = CollisionDetector(rest_pos, faces, backend="st-knn", st_discovery="signed-transport-exact", top_k=8)
```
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

*(Reference baselines — `grid-hash (exact)` `17.19 ms` M5 / `15.30 ms` T4 at `100.0% / 100.0%`, `Metal Hardware RT` `53.16 ms` M5, `BVTT Front` `30.67 ms` default / `82.18 ms` overflow-free M5, `GIPC LBVH` `401.5 ms` T4, `Newton / Warp` `35.95 ms` overflow-free A100 / `71.2%` VT crit at default `16/32` slots — are listed in **[LEADERBOARD.md](LEADERBOARD.md#reference-baselines-not-hillclimb-targets)**. Contributor-reported L40 Warp numbers are in **[docs/warp.md](docs/warp.md)**.)*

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

For many independent copies of one ST-kNN scene, `try FastCollisionEngine(cloning: collision)` adds a world that shares the read-only topology and keeps its own state and outputs ([memory per world](bench/multi_env/metal/README.md#shared-st-knn-topology)).

### Signed Transport discovery on Metal

Choose `.stKnn` with `stDiscovery: .signedTransport` to keep STNC propagation and change how it finds new faces and edges. For a standalone Top-4 search every step, choose [`.signedTransport`](cpu/README.md) as the backend instead.

```swift
let config = CollisionConfig(backend: .stKnn, hashStride: 6, stTopK: 8,
                             stDiscovery: .signedTransport)
let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
```

- **When to search.** The existing `hashStride` controls either discovery source. A positive stride refreshes on the first step and every N steps. Motion beyond half the radius or an increase in radius can trigger an earlier refresh. Zero disables spatial discovery.
- **What the masks do.** Consider a vertex at x = 10 mm with a 2 mm query radius. A triangle ending at x = 7 mm is already too far away, whatever its y and z coordinates. For each group of up to 32 entries, two 1D tables per axis mark which intervals start early enough and end late enough. The same bit identifies an entry in all six masks. Their bitwise AND gives candidates for geometric distance tests. The [Metal kernel](Sources/FastCollision/Resources/SignedTransport.metal) repeats this at three levels.
- **What K means.** A refresh replaces the four incoming reverse hints per query with up to four Signed Transport proposals. The existing cache, neighbor propagation and refinement still participate. A K8 cache can hold eight targets, but a cold isolated query may discover only four. The combined detector is approximate. The standalone `signedTransportReuse` setting has no effect here.
- **Cost.** The opt-in mode allocates the Signed Transport hierarchy and an ID mapping alongside the STNC workspace. It also recomputes distances during STNC ranking. Compare cost and recall on your workload.

K8 is available in Swift. The C and Python interfaces use K4 on Metal. Swift also accepts `stDiscovery` in each `SplitSearchConfig` using `.stKnn`. With the Metal C library, call `fcd_set_st_signed_discovery(det, 1)` on an ST-kNN detector and check for a zero return. Pass 0 to restore the hash. Python exposes `CollisionDetector(rest, faces, backend="st-knn", st_discovery="signed-transport", hash_stride=6)` and `det.set_st_discovery("hash")`.

Run the optional comparisons with the same scenes and oracle. Both widths are scored against Top-4.

```sh
bash scripts/score.sh --top-k 4 --st-signed --signed-transport
bash scripts/score.sh --top-k 8 --st-signed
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

## Backends & Specialized APIs

Each backend and specialized mode has its own documentation with full build flags, CUDA Graph / stream details, and caveats:

| Area | Entry Point / Quick Command | Details |
|---|---|---|
| **NVIDIA CUDA** | `bash scripts/score_cuda.sh --device-only` · [`fast_collision_cuda.h`](cuda/include/fast_collision_cuda.h) | [docs/cuda.md](docs/cuda.md) *(zero-copy streams, CUDA Graphs, workspace switching, opt-in NeDO `K=8/16` builds)* |
| **Pure Warp** | `bash scripts/score_warp.sh` · `WarpCollisionDetector` | [docs/warp.md](docs/warp.md) *(Python 3.11+ / Warp 1.20+, Hash / Meshlet / BVH8, CUDA Graphs)* |
| **Vulkan** | `vulkan/CMakeLists.txt` | [vulkan/README.md](vulkan/README.md) *(exact `bvh8` compute port)* |
| **Split Multi-Body** | `bash scripts/build_cuda_split.sh --test` · `SplitCollisionDetector` | [docs/split.md](docs/split.md) *(independent self vs. external Top-K budgets)* |
| **Directed Point-to-Surface** | `fcd_create_directed_vt` / `fcd_cuda_encode_directed_vt` | [docs/directed_vt.md](docs/directed_vt.md) *(`W`-world batched external points → mesh VT + optional active mask)* |
| **1D Segments & Rods** | `bash scripts/build_cuda_segments.sh --test` · `SegmentCollisionEngine` | [docs/segments.md](docs/segments.md) *(stateless BVH + temporal 8-segment meshlets & `8×8` tiles on CUDA & Metal)* |
| **Multi-Environment Benchmark** | `bench/multi_env/` | [bench/multi_env/](bench/multi_env/) *(1–256 independent worlds on CUDA)* |

## License

MIT — see [LICENSE](LICENSE).
