# FastCollision (`st-knn` vs. `bvh8` on Apple Metal)

![ST-kNN Pipeline](docs/st_knn_fig1.svg)

A standalone, zero-dependency GPU self-collision detection module & **crowdsourced open benchmark** for deformable meshes and cloth on Apple Silicon (Metal 3/4):

- **`st-knn`** (*Spatio-Temporal k-NN*): Graph-JFA Top-K temporal propagation + alternating lossy rotating spatial hash sampler. Read the 1-page mini-paper: **[docs/st_knn_paper.html](docs/st_knn_paper.html)**.
- **`bvh8`** (*Newton-Style 8-Wide BVH8*): 96-byte conservative FP16 8-wide GPU BVH8 with component-aware spatial-median splits and 3-dispatch fused refit + query.
- **`meshlet-knn`** (*2-Level FP16 Meshlet + Temporal Reuse*, Metal + CUDA, PR #58+): ≤32F/≤32V meshlets under a flat 2-level FP16 `SuperBox32`/`MeshletBox32` broadphase with CFL-gated `s=6` temporal reuse and VT-derived + Graph-JFA EE.

> **Crowdsourced Paper Experiment:** Want to become a co-author? Ship a PR that improves speed or quality of either `st-knn` or `bvh8`, adds a stronger baseline, or fixes a bug. See **[CONTRIBUTING.md](CONTRIBUTING.md)** and **[AUTHORS.md](AUTHORS.md)** — no need to DM, just paste your `bash scripts/score.sh` output in a PR!

---

## Modes & Backend Support

| Category | Mode / API | Queries | CUDA | Metal | Warp | Vulkan | Docs |
|---|---|---|:-:|:-:|:-:|:-:|---|
| **1. Surface Self-Collision** | `bvh8` (`exact, s=1` / `amort, s=2`) | All-pairs VT + EE | Yes (`K=4/8/16`) | Yes (`K=4/8/12`) | Yes (`K=4/8`) | Yes (`exact`) | [CUDA](docs/cuda.md) · [Warp](docs/warp.md) · [Vulkan](vulkan/README.md) |
| *(single mesh)* | `st-knn` (`hash s=1/2` / `fast, s=6`) | All-pairs VT + EE | Yes (`K=4/8`) | Yes (`K=4`) | Yes (`K=4/8`) | — | [Paper](docs/st_knn_paper.html) · [CUDA](docs/cuda.md) · [Warp](docs/warp.md) |
| | `meshlet-knn` (`s=6` / `s=6, high`) | All-pairs VT + EE | Yes (`K=4/8`) | Yes (`K=4`) | Yes (`K=4/8`) | — | [CUDA](docs/cuda.md) · [Warp](docs/warp.md) |
| | `grid-hash` (`exact` reference) | All-pairs VT + EE | Yes | Yes | — | — | — |
| | `signed-transport` | Self VT + EE, optional label reuse | — | Yes (`K=4`) | — | — | [CPU and Metal](cpu/README.md) |
| **2. Split Multi-Body** | `SplitCollisionDetector` / `SplitCollisionEngine` | Separate self & external VT + EE | Yes (`K=4/8`, Linux) | Yes (`K=4`) | Yes (`K=4/8`) | — | [docs/split.md](docs/split.md) |
| **3. Directed Point-to-Surface** | `fcd_create_directed_vt` (`bvh8` / `meshlet-knn` + optional active mask) | External points → mesh VT (`W` worlds) | Yes (`K=4/8/16`) | — | — | — | [docs/directed_vt.md](docs/directed_vt.md) |
| **4. 1D Segments / Rods** | `fast_collision_segments.h` / `SegmentCollisionEngine` (stateless / temporal / tiles) | Segment–segment EE | Yes (Linux) | Yes | — | — | [docs/segments.md](docs/segments.md) |

### Where each mode fits best

- **Surface Self-Collision (`fcd_create`):**
  - **`bvh8`:** Best when you need `100%` exact Top-K recall every step (`exact, s=1`), large displacements/teleports, or zero temporal state; `amort, s=2` trades minor EE recall for speed.
  - **`st-knn`:** Best for cloth and deformable self-collision on small-to-medium meshes (2K–32K verts), unstructured meshes, or tight VRAM budgets (`hash s=2` for high recall, `fast, s=6` for lowest latency).
  - **`meshlet-knn`:** Best for larger coherent meshes (≥32K–512K verts) and fine-substep trajectories where CFL-gated `s=6` temporal reuse amortizes broadphase discovery (`s=6, high` for `≥99.5%` EE recall).
  - **`grid-hash`:** Exact uniform-grid spatial-hash reference baseline.
  - **[`signed-transport`](cpu/README.md):** Current-pose Top-4 VT and EE with optional label reuse. Available in `FastCollisionEngine` on Metal, in the C and Python APIs, and as a standalone C++17 CPU library.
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
