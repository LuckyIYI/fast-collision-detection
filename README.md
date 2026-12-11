# FastCollision (`st-knn` vs. `bvh8` on Apple Metal)

![ST-kNN Pipeline](docs/st_knn_fig1.svg)

A standalone, zero-dependency GPU self-collision detection module & **crowdsourced open benchmark** for deformable meshes and cloth on Apple Silicon (Metal 3/4):

- **`st-knn`** (*Spatio-Temporal k-NN*): Graph-JFA Top-K temporal propagation + alternating lossy rotating spatial hash sampler. Read the 1-page mini-paper: **[docs/st_knn_paper.html](docs/st_knn_paper.html)**.
- **`bvh8`** (*Newton-Style 8-Wide BVH8*): 96-byte conservative FP16 8-wide GPU BVH8 with component-aware spatial-median splits and 3-dispatch fused refit + query.
- **`meshlet-knn`** (*2-Level FP16 Meshlet + Temporal Reuse*, Metal + CUDA, PR #58+): ≤32F/≤32V meshlets under a flat 2-level FP16 `SuperBox32`/`MeshletBox32` broadphase with CFL-gated `s=6` temporal reuse and VT-derived + Graph-JFA EE.

> **Crowdsourced Paper Experiment:** Want to become a co-author? Ship a PR that improves speed or quality of either `st-knn` or `bvh8`, adds a stronger baseline, or fixes a bug. See **[CONTRIBUTING.md](CONTRIBUTING.md)** and **[AUTHORS.md](AUTHORS.md)** — no need to DM, just paste your `bash scripts/score.sh` output in a PR!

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

## Pure Warp backend

`python/fast_collision_warp.py` implements spatio-temporal top-four collision detection with Warp kernels. It supports device arrays, CUDA Graph replay, and compact device output without a custom C++ extension. Python 3.11+ and Warp 1.20+ are required.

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

Full feature-parity CUDA C++17 port of **`st-knn`**, **`bvh8`**, **`meshlet-knn`**, and conservative **`meshlet-ccd`** (`fcd_detect_ccd` / `fcd_cuda_encode_detect_ccd`), sharing the C99 ABI `include/fast_collision.h` plus zero-copy CUDA stream / CUDA Graph integration via `cuda/include/fast_collision_cuda.h`. Both `scripts/build_cuda.sh`, `scripts/build_cuda.ps1`, and `cuda/CMakeLists.txt` compile the full CUDA source set (`core/src/collision_mesh.cpp`, `core/src/fcd_core.cpp`, `st_knn.cu`, `bvh8.cu`, `grid_hash.cu`, `meshlet_knn.cu`, `meshlet_ccd.cu`, `fast_collision_engine.cu`).

**Hardware-verified platforms (DCD + CCD):**
- **macOS `arm64` (Apple M5, Metal 3)**: `bash scripts/build.sh`, `bash scripts/score.sh`, `bash scripts/score_ccd.sh`
- **Linux `x86_64` (NVIDIA GeForce RTX 5090, CUDA 12.8 / GCC 13.4)**: `bash scripts/build_cuda.sh`, `bash scripts/score_cuda.sh --device-only`, and `cmake -S cuda -B .build/cuda_cmake`
- **Windows PowerShell / MSVC (`scripts/build_cuda.ps1`, `cuda/src/fast_collision_cuda.def`)**: source lists and DLL exports kept in sync, not hardware-tested in this environment.

```bash
# Linux (auto-detects local GPU arch, or set FCD_CUDA_ARCH=sm_89)
bash scripts/score_cuda.sh                 # standalone sync C ABI (mirrors fcd-bench)
bash scripts/score_cuda.sh --device-only   # zero-copy device stream (mirrors encodeDetect)

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/score_cuda.ps1 --device-only
```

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
