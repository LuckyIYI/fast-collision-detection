# FastCollision (`st-knn` vs. `bvh8` on Apple Metal)

![ST-kNN Pipeline](docs/st_knn_fig1.svg)

A standalone, zero-dependency GPU self-collision detection module & **crowdsourced open benchmark** for deformable meshes and cloth on Apple Silicon (Metal 3/4):

- **`st-knn`** (*Spatio-Temporal k-NN*): Graph-JFA Top-K temporal propagation + alternating lossy rotating spatial hash sampler. Read the 1-page mini-paper: **[docs/st_knn_paper.html](docs/st_knn_paper.html)**.
- **`bvh8`** (*Newton-Style 8-Wide BVH8*): 96-byte conservative FP16 8-wide GPU BVH8 with component-aware spatial-median splits and 3-dispatch fused refit + query.

> **Crowdsourced Paper Experiment:** Want to become a co-author? Ship a PR that improves speed or quality of either `st-knn` or `bvh8`, adds a stronger baseline, or fixes a bug. See **[CONTRIBUTING.md](CONTRIBUTING.md)** and **[AUTHORS.md](AUTHORS.md)** — no need to DM, just paste your `bash scripts/score.sh` output in a PR!

---

## 1-Command Scoreboard (~10 seconds, Zero Dependencies)

```bash
git clone https://github.com/LuckyIYI/fast-collision-detection
cd fast-collision-detection
bash scripts/score.sh
```

Grades both `st-knn` and `bvh8` against a **frozen, independent exact CPU spatial-hash oracle** (`Sources/fcd-bench/Oracle.swift`) across **9 dynamic over-time trajectories (Suite v2)** (`8K Two-Layer Shear`, `8K Folding Impact`, `8K Single-Layer Fold`, `8K Rotated Crossing`, `32K Two-Layer Shear`, `32K Single-Layer Fold`, `8K Tight Twist`, `8K Fast Flick`, `Coarse X-Crossing`), reporting median-of-3 hardware GPU `ms/step`, 3-substep temporal recall on critical near-penetration contacts (`d < 0.5r`) and Top-4 contacts (`VT` + `EE`), bloat ratio, and illegal-pair count.

### Current Baseline Scoreboard — Suite v2 (`Apple M5`, 9 scenes — see [LEADERBOARD.md](LEADERBOARD.md))

| Backend | Sum GPU ms (9 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `bvh8 (exact, s=1)` | **6.006 ms** | 98.4% | 91.7% | 97.5% | 86.1% | 0.29x | PASS |
| `bvh8 (amort, s=2)` | **3.709 ms** | 95.5% | 90.1% | 94.4% | 87.5% | 0.49x | PASS |
| `st-knn (hash s=2)` | **2.013 ms** | 91.6% | 91.2% | 90.0% | 86.4% | 0.29x | PASS |
| `st-knn (hash s=1)` | **2.464 ms** | 95.8% | 94.3% | 94.1% | 89.3% | 0.30x | PASS |

*Obvious open challenges right now (Suite v2):*
- **ST-kNN hackers:** `st-knn (s=2)` is **~3× faster** than exact `bvh8` (`2.013 ms` vs `6.006 ms`), and `st-knn (s=1)` beats exact `bvh8` on EE (`94.3%` vs `91.7%`), **but** `32K Single-Layer Fold` VT drops to `69.6%` (`s=2`) / `79.5%` (`s=1`) and `8K Fast Flick` drops to `75.0%` on `s=2` — fix high-density fold bucket overflow & fast-motion tracking while staying under `2.0 ms`!
- **BVH8 hackers:** Push `bvh8 (exact, s=1)` under `3.5 ms`, or improve `bvh8 (amort, s=2)` on `8K Fast Flick` (`75.0%`) & `32K Shear` (`84.7%/75.6%`) via velocity-expanded bounds!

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

### Fast motion between hash refreshes

Use `.stKnnAdaptive` in Swift, `FCD_BACKEND_ST_KNN_ADAPTIVE` in C, or `backend="st-knn-adaptive"` in Python to check motion on the GPU. With `hashStride` greater than one, the detector records vertex positions on a scheduled refresh. On each intervening step it also rebuilds and queries the hash if any vertex has moved at least half the current query radius from that reference. A radius change or a switch into adaptive mode starts a fresh reference. Strides zero and one retain their existing behavior.

This option tests distances at the supplied positions for the current substep. Its displacement check reuses the BVH packed-position buffer and runs on the same encoder or CUDA stream as detection.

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

## NVIDIA CUDA Backend (`cuda/`)

Full feature-parity CUDA C++17 port of both **`st-knn`** and **`bvh8`** (96-byte conservative FP16 `__half2` nodes, warp-level prefix-sum compaction, identical C99 ABI `include/fast_collision.h`, plus zero-copy CUDA stream / CUDA Graph integration via `cuda/include/fast_collision_cuda.h`).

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

## License

MIT — see [LICENSE](LICENSE).
