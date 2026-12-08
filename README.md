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

Grades both `st-knn` and `bvh8` against a **frozen, independent exact CPU spatial-hash oracle** (`Sources/fcd-bench/Oracle.swift`) across **5 dynamic over-time trajectories** (`8K Two-Layer Shear`, `8K Folding Impact`, `8K Single-Layer Fold`, `8K Rotated Crossing`, `32K Two-Layer Shear`), reporting median-of-3 hardware GPU `ms/step`, 3-substep temporal recall on critical near-penetration contacts (`d < 0.5r`) and Top-4 contacts (`VT` + `EE`), bloat ratio, and illegal-pair count.

### Current Baseline Scoreboard (`Apple M5` — see [LEADERBOARD.md](LEADERBOARD.md))

| Backend | Sum GPU ms (5 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `bvh8 (exact, s=1)` | **2.682 ms** | 97.3% | 92.2% | 96.8% | 87.5% | 0.32x | PASS |
| `bvh8 (amort, s=2)` | **1.902 ms** | 96.9% | 89.6% | 95.5% | 88.2% | 0.59x | PASS |
| `st-knn (hash s=2)` | **1.183 ms** | 96.3% | 92.6% | 95.1% | 86.2% | 0.34x | PASS |
| `st-knn (hash s=1)` | **1.214 ms** | 96.9% | 92.5% | 96.4% | 86.4% | 0.34x | PASS |

*Obvious open challenges right now:*
- **ST-kNN hackers:** `st-knn (s=2)` now hits **`1.183 ms`** (**2.27× faster** than exact `bvh8`) with **`96.3% VT / 92.6% EE Crit`** (beating exact `bvh8` on EE!) — push it **under `0.90 ms`** while staying `PASS`, or lift `32K EE Top-4` (`63.9% → 85%+`)!
- **BVH8 hackers:** Both `exact` and `amort` now `PASS`! Push `bvh8 (exact, s=1)` under `1.5 ms`, or bring `bvh8 (amort, s=2)` down near `st-knn` (`< 1.2 ms`) with lower bloat (`< 0.40x`)!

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
bash scripts/build.sh
python3 python/bench_temporal.py
```

```python
from fast_collision import CollisionDetector

det = CollisionDetector(rest_positions, faces, backend="st-knn", query_radius=0.0075)
vt_pairs, ee_pairs, gpu_ms = det.detect(positions)
```

## License

MIT — see [LICENSE](LICENSE).

## Material-grid contact register on Metal

The optional register uses the fixed coordinates of CONV knots on rectangular
cloth to find endpoint vertex–triangle and edge–edge candidates. It supports
row-major sheets with the scorer's negative-diagonal triangulation and edge
IDs grouped by sheet. The scorer supplies the original deformed positions at
each step.

Four half-knot samples from admitted no-bubble quintic lines define each
candidate chart's inverse coordinate frame. The two central material cross-sections select
a partition axis and an exceptional cell at the strongest sampled bend. The detector queries one chart
for a regular sheet or up to three for a folded sheet. Within a chart it
transports precomputed closest-point weights from the square material
lattice and checks their world distance. Between charts it uses the inverse
map to enumerate nearby faces or edges and checks primitive distance.
Each owner keeps four candidates. The compact mode limits cross-sheet edge
search padding and schedules noncritical edge emissions across three steps.
It queries every owner on every step.

This is an approximate endpoint register. The inverse fit and rest stencil
can miss contacts under strong compression, large twists or additional folds.
The scorer grades the original primitive IDs. Continuous curved-surface
witnesses and cloth response require separate measurements.

```sh
bash scripts/score.sh --material-register --json /tmp/conv-register.json
bash scripts/score.sh --material-register --register-ablation
```

Joshuah Rainstar authored CONV. The OpenAI Codex and Anthropic Claude model
families contributed as researchers. The Metal line evaluator derives from
STXLib revision `ea7dae9e923e3e10623f69f6f7f35d295a5183c6`. Its notice
is in [STXLIB-LICENSE](STXLIB-LICENSE). The engine uses LuckyIYI's
point–triangle distance routine and the upstream frozen benchmark.
