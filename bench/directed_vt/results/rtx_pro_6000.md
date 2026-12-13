# Directed VT Multi-Environment Benchmark (`RTX PRO 6000 Blackwell`)

Measured on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, CUDA 13.4, `fcd-bench-directed-vt`, median of 5 repeats over 24 substeps after 1 warm-up repeat, device-only stream timing).

Scene: deformable target grid (`2,025` vertices, `3,872` faces, `20 cm × 20 cm`) queried by `6,400` external probe points on a curved upper shell (`r = 0.0060 m`, `41.1%` of probes within a `2r` hysteresis-buffered coarse AABB band), swept across `W ∈ {1, 32, 128, 1024}` worlds with heterogeneous per-world phases and origin shifts. Recall is scored **single-step** (not Suite v3's 3-substep window) against an exact CPU spatial-hash oracle using distinct tie-group matching over every Top-4 slot and every Top-4 slot with `d < r/2`, averaged over steps 18–23 (one full `s = 6` cycle) at `W = 1` and `W = 32`.

## Sub-CFL fine-substep contact (~0.06r/step, full s=6 reuse)

| Backend | Worlds | GPU ms/step | us/world | Detector VRAM (MiB) | VT Crit | VT Top-4 | Illegal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `general-bvh8` (mega-mesh) | 1 | 0.057 | 57.43 | 3.2 | — | — | — |
| `general-meshlet` (mega-mesh) | 1 | 0.023 | 22.98 | 3.2 | — | — | — |
| `directed-bvh8` | 1 | 0.047 | 47.44 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 1 | 0.048 | 47.72 | 1.3 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 1 | 0.030 | 29.58 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 1 | 0.030 | 30.31 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 1 | 0.030 | 29.62 | 1.3 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 32 | 0.399 | 12.45 | 103.0 | — | — | — |
| `general-meshlet` (mega-mesh) | 32 | 0.617 | 19.30 | 139.0 | — | — | — |
| `directed-bvh8` | 32 | 0.065 | 2.04 | 51.7 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 32 | 0.065 | 2.02 | 47.0 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 32 | 0.040 | 1.25 | 59.7 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 32 | 0.048 | 1.51 | 59.7 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 32 | 0.039 | 1.21 | 55.0 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 128 | 1.005 | 7.85 | 175.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 128 | 1.549 | 12.10 | 211.8 | — | — | — |
| `directed-bvh8` | 128 | 0.124 | 0.97 | 56.8 | — | — | — |
| `directed-bvh8` + AABB mask | 128 | 0.120 | 0.94 | 60.1 | — | — | — |
| `directed-meshlet` (s=6) | 128 | 0.086 | 0.67 | 88.8 | — | — | — |
| `directed-meshlet` (high) | 128 | 0.098 | 0.77 | 88.8 | — | — | — |
| `directed-meshlet` + AABB mask | 128 | 0.082 | 0.64 | 94.1 | — | — | — |
| `general-bvh8` (mega-mesh) | 1024 | 6.838 | 6.68 | 879.5 | — | — | — |
| `general-meshlet` (mega-mesh) | 1024 | 10.280 | 10.04 | 915.5 | — | — | — |
| `directed-bvh8` | 1024 | 0.673 | 0.66 | 116.5 | — | — | — |
| `directed-bvh8` + AABB mask | 1024 | 0.651 | 0.64 | 158.5 | — | — | — |
| `directed-meshlet` (s=6) | 1024 | 0.680 | 0.66 | 350.5 | — | — | — |
| `directed-meshlet` (high) | 1024 | 0.736 | 0.72 | 350.5 | — | — | — |
| `directed-meshlet` + AABB mask | 1024 | 0.605 | 0.59 | 392.5 | — | — | — |

## Fast lateral shear (~0.18r/step, frequent CFL resets)

| Backend | Worlds | GPU ms/step | us/world | Detector VRAM (MiB) | VT Crit | VT Top-4 | Illegal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `general-bvh8` (mega-mesh) | 1 | 0.057 | 57.43 | 3.2 | — | — | — |
| `general-meshlet` (mega-mesh) | 1 | 0.027 | 26.52 | 3.2 | — | — | — |
| `directed-bvh8` | 1 | 0.047 | 47.31 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 1 | 0.048 | 47.54 | 1.3 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 1 | 0.031 | 31.14 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 1 | 0.034 | 33.60 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 1 | 0.031 | 31.24 | 1.3 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 32 | 0.399 | 12.47 | 103.0 | — | — | — |
| `general-meshlet` (mega-mesh) | 32 | 0.614 | 19.19 | 139.0 | — | — | — |
| `directed-bvh8` | 32 | 0.063 | 1.98 | 51.7 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 32 | 0.063 | 1.96 | 47.0 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 32 | 0.059 | 1.86 | 59.7 | 99.96% | 99.95% | 0 |
| `directed-meshlet` (high) | 32 | 0.051 | 1.58 | 59.7 | 99.97% | 99.96% | 0 |
| `directed-meshlet` + AABB mask | 32 | 0.058 | 1.81 | 55.0 | 99.96% | 99.95% | 0 |
| `general-bvh8` (mega-mesh) | 128 | 1.014 | 7.92 | 175.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 128 | 1.564 | 12.22 | 211.8 | — | — | — |
| `directed-bvh8` | 128 | 0.121 | 0.95 | 56.8 | — | — | — |
| `directed-bvh8` + AABB mask | 128 | 0.117 | 0.92 | 60.1 | — | — | — |
| `directed-meshlet` (s=6) | 128 | 0.106 | 0.83 | 88.8 | — | — | — |
| `directed-meshlet` (high) | 128 | 0.114 | 0.89 | 88.8 | — | — | — |
| `directed-meshlet` + AABB mask | 128 | 0.102 | 0.80 | 94.1 | — | — | — |
| `general-bvh8` (mega-mesh) | 1024 | 6.873 | 6.71 | 879.5 | — | — | — |
| `general-meshlet` (mega-mesh) | 1024 | 10.568 | 10.32 | 915.5 | — | — | — |
| `directed-bvh8` | 1024 | 0.655 | 0.64 | 116.5 | — | — | — |
| `directed-bvh8` + AABB mask | 1024 | 0.633 | 0.62 | 158.5 | — | — | — |
| `directed-meshlet` (s=6) | 1024 | 0.717 | 0.70 | 350.5 | — | — | — |
| `directed-meshlet` (high) | 1024 | 0.858 | 0.84 | 350.5 | — | — | — |
| `directed-meshlet` + AABB mask | 1024 | 0.637 | 0.62 | 392.5 | — | — | — |
