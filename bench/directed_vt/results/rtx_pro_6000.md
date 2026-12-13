# Directed VT Multi-Environment Benchmark (`RTX PRO 6000 Blackwell`)

Measured on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, CUDA 13.4, `fcd-bench-directed-vt`, median of 5 repeats over 24 substeps after 1 warm-up repeat, device-only stream timing).

Scene: deformable target grid (`2,025` vertices, `3,872` faces, `20 cm × 20 cm`) queried by `6,400` external probe points on a curved upper shell (`r = 0.0060 m`, `41.1%` of probes within a `2r` hysteresis-buffered coarse AABB band), swept across `W ∈ {1, 32, 128, 1024}` worlds with heterogeneous per-world phases and origin shifts. Recall is scored against an exact CPU spatial-hash oracle over the final `s = 6` cycle (steps 18–23) at `W = 1` and `W = 32`.

## Sub-CFL fine-substep contact (~0.06r/step, full s=6 reuse)

| Backend | Worlds | GPU ms/step | us/world | Detector VRAM (MiB) | VT Crit | VT Top-4 | Illegal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `general-bvh8` (mega-mesh) | 1 | 0.057 | 57.44 | 3.2 | — | — | — |
| `general-meshlet` (mega-mesh) | 1 | 0.023 | 23.28 | 3.2 | — | — | — |
| `directed-bvh8` | 1 | 0.048 | 47.68 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 1 | 0.048 | 47.61 | 1.3 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 1 | 0.030 | 29.70 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 1 | 0.030 | 30.29 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 1 | 0.030 | 29.70 | 1.3 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 32 | 0.400 | 12.50 | 103.0 | — | — | — |
| `general-meshlet` (mega-mesh) | 32 | 0.620 | 19.38 | 139.0 | — | — | — |
| `directed-bvh8` | 32 | 0.066 | 2.06 | 51.7 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 32 | 0.066 | 2.05 | 47.0 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 32 | 0.040 | 1.26 | 59.7 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 32 | 0.049 | 1.53 | 59.7 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 32 | 0.038 | 1.20 | 55.0 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 128 | 1.014 | 7.92 | 175.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 128 | 1.558 | 12.17 | 211.8 | — | — | — |
| `directed-bvh8` | 128 | 0.125 | 0.98 | 56.8 | — | — | — |
| `directed-bvh8` + AABB mask | 128 | 0.121 | 0.95 | 60.1 | — | — | — |
| `directed-meshlet` (s=6) | 128 | 0.086 | 0.67 | 88.8 | — | — | — |
| `directed-meshlet` (high) | 128 | 0.099 | 0.77 | 88.8 | — | — | — |
| `directed-meshlet` + AABB mask | 128 | 0.083 | 0.65 | 94.1 | — | — | — |
| `general-bvh8` (mega-mesh) | 1024 | 6.895 | 6.73 | 879.5 | — | — | — |
| `general-meshlet` (mega-mesh) | 1024 | 10.339 | 10.10 | 915.5 | — | — | — |
| `directed-bvh8` | 1024 | 0.676 | 0.66 | 116.5 | — | — | — |
| `directed-bvh8` + AABB mask | 1024 | 0.655 | 0.64 | 158.5 | — | — | — |
| `directed-meshlet` (s=6) | 1024 | 0.684 | 0.67 | 350.5 | — | — | — |
| `directed-meshlet` (high) | 1024 | 0.739 | 0.72 | 350.5 | — | — | — |
| `directed-meshlet` + AABB mask | 1024 | 0.609 | 0.60 | 392.5 | — | — | — |

## Fast lateral shear (~0.18r/step, frequent CFL resets)

| Backend | Worlds | GPU ms/step | us/world | Detector VRAM (MiB) | VT Crit | VT Top-4 | Illegal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `general-bvh8` (mega-mesh) | 1 | 0.058 | 58.26 | 3.2 | — | — | — |
| `general-meshlet` (mega-mesh) | 1 | 0.027 | 26.65 | 3.2 | — | — | — |
| `directed-bvh8` | 1 | 0.048 | 47.51 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 1 | 0.048 | 47.60 | 1.3 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 1 | 0.031 | 30.87 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 1 | 0.033 | 33.44 | 1.5 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 1 | 0.031 | 31.14 | 1.3 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 32 | 0.403 | 12.60 | 103.0 | — | — | — |
| `general-meshlet` (mega-mesh) | 32 | 0.617 | 19.28 | 139.0 | — | — | — |
| `directed-bvh8` | 32 | 0.063 | 1.96 | 51.7 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 32 | 0.063 | 1.96 | 47.0 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 32 | 0.060 | 1.88 | 59.7 | 100.00% | 99.95% | 0 |
| `directed-meshlet` (high) | 32 | 0.051 | 1.58 | 59.7 | 100.00% | 99.96% | 0 |
| `directed-meshlet` + AABB mask | 32 | 0.059 | 1.83 | 55.0 | 100.00% | 99.95% | 0 |
| `general-bvh8` (mega-mesh) | 128 | 1.022 | 7.98 | 175.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 128 | 1.571 | 12.28 | 211.8 | — | — | — |
| `directed-bvh8` | 128 | 0.123 | 0.96 | 56.8 | — | — | — |
| `directed-bvh8` + AABB mask | 128 | 0.118 | 0.92 | 60.1 | — | — | — |
| `directed-meshlet` (s=6) | 128 | 0.107 | 0.84 | 88.8 | — | — | — |
| `directed-meshlet` (high) | 128 | 0.115 | 0.90 | 88.8 | — | — | — |
| `directed-meshlet` + AABB mask | 128 | 0.103 | 0.80 | 94.1 | — | — | — |
| `general-bvh8` (mega-mesh) | 1024 | 6.930 | 6.77 | 879.5 | — | — | — |
| `general-meshlet` (mega-mesh) | 1024 | 10.622 | 10.37 | 915.5 | — | — | — |
| `directed-bvh8` | 1024 | 0.658 | 0.64 | 116.5 | — | — | — |
| `directed-bvh8` + AABB mask | 1024 | 0.638 | 0.62 | 158.5 | — | — | — |
| `directed-meshlet` (s=6) | 1024 | 0.721 | 0.70 | 350.5 | — | — | — |
| `directed-meshlet` (high) | 1024 | 0.861 | 0.84 | 350.5 | — | — | — |
| `directed-meshlet` + AABB mask | 1024 | 0.640 | 0.63 | 392.5 | — | — | — |
