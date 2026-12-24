Accuracy device: NVIDIA H100 80GB HBM3  
Timing device: Tesla T4  

### Current-pose Top-8 against the exhaustive reference, every pose

| Mode | Channel | Poses | Expected | Missed | Missed share | Missed below 0.5r | Worst scene | Rounding ties | Extra | Invalid | Duplicate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | VT | 380 | 27,405,932 | 0 | 0.000% | 0 of 8,098,458 | 0 | 269,188 | 0 | 0 | 0 |
| `bvh8 (exact, s=1)` | EE | 380 | 68,041,360 | 0 | 0.000% | 0 of 20,463,411 | 0 | 1,289,856 | 0 | 0 | 0 |
| `signed (cold)` | VT | 380 | 27,405,932 | 0 | 0.000% | 0 of 8,098,458 | 0 | 8,261 | 0 | 0 | 0 |
| `signed (cold)` | EE | 380 | 68,041,360 | 0 | 0.000% | 0 of 20,463,411 | 0 | 89,669 | 0 | 0 | 0 |
| `signed (reuse)` | VT | 380 | 27,405,932 | 0 | 0.000% | 0 of 8,098,458 | 0 | 8,261 | 0 | 0 | 0 |
| `signed (reuse)` | EE | 380 | 68,041,360 | 0 | 0.000% | 0 of 20,463,411 | 0 | 89,669 | 0 | 0 | 0 |
| `st-knn (signed exact)` | VT | 380 | 27,405,932 | 0 | 0.000% | 0 of 8,098,458 | 0 | 8,261 | 0 | 0 | 0 |
| `st-knn (signed exact)` | EE | 380 | 68,041,360 | 0 | 0.000% | 0 of 20,463,411 | 0 | 89,669 | 0 | 0 | 0 |
| `st-knn (signed s=2)` | VT | 380 | 27,405,932 | 364,799 | 1.331% | 51,834 of 8,098,458 | 5.52% (8K Approaching Impact) | 137,291 | 0 | 0 | 0 |
| `st-knn (signed s=2)` | EE | 380 | 68,041,360 | 1,199,012 | 1.762% | 105,382 of 20,463,411 | 8.53% (8K Approaching Impact) | 468,331 | 0 | 0 | 0 |
| `st-knn (signed fast s=6)` | VT | 380 | 27,405,932 | 1,150,224 | 4.197% | 121,054 of 8,098,458 | 34.52% (8K Approaching Impact) | 99,178 | 0 | 0 | 0 |
| `st-knn (signed fast s=6)` | EE | 380 | 68,041,360 | 2,248,232 | 3.304% | 156,450 of 20,463,411 | 36.42% (8K Approaching Impact) | 440,287 | 0 | 0 | 0 |
| `st-knn (hash s=2)` | VT | 380 | 27,405,932 | 802,103 | 2.927% | 209,337 of 8,098,458 | 6.03% (32K Single-Layer Fold) | 234,875 | 0 | 0 | 0 |
| `st-knn (hash s=2)` | EE | 380 | 68,041,360 | 4,023,208 | 5.913% | 371,997 of 20,463,411 | 10.51% (32K Single-Layer Fold) | 850,520 | 0 | 0 | 0 |
| `st-knn (fast, s=6)` | VT | 380 | 27,405,932 | 1,831,493 | 6.683% | 336,140 of 8,098,458 | 35.82% (8K Approaching Impact) | 206,824 | 0 | 0 | 0 |
| `st-knn (fast, s=6)` | EE | 380 | 68,041,360 | 6,259,692 | 9.200% | 575,731 of 20,463,411 | 36.78% (8K Approaching Impact) | 753,545 | 0 | 0 | 0 |

### Missed-contact streaks (consecutive steps one reference pair stays missed)

| Mode | Channel | Ended streaks | One step long | Mean | p95 | Longest, open ones included | Still missed at the last step |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | VT | 0 | – | – | – | – | 0 |
| `bvh8 (exact, s=1)` | EE | 0 | – | – | – | – | 0 |
| `signed (cold)` | VT | 0 | – | – | – | – | 0 |
| `signed (cold)` | EE | 0 | – | – | – | – | 0 |
| `signed (reuse)` | VT | 0 | – | – | – | – | 0 |
| `signed (reuse)` | EE | 0 | – | – | – | – | 0 |
| `st-knn (signed exact)` | VT | 0 | – | – | – | – | 0 |
| `st-knn (signed exact)` | EE | 0 | – | – | – | – | 0 |
| `st-knn (signed s=2)` | VT | 363,185 | 100.0% | 1.00 | 1 | 14 | 1,575 |
| `st-knn (signed s=2)` | EE | 1,192,141 | 100.0% | 1.00 | 1 | 1 | 6,871 |
| `st-knn (signed fast s=6)` | VT | 995,554 | 87.6% | 1.15 | 2 | 5 | 6,905 |
| `st-knn (signed fast s=6)` | EE | 1,902,389 | 84.7% | 1.17 | 2 | 5 | 14,179 |
| `st-knn (hash s=2)` | VT | 592,481 | 86.0% | 1.30 | 3 | 30 | 17,876 |
| `st-knn (hash s=2)` | EE | 2,386,487 | 71.3% | 1.55 | 4 | 30 | 99,555 |
| `st-knn (fast, s=6)` | VT | 1,309,828 | 78.3% | 1.35 | 3 | 30 | 37,614 |
| `st-knn (fast, s=6)` | EE | 3,257,582 | 64.9% | 1.74 | 4 | 30 | 129,543 |

### Steps that ran spatial discovery

| Mode | Steps | Scheduled | Motion guard | Total | Lowest scene | Highest scene |
|---|---:|---:|---:|---:|---:|---:|
| `st-knn (signed s=2)` | 380 | 50.3% | 3.9% | 54.2% | 50% (10K Unstructured Fold) | 100% (8K Fast Flick) |
| `st-knn (signed fast s=6)` | 380 | 17.1% | 25.3% | 42.4% | 17% (Coarse X-Crossing) | 100% (8K Fast Flick) |
| `st-knn (hash s=2)` | 380 | 50.3% | 3.9% | 54.2% | 50% (10K Unstructured Fold) | 100% (8K Fast Flick) |
| `st-knn (fast, s=6)` | 380 | 17.1% | 25.3% | 42.4% | 17% (Coarse X-Crossing) | 100% (8K Fast Flick) |

### Recovery after a jump to the last frame

| Mode | Channel | Missed at step 0 | Step 1 | Step 2 | Step 5 | Step 11 | Runs at 0 by step 11 | First step that stays at 0, median / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | VT | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `bvh8 (exact, s=1)` | EE | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `signed (cold)` | VT | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `signed (cold)` | EE | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `signed (reuse)` | VT | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `signed (reuse)` | EE | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `st-knn (signed exact)` | VT | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `st-knn (signed exact)` | EE | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `st-knn (signed s=2)` | VT | 0.034% | 0.004% | 0.002% | 0.002% | 0.002% | 75 of 78 | 0 / over 11 |
| `st-knn (signed s=2)` | EE | 0.001% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 1 |
| `st-knn (signed fast s=6)` | VT | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `st-knn (signed fast s=6)` | EE | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `st-knn (hash s=2)` | VT | 6.435% | 2.198% | 1.246% | 0.688% | 0.492% | 30 of 78 | over 11 / over 11 |
| `st-knn (hash s=2)` | EE | 8.446% | 4.829% | 3.615% | 2.093% | 1.161% | 27 of 78 | over 11 / over 11 |
| `st-knn (fast, s=6)` | VT | 9.134% | 4.286% | 2.714% | 1.480% | 1.093% | 0 of 78 | over 11 / over 11 |
| `st-knn (fast, s=6)` | EE | 12.779% | 8.125% | 6.633% | 5.039% | 3.331% | 8 of 78 | over 11 / over 11 |

### Recovery after every vertex moves 0.45 radius, below the motion guard

| Mode | Channel | Missed at step 0 | Step 1 | Step 2 | Step 5 | Step 11 | Runs at 0 by step 11 | First step that stays at 0, median / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | VT | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `bvh8 (exact, s=1)` | EE | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `signed (cold)` | VT | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `signed (cold)` | EE | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `signed (reuse)` | VT | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `signed (reuse)` | EE | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `st-knn (signed exact)` | VT | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `st-knn (signed exact)` | EE | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 78 of 78 | 0 / 0 |
| `st-knn (signed s=2)` | VT | 11.939% | 0.013% | 0.004% | 0.000% | 0.000% | 72 of 78 | 1 / over 11 |
| `st-knn (signed s=2)` | EE | 12.093% | 0.002% | 0.000% | 0.000% | 0.000% | 78 of 78 | 1 / 3 |
| `st-knn (signed fast s=6)` | VT | 25.361% | 16.693% | 11.559% | 0.000% | 0.000% | 78 of 78 | 3 / 5 |
| `st-knn (signed fast s=6)` | EE | 25.274% | 15.321% | 9.978% | 0.000% | 0.000% | 78 of 78 | 2 / 5 |
| `st-knn (hash s=2)` | VT | 15.227% | 4.413% | 2.979% | 1.673% | 1.217% | 6 of 78 | over 11 / over 11 |
| `st-knn (hash s=2)` | EE | 18.728% | 8.690% | 6.234% | 3.492% | 2.007% | 6 of 78 | over 11 / over 11 |
| `st-knn (fast, s=6)` | VT | 27.084% | 19.033% | 14.560% | 5.228% | 3.343% | 0 of 78 | over 11 / over 11 |
| `st-knn (fast, s=6)` | EE | 28.789% | 19.936% | 15.489% | 8.501% | 5.774% | 6 of 78 | over 11 / over 11 |

### GPU ms per step, summed over 13 scenes, 3 run(s)

| Mode | Sum of p50 | Sum of p95 | Sum of means | Refresh step p50, 12 scenes | Quiet step p50, 12 scenes |
|---|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | 7.371 (7.098–7.470) | 8.238 (8.011–8.340) | 7.426 (7.162–7.523) | – | – |
| `signed (cold)` | 19.427 (19.074–19.536) | 21.269 (20.849–21.385) | 19.570 (19.207–19.676) | – | – |
| `signed (reuse)` | 11.562 (11.290–11.636) | 13.715 (13.395–13.838) | 11.672 (11.391–11.760) | – | – |
| `st-knn (signed exact)` | 15.438 (15.000–15.551) | 16.625 (16.123–16.775) | 15.463 (15.018–15.585) | – | – |
| `st-knn (signed s=2)` | 9.918 (9.645–9.972) | 24.345 (23.820–24.545) | 13.948 (13.606–14.068) | 22.874 (22.367–23.054) | 5.043 (4.858–5.107) |
| `st-knn (signed fast s=6)` | 3.976 (3.824–4.011) | 23.444 (22.861–23.608) | 11.083 (10.801–11.165) | 21.717 (21.233–21.901) | 3.649 (3.516–3.691) |
| `st-knn (hash s=2)` | 5.973 (5.766–6.007) | 8.445 (8.176–8.495) | 6.538 (6.338–6.581) | 7.939 (7.689–7.990) | 4.988 (4.838–5.020) |
| `st-knn (fast, s=6)` | 3.907 (3.780–3.943) | 6.545 (6.334–6.633) | 4.763 (4.608–4.807) | 6.146 (5.941–6.205) | 3.682 (3.565–3.714) |

### Setup time and device memory, summed over scenes

| Mode | Create, ms | First step, ms | Device memory, MiB | Largest scene, MiB |
|---|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | 410 (410–472) | 8.9 (8.9–9.0) | 72.2 | 15.4 (32K Two-Layer Shear) |
| `signed (cold)` | 657 (628–734) | 18.9 (18.8–18.9) | 111.5 | 23.6 (32K Two-Layer Shear) |
| `signed (reuse)` | 675 (664–775) | 19.1 (19.1–19.2) | 130.1 | 27.6 (32K Two-Layer Shear) |
| `st-knn (signed exact)` | 720 (710–806) | 20.7 (20.6–20.8) | 278.2 | 58.5 (32K Two-Layer Shear) |
| `st-knn (signed s=2)` | 729 (678–874) | 20.3 (20.2–20.4) | 278.2 | 58.5 (32K Two-Layer Shear) |
| `st-knn (signed fast s=6)` | 712 (688–896) | 19.9 (19.8–20.0) | 278.2 | 58.5 (32K Two-Layer Shear) |
| `st-knn (hash s=2)` | 291 (264–337) | 6.5 (6.4–6.5) | 174.9 | 36.6 (32K Two-Layer Shear) |
| `st-knn (fast, s=6)` | 301 (280–411) | 4.0 (4.0–4.0) | 174.9 | 36.6 (32K Two-Layer Shear) |
