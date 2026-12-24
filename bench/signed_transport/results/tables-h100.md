Accuracy device: NVIDIA H100 80GB HBM3  
Timing device: NVIDIA H100 80GB HBM3  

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
| `bvh8 (exact, s=1)` | 1.752 (1.751–1.753) | 1.968 (1.968–1.970) | 1.763 (1.761–1.764) | – | – |
| `signed (cold)` | 2.550 (2.547–2.555) | 2.883 (2.883–2.902) | 2.575 (2.572–2.579) | – | – |
| `signed (reuse)` | 2.000 (1.995–2.006) | 2.296 (2.294–2.305) | 2.020 (2.018–2.027) | – | – |
| `st-knn (signed exact)` | 2.922 (2.918–2.929) | 3.213 (3.210–3.218) | 2.927 (2.924–2.934) | – | – |
| `st-knn (signed s=2)` | 1.659 (1.654–1.667) | 3.942 (3.933–3.958) | 2.401 (2.397–2.412) | 3.553 (3.552–3.563) | 1.175 (1.172–1.184) |
| `st-knn (signed fast s=6)` | 1.067 (1.065–1.079) | 3.758 (3.748–3.775) | 1.970 (1.966–1.982) | 3.330 (3.329–3.346) | 0.981 (0.978–0.990) |
| `st-knn (hash s=2)` | 1.220 (1.219–1.227) | 1.566 (1.566–1.569) | 1.304 (1.304–1.309) | 1.459 (1.458–1.464) | 1.082 (1.082–1.087) |
| `st-knn (fast, s=6)` | 0.935 (0.934–0.941) | 1.295 (1.291–1.302) | 1.032 (1.031–1.038) | 1.206 (1.205–1.213) | 0.879 (0.877–0.884) |

### Setup time and device memory, summed over scenes

| Mode | Create, ms | First step, ms | Device memory, MiB | Largest scene, MiB |
|---|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | 252 (249–254) | 2.2 (2.2–2.3) | 72.2 | 15.4 (32K Two-Layer Shear) |
| `signed (cold)` | 393 (392–394) | 2.6 (2.6–2.6) | 111.5 | 23.6 (32K Two-Layer Shear) |
| `signed (reuse)` | 392 (392–393) | 2.5 (2.5–2.5) | 130.1 | 27.6 (32K Two-Layer Shear) |
| `st-knn (signed exact)` | 415 (413–417) | 2.9 (2.9–2.9) | 278.2 | 58.5 (32K Two-Layer Shear) |
| `st-knn (signed s=2)` | 417 (413–417) | 3.4 (3.4–3.4) | 278.2 | 58.5 (32K Two-Layer Shear) |
| `st-knn (signed fast s=6)` | 415 (414–416) | 3.3 (3.3–3.3) | 278.2 | 58.5 (32K Two-Layer Shear) |
| `st-knn (hash s=2)` | 146 (144–146) | 1.7 (1.6–1.7) | 174.9 | 36.6 (32K Two-Layer Shear) |
| `st-knn (fast, s=6)` | 146 (146–146) | 1.1 (1.1–1.1) | 174.9 | 36.6 (32K Two-Layer Shear) |
