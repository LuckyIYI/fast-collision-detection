# Reuse4 — CUDA Meshlet-kNN fast-mode benchmark evidence

**PR:** [LuckyIYI/fast-collision-detection#91](https://github.com/LuckyIYI/fast-collision-detection/pull/91)  
**Contributor:** @pteu8  
**Tested base:** `95ed2b524e1bd042c05e03d879dd0cd876c63ebd`  
**Code change:** `39c5fc8f4fe27a921c7e6a3f90d3984cfc59cec6`  
**Hardware:** NVIDIA Tesla T4, Google Colab  
**Suite:** v3, 12 scenes

## Approach

Expand cached triangle candidate evaluation from two to four in the fast-mode EE reuse kernel, including virtual samples. The discovery schedule and existing high-recall behavior are retained. No additional persistent data structures, oracle changes, or benchmark modifications are included in the code patch.

## Official full-suite benchmark

Command: `bash scripts/score_cuda.sh --device-only`.

### Before

| Backend | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| bvh8 (exact, s=1) | 6.448 | 100.0% | 100.0% | 100.0% | 100.0% | 0.31x | PASS |
| bvh8 (amort, s=2) | 4.631 | 100.0% | 98.2% | 98.8% | 97.7% | 0.52x | PASS |
| st-knn (hash s=2) | 4.531 | 99.9% | 99.9% | 99.7% | 99.5% | 0.31x | PASS |
| st-knn (fast, s=6) | 2.995 | 97.5% | 98.4% | 96.2% | 96.0% | 0.30x | PASS |
| st-knn (hash s=1) | 5.335 | 100.0% | 99.9% | 99.9% | 99.6% | 0.31x | PASS |
| **meshlet-knn (s=6)** | **2.452** | 99.9% | **99.0%** | 99.4% | **97.5%** | 0.31x | PASS |
| meshlet-knn (s=6, high) | 3.782 | 99.9% | 99.7% | 99.4% | 98.9% | 0.31x | PASS |

### After

| Backend | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| bvh8 (exact, s=1) | 7.316 | 100.0% | 100.0% | 100.0% | 100.0% | 0.31x | PASS |
| bvh8 (amort, s=2) | 5.055 | 100.0% | 98.2% | 98.8% | 97.7% | 0.52x | PASS |
| st-knn (hash s=2) | 4.920 | 99.9% | 99.9% | 99.7% | 99.5% | 0.31x | PASS |
| st-knn (fast, s=6) | 3.334 | 97.5% | 98.4% | 96.2% | 96.0% | 0.30x | PASS |
| st-knn (hash s=1) | 5.793 | 100.0% | 99.9% | 99.9% | 99.6% | 0.31x | PASS |
| **meshlet-knn (s=6)** | **2.617** | 99.9% | **99.5%** | 99.4% | **98.2%** | 0.31x | PASS |
| meshlet-knn (s=6, high) | 3.720 | 99.9% | 99.7% | 99.4% | 98.9% | 0.31x | PASS |

## Paired validation

Six pairs on the same tested base and patch, alternating execution order (baseline first in odd pairs; Reuse4 first in even pairs), excluding two warm-up runs. The local benchmark was restricted to Meshlet fast mode to isolate timing; the oracle, scoring logic and scenes were unchanged. The harness modification is not part of this PR. Both binary/library paths were checked with `ldd`. Reported SM clock before every measured run was 1590 MHz.

| Metric | Baseline | Reuse4 |
|---|---:|---:|
| Mean GPU time (ms) | 3.2136 | 3.3605 |
| Avg EE Critical (%) | 99.0303 | 99.4588 |
| Avg EE Top-4 (%) | 97.4810 | 98.1976 |
| Avg VT Critical (%) | 99.8961 | 99.8961 |
| Avg VT Top-4 (%) | 99.4390 | 99.4390 |
| Avg Bloat | 0.3062 | 0.3065 |
| Max Invalid | 0 | 0 |

- Relative reduction in benchmark-average EE critical miss rate: 44.2%.
- Relative reduction in benchmark-average EE Top-4 miss rate: 28.5%.
- These percentages describe benchmark-average miss rates, not counts of unique contacts.

### Paired timings

| Pair | Baseline (ms) | Reuse4 (ms) | Overhead |
|---|---:|---:|---:|
| 1 | 3.1136 | 3.7043 | +18.97% |
| 2 | 3.1694 | 3.1496 | -0.62% |
| 3 | 3.4066 | 3.2255 | -5.32% |
| 4 | 3.3388 | 3.2281 | -3.32% |
| 5 | 3.3167 | 3.5314 | +6.47% |
| 6 | 2.9365 | 3.3241 | +13.20% |

Ratio of means: +4.57%; ratio of medians: +1.02%; median paired overhead: +2.92%. Range: -5.32% to +18.97%. Full-suite single-run overhead: +6.73%.

### Per-scene EE recall (six-run means, %)

| Scene | EE Crit before | EE Crit after | EE Top-4 before | EE Top-4 after |
|---|---:|---:|---:|---:|
| 8K Two-Layer Shear | 99.4078 | 100.0000 | 99.2319 | 99.8425 |
| 8K Folding Impact | 99.9325 | 100.0000 | 99.9159 | 100.0000 |
| 8K Single-Layer Fold | 99.9824 | 100.0000 | 98.9878 | 98.9316 |
| 8K Rotated Crossing | 99.8437 | 99.9984 | 98.9293 | 99.5323 |
| 32K Two-Layer Shear | 99.9995 | 100.0000 | 96.8818 | 96.9490 |
| 32K Single-Layer Fold | 96.7913 | 99.4273 | 93.1935 | 97.1474 |
| 8K Tight Twist | 98.2858 | 98.3341 | 98.6736 | 98.7108 |
| 8K Fast Flick | 100.0000 | 100.0000 | 99.9976 | 99.9976 |
| Coarse X-Crossing | 100.0000 | 100.0000 | 100.0000 | 100.0000 |
| 10K Unstructured Fold | 97.8594 | 99.2014 | 92.8901 | 95.5342 |
| 12K Irregular Sleeve | 97.1974 | 97.2404 | 93.9754 | 94.0612 |
| Coarse-on-Fine Contact | 99.0635 | 99.3043 | 97.0950 | 97.6647 |

## Limitations and requested feedback

- Timing variance remains substantial: three of six individual pairs exceed +5%. The observed aggregate overhead is within 5%, but a true overhead below 5% has not been established.
- The unrounded-to-tenths EE critical average (99.4588%) is below the 99.5% Tier 2 threshold. No Tier 2 claim.
- One small mean EE Top-4 regression in 8K Single-Layer Fold (-0.0562 percentage points). No mean EE critical regressions in the twelve measured scenes.
- Bloat increased slightly in the paired data; rounded scoreboard bloat is unchanged.
- CUDA only. Metal parity and other GPU hardware validation pending. Conceptually related to #78; compatibility with #81 untested.
- The target branch advanced after testing; the inspected CUDA source blob was identical at `9183cb1`. The newer revision was not benchmarked.
- AI-assisted development and analysis; benchmark execution performed by the contributor in Colab.
- This document transcribes the supplied benchmark output, not the raw per-run JSON files.

Feedback on the fast-mode quality/runtime trade-off and whether to gate extra candidates behind a selective policy or quality budget would be appreciated.
