# Suite v3 on NVIDIA A100

Measured for [#114](https://github.com/LuckyIYI/fast-collision-detection/issues/114) using the [#68 harness](https://github.com/LuckyIYI/fast-collision-detection/pull/68).

**Hardware** — NVIDIA A100-PCIE-40GB, CUDA build toolkit 12.8.93, NVIDIA driver 580.173.02, Warp 1.20.0 (reported toolkit 13.4), Newton `9bde7fb` (1.10.0.dev0).

`bash scripts/score_cuda.sh --device-only` measured all eight built-in configurations at `3592d6d` (re-run after #118 / #121 changed the CUDA backends). Newton used the same exported Suite v3 frames and the frozen CPU oracle through the harness merged in #68. Newton was measured at `1a03e00`; nothing it depends on (frames, scenes, oracle, scorer, Newton harness) changed between the two commits. Each set ran on one physical A100-PCIE-40GB. One full warm-up repeat per configuration was discarded. Timings are the median [min–max] of three measured repeats. Each repeat uses the harness's median of three timing passes with the first five steps excluded. Suite timing is the sum of each repeat's per-scene times. The recall columns average the 13 scene scores for each repeat, using the frozen scorer's three-substep window and critical distance of `< 0.5r`. A range is shown for quality and overflow when the formatted repeats differ.

Newton uses an upstream BVH refit or rebuild before VT and EE detection at every step. Capacity is VT slots per vertex / directed EE slots per edge. Overflow sums excess entries across all steps before the Newton runner deduplicates EE directions. Suite peaks are the largest attempted counts per owner over all scenes and steps. The capacity sweep measured **201 VT / 351 EE** as the default-buffer peaks across both modes, then reran each mode with those capacities. All six measured expanded-buffer runs had zero VT and EE overflow.

The Newton commands below show one repeat. Use both modes and both capacities, with a warm-up before the three measured repeats.

```bash
bash scripts/build_cuda.sh
.build/cuda/fcd-bench-cuda --export-frames .build/frames.bin
python python/bench_newton_cuda.py --frames .build/frames.bin --pairs-out .build/pairs.bin \
  --mode refit --vt-capacity 201 --ee-capacity 351
.build/cuda/fcd-bench-cuda --score-pairs .build/pairs.bin --label "Newton refit (201/351)"
```

## Overall

| Backend | Tier | Config | Sum GPU ms | VT crit | EE crit | VT Top-4 | EE Top-4 | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bvh8` | Tier 1 | `exact, s=1` | 3.6992 [3.5613–3.7371] | 99.9998% | 99.9965% | 99.9999% | 99.9966% | PASS |
| `bvh8` | Tier 3 | `amort, s=2` | 2.3457 [2.1732–2.4186] | 99.9660% | 98.3087% | 98.8990% | 97.8578% | PASS |
| `st-knn` | Tier 2 | `hash s=2` | 1.4741 [1.4725–1.4744] | 99.9438% | 99.9055% | 99.7663% | 99.5700% | PASS |
| `st-knn` | Tier 3 | `fast, s=6` | 1.0920 [1.0897–1.1195] | 98.6731% | 99.0838% | 97.8730% | 97.6243% | PASS |
| `st-knn` | Tier 2 | `hash s=1` | 1.9793 [1.8562–2.0080] | 99.9781% | 99.9190% | 99.8814% | 99.6722% | PASS |
| `meshlet-knn` | Tier 3 | `s=6` | 1.4078 [1.3816–1.6103] | 99.8772% | 99.5072% | 99.6733% | 98.4450% | PASS |
| `meshlet-knn` | Tier 2 | `s=6, high` | 1.6608 [1.5796–1.7402] | 99.8772% | 99.7610% | 99.6733% | 99.0837% | PASS |
| `grid-hash` | Reference | `exact` | 6.8101 [6.7755–6.8239] | 99.9998% | 99.9995% | 99.9999% | 99.9998% | PASS |
| `Newton / Warp` | Reference | `refit, 16/32` | 34.8207 [34.7658–35.2288] | 71.1874% | 88.8293% | 74.1159% | 91.2750% | FAIL |
| `Newton / Warp` | Reference | `rebuild, 16/32` | 39.5463 [38.9776–41.2879] | 72.9082% | 89.7043% | 76.0712% | 91.8836% | FAIL |
| `Newton / Warp` | Reference | `refit, 201/351` | 35.9535 [35.0370–37.8616] | 100.0000% | 99.9959% | 100.0000% | 99.7748% | FAIL |
| `Newton / Warp` | Reference | `rebuild, 201/351` | 40.6632 [39.7898–41.7176] | 100.0000% | 99.9959% | 100.0000% | 99.7748% | FAIL |

The built-in tier labels identify the corresponding CUDA leaderboard slots. Status comes from the scorer's recall, bloat and invalid-pair thresholds. The four-decimal recall values show whether each configuration reached its tier target in these runs.

`st-knn (fast, s=6)` had the lowest total at 1.0920 ms. `st-knn (hash s=2)` took 1.4741 ms. Overflow-free Newton refit took 24.4× as long as `st-knn (hash s=2)`.

Default Newton refit dropped 95,450,737 VT and 434,939,931 directed EE entries (repeat medians). Expanded buffers changed average VT / EE critical recall from 71.1874% / 88.8293% to 100.0000% / 99.9959%.
Default Newton rebuild dropped 95,450,737 VT and 434,939,931 directed EE entries (repeat medians). Expanded buffers changed average VT / EE critical recall from 72.9082% / 89.7043% to 100.0000% / 99.9959%.

EE critical recall remained below 100% with zero overflow on `12K Irregular Sleeve` (99.9472% refit, 99.9472% rebuild).

`8K Fast Flick` dominates Newton's suite bloat (47,061.6× with expanded buffers and refit). The frozen scorer floors the oracle-pair denominator at one, so Newton's raw emissions on frames with no oracle pairs raise this ratio sharply. Newton's output is scored with its upstream adjacency filtering, as in #68.

The two built-in exact-mode labels are preserved from the harness. Their average EE critical scores at JSON precision were 99.9965% for BVH8 and 99.9995% for grid-hash.

## Bloat, invalid pairs and Newton overflow

| Backend / config | Avg bloat | Invalid | VT overflow | Directed EE overflow | VT peak / owner | Directed EE peak / owner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bvh8 (exact, s=1)` | 0.3045× | 0 | — | — | — | — |
| `bvh8 (amort, s=2)` | 0.5224× | 0 | — | — | — | — |
| `st-knn (hash s=2)` | 0.3040× | 0 | — | — | — | — |
| `st-knn (fast, s=6)` | 0.3025× | 0 | — | — | — | — |
| `st-knn (hash s=1)` | 0.3042× | 0 | — | — | — | — |
| `meshlet-knn (s=6)` | 0.3031× | 0 | — | — | — | — |
| `meshlet-knn (s=6, high)` | 0.3036× | 0 | — | — | — | — |
| `grid-hash (exact)` | 0.3045× | 0 | — | — | — | — |
| `Newton refit (16/32)` | 3621.3907× | 0 | 95,450,737 | 434,939,931 | 201 | 351 |
| `Newton rebuild (16/32)` | 3621.3946× | 0 | 95,450,737 | 434,939,931 | 201 | 351 |
| `Newton refit (201/351)` | 3621.6372× | 0 | 0 | 0 | 201 | 351 |
| `Newton rebuild (201/351)` | 3621.6372× | 0 | 0 | 0 | 201 | 351 |

## Per-scene Newton results

| Scene | Newton mode / slots | GPU ms/step | VT crit | EE crit | VT Top-4 | EE Top-4 | Bloat | VT overflow | Directed EE overflow | VT peak / owner | Directed EE peak / owner |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K Two-Layer Shear | `refit, 16/32` | 1.5928 [1.5912–1.5938] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.3683× | 0 | 858 | 16 | 35 |
| 8K Two-Layer Shear | `rebuild, 16/32` | 2.1098 [2.0972–2.4506] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.3683× | 0 | 858 | 16 | 35 |
| 8K Two-Layer Shear | `refit, 201/351` | 1.4659 [0.9442–1.7055] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.3683× | 0 | 0 | 16 | 35 |
| 8K Two-Layer Shear | `rebuild, 201/351` | 2.1451 [2.0069–2.5697] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.3683× | 0 | 0 | 16 | 35 |
| 8K Folding Impact | `refit, 16/32` | 1.0094 [0.5518–1.0107] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.3316× | 0 | 0 | 10 | 27 |
| 8K Folding Impact | `rebuild, 16/32` | 2.0057 [2.0001–2.0129] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.3316× | 0 | 0 | 10 | 27 |
| 8K Folding Impact | `refit, 201/351` | 1.1327 [1.1303–1.1345] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.3316× | 0 | 0 | 10 | 27 |
| 8K Folding Impact | `rebuild, 201/351` | 1.9610 [1.1811–2.1287] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.3316× | 0 | 0 | 10 | 27 |
| 8K Single-Layer Fold | `refit, 16/32` | 2.5899 [2.1717–2.6219] | 69.3398% | 99.9490% | 74.0200% | 99.9880% | 2.1370× | 1,729,150 | 7,041,876 | 34 | 101 |
| 8K Single-Layer Fold | `rebuild, 16/32` | 2.0383 [1.8101–2.2372] | 69.3018% | 99.9804% | 74.0365% | 99.9951% | 2.1372× | 1,729,150 | 7,041,876 | 34 | 101 |
| 8K Single-Layer Fold | `refit, 201/351` | 2.6143 [1.5349–2.6236] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 2.3708× | 0 | 0 | 34 | 101 |
| 8K Single-Layer Fold | `rebuild, 201/351` | 3.0690 [1.9408–3.2898] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 2.3708× | 0 | 0 | 34 | 101 |
| 8K Rotated Crossing | `refit, 16/32` | 3.5062 [3.4328–3.5106] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.4244× | 0 | 0 | 15 | 31 |
| 8K Rotated Crossing | `rebuild, 16/32` | 2.5957 [2.4471–2.6661] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.4244× | 0 | 0 | 15 | 31 |
| 8K Rotated Crossing | `refit, 201/351` | 3.2042 [2.5506–3.6208] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.4244× | 0 | 0 | 15 | 31 |
| 8K Rotated Crossing | `rebuild, 201/351` | 2.7951 [2.3453–2.7993] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.4244× | 0 | 0 | 15 | 31 |
| 32K Two-Layer Shear | `refit, 16/32` | 3.9221 [3.8776–4.8354] | 47.6692% | 98.1871% | 56.1012% | 99.1624% | 1.1793× | 19,576,082 | 88,174,757 | 54 | 99 |
| 32K Two-Layer Shear | `rebuild, 16/32` | 4.4913 [4.4668–4.7420] | 48.7206% | 97.9738% | 58.9860% | 99.2520% | 1.1909× | 19,576,082 | 88,174,757 | 54 | 99 |
| 32K Two-Layer Shear | `refit, 201/351` | 4.4151 [4.1612–5.0052] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.8309× | 0 | 0 | 54 | 99 |
| 32K Two-Layer Shear | `rebuild, 201/351` | 5.0335 [4.7537–5.8719] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.8309× | 0 | 0 | 54 | 99 |
| 32K Single-Layer Fold | `refit, 16/32` | 6.7054 [6.5660–6.8453] | 12.3675% | 31.0847% | 20.6734% | 42.8612% | 0.4787× | 53,149,723 | 251,922,596 | 102 | 282 |
| 32K Single-Layer Fold | `rebuild, 16/32` | 7.0753 [7.0067–7.0763] | 17.4096% | 38.4941% | 25.3902% | 48.4727% | 0.4786× | 53,149,723 | 251,922,596 | 102 | 282 |
| 32K Single-Layer Fold | `refit, 201/351` | 6.4861 [6.4574–6.4873] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.2383× | 0 | 0 | 102 | 282 |
| 32K Single-Layer Fold | `rebuild, 201/351` | 6.2804 [6.2588–6.2892] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.2383× | 0 | 0 | 102 | 282 |
| 8K Tight Twist | `refit, 16/32` | 2.8641 [2.7989–3.5834] | 35.0011% | 78.5372% | 39.4382% | 84.0163% | 0.9641× | 4,726,766 | 23,360,287 | 58 | 112 |
| 8K Tight Twist | `rebuild, 16/32` | 3.3536 [3.3383–4.0887] | 39.9808% | 72.3965% | 47.2280% | 78.5350% | 1.0043× | 4,726,766 | 23,360,287 | 58 | 112 |
| 8K Tight Twist | `refit, 201/351` | 3.7732 [3.4988–3.9636] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.4952× | 0 | 0 | 58 | 112 |
| 8K Tight Twist | `rebuild, 201/351` | 4.0131 [3.2727–4.0139] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.4952× | 0 | 0 | 58 | 112 |
| 8K Fast Flick | `refit, 16/32` | 1.4539 [0.8455–1.4556] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 47061.5663× | 0 | 0 | 13 | 28 |
| 8K Fast Flick | `rebuild, 16/32` | 2.0901 [2.0899–2.0994] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 47061.5663× | 0 | 0 | 13 | 28 |
| 8K Fast Flick | `refit, 201/351` | 1.5784 [1.5733–1.5788] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 47061.5663× | 0 | 0 | 13 | 28 |
| 8K Fast Flick | `rebuild, 201/351` | 1.8854 [1.3067–2.2214] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 47061.5663× | 0 | 0 | 13 | 28 |
| Coarse X-Crossing | `refit, 16/32` | 0.4107 [0.4019–0.4511] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.0000× | 0 | 0 | 6 | 13 |
| Coarse X-Crossing | `rebuild, 16/32` | 0.7101 [0.7061–0.7899] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.0000× | 0 | 0 | 6 | 13 |
| Coarse X-Crossing | `refit, 201/351` | 0.7474 [0.4070–0.7475] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.0000× | 0 | 0 | 6 | 13 |
| Coarse X-Crossing | `rebuild, 201/351` | 1.3055 [1.2999–1.3061] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.0000× | 0 | 0 | 6 | 13 |
| 10K Unstructured Fold | `refit, 16/32` | 2.7309 [2.7043–3.9669] | 62.8935% | 94.5094% | 65.6598% | 97.9543% | 1.6602× | 3,150,409 | 14,195,186 | 49 | 148 |
| 10K Unstructured Fold | `rebuild, 16/32` | 3.1731 [3.1707–3.3843] | 64.1380% | 95.2065% | 66.7733% | 98.2387% | 1.6611× | 3,150,409 | 14,195,186 | 49 | 148 |
| 10K Unstructured Fold | `refit, 201/351` | 2.9427 [2.7973–4.4231] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 2.0435× | 0 | 0 | 49 | 148 |
| 10K Unstructured Fold | `rebuild, 201/351` | 3.6024 [3.2330–3.6438] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 2.0435× | 0 | 0 | 49 | 148 |
| 12K Irregular Sleeve | `refit, 16/32` | 4.4417 [3.8774–4.5396] | 19.0921% | 53.4291% | 25.4078% | 63.2412% | 0.6465× | 12,851,987 | 49,137,252 | 201 | 351 |
| 12K Irregular Sleeve | `rebuild, 16/32` | 4.2973 [4.2958–4.7390] | 27.0325% | 62.9213% | 32.9062% | 70.5574% | 0.6450× | 12,851,987 | 49,137,252 | 201 | 351 |
| 12K Irregular Sleeve | `refit, 201/351` | 3.7140 [3.7036–4.0900] | 100.0000% | 99.9472% | 100.0000% | 97.0718% | 1.2216× | 0 | 0 | 201 | 351 |
| 12K Irregular Sleeve | `rebuild, 201/351` | 4.5017 [4.3599–4.9443] | 100.0000% | 99.9472% | 100.0000% | 97.0718% | 1.2216× | 0 | 0 | 201 | 351 |
| Coarse-on-Fine Contact | `refit, 16/32` | 2.2073 [2.1890–2.9790] | 79.0733% | 99.0840% | 82.2068% | 99.3513% | 3.1193× | 266,620 | 1,107,119 | 30 | 96 |
| Coarse-on-Fine Contact | `rebuild, 16/32` | 3.7413 [3.3139–3.7614] | 81.2233% | 99.1827% | 83.6051% | 99.4363% | 3.1191× | 266,620 | 1,107,119 | 30 | 96 |
| Coarse-on-Fine Contact | `refit, 201/351` | 3.1144 [3.1072–3.1166] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 3.1897× | 0 | 0 | 30 | 96 |
| Coarse-on-Fine Contact | `rebuild, 201/351` | 2.4648 [2.4029–3.1228] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 3.1897× | 0 | 0 | 30 | 96 |
| 8K Approaching Impact | `refit, 16/32` | 1.1529 [0.6732–1.1537] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.2028× | 0 | 0 | 13 | 28 |
| 8K Approaching Impact | `rebuild, 16/32` | 2.0631 [1.2071–2.0699] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.2028× | 0 | 0 | 13 | 28 |
| 8K Approaching Impact | `refit, 201/351` | 1.2719 [0.7540–1.2754] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.2028× | 0 | 0 | 13 | 28 |
| 8K Approaching Impact | `rebuild, 201/351` | 2.1860 [2.1775–2.1878] | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.2028× | 0 | 0 | 13 | 28 |

## Verification

- Captured `st-knn (hash s=2)` pairs from the native CUDA quality pass and replayed the same stream with `--score-pairs`. The 13 per-scene rows and the summary matched exactly, including timing, all recall fields, bloat, invalid counts and status.
- Compared the native run's frames and metadata byte-for-byte with `--export-frames`. The Newton reader and Warp float32 upload reproduced the native bytes for all 380 frames. The Newton runner also checked triangle order and remapped Newton edge IDs to the canonical edge order. The SHA-256 digest was `400396b96281ad265e0e5f4c9ae50b3f023d165c2e18a1eaf4f9031767c052ef`.
- All CUDA runs, Newton runs and replay outputs agreed on the 13 ordered scene names, including `8K Approaching Impact`.
