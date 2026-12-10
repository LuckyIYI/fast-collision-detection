Note (T4): the one-thread floor `null` is not a lower bound on this GPU (it is slower than a2 in 30 of 65 cells; see the T4 section of the #97 write-up), so the "c32, floors equalized" sensitivity columns below are not meaningful here. The raw verdicts and crossovers are.

Verdicts at K = 4/8/16/32/64, best bitonic (c32/c16/cw) vs best scalar (a/a2/b): B = bitonic faster, S = scalar faster, = = tie. The last two columns are a sensitivity check: c32 moved from the 32-lane team floor (nullw) onto the one-thread floor (null), to remove the memory-mapping gap (see analyze_topk.py).

| workload | mean stream | verdicts vs best scalar | crossover vs best scalar | crossover vs (a) | c32 vs best scalar | c32 verdicts, floors equalized | c32 crossover, floors equalized |
|---|---:|---|---|---|---|---|---|
| st-knn VT | 21.6 | `B B B B B` | 4 | 4 | 8 | `S S B B S` | none up to 64 |
| st-knn EE | 12.6 | `S = = B B` | 32 | 32 | 64 | `S S S S S` | none up to 64 |
| meshlet Top-M | 138.8 | `B B B B B` | 4 | 4 | 4 | `S S B = S` | none up to 64 |
| synthetic L=32 pIn=0.05 iid | 32.0 | `B B B B B` | 4 | 4 | 8 | `S = B B S` | none up to 64 |
| synthetic L=32 pIn=0.25 iid | 32.0 | `S B B B B` | 8 | 8 | 8 | `S = B B S` | none up to 64 |
| synthetic L=32 pIn=1.0 iid | 32.0 | `= B B B B` | 8 | 8 | 8 | `S = B B S` | none up to 64 |
| synthetic L=128 pIn=0.05 iid | 128.0 | `B B B B B` | 4 | 4 | 4 | `S S B S S` | none up to 64 |
| synthetic L=128 pIn=0.25 iid | 128.0 | `B B B B B` | 4 | 4 | 4 | `S S B B S` | none up to 64 |
| synthetic L=128 pIn=1.0 iid | 128.0 | `B B B B B` | 4 | 4 | 4 | `S S B S S` | none up to 64 |
| synthetic L=128 pIn=1.0 desc | 128.0 | `B B B B B` | 4 | 4 | 4 | `S S B B S` | none up to 64 |
| synthetic L=512 pIn=0.05 iid | 512.0 | `B B B B B` | 4 | 4 | 4 | `S = B = S` | none up to 64 |
| synthetic L=512 pIn=0.25 iid | 512.0 | `B B B B B` | 4 | 4 | 4 | `S B B B S` | none up to 64 |
| synthetic L=512 pIn=1.0 iid | 512.0 | `B B B B B` | 4 | 4 | 4 | `S S B B S` | none up to 64 |

### st-knn VT

mean stream 21.6; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.136 [4%] | 0.158 [2%] | 0.208 [4%] | 0.284 [2%] | 0.438 [2%] |
| a | 0.125 [0%] | 0.410 [0%] | 0.347 [2%] | 0.547 [7%] | 3.984 [2%] |
| a2 | 0.123 [0%] | 0.195 [1%] | 0.459 [0%] | 0.416 [1%] | 0.363 [1%] |
| b | 0.511 [0%] | 0.962 [0%] | 1.907 [0%] | 3.659 [0%] | 6.667 [1%] |
| nullw | 0.072 [3%] | 0.075 [4%] | 0.079 [5%] | 0.091 [1%] | 0.151 [0%] |
| c32 | 0.139 [14%] | 0.139 [3%] | 0.153 [7%] | 0.162 [14%] | 0.219 [7%] |
| c16 | 0.074 [6%] | 0.087 [3%] | 0.106 [13%] | 0.143 [10%] | 0.179 [8%] |
| cw | 0.075 [5%] | 0.101 [7%] | 0.106 [12%] | 0.161 [8%] | 0.195 [5%] |
| e | 0.081 [6%] | 0.135 [2%] | 0.176 [4%] | 0.242 [5%] | 0.288 [1%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 2.94 | 3.41 | 4.48 | 6.12 | 9.46 |
| a | 2.71 | 8.85 | 7.49 | 11.80 | 85.94 |
| a2 | 2.65 | 4.20 | 9.89 | 8.97 | 7.83 |
| b | 11.02 | 20.74 | 41.14 | 78.92 | 143.80 |
| nullw | 1.55 | 1.61 | 1.70 | 1.96 | 3.25 |
| c32 | 3.01 | 2.99 | 3.30 | 3.49 | 4.73 |
| c16 | 1.60 | 1.89 | 2.29 | 3.08 | 3.87 |
| cw | 1.61 | 2.19 | 2.28 | 3.47 | 4.21 |
| e | 1.75 | 2.91 | 3.80 | 5.21 | 6.21 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.011 | +0.253 | +0.139 | +0.264 | +3.546 |
| a2 | -0.014 | +0.037 | +0.251 | +0.132 | -0.076 |
| b | +0.374 | +0.804 | +1.699 | +3.375 | +6.229 |
| c32 | +0.068 | +0.064 | +0.074 | +0.071 | +0.068 |
| c16 | +0.002 | +0.013 | +0.027 | +0.052 | +0.029 |
| cw | +0.003 | +0.027 | +0.027 | +0.070 | +0.044 |
| e | +0.009 | +0.060 | +0.097 | +0.151 | +0.137 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.123 | c16 0.074 | 0.60x bitonic faster | 0.59x bitonic faster | 1.14x scalar faster | 1.67x scalar faster | 0.66x |
| 8 | a2 0.195 | c16 0.087 | 0.45x bitonic faster | 0.21x bitonic faster | 0.71x bitonic faster | 1.14x scalar faster | 0.69x |
| 16 | a 0.347 | cw 0.106 | 0.30x bitonic faster | 0.30x bitonic faster | 0.44x bitonic faster | 0.81x bitonic faster | 0.51x |
| 32 | a2 0.416 | c16 0.143 | 0.34x bitonic faster | 0.26x bitonic faster | 0.39x bitonic faster | 0.85x bitonic faster | 0.58x |
| 64 | a2 0.363 | c16 0.179 | 0.49x bitonic faster | 0.05x bitonic faster | 0.60x bitonic faster | 1.40x scalar faster | 0.79x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **8**; sensitivity check, c32 floors equalized: none up to 64.

### st-knn EE

mean stream 12.6; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.068 [1%] | 0.091 [0%] | 0.143 [0%] | 0.243 [1%] | 0.422 [1%] |
| a | 0.071 [0%] | 0.152 [0%] | 0.145 [2%] | 0.550 [2%] | 3.926 [0%] |
| a2 | 0.070 [0%] | 0.106 [0%] | 0.209 [0%] | 0.247 [0%] | 0.366 [2%] |
| b | 0.305 [0%] | 0.747 [0%] | 2.018 [0%] | 4.120 [0%] | 6.821 [0%] |
| nullw | 0.120 [5%] | 0.121 [4%] | 0.123 [4%] | 0.138 [3%] | 0.238 [0%] |
| c32 | 0.266 [7%] | 0.258 [5%] | 0.265 [5%] | 0.270 [7%] | 0.332 [5%] |
| c16 | 0.089 [5%] | 0.110 [6%] | 0.154 [5%] | 0.189 [7%] | 0.255 [5%] |
| cw | 0.087 [5%] | 0.108 [7%] | 0.149 [7%] | 0.269 [5%] | 0.327 [4%] |
| e | 0.098 [4%] | 0.155 [7%] | 0.231 [7%] | 0.330 [5%] | 0.467 [4%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.86 | 1.14 | 1.80 | 3.07 | 5.33 |
| a | 0.90 | 1.92 | 1.82 | 6.94 | 49.56 |
| a2 | 0.88 | 1.34 | 2.64 | 3.11 | 4.62 |
| b | 3.85 | 9.43 | 25.47 | 52.01 | 86.10 |
| nullw | 1.51 | 1.53 | 1.55 | 1.74 | 3.01 |
| c32 | 3.36 | 3.26 | 3.34 | 3.40 | 4.19 |
| c16 | 1.13 | 1.38 | 1.94 | 2.39 | 3.22 |
| cw | 1.10 | 1.37 | 1.88 | 3.40 | 4.13 |
| e | 1.24 | 1.95 | 2.92 | 4.16 | 5.89 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | +0.003 | +0.061 | +0.002 | +0.307 | +3.504 |
| a2 | +0.001 | +0.015 | +0.067 | +0.003 | -0.056 |
| b | +0.237 | +0.657 | +1.875 | +3.877 | +6.399 |
| c32 | +0.146 | +0.137 | +0.142 | +0.132 | +0.094 |
| c16 | -0.030 | -0.012 | +0.031 | +0.051 | +0.017 |
| cw | -0.032 | -0.013 | +0.026 | +0.131 | +0.089 |
| e | -0.022 | +0.033 | +0.108 | +0.192 | +0.228 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.070 | cw 0.087 | 1.26x scalar faster | 1.23x scalar faster | 3.82x scalar faster | 3.08x scalar faster | 1.41x |
| 8 | a2 0.106 | cw 0.108 | 1.02x tie | 0.71x bitonic faster | 2.44x scalar faster | 2.15x scalar faster | 1.46x |
| 16 | a 0.145 | cw 0.149 | 1.03x tie | 1.03x tie | 1.83x scalar faster | 1.97x scalar faster | 1.60x |
| 32 | a2 0.247 | c16 0.189 | 0.77x bitonic faster | 0.34x bitonic faster | 1.09x scalar faster | 1.52x scalar faster | 1.34x |
| 64 | a2 0.366 | c16 0.255 | 0.70x bitonic faster | 0.06x bitonic faster | 0.91x bitonic faster | 1.41x scalar faster | 1.27x |

Crossover K: vs best scalar **32**; vs (a) (StTop4 pattern) **32**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: none up to 64.

### meshlet Top-M

mean stream 138.8; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.353 [7%] | 0.408 [4%] | 0.397 [6%] | 0.395 [1%] | 0.463 [7%] |
| a | 0.190 [3%] | 0.557 [1%] | 0.548 [0%] | 0.443 [3%] | 4.536 [0%] |
| a2 | 0.184 [0%] | 0.292 [2%] | 0.591 [0%] | 0.526 [1%] | 0.194 [2%] |
| b | 0.671 [1%] | 0.973 [0%] | 1.600 [0%] | 2.959 [0%] | 5.525 [0%] |
| nullw | 0.035 [0%] | 0.036 [1%] | 0.038 [0%] | 0.042 [0%] | 0.049 [0%] |
| c32 | 0.062 [5%] | 0.072 [6%] | 0.085 [4%] | 0.088 [3%] | 0.104 [4%] |
| c16 | 0.070 [2%] | 0.082 [5%] | 0.091 [5%] | 0.111 [5%] | 0.144 [5%] |
| cw | 0.070 [2%] | 0.082 [4%] | 0.092 [4%] | 0.088 [4%] | 0.105 [5%] |
| e | 0.079 [2%] | 0.090 [3%] | 0.093 [5%] | 0.068 [5%] | 0.092 [4%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 49.01 | 56.63 | 55.05 | 54.80 | 64.27 |
| a | 26.36 | 77.32 | 76.08 | 61.46 | 629.70 |
| a2 | 25.54 | 40.57 | 82.01 | 72.98 | 26.89 |
| b | 93.10 | 135.15 | 222.09 | 410.87 | 767.06 |
| nullw | 4.89 | 5.00 | 5.32 | 5.76 | 6.84 |
| c32 | 8.56 | 9.99 | 11.77 | 12.18 | 14.43 |
| c16 | 9.69 | 11.44 | 12.62 | 15.38 | 20.01 |
| cw | 9.71 | 11.33 | 12.83 | 12.19 | 14.53 |
| e | 11.00 | 12.43 | 12.91 | 9.41 | 12.77 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.163 | +0.149 | +0.151 | +0.048 | +4.073 |
| a2 | -0.169 | -0.116 | +0.194 | +0.131 | -0.269 |
| b | +0.318 | +0.566 | +1.203 | +2.565 | +5.062 |
| c32 | +0.026 | +0.036 | +0.046 | +0.046 | +0.055 |
| c16 | +0.035 | +0.046 | +0.053 | +0.069 | +0.095 |
| cw | +0.035 | +0.046 | +0.054 | +0.046 | +0.055 |
| e | +0.044 | +0.054 | +0.055 | +0.026 | +0.043 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.184 | c32 0.062 | 0.34x bitonic faster | 0.32x bitonic faster | 0.34x bitonic faster | 2.06x scalar faster | 0.43x |
| 8 | a2 0.292 | c32 0.072 | 0.25x bitonic faster | 0.13x bitonic faster | 0.25x bitonic faster | 1.52x scalar faster | 0.31x |
| 16 | a 0.548 | c32 0.085 | 0.15x bitonic faster | 0.15x bitonic faster | 0.15x bitonic faster | 0.81x bitonic faster | 0.17x |
| 32 | a 0.443 | c32 0.088 | 0.20x bitonic faster | 0.20x bitonic faster | 0.20x bitonic faster | 1.00x tie | 0.15x |
| 64 | a2 0.194 | c32 0.104 | 0.54x bitonic faster | 0.02x bitonic faster | 0.54x bitonic faster | 2.67x scalar faster | 0.47x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **4**; sensitivity check, c32 floors equalized: none up to 64.

### synthetic L=32 pIn=0.05 iid

mean stream 32.0; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.165 [6%] | 0.171 [7%] | 0.208 [19%] | 0.246 [2%] | 0.301 [3%] |
| a | 0.094 [1%] | 0.523 [0%] | 0.524 [0%] | 0.306 [2%] | 2.281 [21%] |
| a2 | 0.088 [1%] | 0.217 [1%] | 0.529 [0%] | 0.541 [0%] | 0.205 [2%] |
| b | 0.733 [0%] | 1.010 [0%] | 1.468 [0%] | 2.461 [0%] | 4.341 [1%] |
| nullw | 0.049 [3%] | 0.050 [2%] | 0.054 [2%] | 0.067 [0%] | 0.109 [0%] |
| c32 | 0.099 [5%] | 0.095 [2%] | 0.098 [3%] | 0.099 [4%] | 0.112 [1%] |
| c16 | 0.073 [3%] | 0.102 [4%] | 0.116 [3%] | 0.143 [2%] | 0.187 [7%] |
| cw | 0.073 [3%] | 0.100 [4%] | 0.119 [3%] | 0.100 [3%] | 0.113 [2%] |
| e | 0.053 [3%] | 0.061 [4%] | 0.071 [4%] | 0.069 [0%] | 0.109 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 5.27 | 5.47 | 6.65 | 7.86 | 9.64 |
| a | 3.02 | 16.73 | 16.76 | 9.80 | 72.99 |
| a2 | 2.82 | 6.94 | 16.93 | 17.31 | 6.56 |
| b | 23.46 | 32.32 | 46.97 | 78.75 | 138.91 |
| nullw | 1.56 | 1.60 | 1.73 | 2.15 | 3.50 |
| c32 | 3.17 | 3.05 | 3.12 | 3.16 | 3.59 |
| c16 | 2.35 | 3.25 | 3.70 | 4.57 | 5.98 |
| cw | 2.33 | 3.19 | 3.82 | 3.19 | 3.62 |
| e | 1.69 | 1.96 | 2.26 | 2.21 | 3.50 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.070 | +0.352 | +0.316 | +0.061 | +1.980 |
| a2 | -0.076 | +0.046 | +0.321 | +0.295 | -0.096 |
| b | +0.569 | +0.839 | +1.260 | +2.215 | +4.040 |
| c32 | +0.050 | +0.045 | +0.043 | +0.032 | +0.003 |
| c16 | +0.025 | +0.052 | +0.062 | +0.076 | +0.077 |
| cw | +0.024 | +0.050 | +0.065 | +0.032 | +0.004 |
| e | +0.004 | +0.011 | +0.017 | +0.002 | -0.000 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.088 | cw 0.073 | 0.83x bitonic faster | 0.77x bitonic faster | 1.12x scalar faster | 2.44x scalar faster | 0.60x |
| 8 | a2 0.217 | c32 0.095 | 0.44x bitonic faster | 0.18x bitonic faster | 0.44x bitonic faster | 1.00x tie | 0.28x |
| 16 | a 0.524 | c32 0.098 | 0.19x bitonic faster | 0.19x bitonic faster | 0.19x bitonic faster | 0.48x bitonic faster | 0.13x |
| 32 | a 0.306 | c32 0.099 | 0.32x bitonic faster | 0.32x bitonic faster | 0.32x bitonic faster | 0.90x bitonic faster | 0.23x |
| 64 | a2 0.205 | c32 0.112 | 0.55x bitonic faster | 0.05x bitonic faster | 0.55x bitonic faster | 1.48x scalar faster | 0.53x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **8**; sensitivity check, c32 floors equalized: none up to 64.

### synthetic L=32 pIn=0.25 iid

mean stream 32.0; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.115 [20%] | 0.141 [2%] | 0.193 [4%] | 0.277 [3%] | 0.279 [1%] |
| a | 0.100 [2%] | 0.527 [0%] | 0.528 [0%] | 0.365 [0%] | 2.583 [21%] |
| a2 | 0.095 [1%] | 0.202 [1%] | 0.533 [0%] | 0.543 [0%] | 0.226 [1%] |
| b | 0.909 [0%] | 1.338 [0%] | 2.037 [0%] | 3.410 [0%] | 5.652 [1%] |
| nullw | 0.049 [3%] | 0.052 [2%] | 0.053 [2%] | 0.067 [0%] | 0.109 [0%] |
| c32 | 0.112 [2%] | 0.111 [2%] | 0.112 [1%] | 0.113 [2%] | 0.125 [1%] |
| c16 | 0.129 [1%] | 0.090 [2%] | 0.087 [4%] | 0.107 [2%] | 0.125 [3%] |
| cw | 0.128 [2%] | 0.091 [2%] | 0.087 [2%] | 0.115 [1%] | 0.123 [2%] |
| e | 0.110 [1%] | 0.121 [3%] | 0.123 [2%] | 0.124 [1%] | 0.137 [3%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 3.68 | 4.52 | 6.19 | 8.87 | 8.92 |
| a | 3.21 | 16.85 | 16.90 | 11.69 | 82.64 |
| a2 | 3.05 | 6.46 | 17.06 | 17.36 | 7.22 |
| b | 29.08 | 42.82 | 65.19 | 109.13 | 180.85 |
| nullw | 1.57 | 1.67 | 1.71 | 2.16 | 3.50 |
| c32 | 3.60 | 3.54 | 3.59 | 3.63 | 4.01 |
| c16 | 4.13 | 2.88 | 2.79 | 3.42 | 4.01 |
| cw | 4.08 | 2.90 | 2.78 | 3.68 | 3.95 |
| e | 3.51 | 3.87 | 3.94 | 3.96 | 4.39 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.015 | +0.385 | +0.335 | +0.088 | +2.304 |
| a2 | -0.020 | +0.061 | +0.340 | +0.265 | -0.053 |
| b | +0.794 | +1.197 | +1.844 | +3.133 | +5.373 |
| c32 | +0.063 | +0.059 | +0.059 | +0.046 | +0.016 |
| c16 | +0.080 | +0.038 | +0.034 | +0.039 | +0.016 |
| cw | +0.078 | +0.039 | +0.034 | +0.048 | +0.014 |
| e | +0.061 | +0.069 | +0.069 | +0.056 | +0.028 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.095 | c32 0.112 | 1.18x scalar faster | 1.12x scalar faster | 1.18x scalar faster | 1.87x scalar faster | 1.15x |
| 8 | a2 0.202 | c16 0.090 | 0.45x bitonic faster | 0.17x bitonic faster | 0.55x bitonic faster | 0.99x tie | 0.60x |
| 16 | a 0.528 | cw 0.087 | 0.16x bitonic faster | 0.16x bitonic faster | 0.21x bitonic faster | 0.48x bitonic faster | 0.23x |
| 32 | a 0.365 | c16 0.107 | 0.29x bitonic faster | 0.29x bitonic faster | 0.31x bitonic faster | 0.88x bitonic faster | 0.34x |
| 64 | a2 0.226 | cw 0.123 | 0.55x bitonic faster | 0.05x bitonic faster | 0.56x bitonic faster | 1.31x scalar faster | 0.61x |

Crossover K: vs best scalar **8**; vs (a) (StTop4 pattern) **8**; c32 vs best scalar **8**; sensitivity check, c32 floors equalized: none up to 64.

### synthetic L=32 pIn=1.0 iid

mean stream 32.0; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.174 [7%] | 0.172 [3%] | 0.235 [1%] | 0.277 [4%] | 0.280 [4%] |
| a | 0.106 [1%] | 0.527 [0%] | 0.532 [0%] | 0.385 [3%] | 2.660 [22%] |
| a2 | 0.101 [3%] | 0.220 [1%] | 0.533 [0%] | 0.545 [0%] | 0.238 [3%] |
| b | 0.918 [0%] | 1.417 [0%] | 2.320 [0%] | 3.862 [0%] | 6.232 [0%] |
| nullw | 0.050 [2%] | 0.051 [0%] | 0.053 [1%] | 0.067 [0%] | 0.109 [0%] |
| c32 | 0.104 [7%] | 0.101 [2%] | 0.111 [5%] | 0.131 [12%] | 0.131 [0%] |
| c16 | 0.112 [2%] | 0.066 [5%] | 0.079 [4%] | 0.124 [21%] | 0.127 [5%] |
| cw | 0.118 [4%] | 0.064 [3%] | 0.081 [6%] | 0.128 [12%] | 0.128 [2%] |
| e | 0.142 [3%] | 0.150 [3%] | 0.220 [9%] | 0.360 [9%] | 0.519 [3%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 5.57 | 5.52 | 7.52 | 8.88 | 8.95 |
| a | 3.39 | 16.87 | 17.02 | 12.33 | 85.11 |
| a2 | 3.23 | 7.05 | 17.05 | 17.43 | 7.62 |
| b | 29.36 | 45.35 | 74.23 | 123.57 | 199.43 |
| nullw | 1.59 | 1.62 | 1.69 | 2.16 | 3.48 |
| c32 | 3.34 | 3.23 | 3.57 | 4.18 | 4.20 |
| c16 | 3.58 | 2.11 | 2.53 | 3.97 | 4.07 |
| cw | 3.79 | 2.05 | 2.60 | 4.09 | 4.09 |
| e | 4.55 | 4.80 | 7.05 | 11.51 | 16.62 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.068 | +0.355 | +0.297 | +0.108 | +2.380 |
| a2 | -0.073 | +0.048 | +0.298 | +0.267 | -0.042 |
| b | +0.744 | +1.245 | +2.085 | +3.584 | +5.952 |
| c32 | +0.055 | +0.050 | +0.059 | +0.063 | +0.022 |
| c16 | +0.062 | +0.015 | +0.026 | +0.056 | +0.018 |
| cw | +0.069 | +0.013 | +0.028 | +0.060 | +0.019 |
| e | +0.093 | +0.099 | +0.168 | +0.292 | +0.410 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.101 | c32 0.104 | 1.03x tie | 0.99x tie | 1.03x tie | 2.27x scalar faster | 1.41x |
| 8 | a2 0.220 | cw 0.064 | 0.29x bitonic faster | 0.12x bitonic faster | 0.46x bitonic faster | 1.01x tie | 0.68x |
| 16 | a 0.532 | c16 0.079 | 0.15x bitonic faster | 0.15x bitonic faster | 0.21x bitonic faster | 0.55x bitonic faster | 0.41x |
| 32 | a 0.385 | c16 0.124 | 0.32x bitonic faster | 0.32x bitonic faster | 0.34x bitonic faster | 0.88x bitonic faster | 0.93x |
| 64 | a2 0.238 | c16 0.127 | 0.53x bitonic faster | 0.05x bitonic faster | 0.55x bitonic faster | 1.27x scalar faster | 2.18x |

Crossover K: vs best scalar **8**; vs (a) (StTop4 pattern) **8**; c32 vs best scalar **8**; sensitivity check, c32 floors equalized: none up to 64.

### synthetic L=128 pIn=0.05 iid

mean stream 128.0; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.387 [0%] | 0.390 [4%] | 0.347 [3%] | 0.434 [2%] | 0.462 [1%] |
| a | 0.166 [2%] | 0.654 [0%] | 0.655 [0%] | 0.325 [0%] | 2.072 [0%] |
| a2 | 0.160 [0%] | 0.314 [0%] | 0.661 [0%] | 0.634 [0%] | 0.158 [2%] |
| b | 0.817 [0%] | 1.088 [0%] | 1.578 [0%] | 2.549 [0%] | 4.573 [1%] |
| nullw | 0.033 [0%] | 0.033 [0%] | 0.036 [0%] | 0.039 [0%] | 0.048 [0%] |
| c32 | 0.082 [1%] | 0.084 [2%] | 0.084 [2%] | 0.085 [2%] | 0.100 [0%] |
| c16 | 0.075 [5%] | 0.104 [2%] | 0.111 [2%] | 0.132 [2%] | 0.177 [2%] |
| cw | 0.075 [2%] | 0.104 [1%] | 0.110 [2%] | 0.085 [1%] | 0.100 [1%] |
| e | 0.055 [3%] | 0.061 [1%] | 0.062 [3%] | 0.048 [0%] | 0.056 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 49.57 | 49.98 | 44.37 | 55.57 | 59.12 |
| a | 21.24 | 83.73 | 83.80 | 41.60 | 265.21 |
| a2 | 20.47 | 40.13 | 84.59 | 81.14 | 20.17 |
| b | 104.55 | 139.30 | 201.96 | 326.29 | 585.32 |
| nullw | 4.17 | 4.24 | 4.56 | 4.97 | 6.11 |
| c32 | 10.51 | 10.76 | 10.81 | 10.88 | 12.86 |
| c16 | 9.64 | 13.35 | 14.19 | 16.84 | 22.67 |
| cw | 9.57 | 13.35 | 14.03 | 10.89 | 12.81 |
| e | 7.06 | 7.79 | 7.88 | 6.09 | 7.17 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.221 | +0.264 | +0.308 | -0.109 | +1.610 |
| a2 | -0.227 | -0.077 | +0.314 | +0.200 | -0.304 |
| b | +0.430 | +0.698 | +1.231 | +2.115 | +4.111 |
| c32 | +0.050 | +0.051 | +0.049 | +0.046 | +0.053 |
| c16 | +0.043 | +0.071 | +0.075 | +0.093 | +0.129 |
| cw | +0.042 | +0.071 | +0.074 | +0.046 | +0.052 |
| e | +0.023 | +0.028 | +0.026 | +0.009 | +0.008 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.160 | cw 0.075 | 0.47x bitonic faster | 0.45x bitonic faster | 0.51x bitonic faster | 2.73x scalar faster | 0.34x |
| 8 | a2 0.314 | c32 0.084 | 0.27x bitonic faster | 0.13x bitonic faster | 0.27x bitonic faster | 1.41x scalar faster | 0.19x |
| 16 | a 0.655 | c32 0.084 | 0.13x bitonic faster | 0.13x bitonic faster | 0.13x bitonic faster | 0.60x bitonic faster | 0.09x |
| 32 | a 0.325 | c32 0.085 | 0.26x bitonic faster | 0.26x bitonic faster | 0.26x bitonic faster | 1.48x scalar faster | 0.15x |
| 64 | a2 0.158 | cw 0.100 | 0.64x bitonic faster | 0.05x bitonic faster | 0.64x bitonic faster | 3.27x scalar faster | 0.36x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **4**; sensitivity check, c32 floors equalized: none up to 64.

### synthetic L=128 pIn=0.25 iid

mean stream 128.0; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.321 [6%] | 0.275 [4%] | 0.379 [11%] | 0.299 [5%] | 0.423 [1%] |
| a | 0.165 [0%] | 0.658 [0%] | 0.665 [0%] | 0.402 [0%] | 2.265 [1%] |
| a2 | 0.154 [2%] | 0.308 [1%] | 0.663 [0%] | 0.637 [0%] | 0.191 [2%] |
| b | 0.903 [0%] | 1.331 [0%] | 2.106 [1%] | 3.496 [0%] | 6.300 [0%] |
| nullw | 0.033 [0%] | 0.033 [0%] | 0.036 [0%] | 0.039 [0%] | 0.048 [0%] |
| c32 | 0.096 [3%] | 0.100 [2%] | 0.109 [2%] | 0.109 [2%] | 0.126 [1%] |
| c16 | 0.098 [1%] | 0.113 [1%] | 0.094 [2%] | 0.110 [2%] | 0.140 [2%] |
| cw | 0.098 [2%] | 0.114 [1%] | 0.095 [1%] | 0.104 [1%] | 0.124 [1%] |
| e | 0.079 [1%] | 0.101 [0%] | 0.118 [1%] | 0.116 [2%] | 0.155 [1%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 41.11 | 35.19 | 48.49 | 38.27 | 54.18 |
| a | 21.18 | 84.17 | 85.11 | 51.40 | 289.94 |
| a2 | 19.76 | 39.46 | 84.90 | 81.58 | 24.45 |
| b | 115.59 | 170.41 | 269.63 | 447.55 | 806.38 |
| nullw | 4.17 | 4.24 | 4.57 | 4.97 | 6.10 |
| c32 | 12.31 | 12.85 | 13.89 | 13.91 | 16.09 |
| c16 | 12.48 | 14.44 | 11.99 | 14.08 | 17.97 |
| cw | 12.51 | 14.56 | 12.11 | 13.34 | 15.82 |
| e | 10.07 | 12.96 | 15.12 | 14.82 | 19.78 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.156 | +0.383 | +0.286 | +0.103 | +1.842 |
| a2 | -0.167 | +0.033 | +0.284 | +0.338 | -0.232 |
| b | +0.582 | +1.056 | +1.728 | +3.197 | +5.877 |
| c32 | +0.064 | +0.067 | +0.073 | +0.070 | +0.078 |
| c16 | +0.065 | +0.080 | +0.058 | +0.071 | +0.093 |
| cw | +0.065 | +0.081 | +0.059 | +0.065 | +0.076 |
| e | +0.046 | +0.068 | +0.082 | +0.077 | +0.107 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.154 | c32 0.096 | 0.62x bitonic faster | 0.58x bitonic faster | 0.62x bitonic faster | 2.49x scalar faster | 0.51x |
| 8 | a2 0.308 | c32 0.100 | 0.33x bitonic faster | 0.15x bitonic faster | 0.33x bitonic faster | 1.11x scalar faster | 0.33x |
| 16 | a2 0.663 | c16 0.094 | 0.14x bitonic faster | 0.14x bitonic faster | 0.16x bitonic faster | 0.68x bitonic faster | 0.18x |
| 32 | a 0.402 | cw 0.104 | 0.26x bitonic faster | 0.26x bitonic faster | 0.27x bitonic faster | 0.92x bitonic faster | 0.29x |
| 64 | a2 0.191 | cw 0.124 | 0.65x bitonic faster | 0.05x bitonic faster | 0.66x bitonic faster | 2.62x scalar faster | 0.81x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **4**; sensitivity check, c32 floors equalized: none up to 64.

### synthetic L=128 pIn=1.0 iid

mean stream 128.0; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.373 [1%] | 0.332 [4%] | 0.235 [2%] | 0.359 [5%] | 0.340 [8%] |
| a | 0.162 [1%] | 0.660 [0%] | 0.666 [0%] | 0.411 [0%] | 2.329 [0%] |
| a2 | 0.162 [1%] | 0.299 [3%] | 0.665 [0%] | 0.638 [0%] | 0.202 [1%] |
| b | 0.901 [0%] | 1.352 [0%] | 2.196 [0%] | 3.799 [0%] | 6.693 [0%] |
| nullw | 0.033 [0%] | 0.033 [0%] | 0.036 [0%] | 0.039 [0%] | 0.048 [0%] |
| c32 | 0.104 [2%] | 0.111 [1%] | 0.116 [0%] | 0.122 [1%] | 0.145 [0%] |
| c16 | 0.092 [2%] | 0.108 [1%] | 0.097 [1%] | 0.119 [2%] | 0.156 [2%] |
| cw | 0.094 [4%] | 0.108 [0%] | 0.101 [3%] | 0.119 [1%] | 0.148 [2%] |
| e | 0.083 [1%] | 0.117 [2%] | 0.164 [0%] | 0.247 [2%] | 0.470 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 47.78 | 42.45 | 30.10 | 45.93 | 43.53 |
| a | 20.78 | 84.52 | 85.23 | 52.66 | 298.14 |
| a2 | 20.69 | 38.30 | 85.09 | 81.64 | 25.88 |
| b | 115.35 | 173.08 | 281.03 | 486.21 | 856.64 |
| nullw | 4.17 | 4.24 | 4.54 | 4.97 | 6.10 |
| c32 | 13.35 | 14.22 | 14.80 | 15.67 | 18.61 |
| c16 | 11.81 | 13.86 | 12.45 | 15.19 | 20.03 |
| cw | 12.00 | 13.80 | 12.88 | 15.28 | 18.98 |
| e | 10.61 | 14.91 | 20.97 | 31.55 | 60.21 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.211 | +0.329 | +0.431 | +0.053 | +1.989 |
| a2 | -0.212 | -0.032 | +0.430 | +0.279 | -0.138 |
| b | +0.528 | +1.021 | +1.960 | +3.440 | +6.352 |
| c32 | +0.072 | +0.078 | +0.080 | +0.084 | +0.098 |
| c16 | +0.060 | +0.075 | +0.062 | +0.080 | +0.109 |
| cw | +0.061 | +0.075 | +0.065 | +0.081 | +0.101 |
| e | +0.050 | +0.083 | +0.128 | +0.208 | +0.423 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.162 | c16 0.092 | 0.57x bitonic faster | 0.57x bitonic faster | 0.65x bitonic faster | 2.75x scalar faster | 0.51x |
| 8 | a2 0.299 | cw 0.108 | 0.36x bitonic faster | 0.16x bitonic faster | 0.37x bitonic faster | 1.37x scalar faster | 0.39x |
| 16 | a2 0.665 | c16 0.097 | 0.15x bitonic faster | 0.15x bitonic faster | 0.17x bitonic faster | 0.47x bitonic faster | 0.25x |
| 32 | a 0.411 | c16 0.119 | 0.29x bitonic faster | 0.29x bitonic faster | 0.30x bitonic faster | 1.08x scalar faster | 0.60x |
| 64 | a2 0.202 | c32 0.145 | 0.72x bitonic faster | 0.06x bitonic faster | 0.72x bitonic faster | 2.17x scalar faster | 2.33x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **4**; sensitivity check, c32 floors equalized: none up to 64.

### synthetic L=128 pIn=1.0 desc

mean stream 128.0; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.263 [0%] | 0.403 [5%] | 0.359 [1%] | 0.313 [1%] | 0.387 [7%] |
| a | 0.146 [3%] | 0.657 [0%] | 0.663 [0%] | 0.436 [0%] | 2.546 [0%] |
| a2 | 0.154 [2%] | 0.305 [1%] | 0.664 [0%] | 0.638 [0%] | 0.207 [0%] |
| b | 0.940 [0%] | 1.177 [0%] | 1.925 [0%] | 3.448 [0%] | 6.514 [0%] |
| nullw | 0.033 [0%] | 0.034 [0%] | 0.036 [0%] | 0.039 [0%] | 0.047 [0%] |
| c32 | 0.122 [1%] | 0.125 [3%] | 0.122 [0%] | 0.124 [2%] | 0.145 [1%] |
| c16 | 0.069 [0%] | 0.076 [1%] | 0.102 [1%] | 0.123 [1%] | 0.161 [0%] |
| cw | 0.068 [3%] | 0.075 [0%] | 0.102 [0%] | 0.120 [0%] | 0.147 [1%] |
| e | 0.091 [0%] | 0.125 [1%] | 0.210 [1%] | 0.367 [1%] | 0.550 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 33.61 | 51.64 | 45.94 | 40.07 | 49.57 |
| a | 18.64 | 84.10 | 84.81 | 55.80 | 325.94 |
| a2 | 19.68 | 39.07 | 84.96 | 81.69 | 26.47 |
| b | 120.33 | 150.72 | 246.38 | 441.38 | 833.74 |
| nullw | 4.18 | 4.29 | 4.57 | 4.99 | 6.07 |
| c32 | 15.66 | 15.94 | 15.66 | 15.88 | 18.60 |
| c16 | 8.79 | 9.70 | 13.07 | 15.71 | 20.58 |
| cw | 8.65 | 9.57 | 13.06 | 15.42 | 18.84 |
| e | 11.66 | 16.05 | 26.85 | 46.94 | 70.36 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.117 | +0.254 | +0.304 | +0.123 | +2.159 |
| a2 | -0.109 | -0.098 | +0.305 | +0.325 | -0.181 |
| b | +0.678 | +0.774 | +1.566 | +3.135 | +6.126 |
| c32 | +0.090 | +0.091 | +0.087 | +0.085 | +0.098 |
| c16 | +0.036 | +0.042 | +0.066 | +0.084 | +0.113 |
| cw | +0.035 | +0.041 | +0.066 | +0.081 | +0.100 |
| e | +0.058 | +0.092 | +0.174 | +0.328 | +0.502 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a 0.146 | cw 0.068 | 0.46x bitonic faster | 0.46x bitonic faster | 0.84x bitonic faster | 2.42x scalar faster | 0.63x |
| 8 | a2 0.305 | cw 0.075 | 0.24x bitonic faster | 0.11x bitonic faster | 0.41x bitonic faster | 1.62x scalar faster | 0.41x |
| 16 | a 0.663 | cw 0.102 | 0.15x bitonic faster | 0.15x bitonic faster | 0.18x bitonic faster | 0.67x bitonic faster | 0.32x |
| 32 | a 0.436 | cw 0.120 | 0.28x bitonic faster | 0.28x bitonic faster | 0.28x bitonic faster | 0.91x bitonic faster | 0.84x |
| 64 | a2 0.207 | c32 0.145 | 0.70x bitonic faster | 0.06x bitonic faster | 0.70x bitonic faster | 2.35x scalar faster | 2.66x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **4**; sensitivity check, c32 floors equalized: none up to 64.

### synthetic L=512 pIn=0.05 iid

mean stream 512.0; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.275 [2%] | 0.243 [3%] | 0.291 [6%] | 0.312 [2%] | 0.239 [3%] |
| a | 0.144 [8%] | 0.767 [0%] | 0.829 [1%] | 0.356 [0%] | 3.520 [1%] |
| a2 | 0.152 [1%] | 0.273 [2%] | 0.798 [1%] | 0.785 [3%] | 0.160 [1%] |
| b | 0.778 [0%] | 1.015 [0%] | 1.463 [0%] | 2.472 [0%] | 4.491 [0%] |
| nullw | 0.032 [0%] | 0.032 [0%] | 0.033 [0%] | 0.034 [0%] | 0.037 [0%] |
| c32 | 0.062 [1%] | 0.074 [0%] | 0.087 [2%] | 0.087 [1%] | 0.099 [0%] |
| c16 | 0.072 [0%] | 0.094 [1%] | 0.115 [0%] | 0.139 [2%] | 0.179 [1%] |
| cw | 0.073 [1%] | 0.096 [1%] | 0.116 [1%] | 0.088 [1%] | 0.102 [1%] |
| e | 0.068 [0%] | 0.065 [0%] | 0.067 [1%] | 0.044 [0%] | 0.052 [2%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 141.02 | 124.24 | 148.85 | 159.85 | 122.14 |
| a | 73.74 | 392.67 | 424.23 | 182.40 | 1802.11 |
| a2 | 78.05 | 140.00 | 408.66 | 401.99 | 81.82 |
| b | 398.48 | 519.89 | 749.23 | 1265.63 | 2299.54 |
| nullw | 16.17 | 16.33 | 16.78 | 17.65 | 18.87 |
| c32 | 31.67 | 38.00 | 44.79 | 44.80 | 50.56 |
| c16 | 37.02 | 48.09 | 59.12 | 71.19 | 91.89 |
| cw | 37.54 | 49.28 | 59.26 | 44.94 | 52.01 |
| e | 35.01 | 33.53 | 34.39 | 22.71 | 26.55 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.131 | +0.524 | +0.538 | +0.044 | +3.281 |
| a2 | -0.123 | +0.031 | +0.507 | +0.473 | -0.079 |
| b | +0.503 | +0.773 | +1.173 | +2.160 | +4.253 |
| c32 | +0.030 | +0.042 | +0.055 | +0.053 | +0.062 |
| c16 | +0.041 | +0.062 | +0.083 | +0.105 | +0.143 |
| cw | +0.042 | +0.064 | +0.083 | +0.053 | +0.065 |
| e | +0.037 | +0.034 | +0.034 | +0.010 | +0.015 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a 0.144 | c32 0.062 | 0.43x bitonic faster | 0.43x bitonic faster | 0.43x bitonic faster | 2.12x scalar faster | 0.47x |
| 8 | a2 0.273 | c32 0.074 | 0.27x bitonic faster | 0.10x bitonic faster | 0.27x bitonic faster | 1.04x tie | 0.24x |
| 16 | a2 0.798 | c32 0.087 | 0.11x bitonic faster | 0.11x bitonic faster | 0.11x bitonic faster | 0.43x bitonic faster | 0.08x |
| 32 | a 0.356 | c32 0.087 | 0.25x bitonic faster | 0.25x bitonic faster | 0.25x bitonic faster | 1.03x tie | 0.12x |
| 64 | a2 0.160 | c32 0.099 | 0.62x bitonic faster | 0.03x bitonic faster | 0.62x bitonic faster | 1.88x scalar faster | 0.32x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **4**; sensitivity check, c32 floors equalized: none up to 64.

### synthetic L=512 pIn=0.25 iid

mean stream 512.0; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.284 [7%] | 0.183 [4%] | 0.243 [2%] | 0.278 [1%] | 0.295 [7%] |
| a | 0.148 [2%] | 0.759 [1%] | 0.815 [1%] | 0.427 [1%] | 4.330 [1%] |
| a2 | 0.144 [1%] | 0.273 [1%] | 0.800 [1%] | 0.786 [1%] | 0.185 [0%] |
| b | 0.809 [1%] | 1.102 [0%] | 1.732 [0%] | 3.015 [0%] | 5.780 [0%] |
| nullw | 0.032 [0%] | 0.032 [0%] | 0.033 [0%] | 0.034 [0%] | 0.037 [0%] |
| c32 | 0.066 [2%] | 0.082 [1%] | 0.101 [1%] | 0.105 [0%] | 0.138 [0%] |
| c16 | 0.079 [1%] | 0.098 [2%] | 0.112 [3%] | 0.138 [1%] | 0.169 [3%] |
| cw | 0.079 [0%] | 0.099 [0%] | 0.113 [0%] | 0.109 [1%] | 0.138 [1%] |
| e | 0.074 [0%] | 0.076 [1%] | 0.084 [1%] | 0.083 [0%] | 0.143 [3%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 145.24 | 93.89 | 124.63 | 142.24 | 150.92 |
| a | 75.52 | 388.66 | 417.53 | 218.60 | 2216.89 |
| a2 | 73.66 | 139.67 | 409.51 | 402.60 | 94.87 |
| b | 414.21 | 564.25 | 886.70 | 1543.81 | 2959.60 |
| nullw | 16.18 | 16.33 | 16.81 | 17.66 | 18.86 |
| c32 | 33.96 | 42.21 | 51.76 | 53.52 | 70.79 |
| c16 | 40.22 | 50.28 | 57.57 | 70.78 | 86.67 |
| cw | 40.19 | 50.48 | 57.72 | 55.85 | 70.54 |
| e | 37.95 | 38.70 | 43.01 | 42.42 | 73.17 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.136 | +0.576 | +0.572 | +0.149 | +4.035 |
| a2 | -0.140 | +0.089 | +0.556 | +0.509 | -0.109 |
| b | +0.525 | +0.919 | +1.488 | +2.737 | +5.486 |
| c32 | +0.035 | +0.051 | +0.068 | +0.070 | +0.101 |
| c16 | +0.047 | +0.066 | +0.080 | +0.104 | +0.132 |
| cw | +0.047 | +0.067 | +0.080 | +0.075 | +0.101 |
| e | +0.043 | +0.044 | +0.051 | +0.048 | +0.106 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.144 | c32 0.066 | 0.46x bitonic faster | 0.45x bitonic faster | 0.46x bitonic faster | 2.21x scalar faster | 0.52x |
| 8 | a2 0.273 | c32 0.082 | 0.30x bitonic faster | 0.11x bitonic faster | 0.30x bitonic faster | 0.86x bitonic faster | 0.28x |
| 16 | a2 0.800 | c32 0.101 | 0.13x bitonic faster | 0.12x bitonic faster | 0.13x bitonic faster | 0.39x bitonic faster | 0.11x |
| 32 | a 0.427 | c32 0.105 | 0.24x bitonic faster | 0.24x bitonic faster | 0.24x bitonic faster | 0.81x bitonic faster | 0.19x |
| 64 | a2 0.185 | cw 0.138 | 0.74x bitonic faster | 0.03x bitonic faster | 0.75x bitonic faster | 2.14x scalar faster | 0.77x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **4**; sensitivity check, c32 floors equalized: none up to 64.

### synthetic L=512 pIn=1.0 iid

mean stream 512.0; 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.250 [7%] | 0.281 [4%] | 0.275 [3%] | 0.208 [19%] | 0.249 [4%] |
| a | 0.157 [1%] | 0.771 [0%] | 0.821 [0%] | 0.412 [0%] | 4.407 [0%] |
| a2 | 0.139 [2%] | 0.271 [1%] | 0.801 [1%] | 0.778 [0%] | 0.195 [1%] |
| b | 0.811 [1%] | 1.111 [0%] | 1.771 [0%] | 3.106 [0%] | 5.882 [0%] |
| nullw | 0.032 [0%] | 0.032 [0%] | 0.033 [0%] | 0.035 [0%] | 0.037 [0%] |
| c32 | 0.066 [1%] | 0.068 [3%] | 0.096 [17%] | 0.110 [2%] | 0.139 [0%] |
| c16 | 0.080 [1%] | 0.086 [3%] | 0.113 [2%] | 0.137 [2%] | 0.166 [0%] |
| cw | 0.081 [0%] | 0.089 [2%] | 0.112 [0%] | 0.108 [0%] | 0.135 [1%] |
| e | 0.074 [0%] | 0.076 [0%] | 0.095 [2%] | 0.119 [2%] | 0.235 [1%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 128.20 | 143.80 | 140.80 | 106.32 | 127.39 |
| a | 80.61 | 394.79 | 420.57 | 210.84 | 2256.29 |
| a2 | 70.98 | 138.98 | 409.87 | 398.23 | 100.00 |
| b | 415.26 | 568.95 | 906.57 | 1590.07 | 3011.70 |
| nullw | 16.24 | 16.35 | 16.82 | 17.71 | 18.97 |
| c32 | 33.73 | 34.66 | 49.06 | 56.27 | 71.31 |
| c16 | 41.22 | 43.86 | 58.06 | 70.39 | 84.88 |
| cw | 41.31 | 45.51 | 57.53 | 55.46 | 68.90 |
| e | 37.91 | 38.79 | 48.76 | 61.03 | 120.11 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.093 | +0.490 | +0.546 | +0.204 | +4.158 |
| a2 | -0.112 | -0.009 | +0.526 | +0.570 | -0.054 |
| b | +0.561 | +0.830 | +1.496 | +2.898 | +5.633 |
| c32 | +0.034 | +0.036 | +0.063 | +0.075 | +0.102 |
| c16 | +0.049 | +0.054 | +0.081 | +0.103 | +0.129 |
| cw | +0.049 | +0.057 | +0.080 | +0.074 | +0.098 |
| e | +0.042 | +0.044 | +0.062 | +0.085 | +0.198 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.139 | c32 0.066 | 0.48x bitonic faster | 0.42x bitonic faster | 0.48x bitonic faster | 2.05x scalar faster | 0.53x |
| 8 | a2 0.271 | c32 0.068 | 0.25x bitonic faster | 0.09x bitonic faster | 0.25x bitonic faster | 1.17x scalar faster | 0.28x |
| 16 | a2 0.801 | c32 0.096 | 0.12x bitonic faster | 0.12x bitonic faster | 0.12x bitonic faster | 0.42x bitonic faster | 0.12x |
| 32 | a 0.412 | cw 0.108 | 0.26x bitonic faster | 0.26x bitonic faster | 0.27x bitonic faster | 0.69x bitonic faster | 0.29x |
| 64 | a2 0.195 | cw 0.135 | 0.69x bitonic faster | 0.03x bitonic faster | 0.71x bitonic faster | 1.80x scalar faster | 1.20x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **4**; sensitivity check, c32 floors equalized: none up to 64.

