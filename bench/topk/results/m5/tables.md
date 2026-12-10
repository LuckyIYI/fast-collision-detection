Verdicts at K = 4/8/16/32/64, best bitonic (c32/c16/cw) vs best scalar (a/a2/b): B = bitonic faster, S = scalar faster, = = tie. The last two columns are a sensitivity check: c32 moved from the 32-lane team floor (nullw) onto the one-thread floor (null), to remove the memory-mapping gap (see analyze_topk.py).

| workload | mean stream | verdicts vs best scalar | crossover vs best scalar | crossover vs (a) | c32 vs best scalar | c32 verdicts, floors equalized | c32 crossover, floors equalized |
|---|---:|---|---|---|---|---|---|
| st-knn VT | 21.5 | `B = S = B` | 64 | 16 | 64 | `S S S S =` | none up to 64 |
| st-knn EE | 12.6 | `B = S B B` | 32 | 16 | 64 | `S S S S S` | none up to 64 |
| meshlet Top-M | 138.8 | `B B B B B` | 4 | 4 | 32 | `S S S = B` | 64 |
| synthetic L=32 pIn=0.05 iid | 32.0 | `= B B B B` | 8 | 4 | 32 | `S S S S B` | 64 |
| synthetic L=32 pIn=0.25 iid | 32.0 | `= = S = B` | 64 | 16 | 64 | `S S S S B` | 64 |
| synthetic L=32 pIn=1.0 iid | 32.0 | `= = S = B` | 64 | 16 | 64 | `S S S S B` | 64 |
| synthetic L=128 pIn=0.05 iid | 128.0 | `= = S S B` | 64 | 16 | 64 | `S S S S B` | 64 |
| synthetic L=128 pIn=0.25 iid | 128.0 | `= = S S B` | 64 | 16 | 64 | `S S S S B` | 64 |
| synthetic L=128 pIn=1.0 iid | 128.0 | `= = S S B` | 64 | 16 | 64 | `S S S S B` | 64 |
| synthetic L=128 pIn=1.0 desc | 128.0 | `= = S S B` | 64 | 16 | 64 | `S S S S B` | 64 |
| synthetic L=512 pIn=0.05 iid | 512.0 | `B = S S B` | 64 | 16 | 64 | `S S S S B` | 64 |
| synthetic L=512 pIn=0.25 iid | 512.0 | `B = S S B` | 64 | 16 | 64 | `S S S S B` | 64 |
| synthetic L=512 pIn=1.0 iid | 512.0 | `B = S S B` | 64 | 16 | 64 | `S S S S B` | 64 |

### st-knn VT

286760 queries, 6162392 candidates (mean stream 21.5); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.092 [2%] | 0.108 [0%] | 0.139 [0%] | 0.206 [3%] | 0.379 [0%] |
| a | 0.090 [5%] | 0.100 [8%] | 0.273 [0%] | 1.199 [2%] | 22.869 [0%] |
| a2 | 0.090 [3%] | 0.101 [6%] | 0.129 [5%] | 0.205 [6%] | 0.464 [2%] |
| b | 0.089 [2%] | 0.103 [6%] | 0.276 [0%] | 1.257 [0%] | 1.725 [0%] |
| nullw | 0.080 [5%] | 0.090 [4%] | 0.110 [6%] | 0.156 [8%] | 0.254 [4%] |
| c32 | 0.223 [0%] | 0.242 [0%] | 0.250 [0%] | 0.255 [0%] | 0.329 [1%] |
| c16 | 0.084 [9%] | 0.102 [1%] | 0.162 [0%] | 0.212 [1%] | 0.313 [3%] |
| cw | 0.082 [7%] | 0.101 [2%] | 0.163 [1%] | 0.255 [0%] | 0.330 [0%] |
| e | 0.084 [4%] | 0.190 [0%] | 0.389 [0%] | 0.501 [0%] | 0.625 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 1.98 | 2.31 | 2.99 | 4.43 | 8.15 |
| a | 1.93 | 2.14 | 5.87 | 25.77 | 491.44 |
| a2 | 1.93 | 2.17 | 2.77 | 4.41 | 9.97 |
| b | 1.91 | 2.21 | 5.92 | 27.01 | 37.06 |
| nullw | 1.71 | 1.94 | 2.35 | 3.34 | 5.45 |
| c32 | 4.78 | 5.20 | 5.37 | 5.48 | 7.07 |
| c16 | 1.80 | 2.18 | 3.49 | 4.56 | 6.72 |
| cw | 1.76 | 2.18 | 3.49 | 5.48 | 7.08 |
| e | 1.80 | 4.08 | 8.36 | 10.77 | 13.42 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.002 | -0.008 | +0.134 | +0.993 | +22.489 |
| a2 | -0.002 | -0.006 | -0.010 | -0.001 | +0.085 |
| b | -0.003 | -0.005 | +0.137 | +1.051 | +1.345 |
| c32 | +0.143 | +0.152 | +0.140 | +0.099 | +0.075 |
| c16 | +0.004 | +0.012 | +0.053 | +0.056 | +0.059 |
| cw | +0.002 | +0.011 | +0.053 | +0.099 | +0.076 |
| e | +0.004 | +0.100 | +0.279 | +0.346 | +0.371 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | b 0.089 | cw 0.082 | 0.92x bitonic faster | 0.91x bitonic faster | 2.50x scalar faster | 2.64x scalar faster | 0.94x |
| 8 | a 0.100 | cw 0.101 | 1.02x tie | 1.02x tie | 2.43x scalar faster | 2.60x scalar faster | 1.90x |
| 16 | a2 0.129 | c16 0.162 | 1.26x scalar faster | 0.60x bitonic faster | 1.94x scalar faster | 2.17x scalar faster | 3.02x |
| 32 | a2 0.205 | c16 0.212 | 1.03x tie | 0.18x bitonic faster | 1.24x scalar faster | 1.49x scalar faster | 2.44x |
| 64 | a2 0.464 | c16 0.313 | 0.67x bitonic faster | 0.01x bitonic faster | 0.71x bitonic faster | 0.98x tie | 1.35x |

Crossover K: vs best scalar **64**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: none up to 64.

### st-knn EE

745895 queries, 9430296 candidates (mean stream 12.6); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.099 [7%] | 0.129 [2%] | 0.195 [1%] | 0.350 [1%] | 0.703 [0%] |
| a | 0.098 [5%] | 0.126 [7%] | 0.303 [0%] | 1.333 [0%] | 26.184 [0%] |
| a2 | 0.099 [10%] | 0.124 [6%] | 0.181 [6%] | 0.319 [9%] | 0.675 [5%] |
| b | 0.099 [8%] | 0.124 [6%] | 0.309 [0%] | 1.423 [1%] | 1.956 [0%] |
| nullw | 0.103 [6%] | 0.113 [3%] | 0.145 [5%] | 0.227 [7%] | 0.410 [4%] |
| c32 | 0.368 [0%] | 0.369 [0%] | 0.370 [0%] | 0.375 [0%] | 0.482 [1%] |
| c16 | 0.090 [3%] | 0.122 [1%] | 0.204 [0%] | 0.269 [2%] | 0.425 [5%] |
| cw | 0.089 [4%] | 0.121 [1%] | 0.204 [0%] | 0.375 [0%] | 0.482 [0%] |
| e | 0.097 [2%] | 0.271 [0%] | 0.523 [0%] | 0.656 [0%] | 0.821 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 1.25 | 1.63 | 2.46 | 4.42 | 8.88 |
| a | 1.24 | 1.59 | 3.82 | 16.85 | 331.05 |
| a2 | 1.25 | 1.56 | 2.29 | 4.03 | 8.53 |
| b | 1.25 | 1.57 | 3.91 | 17.99 | 24.72 |
| nullw | 1.31 | 1.43 | 1.83 | 2.88 | 5.18 |
| c32 | 4.65 | 4.67 | 4.68 | 4.74 | 6.10 |
| c16 | 1.14 | 1.54 | 2.58 | 3.40 | 5.37 |
| cw | 1.13 | 1.53 | 2.58 | 4.74 | 6.10 |
| e | 1.23 | 3.42 | 6.61 | 8.30 | 10.38 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.001 | -0.003 | +0.108 | +0.983 | +25.482 |
| a2 | -0.000 | -0.005 | -0.014 | -0.031 | -0.028 |
| b | -0.000 | -0.005 | +0.115 | +1.073 | +1.253 |
| c32 | +0.264 | +0.256 | +0.225 | +0.147 | +0.072 |
| c16 | -0.014 | +0.009 | +0.060 | +0.042 | +0.015 |
| cw | -0.014 | +0.008 | +0.059 | +0.147 | +0.073 |
| e | -0.006 | +0.157 | +0.378 | +0.429 | +0.411 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a 0.098 | cw 0.089 | 0.90x bitonic faster | 0.90x bitonic faster | 3.74x scalar faster | 3.69x scalar faster | 0.99x |
| 8 | a2 0.124 | cw 0.121 | 0.98x tie | 0.96x tie | 2.98x scalar faster | 3.11x scalar faster | 2.19x |
| 16 | a2 0.181 | cw 0.204 | 1.13x scalar faster | 0.67x bitonic faster | 2.04x scalar faster | 2.32x scalar faster | 2.89x |
| 32 | a2 0.319 | c16 0.269 | 0.84x bitonic faster | 0.20x bitonic faster | 1.18x scalar faster | 1.56x scalar faster | 2.06x |
| 64 | a2 0.675 | c16 0.425 | 0.63x bitonic faster | 0.02x bitonic faster | 0.71x bitonic faster | 1.15x scalar faster | 1.22x |

Crossover K: vs best scalar **32**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: none up to 64.

### meshlet Top-M

66326 queries, 9208446 candidates (mean stream 138.8); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.093 [1%] | 0.095 [4%] | 0.101 [1%] | 0.110 [2%] | 0.133 [4%] |
| a | 0.094 [5%] | 0.091 [3%] | 0.235 [1%] | 1.092 [1%] | 16.471 [0%] |
| a2 | 0.091 [2%] | 0.091 [3%] | 0.097 [4%] | 0.145 [0%] | 0.420 [0%] |
| b | 0.092 [4%] | 0.091 [2%] | 0.241 [0%] | 1.152 [0%] | 1.309 [0%] |
| nullw | 0.071 [6%] | 0.072 [6%] | 0.076 [4%] | 0.084 [4%] | 0.101 [5%] |
| c32 | 0.078 [1%] | 0.097 [0%] | 0.121 [0%] | 0.125 [0%] | 0.159 [1%] |
| c16 | 0.085 [4%] | 0.085 [6%] | 0.092 [2%] | 0.117 [1%] | 0.163 [0%] |
| cw | 0.084 [3%] | 0.085 [9%] | 0.091 [3%] | 0.125 [0%] | 0.159 [0%] |
| e | 0.084 [3%] | 0.087 [3%] | 0.123 [0%] | 0.119 [0%] | 0.147 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 12.90 | 13.22 | 13.97 | 15.25 | 18.46 |
| a | 13.03 | 12.64 | 32.68 | 151.68 | 2286.81 |
| a2 | 12.66 | 12.68 | 13.48 | 20.19 | 58.37 |
| b | 12.71 | 12.70 | 33.41 | 159.88 | 181.77 |
| nullw | 9.91 | 10.03 | 10.57 | 11.64 | 14.01 |
| c32 | 10.89 | 13.50 | 16.79 | 17.42 | 22.12 |
| c16 | 11.85 | 11.76 | 12.83 | 16.19 | 22.60 |
| cw | 11.69 | 11.75 | 12.66 | 17.40 | 22.12 |
| e | 11.62 | 12.05 | 17.12 | 16.58 | 20.47 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | +0.001 | -0.004 | +0.135 | +0.983 | +16.338 |
| a2 | -0.002 | -0.004 | -0.004 | +0.036 | +0.287 |
| b | -0.001 | -0.004 | +0.140 | +1.042 | +1.176 |
| c32 | +0.007 | +0.025 | +0.045 | +0.042 | +0.058 |
| c16 | +0.014 | +0.012 | +0.016 | +0.033 | +0.062 |
| cw | +0.013 | +0.012 | +0.015 | +0.041 | +0.058 |
| e | +0.012 | +0.015 | +0.047 | +0.036 | +0.047 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.091 | c32 0.078 | 0.86x bitonic faster | 0.84x bitonic faster | 0.86x bitonic faster | 1.10x scalar faster | 0.92x |
| 8 | a 0.091 | cw 0.085 | 0.93x bitonic faster | 0.93x bitonic faster | 1.07x scalar faster | 1.32x scalar faster | 0.95x |
| 16 | a2 0.097 | cw 0.091 | 0.94x bitonic faster | 0.39x bitonic faster | 1.25x scalar faster | 1.50x scalar faster | 1.27x |
| 32 | a2 0.145 | c16 0.117 | 0.80x bitonic faster | 0.11x bitonic faster | 0.86x bitonic faster | 1.04x tie | 0.82x |
| 64 | a2 0.420 | cw 0.159 | 0.38x bitonic faster | 0.01x bitonic faster | 0.38x bitonic faster | 0.46x bitonic faster | 0.35x |

Crossover K: vs best scalar **4**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **32**; sensitivity check, c32 floors equalized: 64.

### synthetic L=32 pIn=0.05 iid

262144 queries, 8388608 candidates (mean stream 32.0); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.084 [1%] | 0.094 [5%] | 0.116 [5%] | 0.159 [4%] | 0.248 [5%] |
| a | 0.086 [6%] | 0.095 [1%] | 0.216 [0%] | 0.878 [0%] | 7.134 [0%] |
| a2 | 0.084 [3%] | 0.092 [2%] | 0.111 [3%] | 0.150 [5%] | 0.300 [0%] |
| b | 0.085 [1%] | 0.092 [3%] | 0.225 [0%] | 0.980 [3%] | 1.044 [0%] |
| nullw | 0.071 [4%] | 0.080 [2%] | 0.098 [1%] | 0.128 [1%] | 0.190 [3%] |
| c32 | 0.129 [4%] | 0.130 [0%] | 0.130 [1%] | 0.136 [1%] | 0.185 [1%] |
| c16 | 0.082 [0%] | 0.087 [6%] | 0.104 [4%] | 0.133 [1%] | 0.194 [4%] |
| cw | 0.085 [1%] | 0.088 [1%] | 0.105 [2%] | 0.137 [2%] | 0.189 [3%] |
| e | 0.081 [2%] | 0.088 [2%] | 0.103 [0%] | 0.128 [1%] | 0.190 [2%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 2.70 | 3.02 | 3.72 | 5.08 | 7.94 |
| a | 2.77 | 3.03 | 6.91 | 28.08 | 228.29 |
| a2 | 2.70 | 2.95 | 3.56 | 4.80 | 9.59 |
| b | 2.71 | 2.94 | 7.20 | 31.35 | 33.40 |
| nullw | 2.28 | 2.55 | 3.13 | 4.08 | 6.09 |
| c32 | 4.14 | 4.15 | 4.16 | 4.36 | 5.93 |
| c16 | 2.61 | 2.79 | 3.32 | 4.26 | 6.22 |
| cw | 2.71 | 2.81 | 3.37 | 4.37 | 6.05 |
| e | 2.60 | 2.82 | 3.31 | 4.09 | 6.07 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | +0.002 | +0.000 | +0.099 | +0.719 | +6.886 |
| a2 | -0.000 | -0.002 | -0.005 | -0.009 | +0.052 |
| b | +0.000 | -0.002 | +0.109 | +0.821 | +0.796 |
| c32 | +0.058 | +0.050 | +0.032 | +0.009 | -0.005 |
| c16 | +0.011 | +0.007 | +0.006 | +0.005 | +0.004 |
| cw | +0.014 | +0.008 | +0.007 | +0.009 | -0.001 |
| e | +0.010 | +0.008 | +0.005 | +0.000 | -0.001 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.084 | c16 0.082 | 0.97x tie | 0.94x bitonic faster | 1.53x scalar faster | 1.69x scalar faster | 0.96x |
| 8 | b 0.092 | c16 0.087 | 0.95x bitonic faster | 0.92x bitonic faster | 1.41x scalar faster | 1.57x scalar faster | 0.96x |
| 16 | a2 0.111 | c16 0.104 | 0.93x bitonic faster | 0.48x bitonic faster | 1.17x scalar faster | 1.34x scalar faster | 0.93x |
| 32 | a2 0.150 | c16 0.133 | 0.89x bitonic faster | 0.15x bitonic faster | 0.91x bitonic faster | 1.11x scalar faster | 0.85x |
| 64 | a2 0.300 | c32 0.185 | 0.62x bitonic faster | 0.03x bitonic faster | 0.62x bitonic faster | 0.81x bitonic faster | 0.63x |

Crossover K: vs best scalar **8**; vs (a) (StTop4 pattern) **4**; c32 vs best scalar **32**; sensitivity check, c32 floors equalized: 64.

### synthetic L=32 pIn=0.25 iid

262144 queries, 8388608 candidates (mean stream 32.0); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.087 [4%] | 0.097 [2%] | 0.116 [6%] | 0.162 [5%] | 0.249 [6%] |
| a | 0.087 [3%] | 0.093 [4%] | 0.264 [0%] | 1.086 [0%] | 21.548 [1%] |
| a2 | 0.088 [2%] | 0.095 [7%] | 0.114 [7%] | 0.155 [2%] | 0.364 [6%] |
| b | 0.084 [5%] | 0.094 [7%] | 0.278 [0%] | 1.182 [0%] | 1.714 [2%] |
| nullw | 0.073 [4%] | 0.081 [6%] | 0.099 [6%] | 0.129 [5%] | 0.189 [2%] |
| c32 | 0.155 [0%] | 0.155 [0%] | 0.156 [0%] | 0.157 [3%] | 0.209 [2%] |
| c16 | 0.083 [6%] | 0.089 [3%] | 0.121 [0%] | 0.156 [0%] | 0.220 [1%] |
| cw | 0.084 [14%] | 0.091 [11%] | 0.121 [0%] | 0.158 [1%] | 0.214 [5%] |
| e | 0.084 [3%] | 0.126 [0%] | 0.190 [0%] | 0.214 [0%] | 0.265 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 2.79 | 3.09 | 3.72 | 5.19 | 7.98 |
| a | 2.77 | 2.99 | 8.46 | 34.76 | 689.54 |
| a2 | 2.80 | 3.03 | 3.64 | 4.96 | 11.65 |
| b | 2.68 | 3.02 | 8.90 | 37.83 | 54.84 |
| nullw | 2.35 | 2.58 | 3.16 | 4.13 | 6.05 |
| c32 | 4.95 | 4.97 | 4.98 | 5.01 | 6.69 |
| c16 | 2.66 | 2.84 | 3.88 | 4.99 | 7.05 |
| cw | 2.70 | 2.92 | 3.88 | 5.04 | 6.86 |
| e | 2.70 | 4.03 | 6.08 | 6.86 | 8.49 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.001 | -0.003 | +0.148 | +0.924 | +21.299 |
| a2 | +0.000 | -0.002 | -0.002 | -0.007 | +0.114 |
| b | -0.003 | -0.002 | +0.162 | +1.020 | +1.464 |
| c32 | +0.081 | +0.075 | +0.057 | +0.028 | +0.020 |
| c16 | +0.010 | +0.008 | +0.023 | +0.027 | +0.031 |
| cw | +0.011 | +0.011 | +0.023 | +0.028 | +0.026 |
| e | +0.011 | +0.045 | +0.091 | +0.085 | +0.076 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | b 0.084 | c16 0.083 | 0.99x tie | 0.96x tie | 1.85x scalar faster | 2.01x scalar faster | 1.00x |
| 8 | a 0.093 | c16 0.089 | 0.95x tie | 0.95x tie | 1.66x scalar faster | 1.83x scalar faster | 1.35x |
| 16 | a2 0.114 | cw 0.121 | 1.07x scalar faster | 0.46x bitonic faster | 1.37x scalar faster | 1.52x scalar faster | 1.67x |
| 32 | a2 0.155 | c16 0.156 | 1.01x tie | 0.14x bitonic faster | 1.01x tie | 1.22x scalar faster | 1.38x |
| 64 | a2 0.364 | c32 0.209 | 0.57x bitonic faster | 0.01x bitonic faster | 0.57x bitonic faster | 0.74x bitonic faster | 0.73x |

Crossover K: vs best scalar **64**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: 64.

### synthetic L=32 pIn=1.0 iid

262144 queries, 8388608 candidates (mean stream 32.0); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.088 [5%] | 0.097 [7%] | 0.119 [4%] | 0.159 [3%] | 0.252 [4%] |
| a | 0.086 [7%] | 0.093 [5%] | 0.266 [0%] | 1.084 [0%] | 21.323 [0%] |
| a2 | 0.089 [0%] | 0.097 [8%] | 0.114 [6%] | 0.151 [0%] | 0.364 [0%] |
| b | 0.086 [6%] | 0.096 [1%] | 0.282 [0%] | 1.182 [1%] | 1.741 [2%] |
| nullw | 0.071 [8%] | 0.083 [4%] | 0.095 [4%] | 0.129 [0%] | 0.194 [2%] |
| c32 | 0.155 [0%] | 0.156 [0%] | 0.155 [0%] | 0.157 [0%] | 0.203 [0%] |
| c16 | 0.084 [1%] | 0.089 [1%] | 0.121 [0%] | 0.156 [1%] | 0.221 [0%] |
| cw | 0.086 [2%] | 0.090 [7%] | 0.121 [0%] | 0.157 [1%] | 0.207 [5%] |
| e | 0.107 [4%] | 0.238 [0%] | 0.580 [0%] | 0.817 [0%] | 1.011 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 2.82 | 3.09 | 3.81 | 5.07 | 8.08 |
| a | 2.74 | 2.98 | 8.53 | 34.69 | 682.33 |
| a2 | 2.85 | 3.11 | 3.65 | 4.83 | 11.64 |
| b | 2.75 | 3.08 | 9.01 | 37.82 | 55.72 |
| nullw | 2.29 | 2.65 | 3.04 | 4.13 | 6.20 |
| c32 | 4.95 | 4.98 | 4.97 | 5.03 | 6.50 |
| c16 | 2.69 | 2.85 | 3.89 | 5.00 | 7.07 |
| cw | 2.75 | 2.87 | 3.88 | 5.03 | 6.63 |
| e | 3.43 | 7.61 | 18.57 | 26.14 | 32.35 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.002 | -0.003 | +0.147 | +0.926 | +21.070 |
| a2 | +0.001 | +0.001 | -0.005 | -0.008 | +0.111 |
| b | -0.002 | -0.000 | +0.163 | +1.023 | +1.489 |
| c32 | +0.083 | +0.073 | +0.060 | +0.028 | +0.009 |
| c16 | +0.013 | +0.006 | +0.026 | +0.027 | +0.027 |
| cw | +0.014 | +0.007 | +0.026 | +0.028 | +0.013 |
| e | +0.036 | +0.155 | +0.485 | +0.688 | +0.817 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a 0.086 | c16 0.084 | 0.98x tie | 0.98x tie | 1.80x scalar faster | 2.00x scalar faster | 1.25x |
| 8 | a 0.093 | c16 0.089 | 0.96x tie | 0.96x tie | 1.67x scalar faster | 1.82x scalar faster | 2.56x |
| 16 | a2 0.114 | cw 0.121 | 1.06x scalar faster | 0.45x bitonic faster | 1.36x scalar faster | 1.57x scalar faster | 5.08x |
| 32 | a2 0.151 | c16 0.156 | 1.04x tie | 0.14x bitonic faster | 1.04x tie | 1.24x scalar faster | 5.41x |
| 64 | a2 0.364 | c32 0.203 | 0.56x bitonic faster | 0.01x bitonic faster | 0.56x bitonic faster | 0.72x bitonic faster | 2.78x |

Crossover K: vs best scalar **64**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: 64.

### synthetic L=128 pIn=0.05 iid

65536 queries, 8388608 candidates (mean stream 128.0); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.083 [2%] | 0.084 [4%] | 0.090 [9%] | 0.101 [4%] | 0.119 [3%] |
| a | 0.083 [8%] | 0.083 [6%] | 0.213 [2%] | 0.884 [2%] | 7.256 [2%] |
| a2 | 0.082 [3%] | 0.083 [4%] | 0.089 [9%] | 0.106 [3%] | 0.300 [2%] |
| b | 0.084 [4%] | 0.083 [10%] | 0.219 [0%] | 0.949 [1%] | 1.003 [0%] |
| nullw | 0.064 [4%] | 0.066 [9%] | 0.069 [3%] | 0.080 [7%] | 0.096 [9%] |
| c32 | 0.114 [0%] | 0.121 [0%] | 0.121 [0%] | 0.121 [2%] | 0.153 [1%] |
| c16 | 0.080 [5%] | 0.085 [10%] | 0.096 [2%] | 0.123 [1%] | 0.173 [0%] |
| cw | 0.081 [6%] | 0.084 [4%] | 0.096 [1%] | 0.121 [2%] | 0.154 [2%] |
| e | 0.081 [4%] | 0.083 [5%] | 0.085 [5%] | 0.079 [6%] | 0.097 [14%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 10.65 | 10.70 | 11.58 | 12.87 | 15.23 |
| a | 10.66 | 10.63 | 27.28 | 113.10 | 928.74 |
| a2 | 10.47 | 10.59 | 11.44 | 13.62 | 38.43 |
| b | 10.70 | 10.62 | 28.08 | 121.50 | 128.44 |
| nullw | 8.22 | 8.47 | 8.83 | 10.28 | 12.33 |
| c32 | 14.56 | 15.45 | 15.48 | 15.49 | 19.64 |
| c16 | 10.25 | 10.88 | 12.34 | 15.70 | 22.17 |
| cw | 10.37 | 10.75 | 12.33 | 15.48 | 19.65 |
| e | 10.40 | 10.58 | 10.88 | 10.08 | 12.44 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | +0.000 | -0.001 | +0.123 | +0.783 | +7.137 |
| a2 | -0.001 | -0.001 | -0.001 | +0.006 | +0.181 |
| b | +0.000 | -0.001 | +0.129 | +0.849 | +0.884 |
| c32 | +0.050 | +0.055 | +0.052 | +0.041 | +0.057 |
| c16 | +0.016 | +0.019 | +0.027 | +0.042 | +0.077 |
| cw | +0.017 | +0.018 | +0.027 | +0.041 | +0.057 |
| e | +0.017 | +0.016 | +0.016 | -0.002 | +0.001 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.082 | c16 0.080 | 0.98x tie | 0.96x tie | 1.39x scalar faster | 1.62x scalar faster | 0.99x |
| 8 | a2 0.083 | cw 0.084 | 1.02x tie | 1.01x tie | 1.46x scalar faster | 1.67x scalar faster | 1.00x |
| 16 | a2 0.089 | cw 0.096 | 1.08x scalar faster | 0.45x bitonic faster | 1.35x scalar faster | 1.59x scalar faster | 0.95x |
| 32 | a2 0.106 | cw 0.121 | 1.14x scalar faster | 0.14x bitonic faster | 1.14x scalar faster | 1.33x scalar faster | 0.74x |
| 64 | a2 0.300 | c32 0.153 | 0.51x bitonic faster | 0.02x bitonic faster | 0.51x bitonic faster | 0.59x bitonic faster | 0.32x |

Crossover K: vs best scalar **64**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: 64.

### synthetic L=128 pIn=0.25 iid

65536 queries, 8388608 candidates (mean stream 128.0); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.081 [5%] | 0.084 [5%] | 0.088 [4%] | 0.098 [7%] | 0.117 [2%] |
| a | 0.081 [1%] | 0.083 [7%] | 0.255 [0%] | 1.079 [3%] | 21.215 [2%] |
| a2 | 0.082 [4%] | 0.080 [6%] | 0.086 [3%] | 0.128 [0%] | 0.367 [0%] |
| b | 0.082 [5%] | 0.082 [4%] | 0.265 [2%] | 1.154 [1%] | 1.646 [2%] |
| nullw | 0.062 [3%] | 0.065 [3%] | 0.069 [8%] | 0.078 [4%] | 0.096 [5%] |
| c32 | 0.128 [0%] | 0.144 [3%] | 0.147 [0%] | 0.148 [1%] | 0.188 [1%] |
| c16 | 0.079 [4%] | 0.083 [3%] | 0.116 [0%] | 0.150 [0%] | 0.212 [3%] |
| cw | 0.080 [5%] | 0.083 [3%] | 0.116 [0%] | 0.148 [0%] | 0.188 [2%] |
| e | 0.079 [8%] | 0.089 [0%] | 0.165 [0%] | 0.209 [0%] | 0.258 [3%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 10.43 | 10.77 | 11.30 | 12.55 | 15.00 |
| a | 10.33 | 10.66 | 32.59 | 138.10 | 2715.57 |
| a2 | 10.52 | 10.30 | 10.95 | 16.32 | 46.95 |
| b | 10.50 | 10.51 | 33.86 | 147.68 | 210.72 |
| nullw | 7.92 | 8.27 | 8.84 | 10.03 | 12.28 |
| c32 | 16.45 | 18.37 | 18.87 | 18.93 | 24.06 |
| c16 | 10.06 | 10.58 | 14.86 | 19.17 | 27.16 |
| cw | 10.18 | 10.58 | 14.86 | 18.91 | 24.07 |
| e | 10.17 | 11.34 | 21.09 | 26.75 | 33.02 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.001 | -0.001 | +0.166 | +0.981 | +21.098 |
| a2 | +0.001 | -0.004 | -0.003 | +0.030 | +0.250 |
| b | +0.001 | -0.002 | +0.176 | +1.056 | +1.529 |
| c32 | +0.067 | +0.079 | +0.078 | +0.069 | +0.092 |
| c16 | +0.017 | +0.018 | +0.047 | +0.071 | +0.116 |
| cw | +0.018 | +0.018 | +0.047 | +0.069 | +0.092 |
| e | +0.018 | +0.024 | +0.096 | +0.131 | +0.162 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a 0.081 | c16 0.079 | 0.97x tie | 0.97x tie | 1.59x scalar faster | 1.84x scalar faster | 0.98x |
| 8 | a2 0.080 | cw 0.083 | 1.03x tie | 0.99x tie | 1.78x scalar faster | 2.03x scalar faster | 1.10x |
| 16 | a2 0.086 | c16 0.116 | 1.36x scalar faster | 0.46x bitonic faster | 1.72x scalar faster | 1.95x scalar faster | 1.93x |
| 32 | a2 0.128 | cw 0.148 | 1.16x scalar faster | 0.14x bitonic faster | 1.16x scalar faster | 1.31x scalar faster | 1.64x |
| 64 | a2 0.367 | c32 0.188 | 0.51x bitonic faster | 0.01x bitonic faster | 0.51x bitonic faster | 0.57x bitonic faster | 0.70x |

Crossover K: vs best scalar **64**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: 64.

### synthetic L=128 pIn=1.0 iid

65536 queries, 8388608 candidates (mean stream 128.0); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.082 [2%] | 0.083 [4%] | 0.087 [2%] | 0.097 [1%] | 0.117 [1%] |
| a | 0.081 [1%] | 0.081 [1%] | 0.255 [2%] | 1.079 [0%] | 21.383 [3%] |
| a2 | 0.081 [4%] | 0.080 [1%] | 0.085 [1%] | 0.127 [0%] | 0.367 [0%] |
| b | 0.081 [1%] | 0.081 [0%] | 0.268 [3%] | 1.153 [0%] | 1.632 [3%] |
| nullw | 0.062 [7%] | 0.065 [6%] | 0.068 [1%] | 0.077 [3%] | 0.094 [5%] |
| c32 | 0.128 [0%] | 0.143 [0%] | 0.147 [3%] | 0.148 [0%] | 0.188 [2%] |
| c16 | 0.078 [2%] | 0.082 [1%] | 0.116 [2%] | 0.150 [1%] | 0.212 [0%] |
| cw | 0.078 [4%] | 0.082 [1%] | 0.116 [0%] | 0.148 [1%] | 0.188 [0%] |
| e | 0.077 [0%] | 0.118 [0%] | 0.290 [3%] | 0.569 [0%] | 0.887 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 10.45 | 10.57 | 11.16 | 12.48 | 15.00 |
| a | 10.31 | 10.33 | 32.68 | 138.08 | 2737.04 |
| a2 | 10.38 | 10.25 | 10.87 | 16.32 | 47.01 |
| b | 10.36 | 10.40 | 34.26 | 147.55 | 208.84 |
| nullw | 7.96 | 8.27 | 8.67 | 9.83 | 12.08 |
| c32 | 16.44 | 18.36 | 18.87 | 18.93 | 24.06 |
| c16 | 9.93 | 10.56 | 14.86 | 19.17 | 27.18 |
| cw | 10.04 | 10.56 | 14.87 | 18.91 | 24.07 |
| e | 9.91 | 15.05 | 37.14 | 72.90 | 113.50 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | -0.001 | -0.002 | +0.168 | +0.981 | +21.266 |
| a2 | -0.001 | -0.003 | -0.002 | +0.030 | +0.250 |
| b | -0.001 | -0.001 | +0.181 | +1.055 | +1.514 |
| c32 | +0.066 | +0.079 | +0.080 | +0.071 | +0.094 |
| c16 | +0.015 | +0.018 | +0.048 | +0.073 | +0.118 |
| cw | +0.016 | +0.018 | +0.048 | +0.071 | +0.094 |
| e | +0.015 | +0.053 | +0.222 | +0.493 | +0.792 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a 0.081 | c16 0.078 | 0.96x tie | 0.96x tie | 1.60x scalar faster | 1.84x scalar faster | 0.96x |
| 8 | a2 0.080 | c16 0.082 | 1.03x tie | 1.02x tie | 1.79x scalar faster | 2.02x scalar faster | 1.47x |
| 16 | a2 0.085 | c16 0.116 | 1.37x scalar faster | 0.45x bitonic faster | 1.74x scalar faster | 1.97x scalar faster | 3.42x |
| 32 | a2 0.127 | cw 0.148 | 1.16x scalar faster | 0.14x bitonic faster | 1.16x scalar faster | 1.32x scalar faster | 4.47x |
| 64 | a2 0.367 | c32 0.188 | 0.51x bitonic faster | 0.01x bitonic faster | 0.51x bitonic faster | 0.57x bitonic faster | 2.41x |

Crossover K: vs best scalar **64**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: 64.

### synthetic L=128 pIn=1.0 desc

65536 queries, 8388608 candidates (mean stream 128.0); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.080 [0%] | 0.082 [0%] | 0.087 [2%] | 0.097 [4%] | 0.117 [3%] |
| a | 0.080 [1%] | 0.081 [1%] | 0.268 [0%] | 1.098 [2%] | 20.940 [2%] |
| a2 | 0.080 [2%] | 0.081 [2%] | 0.084 [2%] | 0.127 [3%] | 0.367 [0%] |
| b | 0.080 [0%] | 0.081 [4%] | 0.279 [3%] | 1.190 [2%] | 1.771 [0%] |
| nullw | 0.062 [1%] | 0.063 [0%] | 0.068 [4%] | 0.077 [3%] | 0.093 [4%] |
| c32 | 0.148 [0%] | 0.148 [0%] | 0.148 [0%] | 0.148 [1%] | 0.188 [0%] |
| c16 | 0.078 [0%] | 0.084 [4%] | 0.116 [0%] | 0.150 [0%] | 0.212 [0%] |
| cw | 0.078 [1%] | 0.084 [0%] | 0.116 [0%] | 0.148 [0%] | 0.188 [0%] |
| e | 0.151 [0%] | 0.294 [0%] | 0.583 [0%] | 0.812 [1%] | 1.007 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 10.28 | 10.54 | 11.10 | 12.45 | 15.03 |
| a | 10.29 | 10.43 | 34.31 | 140.60 | 2680.36 |
| a2 | 10.24 | 10.39 | 10.80 | 16.30 | 46.99 |
| b | 10.30 | 10.37 | 35.73 | 152.28 | 226.74 |
| nullw | 7.94 | 8.10 | 8.65 | 9.82 | 11.94 |
| c32 | 18.91 | 18.93 | 18.91 | 18.93 | 24.06 |
| c16 | 9.97 | 10.77 | 14.89 | 19.17 | 27.16 |
| cw | 9.98 | 10.76 | 14.89 | 18.91 | 24.06 |
| e | 19.38 | 37.69 | 74.59 | 103.96 | 128.94 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | +0.000 | -0.001 | +0.181 | +1.001 | +20.823 |
| a2 | -0.000 | -0.001 | -0.002 | +0.030 | +0.250 |
| b | +0.000 | -0.001 | +0.192 | +1.092 | +1.654 |
| c32 | +0.086 | +0.085 | +0.080 | +0.071 | +0.095 |
| c16 | +0.016 | +0.021 | +0.049 | +0.073 | +0.119 |
| cw | +0.016 | +0.021 | +0.049 | +0.071 | +0.095 |
| e | +0.089 | +0.231 | +0.515 | +0.735 | +0.914 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.080 | c16 0.078 | 0.97x tie | 0.97x tie | 1.85x scalar faster | 2.07x scalar faster | 1.89x |
| 8 | b 0.081 | cw 0.084 | 1.04x tie | 1.03x tie | 1.83x scalar faster | 2.06x scalar faster | 3.64x |
| 16 | a2 0.084 | c16 0.116 | 1.38x scalar faster | 0.43x bitonic faster | 1.75x scalar faster | 1.98x scalar faster | 6.91x |
| 32 | a2 0.127 | cw 0.148 | 1.16x scalar faster | 0.13x bitonic faster | 1.16x scalar faster | 1.32x scalar faster | 6.38x |
| 64 | a2 0.367 | c32 0.188 | 0.51x bitonic faster | 0.01x bitonic faster | 0.51x bitonic faster | 0.58x bitonic faster | 2.74x |

Crossover K: vs best scalar **64**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: 64.

### synthetic L=512 pIn=0.05 iid

32768 queries, 16777216 candidates (mean stream 512.0); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.080 [0%] | 0.081 [1%] | 0.081 [0%] | 0.085 [1%] | 0.091 [4%] |
| a | 0.081 [2%] | 0.079 [6%] | 0.175 [2%] | 0.807 [0%] | 7.113 [1%] |
| a2 | 0.080 [2%] | 0.080 [1%] | 0.081 [2%] | 0.104 [0%] | 0.304 [0%] |
| b | 0.080 [0%] | 0.079 [5%] | 0.178 [0%] | 0.851 [0%] | 0.927 [0%] |
| nullw | 0.063 [3%] | 0.062 [2%] | 0.064 [3%] | 0.067 [5%] | 0.072 [0%] |
| c32 | 0.071 [0%] | 0.095 [3%] | 0.114 [1%] | 0.119 [1%] | 0.151 [0%] |
| c16 | 0.078 [3%] | 0.078 [1%] | 0.091 [0%] | 0.122 [2%] | 0.172 [1%] |
| cw | 0.078 [0%] | 0.078 [1%] | 0.091 [1%] | 0.119 [0%] | 0.151 [0%] |
| e | 0.079 [1%] | 0.078 [4%] | 0.080 [0%] | 0.066 [8%] | 0.071 [1%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 41.06 | 41.41 | 41.63 | 43.29 | 46.62 |
| a | 41.22 | 40.62 | 89.45 | 413.27 | 3642.02 |
| a2 | 41.18 | 41.09 | 41.25 | 53.42 | 155.57 |
| b | 40.91 | 40.47 | 90.99 | 435.91 | 474.48 |
| nullw | 32.09 | 31.84 | 32.76 | 34.19 | 36.73 |
| c32 | 36.32 | 48.56 | 58.54 | 61.10 | 77.43 |
| c16 | 40.08 | 39.98 | 46.38 | 62.21 | 87.96 |
| cw | 39.76 | 40.05 | 46.38 | 61.04 | 77.43 |
| e | 40.50 | 40.14 | 40.94 | 33.71 | 36.58 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | +0.000 | -0.002 | +0.093 | +0.723 | +7.022 |
| a2 | +0.000 | -0.001 | -0.001 | +0.020 | +0.213 |
| b | -0.000 | -0.002 | +0.096 | +0.767 | +0.836 |
| c32 | +0.008 | +0.033 | +0.050 | +0.053 | +0.080 |
| c16 | +0.016 | +0.016 | +0.027 | +0.055 | +0.100 |
| cw | +0.015 | +0.016 | +0.027 | +0.052 | +0.079 |
| e | +0.016 | +0.016 | +0.016 | -0.001 | -0.000 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | b 0.080 | c32 0.071 | 0.89x bitonic faster | 0.88x bitonic faster | 0.89x bitonic faster | 1.11x scalar faster | 0.99x |
| 8 | b 0.079 | c16 0.078 | 0.99x tie | 0.98x tie | 1.20x scalar faster | 1.44x scalar faster | 0.99x |
| 16 | a2 0.081 | c16 0.091 | 1.12x scalar faster | 0.52x bitonic faster | 1.42x scalar faster | 1.63x scalar faster | 0.99x |
| 32 | a2 0.104 | cw 0.119 | 1.14x scalar faster | 0.15x bitonic faster | 1.14x scalar faster | 1.31x scalar faster | 0.63x |
| 64 | a2 0.304 | cw 0.151 | 0.50x bitonic faster | 0.02x bitonic faster | 0.50x bitonic faster | 0.56x bitonic faster | 0.24x |

Crossover K: vs best scalar **64**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: 64.

### synthetic L=512 pIn=0.25 iid

32768 queries, 16777216 candidates (mean stream 512.0); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.081 [3%] | 0.081 [2%] | 0.082 [4%] | 0.085 [3%] | 0.091 [2%] |
| a | 0.081 [5%] | 0.079 [2%] | 0.190 [1%] | 0.917 [1%] | 18.053 [1%] |
| a2 | 0.080 [0%] | 0.080 [2%] | 0.081 [1%] | 0.123 [0%] | 0.371 [0%] |
| b | 0.081 [1%] | 0.079 [3%] | 0.194 [2%] | 0.965 [0%] | 1.276 [1%] |
| nullw | 0.062 [5%] | 0.063 [5%] | 0.064 [7%] | 0.067 [3%] | 0.073 [3%] |
| c32 | 0.075 [0%] | 0.102 [4%] | 0.126 [0%] | 0.142 [0%] | 0.185 [0%] |
| c16 | 0.078 [0%] | 0.078 [1%] | 0.100 [0%] | 0.144 [0%] | 0.210 [1%] |
| cw | 0.078 [2%] | 0.079 [4%] | 0.100 [0%] | 0.142 [0%] | 0.185 [0%] |
| e | 0.078 [2%] | 0.079 [3%] | 0.085 [0%] | 0.131 [0%] | 0.219 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 41.32 | 41.38 | 42.18 | 43.55 | 46.56 |
| a | 41.48 | 40.42 | 97.08 | 469.40 | 9242.91 |
| a2 | 41.12 | 40.91 | 41.29 | 62.98 | 190.07 |
| b | 41.31 | 40.55 | 99.19 | 493.88 | 653.12 |
| nullw | 31.77 | 32.01 | 32.75 | 34.37 | 37.29 |
| c32 | 38.23 | 52.06 | 64.73 | 72.58 | 94.93 |
| c16 | 39.85 | 40.09 | 51.39 | 73.85 | 107.57 |
| cw | 40.04 | 40.41 | 51.40 | 72.51 | 94.93 |
| e | 39.89 | 40.26 | 43.59 | 66.84 | 112.14 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | +0.000 | -0.002 | +0.107 | +0.832 | +17.962 |
| a2 | -0.000 | -0.001 | -0.002 | +0.038 | +0.280 |
| b | -0.000 | -0.002 | +0.111 | +0.880 | +1.185 |
| c32 | +0.013 | +0.039 | +0.062 | +0.075 | +0.113 |
| c16 | +0.016 | +0.016 | +0.036 | +0.077 | +0.137 |
| cw | +0.016 | +0.016 | +0.036 | +0.074 | +0.113 |
| e | +0.016 | +0.016 | +0.021 | +0.063 | +0.146 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.080 | c32 0.075 | 0.93x bitonic faster | 0.92x bitonic faster | 0.93x bitonic faster | 1.16x scalar faster | 0.97x |
| 8 | a 0.079 | c16 0.078 | 0.99x tie | 0.99x tie | 1.29x scalar faster | 1.52x scalar faster | 1.00x |
| 16 | a2 0.081 | c16 0.100 | 1.24x scalar faster | 0.53x bitonic faster | 1.57x scalar faster | 1.80x scalar faster | 1.06x |
| 32 | a2 0.123 | cw 0.142 | 1.15x scalar faster | 0.15x bitonic faster | 1.15x scalar faster | 1.30x scalar faster | 1.06x |
| 64 | a2 0.371 | cw 0.185 | 0.50x bitonic faster | 0.01x bitonic faster | 0.50x bitonic faster | 0.55x bitonic faster | 0.59x |

Crossover K: vs best scalar **64**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: 64.

### synthetic L=512 pIn=1.0 iid

32768 queries, 16777216 candidates (mean stream 512.0); 2 passes, 14 samples per cell.

Median ns per candidate (pooled over passes); in brackets the spread of the per-pass medians, (max - min) / median.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 0.080 [0%] | 0.081 [3%] | 0.082 [2%] | 0.085 [4%] | 0.090 [2%] |
| a | 0.081 [4%] | 0.079 [5%] | 0.189 [2%] | 0.917 [0%] | 18.034 [0%] |
| a2 | 0.080 [1%] | 0.079 [0%] | 0.080 [3%] | 0.123 [0%] | 0.372 [0%] |
| b | 0.082 [4%] | 0.079 [0%] | 0.193 [3%] | 0.963 [2%] | 1.275 [2%] |
| nullw | 0.062 [1%] | 0.062 [2%] | 0.063 [3%] | 0.067 [1%] | 0.072 [4%] |
| c32 | 0.075 [0%] | 0.102 [1%] | 0.126 [1%] | 0.142 [2%] | 0.185 [0%] |
| c16 | 0.078 [5%] | 0.078 [3%] | 0.100 [3%] | 0.144 [0%] | 0.210 [0%] |
| cw | 0.078 [4%] | 0.078 [0%] | 0.100 [2%] | 0.142 [0%] | 0.185 [0%] |
| e | 0.078 [1%] | 0.078 [3%] | 0.116 [0%] | 0.222 [0%] | 0.406 [0%] |

Median ns per query:

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| null | 41.03 | 41.32 | 42.08 | 43.65 | 46.26 |
| a | 41.43 | 40.50 | 96.94 | 469.31 | 9233.36 |
| a2 | 41.08 | 40.42 | 41.05 | 62.93 | 190.30 |
| b | 41.73 | 40.50 | 99.04 | 492.87 | 652.86 |
| nullw | 31.67 | 31.75 | 32.46 | 34.05 | 36.85 |
| c32 | 38.20 | 51.97 | 64.64 | 72.56 | 94.93 |
| c16 | 39.86 | 40.03 | 51.37 | 73.78 | 107.58 |
| cw | 39.85 | 40.09 | 51.36 | 72.47 | 94.94 |
| e | 39.77 | 40.08 | 59.54 | 113.53 | 207.65 |

Above the streaming floor (variant minus null for one-thread-per-query variants, minus nullw for team variants; ns per candidate). The floor reads the stream and writes K slots but keeps no list.

| variant | K=4 | K=8 | K=16 | K=32 | K=64 |
|---|---:|---:|---:|---:|---:|
| a | +0.001 | -0.002 | +0.107 | +0.831 | +17.944 |
| a2 | +0.000 | -0.002 | -0.002 | +0.038 | +0.281 |
| b | +0.001 | -0.002 | +0.111 | +0.877 | +1.185 |
| c32 | +0.013 | +0.039 | +0.063 | +0.075 | +0.113 |
| c16 | +0.016 | +0.016 | +0.037 | +0.078 | +0.138 |
| cw | +0.016 | +0.016 | +0.037 | +0.075 | +0.113 |
| e | +0.016 | +0.016 | +0.053 | +0.155 | +0.334 |

| K | best scalar (a/a2/b) | best bitonic (c32/c16/cw) | bitonic / best scalar | bitonic / (a) | c32 / best scalar | c32 / best scalar, floors equalized | e / best scalar |
|---:|---|---|---|---|---|---|---:|
| 4 | a2 0.080 | c32 0.075 | 0.93x bitonic faster | 0.92x bitonic faster | 0.93x bitonic faster | 1.16x scalar faster | 0.97x |
| 8 | a2 0.079 | c16 0.078 | 0.99x tie | 0.99x tie | 1.29x scalar faster | 1.52x scalar faster | 0.99x |
| 16 | a2 0.080 | cw 0.100 | 1.25x scalar faster | 0.53x bitonic faster | 1.57x scalar faster | 1.81x scalar faster | 1.45x |
| 32 | a2 0.123 | cw 0.142 | 1.15x scalar faster | 0.15x bitonic faster | 1.15x scalar faster | 1.31x scalar faster | 1.80x |
| 64 | a2 0.372 | c32 0.185 | 0.50x bitonic faster | 0.01x bitonic faster | 0.50x bitonic faster | 0.55x bitonic faster | 1.09x |

Crossover K: vs best scalar **64**; vs (a) (StTop4 pattern) **16**; c32 vs best scalar **64**; sensitivity check, c32 floors equalized: 64.

