# An exterior fourth vertex–triangle contact on Metal

This is the Metal counterpart of [CUDA_FOURTH.md](CUDA_FOURTH.md) for [#160](https://github.com/LuckyIYI/fast-collision-detection/issues/160). It applies the same fourth-slot rule, and the same boundary recovery, to Metal Hash at stride 2 with K=4 on the two-sheet drop from [#255](https://github.com/LuckyIYI/fast-collision-detection/pull/255). Runtime defaults, kernels, the detector and the solver are unchanged.

## Run

Start at the repository root on Apple silicon with Python 3.11, NumPy, Newton 1.8.0 and Warp 1.20.0. Build the K-configurable copy of the Metal C library once, then run the host checks and both comparisons.

```sh
dir=bench/failure_modes/crowded_slots
bash "$dir/build_k.sh"
python "$dir/test_metal_fourth.py"
python "$dir/metal_fourth.py" --verify --sweeps --repeats 3
python "$dir/metal_fourth.py" --boundary --verify --sweeps --repeats 3
```

`test_metal_fourth.py` needs only NumPy. It checks the rule on small scenes, including interleaved rows, boundary recovery and random rows against an all-faces scan.

The options, the default 7° drop and the JSON fields match `cuda_fourth.py`. The default compares stock Hash with the fourth-slot helper. `--boundary` compares the fourth-slot helper with boundary recovery. Repeats alternate arm order.

## What differs from CUDA

On Metal the closed-loop solver already reads the pairs from host memory (`closed_loop.SwappedDetector.search_host`). The helper therefore edits those host arrays after each search and before the solver rows are filled, in float64 NumPy. CUDA runs the same rule in a kernel. There is no Metal kernel here.

- The eligibility rules, the 2.4 mm crease exception, ties to the lower face ID and the 10 nm improvement margin for boundary recovery are the same as in `cuda_fourth.cu`.
- "Entry four" is the entry that comes last in output order within the row, as on CUDA. Metal Hash rows are contiguous per owner, but about 80% of full rows were in nondecreasing distance order in these runs. The trial reports this as `rows`.
- `host_edit_ms_cpu` is CPU time for the edit on the host. It is not detector GPU time and should not be compared with the CUDA event timings.
- `--verify` compares every edit with an all-faces scan on the same input. Like on CUDA, it checks equivalence to this rule, not nearest-four recall.

## Results on an Apple M3

Apple M3 (10-core GPU), macOS 27.2, `bf23985`. Default 7° drop, 2.6 mm spacing, three frames and 60 searches per trial. Exterior coverage is at search 6, out of 1,760 eligible vertices.

| Arm | Trials with crossings | Frame-end crossings | Swept VT / EE (59 intervals) | Any exterior | Nearest exterior |
|---|---:|---:|---:|---:|---:|
| Stock Hash | 3/3 | 1,004–1,161 | 1,149–1,242 / 3,665–3,957 | 212–230 | 169–174 |
| Fourth slot | 0/6 | 0 | 0 / 0 | 1,760 | 1,702–1,721 |
| Boundary recovery | 0/3 | 0 | 0 / 0 | 1,760 | 1,730–1,739 |

- All stock trials crossed in frame 0. The final interval had zero swept events for every arm.
- Before the edit, the fourth-slot and boundary runs had 201–233 vertices with any exterior face and 153–181 with the nearest one. The edit raised these to the values above.
- The all-faces check passed on all 540 edited searches. No trial dropped pairs.
- The host edit took a median of 71–124 ms per search (maximum 322 ms) for the 1,760-vertex drop. This is the cost of a NumPy reference, not of a GPU implementation.

An earlier run at `1d9b8dd` gave the same picture: stock crossed in 3/3 trials, the fourth slot in 0/6 and boundary recovery in 0/3.

These are small samples on one drop family. They agree with the CUDA results in direction. They cannot show the 2/200 against 0/200 difference that separated the two helpers on CUDA. Critical Top-4 VT recall was not measured here.
