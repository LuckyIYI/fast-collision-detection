# Dispatch scaling with moving ST-kNN worlds

This standalone experiment for #151 compares submission paths on the same moving cloth inputs. It uses the standard CUDA K=4 library and leaves the Suite v3 measurements unchanged.

## Run

Use a clean checkout, Linux, one visible idle GPU, CUDA 12.9, g++ and Python 3.9+. The wrapper builds the default library if missing. Rebuild it after changing the library sources. The optional trace pass also needs CUPTI. Run from the repository root and use a new output directory each time.

```bash
python3 -B bench/multi_env/test_scale.py
bash bench/multi_env/scale.sh smoke-results --smoke
bash bench/multi_env/scale.sh scale-results
python3 -B bench/multi_env/analyze_scale.py scale-results
```

The smoke run exercises all four modes at 64 worlds × 2,048 vertices. The full run needs space for 1,024 independent detectors, their I/O and 24 graphs, plus temporary disk space for pair comparisons. To include separate profiling runs, use `bash bench/multi_env/scale.sh traced-results --trace` for the full run.

After building, a single configuration can be run independently.

```bash
LD_LIBRARY_PATH="$PWD/.build/cuda:${LD_LIBRARY_PATH:-}" .build/cuda/scale 64 256 8 1 0 6 0
```

Arguments are cloth side length, worlds, worker streams, share topology (0/1), mode, measured rollouts and save sampled pairs (0/1). Run with pair saving only in a fresh empty directory.

## Controls

Two layers of side 32 or 64 give 2,048 or 8,192 vertices per world. The shear trajectory uses a 7.5 mm radius, 1/300 s time steps and hash stride 2. Eight motion phases repeat across worlds. Each world has its own detector, input, counters, output and temporal history. Clones share immutable topology. A root stream forks work across eight workers and joins them before a per-step synchronization.

| Mode | Submission |
|---|---|
| 0 | Encode one detection per world on every step. |
| 1 | Capture one graph per step after six direct warmup steps. Replay steps 6–29 once each, in order, at the same addresses. |
| 2 | On scheduled refresh steps only, record an event on each worker after every 16 worlds. |
| 3 | Record the same events. Before submitting group g, wait on the host for group g−2 to finish on every worker. |

Repeating one graph would freeze the host-selected history buffers and probe phase. Replay here is restricted to resettable windows. Reset every detector and run the same six direct warmup steps before each new window. No direct encoding follows replay until the next reset. This experiment does not cover independent episode resets.

Modes 0 and 1 run with 8, 64, 256 and 1,024 worlds, with and without shared topology. Each configuration starts a fresh process. Two passes reverse the order within pairs and across configurations. Discard one rollout per process, then measure six. A separate single-stream direct control runs once per shared case. Modes 2 and 3 require eight workers and multiples of 16 worlds. They run in a separate sweep, in both orders, for 256 shared worlds at both sizes and 1,024 shared worlds at 8K. Compare those two controls to isolate the effect of waiting. A host wait also changes submission timing and can reduce overlap with other host work.

## Read the output

- `run-S-E-N-H-G-R.csv` records side, worlds, streams, shared flag, mode and process pass in its filename. T rows report rollout, step, position upload, host submission, CUDA event interval, synchronized detection wall time, reset plus warmup and whole rollout time. All times are µs. The final two fields repeat across a rollout. Upload completes before detection timing. Host and event intervals overlap. The host interval includes any waits in mode 3.
- M rows report graph setup time (µs), then device bytes in use after context initialization, detector creation and warmup, followed by the maximum sampled at these stages, after setup and at rollout boundaries. Other allocations affect these device-wide samples. Transient peaks can be missed.
- `metrics.csv` contains medians for direct and graph runs. Wall throughput divides E by mean synchronized step time per rollout. Rollout throughput divides 24E by the total time including reset, warmup and all uploads. Both exclude initial construction and graph setup. No solver or training is timed. `paired.csv` preserves direct/graph ratios per process pass. `depth.csv` splits the four modes by scheduled and other steps in µs per world. Motion can still trigger a rebuild on other steps.
- Q rows are outside timing. After reset and a phase rotation of three, check worlds 0, E/2+1 and E−1 at steps 6, 17 and 29. The rows contain world, step, phase, VT and EE counts and matched/eligible slots for VT, EE, critical VT and critical EE against a tie-aware current-frame CPU reference. Critical means closer than half the query radius. The first pass saves sampled pairs temporarily. `diff-*.csv` and `quality.csv` compare sets and recall for modes 0 and 1. Equal recall can coexist with different pair sets.
- With `--trace`, `timeline.csv` covers steps 10–15 of the first measured rollout in separate shared-topology runs at 8 and 256 worlds. CUPTI must report four kernels per world on scheduled steps and five on the other steps, the expected kernel families and zero dropped records. Gap fraction uses the union of kernel intervals between the first device start and the last finish. Overlap divides summed duration by the union. These quantities do not measure SM occupancy or bandwidth. Instrumentation can change timing. Use uninstrumented runs for speed comparisons.
