# Closed-loop cloth test

The scoreboard grades detectors on recorded motion. Here a missed contact changes the simulation: Newton's VBD cloth solver runs unmodified, our detector supplies its contact list, and a separate test counts the places where the cloth has passed through itself.

## Run it

```bash
bash scripts/build_cuda.sh      # NVIDIA; on a Mac, scripts/build.sh (the solver then runs on the CPU)
pip install newton==1.8.0 warp-lang==1.20.0 numpy

# 60-frame check, then the fine crumple: 12 runs each of two detectors
python bench/closed_loop/closed_loop.py --scene crumple --arm bvh8 st-knn --n 64 --frames 60
python bench/closed_loop/closed_loop.py --scene crumple --n 180 --size 0.6 --gap 0.0055 --frames 60 \
    --arm $(yes "bvh8 st-knn" | head -12)
```

Each run adds a line to `closed_loop_out/results.jsonl`. Runs differ even with the same settings, because the GPU sums contact forces in no fixed order, so repeat a detector (as above) and compare how many runs had any penetration.

| Option | What it changes |
|---|---|
| `--scene` | `crumple`: a sheet dropped on its edge. `stack`: five sheets dropped on a ball. `twist`: a sheet wrung by two ends (Newton's `cloth_twist`). |
| `--arm` | The detector. `newton` is the reference: Newton's own, with no limit per query. `none` is the control. |
| `--per-iteration` | Search before every solver iteration (5 times a substep) instead of twice a substep. |
| `--rounds N` | Repeat each search N times at the same positions. |
| `--timing FRAME` | Measure milliseconds per frame from that frame on (CUDA). |

`bvh8` keeps 4 pairs per query. To try 8 or 16, change `auto_k` in `core/include/fcd_core.h` and rebuild.

## Things to know

- **Newton's default detector skips pairs that touch a 1-ring neighbour.** On its own that lets a tight twist penetrate (623 places after 1,000 frames at 2,500 vertices), so the `newton` arm turns the filter off. `newton-default` keeps it.
- **Edge pairs have one owner.** Our detectors list each edge pair once, from the lower-numbered edge, so a query keeps its nearest higher-numbered edges.
- **A penetration** is an edge that passes through a triangle it shares no vertex with, after any frame. One crossing fold can count as several.

Results behind the paper's table are in [`results/a10.jsonl`](results/a10.jsonl), measured on an NVIDIA A10 with the detectors at 1b3d1d3.
