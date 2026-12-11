# Qualitative contact videos

For each method on a Suite v3 scene, these videos show which critical contacts (< 0.5 r) it listed within the scorer's 3-step window, and which it missed, compared with the frozen oracle. Found contacts tint the cloth green and missed ones are red dots, one panel per method. Both vertex-triangle and edge-edge contacts are drawn.

The videos are open-loop: they replay the recorded Suite v3 trajectories. They show where misses happen, not how a miss affects a simulation.

## 1. Dump found / missed pairs (CUDA)

With `FCD_VIS_DIR` set, `fcd-bench-cuda` writes one `<scene>__<label>.vis` file (FCD-VIS1) per scene and configuration. The dump splits pairs with the same tie-group rule as `windowRecall`, using its own oracle copies, so scores are unchanged. Unset, nothing is written.

```bash
bash scripts/build_cuda.sh
V=visdata; mkdir -p $V/out
.build/cuda/fcd-bench-cuda --export-frames $V/frames.bin
FCD_VIS_DIR=$V/out .build/cuda/fcd-bench-cuda --device-only
# Newton / Warp (see docs/warp.md for the environment)
python python/bench_newton_cuda.py --frames $V/frames.bin --pairs-out $V/newton16.bin --mode refit --vt-capacity 16 --ee-capacity 32
FCD_VIS_DIR=$V/out .build/cuda/fcd-bench-cuda --score-pairs $V/newton16.bin --label "newton refit 16-32"
python python/bench_newton_cuda.py --frames $V/frames.bin --pairs-out $V/newton201.bin --mode refit --vt-capacity 201 --ee-capacity 351
FCD_VIS_DIR=$V/out .build/cuda/fcd-bench-cuda --score-pairs $V/newton201.bin --label "newton refit 201-351"
```

All 13 scenes with 10 configurations come to about 1.2 GB.

## 2. Render

The renderer needs `numpy`, `pyvista` (off-screen) and `Pillow`.

```bash
python python/vis/render_compare.py visdata "12K Irregular Sleeve" frames_sleeve --set main
ffmpeg -framerate 2.5 -i frames_sleeve/f%04d.png -vf "tpad=stop_mode=clone:stop_duration=2,fps=30" \
       -c:v libx264 -crf 22 -pix_fmt yuv420p -movflags +faststart sleeve.mp4
```

There are three panel sets:

| Set | Panels |
|---|---|
| `main` | STNC-Hash s=2, exact BVH8, Newton/Warp default slots (16/32), Newton/Warp 201/351 slots |
| `newton` | STNC-Hash fast s=6 and s=2, exact BVH8, Newton/Warp default slots |
| `builtin` | STNC-Hash fast s=6 and s=2, amortised BVH8, exact BVH8 |

- `--still STEP` renders one frame.
- Panel times are the A100 sums over all 13 scenes, from `docs/results/suite-v3-a100.md`.
- The count on each panel ("missed X of Y critical") is for that scene and step only, with vertex-triangle and edge-edge contacts together. That is why it differs from the 13-scene average recall.
