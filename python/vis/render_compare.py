"""Side-by-side contact video: one 3-D panel per method on the same Suite v3 scene.

Each step, the cloth is tinted green where the method listed a critical oracle contact
(< 0.5 r) within the scorer's 3-step window; every critical contact it missed is a red dot.
Vertex-triangle and edge-edge contacts are both drawn. Every frame is one real step of the
exported frames, and every found / missed pair comes from the FCD-VIS1 dump written by
`fcd-bench-cuda` when FCD_VIS_DIR is set (same tie-group rule as the scorer).

usage: render_compare.py DATA_DIR SCENE OUT_DIR [--size 1440] [--still STEP] [--set main|newton|builtin]
  DATA_DIR holds frames.bin (fcd-bench-cuda --export-frames) and out/*.vis (FCD_VIS_DIR dump).
  Writes OUT_DIR/f0000.png ... and stats.json; encode with ffmpeg (see README.md).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

import visdata

# Latin Modern by default (TeX Live); override with FCD_VIS_FONT / FCD_VIS_MONO.
FONT = os.environ.get("FCD_VIS_FONT", "/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf")
MONO = os.environ.get("FCD_VIS_MONO", "/usr/share/texmf/fonts/opentype/public/lm/lmmono10-regular.otf")
GREEN = (0.13, 0.62, 0.30)
RED = (0.86, 0.15, 0.15)
CLOTH = (0.80, 0.80, 0.82)
TINT = (0.62, 0.84, 0.66)

AZ, EL, ZOOM = 120.0, 30.0, 1.55
OPACITY = 0.45

# Method sets, with A100 sum-of-scenes timing from docs/results/suite-v3-a100.md (median of 3).
# Labels must match the scorer's config labels (they name the .vis files).
SETS = {
    "main": [("st-knn (hash s=2)", "STNC-Hash, st-knn s=2", 1.474), ("bvh8 (exact, s=1)", "exact BVH8", 3.699),
             ("newton refit 16-32", "Newton / Warp, default slots", 34.821), ("newton refit 201-351", "Newton / Warp, enough slots", 35.954)],
    "newton": [("st-knn (fast, s=6)", "STNC-Hash, st-knn fast s=6", 1.092), ("st-knn (hash s=2)", "STNC-Hash, st-knn s=2", 1.474),
               ("bvh8 (exact, s=1)", "exact BVH8", 3.699), ("newton refit 16-32", "Newton / Warp, default slots", 34.821)],
    "builtin": [("st-knn (fast, s=6)", "STNC-Hash, st-knn fast s=6", 1.092), ("st-knn (hash s=2)", "STNC-Hash, st-knn s=2", 1.474),
                ("bvh8 (amort, s=2)", "BVH8, amortised s=2", 2.346), ("bvh8 (exact, s=1)", "exact BVH8", 3.699)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("scene"); ap.add_argument("out")
    ap.add_argument("--size", type=int, default=1440)
    ap.add_argument("--still", type=int, default=None)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--set", choices=sorted(SETS), default="main")
    a = ap.parse_args()
    METHODS = SETS[a.set]
    data = Path(a.data); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    sc = visdata.read_frames(data / "frames.bin")[a.scene]
    vis = [visdata.read_vis(data / "out" / visdata.vis_name(a.scene, m[0])) for m in METHODS]
    ns = sc["frames"].shape[0]
    assert all(len(v) == ns for v in vis)

    S = a.size; half = S // 2; head = int(0.075 * S)
    lab = int(0.085 * S)  # two-line label strip above each render
    pw, ph = half, half - head // 2 - lab  # render size; one shared header band at the top
    allp = sc["frames"].reshape(-1, 3)
    lo, hi = allp.min(0), allp.max(0); ctr = (lo + hi) / 2; ext = float(np.linalg.norm(hi - lo))
    dot = 0.0042 * ext

    def make_plotter():
        p = pv.Plotter(off_screen=True, window_size=(pw * 2, ph * 2))
        p.set_background("white")
        p.enable_depth_peeling(number_of_peels=8)
        p.remove_all_lights()
        p.add_light(pv.Light(position=tuple(ctr + ext * np.array([0.6, -0.9, 1.4])), focal_point=tuple(ctr), intensity=0.85, light_type="scene light"))
        p.add_light(pv.Light(position=tuple(ctr + ext * np.array([-1.2, 0.8, 0.5])), focal_point=tuple(ctr), intensity=0.35, light_type="scene light"))
        p.add_light(pv.Light(light_type="headlight", intensity=0.25))
        p.add_mesh(pv.PolyData(allp[::40].astype(np.float64)), opacity=0.0)  # fixed framing across steps
        p.view_isometric(); p.camera.azimuth = AZ; p.camera.elevation = EL; p.reset_camera(); p.camera.zoom(ZOOM)
        return p

    faces = np.hstack([np.full((len(sc["faces"]), 1), 3), sc["faces"]]).ravel()
    fnt = ImageFont.truetype(FONT, int(0.030 * S)); fnt_s = ImageFont.truetype(FONT, int(0.024 * S))
    mono = ImageFont.truetype(MONO, int(0.024 * S))
    steps = [a.still] if a.still is not None else list(range(a.first, ns))
    plots = [make_plotter() for _ in METHODS]
    stats = []
    for step in steps:
        X = sc["frames"][step].astype(np.float64)
        canvas = Image.new("RGB", (S, S), "white"); d = ImageDraw.Draw(canvas)
        row = {"step": step}
        for k, (p, v, (label, title, ms)) in enumerate(zip(plots, vis, METHODS)):
            p.clear_actors()
            p.add_mesh(pv.PolyData(allp[::40].astype(np.float64)), opacity=0.0)
            st = v[step]
            fnd = np.concatenate([visdata.vt_segments(X, sc["faces"], st["vt_found"]), visdata.ee_segments(X, sc["edges"], st["ee_found"])])
            mis = np.concatenate([visdata.vt_segments(X, sc["faces"], st["vt_missed"]), visdata.ee_segments(X, sc["edges"], st["ee_missed"])])
            # cloth tinted green at every vertex touched by a found contact
            touched = np.zeros(len(X), bool)
            touched[st["vt_found"][:, 0]] = True
            touched[sc["faces"][st["vt_found"][:, 1]].ravel()] = True
            touched[sc["edges"][st["ee_found"]].ravel()] = True
            rgb = np.where(touched[:, None], np.array(TINT), np.array(CLOTH))
            mesh = pv.PolyData(X, faces); mesh["rgb"] = (rgb * 255).astype(np.uint8)
            p.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=True, diffuse=0.8, ambient=0.3, specular=0.1, opacity=OPACITY)
            if len(mis):
                pts = pv.PolyData(mis.mean(1))
                p.add_mesh(pts.glyph(geom=pv.Sphere(radius=dot, theta_resolution=12, phi_resolution=10), scale=False, orient=False),
                           color=RED, smooth_shading=True, ambient=0.35, diffuse=0.8)
            img = Image.fromarray(p.screenshot(return_img=True)).resize((pw, ph), Image.LANCZOS)
            x0 = (k % 2) * half; yl = head + (k // 2) * (ph + lab); y0 = yl + lab
            canvas.paste(img, (x0, y0))
            d.rectangle([x0 + 2, yl + 2, x0 + pw - 3, y0 + ph - 3], outline="black", width=2)
            d.line([x0 + 2, y0, x0 + pw - 3, y0], fill="black", width=1)
            tot = len(fnd) + len(mis)
            pct = 100.0 * len(fnd) / tot if tot else 100.0
            d.text((x0 + int(0.016 * S), yl + lab * 0.3), title, font=fnt_s, fill="black", anchor="lm")
            d.text((x0 + pw - int(0.016 * S), yl + lab * 0.3), f"{ms:.1f} ms" if ms >= 10 else f"{ms:.2f} ms", font=fnt_s, fill="black", anchor="rm")
            d.text((x0 + int(0.016 * S), yl + lab * 0.72), f"missed {len(mis):,} of {tot:,} critical", font=mono,
                   fill=(200, 30, 30) if len(mis) else (40, 140, 70), anchor="lm")
            row[label] = dict(found=len(fnd), missed=len(mis))
        # header: scene, step, legend
        d.text((int(0.018 * S), head // 2), f"{sc['name']}   step {step + 1} / {ns}", font=fnt, fill="black", anchor="lm")
        tx = int(0.018 * S) + d.textlength(f"{sc['name']}   step {step + 1} / {ns}", font=fnt) + int(0.02 * S)
        d.text((tx, head // 2), "ms: A100, all 13 scenes", font=fnt_s, fill=(110, 110, 110), anchor="lm")
        lx = S - int(0.018 * S)
        for txt, col in [("missed", (220, 38, 38)), ("found", (158, 214, 168))]:
            w = d.textlength(txt, font=fnt_s); d.text((lx, head // 2), txt, font=fnt_s, fill="black", anchor="rm")
            rr = int(0.008 * S); cx = int(lx - w - 1.6 * rr)
            if txt == "found":  # found = tinted cloth, so a swatch, not a dot
                d.rectangle([cx - 2 * rr, head // 2 - rr, cx + rr, head // 2 + rr], fill=col)
            else:
                d.ellipse([cx - rr, head // 2 - rr, cx + rr, head // 2 + rr], fill=col)
            lx = cx - 3 * rr
        canvas.save(out / f"f{step:04d}.png")
        stats.append(row)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
