"""Readers for FCD-FRM1 (exported Suite v3 frames) and FCD-VIS1 (found/missed dump, FCD_VIS_DIR).

FCD-VIS1, per method and scene: magic, u32 steps, then per step:
u32 emitted VT, u32 emitted EE, then four key lists (VT found, VT missed, EE found, EE missed),
each u32 n followed by n (u32 a, u32 b) pairs. VT keys are (vertex, face); EE keys are (edge lo, edge hi).
"Found" / "missed" use the scorer's critical (< 0.5 r) tie groups and 3-step window.
"""
import re
from pathlib import Path

import numpy as np


def read_frames(path):
    b = Path(path).read_bytes()
    assert b[:8] == b"FCD-FRM1"
    o = 8

    def u32(n=1):
        nonlocal o
        a = np.frombuffer(b, "<u4", n, o); o += 4 * n
        return a

    def f32(n=1):
        nonlocal o
        a = np.frombuffer(b, "<f4", n, o); o += 4 * n
        return a

    scenes = {}
    for _ in range(int(u32()[0])):
        ln = int(u32()[0]); name = b[o:o + ln].decode(); o += ln
        nv, nf, ne, ns = (int(x) for x in u32(4))
        r = float(f32()[0])
        rest = f32(3 * nv).reshape(nv, 3)
        faces = u32(3 * nf).reshape(nf, 3).astype(np.int64)
        edges = u32(2 * ne).reshape(ne, 2).astype(np.int64)
        frames = f32(3 * nv * ns).reshape(ns, nv, 3)
        scenes[name] = dict(name=name, radius=r, rest=rest, faces=faces, edges=edges, frames=frames)
    return scenes


def read_vis(path):
    b = Path(path).read_bytes()
    assert b[:8] == b"FCD-VIS1"
    o = 8
    ns = int(np.frombuffer(b, "<u4", 1, o)[0]); o += 4
    steps = []
    for _ in range(ns):
        evt, eee = (int(x) for x in np.frombuffer(b, "<u4", 2, o)); o += 8
        lists = []
        for _ in range(4):
            n = int(np.frombuffer(b, "<u4", 1, o)[0]); o += 4
            lists.append(np.frombuffer(b, "<u4", 2 * n, o).reshape(n, 2).astype(np.int64)); o += 8 * n
        steps.append(dict(emitted_vt=evt, emitted_ee=eee, vt_found=lists[0], vt_missed=lists[1],
                          ee_found=lists[2], ee_missed=lists[3]))
    assert o == len(b), (o, len(b))
    return steps


def vis_name(scene, label):
    return re.sub(r"[^0-9A-Za-z]", "_", f"{scene}__{label}") + ".vis"


def closest_point_triangle(p, a, b, c):
    """Vectorised closest point on triangles abc to points p (Ericson, RTCD 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
    bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = p - c; d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    v = vb / den; w = vc / den
    out = a + ab * v[:, None] + ac * w[:, None]
    # regions
    m = (d1 <= 0) & (d2 <= 0); out[m] = a[m]
    m = (d3 >= 0) & (d4 <= d3); out[m] = b[m]
    m = (d6 >= 0) & (d5 <= d6); out[m] = c[m]
    t = d1 / np.where(d1 - d3 == 0, 1e-30, d1 - d3)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0) & ~((d1 <= 0) & (d2 <= 0)) & ~((d3 >= 0) & (d4 <= d3))
    out[m] = (a + ab * t[:, None])[m]
    t = d2 / np.where(d2 - d6 == 0, 1e-30, d2 - d6)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0) & ~((d1 <= 0) & (d2 <= 0)) & ~((d6 >= 0) & (d5 <= d6))
    out[m] = (a + ac * t[:, None])[m]
    t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1e-30, (d4 - d3) + (d5 - d6))
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0) & ~((d3 >= 0) & (d4 <= d3)) & ~((d6 >= 0) & (d5 <= d6))
    out[m] = (b + (c - b) * t[:, None])[m]
    return out


def closest_segment_segment(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(1); e = (d2 * d2).sum(1); f = (d2 * r).sum(1)
    c = (d1 * r).sum(1); bb = (d1 * d2).sum(1)
    den = a * e - bb * bb
    s = np.where(den > 1e-20, np.clip((bb * f - c * e) / np.where(den > 1e-20, den, 1), 0, 1), 0.0)
    t = (bb * s + f) / np.where(e > 1e-20, e, 1)
    t2 = np.clip(t, 0, 1)
    s = np.where(t < 0, np.clip(-c / np.where(a > 1e-20, a, 1), 0, 1), np.where(t > 1, np.clip((bb - c) / np.where(a > 1e-20, a, 1), 0, 1), s))
    return p1 + d1 * s[:, None], p2 + d2 * t2[:, None]


def vt_segments(X, faces, keys):
    if len(keys) == 0:
        return np.zeros((0, 2, 3))
    p = X[keys[:, 0]]; f = faces[keys[:, 1]]
    q = closest_point_triangle(p, X[f[:, 0]], X[f[:, 1]], X[f[:, 2]])
    return np.stack([p, q], 1)


def ee_segments(X, edges, keys):
    if len(keys) == 0:
        return np.zeros((0, 2, 3))
    e0 = edges[keys[:, 0]]; e1 = edges[keys[:, 1]]
    a, b = closest_segment_segment(X[e0[:, 0]], X[e0[:, 1]], X[e1[:, 0]], X[e1[:, 1]])
    return np.stack([a, b], 1)
