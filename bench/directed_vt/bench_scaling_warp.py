#!/usr/bin/env python3
"""Multi-environment scaling benchmark: Directed FCD (BVH8 / Meshlet-kNN) vs. Warp BVH & HashGrid.

Runs the exact same synthetic directed point-to-surface trajectory as
`cuda/bench/directed_vt.cpp` (2,025 target vertices / 3,872 faces, 6,400 external probes,
r = 6 mm, 24 substeps, sub-CFL ~0.06r/step) across W in {1, 4, 16, 32, 64, 128, 256, 512, 1024}
worlds on CUDA, comparing:
  - fcd_directed_meshlet_mask : FCD directed Meshlet-kNN (s=6, Top-4) + 2r coarse-AABB mask
  - fcd_directed_meshlet      : FCD directed Meshlet-kNN (s=6, Top-4)
  - fcd_directed_bvh8         : FCD directed BVH8 (world-local, VT-only, Top-4)
  - fcd_general_bvh8          : FCD general self-collision BVH8 (mega-mesh, right-sized tail)
  - warp_bvh_per_world        : Warp Mesh BVH (per-world refit, CUDA Graph, Top-1)
  - warp_bvh_per_world_mask   : Warp Mesh BVH (per-world refit, CUDA Graph, Top-1) + mask
  - warp_bvh_packed           : Warp Mesh BVH (packed single-refit, CUDA Graph, Top-1)
  - warp_bvh_packed_mask      : Warp Mesh BVH (packed single-refit, CUDA Graph, Top-1) + mask
  - warp_hashgrid             : Warp HashGrid (batched centroid search, Top-1, non-aliasing pitch)
  - warp_hashgrid_mask        : Warp HashGrid (batched centroid search, Top-1) + mask

Outputs CSV to stdout (or --out path) for paper/figures/src/plot_directed_vt_scaling.py.
"""

from __future__ import annotations

import argparse
import ctypes as C
import gc
import math
import sys
from pathlib import Path

import numpy as np
import warp as wp

GRID_N = 45
PROBE_N = 80
SHEET_LEN = 0.20
QUERY_RADIUS = 0.006
NUM_STEPS = 24
WARMUP_REPEATS = 1
TIMED_REPEATS = 5
MOTION_SCALE = 0.35
WORLDS_LIST = [1, 4, 16, 32, 64, 128, 256, 512, 1024]
# Non-aliasing world pitch for packed Warp baselines: target is 0.20 m wide so 0.25 m gives
# 50 mm (> 5x search_r) separation while avoiding modulo-64/128 HashGrid cell-width resonance.
PACK_SPACING = 0.25


class _FcdConfig(C.Structure):
    _fields_ = [
        ("backend", C.c_int),
        ("query_radius", C.c_float),
        ("max_vt_pairs", C.c_uint32),
        ("max_ee_pairs", C.c_uint32),
        ("hash_stride", C.c_uint32),
        ("bvh_stride", C.c_uint32),
        ("meshlet_high_recall", C.c_uint32),
    ]


def load_fcd(lib_path: str):
    lib = C.CDLL(lib_path)
    p, u, f, i32 = C.c_void_p, C.c_uint32, C.c_float, C.c_int32

    def bind(name, res, *args):
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = list(args)

    bind("fcd_default_config", None, C.c_int, f, C.POINTER(_FcdConfig))
    bind("fcd_create", p, p, u, p, u, C.POINTER(_FcdConfig))
    bind("fcd_create_directed_vt", p, p, u, p, u, p, u, u, C.POINTER(_FcdConfig))
    bind("fcd_destroy", None, p)
    bind("fcd_reset", None, p)
    bind("fcd_get_pair_capacity", None, p, C.POINTER(u), C.POINTER(u))
    bind("fcd_cuda_set_device", i32, i32)
    bind("fcd_cuda_encode_detect", i32, p, p, f, p, p, p, p, p, u, u, p)
    bind("fcd_cuda_encode_directed_vt", i32, p, p, p, p, f, p, p, p, u, p)
    bind("fcd_cuda_encode_directed_vt_nearest", i32, p, p, p, p, f, p, p, p)
    return lib


def build_rest_scene(grid_n: int = GRID_N, probe_n: int = PROBE_N):
    dx_t = SHEET_LEN / (grid_n - 1)
    xs = np.arange(grid_n, dtype=np.float32) * dx_t - 0.5 * SHEET_LEN
    gx, gy = np.meshgrid(xs, xs, indexing="xy")
    target_rest = np.stack([gx.ravel(), gy.ravel(), np.zeros_like(gx.ravel())], axis=1).astype(np.float32)

    faces = []
    for j in range(grid_n - 1):
        for i in range(grid_n - 1):
            v00 = j * grid_n + i
            v10 = v00 + 1
            v01 = (j + 1) * grid_n + i
            v11 = v01 + 1
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
    faces = np.asarray(faces, dtype=np.uint32)

    dx_q = SHEET_LEN / (probe_n - 1)
    qx = np.arange(probe_n, dtype=np.float32) * dx_q - 0.5 * SHEET_LEN
    qgx, qgy = np.meshgrid(qx, qx, indexing="xy")
    qxf, qyf = qgx.ravel(), qgy.ravel()
    dome_z = 0.0020 + 2.2 * (qxf * qxf + qyf * qyf)
    query_rest = np.stack([qxf, qyf, dome_z], axis=1).astype(np.float32)
    return target_rest, faces, query_rest


def eval_step_positions(step: int, worlds: int, target_rest: np.ndarray, query_rest: np.ndarray):
    t = float(step) / float(NUM_STEPS)
    w_idx = np.arange(worlds, dtype=np.float32)
    phase = 0.15 * (w_idx % 17.0)
    ox = 0.5 * (w_idx % 32.0)
    oy = 0.5 * np.floor(w_idx / 32.0)
    wave_amp = 0.0018
    shear_x = 0.0040 * MOTION_SCALE * np.sin(2.0 * math.pi * t + phase)
    shear_y = 0.0030 * MOTION_SCALE * np.cos(2.0 * math.pi * t + phase)
    press_z = -0.0014 * t

    tx = target_rest[None, :, 0] + ox[:, None]
    ty = target_rest[None, :, 1] + oy[:, None]
    tz = wave_amp * np.sin(18.0 * target_rest[None, :, 0] + 2.0 * MOTION_SCALE * t + phase[:, None]) * np.cos(
        18.0 * target_rest[None, :, 1]
    )
    target = np.stack([tx, ty, tz], axis=-1).astype(np.float32)

    qx = query_rest[None, :, 0] + shear_x[:, None] + ox[:, None]
    qy = query_rest[None, :, 1] + shear_y[:, None] + oy[:, None]
    qz = np.broadcast_to(query_rest[None, :, 2] + press_z, qx.shape)
    query = np.stack([qx, qy, qz], axis=-1).astype(np.float32)

    coarse_z = wave_amp + 2.0 * QUERY_RADIUS
    mask_1w = (query_rest[:, 2] <= coarse_z).astype(np.uint8)
    mask = np.broadcast_to(mask_1w[None, :], (worlds, len(query_rest))).copy()
    return target, query, mask


@wp.func
def tri_dist_sq(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3) -> float:
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return wp.length_sq(ap)
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return wp.length_sq(bp)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return wp.length_sq(a + v * ab - p)
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return wp.length_sq(cp)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return wp.length_sq(a + w * ac - p)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return wp.length_sq(b + w * (c - b) - p)
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return wp.length_sq(a + ab * v + ac * w - p)


@wp.kernel
def warp_mesh_bvh_query(
    mesh_ids: wp.array[wp.uint64],
    queries: wp.array2d[wp.vec3],
    mask: wp.array2d[wp.uint8],
    use_mask: int,
    radius: float,
    out_face: wp.array2d[int],
):
    w, q = wp.tid()
    if use_mask != 0 and mask[w, q] == wp.uint8(0):
        out_face[w, q] = -1
        return
    p = queries[w, q]
    res = wp.mesh_query_point_no_sign(mesh_ids[w], p, radius)
    out_face[w, q] = res.face if res.result else -1


@wp.kernel
def pack_target_vertices(
    targets: wp.array2d[wp.vec3],
    side: int,
    spacing: float,
    packed_pts: wp.array[wp.vec3],
):
    w, v = wp.tid()
    nv = targets.shape[1]
    o = targets[w, 0]
    cell = wp.vec3(
        float(w % side) * spacing,
        float((w // side) % side) * spacing,
        float(w // (side * side)) * spacing,
    )
    packed_pts[w * nv + v] = (targets[w, v] - o) + cell


@wp.kernel
def warp_mesh_bvh_packed_query(
    mesh_id: wp.uint64,
    targets: wp.array2d[wp.vec3],
    queries: wp.array2d[wp.vec3],
    mask: wp.array2d[wp.uint8],
    use_mask: int,
    side: int,
    spacing: float,
    radius: float,
    out_face: wp.array2d[int],
):
    w, q = wp.tid()
    if use_mask != 0 and mask[w, q] == wp.uint8(0):
        out_face[w, q] = -1
        return
    o = targets[w, 0]
    cell = wp.vec3(
        float(w % side) * spacing,
        float((w // side) % side) * spacing,
        float(w // (side * side)) * spacing,
    )
    p_pack = (queries[w, q] - o) + cell
    res = wp.mesh_query_point_no_sign(mesh_id, p_pack, radius)
    out_face[w, q] = res.face if res.result else -1


@wp.kernel
def compute_packed_tri_centroids(
    targets: wp.array2d[wp.vec3],
    faces: wp.array[wp.vec3i],
    side: int,
    spacing: float,
    centroids: wp.array[wp.vec3],
):
    w, f = wp.tid()
    tri = faces[f]
    a = targets[w, tri[0]]
    b = targets[w, tri[1]]
    c = targets[w, tri[2]]
    o = targets[w, 0]
    cell = wp.vec3(
        float(w % side) * spacing,
        float((w // side) % side) * spacing,
        float(w // (side * side)) * spacing,
    )
    centroids[w * faces.shape[0] + f] = ((a + b + c) * (1.0 / 3.0) - o) + cell


@wp.kernel
def warp_hashgrid_query(
    grid: wp.uint64,
    targets: wp.array2d[wp.vec3],
    faces: wp.array[wp.vec3i],
    queries: wp.array2d[wp.vec3],
    mask: wp.array2d[wp.uint8],
    use_mask: int,
    side: int,
    spacing: float,
    search_r: float,
    radius_sq: float,
    out_face: wp.array2d[int],
):
    w, q = wp.tid()
    if use_mask != 0 and mask[w, q] == wp.uint8(0):
        out_face[w, q] = -1
        return
    p = queries[w, q]
    o = targets[w, 0]
    cell = wp.vec3(
        float(w % side) * spacing,
        float((w // side) % side) * spacing,
        float(w // (side * side)) * spacing,
    )
    p_pack = (p - o) + cell
    nf = faces.shape[0]
    best_d2 = radius_sq
    best_f = int(-1)
    query = wp.hash_grid_query(grid, p_pack, search_r)
    idx = int(0)
    while wp.hash_grid_query_next(query, idx):
        fw = idx // nf
        if fw == w:
            fl = idx - fw * nf
            tri = faces[fl]
            d2 = tri_dist_sq(targets[w, tri[0]], targets[w, tri[1]], targets[w, tri[2]], p)
            if d2 < best_d2:
                best_d2 = d2
                best_f = fl
    out_face[w, q] = best_f


@wp.kernel
def eval_face_dist2(
    targets: wp.array2d[wp.vec3],
    faces: wp.array[wp.vec3i],
    queries: wp.array2d[wp.vec3],
    hit_face: wp.array2d[int],
    radius_sq: float,
    out_dist2: wp.array2d[float],
):
    w, q = wp.tid()
    f = hit_face[w, q]
    if f < 0:
        out_dist2[w, q] = radius_sq
        return
    if f >= faces.shape[0]:
        out_dist2[w, q] = 1.0e30
        return
    tri = faces[f]
    out_dist2[w, q] = tri_dist_sq(targets[w, tri[0]], targets[w, tri[1]], targets[w, tri[2]], queries[w, q])


def vram_used_bytes() -> int:
    wp.synchronize()
    free_b, total_b = wp.get_device("cuda:0").free_memory, wp.get_device("cuda:0").total_memory
    return int(total_b - free_b)


def bench_fcd_directed(lib, backend_id: int, use_mask: bool, worlds: int, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat):
    dev = wp.get_device("cuda:0")
    cfg = _FcdConfig()
    lib.fcd_default_config(backend_id, QUERY_RADIUS, C.byref(cfg))
    lib.fcd_cuda_set_device(0)

    v_before = vram_used_bytes()
    det = lib.fcd_create_directed_vt(
        target_rest.ctypes.data, len(target_rest),
        faces.ctypes.data, len(faces),
        query_rest.ctypes.data, len(query_rest),
        worlds, C.byref(cfg),
    )
    if not det:
        raise RuntimeError(f"fcd_create_directed_vt failed (backend={backend_id}, W={worlds})")
    max_vt, max_ee = C.c_uint32(0), C.c_uint32(0)
    lib.fcd_get_pair_capacity(det, C.byref(max_vt), C.byref(max_ee))
    v_after = vram_used_bytes()
    vram_mib = max(0.0, (v_after - v_before) / (1024.0 * 1024.0))

    d_vt_q = wp.empty(int(max_vt.value), dtype=wp.uint32, device=dev)
    d_vt_f = wp.empty(int(max_vt.value), dtype=wp.uint32, device=dev)
    d_cnt = wp.zeros(2, dtype=wp.uint32, device=dev)
    stream = wp.Stream(dev)
    s_ptr = stream.cuda_stream

    for _ in range(WARMUP_REPEATS):
        lib.fcd_reset(det)
        for s in range(NUM_STEPS):
            m_ptr = d_masks_flat[s].ptr if use_mask else None
            lib.fcd_cuda_encode_directed_vt(det, d_targets[s].ptr, d_queries[s].ptr, m_ptr, QUERY_RADIUS, d_vt_q.ptr, d_vt_f.ptr, d_cnt.ptr, 0, s_ptr)
        wp.synchronize_stream(stream)

    ev0 = wp.Event(dev, enable_timing=True)
    ev1 = wp.Event(dev, enable_timing=True)
    times = []
    for _ in range(TIMED_REPEATS):
        lib.fcd_reset(det)
        wp.synchronize_stream(stream)
        stream.record_event(ev0)
        for s in range(NUM_STEPS):
            m_ptr = d_masks_flat[s].ptr if use_mask else None
            lib.fcd_cuda_encode_directed_vt(det, d_targets[s].ptr, d_queries[s].ptr, m_ptr, QUERY_RADIUS, d_vt_q.ptr, d_vt_f.ptr, d_cnt.ptr, 0, s_ptr)
        stream.record_event(ev1)
        wp.synchronize_stream(stream)
        times.append(wp.get_event_elapsed_time(ev0, ev1) / NUM_STEPS)

    ms = float(np.median(times))
    cnt = int(d_cnt.numpy()[0])
    lib.fcd_destroy(det)
    del d_vt_q, d_vt_f, d_cnt, stream
    gc.collect()
    return ms, vram_mib, cnt


def bench_fcd_directed_nearest(lib, backend_id: int, use_mask: bool, worlds: int, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat):
    dev = wp.get_device("cuda:0")
    q_cnt = len(query_rest)
    cfg = _FcdConfig()
    lib.fcd_default_config(backend_id, QUERY_RADIUS, C.byref(cfg))
    lib.fcd_cuda_set_device(0)

    v_before = vram_used_bytes()
    det = lib.fcd_create_directed_vt(
        target_rest.ctypes.data, len(target_rest),
        faces.ctypes.data, len(faces),
        query_rest.ctypes.data, q_cnt,
        worlds, C.byref(cfg),
    )
    if not det:
        raise RuntimeError(f"fcd_create_directed_vt failed (backend={backend_id}, W={worlds})")
    v_after = vram_used_bytes()
    vram_mib = max(0.0, (v_after - v_before) / (1024.0 * 1024.0))

    d_nearest_f = wp.empty(worlds * q_cnt, dtype=wp.int32, device=dev)
    stream = wp.Stream(dev)
    s_ptr = stream.cuda_stream

    for _ in range(WARMUP_REPEATS):
        lib.fcd_reset(det)
        for s in range(NUM_STEPS):
            m_ptr = d_masks_flat[s].ptr if use_mask else None
            rc = lib.fcd_cuda_encode_directed_vt_nearest(det, d_targets[s].ptr, d_queries[s].ptr, m_ptr, QUERY_RADIUS, d_nearest_f.ptr, None, s_ptr)
            if rc != 1:
                raise RuntimeError(f"fcd_cuda_encode_directed_vt_nearest failed (rc={rc})")
        wp.synchronize_stream(stream)

    ev0 = wp.Event(dev, enable_timing=True)
    ev1 = wp.Event(dev, enable_timing=True)
    times = []
    for _ in range(TIMED_REPEATS):
        lib.fcd_reset(det)
        wp.synchronize_stream(stream)
        stream.record_event(ev0)
        for s in range(NUM_STEPS):
            m_ptr = d_masks_flat[s].ptr if use_mask else None
            lib.fcd_cuda_encode_directed_vt_nearest(det, d_targets[s].ptr, d_queries[s].ptr, m_ptr, QUERY_RADIUS, d_nearest_f.ptr, None, s_ptr)
        stream.record_event(ev1)
        wp.synchronize_stream(stream)
        times.append(wp.get_event_elapsed_time(ev0, ev1) / NUM_STEPS)

    ms = float(np.median(times))
    cnt = int((d_nearest_f.numpy() >= 0).sum())
    lib.fcd_destroy(det)
    del d_nearest_f, stream
    gc.collect()
    return ms, vram_mib, cnt


def _make_general_detector(lib, chunk_w: int, target_rest, faces, query_rest, pack_spacing: float):
    v_cnt, f_cnt, q_cnt = len(target_rest), len(faces), len(query_rest)
    width = q_cnt + v_cnt
    side = int(math.ceil(chunk_w ** (1.0 / 3.0)))
    mega_rest = np.zeros((chunk_w, width, 3), dtype=np.float32)
    mega_faces = np.zeros((chunk_w, f_cnt, 3), dtype=np.uint32)
    for c in range(chunk_w):
        g = np.array([c % side, (c // side) % side, c // (side * side)], dtype=np.float32) * pack_spacing
        mega_rest[c, :q_cnt] = query_rest + g
        mega_rest[c, q_cnt:] = target_rest + g
        mega_faces[c] = faces + (c * width + q_cnt)

    cfg = _FcdConfig()
    lib.fcd_default_config(1, QUERY_RADIUS, C.byref(cfg))
    lib.fcd_cuda_set_device(0)
    det = lib.fcd_create(mega_rest.ctypes.data, chunk_w * width, mega_faces.ctypes.data, chunk_w * f_cnt, C.byref(cfg))
    if not det:
        raise RuntimeError(f"general fcd_create failed (chunk_w={chunk_w})")
    max_vt, max_ee = C.c_uint32(0), C.c_uint32(0)
    lib.fcd_get_pair_capacity(det, C.byref(max_vt), C.byref(max_ee))
    return det, int(max_vt.value), int(max_ee.value)


def bench_fcd_general_bvh8(lib, worlds: int, target_rest, faces, query_rest, h_targets, h_queries):
    """Mega-mesh general self-collision BVH8 with exact right-sized tail chunk (no world evaluated twice)."""
    dev = wp.get_device("cuda:0")
    v_cnt, q_cnt = len(target_rest), len(query_rest)
    width = q_cnt + v_cnt
    chunk = min(worlds, max(1, 262144 // width))
    full_chunks = worlds // chunk
    tail = worlds % chunk
    pack_spacing = 0.60

    v_before = vram_used_bytes()
    det_full, max_vt, max_ee = _make_general_detector(lib, chunk, target_rest, faces, query_rest, pack_spacing)
    det_tail = None
    if tail > 0:
        det_tail, tail_vt, tail_ee = _make_general_detector(lib, tail, target_rest, faces, query_rest, pack_spacing)
        max_vt = max(max_vt, tail_vt)
        max_ee = max(max_ee, tail_ee)
    v_after = vram_used_bytes()
    vram_mib = max(0.0, (v_after - v_before) / (1024.0 * 1024.0))

    # Build non-overlapping chunk ranges covering every world 0..worlds-1 exactly once.
    chunk_specs = []
    for ch in range(full_chunks):
        chunk_specs.append((ch * chunk, chunk, det_full))
    if tail > 0:
        chunk_specs.append((full_chunks * chunk, tail, det_tail))

    d_packed = []
    for s in range(NUM_STEPS):
        step_chunks = []
        for w_start, cw, _ in chunk_specs:
            side = int(math.ceil(cw ** (1.0 / 3.0)))
            buf = np.empty((cw, width, 3), dtype=np.float32)
            for c in range(cw):
                w = w_start + c
                g = np.array([c % side, (c // side) % side, c // (side * side)], dtype=np.float32) * pack_spacing
                ox = h_targets[s][w, 0, 0] - target_rest[0, 0]
                oy = h_targets[s][w, 0, 1] - target_rest[0, 1]
                shift = np.array([-ox + g[0], -oy + g[1], g[2]], dtype=np.float32)
                buf[c, :q_cnt] = h_queries[s][w] + shift
                buf[c, q_cnt:] = h_targets[s][w] + shift
            step_chunks.append(wp.array(buf.reshape(-1, 3), dtype=wp.vec3, device=dev))
        d_packed.append(step_chunks)

    d_vt_v = wp.empty(max_vt, dtype=wp.uint32, device=dev)
    d_vt_f = wp.empty(max_vt, dtype=wp.uint32, device=dev)
    d_ee0 = wp.empty(max_ee, dtype=wp.uint32, device=dev)
    d_ee1 = wp.empty(max_ee, dtype=wp.uint32, device=dev)
    d_cnt = wp.zeros(2, dtype=wp.uint32, device=dev)
    stream = wp.Stream(dev)
    s_ptr = stream.cuda_stream

    def reset_dets():
        lib.fcd_reset(det_full)
        if det_tail:
            lib.fcd_reset(det_tail)

    for _ in range(WARMUP_REPEATS):
        reset_dets()
        for s in range(NUM_STEPS):
            for ch_idx, (_, _, det_ch) in enumerate(chunk_specs):
                lib.fcd_cuda_encode_detect(det_ch, d_packed[s][ch_idx].ptr, QUERY_RADIUS, d_vt_v.ptr, d_vt_f.ptr, d_ee0.ptr, d_ee1.ptr, d_cnt.ptr, 0, 0, s_ptr)
        wp.synchronize_stream(stream)

    ev0 = wp.Event(dev, enable_timing=True)
    ev1 = wp.Event(dev, enable_timing=True)
    times = []
    for _ in range(TIMED_REPEATS):
        reset_dets()
        wp.synchronize_stream(stream)
        stream.record_event(ev0)
        for s in range(NUM_STEPS):
            for ch_idx, (_, _, det_ch) in enumerate(chunk_specs):
                lib.fcd_cuda_encode_detect(det_ch, d_packed[s][ch_idx].ptr, QUERY_RADIUS, d_vt_v.ptr, d_vt_f.ptr, d_ee0.ptr, d_ee1.ptr, d_cnt.ptr, 0, 0, s_ptr)
        stream.record_event(ev1)
        wp.synchronize_stream(stream)
        times.append(wp.get_event_elapsed_time(ev0, ev1) / NUM_STEPS)

    ms = float(np.median(times))

    # Untimed validation pass on the final step summing VT counts across all chunks.
    total_vt_hits = 0
    for ch_idx, (_, _, det_ch) in enumerate(chunk_specs):
        lib.fcd_cuda_encode_detect(det_ch, d_packed[NUM_STEPS - 1][ch_idx].ptr, QUERY_RADIUS, d_vt_v.ptr, d_vt_f.ptr, d_ee0.ptr, d_ee1.ptr, d_cnt.ptr, 0, 0, s_ptr)
        wp.synchronize_stream(stream)
        total_vt_hits += int(d_cnt.numpy()[0])

    lib.fcd_destroy(det_full)
    if det_tail:
        lib.fcd_destroy(det_tail)
    del d_packed, d_vt_v, d_vt_f, d_ee0, d_ee1, d_cnt, stream
    gc.collect()
    return ms, vram_mib, total_vt_hits


def bench_warp_mesh_bvh_per_world(worlds: int, faces: np.ndarray, d_targets, d_queries, d_masks_2d, use_mask: bool):
    dev = wp.get_device("cuda:0")
    q_cnt = d_queries[0].shape[1]
    faces_flat = wp.array(faces.astype(np.int32).ravel(), dtype=int, device=dev)

    v_before = vram_used_bytes()
    mesh_pts = [wp.clone(d_targets[0][w]) for w in range(worlds)]
    meshes = [wp.Mesh(points=mesh_pts[w], indices=faces_flat) for w in range(worlds)]
    mesh_ids = wp.array([m.id for m in meshes], dtype=wp.uint64, device=dev)
    v_after = vram_used_bytes()
    vram_mib = max(0.0, (v_after - v_before) / (1024.0 * 1024.0))

    out_face = wp.empty((worlds, q_cnt), dtype=int, device=dev)
    stream = wp.Stream(dev)
    mask_flag = 1 if use_mask else 0

    def run_step(s: int):
        for w in range(worlds):
            wp.copy(mesh_pts[w], d_targets[s][w])
            meshes[w].refit()
        wp.launch(
            warp_mesh_bvh_query,
            dim=(worlds, q_cnt),
            inputs=[mesh_ids, d_queries[s], d_masks_2d[s], mask_flag, QUERY_RADIUS, out_face],
            device=dev,
        )

    with wp.ScopedStream(stream):
        run_step(0)
        wp.synchronize_stream(stream)
        graphs = []
        for s in range(NUM_STEPS):
            with wp.ScopedCapture(device=dev, stream=stream) as cap:
                run_step(s)
            graphs.append(cap.graph)
        wp.synchronize_stream(stream)

        for _ in range(WARMUP_REPEATS):
            for g in graphs:
                wp.capture_launch(g)
            wp.synchronize_stream(stream)

        ev0 = wp.Event(dev, enable_timing=True)
        ev1 = wp.Event(dev, enable_timing=True)
        times = []
        for _ in range(TIMED_REPEATS):
            stream.record_event(ev0)
            for g in graphs:
                wp.capture_launch(g)
            stream.record_event(ev1)
            wp.synchronize_stream(stream)
            times.append(wp.get_event_elapsed_time(ev0, ev1) / NUM_STEPS)

    ms = float(np.median(times))
    cnt = int((out_face.numpy() >= 0).sum())
    del graphs, meshes, mesh_pts, mesh_ids, out_face, faces_flat, stream
    gc.collect()
    return ms, vram_mib, cnt


def bench_warp_mesh_bvh_packed(worlds: int, faces: np.ndarray, d_targets, d_queries, d_masks_2d, use_mask: bool, spacing: float = PACK_SPACING):
    """Single packed wp.Mesh containing all W separated worlds (1 refit/step, CUDA Graph captured, no timed atomics)."""
    dev = wp.get_device("cuda:0")
    v_cnt = d_targets[0].shape[1]
    f_cnt = len(faces)
    q_cnt = d_queries[0].shape[1]
    side = int(math.ceil(worlds ** (1.0 / 3.0)))

    offsets = (np.arange(worlds, dtype=np.int32) * v_cnt)[:, None, None]
    packed_faces_np = (faces.astype(np.int32)[None, :, :] + offsets).ravel()
    packed_faces = wp.array(packed_faces_np, dtype=int, device=dev)

    v_before = vram_used_bytes()
    packed_pts = wp.empty(worlds * v_cnt, dtype=wp.vec3, device=dev)
    wp.launch(pack_target_vertices, dim=(worlds, v_cnt), inputs=[d_targets[0], side, spacing, packed_pts], device=dev)
    wp.synchronize()
    mesh = wp.Mesh(points=packed_pts, indices=packed_faces)
    v_after = vram_used_bytes()
    vram_mib = max(0.0, (v_after - v_before) / (1024.0 * 1024.0))

    out_face = wp.empty((worlds, q_cnt), dtype=int, device=dev)
    stream = wp.Stream(dev)
    mask_flag = 1 if use_mask else 0

    def run_step(s: int):
        wp.launch(pack_target_vertices, dim=(worlds, v_cnt), inputs=[d_targets[s], side, spacing, packed_pts], device=dev)
        mesh.refit()
        wp.launch(
            warp_mesh_bvh_packed_query,
            dim=(worlds, q_cnt),
            inputs=[mesh.id, d_targets[s], d_queries[s], d_masks_2d[s], mask_flag, side, spacing, QUERY_RADIUS, out_face],
            device=dev,
        )

    with wp.ScopedStream(stream):
        run_step(0)
        wp.synchronize_stream(stream)
        graphs = []
        for s in range(NUM_STEPS):
            with wp.ScopedCapture(device=dev, stream=stream) as cap:
                run_step(s)
            graphs.append(cap.graph)
        wp.synchronize_stream(stream)

        for _ in range(WARMUP_REPEATS):
            for g in graphs:
                wp.capture_launch(g)
            wp.synchronize_stream(stream)

        ev0 = wp.Event(dev, enable_timing=True)
        ev1 = wp.Event(dev, enable_timing=True)
        times = []
        for _ in range(TIMED_REPEATS):
            stream.record_event(ev0)
            for g in graphs:
                wp.capture_launch(g)
            stream.record_event(ev1)
            wp.synchronize_stream(stream)
            times.append(wp.get_event_elapsed_time(ev0, ev1) / NUM_STEPS)

    ms = float(np.median(times))
    out_np = out_face.numpy()
    hit_mask = out_np >= 0
    cnt = int(hit_mask.sum())
    # Untimed cross-world validation on final step.
    if cnt > 0:
        w_expected = np.broadcast_to(np.arange(worlds, dtype=np.int32)[:, None], out_np.shape)
        bad = int(((out_np[hit_mask] // f_cnt) != w_expected[hit_mask]).sum())
        if bad != 0:
            raise RuntimeError(f"warp_bvh_packed had {bad} cross-world hits (spacing={spacing}, W={worlds})")
    del graphs, mesh, packed_pts, packed_faces, out_face, stream
    gc.collect()
    return ms, vram_mib, cnt


def bench_warp_hashgrid(worlds: int, faces: np.ndarray, d_targets, d_queries, d_masks_2d, use_mask: bool, spacing: float = PACK_SPACING, grid_n: int = GRID_N):
    dev = wp.get_device("cuda:0")
    f_cnt = len(faces)
    q_cnt = d_queries[0].shape[1]
    faces_wp = wp.array(faces.astype(np.int32), dtype=wp.vec3i, device=dev)
    side = int(math.ceil(worlds ** (1.0 / 3.0)))
    max_tri_r = (SHEET_LEN / (grid_n - 1)) * 0.75
    search_r = QUERY_RADIUS + max_tri_r
    dim = 64 if worlds <= 32 else 128

    v_before = vram_used_bytes()
    grid = wp.HashGrid(dim, dim, dim, device=dev)
    centroids = wp.empty(worlds * f_cnt, dtype=wp.vec3, device=dev)
    wp.launch(compute_packed_tri_centroids, dim=(worlds, f_cnt), inputs=[d_targets[0], faces_wp, side, spacing, centroids], device=dev)
    grid.build(centroids, radius=search_r)
    wp.synchronize()
    v_after = vram_used_bytes()
    vram_mib = max(0.0, (v_after - v_before) / (1024.0 * 1024.0))

    out_face = wp.empty((worlds, q_cnt), dtype=int, device=dev)
    stream = wp.Stream(dev)
    mask_flag = 1 if use_mask else 0

    with wp.ScopedStream(stream):
        def run_step(s: int):
            wp.launch(compute_packed_tri_centroids, dim=(worlds, f_cnt), inputs=[d_targets[s], faces_wp, side, spacing, centroids], device=dev)
            grid.build(centroids, radius=search_r)
            wp.launch(
                warp_hashgrid_query,
                dim=(worlds, q_cnt),
                inputs=[grid.id, d_targets[s], faces_wp, d_queries[s], d_masks_2d[s], mask_flag, side, spacing, search_r, QUERY_RADIUS * QUERY_RADIUS, out_face],
                device=dev,
            )

        for _ in range(WARMUP_REPEATS):
            for s in range(NUM_STEPS):
                run_step(s)
            wp.synchronize_stream(stream)

        ev0 = wp.Event(dev, enable_timing=True)
        ev1 = wp.Event(dev, enable_timing=True)
        times = []
        for _ in range(TIMED_REPEATS):
            stream.record_event(ev0)
            for s in range(NUM_STEPS):
                run_step(s)
            stream.record_event(ev1)
            wp.synchronize_stream(stream)
            times.append(wp.get_event_elapsed_time(ev0, ev1) / NUM_STEPS)

    ms = float(np.median(times))
    cnt = int((out_face.numpy() >= 0).sum())
    del grid, centroids, out_face, faces_wp, stream
    gc.collect()
    return ms, vram_mib, cnt


def verify_top1_per_probe_cycle(lib, worlds: int, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat, d_masks_2d):
    """Untimed per-probe Top-1 oracle check over steps 18..23 (one full s=6 discovery/reuse cycle)."""
    dev = wp.get_device("cuda:0")
    q_cnt = len(query_rest)
    r2 = QUERY_RADIUS * QUERY_RADIUS
    tol = 1e-5 * r2
    faces_flat = wp.array(faces.astype(np.int32).ravel(), dtype=int, device=dev)
    faces_wp = wp.array(faces.astype(np.int32), dtype=wp.vec3i, device=dev)
    mesh_pts = [wp.clone(d_targets[0][w]) for w in range(worlds)]
    meshes = [wp.Mesh(points=mesh_pts[w], indices=faces_flat) for w in range(worlds)]
    mesh_ids = wp.array([m.id for m in meshes], dtype=wp.uint64, device=dev)
    ref_face = wp.empty((worlds, q_cnt), dtype=int, device=dev)
    ref_d2 = wp.empty((worlds, q_cnt), dtype=float, device=dev)
    fcd_face = wp.empty((worlds, q_cnt), dtype=wp.int32, device=dev)
    fcd_d2 = wp.empty(worlds * q_cnt, dtype=wp.float32, device=dev)
    actual_d2 = wp.empty((worlds, q_cnt), dtype=float, device=dev)
    stream = wp.Stream(dev)
    s_ptr = stream.cuda_stream

    # Precompute exact per-probe reference (hit/miss + exact d2) for steps 18..23.
    ref_steps = {}
    for s in range(18, NUM_STEPS):
        for w in range(worlds):
            wp.copy(mesh_pts[w], d_targets[s][w])
            meshes[w].refit()
        wp.launch(warp_mesh_bvh_query, dim=(worlds, q_cnt), inputs=[mesh_ids, d_queries[s], d_masks_2d[s], 0, QUERY_RADIUS, ref_face], device=dev)
        wp.launch(eval_face_dist2, dim=(worlds, q_cnt), inputs=[d_targets[s], faces_wp, d_queries[s], ref_face, r2, ref_d2], device=dev)
        wp.synchronize()
        ref_steps[s] = (ref_face.numpy().ravel().copy(), ref_d2.numpy().ravel().copy())

    for label, bid, use_mask, require_exact in [
        ("fcd_directed_bvh8_top1",         1, False, True),
        ("fcd_directed_bvh8_top1_mask",    1, True,  True),
        ("fcd_directed_meshlet_top1",      3, False, False),
        ("fcd_directed_meshlet_top1_mask", 3, True,  False),
    ]:
        cfg = _FcdConfig()
        lib.fcd_default_config(bid, QUERY_RADIUS, C.byref(cfg))
        lib.fcd_cuda_set_device(0)
        det = lib.fcd_create_directed_vt(target_rest.ctypes.data, len(target_rest), faces.ctypes.data, len(faces), query_rest.ctypes.data, q_cnt, worlds, C.byref(cfg))
        lib.fcd_reset(det)
        total_ref_hits = 0
        matched_hits = 0
        mismatches = 0
        for s in range(NUM_STEPS):
            m_ptr = d_masks_flat[s].ptr if use_mask else None
            lib.fcd_cuda_encode_directed_vt_nearest(det, d_targets[s].ptr, d_queries[s].ptr, m_ptr, QUERY_RADIUS, fcd_face.ptr, fcd_d2.ptr, s_ptr)
            if s >= 18:
                wp.synchronize_stream(stream)
                # Independently recompute exact squared distance to FCD's returned face ID.
                wp.launch(eval_face_dist2, dim=(worlds, q_cnt), inputs=[d_targets[s], faces_wp, d_queries[s], fcd_face, r2, actual_d2], device=dev)
                wp.synchronize()
                gf = fcd_face.numpy().ravel()
                gd2 = fcd_d2.numpy()
                ad2 = actual_d2.numpy().ravel()
                rf, rd2 = ref_steps[s]
                ref_hit = rf >= 0
                valid_face = (gf >= 0) & (gf < len(faces))
                got_hit = valid_face
                total_ref_hits += int(ref_hit.sum())
                # Verify both the returned face ID (ad2 vs rd2) and FCD's reported distance (gd2 vs ad2).
                d_face_err = np.abs(np.sqrt(np.maximum(ad2, 0.0)) - np.sqrt(np.maximum(rd2, 0.0)))
                d_rep_err = np.abs(np.sqrt(np.maximum(gd2, 0.0)) - np.sqrt(np.maximum(ad2, 0.0)))
                ok_hit = ref_hit & got_hit & (d_face_err <= 2e-6) & (d_rep_err <= 2e-6)
                ok_miss = (~ref_hit) & (gf == -1) & (np.abs(gd2 - r2) <= 1e-5 * r2)
                # Allow 1-ULP boundary flips strictly at d == r (within 2 um of QUERY_RADIUS).
                ok_boundary = (
                    (ref_hit != got_hit)
                    & ((gf == -1) | valid_face)
                    & (np.abs(np.sqrt(np.maximum(rd2, 0.0)) - QUERY_RADIUS) <= 2e-6)
                    & (np.abs(np.sqrt(np.maximum(ad2, 0.0)) - QUERY_RADIUS) <= 2e-6)
                    & (d_rep_err <= 2e-6)
                )
                matched_hits += int((ok_hit | (ref_hit & ok_boundary)).sum())
                mismatches += int((~(ok_hit | ok_miss | ok_boundary)).sum())
        recall = 100.0 * matched_hits / max(1, total_ref_hits)
        print(f"  [oracle W={worlds} steps 18..23] {label:30s}: per-probe recall={recall:6.3f}% (mismatches={mismatches})", file=sys.stderr, flush=True)
        lib.fcd_destroy(det)
        if require_exact and mismatches != 0:
            raise RuntimeError(f"Exact BVH8 Top-1 per-probe mismatch at W={worlds} ({label}): {mismatches} mismatches")

    del meshes, mesh_pts, mesh_ids, faces_flat, faces_wp, ref_face, ref_d2, fcd_face, fcd_d2, actual_d2, stream
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=".build/cuda/libFastCollisionCUDA.so")
    ap.add_argument("--out", default="")
    ap.add_argument("--grid-n", type=int, default=GRID_N, help="Target surface grid size N (N^2 verts, 2(N-1)^2 tris)")
    ap.add_argument("--probe-n", type=int, default=PROBE_N, help="External probe grid size P (P^2 probes/world)")
    ap.add_argument("--worlds", type=int, nargs="+", default=WORLDS_LIST, help="World counts to sweep")
    ap.add_argument("--skip-general", action="store_true", help="Skip general mega-mesh BVH8 and per-world Warp BVH")
    ap.add_argument("--spacing", type=float, default=PACK_SPACING, help="World pitch (m) for packed Warp baselines")
    ap.add_argument("--spacing-sweep", action="store_true", help="Also run W=1024 HashGrid spacing check over 0.25/0.37/0.60 m")
    args = ap.parse_args()

    wp.init()
    dev = wp.get_device("cuda:0")
    lib = load_fcd(str(Path(args.lib).resolve()))
    target_rest, faces, query_rest = build_rest_scene(args.grid_n, args.probe_n)

    max_tri_r = (SHEET_LEN / (args.grid_n - 1)) * 0.75
    search_r = QUERY_RADIUS + max_tri_r
    print(
        f"# Warp {wp.__version__} | GPU: {dev.name} | target={len(target_rest)}v/{len(faces)}f | probes={len(query_rest)} | "
        f"packed spacing={args.spacing:.3f} m | HashGrid search_r={search_r*1e3:.3f} mm (dim=64 for W<=32, 128 for W>32)",
        file=sys.stderr,
        flush=True,
    )

    lines = ["method,worlds,batch_ms,us_per_world,world_steps_per_s,vram_mib,last_hits"]
    for W in args.worlds:
        print(f"=== W={W} ===", file=sys.stderr, flush=True)
        h_targets, h_queries = [], []
        d_targets, d_queries, d_masks_flat, d_masks_2d = [], [], [], []
        for s in range(NUM_STEPS):
            t, q, m = eval_step_positions(s, W, target_rest, query_rest)
            h_targets.append(t)
            h_queries.append(q)
            d_targets.append(wp.array(t, dtype=wp.vec3, device=dev))
            d_queries.append(wp.array(q, dtype=wp.vec3, device=dev))
            d_masks_flat.append(wp.array(m.ravel(), dtype=wp.uint8, device=dev))
            d_masks_2d.append(wp.array(m, dtype=wp.uint8, device=dev))
        wp.synchronize()

        runs = [
            ("fcd_directed_meshlet_top1_mask", lambda: bench_fcd_directed_nearest(lib, 3, True,  W, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat)),
            ("fcd_directed_meshlet_top1",      lambda: bench_fcd_directed_nearest(lib, 3, False, W, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat)),
            ("fcd_directed_bvh8_top1_mask",    lambda: bench_fcd_directed_nearest(lib, 1, True,  W, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat)),
            ("fcd_directed_bvh8_top1",         lambda: bench_fcd_directed_nearest(lib, 1, False, W, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat)),
            ("fcd_directed_meshlet_mask",      lambda: bench_fcd_directed(lib, 3, True,  W, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat)),
            ("fcd_directed_meshlet",           lambda: bench_fcd_directed(lib, 3, False, W, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat)),
            ("fcd_directed_bvh8",              lambda: bench_fcd_directed(lib, 1, False, W, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat)),
        ]
        if not args.skip_general:
            runs.extend([
                ("fcd_general_bvh8",        lambda: bench_fcd_general_bvh8(lib, W, target_rest, faces, query_rest, h_targets, h_queries)),
                ("warp_bvh_per_world",      lambda: bench_warp_mesh_bvh_per_world(W, faces, d_targets, d_queries, d_masks_2d, False)),
                ("warp_bvh_per_world_mask", lambda: bench_warp_mesh_bvh_per_world(W, faces, d_targets, d_queries, d_masks_2d, True)),
            ])
        runs.extend([
            ("warp_bvh_packed",             lambda: bench_warp_mesh_bvh_packed(W, faces, d_targets, d_queries, d_masks_2d, False, args.spacing)),
            ("warp_bvh_packed_mask",        lambda: bench_warp_mesh_bvh_packed(W, faces, d_targets, d_queries, d_masks_2d, True,  args.spacing)),
            ("warp_hashgrid",               lambda: bench_warp_hashgrid(W, faces, d_targets, d_queries, d_masks_2d, False, args.spacing, args.grid_n)),
            ("warp_hashgrid_mask",          lambda: bench_warp_hashgrid(W, faces, d_targets, d_queries, d_masks_2d, True,  args.spacing, args.grid_n)),
        ])
        hit_map = {}
        for name, fn in runs:
            ms, vram, hits = fn()
            hit_map[name] = hits
            us_w = ms * 1000.0 / W
            wps = W * 1000.0 / ms
            row = f"{name},{W},{ms:.4f},{us_w:.3f},{wps:.1f},{vram:.1f},{hits}"
            lines.append(row)
            print(f"  {name:30s}: {ms:7.3f} ms/step ({us_w:6.2f} us/w, {wps/1e3:7.1f}k w-steps/s, {vram:6.1f} MiB, hits={hits})", file=sys.stderr, flush=True)

        # Verify Top-1 hit counts: exact match in original coordinates (FCD BVH8 vs Warp HashGrid / per-world BVH),
        # and <= 1e-4 relative float32 boundary ULP tolerance for packed-coordinate Warp BVH.
        ref_hits = hit_map["warp_hashgrid"]
        for wname in ("fcd_directed_bvh8_top1", "fcd_directed_bvh8_top1_mask", "warp_hashgrid_mask"):
            if hit_map[wname] != ref_hits:
                raise RuntimeError(f"Hit mismatch at W={W}: {wname}={hit_map[wname]} vs warp_hashgrid={ref_hits}")
        for wname in ("warp_bvh_packed", "warp_bvh_packed_mask"):
            if abs(hit_map[wname] - ref_hits) > max(5, int(1e-4 * ref_hits)):
                raise RuntimeError(f"Hit mismatch at W={W}: {wname}={hit_map[wname]} vs warp_hashgrid={ref_hits}")
        if not args.skip_general:
            for wname in ("warp_bvh_per_world", "warp_bvh_per_world_mask"):
                if hit_map[wname] != ref_hits:
                    raise RuntimeError(f"Hit mismatch at W={W}: {wname}={hit_map[wname]} vs warp_hashgrid={ref_hits}")

        # Full s=6 discovery/reuse cycle per-probe oracle verification at W=1 and W=32.
        if W in (1, 32):
            verify_top1_per_probe_cycle(lib, W, target_rest, faces, query_rest, d_targets, d_queries, d_masks_flat, d_masks_2d)

        if args.spacing_sweep and W == 1024:
            print("=== HashGrid spacing sensitivity at W=1024 (unmasked) ===", file=sys.stderr, flush=True)
            for sp in (0.25, 0.37, 0.60):
                ms_sp, vram_sp, hits_sp = bench_warp_hashgrid(W, faces, d_targets, d_queries, d_masks_2d, False, sp, args.grid_n)
                wps_sp = W * 1000.0 / ms_sp
                print(f"  spacing={sp:.2f} m: {ms_sp:7.3f} ms/step ({wps_sp/1e3:7.1f}k w-steps/s, hits={hits_sp})", file=sys.stderr, flush=True)
                if hits_sp != ref_hits:
                    raise RuntimeError(f"Spacing {sp} hit mismatch: {hits_sp} vs {ref_hits}")

        del d_targets, d_queries, d_masks_flat, d_masks_2d, h_targets, h_queries
        gc.collect()

    csv_text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(csv_text)
    print(csv_text, end="")


if __name__ == "__main__":
    main()
