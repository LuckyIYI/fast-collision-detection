"""Native Warp Signed Transport self-collision detector (Top-4 and Top-8, VT + EE).

Pure Warp implementation with no dependency on compiled CUDA libraries.
Builds a 3-level directional bitmask hierarchy (fine -> bands -> outer) over
spatially ordered primitives and evaluates exact current-pose per-owner Top-K
with deterministic (dist^2, original_target_id) tie-breaking and optional
previous-ID reuse. Supports CUDA Graph capture and replay.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from warp_collision_base import (
    CREASE_SQUARED,
    Rings,
    accepts,
    build_topology,
    load_ring,
    ring_contains,
    validate_radius,
)
from warp_geometry import edge_distance_squared, triangle_distance_squared, vec8f, vec8i

wp.set_module_options({"enable_backward": False, "fast_math": False, "block_dim": 128, "default_grid_stride": False})


@wp.func
def ctz32(x: wp.uint32) -> int:
    n = int(0)
    v = x
    if (v & wp.uint32(0x0000FFFF)) == wp.uint32(0):
        n += 16
        v = v >> wp.uint32(16)
    if (v & wp.uint32(0x000000FF)) == wp.uint32(0):
        n += 8
        v = v >> wp.uint32(8)
    if (v & wp.uint32(0x0000000F)) == wp.uint32(0):
        n += 4
        v = v >> wp.uint32(4)
    if (v & wp.uint32(0x00000003)) == wp.uint32(0):
        n += 2
        v = v >> wp.uint32(2)
    if (v & wp.uint32(0x00000001)) == wp.uint32(0):
        n += 1
    return n


@wp.func
def bin32(val: float, origin: float, scale: float) -> int:
    return int(wp.clamp((val - origin) * scale, 0.0, 31.0))


@wp.func
def is_finite_vec3(p: wp.vec3) -> bool:
    return wp.isfinite(p[0]) and wp.isfinite(p[1]) and wp.isfinite(p[2])


@wp.func
def support_mask(
    g: int,
    origins: wp.array[wp.vec4],
    uppers: wp.array[wp.vec4],
    scales: wp.array[wp.vec4],
    masks_x: wp.array2d[wp.uint32],
    masks_y: wp.array2d[wp.uint32],
    masks_z: wp.array2d[wp.uint32],
    masks_c: wp.array2d[wp.uint32],
    q_lo: wp.vec3,
    q_hi: wp.vec3,
    owner_orig: int,
    limit: float,
    is_edge: int,
) -> wp.uint32:
    org = origins[g]
    upp = uppers[g]
    scl = scales[g]
    gx = wp.max(wp.max(org[0] - q_hi[0], q_lo[0] - upp[0]), 0.0)
    gy = wp.max(wp.max(org[1] - q_hi[1], q_lo[1] - upp[1]), 0.0)
    gz = wp.max(wp.max(org[2] - q_hi[2], q_lo[2] - upp[2]), 0.0)
    dx = gx * gx
    dy = gy * gy
    dz = gz * gz
    bound = limit * 1.00004 + 1.0e-15
    if dx + dy + dz > bound:
        return wp.uint32(0)
    if is_edge != 0 and upp[3] <= float(owner_orig):
        return wp.uint32(0)
    rx = wp.sqrt(wp.max(0.0, bound - (dy + dz))) + 1.0e-8
    ry = wp.sqrt(wp.max(0.0, bound - (dz + dx))) + 1.0e-8
    rz = wp.sqrt(wp.max(0.0, bound - (dx + dy))) + 1.0e-8
    ax = bin32(q_hi[0] + rx, org[0], scl[0])
    ay = bin32(q_hi[1] + ry, org[1], scl[1])
    az = bin32(q_hi[2] + rz, org[2], scl[2])
    bx = bin32(q_lo[0] - rx, org[0], scl[0])
    by = bin32(q_lo[1] - ry, org[1], scl[1])
    bz = bin32(q_lo[2] - rz, org[2], scl[2])
    m = (
        masks_x[g, ax]
        & masks_y[g, ay]
        & masks_z[g, az]
        & masks_x[g, 32 + bx]
        & masks_y[g, 32 + by]
        & masks_z[g, 32 + bz]
    )
    if is_edge != 0:
        bw = bin32(float(owner_orig + 1), org[3], scl[3])
        m = m & masks_c[g, bw]
    return m


@wp.func
def insert_k4_det(
    mat_ids: wp.vec4i,
    orig_ids: wp.vec4i,
    dists: wp.vec4,
    cand_mat: int,
    cand_orig: int,
    cand_d2: float,
    radius2: float,
):
    if not (cand_d2 < radius2):
        return mat_ids, orig_ids, dists
    if cand_d2 > dists[3] or (cand_d2 == dists[3] and orig_ids[3] >= 0 and cand_orig >= orig_ids[3]):
        return mat_ids, orig_ids, dists
    cm = cand_mat
    co = cand_orig
    cd = cand_d2
    out_m = wp.vec4i(-1)
    out_o = wp.vec4i(-1)
    out_d = wp.vec4(radius2)
    for slot in range(4):
        so = orig_ids[slot]
        sd = dists[slot]
        better = (so < 0) or (cd < sd) or (cd == sd and co < so)
        out_m[slot] = wp.where(better, cm, mat_ids[slot])
        out_o[slot] = wp.where(better, co, so)
        out_d[slot] = wp.where(better, cd, sd)
        cm = wp.where(better, mat_ids[slot], cm)
        co = wp.where(better, so, co)
        cd = wp.where(better, sd, cd)
    return out_m, out_o, out_d


@wp.func
def insert_k8_det(
    mat_ids: vec8i,
    orig_ids: vec8i,
    dists: vec8f,
    cand_mat: int,
    cand_orig: int,
    cand_d2: float,
    radius2: float,
):
    if not (cand_d2 < radius2):
        return mat_ids, orig_ids, dists
    if cand_d2 > dists[7] or (cand_d2 == dists[7] and orig_ids[7] >= 0 and cand_orig >= orig_ids[7]):
        return mat_ids, orig_ids, dists
    cm = cand_mat
    co = cand_orig
    cd = cand_d2
    out_m = vec8i(-1)
    out_o = vec8i(-1)
    out_d = vec8f(radius2)
    for slot in range(8):
        so = orig_ids[slot]
        sd = dists[slot]
        better = (so < 0) or (cd < sd) or (cd == sd and co < so)
        out_m[slot] = wp.where(better, cm, mat_ids[slot])
        out_o[slot] = wp.where(better, co, so)
        out_d[slot] = wp.where(better, cd, sd)
        cm = wp.where(better, mat_ids[slot], cm)
        co = wp.where(better, so, co)
        cd = wp.where(better, sd, cd)
    return out_m, out_o, out_d


@wp.kernel
def signed_deposit_kernel(
    positions: wp.array[wp.vec3],
    items: wp.array[wp.vec4i],
    item_count: int,
    is_edge: int,
    origins: wp.array[wp.vec4],
    uppers: wp.array[wp.vec4],
    scales: wp.array[wp.vec4],
    masks_x: wp.array2d[wp.uint32],
    masks_y: wp.array2d[wp.uint32],
    masks_z: wp.array2d[wp.uint32],
    masks_c: wp.array2d[wp.uint32],
    counts: wp.array[int],
    clear_counts: int,
):
    g = wp.tid()
    if g == 0 and clear_counts != 0:
        counts[0] = 0
        counts[1] = 0
    if g >= origins.shape[0]:
        return

    base = g * 32
    end = wp.min(base + 32, item_count)
    lo = wp.vec4(1.0e30, 1.0e30, 1.0e30, 1.0e30)
    hi = wp.vec4(-1.0e30, -1.0e30, -1.0e30, -1.0e30)
    has_live = int(0)
    for idx in range(base, end):
        it = items[idx]
        a = positions[it[0]]
        b = positions[it[1]]
        c = positions[it[2]] if is_edge == 0 else b
        if is_finite_vec3(a) and is_finite_vec3(b) and is_finite_vec3(c):
            has_live = 1
            p_lo = wp.min(a, wp.min(b, c))
            p_hi = wp.max(a, wp.max(b, c))
            oid = float(it[3])
            lo = wp.vec4(wp.min(lo[0], p_lo[0]), wp.min(lo[1], p_lo[1]), wp.min(lo[2], p_lo[2]), wp.min(lo[3], oid))
            hi = wp.vec4(wp.max(hi[0], p_hi[0]), wp.max(hi[1], p_hi[1]), wp.max(hi[2], p_hi[2]), wp.max(hi[3], oid))
    if has_live == 0:
        lo = wp.vec4(0.0, 0.0, 0.0, 0.0)
        hi = wp.vec4(0.0, 0.0, 0.0, 0.0)
    scl = wp.vec4(
        31.9999 / wp.max(hi[0] - lo[0], 1.0e-19),
        31.9999 / wp.max(hi[1] - lo[1], 1.0e-19),
        31.9999 / wp.max(hi[2] - lo[2], 1.0e-19),
        31.9999 / wp.max(hi[3] - lo[3], 1.0e-19),
    )
    origins[g] = lo
    uppers[g] = hi
    scales[g] = scl

    for bi in range(64):
        masks_x[g, bi] = wp.uint32(0)
        masks_y[g, bi] = wp.uint32(0)
        masks_z[g, bi] = wp.uint32(0)
    for bi in range(32):
        masks_c[g, bi] = wp.uint32(0)

    for idx in range(base, end):
        it = items[idx]
        a = positions[it[0]]
        b = positions[it[1]]
        c = positions[it[2]] if is_edge == 0 else b
        if is_finite_vec3(a) and is_finite_vec3(b) and is_finite_vec3(c):
            lane = wp.uint32(idx - base)
            bit = wp.uint32(1) << lane
            p_lo = wp.min(a, wp.min(b, c))
            p_hi = wp.max(a, wp.max(b, c))
            ex = bin32(p_lo[0], lo[0], scl[0])
            ey = bin32(p_lo[1], lo[1], scl[1])
            ez = bin32(p_lo[2], lo[2], scl[2])
            lx = bin32(p_hi[0], lo[0], scl[0])
            ly = bin32(p_hi[1], lo[1], scl[1])
            lz = bin32(p_hi[2], lo[2], scl[2])
            lw = bin32(float(it[3]), lo[3], scl[3])
            masks_x[g, ex] = masks_x[g, ex] | bit
            masks_y[g, ey] = masks_y[g, ey] | bit
            masks_z[g, ez] = masks_z[g, ez] | bit
            masks_x[g, 32 + lx] = masks_x[g, 32 + lx] | bit
            masks_y[g, 32 + ly] = masks_y[g, 32 + ly] | bit
            masks_z[g, 32 + lz] = masks_z[g, 32 + lz] | bit
            masks_c[g, lw] = masks_c[g, lw] | bit

    ux = wp.uint32(0)
    uy = wp.uint32(0)
    uz = wp.uint32(0)
    for bi in range(32):
        ux = ux | masks_x[g, bi]
        uy = uy | masks_y[g, bi]
        uz = uz | masks_z[g, bi]
        masks_x[g, bi] = ux
        masks_y[g, bi] = uy
        masks_z[g, bi] = uz
    dx = wp.uint32(0)
    dy = wp.uint32(0)
    dz = wp.uint32(0)
    dw = wp.uint32(0)
    for r in range(32):
        bi = 31 - r
        dx = dx | masks_x[g, 32 + bi]
        dy = dy | masks_y[g, 32 + bi]
        dz = dz | masks_z[g, 32 + bi]
        dw = dw | masks_c[g, bi]
        masks_x[g, 32 + bi] = dx
        masks_y[g, 32 + bi] = dy
        masks_z[g, 32 + bi] = dz
        masks_c[g, bi] = dw


@wp.kernel
def signed_combine_kernel(
    child_origins: wp.array[wp.vec4],
    child_uppers: wp.array[wp.vec4],
    child_count: int,
    origins: wp.array[wp.vec4],
    uppers: wp.array[wp.vec4],
    scales: wp.array[wp.vec4],
    masks_x: wp.array2d[wp.uint32],
    masks_y: wp.array2d[wp.uint32],
    masks_z: wp.array2d[wp.uint32],
    masks_c: wp.array2d[wp.uint32],
):
    g = wp.tid()
    if g >= origins.shape[0]:
        return
    base = g * 32
    end = wp.min(base + 32, child_count)
    lo = child_origins[base]
    hi = child_uppers[base]
    for idx in range(base + 1, end):
        co = child_origins[idx]
        cu = child_uppers[idx]
        lo = wp.vec4(wp.min(lo[0], co[0]), wp.min(lo[1], co[1]), wp.min(lo[2], co[2]), wp.min(lo[3], co[3]))
        hi = wp.vec4(wp.max(hi[0], cu[0]), wp.max(hi[1], cu[1]), wp.max(hi[2], cu[2]), wp.max(hi[3], cu[3]))
    scl = wp.vec4(
        31.9999 / wp.max(hi[0] - lo[0], 1.0e-19),
        31.9999 / wp.max(hi[1] - lo[1], 1.0e-19),
        31.9999 / wp.max(hi[2] - lo[2], 1.0e-19),
        31.9999 / wp.max(hi[3] - lo[3], 1.0e-19),
    )
    origins[g] = lo
    uppers[g] = hi
    scales[g] = scl

    for bi in range(64):
        masks_x[g, bi] = wp.uint32(0)
        masks_y[g, bi] = wp.uint32(0)
        masks_z[g, bi] = wp.uint32(0)
    for bi in range(32):
        masks_c[g, bi] = wp.uint32(0)

    for idx in range(base, end):
        lane = wp.uint32(idx - base)
        bit = wp.uint32(1) << lane
        co = child_origins[idx]
        cu = child_uppers[idx]
        ex = bin32(co[0], lo[0], scl[0])
        ey = bin32(co[1], lo[1], scl[1])
        ez = bin32(co[2], lo[2], scl[2])
        lx = bin32(cu[0], lo[0], scl[0])
        ly = bin32(cu[1], lo[1], scl[1])
        lz = bin32(cu[2], lo[2], scl[2])
        lw = bin32(cu[3], lo[3], scl[3])
        masks_x[g, ex] = masks_x[g, ex] | bit
        masks_y[g, ey] = masks_y[g, ey] | bit
        masks_z[g, ez] = masks_z[g, ez] | bit
        masks_x[g, 32 + lx] = masks_x[g, 32 + lx] | bit
        masks_y[g, 32 + ly] = masks_y[g, 32 + ly] | bit
        masks_z[g, 32 + lz] = masks_z[g, 32 + lz] | bit
        masks_c[g, lw] = masks_c[g, lw] | bit

    ux = wp.uint32(0)
    uy = wp.uint32(0)
    uz = wp.uint32(0)
    for bi in range(32):
        ux = ux | masks_x[g, bi]
        uy = uy | masks_y[g, bi]
        uz = uz | masks_z[g, bi]
        masks_x[g, bi] = ux
        masks_y[g, bi] = uy
        masks_z[g, bi] = uz
    dx = wp.uint32(0)
    dy = wp.uint32(0)
    dz = wp.uint32(0)
    dw = wp.uint32(0)
    for r in range(32):
        bi = 31 - r
        dx = dx | masks_x[g, 32 + bi]
        dy = dy | masks_y[g, 32 + bi]
        dz = dz | masks_z[g, 32 + bi]
        dw = dw | masks_c[g, bi]
        masks_x[g, 32 + bi] = dx
        masks_y[g, 32 + bi] = dy
        masks_z[g, 32 + bi] = dz
        masks_c[g, bi] = dw


@wp.kernel
def signed_query_vt_k4(
    positions: wp.array[wp.vec3],
    vert_order: wp.array[int],
    faces: wp.array[wp.vec4i],
    rings: Rings,
    fine_o: wp.array[wp.vec4],
    fine_u: wp.array[wp.vec4],
    fine_s: wp.array[wp.vec4],
    fine_x: wp.array2d[wp.uint32],
    fine_y: wp.array2d[wp.uint32],
    fine_z: wp.array2d[wp.uint32],
    fine_c: wp.array2d[wp.uint32],
    bands_o: wp.array[wp.vec4],
    bands_u: wp.array[wp.vec4],
    bands_s: wp.array[wp.vec4],
    bands_x: wp.array2d[wp.uint32],
    bands_y: wp.array2d[wp.uint32],
    bands_z: wp.array2d[wp.uint32],
    bands_c: wp.array2d[wp.uint32],
    outer_o: wp.array[wp.vec4],
    outer_u: wp.array[wp.vec4],
    outer_s: wp.array[wp.vec4],
    outer_x: wp.array2d[wp.uint32],
    outer_y: wp.array2d[wp.uint32],
    outer_z: wp.array2d[wp.uint32],
    outer_c: wp.array2d[wp.uint32],
    radius: float,
    reuse: int,
    retained: wp.array[wp.vec4i],
    counts: wp.array[int],
    out_v: wp.array[int],
    out_f: wp.array[int],
):
    tid = wp.tid()
    if tid >= vert_order.shape[0] or outer_o.shape[0] == 0:
        return
    v = vert_order[tid]
    p = positions[v]
    if not is_finite_vec3(p):
        return
    ring = load_ring(rings, v)
    r2 = radius * radius
    mat_ids = wp.vec4i(-1)
    orig_ids = wp.vec4i(-1)
    dists = wp.vec4(r2)
    prior = retained[tid] if reuse != 0 else wp.vec4i(-1)

    if reuse != 0:
        for s in range(4):
            pj = prior[s]
            if pj >= 0:
                it = faces[pj]
                pa = positions[it[0]]
                pb = positions[it[1]]
                pc = positions[it[2]]
                if is_finite_vec3(pa) and is_finite_vec3(pb) and is_finite_vec3(pc):
                    d2 = triangle_distance_squared(p, pa, pb, pc)
                    local = ring_contains(ring, it[0]) or ring_contains(ring, it[1]) or ring_contains(ring, it[2])
                    if (not local) or d2 < CREASE_SQUARED:
                        mat_ids, orig_ids, dists = insert_k4_det(mat_ids, orig_ids, dists, pj, it[3], d2, r2)

    for h in range(outer_o.shape[0]):
        parents = support_mask(h, outer_o, outer_u, outer_s, outer_x, outer_y, outer_z, outer_c, p, p, v, dists[3], 0)
        while parents != wp.uint32(0):
            gb = ctz32(parents)
            parents = parents & (parents - wp.uint32(1))
            g = h * 32 + gb
            cells = support_mask(g, bands_o, bands_u, bands_s, bands_x, bands_y, bands_z, bands_c, p, p, v, dists[3], 0)
            while cells != wp.uint32(0):
                kb = ctz32(cells)
                cells = cells & (cells - wp.uint32(1))
                k = g * 32 + kb
                members = support_mask(k, fine_o, fine_u, fine_s, fine_x, fine_y, fine_z, fine_c, p, p, v, dists[3], 0)
                if reuse != 0:
                    for s in range(4):
                        pj = prior[s]
                        if pj >= 0 and (pj >> 5) == k:
                            members = members & ~(wp.uint32(1) << wp.uint32(pj & 31))
                while members != wp.uint32(0):
                    lb = ctz32(members)
                    members = members & (members - wp.uint32(1))
                    j = k * 32 + lb
                    it = faces[j]
                    if it[0] == v or it[1] == v or it[2] == v:
                        continue
                    if not accepts(ring, it[0]):
                        continue
                    pa = positions[it[0]]
                    pb = positions[it[1]]
                    pc = positions[it[2]]
                    if not (is_finite_vec3(pa) and is_finite_vec3(pb) and is_finite_vec3(pc)):
                        continue
                    d2 = triangle_distance_squared(p, pa, pb, pc)
                    if not (d2 < r2):
                        continue
                    if d2 > dists[3] or (d2 == dists[3] and orig_ids[3] >= 0 and it[3] >= orig_ids[3]):
                        continue
                    local = ring_contains(ring, it[0]) or ring_contains(ring, it[1]) or ring_contains(ring, it[2])
                    if (not local) or d2 < CREASE_SQUARED:
                        mat_ids, orig_ids, dists = insert_k4_det(mat_ids, orig_ids, dists, j, it[3], d2, r2)

    if reuse != 0:
        retained[tid] = mat_ids
    n = int(0)
    for s in range(4):
        if orig_ids[s] >= 0:
            n += 1
    if n == 0:
        return
    base = wp.atomic_add(counts, 0, n)
    cap = out_v.shape[0]
    w = int(0)
    for s in range(4):
        if orig_ids[s] >= 0:
            if base + w < cap:
                out_v[base + w] = v
                out_f[base + w] = orig_ids[s]
            w += 1


@wp.kernel
def signed_query_vt_k8(
    positions: wp.array[wp.vec3],
    vert_order: wp.array[int],
    faces: wp.array[wp.vec4i],
    rings: Rings,
    fine_o: wp.array[wp.vec4],
    fine_u: wp.array[wp.vec4],
    fine_s: wp.array[wp.vec4],
    fine_x: wp.array2d[wp.uint32],
    fine_y: wp.array2d[wp.uint32],
    fine_z: wp.array2d[wp.uint32],
    fine_c: wp.array2d[wp.uint32],
    bands_o: wp.array[wp.vec4],
    bands_u: wp.array[wp.vec4],
    bands_s: wp.array[wp.vec4],
    bands_x: wp.array2d[wp.uint32],
    bands_y: wp.array2d[wp.uint32],
    bands_z: wp.array2d[wp.uint32],
    bands_c: wp.array2d[wp.uint32],
    outer_o: wp.array[wp.vec4],
    outer_u: wp.array[wp.vec4],
    outer_s: wp.array[wp.vec4],
    outer_x: wp.array2d[wp.uint32],
    outer_y: wp.array2d[wp.uint32],
    outer_z: wp.array2d[wp.uint32],
    outer_c: wp.array2d[wp.uint32],
    radius: float,
    reuse: int,
    retained: wp.array[vec8i],
    counts: wp.array[int],
    out_v: wp.array[int],
    out_f: wp.array[int],
):
    tid = wp.tid()
    if tid >= vert_order.shape[0] or outer_o.shape[0] == 0:
        return
    v = vert_order[tid]
    p = positions[v]
    if not is_finite_vec3(p):
        return
    ring = load_ring(rings, v)
    r2 = radius * radius
    mat_ids = vec8i(-1)
    orig_ids = vec8i(-1)
    dists = vec8f(r2)
    prior = retained[tid] if reuse != 0 else vec8i(-1)

    if reuse != 0:
        for s in range(8):
            pj = prior[s]
            if pj >= 0:
                it = faces[pj]
                pa = positions[it[0]]
                pb = positions[it[1]]
                pc = positions[it[2]]
                if is_finite_vec3(pa) and is_finite_vec3(pb) and is_finite_vec3(pc):
                    d2 = triangle_distance_squared(p, pa, pb, pc)
                    local = ring_contains(ring, it[0]) or ring_contains(ring, it[1]) or ring_contains(ring, it[2])
                    if (not local) or d2 < CREASE_SQUARED:
                        mat_ids, orig_ids, dists = insert_k8_det(mat_ids, orig_ids, dists, pj, it[3], d2, r2)

    for h in range(outer_o.shape[0]):
        parents = support_mask(h, outer_o, outer_u, outer_s, outer_x, outer_y, outer_z, outer_c, p, p, v, dists[7], 0)
        while parents != wp.uint32(0):
            gb = ctz32(parents)
            parents = parents & (parents - wp.uint32(1))
            g = h * 32 + gb
            cells = support_mask(g, bands_o, bands_u, bands_s, bands_x, bands_y, bands_z, bands_c, p, p, v, dists[7], 0)
            while cells != wp.uint32(0):
                kb = ctz32(cells)
                cells = cells & (cells - wp.uint32(1))
                k = g * 32 + kb
                members = support_mask(k, fine_o, fine_u, fine_s, fine_x, fine_y, fine_z, fine_c, p, p, v, dists[7], 0)
                if reuse != 0:
                    for s in range(8):
                        pj = prior[s]
                        if pj >= 0 and (pj >> 5) == k:
                            members = members & ~(wp.uint32(1) << wp.uint32(pj & 31))
                while members != wp.uint32(0):
                    lb = ctz32(members)
                    members = members & (members - wp.uint32(1))
                    j = k * 32 + lb
                    it = faces[j]
                    if it[0] == v or it[1] == v or it[2] == v:
                        continue
                    if not accepts(ring, it[0]):
                        continue
                    pa = positions[it[0]]
                    pb = positions[it[1]]
                    pc = positions[it[2]]
                    if not (is_finite_vec3(pa) and is_finite_vec3(pb) and is_finite_vec3(pc)):
                        continue
                    d2 = triangle_distance_squared(p, pa, pb, pc)
                    if not (d2 < r2):
                        continue
                    if d2 > dists[7] or (d2 == dists[7] and orig_ids[7] >= 0 and it[3] >= orig_ids[7]):
                        continue
                    local = ring_contains(ring, it[0]) or ring_contains(ring, it[1]) or ring_contains(ring, it[2])
                    if (not local) or d2 < CREASE_SQUARED:
                        mat_ids, orig_ids, dists = insert_k8_det(mat_ids, orig_ids, dists, j, it[3], d2, r2)

    if reuse != 0:
        retained[tid] = mat_ids
    n = int(0)
    for s in range(8):
        if orig_ids[s] >= 0:
            n += 1
    if n == 0:
        return
    base = wp.atomic_add(counts, 0, n)
    cap = out_v.shape[0]
    w = int(0)
    for s in range(8):
        if orig_ids[s] >= 0:
            if base + w < cap:
                out_v[base + w] = v
                out_f[base + w] = orig_ids[s]
            w += 1


@wp.kernel
def signed_query_ee_k4(
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec4i],
    rings: Rings,
    fine_o: wp.array[wp.vec4],
    fine_u: wp.array[wp.vec4],
    fine_s: wp.array[wp.vec4],
    fine_x: wp.array2d[wp.uint32],
    fine_y: wp.array2d[wp.uint32],
    fine_z: wp.array2d[wp.uint32],
    fine_c: wp.array2d[wp.uint32],
    bands_o: wp.array[wp.vec4],
    bands_u: wp.array[wp.vec4],
    bands_s: wp.array[wp.vec4],
    bands_x: wp.array2d[wp.uint32],
    bands_y: wp.array2d[wp.uint32],
    bands_z: wp.array2d[wp.uint32],
    bands_c: wp.array2d[wp.uint32],
    outer_o: wp.array[wp.vec4],
    outer_u: wp.array[wp.vec4],
    outer_s: wp.array[wp.vec4],
    outer_x: wp.array2d[wp.uint32],
    outer_y: wp.array2d[wp.uint32],
    outer_z: wp.array2d[wp.uint32],
    outer_c: wp.array2d[wp.uint32],
    radius: float,
    reuse: int,
    retained: wp.array[wp.vec4i],
    counts: wp.array[int],
    out_e0: wp.array[int],
    out_e1: wp.array[int],
):
    tid = wp.tid()
    if tid >= edges.shape[0] or outer_o.shape[0] == 0:
        return
    who = edges[tid]
    a = positions[who[0]]
    b = positions[who[1]]
    if not (is_finite_vec3(a) and is_finite_vec3(b)):
        return
    owner_orig = who[3]
    q_lo = wp.min(a, b)
    q_hi = wp.max(a, b)
    ring0 = load_ring(rings, who[0])
    ring1 = load_ring(rings, who[1])
    r2 = radius * radius
    mat_ids = wp.vec4i(-1)
    orig_ids = wp.vec4i(-1)
    dists = wp.vec4(r2)
    prior = retained[tid] if reuse != 0 else wp.vec4i(-1)

    if reuse != 0:
        for s in range(4):
            pj = prior[s]
            if pj >= 0:
                it = edges[pj]
                pc = positions[it[0]]
                pd = positions[it[1]]
                if is_finite_vec3(pc) and is_finite_vec3(pd):
                    d2 = edge_distance_squared(a, b, pc, pd)
                    local = (
                        ring_contains(ring0, it[0])
                        or ring_contains(ring0, it[1])
                        or ring_contains(ring1, it[0])
                        or ring_contains(ring1, it[1])
                    )
                    if (not local) or d2 < CREASE_SQUARED:
                        mat_ids, orig_ids, dists = insert_k4_det(mat_ids, orig_ids, dists, pj, it[3], d2, r2)

    for h in range(outer_o.shape[0]):
        parents = support_mask(
            h, outer_o, outer_u, outer_s, outer_x, outer_y, outer_z, outer_c, q_lo, q_hi, owner_orig, dists[3], 1
        )
        while parents != wp.uint32(0):
            gb = ctz32(parents)
            parents = parents & (parents - wp.uint32(1))
            g = h * 32 + gb
            cells = support_mask(
                g, bands_o, bands_u, bands_s, bands_x, bands_y, bands_z, bands_c, q_lo, q_hi, owner_orig, dists[3], 1
            )
            while cells != wp.uint32(0):
                kb = ctz32(cells)
                cells = cells & (cells - wp.uint32(1))
                k = g * 32 + kb
                members = support_mask(
                    k, fine_o, fine_u, fine_s, fine_x, fine_y, fine_z, fine_c, q_lo, q_hi, owner_orig, dists[3], 1
                )
                if reuse != 0:
                    for s in range(4):
                        pj = prior[s]
                        if pj >= 0 and (pj >> 5) == k:
                            members = members & ~(wp.uint32(1) << wp.uint32(pj & 31))
                while members != wp.uint32(0):
                    lb = ctz32(members)
                    members = members & (members - wp.uint32(1))
                    j = k * 32 + lb
                    it = edges[j]
                    if it[3] <= owner_orig:
                        continue
                    if it[0] == who[0] or it[1] == who[0] or it[0] == who[1] or it[1] == who[1]:
                        continue
                    if not accepts(ring0, it[0]):
                        continue
                    pc = positions[it[0]]
                    pd = positions[it[1]]
                    if not (is_finite_vec3(pc) and is_finite_vec3(pd)):
                        continue
                    d2 = edge_distance_squared(a, b, pc, pd)
                    if not (d2 < r2):
                        continue
                    if d2 > dists[3] or (d2 == dists[3] and orig_ids[3] >= 0 and it[3] >= orig_ids[3]):
                        continue
                    local = (
                        ring_contains(ring0, it[0])
                        or ring_contains(ring0, it[1])
                        or ring_contains(ring1, it[0])
                        or ring_contains(ring1, it[1])
                    )
                    if (not local) or d2 < CREASE_SQUARED:
                        mat_ids, orig_ids, dists = insert_k4_det(mat_ids, orig_ids, dists, j, it[3], d2, r2)

    if reuse != 0:
        retained[tid] = mat_ids
    n = int(0)
    for s in range(4):
        if orig_ids[s] >= 0:
            n += 1
    if n == 0:
        return
    base = wp.atomic_add(counts, 1, n)
    cap = out_e0.shape[0]
    w = int(0)
    for s in range(4):
        if orig_ids[s] >= 0:
            if base + w < cap:
                out_e0[base + w] = owner_orig
                out_e1[base + w] = orig_ids[s]
            w += 1


@wp.kernel
def signed_query_ee_k8(
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec4i],
    rings: Rings,
    fine_o: wp.array[wp.vec4],
    fine_u: wp.array[wp.vec4],
    fine_s: wp.array[wp.vec4],
    fine_x: wp.array2d[wp.uint32],
    fine_y: wp.array2d[wp.uint32],
    fine_z: wp.array2d[wp.uint32],
    fine_c: wp.array2d[wp.uint32],
    bands_o: wp.array[wp.vec4],
    bands_u: wp.array[wp.vec4],
    bands_s: wp.array[wp.vec4],
    bands_x: wp.array2d[wp.uint32],
    bands_y: wp.array2d[wp.uint32],
    bands_z: wp.array2d[wp.uint32],
    bands_c: wp.array2d[wp.uint32],
    outer_o: wp.array[wp.vec4],
    outer_u: wp.array[wp.vec4],
    outer_s: wp.array[wp.vec4],
    outer_x: wp.array2d[wp.uint32],
    outer_y: wp.array2d[wp.uint32],
    outer_z: wp.array2d[wp.uint32],
    outer_c: wp.array2d[wp.uint32],
    radius: float,
    reuse: int,
    retained: wp.array[vec8i],
    counts: wp.array[int],
    out_e0: wp.array[int],
    out_e1: wp.array[int],
):
    tid = wp.tid()
    if tid >= edges.shape[0] or outer_o.shape[0] == 0:
        return
    who = edges[tid]
    a = positions[who[0]]
    b = positions[who[1]]
    if not (is_finite_vec3(a) and is_finite_vec3(b)):
        return
    owner_orig = who[3]
    q_lo = wp.min(a, b)
    q_hi = wp.max(a, b)
    ring0 = load_ring(rings, who[0])
    ring1 = load_ring(rings, who[1])
    r2 = radius * radius
    mat_ids = vec8i(-1)
    orig_ids = vec8i(-1)
    dists = vec8f(r2)
    prior = retained[tid] if reuse != 0 else vec8i(-1)

    if reuse != 0:
        for s in range(8):
            pj = prior[s]
            if pj >= 0:
                it = edges[pj]
                pc = positions[it[0]]
                pd = positions[it[1]]
                if is_finite_vec3(pc) and is_finite_vec3(pd):
                    d2 = edge_distance_squared(a, b, pc, pd)
                    local = (
                        ring_contains(ring0, it[0])
                        or ring_contains(ring0, it[1])
                        or ring_contains(ring1, it[0])
                        or ring_contains(ring1, it[1])
                    )
                    if (not local) or d2 < CREASE_SQUARED:
                        mat_ids, orig_ids, dists = insert_k8_det(mat_ids, orig_ids, dists, pj, it[3], d2, r2)

    for h in range(outer_o.shape[0]):
        parents = support_mask(
            h, outer_o, outer_u, outer_s, outer_x, outer_y, outer_z, outer_c, q_lo, q_hi, owner_orig, dists[7], 1
        )
        while parents != wp.uint32(0):
            gb = ctz32(parents)
            parents = parents & (parents - wp.uint32(1))
            g = h * 32 + gb
            cells = support_mask(
                g, bands_o, bands_u, bands_s, bands_x, bands_y, bands_z, bands_c, q_lo, q_hi, owner_orig, dists[7], 1
            )
            while cells != wp.uint32(0):
                kb = ctz32(cells)
                cells = cells & (cells - wp.uint32(1))
                k = g * 32 + kb
                members = support_mask(
                    k, fine_o, fine_u, fine_s, fine_x, fine_y, fine_z, fine_c, q_lo, q_hi, owner_orig, dists[7], 1
                )
                if reuse != 0:
                    for s in range(8):
                        pj = prior[s]
                        if pj >= 0 and (pj >> 5) == k:
                            members = members & ~(wp.uint32(1) << wp.uint32(pj & 31))
                while members != wp.uint32(0):
                    lb = ctz32(members)
                    members = members & (members - wp.uint32(1))
                    j = k * 32 + lb
                    it = edges[j]
                    if it[3] <= owner_orig:
                        continue
                    if it[0] == who[0] or it[1] == who[0] or it[0] == who[1] or it[1] == who[1]:
                        continue
                    if not accepts(ring0, it[0]):
                        continue
                    pc = positions[it[0]]
                    pd = positions[it[1]]
                    if not (is_finite_vec3(pc) and is_finite_vec3(pd)):
                        continue
                    d2 = edge_distance_squared(a, b, pc, pd)
                    if not (d2 < r2):
                        continue
                    if d2 > dists[7] or (d2 == dists[7] and orig_ids[7] >= 0 and it[3] >= orig_ids[7]):
                        continue
                    local = (
                        ring_contains(ring0, it[0])
                        or ring_contains(ring0, it[1])
                        or ring_contains(ring1, it[0])
                        or ring_contains(ring1, it[1])
                    )
                    if (not local) or d2 < CREASE_SQUARED:
                        mat_ids, orig_ids, dists = insert_k8_det(mat_ids, orig_ids, dists, j, it[3], d2, r2)

    if reuse != 0:
        retained[tid] = mat_ids
    n = int(0)
    for s in range(8):
        if orig_ids[s] >= 0:
            n += 1
    if n == 0:
        return
    base = wp.atomic_add(counts, 1, n)
    cap = out_e0.shape[0]
    w = int(0)
    for s in range(8):
        if orig_ids[s] >= 0:
            if base + w < cap:
                out_e0[base + w] = owner_orig
                out_e1[base + w] = orig_ids[s]
            w += 1


def _morton_codes(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.empty(0, dtype=np.uint32)
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    span = np.maximum(hi - lo, 1.0e-12)
    q = np.clip(((points - lo) / span * 1023.0).astype(np.uint32), 0, 1023)

    def _split(x: np.ndarray) -> np.ndarray:
        x = (x | (x << 16)) & np.uint32(0x030000FF)
        x = (x | (x << 8)) & np.uint32(0x0300F00F)
        x = (x | (x << 4)) & np.uint32(0x030C30C3)
        x = (x | (x << 2)) & np.uint32(0x09249249)
        return x

    return _split(q[:, 0]) | (_split(q[:, 1]) << np.uint32(1)) | (_split(q[:, 2]) << np.uint32(2))


class _LevelBuffers:
    def __init__(self, count: int, device):
        n = max(0, count)
        self.count = n
        self.origins = wp.zeros(n, dtype=wp.vec4, device=device)
        self.uppers = wp.zeros(n, dtype=wp.vec4, device=device)
        self.scales = wp.zeros(n, dtype=wp.vec4, device=device)
        self.masks_x = wp.zeros((n, 64), dtype=wp.uint32, device=device)
        self.masks_y = wp.zeros((n, 64), dtype=wp.uint32, device=device)
        self.masks_z = wp.zeros((n, 64), dtype=wp.uint32, device=device)
        self.masks_c = wp.zeros((n, 32), dtype=wp.uint32, device=device)


class SignedTransportWarpDetector:
    """Pure native Warp Signed Transport detector (K=4 or K=8, VT + EE, cold or reuse)."""

    def __init__(
        self,
        rest_positions: np.ndarray,
        faces: np.ndarray,
        query_radius: float = 0.0075,
        *,
        top_k: int = 4,
        reuse: bool = False,
        body_ids: np.ndarray | None = None,
        external_only: bool = False,
        edges: np.ndarray | None = None,
        device: str | None = None,
    ):
        if top_k not in (4, 8):
            raise ValueError("top_k must be 4 or 8")
        if external_only and body_ids is None:
            raise ValueError("external_only=True requires body_ids")
        self.query_radius = validate_radius(query_radius)
        self.top_k = int(top_k)
        self.reuse = bool(reuse)
        self.device = wp.get_device(device) if device is not None else wp.get_preferred_device()

        pos = np.ascontiguousarray(rest_positions, dtype=np.float32).reshape(-1, 3)
        tris = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
        self.vertex_count = int(pos.shape[0])
        self.face_count = int(tris.shape[0])

        if self.face_count > 0:
            if edges is not None:
                raise ValueError("edges cannot be supplied when faces is non-empty")
            edge_arr, neighbors, offsets, overflow = build_topology(self.vertex_count, tris, full=True)
        else:
            if edges is None:
                raise ValueError("edges must be supplied for an edge-only mesh")
            edge_arr = np.ascontiguousarray(edges, dtype=np.int32).reshape(-1, 2)
            neighbors = np.full((self.vertex_count, 8), -1, dtype=np.int32)
            adj = [[] for _ in range(self.vertex_count)]
            for u, v in edge_arr:
                adj[int(u)].append(int(v))
                adj[int(v)].append(int(u))
            overflow_list = []
            offsets = np.zeros(self.vertex_count + 1, dtype=np.int32)
            for v_id, nbs in enumerate(adj):
                uniq = sorted(set(nbs))
                for k in range(min(8, len(uniq))):
                    neighbors[v_id, k] = uniq[k]
                if len(uniq) > 8:
                    overflow_list.extend(uniq[8:])
                offsets[v_id + 1] = len(overflow_list)
            overflow = np.array(overflow_list, dtype=np.int32)

        rings = Rings()
        rings.neighbors = wp.array(neighbors, dtype=wp.types.vector(8, wp.int32), device=self.device)
        rings.offsets = wp.array(offsets, dtype=int, device=self.device)
        rings.overflow = wp.array(overflow, dtype=int, device=self.device)
        if body_ids is not None:
            labels_np = np.asarray(body_ids, dtype=np.int32).reshape(-1)
            if labels_np.shape[0] != self.vertex_count:
                raise ValueError(f"Expected {self.vertex_count} body_ids, got {labels_np.shape[0]}")
            rings.labels = wp.array(labels_np, dtype=int, device=self.device)
        else:
            rings.labels = wp.empty(0, dtype=int, device=self.device)
        rings.external = 1 if external_only else 0
        self.rings = rings

        self.edges = edge_arr.astype(np.uint32)
        self.edge_count = int(edge_arr.shape[0])

        # Spatially sort vertices, triangles, and edges while keeping original IDs.
        v_order = np.argsort(_morton_codes(pos), kind="stable").astype(np.int32)
        self._vert_order = wp.array(v_order, dtype=int, device=self.device)

        if self.face_count > 0:
            f_cent = (pos[tris[:, 0]] + pos[tris[:, 1]] + pos[tris[:, 2]]) / 3.0
            f_ord = np.argsort(_morton_codes(f_cent), kind="stable")
            f_items = np.column_stack((tris[f_ord], f_ord.astype(np.int32))).astype(np.int32)
        else:
            f_items = np.empty((0, 4), dtype=np.int32)
        self._faces = wp.array(f_items, dtype=wp.vec4i, device=self.device)

        if self.edge_count > 0:
            e_cent = 0.5 * (pos[edge_arr[:, 0]] + pos[edge_arr[:, 1]])
            e_ord = np.argsort(_morton_codes(e_cent), kind="stable")
            e_items = np.column_stack(
                (edge_arr[e_ord, 0], edge_arr[e_ord, 1], edge_arr[e_ord, 1], e_ord.astype(np.int32))
            ).astype(np.int32)
        else:
            e_items = np.empty((0, 4), dtype=np.int32)
        self._edges = wp.array(e_items, dtype=wp.vec4i, device=self.device)

        def _words(n: int) -> int:
            return (n + 31) // 32

        lt, le = _words(self.face_count), _words(self.edge_count)
        bt, be = _words(lt), _words(le)
        ot, oe = _words(bt), _words(be)

        self._fine_t = _LevelBuffers(lt, self.device)
        self._bands_t = _LevelBuffers(bt, self.device)
        self._outer_t = _LevelBuffers(ot, self.device)

        self._fine_e = _LevelBuffers(le, self.device)
        self._bands_e = _LevelBuffers(be, self.device)
        self._outer_e = _LevelBuffers(oe, self.device)

        vec_dtype = wp.vec4i if self.top_k == 4 else vec8i
        self._ret_vt = wp.full(max(1, self.vertex_count), vec_dtype(-1), dtype=vec_dtype, device=self.device)
        self._ret_ee = wp.full(max(1, self.edge_count), vec_dtype(-1), dtype=vec_dtype, device=self.device)

        self.max_vt_pairs = max(1, self.vertex_count * self.top_k)
        self.max_ee_pairs = max(1, self.edge_count * self.top_k)
        self._counts = wp.zeros(2, dtype=int, device=self.device)
        self._vt_v = wp.empty(self.max_vt_pairs, dtype=int, device=self.device)
        self._vt_f = wp.empty(self.max_vt_pairs, dtype=int, device=self.device)
        self._ee_0 = wp.empty(self.max_ee_pairs, dtype=int, device=self.device)
        self._ee_1 = wp.empty(self.max_ee_pairs, dtype=int, device=self.device)
        self._pos_dev = wp.empty(self.vertex_count, dtype=wp.vec3, device=self.device)

    def reset(self) -> None:
        vec_dtype = wp.vec4i if self.top_k == 4 else vec8i
        self._ret_vt.fill_(vec_dtype(-1))
        self._ret_ee.fill_(vec_dtype(-1))

    def detect_device(self, positions_dev: wp.array, query_radius: float = 0.0) -> None:
        """Launch all Signed Transport kernels on device (CUDA Graph capture safe)."""
        if int(positions_dev.shape[0]) != self.vertex_count:
            raise ValueError(f"Expected {self.vertex_count} vertices in positions_dev, got {positions_dev.shape[0]}")
        r = validate_radius(query_radius) if query_radius > 0.0 else self.query_radius
        reuse_flag = 1 if self.reuse else 0

        if self._fine_t.count > 0:
            wp.launch(
                signed_deposit_kernel,
                dim=self._fine_t.count,
                inputs=[
                    positions_dev, self._faces, self.face_count, 0,
                    self._fine_t.origins, self._fine_t.uppers, self._fine_t.scales,
                    self._fine_t.masks_x, self._fine_t.masks_y, self._fine_t.masks_z, self._fine_t.masks_c,
                    self._counts, 1,
                ],
                device=self.device,
            )
            wp.launch(
                signed_combine_kernel,
                dim=self._bands_t.count,
                inputs=[
                    self._fine_t.origins, self._fine_t.uppers, self._fine_t.count,
                    self._bands_t.origins, self._bands_t.uppers, self._bands_t.scales,
                    self._bands_t.masks_x, self._bands_t.masks_y, self._bands_t.masks_z, self._bands_t.masks_c,
                ],
                device=self.device,
            )
            wp.launch(
                signed_combine_kernel,
                dim=self._outer_t.count,
                inputs=[
                    self._bands_t.origins, self._bands_t.uppers, self._bands_t.count,
                    self._outer_t.origins, self._outer_t.uppers, self._outer_t.scales,
                    self._outer_t.masks_x, self._outer_t.masks_y, self._outer_t.masks_z, self._outer_t.masks_c,
                ],
                device=self.device,
            )

        if self._fine_e.count > 0:
            wp.launch(
                signed_deposit_kernel,
                dim=self._fine_e.count,
                inputs=[
                    positions_dev, self._edges, self.edge_count, 1,
                    self._fine_e.origins, self._fine_e.uppers, self._fine_e.scales,
                    self._fine_e.masks_x, self._fine_e.masks_y, self._fine_e.masks_z, self._fine_e.masks_c,
                    self._counts, 1 if self._fine_t.count == 0 else 0,
                ],
                device=self.device,
            )
            wp.launch(
                signed_combine_kernel,
                dim=self._bands_e.count,
                inputs=[
                    self._fine_e.origins, self._fine_e.uppers, self._fine_e.count,
                    self._bands_e.origins, self._bands_e.uppers, self._bands_e.scales,
                    self._bands_e.masks_x, self._bands_e.masks_y, self._bands_e.masks_z, self._bands_e.masks_c,
                ],
                device=self.device,
            )
            wp.launch(
                signed_combine_kernel,
                dim=self._outer_e.count,
                inputs=[
                    self._bands_e.origins, self._bands_e.uppers, self._bands_e.count,
                    self._outer_e.origins, self._outer_e.uppers, self._outer_e.scales,
                    self._outer_e.masks_x, self._outer_e.masks_y, self._outer_e.masks_z, self._outer_e.masks_c,
                ],
                device=self.device,
            )

        vt_kernel = signed_query_vt_k4 if self.top_k == 4 else signed_query_vt_k8
        ee_kernel = signed_query_ee_k4 if self.top_k == 4 else signed_query_ee_k8
        if self._outer_t.count > 0 and self.vertex_count > 0:
            wp.launch(
                vt_kernel,
                dim=self.vertex_count,
                inputs=[
                    positions_dev, self._vert_order, self._faces, self.rings,
                    self._fine_t.origins, self._fine_t.uppers, self._fine_t.scales,
                    self._fine_t.masks_x, self._fine_t.masks_y, self._fine_t.masks_z, self._fine_t.masks_c,
                    self._bands_t.origins, self._bands_t.uppers, self._bands_t.scales,
                    self._bands_t.masks_x, self._bands_t.masks_y, self._bands_t.masks_z, self._bands_t.masks_c,
                    self._outer_t.origins, self._outer_t.uppers, self._outer_t.scales,
                    self._outer_t.masks_x, self._outer_t.masks_y, self._outer_t.masks_z, self._outer_t.masks_c,
                    r, reuse_flag, self._ret_vt, self._counts, self._vt_v, self._vt_f,
                ],
                device=self.device,
            )
        if self._outer_e.count > 0 and self.edge_count > 0:
            wp.launch(
                ee_kernel,
                dim=self.edge_count,
                inputs=[
                    positions_dev, self._edges, self.rings,
                    self._fine_e.origins, self._fine_e.uppers, self._fine_e.scales,
                    self._fine_e.masks_x, self._fine_e.masks_y, self._fine_e.masks_z, self._fine_e.masks_c,
                    self._bands_e.origins, self._bands_e.uppers, self._bands_e.scales,
                    self._bands_e.masks_x, self._bands_e.masks_y, self._bands_e.masks_z, self._bands_e.masks_c,
                    self._outer_e.origins, self._outer_e.uppers, self._outer_e.scales,
                    self._outer_e.masks_x, self._outer_e.masks_y, self._outer_e.masks_z, self._outer_e.masks_c,
                    r, reuse_flag, self._ret_ee, self._counts, self._ee_0, self._ee_1,
                ],
                device=self.device,
            )

    def detect(self, positions: np.ndarray, query_radius: float = 0.0):
        pos = np.ascontiguousarray(positions, dtype=np.float32)
        if pos.ndim == 2:
            if pos.shape != (self.vertex_count, 3):
                raise ValueError(f"Expected positions of shape ({self.vertex_count}, 3), got {pos.shape}")
        elif pos.ndim == 1 and pos.size == self.vertex_count * 3:
            pos = pos.reshape(self.vertex_count, 3)
        else:
            raise ValueError(f"Expected positions of shape ({self.vertex_count}, 3), got {pos.shape}")
        wp.copy(self._pos_dev, wp.array(pos, dtype=wp.vec3, device="cpu"))
        self.detect_device(self._pos_dev, query_radius=query_radius)
        counts = self._counts.numpy()
        n_vt = min(int(counts[0]), self.max_vt_pairs)
        n_ee = min(int(counts[1]), self.max_ee_pairs)
        vt = np.column_stack((self._vt_v.numpy()[:n_vt], self._vt_f.numpy()[:n_vt])).astype(np.uint32)
        ee = np.column_stack((self._ee_0.numpy()[:n_ee], self._ee_1.numpy()[:n_ee])).astype(np.uint32)
        return vt, ee
