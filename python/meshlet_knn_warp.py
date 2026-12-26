"""Pure-Warp meshlet-kNN proximity detector (2-level SuperBox/MeshletBox broadphase,
CFL-gated temporal reuse, virtual interior edge samples, and opt-in direct EE discovery).

Shares the CollisionMesh interface with fast_collision_warp.py so it runs under
identical CUDA graph capture in bench_warp.py without host readbacks in encode().
"""

from functools import cache

import numpy as np
import warp as wp

from warp_collision_base import (
    CollisionMesh,
    face_edge_ids,
    CREASE_SQUARED,
    box_distance_squared,
    Ring, Rings, accepts, load_ring, ring_contains,
    ring_type,
    spatial_order,
)
from warp_geometry import (
    edge_distance_squared,
    insert_contact,
    insert_contact8,
    triangle_distance_squared,
    vec8f,
    vec8i,
)

MS_MODULE_OPTIONS = {"enable_backward": False, "fast_math": True, "default_grid_stride": False}
wp.set_module_options(MS_MODULE_OPTIONS)

MS_CFL_STEP_SQ = wp.constant(0.45 * 0.45)
MS_CFL_CUM_SQ = wp.constant(0.45 * 0.45)
MS_VT_REL_BUDGET_SCALE = wp.constant(0.45)


@wp.func
def box_mask(lo: wp.array[wp.vec3], hi: wp.array[wp.vec3], start: int,
             q_lo: wp.vec3, q_hi: wp.vec3, threshold: float):
    """One bit per child of a superbox or meshlet, including partial groups."""
    # The cutoff can only shrink. A set bit still needs an exact distance
    # test with the current cutoff, but a rejected child cannot become valid.
    mask = wp.uint32(0)
    for i in range(start, wp.min(start + 32, lo.shape[0])):
        hit = box_distance_squared(lo[i], hi[i], q_lo, q_hi) < threshold
        mask |= wp.uint32(hit) << wp.uint32(i - start)
    return mask


@wp.func
def pop_first(mask: wp.uint32):
    """Consume the lowest set bit first to preserve traversal order on ties."""
    lower = mask - wp.uint32(1)
    return int(wp.bit_count(lower & ~mask)), mask & lower


@wp.func
def ms_select4(v: wp.vec4i, idx: int):
    lo = wp.where((idx & 1) == 0, v[0], v[1])
    hi = wp.where((idx & 1) == 0, v[2], v[3])
    return wp.where((idx & 2) == 0, lo, hi)


@wp.func
def ms_select3(v: wp.vec3i, idx: int):
    return wp.where(idx == 0, v[0], wp.where(idx == 1, v[1], v[2]))


@wp.func
def ms_select8(v: ring_type, idx: int):
    lo = ms_select4(wp.vec4i(v[0], v[1], v[2], v[3]), idx)
    hi = ms_select4(wp.vec4i(v[4], v[5], v[6], v[7]), idx)
    return wp.where((idx & 4) == 0, lo, hi)


@wp.func
def ms_eval_tri(
    u0: int,
    u1: int,
    is_virt: bool,
    p: wp.vec3,
    ring0: Ring,
    ring1: Ring,
    cand_slot: int,
    positions: wp.array[wp.vec3],
    slot_faces: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    use_box: bool,
    ids: wp.vec4i,
    dists: wp.vec4,
):
    if dists[3] <= 0.0 or cand_slot < 0:
        return ids, dists
    if cand_slot == ids[0] or cand_slot == ids[1] or cand_slot == ids[2] or cand_slot == ids[3]:
        return ids, dists
    if use_box:
        if box_distance_squared(tri_lo[cand_slot], tri_hi[cand_slot], p, p) >= dists[3]:
            return ids, dists
    fv = slot_faces[cand_slot]
    a, b, c = fv[0], fv[1], fv[2]
    if not accepts(ring0, a) or u0 == a or u0 == b or u0 == c:
        return ids, dists
    if is_virt and (u1 == a or u1 == b or u1 == c):
        return ids, dists
    pa, pb, pc = positions[a], positions[b], positions[c]
    if not use_box:
        if box_distance_squared(wp.min(pa, wp.min(pb, pc)), wp.max(pa, wp.max(pb, pc)), p, p) >= dists[3]:
            return ids, dists
    d2 = triangle_distance_squared(p, pa, pb, pc)
    if d2 >= dists[3]:
        return ids, dists
    if d2 >= CREASE_SQUARED:
        if not is_virt:
            if ring_contains(ring0, a) or ring_contains(ring0, b) or ring_contains(ring0, c):
                return ids, dists
        else:
            loc_cnt = (
                int(ring_contains(ring0, a) or ring_contains(ring1, a))
                + int(ring_contains(ring0, b) or ring_contains(ring1, b))
                + int(ring_contains(ring0, c) or ring_contains(ring1, c))
            )
            if loc_cnt >= 2:
                return ids, dists
    return insert_contact(ids, dists, cand_slot, d2)


@wp.func
def ms_point_segment_sq(point: wp.vec3, a: wp.vec3, b: wp.vec3):
    direction = b - a
    if wp.dot(direction, point - a) <= 0.0:
        return wp.length_sq(point - a)
    if wp.dot(direction, point - b) >= 0.0:
        return wp.length_sq(point - b)
    # Use the nearer endpoint to preserve small gaps in either orientation.
    delta = wp.where(wp.length_sq(point - a) < wp.length_sq(point - b), point - a, point - b)
    return wp.length_sq(wp.cross(direction, delta)) / wp.length_sq(direction)


@wp.func
def ms_near_edge_distance(p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3):
    u, v = q - p, b - a
    # Match the Metal near-edge ranking. Re-anchor the line projections
    # before computing the tiny separation, without forming world-space points.
    n = wp.cross(u, v)
    half = 0.5 * wp.length_sq(n)
    flip_u = wp.dot(wp.cross(a - p, v), n) > half
    flip_v = wp.dot(wp.cross(a - p, u), n) > half
    gap = wp.where(flip_v, b, a) - wp.where(flip_u, q, p)
    du = wp.where(flip_u, -u, u)
    dv = wp.where(flip_v, -v, v)
    normal = wp.cross(du, dv)
    denom = wp.length_sq(normal)
    s = wp.dot(wp.cross(gap, dv), normal)
    t = wp.dot(wp.cross(gap, du), normal)
    if (denom > 1.0e-12 * wp.length_sq(du) * wp.length_sq(dv)
            and s >= 0.0 and s <= denom and t >= 0.0 and t <= denom):
        height = wp.dot(gap, normal)
        return height * height / denom
    return wp.min(wp.min(ms_point_segment_sq(p, a, b), ms_point_segment_sq(q, a, b)),
                  wp.min(ms_point_segment_sq(a, p, q), ms_point_segment_sq(b, p, q)))


@wp.func
def ms_eval_edge(
    edge_id: int,
    u0: int,
    u1: int,
    p: wp.vec3,
    q: wp.vec3,
    e_lo: wp.vec3,
    e_hi: wp.vec3,
    ring0: Ring,
    ring1: Ring,
    cand: int,
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    ids: wp.vec4i,
    dists: wp.vec4,
    rev: wp.array2d[int],
    rev_col: int,
    scatter: bool,
    spatial: bool,
    box_checked: bool,
):
    if cand < 0 or cand == edge_id:
        return ids, dists
    if cand < edge_id:
        if scatter:
            if spatial:
                # Larger key means smaller original query ID. Zero is empty.
                hint_other = edges[cand]
                hint_v0, hint_v1 = hint_other[0], hint_other[1]
                if u0 != hint_v0 and u0 != hint_v1 and u1 != hint_v0 and u1 != hint_v1:
                    hint_a, hint_b = positions[hint_v0], positions[hint_v1]
                    if box_distance_squared(e_lo, e_hi, wp.min(hint_a, hint_b), wp.max(hint_a, hint_b)) < dists[3]:
                        wp.atomic_max(rev, cand, rev_col, 2147483647 - edge_id)
            else:
                wp.atomic_exch(rev, cand, rev_col, edge_id)
        return ids, dists
    if dists[3] <= 0.0 or cand == ids[0] or cand == ids[1] or cand == ids[2] or cand == ids[3]:
        return ids, dists
    other = edges[cand]
    v0, v1 = other[0], other[1]
    if not accepts(ring0, v0) or u0 == v0 or u0 == v1 or u1 == v0 or u1 == v1:
        return ids, dists
    a, b = positions[v0], positions[v1]
    if not box_checked:
        if box_distance_squared(wp.min(a, b), wp.max(a, b), e_lo, e_hi) >= dists[3]:
            return ids, dists
    d2 = edge_distance_squared(p, q, a, b)
    if spatial:
        # Only a very tight pair needs the numerically stable ranking. A
        # larger ordinary gap cannot improve a full row and is rejected here.
        u, v = q - p, b - a
        near_limit = 1.0e-5 * wp.max(wp.length_sq(u), wp.length_sq(v))
        if d2 > near_limit and d2 >= dists[3]:
            return ids, dists
        if d2 <= near_limit:
            d2 = ms_near_edge_distance(p, q, a, b)
    if d2 >= dists[3]:
        return ids, dists
    if d2 >= CREASE_SQUARED:
        if ring_contains(ring0, v0) or ring_contains(ring0, v1) or ring_contains(ring1, v0) or ring_contains(ring1, v1):
            return ids, dists
    return insert_contact(ids, dists, cand, d2)


@wp.kernel
def ms_warp_begin_step_kernel(
    counts: wp.array[int],
    state: wp.array[int],
    stride: int,
    radius: float,
    radius_sq: float,
    last_radius: wp.array[float],
    last_radius_sq: wp.array[float],
    motion_scratch: wp.array[float],
    always_vt: bool,
    track_budget: bool,
):
    counts[0] = 0
    counts[1] = 0
    cur_step = state[0] + 1
    state[0] = cur_step
    since_disc = state[1] + 1
    state[1] = since_disc
    if cur_step == 0 or since_disc >= stride or last_radius[0] != radius or last_radius_sq[0] != radius_sq:
        state[2] = 1
    else:
        state[2] = 0
    state[3] = wp.where(always_vt, 1, 0)
    last_radius[0] = radius
    last_radius_sq[0] = radius_sq
    if track_budget:
        motion_scratch[0] = 0.0
        motion_scratch[1] = 1.0e20
        motion_scratch[2] = 1.0e20
        motion_scratch[3] = 1.0e20
        motion_scratch[4] = -1.0e20
        motion_scratch[5] = -1.0e20
        motion_scratch[6] = -1.0e20


@wp.kernel
def ms_warp_gather_cfl_kernel(
    positions: wp.array[wp.vec3],
    virt_info: wp.array[wp.vec4i],
    virt_t: wp.array[float],
    query_pos: wp.array[wp.vec3],
    prev_disc_pos: wp.array[wp.vec3],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    total_q: int,
    spatial: bool,
):
    tid = wp.tid()
    if tid >= total_q:
        return
    if tid < v_count:
        p = positions[tid]
        if state[0] > 0:
            dp_step = p - query_pos[tid]
            dp_cum = p - prev_disc_pos[tid]
            relative = False
            if spatial:
                anchor_delta = positions[0] - prev_disc_pos[0]
                relative = wp.length_sq(dp_cum - anchor_delta) >= radius_sq * (0.125 * 0.125)
            if relative or wp.length_sq(dp_step) > radius_sq * MS_CFL_STEP_SQ or wp.length_sq(dp_cum) > radius_sq * MS_CFL_CUM_SQ:
                wp.atomic_max(state, 2, 1)
        query_pos[tid] = p
    else:
        vi = virt_info[tid - v_count]
        t = virt_t[tid - v_count]
        p0 = positions[vi[0]]
        p1 = positions[vi[1]]
        query_pos[tid] = p0 + (p1 - p0) * t


@wp.kernel
def ms_warp_build_tri_meshlet_boxes_kernel(
    positions: wp.array[wp.vec3],
    slot_faces: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    meshlet_lo: wp.array[wp.vec3],
    meshlet_hi: wp.array[wp.vec3],
    state: wp.array[int],
    face_count: int,
    meshlet_count: int,
):
    if state[2] == 0 and state[3] == 0:
        return
    m = wp.tid() // 32
    lane = wp.tid() & 31
    if m >= meshlet_count:
        return
    slot = m * 32 + lane
    lo = wp.vec3(1.0e20)
    hi = wp.vec3(-1.0e20)
    if slot < face_count:
        fv = slot_faces[slot]
        a, b, c = positions[fv[0]], positions[fv[1]], positions[fv[2]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        tri_lo[slot] = lo
        tri_hi[slot] = hi
    t_lo_x = wp.tile_min(wp.tile(lo[0]))
    t_lo_y = wp.tile_min(wp.tile(lo[1]))
    t_lo_z = wp.tile_min(wp.tile(lo[2]))
    t_hi_x = wp.tile_max(wp.tile(hi[0]))
    t_hi_y = wp.tile_max(wp.tile(hi[1]))
    t_hi_z = wp.tile_max(wp.tile(hi[2]))
    if lane == 0:
        meshlet_lo[m] = wp.vec3(wp.tile_extract(t_lo_x, 0), wp.tile_extract(t_lo_y, 0), wp.tile_extract(t_lo_z, 0))
        meshlet_hi[m] = wp.vec3(wp.tile_extract(t_hi_x, 0), wp.tile_extract(t_hi_y, 0), wp.tile_extract(t_hi_z, 0))


@wp.kernel
def ms_warp_build_super_boxes_kernel(
    meshlet_lo: wp.array[wp.vec3],
    meshlet_hi: wp.array[wp.vec3],
    super_lo: wp.array[wp.vec3],
    super_hi: wp.array[wp.vec3],
    state: wp.array[int],
    meshlet_count: int,
    super_count: int,
):
    if state[2] == 0 and state[3] == 0:
        return
    sb = wp.tid() // 32
    lane = wp.tid() & 31
    if sb >= super_count:
        return
    m = sb * 32 + lane
    lo = wp.vec3(1.0e20)
    hi = wp.vec3(-1.0e20)
    if m < meshlet_count:
        lo = meshlet_lo[m]
        hi = meshlet_hi[m]
    t_lo_x = wp.tile_min(wp.tile(lo[0]))
    t_lo_y = wp.tile_min(wp.tile(lo[1]))
    t_lo_z = wp.tile_min(wp.tile(lo[2]))
    t_hi_x = wp.tile_max(wp.tile(hi[0]))
    t_hi_y = wp.tile_max(wp.tile(hi[1]))
    t_hi_z = wp.tile_max(wp.tile(hi[2]))
    if lane == 0:
        super_lo[sb] = wp.vec3(wp.tile_extract(t_lo_x, 0), wp.tile_extract(t_lo_y, 0), wp.tile_extract(t_lo_z, 0))
        super_hi[sb] = wp.vec3(wp.tile_extract(t_hi_x, 0), wp.tile_extract(t_hi_y, 0), wp.tile_extract(t_hi_z, 0))


@wp.kernel
def ms_warp_query_vt_kernel(
    positions: wp.array[wp.vec3],
    query_pos: wp.array[wp.vec3],
    prev_disc_pos: wp.array[wp.vec3],
    query_order: wp.array[int],
    virt_info: wp.array[wp.vec4i],
    rings: Rings,
    slot_faces: wp.array[wp.vec4i],
    face_adj4: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    meshlet_lo: wp.array[wp.vec3],
    meshlet_hi: wp.array[wp.vec3],
    super_lo: wp.array[wp.vec3],
    super_hi: wp.array[wp.vec3],
    vt_prev: wp.array2d[wp.vec4i],
    counts: wp.array[int],
    vt_query: wp.array[int],
    vt_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    total_q: int,
    super_count: int,
):
    if state[2] == 0 and state[3] == 0:
        return
    tid = wp.tid()
    if tid == 0 and state[2] != 0:
        state[1] = 0
    lane = tid & 31
    q_idx = wp.min(tid, total_q - 1)
    active = tid < total_q
    rv = query_order[q_idx]
    is_virt = rv >= v_count
    new_phase = state[0] & 1
    old_phase = 1 - new_phase

    ids = wp.vec4i(-1)
    dists = wp.vec4(radius_sq)

    # Warm-start from previous top-4 + adjacent faces
    if active:
        u0 = rv
        u1 = rv
        if is_virt:
            vi = virt_info[rv - v_count]
            u0 = vi[0]
            u1 = vi[1]
        p = query_pos[rv]
        if not is_virt and state[2] != 0:
            prev_disc_pos[rv] = p
        ring0 = load_ring(rings, u0)
        ring1 = load_ring(rings, u1)
        own = vt_prev[old_phase, rv]
        for k in range(4):
            s = ms_select4(own, k)
            if s >= 0:
                ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, s, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)
        for k in range(2):
            s = ms_select4(ids, k)
            if s >= 0:
                fa = face_adj4[s]
                for j in range(3):
                    nf = ms_select4(fa, j)
                    if nf >= 0:
                        ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, nf, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)

        for sb in range(super_count):
            if box_distance_squared(super_lo[sb], super_hi[sb], p, p) >= dists[3]:
                continue
            meshlets = box_mask(meshlet_lo, meshlet_hi, sb * 32, p, p, dists[3])
            while meshlets != wp.uint32(0):
                mi, meshlets = pop_first(meshlets)
                start_face = (sb * 32 + mi) * 32
                faces = box_mask(tri_lo, tri_hi, start_face, p, p, dists[3])
                while faces != wp.uint32(0):
                    fi, faces = pop_first(faces)
                    ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, start_face + fi,
                        positions, slot_faces, tri_lo, tri_hi, True, ids, dists)

        vt_prev[new_phase, rv] = ids

    emit_cnt = int(0)
    if active and not is_virt:
        emit_cnt = int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=0)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        slot = ms_select4(ids, k)
        vt_query[start + k] = rv
        vt_target[start + k] = slot_faces[slot][3]


@wp.kernel
def ms_warp_reuse_vt_kernel(
    positions: wp.array[wp.vec3],
    query_pos: wp.array[wp.vec3],
    virt_info: wp.array[wp.vec4i],
    rings: Rings,
    slot_faces: wp.array[wp.vec4i],
    face_adj4: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    vt_prev: wp.array2d[wp.vec4i],
    counts: wp.array[int],
    vt_query: wp.array[int],
    vt_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    total_q: int,
):
    if state[2] != 0 or state[3] != 0:
        return
    rv = wp.tid()
    lane = rv & 31
    active = rv < total_q
    is_virt = rv >= v_count
    new_phase = state[0] & 1
    old_phase = 1 - new_phase

    ids = wp.vec4i(-1)
    dists = wp.vec4(radius_sq)

    if active:
        u0 = rv
        u1 = rv
        if is_virt:
            vi = virt_info[rv - v_count]
            u0 = vi[0]
            u1 = vi[1]
        p = query_pos[rv]
        ring0 = load_ring(rings, u0)
        ring1 = load_ring(rings, u1)

        own = vt_prev[old_phase, rv]
        for k in range(4):
            s = ms_select4(own, k)
            if s >= 0:
                ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, s, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        if not is_virt:
            for k in range(6):
                nb = ms_select8(ring0.direct, k)
                if nb < 0:
                    break
                nb_vt = vt_prev[old_phase, nb]
                for m in range(4):
                    ns = ms_select4(nb_vt, m)
                    if ns < 0:
                        break
                    ids, dists = ms_eval_tri(u0, u1, False, p, ring0, ring1, ns, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
        else:
            for k in range(2):
                s0 = ms_select4(vt_prev[old_phase, u0], k)
                s1 = ms_select4(vt_prev[old_phase, u1], k)
                if s0 >= 0:
                    ids, dists = ms_eval_tri(u0, u1, True, p, ring0, ring1, s0, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
                if s1 >= 0:
                    ids, dists = ms_eval_tri(u0, u1, True, p, ring0, ring1, s1, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        surv = ids
        for j in range(4):
            s = ms_select4(surv, j)
            if s >= 0:
                fa = face_adj4[s]
                for m in range(4):
                    nf = ms_select4(fa, m)
                    if nf < 0:
                        break
                    ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, nf, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        vt_prev[new_phase, rv] = ids

    emit_cnt = int(0)
    if active and not is_virt:
        emit_cnt = int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=0)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        slot = ms_select4(ids, k)
        vt_query[start + k] = rv
        vt_target[start + k] = slot_faces[slot][3]


@wp.struct
class DiscoveryBoxes:
    # Current only during spatial discovery. Never read these on reuse steps.
    tri_lo: wp.array[wp.vec3]
    tri_hi: wp.array[wp.vec3]
    meshlet_lo: wp.array[wp.vec3]
    meshlet_hi: wp.array[wp.vec3]
    super_lo: wp.array[wp.vec3]
    super_hi: wp.array[wp.vec3]


@wp.struct
class SpatialEdgeBoxes:
    order: wp.array[int]
    edge_lo: wp.array[wp.vec3]
    edge_hi: wp.array[wp.vec3]
    leaf_lo: wp.array[wp.vec3]
    leaf_hi: wp.array[wp.vec3]
    leaf_max: wp.array[int]
    block_lo: wp.array[wp.vec3]
    block_hi: wp.array[wp.vec3]
    block_max: wp.array[int]
    group_lo: wp.array[wp.vec3]
    group_hi: wp.array[wp.vec3]
    group_max: wp.array[int]


@wp.kernel
def ms_warp_fit_spatial_edges_kernel(
    positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i],
    boxes: SpatialEdgeBoxes, state: wp.array[int],
):
    if state[2] == 0:
        return
    i = wp.tid()
    edge = edges[boxes.order[i]]
    a, b = positions[edge[0]], positions[edge[1]]
    boxes.edge_lo[i] = wp.min(a, b)
    boxes.edge_hi[i] = wp.max(a, b)


@wp.kernel
def ms_warp_fit_spatial_leaves_kernel(boxes: SpatialEdgeBoxes, state: wp.array[int],
                                     edge_count: int, leaf_width: int):
    if state[2] == 0:
        return
    leaf = wp.tid()
    first = leaf * leaf_width
    lo, hi = wp.vec3(boxes.edge_lo[first]), wp.vec3(boxes.edge_hi[first])
    largest = int(boxes.order[first])
    for i in range(first + 1, wp.min(first + leaf_width, edge_count)):
        lo = wp.min(lo, boxes.edge_lo[i])
        hi = wp.max(hi, boxes.edge_hi[i])
        largest = wp.max(largest, boxes.order[i])
    boxes.leaf_lo[leaf] = lo
    boxes.leaf_hi[leaf] = hi
    boxes.leaf_max[leaf] = largest


@wp.kernel
def ms_warp_fit_subgroups_kernel(boxes: SpatialEdgeBoxes, state: wp.array[int],
                                     leaf_count: int, leaves_per_block: int):
    if state[2] == 0:
        return
    block = wp.tid()
    first = block * leaves_per_block
    lo, hi = wp.vec3(boxes.leaf_lo[first]), wp.vec3(boxes.leaf_hi[first])
    largest = int(boxes.leaf_max[first])
    for i in range(first + 1, wp.min(first + leaves_per_block, leaf_count)):
        lo = wp.min(lo, boxes.leaf_lo[i])
        hi = wp.max(hi, boxes.leaf_hi[i])
        largest = wp.max(largest, boxes.leaf_max[i])
    boxes.group_lo[block] = lo
    boxes.group_hi[block] = hi
    boxes.group_max[block] = largest


@wp.kernel
def ms_warp_fit_spatial_blocks_kernel(boxes: SpatialEdgeBoxes, state: wp.array[int],
                                     leaf_count: int, leaves_per_block: int):
    if state[2] == 0:
        return
    block = wp.tid()
    first = block * leaves_per_block
    lo, hi = wp.vec3(boxes.leaf_lo[first]), wp.vec3(boxes.leaf_hi[first])
    largest = int(boxes.leaf_max[first])
    for i in range(first + 1, wp.min(first + leaves_per_block, leaf_count)):
        lo = wp.min(lo, boxes.leaf_lo[i])
        hi = wp.max(hi, boxes.leaf_hi[i])
        largest = wp.max(largest, boxes.leaf_max[i])
    boxes.block_lo[block] = lo
    boxes.block_hi[block] = hi
    boxes.block_max[block] = largest


@wp.kernel
def ms_warp_fit_spatial_groups_kernel(boxes: SpatialEdgeBoxes, state: wp.array[int], block_count: int):
    if state[2] == 0:
        return
    group = wp.tid()
    first = group * 8
    lo, hi = wp.vec3(boxes.block_lo[first]), wp.vec3(boxes.block_hi[first])
    largest = int(boxes.block_max[first])
    for i in range(first + 1, wp.min(first + 8, block_count)):
        lo = wp.min(lo, boxes.block_lo[i])
        hi = wp.max(hi, boxes.block_hi[i])
        largest = wp.max(largest, boxes.block_max[i])
    boxes.group_lo[group] = lo
    boxes.group_hi[group] = hi
    boxes.group_max[group] = largest


@wp.func
def ms_seed_ee4(
    edge_id: int, u0: int, u1: int, p: wp.vec3, q: wp.vec3, e_lo: wp.vec3, e_hi: wp.vec3,
    ring0: Ring, ring1: Ring, positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i],
    ee_prev: wp.array2d[wp.vec4i], ee_rev: wp.array2d[int], old_phase: int,
    spatial: bool, ids: wp.vec4i, dists: wp.vec4,
):
    own = ee_prev[old_phase, edge_id]

    # 1) Own previous top-4
    for k in range(4):
        cand = ms_select4(own, k)
        if cand >= 0:
            ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)

    # 2) Consume reverse hints from old_phase
    for k in range(4):
        h = ee_rev[edge_id, old_phase * 4 + k]
        if (spatial and h > 0) or (not spatial and h >= 0):
            ee_rev[edge_id, old_phase * 4 + k] = 0 if spatial else -1
            if spatial:
                h = 2147483647 - h
            ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, h, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)
    return ids, dists


@wp.kernel
def ms_warp_ee_kernel(
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    edge_virt_span: wp.array[wp.vec2i],
    rings: Rings,
    slot_face_edges: wp.array[wp.vec4i],
    edge_adj4: wp.array[wp.vec4i],
    vt_prev: wp.array2d[wp.vec4i],
    ee_prev: wp.array2d[wp.vec4i],
    ee_rev: wp.array2d[int],
    counts: wp.array[int],
    ee_query: wp.array[int],
    ee_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    edge_count: int,
    high_recall: bool,
    spatial: bool,
    boxes: DiscoveryBoxes,
    order: wp.array[int],
):
    # Spatial discovery writes the same buffers on the complementary steps.
    if spatial and state[2] != 0:
        return
    edge_id = wp.tid()
    lane = edge_id & 31
    active = edge_id < edge_count
    if spatial and active:
        # Keep neighboring query lanes together for coherent block and leaf reads.
        edge_id = order[edge_id]
    step = state[0]
    is_disc = state[2] != 0
    new_phase = step & 1
    old_phase = 1 - new_phase

    ids = wp.vec4i(-1)
    dists = wp.vec4(radius_sq)

    if active:
        edge = edges[edge_id]
        u0, u1 = edge[0], edge[1]
        p, q = positions[u0], positions[u1]
        e_lo, e_hi = wp.min(p, q), wp.max(p, q)
        ring0, ring1 = load_ring(rings, u0), load_ring(rings, u1)
        ids, dists = ms_seed_ee4(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, positions, edges,
                                 ee_prev, ee_rev, old_phase, spatial, ids, dists)

        # 3) VT-derived faces from endpoints + virtual interior samples
        vt0 = vt_prev[new_phase, u0]
        vt1 = vt_prev[new_phase, u1]
        vspan = edge_virt_span[edge_id]
        v_base = v_count + vspan[0]
        v_cnt = vspan[1]
        f_lim = wp.where(is_disc or high_recall, 4, 2)
        total_q = 2 + v_cnt
        for qi in range(total_q):
            vts = vt0
            if qi == 1:
                vts = vt1
            elif qi >= 2:
                vts = vt_prev[new_phase, v_base + (qi - 2)]
            for fj in range(f_lim):
                f_slot = ms_select4(vts, fj)
                if f_slot < 0:
                    continue
                if qi == 1 and (f_slot == vt0[0] or f_slot == vt0[1] or f_slot == vt0[2] or f_slot == vt0[3]):
                    continue
                fe = slot_face_edges[f_slot]
                do_scat = (is_disc or high_recall) and fj <= 1
                if fe[3] <= edge_id and not do_scat:
                    continue
                for k in range(3):
                    cand = ms_select4(fe, k)
                    ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, new_phase * 4 + ((edge_id + qi + fj + k + step) & 3), do_scat, spatial, False)

        # 4) Topological neighbor propagation (ST-kNN Graph-JFA rotating top-2)
        adj_e = edge_adj4[edge_id]
        sec_slot = 1 + (step % 3)
        for k in range(4):
            ne = ms_select4(adj_e, k)
            if ne < 0:
                break
            n_own = ee_prev[old_phase, ne]
            if n_own[0] >= 0:
                ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, n_own[0], positions, edges, ids, dists, ee_rev, 0, False, spatial, False)
                sec = ms_select4(n_own, sec_slot)
                if sec < 0:
                    sec = n_own[1]
                if sec >= 0:
                    ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, sec, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)

        # 5) Split Top-4 wing expansion (PR #63): closest + rotating secondary live entry
        p0 = ids[0]
        p1 = ms_select4(ids, sec_slot)
        if p1 < 0:
            p1 = ids[1]
        if p0 >= 0:
            w0 = edge_adj4[p0]
            for k in range(4):
                cand = ms_select4(w0, k)
                if cand < 0:
                    break
                ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)
        if p1 >= 0 and p1 != p0:
            w1 = edge_adj4[p1]
            for k in range(4):
                cand = ms_select4(w1, k)
                if cand < 0:
                    break
                ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)

        # Spatial edge recovery also covers contacts with no endpoint VT seed.
        if high_recall and is_disc and not spatial:
            for sb in range(boxes.super_lo.shape[0]):
                if box_distance_squared(boxes.super_lo[sb], boxes.super_hi[sb], e_lo, e_hi) >= dists[3]:
                    continue
                meshlets = box_mask(boxes.meshlet_lo, boxes.meshlet_hi, sb * 32, e_lo, e_hi, dists[3])
                while meshlets != wp.uint32(0):
                    mi, meshlets = pop_first(meshlets)
                    start_face = (sb * 32 + mi) * 32
                    faces = box_mask(boxes.tri_lo, boxes.tri_hi, start_face, e_lo, e_hi, dists[3])
                    while faces != wp.uint32(0):
                        fi, faces = pop_first(faces)
                        fe = slot_face_edges[start_face + fi]
                        if fe[3] <= edge_id:
                            continue
                        for j in range(3):
                            candidate = ms_select4(fe, j)
                            if candidate > edge_id:
                                ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1,
                                    candidate, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)

        ee_prev[new_phase, edge_id] = ids

    emit_cnt = int(0)
    if active:
        emit_cnt = int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=1)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        ee_query[start + k] = edge_id
        ee_target[start + k] = ms_select4(ids, k)


def _build_meshlet_warp_topology(rest_positions, faces, edges, query_radius, *, build_crease=False):
    """Build spatially ordered 32-face meshlets, virtual edge samples, and wing adjacency."""
    rest = np.asarray(rest_positions, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    f_count = len(f_arr)
    e_count = len(edges)

    face_centroids = rest[f_arr].mean(axis=1)
    face_order = spatial_order(face_centroids)

    slot_faces = np.empty((f_count, 4), dtype=np.int32)
    slot_faces[:, :3] = f_arr[face_order]
    slot_faces[:, 3] = face_order

    # Incidence lists use Morton slot order. The output target ID stays
    # in slot_faces[:, 3], in the original face numbering.
    slot_face_edges = np.empty((f_count, 4), dtype=np.int32)
    slot_face_edges[:, :3] = face_edge_ids(slot_faces[:, :3], edges)
    slot_face_edges[:, 3] = slot_face_edges[:, :3].max(axis=1)
    sides = slot_face_edges[:, :3].tolist()
    incident = [[] for _ in range(e_count)]
    for slot, row in enumerate(sides):
        for edge in row:
            incident[edge].append(slot)

    face_adj4 = np.full((f_count, 4), -1, dtype=np.int32)
    for slot, row in enumerate(sides):
        adjacent = list(dict.fromkeys(other for e in row for other in incident[e] if other != slot))[:4]
        face_adj4[slot, :len(adjacent)] = adjacent

    # Keep triangle wings first, then pad with incident edges in ID order.
    vert_edges = [[] for _ in range(len(rest))]
    ends = edges.tolist()
    for ei, (a, b) in enumerate(ends):
        vert_edges[a].append(ei)
        vert_edges[b].append(ei)
    edge_adj4 = np.full((e_count, 4), -1, dtype=np.int32)
    for ei, (a, b) in enumerate(ends):
        wings = list(dict.fromkeys(e for slot in incident[ei] for e in sides[slot] if e != ei))[:4]
        if len(wings) < 4:
            for ne in vert_edges[a] + vert_edges[b]:
                if ne != ei and ne not in wings:
                    wings.append(ne)
                    if len(wings) == 4:
                        break
        edge_adj4[ei, :len(wings)] = wings

    # Virtual interior edge samples on long edges (> 2r)
    v_thresh = 2.0 * query_radius
    v_space = 2.0 * query_radius
    edge_virt_span = np.zeros((e_count, 2), dtype=np.int32)
    virt_info_list = []
    virt_t_list = []
    virt_pos_list = []
    edge_lens = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
    long_edges = np.flatnonzero(edge_lens > v_thresh)
    for ei in long_edges:
        k = min(16, max(1, int(np.ceil(float(edge_lens[ei]) / v_space)) - 1))
        off = len(virt_info_list)
        edge_virt_span[ei] = (off, k)
        a, b = int(edges[ei, 0]), int(edges[ei, 1])
        pa, pb = rest[a], rest[b]
        for j in range(1, k + 1):
            t = float(j) / float(k + 1)
            virt_info_list.append((a, b, int(ei), -1))
            virt_t_list.append(t)
            virt_pos_list.append(pa + (pb - pa) * t)

    if virt_info_list:
        virt_info = np.asarray(virt_info_list, dtype=np.int32)
        virt_t = np.asarray(virt_t_list, dtype=np.float32)
        all_q_pos = np.vstack((rest, np.asarray(virt_pos_list, dtype=np.float32)))
    else:
        virt_info = np.zeros((1, 4), dtype=np.int32)
        virt_t = np.zeros(1, dtype=np.float32)
        all_q_pos = rest

    vert_crease8 = None
    if build_crease:
        v_count = len(rest)
        vert_crease8 = np.full((v_count, 8), -1, dtype=np.int32)
        crease_lists = [[] for _ in range(v_count)]
        sf = slot_faces[:, :3].tolist()
        for ei, inc in enumerate(incident):
            if len(inc) < 2:
                continue
            p, q = ends[ei]
            pq = p + q
            if len(inc) == 2:
                s0, s1 = inc
                a0, b0, c0 = sf[s0]
                a1, b1, c1 = sf[s1]
                v0 = a0 + b0 + c0 - pq
                v1 = a1 + b1 + c1 - pq
                if v0 != v1:
                    if v0 != p and v0 != q:
                        l0 = crease_lists[v0]
                        if len(l0) < 8 and s1 not in l0:
                            l0.append(s1)
                    if v1 != p and v1 != q:
                        l1 = crease_lists[v1]
                        if len(l1) < 8 and s0 not in l1:
                            l1.append(s0)
            else:
                opp = [sf[s][0] + sf[s][1] + sf[s][2] - pq for s in inc]
                for i, vi in enumerate(opp):
                    if vi == p or vi == q:
                        continue
                    lv = crease_lists[vi]
                    if len(lv) >= 8:
                        continue
                    for j, sj in enumerate(inc):
                        if i != j and opp[j] != vi and sj not in lv:
                            lv.append(sj)
                            if len(lv) == 8:
                                break
        # Fill remaining spare slots with non-incident faces sharing a 1-ring vertex
        # (covers multi-face folds like 3-face fans excluded by the 1-ring crease rule).
        vert_faces = [[] for _ in range(v_count)]
        for s, (a, b, c) in enumerate(sf):
            vert_faces[a].append(s)
            if b != a:
                vert_faces[b].append(s)
            if c != a and c != b:
                vert_faces[c].append(s)
        vert_nbrs = [[] for _ in range(v_count)]
        for p, q in ends:
            vert_nbrs[p].append(q)
            vert_nbrs[q].append(p)
        for vi, lv in enumerate(crease_lists):
            if len(lv) >= 8 or not vert_nbrs[vi]:
                continue
            inc_set = set(vert_faces[vi])
            seen = set(lv)
            for nb in vert_nbrs[vi]:
                for s in vert_faces[nb]:
                    if s not in inc_set and s not in seen:
                        lv.append(s)
                        seen.add(s)
                        if len(lv) == 8:
                            break
                if len(lv) == 8:
                    break
        for vi, lv in enumerate(crease_lists):
            if lv:
                vert_crease8[vi, :len(lv)] = lv

    query_order = spatial_order(all_q_pos)
    return slot_faces, slot_face_edges, face_adj4, edge_adj4, edge_virt_span, virt_info, virt_t, len(virt_info_list), query_order, vert_crease8


@wp.func
def ms_local_face(is_virt: bool, ring0: Ring, ring1: Ring, fv: wp.vec4i):
    a, b, c = fv[0], fv[1], fv[2]
    if not is_virt:
        return ring_contains(ring0, a) or ring_contains(ring0, b) or ring_contains(ring0, c)
    count = (
        int(ring_contains(ring0, a) or ring_contains(ring1, a))
        + int(ring_contains(ring0, b) or ring_contains(ring1, b))
        + int(ring_contains(ring0, c) or ring_contains(ring1, c))
    )
    return count >= 2


@wp.func
def ms_eval_tri8(
    u0: int,
    u1: int,
    is_virt: bool,
    p: wp.vec3,
    ring0: Ring,
    ring1: Ring,
    cand_slot: int,
    positions: wp.array[wp.vec3],
    slot_faces: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    use_box: bool,
    ids: vec8i,
    dists: vec8f,
    defer_box: bool = False,
):
    if dists[7] <= 0.0 or cand_slot < 0:
        return ids, dists
    if (
        cand_slot == ids[0]
        or cand_slot == ids[1]
        or cand_slot == ids[2]
        or cand_slot == ids[3]
        or cand_slot == ids[4]
        or cand_slot == ids[5]
        or cand_slot == ids[6]
        or cand_slot == ids[7]
    ):
        return ids, dists
    if use_box and not defer_box:
        if box_distance_squared(tri_lo[cand_slot], tri_hi[cand_slot], p, p) >= dists[7]:
            return ids, dists
    fv = slot_faces[cand_slot]
    a, b, c = fv[0], fv[1], fv[2]
    if not accepts(ring0, a) or u0 == a or u0 == b or u0 == c:
        return ids, dists
    if is_virt and (u1 == a or u1 == b or u1 == c):
        return ids, dists
    pa, pb, pc = positions[a], positions[b], positions[c]
    if not use_box:
        if box_distance_squared(wp.min(pa, wp.min(pb, pc)), wp.max(pa, wp.max(pb, pc)), p, p) >= dists[7]:
            return ids, dists
    d2 = triangle_distance_squared(p, pa, pb, pc)
    if d2 >= dists[7]:
        return ids, dists
    if d2 >= CREASE_SQUARED and ms_local_face(is_virt, ring0, ring1, fv):
        return ids, dists
    # A face mask uses an earlier cutoff. Recheck the latest bound even
    # when the triangle distance passes: FP32 can round it below the box.
    if defer_box:
        if box_distance_squared(tri_lo[cand_slot], tri_hi[cand_slot], p, p) >= dists[7]:
            return ids, dists
    return insert_contact8(ids, dists, cand_slot, d2)


@wp.func
def ms_eval_edge8(
    edge_id: int,
    u0: int,
    u1: int,
    p: wp.vec3,
    q: wp.vec3,
    e_lo: wp.vec3,
    e_hi: wp.vec3,
    ring0: Ring,
    ring1: Ring,
    cand: int,
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    ids: vec8i,
    dists: vec8f,
    rev: wp.array2d[int],
    rev_col: int,
    scatter: bool,
    spatial: bool,
    box_checked: bool,
):
    if cand < 0 or cand == edge_id:
        return ids, dists
    if cand < edge_id:
        if scatter:
            s_oe = edges[cand]
            sv0, sv1 = s_oe[0], s_oe[1]
            if u0 != sv0 and u0 != sv1 and u1 != sv0 and u1 != sv1:
                sa, sb = positions[sv0], positions[sv1]
                if box_distance_squared(e_lo, e_hi, wp.min(sa, sb), wp.max(sa, sb)) < dists[7]:
                    if spatial:
                        wp.atomic_max(rev, cand, rev_col, 2147483647 - edge_id)
                    else:
                        wp.atomic_max(rev, cand, rev_col, edge_id)
        return ids, dists
    if dists[7] <= 0.0:
        return ids, dists
    if (
        cand == ids[0]
        or cand == ids[1]
        or cand == ids[2]
        or cand == ids[3]
        or cand == ids[4]
        or cand == ids[5]
        or cand == ids[6]
        or cand == ids[7]
    ):
        return ids, dists
    oe = edges[cand]
    v0, v1 = oe[0], oe[1]
    if not accepts(ring0, v0) or u0 == v0 or u0 == v1 or u1 == v0 or u1 == v1:
        return ids, dists
    a, b = positions[v0], positions[v1]
    if not box_checked:
        if box_distance_squared(e_lo, e_hi, wp.min(a, b), wp.max(a, b)) >= dists[7]:
            return ids, dists
    d2 = edge_distance_squared(p, q, a, b)
    if spatial:
        u, v = q - p, b - a
        near_limit = 1.0e-5 * wp.max(wp.length_sq(u), wp.length_sq(v))
        if d2 > near_limit and d2 >= dists[7]:
            return ids, dists
        if d2 <= near_limit:
            d2 = ms_near_edge_distance(p, q, a, b)
    if d2 >= dists[7]:
        return ids, dists
    if d2 >= CREASE_SQUARED:
        if (
            ring_contains(ring0, v0)
            or ring_contains(ring0, v1)
            or ring_contains(ring1, v0)
            or ring_contains(ring1, v1)
        ):
            return ids, dists
    return insert_contact8(ids, dists, cand, d2)


@wp.func
def ms_seed_ee8(
    edge_id: int, u0: int, u1: int, p: wp.vec3, q: wp.vec3, e_lo: wp.vec3, e_hi: wp.vec3,
    ring0: Ring, ring1: Ring, positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i],
    ee_prev: wp.array2d[vec8i], ee_rev: wp.array2d[int], old_phase: int,
    spatial: bool, ids: vec8i, dists: vec8f,
):
    own = ee_prev[old_phase, edge_id]

    for k in range(8):
        cand = ms_select8(own, k)
        if cand < 0:
            break
        ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)

    for k in range(4):
        h = ee_rev[edge_id, old_phase * 4 + k]
        if (spatial and h > 0) or (not spatial and h >= 0):
            ee_rev[edge_id, old_phase * 4 + k] = 0 if spatial else -1
            if spatial:
                h = 2147483647 - h
            ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, h, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)
    return ids, dists


@wp.func
def point_box_mask(lo: wp.array[wp.vec3], hi: wp.array[wp.vec3], start: int,
                   p: wp.vec3, threshold: float):
    """Use a zero-based bit index, including for the last partial group."""
    mask = wp.uint32(0)
    for j in range(wp.min(32, lo.shape[0] - start)):
        hit = box_distance_squared(lo[start + j], hi[start + j], p, p) < threshold
        mask |= wp.uint32(hit) << wp.uint32(j)
    return mask


def _make_query_vt_k8_kernel(spatial, compact=False, real_only=False):
    """Specialize masked candidates without a runtime branch in the face loop."""
    @wp.kernel(module="unique", module_options=MS_MODULE_OPTIONS)
    def ms_warp_query_vt_k8_kernel(
        positions: wp.array[wp.vec3],
        query_pos: wp.array[wp.vec3],
        prev_disc_pos: wp.array[wp.vec3],
        query_order: wp.array[int],
        virt_info: wp.array[wp.vec4i],
        rings: Rings,
        slot_faces: wp.array[wp.vec4i],
        face_adj4: wp.array[wp.vec4i],
        tri_lo: wp.array[wp.vec3],
        tri_hi: wp.array[wp.vec3],
        meshlet_lo: wp.array[wp.vec3],
        meshlet_hi: wp.array[wp.vec3],
        super_lo: wp.array[wp.vec3],
        super_hi: wp.array[wp.vec3],
        vt_prev: wp.array2d[vec8i],
        counts: wp.array[int],
        vt_query: wp.array[int],
        vt_target: wp.array[int],
        state: wp.array[int],
        radius_sq: float,
        v_count: int,
        total_q: int,
        super_count: int,
    ):
        if state[2] == 0 and state[3] == 0:
            return
        tid = wp.tid()
        if tid == 0 and state[2] != 0:
            state[1] = 0
        lane = tid % wp.block_dim()
        q_idx = wp.min(tid, total_q - 1)
        active = tid < total_q
        rv = query_order[q_idx]
        if wp.static(real_only):
            is_virt = False
        else:
            is_virt = rv >= v_count
        new_phase = state[0] & 1
        old_phase = 1 - new_phase

        ids = vec8i(-1)
        dists = vec8f(radius_sq)

        if active:
            u0 = rv
            u1 = rv
            if is_virt:
                vi = virt_info[rv - v_count]
                u0 = vi[0]
                u1 = vi[1]
            p = query_pos[rv]
            if not is_virt and state[2] != 0:
                prev_disc_pos[rv] = p
            ring0 = load_ring(rings, u0)
            if wp.static(real_only):
                ring1 = ring0
            else:
                ring1 = load_ring(rings, u1)
            own = vt_prev[old_phase, rv]
            for k in range(8):
                s = ms_select8(own, k)
                if s < 0:
                    break
                ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, s, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)
            for k in range(2):
                s = ms_select8(ids, k)
                if s >= 0:
                    fa = face_adj4[s]
                    for j in range(3):
                        nf = ms_select4(fa, j)
                        if nf >= 0:
                            ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, nf, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)

            for sb in range(super_count):
                if box_distance_squared(super_lo[sb], super_hi[sb], p, p) >= dists[7]:
                    continue
                meshlets = box_mask(meshlet_lo, meshlet_hi, sb * 32, p, p, dists[7])
                while meshlets != wp.uint32(0):
                    mi, meshlets = pop_first(meshlets)
                    start_face = (sb * 32 + mi) * 32
                    if wp.static(real_only):
                        faces = point_box_mask(tri_lo, tri_hi, start_face, p, dists[7])
                    else:
                        faces = box_mask(tri_lo, tri_hi, start_face, p, p, dists[7])
                    while faces != wp.uint32(0):
                        fi, faces = pop_first(faces)
                        ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, start_face + fi,
                            positions, slot_faces, tri_lo, tri_hi, True, ids, dists, wp.static(spatial))

            vt_prev[new_phase, rv] = ids

        emit_cnt = int(0)
        if active and not is_virt:
            emit_cnt = (
                int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
                + int(ids[4] >= 0) + int(ids[5] >= 0) + int(ids[6] >= 0) + int(ids[7] >= 0)
            )
        if wp.static(compact):
            # Only real vertices with hits need a contiguous output range.
            start = int(0)
            if emit_cnt > 0:
                start = wp.atomic_add(counts, 0, emit_cnt)
        else:
            sizes = wp.tile(emit_cnt)
            offsets = wp.tile_scan_inclusive(sizes)
            total = wp.tile_sum(sizes)
            base = wp.tile_atomic_add(counts, total, offset=0)
            start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
        for k in range(emit_cnt):
            slot = ms_select8(ids, k)
            vt_query[start + k] = rv
            vt_target[start + k] = slot_faces[slot][3]

    return ms_warp_query_vt_k8_kernel


ms_warp_query_vt_k8_kernel = _make_query_vt_k8_kernel(False)
_REAL_REG_VT_K8 = _make_query_vt_k8_kernel(False, compact=False, real_only=True)
_SPATIAL_VT_K8 = _make_query_vt_k8_kernel(True)
_SMALL_VT_K8 = _make_query_vt_k8_kernel(True, compact=True)
_REAL_VT_K8 = _make_query_vt_k8_kernel(True, compact=True, real_only=True)


@wp.kernel
def ms_warp_reuse_vt_k8_kernel(
    positions: wp.array[wp.vec3],
    query_pos: wp.array[wp.vec3],
    virt_info: wp.array[wp.vec4i],
    rings: Rings,
    slot_faces: wp.array[wp.vec4i],
    face_adj4: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    vt_prev: wp.array2d[vec8i],
    counts: wp.array[int],
    vt_query: wp.array[int],
    vt_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    total_q: int,
):
    if state[2] != 0 or state[3] != 0:
        return
    rv = wp.tid()
    lane = rv & 31
    active = rv < total_q
    is_virt = rv >= v_count
    new_phase = state[0] & 1
    old_phase = 1 - new_phase

    ids = vec8i(-1)
    dists = vec8f(radius_sq)

    if active:
        u0 = rv
        u1 = rv
        if is_virt:
            vi = virt_info[rv - v_count]
            u0 = vi[0]
            u1 = vi[1]
        p = query_pos[rv]
        ring0 = load_ring(rings, u0)
        ring1 = load_ring(rings, u1)

        own = vt_prev[old_phase, rv]
        for k in range(8):
            s = ms_select8(own, k)
            if s < 0:
                break
            ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, s, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        if not is_virt:
            for k in range(6):
                nb = ms_select8(ring0.direct, k)
                if nb < 0:
                    break
                nb_vt = vt_prev[old_phase, nb]
                for m in range(4):
                    ns = ms_select8(nb_vt, m)
                    if ns < 0:
                        break
                    ids, dists = ms_eval_tri8(u0, u1, False, p, ring0, ring1, ns, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
        else:
            for k in range(2):
                s0 = ms_select8(vt_prev[old_phase, u0], k)
                s1 = ms_select8(vt_prev[old_phase, u1], k)
                if s0 >= 0:
                    ids, dists = ms_eval_tri8(u0, u1, True, p, ring0, ring1, s0, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
                if s1 >= 0:
                    ids, dists = ms_eval_tri8(u0, u1, True, p, ring0, ring1, s1, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        # Snapshot all seeds before the lower half can evict upper entries.
        # A local face can survive only inside the crease distance.
        survivors = ids  # Separate assignment makes Warp copy the vector before the loop.
        check_local = dists[4] < CREASE_SQUARED
        for j in range(8):
            s = ms_select8(survivors, j)
            if s < 0 or dists[7] <= 0.0:
                break
            if j >= 4 and check_local and ms_local_face(is_virt, ring0, ring1, slot_faces[s]):
                continue
            fa = face_adj4[s]
            for m in range(wp.where(j < 4, 4, 3)):
                nf = ms_select4(fa, m)
                if nf < 0:
                    break
                ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, nf, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        vt_prev[new_phase, rv] = ids

    emit_cnt = int(0)
    if active and not is_virt:
        emit_cnt = (
            int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
            + int(ids[4] >= 0) + int(ids[5] >= 0) + int(ids[6] >= 0) + int(ids[7] >= 0)
        )
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=0)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        slot = ms_select8(ids, k)
        vt_query[start + k] = rv
        vt_target[start + k] = slot_faces[slot][3]


@wp.kernel
def ms_warp_ee_k8_kernel(
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    edge_virt_span: wp.array[wp.vec2i],
    rings: Rings,
    slot_face_edges: wp.array[wp.vec4i],
    edge_adj4: wp.array[wp.vec4i],
    vt_prev: wp.array2d[vec8i],
    ee_prev: wp.array2d[vec8i],
    ee_rev: wp.array2d[int],
    counts: wp.array[int],
    ee_query: wp.array[int],
    ee_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    edge_count: int,
    high_recall: bool,
    spatial: bool,
    boxes: DiscoveryBoxes,
    order: wp.array[int],
):
    # Spatial discovery writes the same buffers on the complementary steps.
    if spatial and state[2] != 0:
        return
    edge_id = wp.tid()
    lane = edge_id & 31
    active = edge_id < edge_count
    if spatial and active:
        # Keep neighboring query lanes together for coherent block and leaf reads.
        edge_id = order[edge_id]
    step = state[0]
    is_disc = state[2] != 0
    new_phase = step & 1
    old_phase = 1 - new_phase

    ids = vec8i(-1)
    dists = vec8f(radius_sq)

    if active:
        edge = edges[edge_id]
        u0, u1 = edge[0], edge[1]
        p, q = positions[u0], positions[u1]
        e_lo, e_hi = wp.min(p, q), wp.max(p, q)
        ring0, ring1 = load_ring(rings, u0), load_ring(rings, u1)
        ids, dists = ms_seed_ee8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, positions, edges,
                                 ee_prev, ee_rev, old_phase, spatial, ids, dists)

        # Endpoint and virtual-sample VT lists are sorted and compact.
        # Use both halves on discovery and reuse, stopping at the first hole.
        vt0 = vt_prev[new_phase, u0]
        vt1 = vt_prev[new_phase, u1]
        vspan = edge_virt_span[edge_id]
        for qi in range(2 + vspan[1]):
            vts = vt0
            if qi == 1:
                vts = vt1
            elif qi >= 2:
                vts = vt_prev[new_phase, v_count + vspan[0] + (qi - 2)]
            for fj in range(8):
                f_slot = ms_select8(vts, fj)
                if f_slot < 0:
                    break
                if qi == 1 and (f_slot == vt0[0] or f_slot == vt0[1] or f_slot == vt0[2] or f_slot == vt0[3]
                                or f_slot == vt0[4] or f_slot == vt0[5] or f_slot == vt0[6] or f_slot == vt0[7]):
                    continue
                fe = slot_face_edges[f_slot]
                # Offset the upper half by two so its first two reverse hints
                # do not compete with the corresponding lower-half hints.
                rank = fj & 3
                do_scat = (is_disc or high_recall) and rank <= 1
                if fe[3] <= edge_id and not do_scat:
                    continue
                hint = edge_id + qi + rank + (fj >> 2) * 2 + step
                for k in range(3):
                    cand = ms_select4(fe, k)
                    ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand,
                        positions, edges, ids, dists, ee_rev, new_phase * 4 + ((hint + k) & 3), do_scat, spatial, False)

        adj_e = edge_adj4[edge_id]
        sec_slot = 1 + (step % 3)
        for k in range(4):
            ne = ms_select4(adj_e, k)
            if ne < 0:
                break
            n_own = ee_prev[old_phase, ne]
            if n_own[0] >= 0:
                ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, n_own[0], positions, edges, ids, dists, ee_rev, 0, False, spatial, False)
                sec = ms_select8(n_own, sec_slot)
                if sec < 0:
                    sec = n_own[1]
                if sec >= 0:
                    ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, sec, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)

        p0 = ids[0]
        p1 = ms_select8(ids, sec_slot)
        if p1 < 0:
            p1 = ids[1]
        if p0 >= 0:
            w0 = edge_adj4[p0]
            for k in range(4):
                cand = ms_select4(w0, k)
                if cand < 0:
                    break
                ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)
        if p1 >= 0 and p1 != p0:
            w1 = edge_adj4[p1]
            for k in range(4):
                cand = ms_select4(w1, k)
                if cand < 0:
                    break
                ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)

        # Spatial edge recovery also covers contacts with no endpoint VT seed.
        if high_recall and is_disc and not spatial:
            for sb in range(boxes.super_lo.shape[0]):
                if box_distance_squared(boxes.super_lo[sb], boxes.super_hi[sb], e_lo, e_hi) >= dists[7]:
                    continue
                meshlets = box_mask(boxes.meshlet_lo, boxes.meshlet_hi, sb * 32, e_lo, e_hi, dists[7])
                while meshlets != wp.uint32(0):
                    mi, meshlets = pop_first(meshlets)
                    start_face = (sb * 32 + mi) * 32
                    faces = box_mask(boxes.tri_lo, boxes.tri_hi, start_face, e_lo, e_hi, dists[7])
                    while faces != wp.uint32(0):
                        fi, faces = pop_first(faces)
                        fe = slot_face_edges[start_face + fi]
                        if fe[3] <= edge_id:
                            continue
                        for j in range(3):
                            candidate = ms_select4(fe, j)
                            if candidate > edge_id:
                                ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1,
                                    candidate, positions, edges, ids, dists, ee_rev, 0, False, spatial, False)

        ee_prev[new_phase, edge_id] = ids

    emit_cnt = int(0)
    if active:
        emit_cnt = (
            int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
            + int(ids[4] >= 0) + int(ids[5] >= 0) + int(ids[6] >= 0) + int(ids[7] >= 0)
        )
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=1)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        ee_query[start + k] = edge_id
        ee_target[start + k] = ms_select8(ids, k)


def _spatial_leaf_width(grouped):
    # A mask holds all 32 leaves of a small block. The grouped walk visits
    # leaves directly, so use wider leaves there to keep that loop short.
    return 16 if grouped else 8


def _make_spatial_ee_kernel(k, grouped):
    """Keep spatial discovery independent of the much larger propagation path."""
    leaf_width = _spatial_leaf_width(grouped)
    leaves_per_block = 256 // leaf_width
    id_type = wp.vec4i if k == 4 else vec8i
    dist_type = wp.vec4 if k == 4 else vec8f
    seed = ms_seed_ee4 if k == 4 else ms_seed_ee8
    evaluate = ms_eval_edge if k == 4 else ms_eval_edge8
    select = ms_select4 if k == 4 else ms_select8

    @wp.func
    def visit_leaf(
        leaf: int, width: int, owner: int, u0: int, u1: int, p: wp.vec3, q: wp.vec3, lo: wp.vec3, hi: wp.vec3,
        ring0: Ring, ring1: Ring, positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i],
        boxes: SpatialEdgeBoxes, rev: wp.array2d[int], ids: id_type, dists: dist_type,
    ):
        for i in range(leaf * width, wp.min((leaf + 1) * width, boxes.order.shape[0])):
            cand = boxes.order[i]
            if (cand <= owner or
                    box_distance_squared(boxes.edge_lo[i], boxes.edge_hi[i], lo, hi) >= dists[k - 1]):
                continue
            ids, dists = evaluate(owner, u0, u1, p, q, lo, hi, ring0, ring1, cand,
                                  positions, edges, ids, dists, rev, 0, False, True, True)
        return ids, dists

    # Keep the near-edge correction. On T4, the K=8 register cap pays off
    # on both the grouped walk and the 32-leaf masked walk.
    @wp.kernel(module="unique", module_options=MS_MODULE_OPTIONS,
               cuda_max_registers=128 if k == 8 else None)
    def discover(
        positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i], rings: Rings,
        boxes: SpatialEdgeBoxes, prev: wp.array2d[id_type], rev: wp.array2d[int],
        counts: wp.array[int], queries: wp.array[int], targets: wp.array[int],
        state: wp.array[int], radius_sq: float, edge_count: int,
    ):
        if state[2] == 0:
            return
        tid = wp.tid()
        owner = int(0)
        phase = state[0] & 1
        ids = id_type(-1)
        dists = dist_type(radius_sq)
        count = int(0)
        if tid < edge_count:
            owner = boxes.order[tid]
            edge = edges[owner]
            u0, u1 = edge[0], edge[1]
            p, q = positions[u0], positions[u1]
            lo, hi = wp.min(p, q), wp.max(p, q)
            ring0, ring1 = load_ring(rings, u0), load_ring(rings, u1)
            ids, dists = seed(owner, u0, u1, p, q, lo, hi, ring0, ring1, positions, edges,
                              prev, rev, 1 - phase, True, ids, dists)

            blocks = boxes.block_lo.shape[0]
            if wp.static(grouped):
                for group in range(boxes.group_lo.shape[0]):
                    limit = dists[k - 1] * 1.005 + 1.0e-6
                    if (boxes.group_max[group] <= owner or
                            box_distance_squared(boxes.group_lo[group], boxes.group_hi[group], lo, hi) > limit):
                        continue
                    for block in range(group * 8, wp.min((group + 1) * 8, blocks)):
                        limit = dists[k - 1] * 1.005 + 1.0e-6
                        if (boxes.block_max[block] <= owner or
                                box_distance_squared(boxes.block_lo[block], boxes.block_hi[block], lo, hi) > limit):
                            continue
                        first = block * leaves_per_block
                        for leaf in range(first, wp.min(first + leaves_per_block, boxes.leaf_lo.shape[0])):
                            limit = dists[k - 1] * 1.005 + 1.0e-6
                            if (boxes.leaf_max[leaf] <= owner or
                                    box_distance_squared(boxes.leaf_lo[leaf], boxes.leaf_hi[leaf], lo, hi) > limit):
                                continue
                            ids, dists = visit_leaf(leaf, leaf_width, owner, u0, u1, p, q, lo, hi, ring0, ring1,
                                                    positions, edges, boxes, rev, ids, dists)
            else:
                for block in range(blocks):
                    limit = dists[k - 1] * 1.005 + 1.0e-6
                    if (boxes.block_max[block] <= owner or
                            box_distance_squared(boxes.block_lo[block], boxes.block_hi[block], lo, hi) > limit):
                        continue
                    first = block * leaves_per_block
                    # The bound only shrinks. A stale bit costs an extra leaf test, never a
                    # missed candidate. Pop the lowest bit first to preserve tie order.
                    mask = wp.uint32(0)
                    if wp.static(k == 8):
                        # Keep both loop bounds dynamic to avoid expansion of 32 leaf tests.
                        for group in range(block * 4, wp.min(block * 4 + 4, boxes.group_lo.shape[0])):
                            if (boxes.group_max[group] <= owner or
                                    box_distance_squared(boxes.group_lo[group], boxes.group_hi[group], lo, hi) > limit):
                                continue
                            for leaf in range(group * 8, wp.min(group * 8 + 8, boxes.leaf_lo.shape[0])):
                                # Evaluate the leaf box before the ID filter to keep the loop uniform.
                                leaf_dist = box_distance_squared(boxes.leaf_lo[leaf], boxes.leaf_hi[leaf], lo, hi)
                                hit = boxes.leaf_max[leaf] > owner and leaf_dist <= limit
                                mask |= wp.uint32(hit) << wp.uint32(leaf - first)
                    else:
                        for slot in range(wp.static(leaves_per_block)):
                            leaf = first + slot
                            if leaf < boxes.leaf_lo.shape[0]:
                                hit = (boxes.leaf_max[leaf] > owner and
                                       box_distance_squared(boxes.leaf_lo[leaf], boxes.leaf_hi[leaf], lo, hi) <= limit)
                                mask |= wp.uint32(hit) << wp.uint32(slot)
                    while mask != wp.uint32(0):
                        slot, mask = pop_first(mask)
                        ids, dists = visit_leaf(first + slot, leaf_width, owner, u0, u1, p, q, lo, hi, ring0, ring1,
                                                positions, edges, boxes, rev, ids, dists)
            prev[phase, owner] = ids
            for j in range(wp.static(k)):
                count += int(ids[j] >= 0)

        if wp.static(k == 8 and not grouped):
            # Reserve one contiguous range per nonempty query. The masked
            # K=8 walk can skip the tile scan and its shared storage.
            out = int(0)
            if count > 0:
                out = wp.atomic_add(counts, 1, count)
        else:
            # Padded lanes participate in the scan with zero results.
            sizes = wp.tile(count)
            offsets = wp.tile_scan_inclusive(sizes)
            base = wp.tile_atomic_add(counts, wp.tile_sum(sizes), offset=1)
            out = wp.tile_extract(base, 0) + wp.tile_extract(offsets, tid & 31) - count
        for j in range(count):
            queries[out + j] = owner
            targets[out + j] = select(ids, j)

    return discover


_SPATIAL_EE = {(k, grouped): _make_spatial_ee_kernel(k, grouped)
               for k in (4, 8) for grouped in (False, True)}


@wp.kernel(module="unique", module_options=MS_MODULE_OPTIONS)
def ms_warp_gather_cfl_budget_kernel(
    positions: wp.array[wp.vec3],
    virt_info: wp.array[wp.vec4i],
    virt_t: wp.array[float],
    query_pos: wp.array[wp.vec3],
    prev_disc_pos: wp.array[wp.vec3],
    state: wp.array[int],
    motion_scratch: wp.array[float],
    radius_sq: float,
    v_count: int,
    total_q: int,
):
    """Gather positions, test EE CFL, and reduce real-vertex step travel bounds."""
    tid = wp.tid()
    lane = tid % wp.block_dim()
    step_sq = float(0.0)
    du_lo = wp.vec3(1.0e20)
    du_hi = wp.vec3(-1.0e20)
    if tid < v_count:
        p = positions[tid]
        if state[0] > 0:
            dp_step = p - query_pos[tid]
            dp_cum = p - prev_disc_pos[tid]
            s_sq = wp.length_sq(dp_step)
            step_sq = s_sq
            du_lo = dp_step
            du_hi = dp_step
            if s_sq > radius_sq * MS_CFL_STEP_SQ or wp.length_sq(dp_cum) > radius_sq * MS_CFL_CUM_SQ:
                wp.atomic_max(state, 2, 1)
        query_pos[tid] = p
    elif tid < total_q:
        vi = virt_info[tid - v_count]
        t = virt_t[tid - v_count]
        p0 = positions[vi[0]]
        p1 = positions[vi[1]]
        query_pos[tid] = p0 + (p1 - p0) * t

    t_max_sq = wp.tile_max(wp.tile(step_sq))
    t_lo_x = wp.tile_min(wp.tile(du_lo[0]))
    t_lo_y = wp.tile_min(wp.tile(du_lo[1]))
    t_lo_z = wp.tile_min(wp.tile(du_lo[2]))
    t_hi_x = wp.tile_max(wp.tile(du_hi[0]))
    t_hi_y = wp.tile_max(wp.tile(du_hi[1]))
    t_hi_z = wp.tile_max(wp.tile(du_hi[2]))
    # Lane 0 has tid = block_idx * block_dim, so tid < v_count iff this block
    # holds at least one real vertex; padding/virtual-only blocks stay neutral.
    if lane == 0 and tid < v_count and state[0] > 0:
        b_max_sq = wp.tile_extract(t_max_sq, 0)
        if b_max_sq > 0.0:
            wp.atomic_max(motion_scratch, 0, b_max_sq)
        wp.atomic_min(motion_scratch, 1, wp.tile_extract(t_lo_x, 0))
        wp.atomic_min(motion_scratch, 2, wp.tile_extract(t_lo_y, 0))
        wp.atomic_min(motion_scratch, 3, wp.tile_extract(t_lo_z, 0))
        wp.atomic_max(motion_scratch, 4, wp.tile_extract(t_hi_x, 0))
        wp.atomic_max(motion_scratch, 5, wp.tile_extract(t_hi_y, 0))
        wp.atomic_max(motion_scratch, 6, wp.tile_extract(t_hi_z, 0))


@wp.kernel(module="unique", module_options=MS_MODULE_OPTIONS)
def ms_warp_finalize_vt_budget_kernel(
    state: wp.array[int],
    motion_scratch: wp.array[float],
    vt_budget: wp.array[float],
    radius: float,
):
    """Accumulate reversal-aware relative travel bound and raise state[3] on VT refresh."""
    if state[2] != 0:
        vt_budget[0] = 0.0
        return
    if state[0] <= 0:
        return
    max_step = wp.sqrt(motion_scratch[0])
    dx = motion_scratch[4] - motion_scratch[1]
    dy = motion_scratch[5] - motion_scratch[2]
    dz = motion_scratch[6] - motion_scratch[3]
    diam = wp.sqrt(wp.max(0.0, dx * dx + dy * dy + dz * dz))
    # Any vertex/edge/triangle point is a convex combination of vertices, so
    # min(2 * max ||u_i||, ||max u_i - min u_i||) bounds pairwise distance change.
    travel = wp.min(2.0 * max_step, diam)
    budget = vt_budget[0] + travel
    if not (budget <= radius * MS_VT_REL_BUDGET_SCALE):
        state[3] = 1
        vt_budget[0] = 0.0
    else:
        vt_budget[0] = budget


def _make_real_vt_k4_kernel():
    """Real-vertex-only K=4 VT discovery kernel for meshes with no virtual edge samples."""
    @wp.kernel(module="unique", module_options=MS_MODULE_OPTIONS)
    def ms_warp_real_query_vt_k4_kernel(
        positions: wp.array[wp.vec3],
        query_pos: wp.array[wp.vec3],
        prev_disc_pos: wp.array[wp.vec3],
        query_order: wp.array[int],
        virt_info: wp.array[wp.vec4i],
        rings: Rings,
        slot_faces: wp.array[wp.vec4i],
        face_adj4: wp.array[wp.vec4i],
        tri_lo: wp.array[wp.vec3],
        tri_hi: wp.array[wp.vec3],
        meshlet_lo: wp.array[wp.vec3],
        meshlet_hi: wp.array[wp.vec3],
        super_lo: wp.array[wp.vec3],
        super_hi: wp.array[wp.vec3],
        vt_prev: wp.array2d[wp.vec4i],
        counts: wp.array[int],
        vt_query: wp.array[int],
        vt_target: wp.array[int],
        state: wp.array[int],
        radius_sq: float,
        v_count: int,
        total_q: int,
        super_count: int,
    ):
        if state[2] == 0 and state[3] == 0:
            return
        tid = wp.tid()
        if tid == 0 and state[2] != 0:
            state[1] = 0
        lane = tid & 31
        q_idx = wp.min(tid, total_q - 1)
        active = tid < total_q
        rv = query_order[q_idx]
        new_phase = state[0] & 1
        old_phase = 1 - new_phase

        ids = wp.vec4i(-1)
        dists = wp.vec4(radius_sq)

        if active:
            p = query_pos[rv]
            if state[2] != 0:
                prev_disc_pos[rv] = p
            ring0 = load_ring(rings, rv)
            own = vt_prev[old_phase, rv]
            for k in range(4):
                s = ms_select4(own, k)
                if s >= 0:
                    ids, dists = ms_eval_tri(rv, rv, False, p, ring0, ring0, s, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)
            for k in range(2):
                s = ms_select4(ids, k)
                if s >= 0:
                    fa = face_adj4[s]
                    for j in range(3):
                        nf = ms_select4(fa, j)
                        if nf >= 0:
                            ids, dists = ms_eval_tri(rv, rv, False, p, ring0, ring0, nf, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)

            for sb in range(super_count):
                if box_distance_squared(super_lo[sb], super_hi[sb], p, p) >= dists[3]:
                    continue
                meshlets = box_mask(meshlet_lo, meshlet_hi, sb * 32, p, p, dists[3])
                while meshlets != wp.uint32(0):
                    mi, meshlets = pop_first(meshlets)
                    start_face = (sb * 32 + mi) * 32
                    faces = point_box_mask(tri_lo, tri_hi, start_face, p, dists[3])
                    while faces != wp.uint32(0):
                        fi, faces = pop_first(faces)
                        ids, dists = ms_eval_tri(rv, rv, False, p, ring0, ring0, start_face + fi,
                            positions, slot_faces, tri_lo, tri_hi, True, ids, dists)

            vt_prev[new_phase, rv] = ids

        emit_cnt = int(0)
        if active:
            emit_cnt = int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
        sizes = wp.tile(emit_cnt)
        offsets = wp.tile_scan_inclusive(sizes)
        total = wp.tile_sum(sizes)
        base = wp.tile_atomic_add(counts, total, offset=0)
        start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
        for k in range(emit_cnt):
            slot = ms_select4(ids, k)
            vt_query[start + k] = rv
            vt_target[start + k] = slot_faces[slot][3]

    return ms_warp_real_query_vt_k4_kernel


_REAL_VT_K4 = _make_real_vt_k4_kernel()


def _make_reg_high_reuse_vt_kernel(k, real_only):
    """Regular high-recall VT reuse kernel (8 direct / 4 virtual probes + crease-wing probe)."""
    id_type = wp.vec4i if k == 4 else vec8i
    dist_type = wp.vec4 if k == 4 else vec8f
    eval_tri = ms_eval_tri if k == 4 else ms_eval_tri8
    insert_fn = insert_contact if k == 4 else insert_contact8
    select_fn = ms_select4 if k == 4 else ms_select8
    last_slot = k - 1

    @wp.kernel(module="unique", module_options=MS_MODULE_OPTIONS)
    def ms_warp_reg_high_reuse_vt_kernel(
        positions: wp.array[wp.vec3],
        query_pos: wp.array[wp.vec3],
        virt_info: wp.array[wp.vec4i],
        rings: Rings,
        slot_faces: wp.array[wp.vec4i],
        face_adj4: wp.array[wp.vec4i],
        vert_crease8: wp.array[ring_type],
        tri_lo: wp.array[wp.vec3],
        tri_hi: wp.array[wp.vec3],
        vt_prev: wp.array2d[id_type],
        counts: wp.array[int],
        vt_query: wp.array[int],
        vt_target: wp.array[int],
        state: wp.array[int],
        radius_sq: float,
        v_count: int,
        total_q: int,
    ):
        if state[2] != 0 or state[3] != 0:
            return
        rv = wp.tid()
        lane = rv & 31
        active = rv < total_q
        if wp.static(real_only):
            is_virt = False
        else:
            is_virt = rv >= v_count
        new_phase = state[0] & 1
        old_phase = 1 - new_phase

        ids = id_type(-1)
        dists = dist_type(radius_sq)

        if active:
            u0 = rv
            u1 = rv
            if is_virt:
                vi = virt_info[rv - v_count]
                u0 = vi[0]
                u1 = vi[1]
            p = query_pos[rv]
            ring0 = load_ring(rings, u0)
            if wp.static(real_only):
                ring1 = ring0
            else:
                ring1 = load_ring(rings, u1)

            own = vt_prev[old_phase, rv]
            for j in range(wp.static(k)):
                s = select_fn(own, j)
                if s < 0:
                    if wp.static(k == 8):
                        break
                else:
                    ids, dists = eval_tri(u0, u1, is_virt, p, ring0, ring1, s, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

            if not is_virt:
                for j in range(8):
                    nb = ms_select8(ring0.direct, j)
                    if nb < 0:
                        break
                    nb_vt = vt_prev[old_phase, nb]
                    for m in range(4):
                        ns = select_fn(nb_vt, m)
                        if ns < 0:
                            break
                        ids, dists = eval_tri(u0, u1, False, p, ring0, ring1, ns, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
            else:
                for j in range(4):
                    s0 = select_fn(vt_prev[old_phase, u0], j)
                    s1 = select_fn(vt_prev[old_phase, u1], j)
                    if s0 >= 0:
                        ids, dists = eval_tri(u0, u1, True, p, ring0, ring1, s0, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
                    if s1 >= 0:
                        ids, dists = eval_tri(u0, u1, True, p, ring0, ring1, s1, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

            # Recover sub-threshold 1-ring hinge folds whose opposite-edge wing
            # faces were filtered by CREASE_SQUARED on the last discovery step.
            if not is_virt and ring0.external == 0 and dists[wp.static(last_slot)] > 0.0:
                vc = vert_crease8[rv]
                for j in range(8):
                    cs = ms_select8(vc, j)
                    if cs < 0 or dists[wp.static(last_slot)] <= 0.0:
                        break
                    if wp.static(k == 4):
                        if cs == ids[0] or cs == ids[1] or cs == ids[2] or cs == ids[3]:
                            continue
                    else:
                        if (
                            cs == ids[0] or cs == ids[1] or cs == ids[2] or cs == ids[3]
                            or cs == ids[4] or cs == ids[5] or cs == ids[6] or cs == ids[7]
                        ):
                            continue
                    fv = slot_faces[cs]
                    if not accepts(ring0, fv[0]):
                        continue
                    pa, pb, pc = positions[fv[0]], positions[fv[1]], positions[fv[2]]
                    crease_lim = wp.min(dists[wp.static(last_slot)], CREASE_SQUARED)
                    if box_distance_squared(wp.min(pa, wp.min(pb, pc)), wp.max(pa, wp.max(pb, pc)), p, p) >= crease_lim:
                        continue
                    d2 = triangle_distance_squared(p, pa, pb, pc)
                    if d2 < crease_lim:
                        ids, dists = insert_fn(ids, dists, cs, d2)

            if wp.static(k == 4):
                surv = ids
                for j in range(4):
                    s = ms_select4(surv, j)
                    if s >= 0:
                        fa = face_adj4[s]
                        for m in range(4):
                            nf = ms_select4(fa, m)
                            if nf < 0:
                                break
                            ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, nf, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
            else:
                survivors = ids
                check_local = dists[4] < CREASE_SQUARED
                for j in range(8):
                    s = ms_select8(survivors, j)
                    if s < 0 or dists[7] <= 0.0:
                        break
                    if j >= 4 and check_local and ms_local_face(is_virt, ring0, ring1, slot_faces[s]):
                        continue
                    fa = face_adj4[s]
                    for m in range(wp.where(j < 4, 4, 3)):
                        nf = ms_select4(fa, m)
                        if nf < 0:
                            break
                        ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, nf, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

            vt_prev[new_phase, rv] = ids

        emit_cnt = int(0)
        if active and not is_virt:
            if wp.static(k == 4):
                emit_cnt = int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
            else:
                emit_cnt = (
                    int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
                    + int(ids[4] >= 0) + int(ids[5] >= 0) + int(ids[6] >= 0) + int(ids[7] >= 0)
                )
        sizes = wp.tile(emit_cnt)
        offsets = wp.tile_scan_inclusive(sizes)
        total = wp.tile_sum(sizes)
        base = wp.tile_atomic_add(counts, total, offset=0)
        start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
        for j in range(emit_cnt):
            slot = select_fn(ids, j)
            vt_query[start + j] = rv
            vt_target[start + j] = slot_faces[slot][3]

    return ms_warp_reg_high_reuse_vt_kernel


@cache
def _get_reg_high_reuse_vt_kernel(k, real_only):
    return _make_reg_high_reuse_vt_kernel(k, real_only)


@wp.func
def ms_eval_edge_reg4(
    edge_id: int,
    u0: int,
    u1: int,
    p: wp.vec3,
    q: wp.vec3,
    e_lo: wp.vec3,
    e_hi: wp.vec3,
    ring0: Ring,
    ring1: Ring,
    cand: int,
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    ids: wp.vec4i,
    dists: wp.vec4,
    rev: wp.array2d[int],
    rev_col: int,
    scatter: bool,
    radius_sq: float,
):
    if cand < 0 or cand == edge_id:
        return ids, dists
    if cand < edge_id:
        if scatter:
            s_oe = edges[cand]
            sv0, sv1 = s_oe[0], s_oe[1]
            if accepts(ring0, sv0) and u0 != sv0 and u0 != sv1 and u1 != sv0 and u1 != sv1:
                sa, sb = positions[sv0], positions[sv1]
                if box_distance_squared(e_lo, e_hi, wp.min(sa, sb), wp.max(sa, sb)) < radius_sq:
                    # Larger key encodes smaller original edge_id; 0 is empty.
                    wp.atomic_max(rev, cand, rev_col, 2147483647 - edge_id)
        return ids, dists
    if dists[3] <= 0.0 or cand == ids[0] or cand == ids[1] or cand == ids[2] or cand == ids[3]:
        return ids, dists
    other = edges[cand]
    v0, v1 = other[0], other[1]
    if not accepts(ring0, v0) or u0 == v0 or u0 == v1 or u1 == v0 or u1 == v1:
        return ids, dists
    a, b = positions[v0], positions[v1]
    if box_distance_squared(wp.min(a, b), wp.max(a, b), e_lo, e_hi) >= dists[3]:
        return ids, dists
    d2 = edge_distance_squared(p, q, a, b)
    if d2 >= dists[3]:
        return ids, dists
    if d2 >= CREASE_SQUARED:
        if ring_contains(ring0, v0) or ring_contains(ring0, v1) or ring_contains(ring1, v0) or ring_contains(ring1, v1):
            return ids, dists
    return insert_contact(ids, dists, cand, d2)


@wp.func
def ms_seed_ee_reg4(
    edge_id: int, u0: int, u1: int, p: wp.vec3, q: wp.vec3, e_lo: wp.vec3, e_hi: wp.vec3,
    ring0: Ring, ring1: Ring, positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i],
    ee_prev: wp.array2d[wp.vec4i], ee_rev: wp.array2d[int], old_phase: int,
    ids: wp.vec4i, dists: wp.vec4, radius_sq: float,
):
    own = ee_prev[old_phase, edge_id]
    for k in range(4):
        cand = ms_select4(own, k)
        if cand >= 0:
            ids, dists = ms_eval_edge_reg4(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False, radius_sq)
    for k in range(4):
        h = ee_rev[edge_id, old_phase * 4 + k]
        if h > 0:
            ee_rev[edge_id, old_phase * 4 + k] = 0
            h = 2147483647 - h
            ids, dists = ms_eval_edge_reg4(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, h, positions, edges, ids, dists, ee_rev, 0, False, radius_sq)
    return ids, dists


@wp.func
def ms_eval_edge_reg8(
    edge_id: int,
    u0: int,
    u1: int,
    p: wp.vec3,
    q: wp.vec3,
    e_lo: wp.vec3,
    e_hi: wp.vec3,
    ring0: Ring,
    ring1: Ring,
    cand: int,
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    ids: vec8i,
    dists: vec8f,
    rev: wp.array2d[int],
    rev_col: int,
    scatter: bool,
    radius_sq: float,
):
    if cand < 0 or cand == edge_id:
        return ids, dists
    if cand < edge_id:
        if scatter:
            s_oe = edges[cand]
            sv0, sv1 = s_oe[0], s_oe[1]
            if accepts(ring0, sv0) and u0 != sv0 and u0 != sv1 and u1 != sv0 and u1 != sv1:
                sa, sb = positions[sv0], positions[sv1]
                if box_distance_squared(e_lo, e_hi, wp.min(sa, sb), wp.max(sa, sb)) < radius_sq:
                    # Larger key encodes smaller original edge_id; 0 is empty.
                    wp.atomic_max(rev, cand, rev_col, 2147483647 - edge_id)
        return ids, dists
    if dists[7] <= 0.0:
        return ids, dists
    if (
        cand == ids[0]
        or cand == ids[1]
        or cand == ids[2]
        or cand == ids[3]
        or cand == ids[4]
        or cand == ids[5]
        or cand == ids[6]
        or cand == ids[7]
    ):
        return ids, dists
    oe = edges[cand]
    v0, v1 = oe[0], oe[1]
    if not accepts(ring0, v0) or u0 == v0 or u0 == v1 or u1 == v0 or u1 == v1:
        return ids, dists
    a, b = positions[v0], positions[v1]
    if box_distance_squared(e_lo, e_hi, wp.min(a, b), wp.max(a, b)) >= dists[7]:
        return ids, dists
    d2 = edge_distance_squared(p, q, a, b)
    if d2 >= dists[7]:
        return ids, dists
    if d2 >= CREASE_SQUARED:
        if (
            ring_contains(ring0, v0)
            or ring_contains(ring0, v1)
            or ring_contains(ring1, v0)
            or ring_contains(ring1, v1)
        ):
            return ids, dists
    return insert_contact8(ids, dists, cand, d2)


@wp.func
def ms_seed_ee_reg8(
    edge_id: int, u0: int, u1: int, p: wp.vec3, q: wp.vec3, e_lo: wp.vec3, e_hi: wp.vec3,
    ring0: Ring, ring1: Ring, positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i],
    ee_prev: wp.array2d[vec8i], ee_rev: wp.array2d[int], old_phase: int,
    ids: vec8i, dists: vec8f, radius_sq: float,
):
    own = ee_prev[old_phase, edge_id]
    for k in range(8):
        cand = ms_select8(own, k)
        if cand < 0:
            break
        ids, dists = ms_eval_edge_reg8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False, radius_sq)
    for k in range(4):
        h = ee_rev[edge_id, old_phase * 4 + k]
        if h > 0:
            ee_rev[edge_id, old_phase * 4 + k] = 0
            h = 2147483647 - h
            ids, dists = ms_eval_edge_reg8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, h, positions, edges, ids, dists, ee_rev, 0, False, radius_sq)
    return ids, dists


def _make_regular_high_ee_kernel(k, has_virtual):
    """Compile-time specialized EE kernel for regular high-recall mode (spatial=False)."""
    id_type = wp.vec4i if k == 4 else vec8i
    dist_type = wp.vec4 if k == 4 else vec8f
    seed_fn = ms_seed_ee_reg4 if k == 4 else ms_seed_ee_reg8
    eval_fn = ms_eval_edge_reg4 if k == 4 else ms_eval_edge_reg8
    select_fn = ms_select4 if k == 4 else ms_select8
    last_slot = k - 1

    @wp.kernel(module="unique", module_options=MS_MODULE_OPTIONS)
    def ms_warp_reg_high_ee_kernel(
        positions: wp.array[wp.vec3],
        edges: wp.array[wp.vec2i],
        edge_virt_span: wp.array[wp.vec2i],
        rings: Rings,
        slot_face_edges: wp.array[wp.vec4i],
        edge_adj4: wp.array[wp.vec4i],
        vt_prev: wp.array2d[id_type],
        ee_prev: wp.array2d[id_type],
        ee_rev: wp.array2d[int],
        counts: wp.array[int],
        ee_query: wp.array[int],
        ee_target: wp.array[int],
        state: wp.array[int],
        radius_sq: float,
        v_count: int,
        edge_count: int,
        boxes: DiscoveryBoxes,
        meshlet_max_edge: wp.array[int],
        super_max_edge: wp.array[int],
        order: wp.array[int],
    ):
        tid = wp.tid()
        lane = tid & 31
        active = tid < edge_count
        edge_id = order[tid] if active else tid
        step = state[0]
        is_disc = state[2] != 0
        new_phase = step & 1
        old_phase = 1 - new_phase

        ids = id_type(-1)
        dists = dist_type(radius_sq)

        if active:
            edge = edges[edge_id]
            u0, u1 = edge[0], edge[1]
            p, q = positions[u0], positions[u1]
            e_lo, e_hi = wp.min(p, q), wp.max(p, q)
            ring0, ring1 = load_ring(rings, u0), load_ring(rings, u1)
            ids, dists = seed_fn(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1,
                                 positions, edges, ee_prev, ee_rev, old_phase, ids, dists, radius_sq)

            # VT-derived faces from endpoints (+ optional virtual interior samples)
            vt0 = vt_prev[new_phase, u0]
            vt1 = vt_prev[new_phase, u1]
            if wp.static(has_virtual):
                vspan = edge_virt_span[edge_id]
                v_base = v_count + vspan[0]
                total_q = 2 + vspan[1]
            else:
                v_base = int(0)
                total_q = int(2)

            for qi in range(total_q):
                vts = vt0
                if qi == 1:
                    vts = vt1
                elif wp.static(has_virtual):
                    if qi >= 2:
                        vts = vt_prev[new_phase, v_base + (qi - 2)]
                for fj in range(wp.static(k)):
                    f_slot = select_fn(vts, fj)
                    if f_slot < 0:
                        break
                    if qi == 1:
                        if wp.static(k == 4):
                            if f_slot == vt0[0] or f_slot == vt0[1] or f_slot == vt0[2] or f_slot == vt0[3]:
                                continue
                        else:
                            if (f_slot == vt0[0] or f_slot == vt0[1] or f_slot == vt0[2] or f_slot == vt0[3]
                                    or f_slot == vt0[4] or f_slot == vt0[5] or f_slot == vt0[6] or f_slot == vt0[7]):
                                continue
                    fe = slot_face_edges[f_slot]
                    rank = fj & 3
                    do_scat = rank <= 1
                    if fe[3] <= edge_id and not do_scat:
                        continue
                    if not do_scat and dists[wp.static(last_slot)] <= 0.0:
                        continue
                    if wp.static(k == 4):
                        hint = edge_id + qi + fj + step
                    else:
                        hint = edge_id + qi + rank + (fj >> 2) * 2 + step
                    for c_idx in range(3):
                        cand = ms_select4(fe, c_idx)
                        ids, dists = eval_fn(
                            edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand,
                            positions, edges, ids, dists, ee_rev,
                            new_phase * 4 + ((hint + c_idx) & 3), do_scat, radius_sq,
                        )

            # Topological neighbor propagation (read-only: safe to skip if already at zero distance)
            if dists[wp.static(last_slot)] > 0.0:
                adj_e = edge_adj4[edge_id]
                sec_slot = 1 + (step % 3)
                for c_idx in range(4):
                    if dists[wp.static(last_slot)] <= 0.0:
                        break
                    ne = ms_select4(adj_e, c_idx)
                    if ne < 0:
                        break
                    n_own = ee_prev[old_phase, ne]
                    if n_own[0] >= 0:
                        ids, dists = eval_fn(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, n_own[0], positions, edges, ids, dists, ee_rev, 0, False, radius_sq)
                        sec = select_fn(n_own, sec_slot)
                        if sec < 0:
                            sec = n_own[1]
                        if sec >= 0:
                            ids, dists = eval_fn(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, sec, positions, edges, ids, dists, ee_rev, 0, False, radius_sq)

                # Split Top-K wing expansion
                if dists[wp.static(last_slot)] > 0.0:
                    p0 = ids[0]
                    p1 = select_fn(ids, sec_slot)
                    if p1 < 0:
                        p1 = ids[1]
                    if p0 >= 0:
                        w0 = edge_adj4[p0]
                        for c_idx in range(4):
                            cand = ms_select4(w0, c_idx)
                            if cand < 0 or dists[wp.static(last_slot)] <= 0.0:
                                break
                            ids, dists = eval_fn(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False, radius_sq)
                    if p1 >= 0 and p1 != p0 and dists[wp.static(last_slot)] > 0.0:
                        w1 = edge_adj4[p1]
                        for c_idx in range(4):
                            cand = ms_select4(w1, c_idx)
                            if cand < 0 or dists[wp.static(last_slot)] <= 0.0:
                                break
                            ids, dists = eval_fn(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False, radius_sq)

            # Spatial edge recovery on discovery steps (canonical candidate > edge_id, no scatter)
            if is_disc and dists[wp.static(last_slot)] > 0.0:
                for sb in range(boxes.super_lo.shape[0]):
                    if dists[wp.static(last_slot)] <= 0.0:
                        break
                    if super_max_edge[sb] <= edge_id:
                        continue
                    if box_distance_squared(boxes.super_lo[sb], boxes.super_hi[sb], e_lo, e_hi) >= dists[wp.static(last_slot)]:
                        continue
                    meshlets = box_mask(boxes.meshlet_lo, boxes.meshlet_hi, sb * 32, e_lo, e_hi, dists[wp.static(last_slot)])
                    while meshlets != wp.uint32(0):
                        mi, meshlets = pop_first(meshlets)
                        m_idx = sb * 32 + mi
                        if meshlet_max_edge[m_idx] <= edge_id:
                            continue
                        start_face = m_idx * 32
                        faces = box_mask(boxes.tri_lo, boxes.tri_hi, start_face, e_lo, e_hi, dists[wp.static(last_slot)])
                        while faces != wp.uint32(0):
                            fi, faces = pop_first(faces)
                            fe = slot_face_edges[start_face + fi]
                            if fe[3] <= edge_id:
                                continue
                            for j in range(3):
                                candidate = ms_select4(fe, j)
                                if candidate > edge_id:
                                    ids, dists = eval_fn(
                                        edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1,
                                        candidate, positions, edges, ids, dists, ee_rev, 0, False, radius_sq,
                                    )

            ee_prev[new_phase, edge_id] = ids

        emit_cnt = int(0)
        if active:
            if wp.static(k == 4):
                emit_cnt = int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
            else:
                emit_cnt = (
                    int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
                    + int(ids[4] >= 0) + int(ids[5] >= 0) + int(ids[6] >= 0) + int(ids[7] >= 0)
                )
        sizes = wp.tile(emit_cnt)
        offsets = wp.tile_scan_inclusive(sizes)
        total = wp.tile_sum(sizes)
        base = wp.tile_atomic_add(counts, total, offset=1)
        start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
        for c_idx in range(emit_cnt):
            ee_query[start + c_idx] = edge_id
            ee_target[start + c_idx] = select_fn(ids, c_idx)

    return ms_warp_reg_high_ee_kernel


@cache
def _get_regular_high_ee_kernel(k, has_virtual):
    return _make_regular_high_ee_kernel(k, has_virtual)


class WarpMeshletCollisionDetector(CollisionMesh):
    """Pure-Warp meshlet-kNN proximity detector with 2-level broadphase and CFL reuse."""

    def __init__(self, rest_positions, faces, query_radius=0.0075, device="cuda", top_k=4, stride=6, *, high_recall=False, spatial_discovery=False, _shared=None):
        super().__init__(rest_positions, faces, query_radius, device, top_k=top_k, stride=stride, _shared=_shared)
        self.spatial_discovery = bool(spatial_discovery)
        self.high_recall = bool(high_recall or spatial_discovery)
        self._regular_high = bool(self.high_recall and not self.spatial_discovery)
        (
            slot_faces,
            slot_face_edges,
            face_adj4,
            edge_adj4,
            edge_virt_span,
            virt_info,
            virt_t,
            virt_count,
            query_order,
            vert_crease8,
        ) = _build_meshlet_warp_topology(
            rest_positions, faces, self.edges, self.query_radius, build_crease=self._regular_high
        )

        self.virt_count = virt_count
        self.total_q = self.vertex_count + virt_count
        # Small K8 grids have too few warps to hide divergent box walks.
        # Aim for 16 resident groups per SM using 8 queries per block.
        # Larger grids already have enough work to fill whole warps.
        self._vt_block = 8 if self.top_k == 8 and self.total_q <= 128 * self.device.sm_count else 32
        self.meshlet_count = max(1, (self.face_count + 31) // 32)
        self.super_count = max(1, (self.meshlet_count + 31) // 32)

        self.slot_faces = wp.array(slot_faces, dtype=wp.vec4i, device=self.device)
        self.slot_face_edges = wp.array(slot_face_edges, dtype=wp.vec4i, device=self.device)
        self.face_adj4 = wp.array(face_adj4, dtype=wp.vec4i, device=self.device)
        self.edge_adj4 = wp.array(edge_adj4, dtype=wp.vec4i, device=self.device)
        self.edge_virt_span = wp.array(edge_virt_span, dtype=wp.vec2i, device=self.device)
        self.virt_info = wp.array(virt_info, dtype=wp.vec4i, device=self.device)
        self.virt_t = wp.array(virt_t, dtype=float, device=self.device)
        self.query_order = wp.array(query_order, dtype=int, device=self.device)

        self.query_pos = wp.zeros(self.total_q, dtype=wp.vec3, device=self.device)
        self.prev_disc_pos = wp.zeros(self.vertex_count, dtype=wp.vec3, device=self.device)
        self.tri_lo = wp.empty(self.face_count, dtype=wp.vec3, device=self.device)
        self.tri_hi = wp.empty(self.face_count, dtype=wp.vec3, device=self.device)
        self.meshlet_lo = wp.empty(self.meshlet_count, dtype=wp.vec3, device=self.device)
        self.meshlet_hi = wp.empty(self.meshlet_count, dtype=wp.vec3, device=self.device)
        self.super_lo = wp.empty(self.super_count, dtype=wp.vec3, device=self.device)
        self.super_hi = wp.empty(self.super_count, dtype=wp.vec3, device=self.device)

        # Only the opt-in path owns the additional edge hierarchy. Its edge
        # leaves and 256-edge blocks reuse CollisionMesh's rest-midpoint
        # spatial order; output IDs and ownership remain in original order.
        self.spatial_group_count = 0
        self.spatial_boxes = SpatialEdgeBoxes()
        self.spatial_boxes.order = self.edge_order
        if self.spatial_discovery:
            self.spatial_block_count = (self.edge_count + 255) // 256
            # The extra refit pays for itself on larger grids. Keep smaller
            # meshes and both non-spatial presets free of parent allocations.
            if self.spatial_block_count >= 128:
                self.spatial_group_count = (self.spatial_block_count + 7) // 8
            width = _spatial_leaf_width(bool(self.spatial_group_count))
            self.spatial_leaf_width = width
            self.spatial_leaf_count = (self.edge_count + width - 1) // width
            for name, count, dtype in (
                ("edge_lo", self.edge_count, wp.vec3), ("edge_hi", self.edge_count, wp.vec3),
                ("leaf_lo", self.spatial_leaf_count, wp.vec3), ("leaf_hi", self.spatial_leaf_count, wp.vec3),
                ("leaf_max", self.spatial_leaf_count, int),
                ("block_lo", self.spatial_block_count, wp.vec3), ("block_hi", self.spatial_block_count, wp.vec3),
                ("block_max", self.spatial_block_count, int),
            ):
                setattr(self.spatial_boxes, name, wp.empty(count, dtype=dtype, device=self.device))
        else:
            # Existing arrays satisfy the kernel signature without allocating
            # edge bounds on standard Meshlet presets.
            self.spatial_boxes.edge_lo = self.tri_lo
            self.spatial_boxes.edge_hi = self.tri_hi
            self.spatial_boxes.leaf_lo = self.meshlet_lo
            self.spatial_boxes.leaf_hi = self.meshlet_hi
            self.spatial_boxes.leaf_max = self.edge_order
            self.spatial_boxes.block_lo = self.super_lo
            self.spatial_boxes.block_hi = self.super_hi
            self.spatial_boxes.block_max = self.edge_order

        self.sub_count = 0
        if self.spatial_discovery and self.top_k == 8 and not self.spatial_group_count:
            self.sub_count = (self.spatial_leaf_count + 7) // 8
        group_capacity = self.spatial_group_count or self.sub_count
        if group_capacity:
            self.spatial_boxes.group_lo = wp.empty(group_capacity, dtype=wp.vec3, device=self.device)
            self.spatial_boxes.group_hi = wp.empty(group_capacity, dtype=wp.vec3, device=self.device)
            self.spatial_boxes.group_max = wp.empty(group_capacity, dtype=int, device=self.device)
        else:
            self.spatial_boxes.group_lo = self.spatial_boxes.block_lo
            self.spatial_boxes.group_hi = self.spatial_boxes.block_hi
            self.spatial_boxes.group_max = self.spatial_boxes.block_max
        # In small K=8 grids the four subgroup bounds already cover
        # the block. Reuse the block reduction with a view of those bounds.
        if self.sub_count:
            self._block_inputs = SpatialEdgeBoxes()
            for axis in ("lo", "hi", "max"):
                setattr(self._block_inputs, "leaf_" + axis, getattr(self.spatial_boxes, "group_" + axis))
                setattr(self._block_inputs, "block_" + axis, getattr(self.spatial_boxes, "block_" + axis))
        else:
            self._block_inputs = self.spatial_boxes
        self.boxes = DiscoveryBoxes()
        for name in ("tri_lo", "tri_hi", "meshlet_lo", "meshlet_hi", "super_lo", "super_hi"):
            setattr(self.boxes, name, getattr(self, name))
        prev_dtype = vec8i if self.top_k == 8 else wp.vec4i
        self.vt_prev = wp.full((2, self.total_q), -1, dtype=prev_dtype, device=self.device)
        self.ee_prev = wp.full((2, self.edge_count), -1, dtype=prev_dtype, device=self.device)
        self.ee_rev = wp.full((self.edge_count, 8), 0 if self.high_recall else -1, dtype=int, device=self.device)
        self.last_radius_sq = wp.zeros(1, dtype=float, device=self.device)
        if self._regular_high:
            meshlet_starts = np.arange(0, self.face_count, 32)
            meshlet_max_edge = np.maximum.reduceat(slot_face_edges[:, 3], meshlet_starts).astype(np.int32)
            super_starts = np.arange(0, self.meshlet_count, 32)
            super_max_edge = np.maximum.reduceat(meshlet_max_edge, super_starts).astype(np.int32)
            self.meshlet_max_edge = wp.array(meshlet_max_edge, dtype=int, device=self.device)
            self.super_max_edge = wp.array(super_max_edge, dtype=int, device=self.device)
            self.vert_crease8 = wp.array(vert_crease8, dtype=ring_type, device=self.device)
            self.motion_scratch = wp.zeros(7, dtype=float, device=self.device)
            self.vt_budget = wp.zeros(1, dtype=float, device=self.device)
        else:
            self.meshlet_max_edge = None
            self.super_max_edge = None
            self.vert_crease8 = None
            self.motion_scratch = self.last_radius
            self.vt_budget = None
        # Step, age of last EE discovery, EE refresh flag, VT-only override.
        # Spatial mode keeps VT discovery active every step; regular high_recall
        # raises state[3] dynamically from its reversal-aware VT motion budget
        # while preserving EE discovery age (state[1]) and prev_disc_pos.
        self._initial_state = np.array([-1, 0, 1, int(self.spatial_discovery)], np.int32)
        self.state = wp.array(self._initial_state, dtype=int, device=self.device)
        real_only_vt = bool(self._regular_high and self.virt_count == 0)
        # Keep the existing Tier 3 and spatial kernels intact so their compiled
        # register allocation and occupancy stay unchanged across architectures.
        self._query_vt_kernel = _REAL_VT_K4 if real_only_vt else ms_warp_query_vt_kernel
        if self.top_k == 8:
            if self.spatial_discovery:
                self._query_vt_kernel = _SPATIAL_VT_K8
                if self.sub_count:
                    # Topology fixes the set of virtual samples at construction.
                    self._query_vt_kernel = _SMALL_VT_K8 if self.virt_count else _REAL_VT_K8
            else:
                self._query_vt_kernel = _REAL_REG_VT_K8 if real_only_vt else ms_warp_query_vt_k8_kernel
        if self._regular_high:
            self._reuse_vt_kernel = _get_reg_high_reuse_vt_kernel(self.top_k, real_only_vt)
            self._reg_high_ee_kernel = _get_regular_high_ee_kernel(self.top_k, self.virt_count > 0)
        else:
            self._reuse_vt_kernel = ms_warp_reuse_vt_k8_kernel if self.top_k == 8 else ms_warp_reuse_vt_kernel
            self._reg_high_ee_kernel = None
        self._ee_kernel = ms_warp_ee_k8_kernel if self.top_k == 8 else ms_warp_ee_kernel

    def reset(self):
        self.counts.zero_()
        self.vt_prev.fill_(-1)
        self.ee_prev.fill_(-1)
        self.ee_rev.fill_(0 if self.high_recall else -1)
        self.last_radius.zero_()
        self.last_radius_sq.zero_()
        if self._regular_high:
            self.motion_scratch.zero_()
            self.vt_budget.zero_()
        self.state.assign(self._initial_state)

    def encode(self, positions, query_radius=None):
        radius = self._validate_positions(positions, query_radius)
        radius_sq = radius * radius

        wp.launch(
            ms_warp_begin_step_kernel,
            1,
            [self.counts, self.state, self.stride, radius, radius_sq,
             self.last_radius, self.last_radius_sq, self.motion_scratch,
             self.spatial_discovery, self._regular_high],
            block_dim=1,
            device=self.device,
        )
        if self._regular_high:
            gather_threads = ((self.total_q + 127) // 128) * 128
            wp.launch(
                ms_warp_gather_cfl_budget_kernel,
                gather_threads,
                [positions, self.virt_info, self.virt_t, self.query_pos, self.prev_disc_pos,
                 self.state, self.motion_scratch, radius_sq, self.vertex_count, self.total_q],
                block_dim=128,
                device=self.device,
            )
            wp.launch(
                ms_warp_finalize_vt_budget_kernel,
                1,
                [self.state, self.motion_scratch, self.vt_budget, radius],
                block_dim=1,
                device=self.device,
            )
        else:
            wp.launch(
                ms_warp_gather_cfl_kernel,
                self.total_q,
                [positions, self.virt_info, self.virt_t, self.query_pos, self.prev_disc_pos,
                 self.state, radius_sq, self.vertex_count, self.total_q, self.spatial_discovery],
                block_dim=128,
                device=self.device,
            )
        wp.launch(
            ms_warp_build_tri_meshlet_boxes_kernel,
            self.meshlet_count * 32,
            [positions, self.slot_faces, self.tri_lo, self.tri_hi, self.meshlet_lo, self.meshlet_hi,
             self.state, self.face_count, self.meshlet_count],
            block_dim=32,
            device=self.device,
        )
        wp.launch(
            ms_warp_build_super_boxes_kernel,
            self.super_count * 32,
            [self.meshlet_lo, self.meshlet_hi, self.super_lo, self.super_hi,
             self.state, self.meshlet_count, self.super_count],
            block_dim=32,
            device=self.device,
        )
        q_threads = ((self.total_q + 31) // 32) * 32
        wp.launch(
            self._query_vt_kernel,
            q_threads,
            [positions, self.query_pos, self.prev_disc_pos, self.query_order, self.virt_info,
             self.rings, self.slot_faces, self.face_adj4, self.tri_lo, self.tri_hi,
             self.meshlet_lo, self.meshlet_hi, self.super_lo, self.super_hi,
             self.vt_prev, self.counts, self.vt_query, self.vt_target, self.state,
             radius_sq, self.vertex_count, self.total_q, self.super_count],
            block_dim=self._vt_block,
            device=self.device,
        )
        # Spatial mode always runs the high-recall VT query (state[3]).
        if not self.spatial_discovery:
            if self._regular_high:
                wp.launch(
                    self._reuse_vt_kernel,
                    q_threads,
                    [positions, self.query_pos, self.virt_info, self.rings, self.slot_faces, self.face_adj4,
                     self.vert_crease8, self.tri_lo, self.tri_hi, self.vt_prev, self.counts, self.vt_query,
                     self.vt_target, self.state, radius_sq, self.vertex_count, self.total_q],
                    block_dim=32,
                    device=self.device,
                )
            else:
                wp.launch(
                    self._reuse_vt_kernel,
                    q_threads,
                    [positions, self.query_pos, self.virt_info, self.rings, self.slot_faces, self.face_adj4,
                     self.tri_lo, self.tri_hi, self.vt_prev, self.counts, self.vt_query, self.vt_target,
                     self.state, radius_sq, self.vertex_count, self.total_q],
                    block_dim=32,
                    device=self.device,
                )
        e_threads = ((self.edge_count + 31) // 32) * 32
        if self.spatial_discovery:
            wp.launch(ms_warp_fit_spatial_edges_kernel, self.edge_count,
                      [positions, self.edge_vertices, self.spatial_boxes, self.state],
                      block_dim=128, device=self.device)
            wp.launch(ms_warp_fit_spatial_leaves_kernel, self.spatial_leaf_count,
                      [self.spatial_boxes, self.state, self.edge_count, self.spatial_leaf_width],
                      block_dim=128, device=self.device)
            if self.sub_count:
                wp.launch(ms_warp_fit_subgroups_kernel, self.sub_count,
                          [self.spatial_boxes, self.state, self.spatial_leaf_count, 8],
                          block_dim=128, device=self.device)
            wp.launch(ms_warp_fit_spatial_blocks_kernel, self.spatial_block_count,
                      [self._block_inputs, self.state, self.sub_count or self.spatial_leaf_count,
                       4 if self.sub_count else 256 // self.spatial_leaf_width],
                      block_dim=128, device=self.device)
            if self.spatial_group_count:
                wp.launch(ms_warp_fit_spatial_groups_kernel, self.spatial_group_count,
                          [self.spatial_boxes, self.state, self.spatial_block_count],
                          block_dim=32, device=self.device)
            wp.launch(
                _SPATIAL_EE[self.top_k, bool(self.spatial_group_count)],
                e_threads,
                [positions, self.edge_vertices, self.rings, self.spatial_boxes, self.ee_prev, self.ee_rev,
                 self.counts, self.ee_query, self.ee_target, self.state, radius_sq, self.edge_count],
                block_dim=32,
                device=self.device,
            )
        if self._reg_high_ee_kernel is not None:
            wp.launch(
                self._reg_high_ee_kernel,
                e_threads,
                [positions, self.edge_vertices, self.edge_virt_span, self.rings, self.slot_face_edges,
                 self.edge_adj4, self.vt_prev, self.ee_prev, self.ee_rev,
                 self.counts, self.ee_query, self.ee_target, self.state,
                 radius_sq, self.vertex_count, self.edge_count, self.boxes,
                 self.meshlet_max_edge, self.super_max_edge, self.edge_order],
                block_dim=32,
                device=self.device,
            )
        else:
            wp.launch(
                self._ee_kernel,
                e_threads,
                [positions, self.edge_vertices, self.edge_virt_span, self.rings, self.slot_face_edges,
                 self.edge_adj4, self.vt_prev, self.ee_prev, self.ee_rev,
                 self.counts, self.ee_query, self.ee_target, self.state,
                 radius_sq, self.vertex_count, self.edge_count, self.high_recall,
                 self.spatial_discovery, self.boxes, self.edge_order],
                block_dim=32,
                device=self.device,
            )
        return self.counts
