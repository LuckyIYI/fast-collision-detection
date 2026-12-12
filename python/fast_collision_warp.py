"""Detect approximate top-K mesh proximity contacts using pure Warp kernels.

The GPU path uses four launches: motion/hash preparation, hash insertion,
vertex-triangle propagation, and edge-edge propagation with compact output.
Reverse hints live one step and are rechecked against current geometry before emission.

The propagation kernels are generated twice from one source: the CUDA variant runs
each query's four candidate lanes in four cooperating threads, and a serial variant
runs the same four lanes, with four separate candidate lists, in one CPU thread. The
serial variant exists to check recall without a GPU; the detector itself is CUDA-only.
"""
from functools import lru_cache

import numpy as np
import warp as wp
from warp_collision_base import (CollisionMesh, face_edge_ids, ring_type, CREASE_SQUARED, Ring, Rings, accepts, load_ring, ring_contains, box_distance_squared)
from warp_geometry import (
    triangle_distance_squared,
    edge_distance_squared,
    insert_contact,
    insert_contact8,
    vec8f,
    vec8i,
)
from warp_rest_topology import vertex_faces_by_rest_geometry, edge_neighbors_by_rest_geometry

wp.set_module_options({"enable_backward": False, "fast_math": True, "block_dim": 128, "default_grid_stride": False})


@wp.func
def select_four(values: wp.vec4i, index: int):
    low = wp.where((index & 1) == 0, values[0], values[1])
    high = wp.where((index & 1) == 0, values[2], values[3])
    return wp.where((index & 2) == 0, low, high)


@wp.func
def select_eight(values: ring_type, index: int):
    low = select_four(wp.vec4i(values[0], values[1], values[2], values[3]), index)
    high = select_four(wp.vec4i(values[4], values[5], values[6], values[7]), index)
    return wp.where((index & 4) == 0, low, high)


@wp.func
def select_three(values: wp.vec3i, index: int):
    return wp.where(index == 0, values[0], wp.where(index == 1, values[1], values[2]))


@wp.func
def hash_cell(x: int, y: int, z: int, mask: int):
    value = wp.uint32(x) * wp.uint32(73856093) + wp.uint32(y) * wp.uint32(19349663) + wp.uint32(z) * wp.uint32(83492791)
    return int(value & wp.uint32(mask))


@wp.func
def hint_salt(step: int):
    return (wp.uint32(step) * wp.uint32(2654435761)) & wp.uint32(0x7FFFFFFF)


@wp.func
def encode_hint(identifier: int, step: int):
    """Scramble a nonnegative ID with a per-step bijection; atomic_max then keeps a per-step pseudo-random writer."""
    return int(((wp.uint32(identifier) ^ hint_salt(step)) * wp.uint32(0x2C1B3C6D)) & wp.uint32(0x7FFFFFFF))


@wp.func
def decode_hint(key: int, step: int):
    """Invert encode_hint for the step that wrote the key."""
    return int(((wp.uint32(key) * wp.uint32(0x64EA2D65)) & wp.uint32(0x7FFFFFFF)) ^ hint_salt(step))


@wp.kernel
def clear_hash_kernel(hash_counts: wp.array[int], counts: wp.array[int], step: wp.array[int],
                      positions: wp.array[wp.vec3], last_positions: wp.array[wp.vec3], epochs: wp.array[int], motion: wp.array[int], radius: float, stride: int, last_radius: wp.array[float]):
    index = wp.tid()
    if index < positions.shape[0]:
        # Per-vertex epochs avoid racing the global step increment in this kernel.
        epoch = epochs[index] + 1
        epochs[index] = epoch
        if wp.length_sq(positions[index] - last_positions[index]) > 0.25 * radius * radius:
            wp.atomic_max(motion, 0, epoch)
    if index < hash_counts.shape[0]:
        hash_counts[index] = 0
    if index == 0:
        counts[0] = 0
        counts[1] = 0
        step[0] += 1
        # Decide once per frame. Cache parity still alternates on every call.
        if step[0] % stride == 0 or radius != last_radius[0]:
            wp.atomic_max(motion, 0, step[0])
        last_radius[0] = radius


@wp.kernel
def insert_hash_kernel(positions: wp.array[wp.vec3], faces: wp.array[wp.vec3i], cell_size: float, hash_mask: int,
                       hash_counts: wp.array[int], slots: wp.array2d[int], step: wp.array[int], motion: wp.array[int]):
    if motion[0] != step[0]:
        return
    face_id = wp.tid()
    face = faces[face_id]
    center = (positions[face[0]] + positions[face[1]] + positions[face[2]]) / (3.0 * cell_size)
    bucket = hash_cell(int(wp.floor(center[0])), int(wp.floor(center[1])), int(wp.floor(center[2])), hash_mask)
    count = wp.atomic_add(hash_counts, bucket, 1)
    slot = count
    if slot >= 8:
        value = wp.uint32(face_id) ^ (wp.uint32(step[0]) * wp.uint32(2654435761))
        value = value ^ (value >> wp.uint32(16))
        value = value * wp.uint32(2246822519)
        value = value ^ (value >> wp.uint32(13))
        slot = int(value % wp.uint32(count + 1))
    if slot < 8:
        wp.atomic_exch(slots, bucket, slot, face_id)


@wp.struct
class MinimumContact:
    """Keep a distance and integer contact ID together during selection."""

    distance: wp.float32
    identifier: wp.int32


@wp.func
def minimum_contact(left: MinimumContact, right: MinimumContact):
    """Choose the nearer contact, using the original ID to break distance ties."""
    use_right = right.distance < left.distance or (right.distance == left.distance and right.identifier < left.identifier)
    result = MinimumContact()
    result.distance = wp.where(use_right, right.distance, left.distance)
    result.identifier = wp.where(use_right, right.identifier, left.identifier)
    return result


@wp.func
def group_minimum(distance: float, identifier: int, query: int):
    """Select one query's closest candidate across four cooperating warps."""
    value = MinimumContact()
    value.distance = distance
    value.identifier = wp.where(identifier >= 0, identifier, 2147483647)
    # Share distance and ID together, avoiding two general axis reductions.
    values = wp.tile(value)
    first = query % 32
    a = wp.tile_extract(values, first)
    b = wp.tile_extract(values, first + 32)
    c = wp.tile_extract(values, first + 64)
    d = wp.tile_extract(values, first + 96)
    result = minimum_contact(minimum_contact(a, b), minimum_contact(c, d))
    return result.identifier, result.distance


lane_ids_type = wp.types.matrix(shape=(4, 4), dtype=wp.int32)


@wp.func
def serial_minimum(lane_ids: lane_ids_type, lane_distances: wp.mat44):
    """Select the closest head of four lane lists in one thread, exactly as group_minimum does."""
    heads = MinimumContact()
    values = MinimumContact()
    best = MinimumContact()
    for lane in range(4):
        values.distance = lane_distances[lane, 0]
        values.identifier = wp.where(lane_ids[lane, 0] >= 0, lane_ids[lane, 0], 2147483647)
        if lane == 0:
            heads = values
        elif lane == 1:
            best = minimum_contact(heads, values)
        elif lane == 2:
            heads = values
        else:
            best = minimum_contact(best, minimum_contact(heads, values))
    return best.identifier, best.distance


@wp.func
def serial_erase(lane_ids: lane_ids_type, lane_distances: wp.mat44, selected: int, cutoff: float):
    """Remove a selected contact from each of four lane lists."""
    for lane in range(4):
        ids, distances = erase_contact(lane_ids[lane], lane_distances[lane], selected, cutoff)
        lane_ids[lane] = ids
        lane_distances[lane] = distances
    return lane_ids, lane_distances


@wp.func
def seed_triangle_distance(vertex: int, p: wp.vec3, ring: Ring, seed_id: int,
                           positions: wp.array[wp.vec3], faces: wp.array[wp.vec3i], cutoff: float):
    """Recheck a temporal vertex contact; the cutoff means it no longer qualifies."""
    seed_distance = cutoff
    if seed_id >= 0:
        seed_face = faces[seed_id]
        distance = triangle_distance_squared(p, positions[seed_face[0]], positions[seed_face[1]], positions[seed_face[2]])
        if distance < CREASE_SQUARED or not (ring_contains(ring, seed_face[0]) or ring_contains(ring, seed_face[1]) or ring_contains(ring, seed_face[2])):
            seed_distance = wp.min(distance, seed_distance)
    return seed_distance


@wp.func
def seed_edge_distance(p: wp.vec3, q: wp.vec3, ring0: Ring, ring1: Ring, seed_id: int,
                       positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i], cutoff: float):
    """Recheck a temporal edge contact; the cutoff means it no longer qualifies."""
    seed_distance = cutoff
    if seed_id >= 0:
        seed_edge = edges[seed_id]
        distance = edge_distance_squared(p, q, positions[seed_edge[0]], positions[seed_edge[1]])
        if distance < CREASE_SQUARED or not (ring_contains(ring0, seed_edge[0]) or ring_contains(ring0, seed_edge[1]) or ring_contains(ring1, seed_edge[0]) or ring_contains(ring1, seed_edge[1])):
            seed_distance = wp.min(distance, seed_distance)
    return seed_distance


@wp.func
def erase_contact(ids: wp.vec4i, distances: wp.vec4, selected: int, cutoff: float):
    if ids[0] == selected:
        return wp.vec4i(ids[1], ids[2], ids[3], -1), wp.vec4(distances[1], distances[2], distances[3], cutoff)
    if ids[1] == selected:
        return wp.vec4i(ids[0], ids[2], ids[3], -1), wp.vec4(distances[0], distances[2], distances[3], cutoff)
    if ids[2] == selected:
        return wp.vec4i(ids[0], ids[1], ids[3], -1), wp.vec4(distances[0], distances[1], distances[3], cutoff)
    if ids[3] == selected:
        return wp.vec4i(ids[0], ids[1], ids[2], -1), wp.vec4(distances[0], distances[1], distances[2], cutoff)
    return ids, distances


@wp.func
def evaluate_triangle(vertex: int, p: wp.vec3, ring: Ring, candidate: int,
                      positions: wp.array[wp.vec3], faces: wp.array[wp.vec3i],
                      ids: wp.vec4i, distances: wp.vec4):
    if distances[3] <= 0.0 or candidate < 0 or candidate == ids[0] or candidate == ids[1] or candidate == ids[2] or candidate == ids[3]:
        return ids, distances
    face = faces[candidate]
    if not accepts(ring, face[0]) or vertex == face[0] or vertex == face[1] or vertex == face[2]:
        return ids, distances
    a, b, c = positions[face[0]], positions[face[1]], positions[face[2]]
    if box_distance_squared(wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c)), p, p) >= distances[3]:
        return ids, distances
    distance = triangle_distance_squared(p, a, b, c)
    if distance >= distances[3]:
        return ids, distances
    if distance >= CREASE_SQUARED and (ring_contains(ring, face[0]) or ring_contains(ring, face[1]) or ring_contains(ring, face[2])):
        return ids, distances
    return insert_contact(ids, distances, candidate, distance)


@wp.func
def evaluate_edge(edge_id: int, edge: wp.vec2i, p: wp.vec3, q: wp.vec3, ring0: Ring, ring1: Ring,
                  candidate: int, positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i],
                  ids: wp.vec4i, distances: wp.vec4, reverse: wp.array2d[int], phase: int, slot: int, scatter: bool, key: int):
    if candidate < 0 or candidate == edge_id:
        return ids, distances
    if candidate < edge_id:
        if scatter:
            wp.atomic_max(reverse, candidate, phase * 4 + slot, key)
        return ids, distances
    if distances[3] <= 0.0 or candidate == ids[0] or candidate == ids[1] or candidate == ids[2] or candidate == ids[3]:
        return ids, distances
    other = edges[candidate]
    if not accepts(ring0, other[0]) or edge[0] == other[0] or edge[0] == other[1] or edge[1] == other[0] or edge[1] == other[1]:
        return ids, distances
    a, b = positions[other[0]], positions[other[1]]
    if box_distance_squared(wp.min(a, b), wp.max(a, b), wp.min(p, q), wp.max(p, q)) >= distances[3]:
        return ids, distances
    distance = edge_distance_squared(p, q, a, b)
    if distance >= distances[3]:
        return ids, distances
    if distance >= CREASE_SQUARED and (ring_contains(ring0, other[0]) or ring_contains(ring0, other[1]) or ring_contains(ring1, other[0]) or ring_contains(ring1, other[1])):
        return ids, distances
    return insert_contact(ids, distances, candidate, distance)


@wp.func
def next_wing(first: int, second: int, third: int, previous: int, older: int):
    # After two distinct expansions at least one of the first three slots
    # is unvisited (possibly empty), even if an earlier seed was evicted.
    if first != previous and first != older:
        return first
    if second != previous and second != older:
        return second
    return third


@wp.func
def expansion_entry(lane: int, epoch: int, seed: int, edge_id: int, edge: wp.vec2i, p: wp.vec3, q: wp.vec3, ring0: Ring, ring1: Ring,
                    positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i], edge_neighbors: wp.array[ring_type],
                    result: wp.vec4i, result_distances: wp.vec4, reverse: wp.array2d[int], phase: int, scatter: bool, key: int):
    """One lane's step-4 candidate: lanes 0-1 expand the merged nearest partner, lanes 2-3 a rotating runner-up."""
    entry = MinimumContact()
    entry.distance = result_distances[3]
    entry.identifier = 2147483647
    if result[0] < 0:
        return entry
    candidate = int(-1)
    if seed == -2:
        seed = result[0]
        if lane >= 2:
            seed = select_four(result, 1 + epoch % 3)
            if seed < 0:
                seed = result[0]
        candidate = select_eight(edge_neighbors[seed], (lane + 2 * epoch) & 7)
    elif seed >= 0:
        candidate = select_eight(edge_neighbors[seed], lane)
    else:
        return entry
    ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, result, result_distances,
                                   reverse, phase, (edge_id + lane + 72 + epoch) & 3, scatter, key)
    for slot in range(4):
        if candidate >= 0 and ids[slot] == candidate:
            entry.distance = distances[slot]
            entry.identifier = candidate
    return entry


@wp.func
def merge_entry(result: wp.vec4i, result_distances: wp.vec4, entry: MinimumContact):
    """Insert one shared step-4 candidate into the merged list unless it is already there."""
    candidate = entry.identifier
    if candidate == 2147483647 or candidate == result[0] or candidate == result[1] or candidate == result[2] or candidate == result[3]:
        return result, result_distances
    return insert_contact(result, result_distances, candidate, entry.distance)


def make_vertex_kernel(serial):
    """Build the VT propagation kernel: four cooperating CUDA threads per query, or one serial thread."""
    lanes = 4 if serial else 1

    @wp.kernel
    def vertex_st_kernel(order: wp.array[int], positions: wp.array[wp.vec3], faces: wp.array[wp.vec3i], rings: Rings,
                         face_neighbors: wp.array[wp.vec4i], previous: wp.array2d[wp.vec4i],
                         hash_counts: wp.array[int], slots: wp.array2d[int], cell_size: float, hash_mask: int, radius: float,
                         counts: wp.array[int], query_ids: wp.array[int], target_ids: wp.array[int], step: wp.array[int], motion: wp.array[int], last_positions: wp.array[wp.vec3], vertex_reverse: wp.array2d[int], vertex_faces: wp.array[wp.vec2i]):
        thread_id = wp.tid()
        raw_vertex = thread_id
        lane_base = int(0)
        if wp.static(not serial):
            # Each warp visits 32 neighboring queries with one of four candidate lanes.
            raw_vertex = (thread_id // 128) * 32 + thread_id % 32
            lane_base = (thread_id % 128) // 32
        vertex = order[wp.min(raw_vertex, positions.shape[0] - 1)]
        p = positions[vertex]
        ring = load_ring(rings, vertex)
        do_hash = motion[0] == step[0]
        if do_hash and lane_base == 0 and raw_vertex < positions.shape[0]:
            last_positions[vertex] = p
        new_phase = step[0] & 1
        old_phase = 1 - new_phase
        own = previous[old_phase, vertex]
        cell = p / cell_size - wp.vec3(0.5)
        x, y, z = int(wp.floor(cell[0])), int(wp.floor(cell[1])), int(wp.floor(cell[2]))
        ids, distances = wp.vec4i(-1), wp.vec4(radius * radius)
        if wp.static(serial):
            for seed_slot in range(4):
                distance = seed_triangle_distance(vertex, p, ring, own[seed_slot], positions, faces, radius * radius)
                if distance < distances[3]:
                    ids, distances = insert_contact(ids, distances, own[seed_slot], distance)
            lane_ids, lane_distances = lane_ids_type(), wp.mat44()
            for lane in range(4):
                lane_ids[lane] = ids
                lane_distances[lane] = distances
        else:
            seed_distances = wp.tile(seed_triangle_distance(vertex, p, ring, select_four(own, lane_base), positions, faces, radius * radius))
            for seed_slot in range(4):
                distance = wp.tile_extract(seed_distances, (raw_vertex % 32) + seed_slot * 32)
                if distance < distances[3]:
                    ids, distances = insert_contact(ids, distances, own[seed_slot], distance)
        for lane_slot in range(wp.static(lanes)):
            lane = lane_base + lane_slot
            if wp.static(serial):
                ids, distances = lane_ids[lane_slot], lane_distances[lane_slot]
            hint = vertex_reverse[vertex, old_phase * 4 + lane]
            if hint >= 0:
                if raw_vertex < positions.shape[0]:
                    vertex_reverse[vertex, old_phase * 4 + lane] = -1
                candidate = decode_hint(hint, step[0] - 1)
                ids, distances = evaluate_triangle(vertex, p, ring, candidate, positions, faces, ids, distances)
            for index_round in range(2):
                index = lane + 4 * index_round
                neighbor = select_eight(ring.direct, index)
                if neighbor >= 0:
                    ids, distances = evaluate_triangle(vertex, p, ring, previous[old_phase, neighbor][0], positions, faces, ids, distances)
            for index_round in range(4):
                index = lane + 4 * index_round
                seed = select_four(own, index // 4)
                if seed >= 0:
                    candidate = select_four(face_neighbors[seed], index % 4)
                    ids, distances = evaluate_triangle(vertex, p, ring, candidate, positions, faces, ids, distances)
            if do_hash:
                for index in range(lane, 64, 4):
                    corner = index // 8
                    bucket = hash_cell(x + (corner & 1), y + ((corner >> 1) & 1), z + ((corner >> 2) & 1), hash_mask)
                    slot = index % 8
                    if slot < hash_counts[bucket]:
                        ids, distances = evaluate_triangle(vertex, p, ring, slots[bucket, slot], positions, faces, ids, distances)
            if wp.static(serial):
                lane_ids[lane_slot] = ids
                lane_distances[lane_slot] = distances
        result = wp.vec4i(-1)
        selected_distances = wp.vec4(radius * radius)
        for rank in range(4):
            if wp.static(serial):
                selected, minimum_distance = serial_minimum(lane_ids, lane_distances)
            else:
                selected, minimum_distance = group_minimum(distances[0], ids[0], raw_vertex)
            if selected < 2147483647:
                result[rank] = selected
                selected_distances[rank] = minimum_distance
            if wp.static(serial):
                lane_ids, lane_distances = serial_erase(lane_ids, lane_distances, selected, radius * radius)
            else:
                ids, distances = erase_contact(ids, distances, selected, radius * radius)
        frontier = result
        ids, distances = result, selected_distances
        if wp.static(serial):
            for lane in range(4):
                lane_ids[lane] = ids
                lane_distances[lane] = distances
        for lane_slot in range(wp.static(lanes)):
            lane = lane_base + lane_slot
            if wp.static(serial):
                ids, distances = lane_ids[lane_slot], lane_distances[lane_slot]
            for expansion_index_round in range(4):
                expansion_index = lane + 4 * expansion_index_round
                seed = select_four(frontier, expansion_index // 4)
                if seed >= 0:
                    candidate = select_four(face_neighbors[seed], expansion_index % 4)
                    ids, distances = evaluate_triangle(vertex, p, ring, candidate, positions, faces, ids, distances)
            if wp.static(serial):
                lane_ids[lane_slot] = ids
                lane_distances[lane_slot] = distances
        result = wp.vec4i(-1)
        for rank in range(4):
            if wp.static(serial):
                selected, minimum_distance = serial_minimum(lane_ids, lane_distances)
            else:
                selected, minimum_distance = group_minimum(distances[0], ids[0], raw_vertex)
            if selected < 2147483647:
                result[rank] = selected
            if wp.static(serial):
                lane_ids, lane_distances = serial_erase(lane_ids, lane_distances, selected, radius * radius)
            else:
                ids, distances = erase_contact(ids, distances, selected, radius * radius)
        count = int(0)
        if lane_base == 0 and raw_vertex < positions.shape[0]:
            seed_result = result
            nonlocal_slot = int(-1)
            for rank in range(4):
                target = result[rank]
                if target >= 0 and nonlocal_slot < 0:
                    face = faces[target]
                    if not (ring_contains(ring, face[0]) or ring_contains(ring, face[1]) or ring_contains(ring, face[2])):
                        nonlocal_slot = rank
            if nonlocal_slot == 1:
                seed_result = wp.vec4i(result[1], result[0], result[2], result[3])
            elif nonlocal_slot == 2:
                seed_result = wp.vec4i(result[2], result[0], result[1], result[3])
            elif nonlocal_slot == 3:
                seed_result = wp.vec4i(result[3], result[0], result[1], result[2])
            previous[new_phase, vertex] = seed_result
            incident = vertex_faces[vertex]
            if incident[0] >= 0:
                first = encode_hint(incident[0], step[0])
                last = encode_hint(wp.where(incident[1] >= 0, incident[1], incident[0]), step[0])
                base_slot = int((wp.uint32(vertex) * wp.uint32(2654435761) + wp.uint32(step[0])) % wp.uint32(3))
                emitted = int(0)
                for rank in range(4):
                    target = seed_result[rank]
                    if target >= 0:
                        face = faces[target]
                        local = ring_contains(ring, face[0]) or ring_contains(ring, face[1]) or ring_contains(ring, face[2])
                        if not local:
                            if emitted == 0:
                                wp.atomic_max(vertex_reverse, face[0], new_phase * 4 + base_slot, first)
                                wp.atomic_max(vertex_reverse, face[1], new_phase * 4 + (base_slot + 1) % 3, last)
                                wp.atomic_max(vertex_reverse, face[2], new_phase * 4 + (base_slot + 2) % 3, first)
                            else:
                                corner = select_three(face, (vertex + step[0] + emitted - 1) % 3)
                                wp.atomic_max(vertex_reverse, corner, new_phase * 4 + (base_slot + emitted) % 3, wp.where((emitted & 1) == 1, last, first))
                            emitted += 1
                        else:
                            corner = wp.where(not ring_contains(ring, face[0]), face[0], wp.where(not ring_contains(ring, face[1]), face[1], wp.where(not ring_contains(ring, face[2]), face[2], -1)))
                            if corner >= 0:
                                wp.atomic_max(vertex_reverse, corner, new_phase * 4 + 3, wp.where(((rank + step[0]) & 1) == 1, last, first))
            count = int(result[0] >= 0) + int(result[1] >= 0) + int(result[2] >= 0) + int(result[3] >= 0)
        start = int(0)
        if count > 0:
            start = wp.atomic_add(counts, 0, count)
        for slot in range(count):
            query_ids[start + slot] = vertex
            target_ids[start + slot] = select_four(result, slot)

    return vertex_st_kernel


def make_edge_kernel(serial, merged_expansion, frontier=False):
    """Build the EE propagation kernel: four cooperating CUDA threads per query, or one serial thread.

    `merged_expansion` adds CUDA st-knn's step 4: after the merge, expand this step's nearest
    partner and a rotating runner-up by one edge-adjacency ring each.
    """
    lanes = 4 if serial else 1

    @wp.kernel
    def edge_st_kernel(order: wp.array[int], positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i], rings: Rings,
                       face_edges: wp.array[wp.vec3i], edge_neighbors: wp.array[ring_type],
                       vertices: wp.array2d[wp.vec4i], previous: wp.array2d[wp.vec4i], reverse: wp.array2d[int],
                       hash_counts: wp.array[int], slots: wp.array2d[int], cell_size: float, hash_mask: int, radius: float, step: wp.array[int],
                       counts: wp.array[int], query_ids: wp.array[int], target_ids: wp.array[int], motion: wp.array[int]):
        thread_id = wp.tid()
        raw_edge = thread_id
        lane_base = int(0)
        if wp.static(not serial):
            raw_edge = (thread_id // 128) * 32 + thread_id % 32
            lane_base = (thread_id % 128) // 32
        edge_id = order[wp.min(raw_edge, edges.shape[0] - 1)]
        edge = edges[edge_id]
        p, q = positions[edge[0]], positions[edge[1]]
        ring0, ring1 = load_ring(rings, edge[0]), load_ring(rings, edge[1])
        new_phase = step[0] & 1
        old_phase = 1 - new_phase
        own = previous[old_phase, edge_id]
        neighbors = edge_neighbors[edge_id]
        center = (p + q) / (2.0 * cell_size)
        bucket = hash_cell(int(wp.floor(center[0])), int(wp.floor(center[1])), int(wp.floor(center[2])), hash_mask)
        ids, distances = wp.vec4i(-1), wp.vec4(radius * radius)
        if wp.static(serial):
            for seed_slot in range(4):
                distance = seed_edge_distance(p, q, ring0, ring1, own[seed_slot], positions, edges, radius * radius)
                if distance < distances[3]:
                    ids, distances = insert_contact(ids, distances, own[seed_slot], distance)
            lane_ids, lane_distances = lane_ids_type(), wp.mat44()
            for lane in range(4):
                lane_ids[lane] = ids
                lane_distances[lane] = distances
        else:
            seed_distances = wp.tile(seed_edge_distance(p, q, ring0, ring1, select_four(own, lane_base), positions, edges, radius * radius))
            for seed_slot in range(4):
                distance = wp.tile_extract(seed_distances, (raw_edge % 32) + seed_slot * 32)
                if distance < distances[3]:
                    ids, distances = insert_contact(ids, distances, own[seed_slot], distance)
        epoch = step[0]
        scatter = raw_edge < edges.shape[0]
        edge_key = encode_hint(edge_id, epoch)
        first_faces = vertices[new_phase, edge[0]]
        second_faces = vertices[new_phase, edge[1]]
        for lane_slot in range(wp.static(lanes)):
            lane = lane_base + lane_slot
            if wp.static(serial):
                ids, distances = lane_ids[lane_slot], lane_distances[lane_slot]
            # Query all 8 edge neighbors (6 direct + 2 two-hop, ordered by rest geometry as in PR #76).
            for index_round in range(4):
                index = lane + 4 * index_round
                neighbor = select_eight(neighbors, index // 2)
                if neighbor >= 0:
                    neighbor_contacts = previous[old_phase, neighbor]
                    probe = wp.where((index & 1) == 0, 0, 1 + epoch % 3)
                    candidate = select_four(neighbor_contacts, probe)
                    if candidate < 0 and probe > 0:
                        candidate = neighbor_contacts[1]
                    ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, 0, False, edge_key)
            for index_round in range(6):
                index = lane + 4 * index_round
                face = int(-1)
                if index < 12:
                    face = select_four(first_faces, index // 3)
                else:
                    face = select_four(second_faces, index // 3 - 4)
                    if face == first_faces[0] or face == first_faces[1] or face == first_faces[2] or face == first_faces[3]:
                        face = -1
                if face >= 0:
                    candidate = select_three(face_edges[face], index % 3)
                    ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + index + 16 + epoch) & 3, scatter, edge_key)
            if own[0] >= 0:
                candidate = select_eight(edge_neighbors[own[0]], (lane + epoch) & 7)
                ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + lane + 40 + epoch) & 3, scatter, edge_key)
                # Split Top-4 wing expansion (PR #63): also expand one rotating secondary live entry.
                sec_seed = select_four(own, 1 + epoch % 3)
                if sec_seed < 0:
                    sec_seed = own[1]
                if sec_seed >= 0 and sec_seed != own[0]:
                    candidate = select_eight(edge_neighbors[sec_seed], (lane + epoch + 4) & 7)
                    ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + lane + 42 + epoch) & 3, scatter, edge_key)
            if own[3] < 0 and motion[0] == epoch:
                for index_round in range(6):
                    index = lane + 4 * index_round
                    slot = index // 3
                    if slot < hash_counts[bucket]:
                        face = slots[bucket, slot]
                        candidate = select_three(face_edges[face], index % 3)
                        ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + index + 44 + epoch) & 3, scatter, edge_key)
            # Virtual interior edge probes for long edges (> 2r, inspired by meshlet-knn).
            if wp.length_sq(q - p) > 4.0 * radius * radius and motion[0] == epoch:
                t = 0.2 + 0.2 * float(lane)
                probe_pt = (p + (q - p) * t) / cell_size
                ibucket = hash_cell(int(wp.floor(probe_pt[0])), int(wp.floor(probe_pt[1])), int(wp.floor(probe_pt[2])), hash_mask)
                icount = wp.min(hash_counts[ibucket], 8)
                for slot in range(icount):
                    face = slots[ibucket, slot]
                    fe = face_edges[face]
                    for k in range(3):
                        candidate = select_three(fe, k)
                        ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + slot * 3 + k + epoch) & 3, scatter, edge_key)
            hint = reverse[edge_id, old_phase * 4 + lane]
            if hint >= 0:
                # Hints live one step: clear the slot for the next step's atomic_max writers.
                if scatter:
                    reverse[edge_id, old_phase * 4 + lane] = -1
                candidate = decode_hint(hint, epoch - 1)
                ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + lane + 68 + epoch) & 3, scatter, edge_key)
            if wp.static(serial):
                lane_ids[lane_slot] = ids
                lane_distances[lane_slot] = distances
        result = wp.vec4i(-1)
        result_distances = wp.vec4(radius * radius)
        for rank in range(4):
            if wp.static(serial):
                selected, minimum_distance = serial_minimum(lane_ids, lane_distances)
            else:
                selected, minimum_distance = group_minimum(distances[0], ids[0], raw_edge)
            if selected < 2147483647:
                result[rank] = selected
                result_distances[rank] = minimum_distance
            if wp.static(serial):
                lane_ids, lane_distances = serial_erase(lane_ids, lane_distances, selected, radius * radius)
            else:
                ids, distances = erase_contact(ids, distances, selected, radius * radius)
        if wp.static(merged_expansion):
            older, previous_seed = int(-1), int(-1)
            for expansion in range(wp.static(3 if frontier else 1)):
                wing = int(-2)  # Original rotating probe mode.
                if wp.static(frontier):
                    wing = next_wing(result[0], result[1], result[2], previous_seed, older)
                    older = previous_seed
                    previous_seed = wing
                if wp.static(serial):
                    found = wp.vec4i(-1)
                    found_distances = wp.vec4(0.0)
                    for lane in range(4):
                        entry = expansion_entry(lane, epoch, wing, edge_id, edge, p, q, ring0, ring1, positions, edges, edge_neighbors,
                                                result, result_distances, reverse, new_phase, scatter, edge_key)
                        found[lane] = entry.identifier
                        found_distances[lane] = entry.distance
                    for lane in range(4):
                        entry = MinimumContact()
                        entry.identifier = found[lane]
                        entry.distance = found_distances[lane]
                        result, result_distances = merge_entry(result, result_distances, entry)
                else:
                    shared = wp.tile(expansion_entry(lane_base, epoch, wing, edge_id, edge, p, q, ring0, ring1, positions, edges, edge_neighbors,
                                                     result, result_distances, reverse, new_phase, scatter, edge_key))
                    for lane in range(4):
                        result, result_distances = merge_entry(result, result_distances, wp.tile_extract(shared, raw_edge % 32 + 32 * lane))
        count = int(0)
        if lane_base == 0 and raw_edge < edges.shape[0]:
            previous[new_phase, edge_id] = result
            count = int(result[0] >= 0) + int(result[1] >= 0) + int(result[2] >= 0) + int(result[3] >= 0)
        start = int(0)
        if count > 0:
            start = wp.atomic_add(counts, 1, count)
        for slot in range(count):
            query_ids[start + slot] = edge_id
            target_ids[start + slot] = select_four(result, slot)

    return edge_st_kernel


@wp.func
def erase_contact8(ids: vec8i, distances: vec8f, selected: int, cutoff: float):
    if ids[0] == selected:
        return vec8i(ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7], -1), vec8f(distances[1], distances[2], distances[3], distances[4], distances[5], distances[6], distances[7], cutoff)
    if ids[1] == selected:
        return vec8i(ids[0], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7], -1), vec8f(distances[0], distances[2], distances[3], distances[4], distances[5], distances[6], distances[7], cutoff)
    if ids[2] == selected:
        return vec8i(ids[0], ids[1], ids[3], ids[4], ids[5], ids[6], ids[7], -1), vec8f(distances[0], distances[1], distances[3], distances[4], distances[5], distances[6], distances[7], cutoff)
    if ids[3] == selected:
        return vec8i(ids[0], ids[1], ids[2], ids[4], ids[5], ids[6], ids[7], -1), vec8f(distances[0], distances[1], distances[2], distances[4], distances[5], distances[6], distances[7], cutoff)
    if ids[4] == selected:
        return vec8i(ids[0], ids[1], ids[2], ids[3], ids[5], ids[6], ids[7], -1), vec8f(distances[0], distances[1], distances[2], distances[3], distances[5], distances[6], distances[7], cutoff)
    if ids[5] == selected:
        return vec8i(ids[0], ids[1], ids[2], ids[3], ids[4], ids[6], ids[7], -1), vec8f(distances[0], distances[1], distances[2], distances[3], distances[4], distances[6], distances[7], cutoff)
    if ids[6] == selected:
        return vec8i(ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[7], -1), vec8f(distances[0], distances[1], distances[2], distances[3], distances[4], distances[5], distances[7], cutoff)
    if ids[7] == selected:
        return vec8i(ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], -1), vec8f(distances[0], distances[1], distances[2], distances[3], distances[4], distances[5], distances[6], cutoff)
    return ids, distances


def make_triangle_evaluator(k, Ids, Distances, insert):
    @wp.func
    def evaluate(vertex: int, p: wp.vec3, ring: Ring, candidate: int,
                           positions: wp.array[wp.vec3], faces: wp.array[wp.vec3i],
                           ids: Ids, distances: Distances):
        if distances[k - 1] <= 0.0 or candidate < 0:
            return ids, distances
        for slot in range(wp.static(k)):
            if candidate == ids[slot]:
                return ids, distances
        face = faces[candidate]
        if not accepts(ring, face[0]) or vertex == face[0] or vertex == face[1] or vertex == face[2]:
            return ids, distances
        a, b, c = positions[face[0]], positions[face[1]], positions[face[2]]
        if box_distance_squared(wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c)), p, p) >= distances[k - 1]:
            return ids, distances
        distance = triangle_distance_squared(p, a, b, c)
        if distance >= distances[k - 1]:
            return ids, distances
        if distance >= CREASE_SQUARED and (ring_contains(ring, face[0]) or ring_contains(ring, face[1]) or ring_contains(ring, face[2])):
            return ids, distances
        return insert(ids, distances, candidate, distance)
    return evaluate


evaluate_triangle8 = make_triangle_evaluator(8, vec8i, vec8f, insert_contact8)


@wp.func
def evaluate_edge8(edge_id: int, edge: wp.vec2i, p: wp.vec3, q: wp.vec3, ring0: Ring, ring1: Ring,
                   candidate: int, positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i],
                   ids: vec8i, distances: vec8f, reverse: wp.array2d[int], phase: int, slot: int, scatter: bool, key: int):
    if candidate < 0 or candidate == edge_id:
        return ids, distances
    if candidate < edge_id:
        if scatter:
            wp.atomic_max(reverse, candidate, phase * 4 + slot, key)
        return ids, distances
    if (distances[7] <= 0.0
            or candidate == ids[0] or candidate == ids[1] or candidate == ids[2] or candidate == ids[3]
            or candidate == ids[4] or candidate == ids[5] or candidate == ids[6] or candidate == ids[7]):
        return ids, distances
    other = edges[candidate]
    if not accepts(ring0, other[0]) or edge[0] == other[0] or edge[0] == other[1] or edge[1] == other[0] or edge[1] == other[1]:
        return ids, distances
    a, b = positions[other[0]], positions[other[1]]
    if box_distance_squared(wp.min(a, b), wp.max(a, b), wp.min(p, q), wp.max(p, q)) >= distances[7]:
        return ids, distances
    distance = edge_distance_squared(p, q, a, b)
    if distance >= distances[7]:
        return ids, distances
    if distance >= CREASE_SQUARED and (ring_contains(ring0, other[0]) or ring_contains(ring0, other[1]) or ring_contains(ring1, other[0]) or ring_contains(ring1, other[1])):
        return ids, distances
    return insert_contact8(ids, distances, candidate, distance)


@wp.func
def expansion_entry8(lane: int, epoch: int, seed: int, edge_id: int, edge: wp.vec2i, p: wp.vec3, q: wp.vec3, ring0: Ring, ring1: Ring,
                     positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i], edge_neighbors: wp.array[ring_type],
                     result: vec8i, result_distances: vec8f, reverse: wp.array2d[int], phase: int, scatter: bool, key: int):
    entry = MinimumContact()
    entry.distance = result_distances[7]
    entry.identifier = 2147483647
    if result[0] < 0:
        return entry
    candidate = int(-1)
    if seed == -2:
        seed = result[0]
        if lane >= 2:
            seed = select_eight(result, 1 + epoch % 3)
            if seed < 0:
                seed = result[0]
        candidate = select_eight(edge_neighbors[seed], (lane + 2 * epoch) & 7)
    elif seed >= 0:
        candidate = select_eight(edge_neighbors[seed], lane)
    else:
        return entry
    ids, distances = evaluate_edge8(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, result, result_distances,
                                    reverse, phase, (edge_id + lane + 72 + epoch) & 3, scatter, key)
    for slot in range(8):
        if candidate >= 0 and ids[slot] == candidate:
            entry.distance = distances[slot]
            entry.identifier = candidate
    return entry


@wp.func
def merge_entry8(result: vec8i, result_distances: vec8f, entry: MinimumContact):
    candidate = entry.identifier
    if (candidate == 2147483647
            or candidate == result[0] or candidate == result[1] or candidate == result[2] or candidate == result[3]
            or candidate == result[4] or candidate == result[5] or candidate == result[6] or candidate == result[7]):
        return result, result_distances
    return insert_contact8(result, result_distances, candidate, entry.distance)


vec16i = wp.types.vector(16, wp.int32)
vec16f = wp.types.vector(16, wp.float32)


@wp.func
def select_sixteen(values: vec16i, index: int):
    return values[index]


@wp.func
def insert_contact16(ids: vec16i, distances: vec16f, candidate: int, distance: float):
    if distance >= distances[15]:
        return ids, distances
    carry_id, carry_distance = candidate, distance
    result_ids, result_distances = vec16i(-1), vec16f(0.0)
    for slot in range(16):
        nearer = carry_distance < distances[slot]
        result_ids[slot] = wp.where(nearer, carry_id, ids[slot])
        next_id = wp.where(nearer, ids[slot], carry_id)
        result_distances[slot] = wp.min(carry_distance, distances[slot])
        carry_distance = wp.max(carry_distance, distances[slot])
        carry_id = next_id
    return result_ids, result_distances


@wp.func
def erase_contact16(ids: vec16i, distances: vec16f, selected: int, cutoff: float):
    # The group winner may occur at a different rank in each lane.
    found = bool(False)
    for i in range(15):
        found = found or ids[i] == selected
        if found:
            ids[i] = ids[i + 1]
            distances[i] = distances[i + 1]
    if found or ids[15] == selected:
        ids[15] = -1
        distances[15] = cutoff
    return ids, distances


def make_wide_vertex_kernel(k):
    if k == 8:
        Ids, Distances = vec8i, vec8f
        select, insert, erase = select_eight, insert_contact8, erase_contact8
        evaluate = evaluate_triangle8
    else:
        Ids, Distances = vec16i, vec16f
        select, insert, erase = select_sixteen, insert_contact16, erase_contact16
        evaluate = make_triangle_evaluator(k, Ids, Distances, insert)

    @wp.kernel
    def vertex_st_wide_kernel(order: wp.array[int], positions: wp.array[wp.vec3], faces: wp.array[wp.vec3i], rings: Rings,
                            face_neighbors: wp.array[wp.vec4i], previous: wp.array2d[Ids],
                            hash_counts: wp.array[int], slots: wp.array2d[int], cell_size: float, hash_mask: int, radius: float,
                            counts: wp.array[int], query_ids: wp.array[int], target_ids: wp.array[int], step: wp.array[int], motion: wp.array[int], last_positions: wp.array[wp.vec3], vertex_reverse: wp.array2d[int], vertex_faces: wp.array[wp.vec2i]):
        thread = wp.tid()
        block_slot = thread % 128
        raw_vertex, lane = (thread // 128) * 32 + (block_slot % 32), block_slot // 32
        vertex = order[wp.min(raw_vertex, positions.shape[0] - 1)]
        p, ring = positions[vertex], load_ring(rings, vertex)
        do_hash = motion[0] == step[0]
        if do_hash and lane == 0 and raw_vertex < positions.shape[0]:
            last_positions[vertex] = p
        new_phase = step[0] & 1
        old_phase = 1 - new_phase
        own = previous[old_phase, vertex]
        cell = p / cell_size - wp.vec3(0.5)
        x, y, z = int(wp.floor(cell[0])), int(wp.floor(cell[1])), int(wp.floor(cell[2]))
        ids, distances = Ids(-1), Distances(radius * radius)
        # Each lane rechecks one cached target per group of four.
        for batch in range(wp.static(k // 4)):
            seed = select(own, lane + 4 * batch)
            checks = wp.tile(seed_triangle_distance(vertex, p, ring, seed, positions, faces, radius * radius))
            for slot in range(4):
                distance = wp.tile_extract(checks, (raw_vertex % 32) + slot * 32)
                if distance < distances[k - 1]:
                    ids, distances = insert(ids, distances, own[4 * batch + slot], distance)
        hint = vertex_reverse[vertex, old_phase * 4 + lane]
        if hint >= 0:
            if raw_vertex < positions.shape[0]:
                vertex_reverse[vertex, old_phase * 4 + lane] = -1
            candidate = decode_hint(hint, step[0] - 1)
            ids, distances = evaluate(vertex, p, ring, candidate, positions, faces, ids, distances)
        for index_round in range(2):
            index = lane + 4 * index_round
            neighbor = select_eight(ring.direct, index)
            if neighbor >= 0:
                ids, distances = evaluate(vertex, p, ring, previous[old_phase, neighbor][0], positions, faces, ids, distances)
        for index_round in range(4):
            index = lane + 4 * index_round
            seed = select(own, index // 4)
            if seed >= 0:
                candidate = select_four(face_neighbors[seed], index % 4)
                ids, distances = evaluate(vertex, p, ring, candidate, positions, faces, ids, distances)
        if do_hash:
            for index in range(lane, 64, 4):
                corner = index // 8
                bucket = hash_cell(x + (corner & 1), y + ((corner >> 1) & 1), z + ((corner >> 2) & 1), hash_mask)
                slot = index % 8
                if slot < hash_counts[bucket]:
                    ids, distances = evaluate(vertex, p, ring, slots[bucket, slot], positions, faces, ids, distances)
        result = Ids(-1)
        selected_distances = Distances(radius * radius)
        for rank in range(wp.static(k)):
            selected, minimum_distance = group_minimum(distances[0], ids[0], raw_vertex)
            if selected < 2147483647:
                result[rank] = selected
                selected_distances[rank] = minimum_distance
            ids, distances = erase(ids, distances, selected, radius * radius)
        frontier = wp.vec4i(result[0], result[1], result[2], result[3])
        ids, distances = result, selected_distances
        for expansion_index_round in range(4):
            expansion_index = lane + 4 * expansion_index_round
            seed = select_four(frontier, expansion_index // 4)
            if seed >= 0:
                candidate = select_four(face_neighbors[seed], expansion_index % 4)
                ids, distances = evaluate(vertex, p, ring, candidate, positions, faces, ids, distances)
        result = Ids(-1)
        for rank in range(wp.static(k)):
            selected, minimum_distance = group_minimum(distances[0], ids[0], raw_vertex)
            if selected < 2147483647:
                result[rank] = selected
            ids, distances = erase(ids, distances, selected, radius * radius)
        count = int(0)
        if lane == 0 and raw_vertex < positions.shape[0]:
            seed_result = result
            nonlocal_slot = int(-1)
            for rank in range(wp.static(k)):
                target = result[rank]
                if target >= 0 and nonlocal_slot < 0:
                    face = faces[target]
                    if not (ring_contains(ring, face[0]) or ring_contains(ring, face[1]) or ring_contains(ring, face[2])):
                        nonlocal_slot = rank
            if nonlocal_slot > 0:
                chosen = select(result, nonlocal_slot)
                for shift in range(wp.static(k - 1), 0, -1):
                    if shift <= nonlocal_slot:
                        seed_result[shift] = result[shift - 1]
                seed_result[0] = chosen
            previous[new_phase, vertex] = seed_result
            incident = vertex_faces[vertex]
            if incident[0] >= 0:
                first = encode_hint(incident[0], step[0])
                last = encode_hint(wp.where(incident[1] >= 0, incident[1], incident[0]), step[0])
                base_slot = int((wp.uint32(vertex) * wp.uint32(2654435761) + wp.uint32(step[0])) % wp.uint32(3))
                emitted = int(0)
                for rank in range(4):
                    target = seed_result[rank]
                    if target >= 0:
                        face = faces[target]
                        local = ring_contains(ring, face[0]) or ring_contains(ring, face[1]) or ring_contains(ring, face[2])
                        if not local:
                            if emitted == 0:
                                wp.atomic_max(vertex_reverse, face[0], new_phase * 4 + base_slot, first)
                                wp.atomic_max(vertex_reverse, face[1], new_phase * 4 + (base_slot + 1) % 3, last)
                                wp.atomic_max(vertex_reverse, face[2], new_phase * 4 + (base_slot + 2) % 3, first)
                            else:
                                corner = select_three(face, (vertex + step[0] + emitted - 1) % 3)
                                wp.atomic_max(vertex_reverse, corner, new_phase * 4 + (base_slot + emitted) % 3, wp.where((emitted & 1) == 1, last, first))
                            emitted += 1
                        else:
                            corner = wp.where(not ring_contains(ring, face[0]), face[0], wp.where(not ring_contains(ring, face[1]), face[1], wp.where(not ring_contains(ring, face[2]), face[2], -1)))
                            if corner >= 0:
                                wp.atomic_max(vertex_reverse, corner, new_phase * 4 + 3, wp.where(((rank + step[0]) & 1) == 1, last, first))
            for slot in range(wp.static(k)):
                count += int(result[slot] >= 0)
        start = int(0)
        if count > 0:
            start = wp.atomic_add(counts, 0, count)
        for slot in range(count):
            query_ids[start + slot] = vertex
            target_ids[start + slot] = select(result, slot)

    return vertex_st_wide_kernel


def make_edge_k8_kernel(merged_expansion, frontier=False, vertex_type=vec8i):
    @wp.kernel
    def edge_st_k8_kernel(order: wp.array[int], positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i], rings: Rings,
                          face_edges: wp.array[wp.vec3i], edge_neighbors: wp.array[ring_type],
                          vertices: wp.array2d[vertex_type], previous: wp.array2d[vec8i], reverse: wp.array2d[int],
                          hash_counts: wp.array[int], slots: wp.array2d[int], cell_size: float, hash_mask: int, radius: float, step: wp.array[int],
                          counts: wp.array[int], query_ids: wp.array[int], target_ids: wp.array[int], motion: wp.array[int]):
        thread = wp.tid()
        block_slot = thread % 128
        raw_edge, lane = (thread // 128) * 32 + (block_slot % 32), block_slot // 32
        edge_id = order[wp.min(raw_edge, edges.shape[0] - 1)]
        edge = edges[edge_id]
        p, q = positions[edge[0]], positions[edge[1]]
        ring0, ring1, neighbors = load_ring(rings, edge[0]), load_ring(rings, edge[1]), edge_neighbors[edge_id]
        new_phase = step[0] & 1
        old_phase = 1 - new_phase
        own = previous[old_phase, edge_id]
        center = (p + q) * (0.5 / cell_size)
        bucket = hash_cell(int(wp.floor(center[0])), int(wp.floor(center[1])), int(wp.floor(center[2])), hash_mask)
        ids, distances = vec8i(-1), vec8f(radius * radius)
        seed_d_lo = wp.tile(seed_edge_distance(p, q, ring0, ring1, select_eight(own, lane), positions, edges, radius * radius))
        seed_d_hi = wp.tile(seed_edge_distance(p, q, ring0, ring1, select_eight(own, lane + 4), positions, edges, radius * radius))
        for seed_slot in range(4):
            distance = wp.tile_extract(seed_d_lo, (raw_edge % 32) + seed_slot * 32)
            if distance < distances[7]:
                ids, distances = insert_contact8(ids, distances, own[seed_slot], distance)
        for seed_slot in range(4):
            distance = wp.tile_extract(seed_d_hi, (raw_edge % 32) + seed_slot * 32)
            if distance < distances[7]:
                ids, distances = insert_contact8(ids, distances, own[seed_slot + 4], distance)
        epoch = step[0]
        scatter = raw_edge < edges.shape[0]
        edge_key = encode_hint(edge_id, epoch)
        first_all = vertices[new_phase, edge[0]]
        second_all = vertices[new_phase, edge[1]]
        first_faces = wp.vec4i(first_all[0], first_all[1], first_all[2], first_all[3])
        second_faces = wp.vec4i(second_all[0], second_all[1], second_all[2], second_all[3])
        for index_round in range(4):
            index = lane + 4 * index_round
            neighbor = select_eight(neighbors, index // 2)
            if neighbor >= 0:
                neighbor_contacts = previous[old_phase, neighbor]
                probe = wp.where((index & 1) == 0, 0, 1 + epoch % 3)
                candidate = select_eight(neighbor_contacts, probe)
                if candidate < 0 and probe > 0:
                    candidate = neighbor_contacts[1]
                ids, distances = evaluate_edge8(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, 0, False, edge_key)
        for index_round in range(6):
            index = lane + 4 * index_round
            face = int(-1)
            if index < 12:
                face = select_four(first_faces, index // 3)
            else:
                face = select_four(second_faces, index // 3 - 4)
                if face == first_faces[0] or face == first_faces[1] or face == first_faces[2] or face == first_faces[3]:
                    face = -1
            if face >= 0:
                candidate = select_three(face_edges[face], index % 3)
                ids, distances = evaluate_edge8(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + index + 16 + epoch) & 3, scatter, edge_key)
        if own[0] >= 0:
            candidate = select_eight(edge_neighbors[own[0]], (lane + epoch) & 7)
            ids, distances = evaluate_edge8(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + lane + 40 + epoch) & 3, scatter, edge_key)
            sec_seed = select_eight(own, 1 + epoch % 3)
            if sec_seed < 0:
                sec_seed = own[1]
            if sec_seed >= 0 and sec_seed != own[0]:
                candidate = select_eight(edge_neighbors[sec_seed], (lane + epoch + 4) & 7)
                ids, distances = evaluate_edge8(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + lane + 42 + epoch) & 3, scatter, edge_key)
        if own[7] < 0 and motion[0] == epoch:
            for index_round in range(6):
                index = lane + 4 * index_round
                slot = index // 3
                if slot < hash_counts[bucket]:
                    face = slots[bucket, slot]
                    candidate = select_three(face_edges[face], index % 3)
                    ids, distances = evaluate_edge8(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + index + 44 + epoch) & 3, scatter, edge_key)
        if wp.length_sq(q - p) > 4.0 * radius * radius and motion[0] == epoch:
            t = 0.2 + 0.2 * float(lane)
            probe_pt = (p + (q - p) * t) / cell_size
            ibucket = hash_cell(int(wp.floor(probe_pt[0])), int(wp.floor(probe_pt[1])), int(wp.floor(probe_pt[2])), hash_mask)
            icount = wp.min(hash_counts[ibucket], 8)
            for slot in range(icount):
                face = slots[ibucket, slot]
                fe = face_edges[face]
                for k in range(3):
                    candidate = select_three(fe, k)
                    ids, distances = evaluate_edge8(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + slot * 3 + k + epoch) & 3, scatter, edge_key)
        hint = reverse[edge_id, old_phase * 4 + lane]
        if hint >= 0:
            if scatter:
                reverse[edge_id, old_phase * 4 + lane] = -1
            candidate = decode_hint(hint, epoch - 1)
            ids, distances = evaluate_edge8(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + lane + 68 + epoch) & 3, scatter, edge_key)
        result = vec8i(-1)
        result_distances = vec8f(radius * radius)
        for rank in range(8):
            selected, minimum_distance = group_minimum(distances[0], ids[0], raw_edge)
            if selected < 2147483647:
                result[rank] = selected
                result_distances[rank] = minimum_distance
            ids, distances = erase_contact8(ids, distances, selected, radius * radius)
        if wp.static(merged_expansion):
            older, previous_seed = int(-1), int(-1)
            for expansion in range(wp.static(3 if frontier else 1)):
                wing = int(-2)  # Original rotating probe mode.
                if wp.static(frontier):
                    wing = next_wing(result[0], result[1], result[2], previous_seed, older)
                    older = previous_seed
                    previous_seed = wing
                shared = wp.tile(expansion_entry8(lane, epoch, wing, edge_id, edge, p, q, ring0, ring1, positions, edges, edge_neighbors,
                                                  result, result_distances, reverse, new_phase, scatter, edge_key))
                for l in range(4):
                    result, result_distances = merge_entry8(result, result_distances, wp.tile_extract(shared, raw_edge % 32 + 32 * l))
        count = int(0)
        if lane == 0 and raw_edge < edges.shape[0]:
            previous[new_phase, edge_id] = result
            count = (int(result[0] >= 0) + int(result[1] >= 0) + int(result[2] >= 0) + int(result[3] >= 0)
                     + int(result[4] >= 0) + int(result[5] >= 0) + int(result[6] >= 0) + int(result[7] >= 0))
        start = int(0)
        if count > 0:
            start = wp.atomic_add(counts, 1, count)
        for slot in range(count):
            query_ids[start + slot] = edge_id
            target_ids[start + slot] = select_eight(result, slot)

    return edge_st_k8_kernel


vertex_st_kernel = make_vertex_kernel(False)
edge_st_kernel = make_edge_kernel(False, True)
edge_st_frontier_kernel = make_edge_kernel(False, True, True)
edge_st_fast_kernel = make_edge_kernel(False, False)
vertex_st_k8_kernel = make_wide_vertex_kernel(8)
edge_st_k8_kernel = make_edge_k8_kernel(True)
edge_st_frontier_k8_kernel = make_edge_k8_kernel(True, True)
edge_st_fast_k8_kernel = make_edge_k8_kernel(False)


@lru_cache(maxsize=1)
def vertex16_kernel():
    return make_wide_vertex_kernel(16)


@lru_cache(maxsize=3)
def edge8_from_vertex16(merged_expansion, frontier):
    # The edge search still probes the first four faces per endpoint.
    return make_edge_k8_kernel(merged_expansion, frontier, vec16i)


def propagation_topology(faces, edges):
    face_edges = face_edge_ids(faces, edges)
    incident_faces = [[] for _ in edges]
    sides = face_edges.tolist()
    for face, face_edge in enumerate(sides):
        for edge in face_edge:
            incident_faces[edge].append(face)
    face_neighbors = np.full((len(faces), 4), -1, np.int32)
    for face, face_edge in enumerate(sides):
        neighbors = list(dict.fromkeys(other for edge in face_edge for other in incident_faces[edge] if other != face))[:4]
        face_neighbors[face, :len(neighbors)] = neighbors

    # Follow the first direct neighbor with a usable two-hop jump. Read
    # exclusively from the original table so earlier writes cannot propagate.
    direct = face_neighbors.copy()
    free = np.sum(direct >= 0, axis=1)
    for slot in range(3):
        rows = np.flatnonzero((free < 4) & (direct[:, slot] >= 0))
        candidates = direct[direct[rows, slot]]
        valid = (candidates >= 0) & (candidates != rows[:, None])
        for j in range(3):
            valid &= candidates != direct[rows, j, None]
        found = np.flatnonzero(valid.any(axis=1))
        chosen = rows[found]
        face_neighbors[chosen, free[chosen]] = candidates[found, valid[found].argmax(axis=1)]
        free[chosen] = 4
    return face_edges, face_neighbors


class WarpCollisionDetector(CollisionMesh):
    """Detect up to K vertex-triangle and canonical edge-edge contacts.

    This is an approximate spatio-temporal search, not an exhaustive broad phase.
    Edge IDs follow first occurrence in the face array. Incident pairs are always
    excluded; the crease filter checks the full one-ring.
    With top_k=8, vt_k=16 widens only the vertex-triangle results and history.
    The edge-neighbor and reverse-hint tables are ordered by rest geometry, so
    renumbering vertices or reordering faces does not change which neighbors are searched.
    Use one detector per trajectory and stream. Call reset() before an independent
    run. Discrete contact selection does not support autodiff.
    """
    def __init__(self, rest_positions, faces, query_radius=0.0075, device="cuda", merged_expansion=True, top_k=4, stride=2, *, frontier=False, vt_k=None, _shared=None):
        """`merged_expansion=False` skips the EE step-4 expansion from the merged list: faster, lower EE recall."""
        super().__init__(rest_positions, faces, query_radius, device, top_k=top_k, stride=stride, _shared=_shared, _vt_k=vt_k)
        if frontier and not merged_expansion:
            raise ValueError("frontier requires merged_expansion")
        if self.vt_k == 16:
            self._kernels = (vertex16_kernel(), edge8_from_vertex16(merged_expansion, frontier))
        elif frontier:
            self._kernels = ((vertex_st_k8_kernel, edge_st_frontier_k8_kernel) if self.top_k == 8
                             else (vertex_st_kernel, edge_st_frontier_kernel))
        elif not hasattr(self, "_kernels"):
            if self.top_k == 8:
                self._kernels = (vertex_st_k8_kernel, edge_st_k8_kernel if merged_expansion else edge_st_fast_k8_kernel)
            else:
                self._kernels = (vertex_st_kernel, edge_st_kernel if merged_expansion else edge_st_fast_kernel)
        face_edges, face_neighbors = propagation_topology(np.asarray(faces), self.edges)
        # Same rules and float32 rest positions as the shared C++ core, so the tables match it.
        rest = np.asarray(rest_positions, np.float32)
        vertex_faces = vertex_faces_by_rest_geometry(rest, faces)
        edge_neighbors = edge_neighbors_by_rest_geometry(rest, faces, self.edges, face_edges)
        self.vertex_faces = wp.array(vertex_faces, dtype=wp.vec2i, device=self.device)
        self.vertex_reverse = wp.full((self.vertex_count, 8), -1, dtype=int, device=self.device)
        self.face_edges = wp.array(face_edges, dtype=wp.vec3i, device=self.device)
        self.face_neighbors = wp.array(face_neighbors, dtype=wp.vec4i, device=self.device)
        self.edge_neighbors = wp.array(edge_neighbors, dtype=ring_type, device=self.device)
        prev_dtype = vec8i if self.top_k == 8 else wp.vec4i
        vt_dtype = vec16i if self.vt_k == 16 else prev_dtype
        self.previous_vt = wp.full((2, self.vertex_count), -1, dtype=vt_dtype, device=self.device)
        self.previous_ee = wp.full((2, self.edge_count), -1, dtype=prev_dtype, device=self.device)
        self.reverse = wp.full((self.edge_count, 8), -1, dtype=int, device=self.device)
        self.step = wp.full(1, -1, dtype=int, device=self.device)
        self.epochs = wp.full(self.vertex_count, -1, dtype=int, device=self.device)
        self.motion = wp.full(1, -1, dtype=int, device=self.device)
        self.last_positions = wp.clone(self.positions)
        hb = 16384
        while hb < max(self.face_count, self.edge_count) and hb < 131072:
            hb <<= 1
        self.hash_buckets = hb
        self.hash_mask = hb - 1
        self.hash_counts = wp.zeros(hb, dtype=int, device=self.device)
        self.hash_slots = wp.empty((hb, 8), dtype=int, device=self.device)
        lengths = np.linalg.norm(np.asarray(rest_positions)[self.edges[:, 0]] - np.asarray(rest_positions)[self.edges[:, 1]], axis=1)
        self.mean_length = float(lengths.mean())

    @staticmethod
    def _threads(queries):
        """Launch four cooperating threads per query, padded to whole 32-query groups."""
        return ((queries + 31) // 32) * 128

    def reset(self):
        """Clear results and temporal candidates before an independent trajectory."""
        self.counts.zero_()
        self.vertex_reverse.fill_(-1)
        self.previous_vt.fill_(-1)
        self.previous_ee.fill_(-1)
        self.reverse.fill_(-1)
        self.step.fill_(-1)
        self.epochs.fill_(-1)
        self.motion.fill_(-1)

    def encode(self, positions, query_radius=None):
        """Enqueue approximate Top-K contact detection on Warp's current stream.

        Args:
            positions: Finite, contiguous wp.vec3 values on this CUDA device,
                with the same vertex count used during construction.
            query_radius: Override for this frame, or None for the configured radius.

        Returns:
            Device counts for compact VT and EE buffers. The buffers and counts
            are overwritten by the next call. Graph replays advance temporal
            state without host readback.
        """
        radius = self._validate_positions(positions, query_radius)
        cell_size = max(radius * 0.75 + self.mean_length * 0.65, self.mean_length)
        wp.launch(clear_hash_kernel, max(self.hash_buckets, self.vertex_count), [self.hash_counts, self.counts, self.step, positions, self.last_positions, self.epochs, self.motion, radius, self.stride, self.last_radius], block_dim=128, device=self.device)
        wp.launch(insert_hash_kernel, self.face_count,
                  [positions, self.faces, cell_size, self.hash_mask, self.hash_counts, self.hash_slots, self.step, self.motion], block_dim=128, device=self.device)
        wp.launch(self._kernels[0], self._threads(self.vertex_count),
                  [self.vertex_order, positions, self.faces, self.rings, self.face_neighbors, self.previous_vt,
                   self.hash_counts, self.hash_slots, cell_size, self.hash_mask, radius, self.counts, self.vt_query, self.vt_target, self.step, self.motion, self.last_positions, self.vertex_reverse, self.vertex_faces],
                  block_dim=128, device=self.device)
        wp.launch(self._kernels[1], self._threads(self.edge_count),
                  [self.edge_order, positions, self.edge_vertices, self.rings, self.face_edges, self.edge_neighbors,
                   self.previous_vt, self.previous_ee, self.reverse,
                   self.hash_counts, self.hash_slots, cell_size, self.hash_mask, radius, self.step, self.counts, self.ee_query, self.ee_target, self.motion],
                  block_dim=128, device=self.device)
        return self.counts


_serial_kernels = {}


class SerialWarpCollisionDetector(WarpCollisionDetector):
    """Run the detector's candidate lanes serially on Warp's CPU device.

    Each query's four lanes keep separate candidate lists and merge exactly as the
    cooperative CUDA threads do, from the same kernel source. This is a reference
    for checking recall without a GPU, not a fast CPU detector.
    """

    cpu_capable = True

    def __init__(self, rest_positions, faces, query_radius=0.0075, device="cpu", merged_expansion=True):
        if wp.get_device(device).is_cuda:
            raise ValueError("The serial reference runs on the CPU device; use WarpCollisionDetector on CUDA")
        if merged_expansion not in _serial_kernels:
            if not _serial_kernels:
                _serial_kernels["vertex"] = make_vertex_kernel(True)
            _serial_kernels[merged_expansion] = make_edge_kernel(True, merged_expansion)
        self._kernels = (_serial_kernels["vertex"], _serial_kernels[merged_expansion])
        super().__init__(rest_positions, faces, query_radius, device, merged_expansion)

    @staticmethod
    def _threads(queries):
        return queries
