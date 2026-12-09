"""Detect approximate top-four mesh proximity contacts using pure Warp kernels.

The GPU path uses four launches: motion/hash preparation, hash insertion,
vertex-triangle propagation, and edge-edge propagation with compact output.
Persistent reverse hints are rechecked against current geometry before emission.
"""
import numpy as np
import warp as wp
from warp_collision_base import (CollisionMesh, ring_type, CREASE_SQUARED, ring_contains, box_distance_squared)
from warp_geometry import triangle_distance_squared, edge_distance_squared, insert_contact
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


@wp.kernel
def clear_hash_kernel(hash_counts: wp.array[int], counts: wp.array[int], step: wp.array[int],
                      positions: wp.array[wp.vec3], last_positions: wp.array[wp.vec3], epochs: wp.array[int], motion: wp.array[int], radius: float):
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


@wp.kernel
def insert_hash_kernel(positions: wp.array[wp.vec3], faces: wp.array[wp.vec3i], cell_size: float, hash_mask: int,
                       hash_counts: wp.array[int], slots: wp.array2d[int], step: wp.array[int], motion: wp.array[int]):
    if (step[0] & 1) != 0 and motion[0] != step[0]:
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
def evaluate_triangle(vertex: int, p: wp.vec3, ring: ring_type, candidate: int,
                      positions: wp.array[wp.vec3], faces: wp.array[wp.vec3i],
                      ids: wp.vec4i, distances: wp.vec4):
    if distances[3] <= 0.0 or candidate < 0 or candidate == ids[0] or candidate == ids[1] or candidate == ids[2] or candidate == ids[3]:
        return ids, distances
    face = faces[candidate]
    if vertex == face[0] or vertex == face[1] or vertex == face[2]:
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
def evaluate_edge(edge_id: int, edge: wp.vec2i, p: wp.vec3, q: wp.vec3, ring0: ring_type, ring1: ring_type,
                  candidate: int, positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i],
                  ids: wp.vec4i, distances: wp.vec4, reverse: wp.array2d[int], phase: int, slot: int, scatter: bool):
    if candidate < 0 or candidate == edge_id:
        return ids, distances
    if candidate < edge_id:
        if scatter:
            wp.atomic_exch(reverse, candidate, phase * 4 + slot, edge_id)
        return ids, distances
    if distances[3] <= 0.0 or candidate == ids[0] or candidate == ids[1] or candidate == ids[2] or candidate == ids[3]:
        return ids, distances
    other = edges[candidate]
    if edge[0] == other[0] or edge[0] == other[1] or edge[1] == other[0] or edge[1] == other[1]:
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


@wp.kernel
def vertex_st_kernel(order: wp.array[int], positions: wp.array[wp.vec3], faces: wp.array[wp.vec3i], rings: wp.array[ring_type],
                     face_neighbors: wp.array[wp.vec4i], previous: wp.array2d[wp.vec4i],
                     hash_counts: wp.array[int], slots: wp.array2d[int], cell_size: float, hash_mask: int, radius: float,
                     counts: wp.array[int], query_ids: wp.array[int], target_ids: wp.array[int], step: wp.array[int], motion: wp.array[int], last_positions: wp.array[wp.vec3], vertex_reverse: wp.array2d[int], vertex_faces: wp.array[wp.vec2i]):
    thread_id = wp.tid()
    # Each warp visits 32 neighboring queries with one of four candidate lanes.
    raw_vertex = (thread_id // 128) * 32 + thread_id % 32
    lane = (thread_id % 128) // 32
    vertex = order[wp.min(raw_vertex, positions.shape[0] - 1)]
    p = positions[vertex]
    ring = rings[vertex]
    do_hash = (step[0] & 1) == 0 or motion[0] == step[0]
    if do_hash and lane == 0 and raw_vertex < positions.shape[0]:
        last_positions[vertex] = p
    new_phase = step[0] & 1
    old_phase = 1 - new_phase
    own = previous[old_phase, vertex]
    cell = p / cell_size - wp.vec3(0.5)
    x, y, z = int(wp.floor(cell[0])), int(wp.floor(cell[1])), int(wp.floor(cell[2]))
    seed_distance = radius * radius
    seed_id = select_four(own, lane)
    if seed_id >= 0:
        seed_face = faces[seed_id]
        distance = triangle_distance_squared(p, positions[seed_face[0]], positions[seed_face[1]], positions[seed_face[2]])
        if distance < CREASE_SQUARED or not (ring_contains(ring, seed_face[0]) or ring_contains(ring, seed_face[1]) or ring_contains(ring, seed_face[2])):
            seed_distance = wp.min(distance, seed_distance)
    seed_distances = wp.tile(seed_distance)
    ids, distances = wp.vec4i(-1), wp.vec4(radius * radius)
    for seed_slot in range(4):
        distance = wp.tile_extract(seed_distances, (raw_vertex % 32) + seed_slot * 32)
        if distance < distances[3]:
            ids, distances = insert_contact(ids, distances, own[seed_slot], distance)
    hint = vertex_reverse[vertex, old_phase * 4 + lane]
    if hint >= 0:
        candidate = hint
        ids, distances = evaluate_triangle(vertex, p, ring, candidate, positions, faces, ids, distances)
    for index_round in range(2):
        index = lane + 4 * index_round
        neighbor = select_eight(ring, index)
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
    result = wp.vec4i(-1)
    selected_distances = wp.vec4(radius * radius)
    for rank in range(4):
        selected, minimum_distance = group_minimum(distances[0], ids[0], raw_vertex)
        if selected < 2147483647:
            result[rank] = selected
            selected_distances[rank] = minimum_distance
        ids, distances = erase_contact(ids, distances, selected, radius * radius)
    frontier = result
    ids, distances = result, selected_distances
    for expansion_index_round in range(4):
        expansion_index = lane + 4 * expansion_index_round
        seed = select_four(frontier, expansion_index // 4)
        if seed >= 0:
            candidate = select_four(face_neighbors[seed], expansion_index % 4)
            ids, distances = evaluate_triangle(vertex, p, ring, candidate, positions, faces, ids, distances)
    result = wp.vec4i(-1)
    for rank in range(4):
        selected, minimum_distance = group_minimum(distances[0], ids[0], raw_vertex)
        if selected < 2147483647:
            result[rank] = selected
        ids, distances = erase_contact(ids, distances, selected, radius * radius)
    count = int(0)
    if lane == 0 and raw_vertex < positions.shape[0]:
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
            first = incident[0]
            last = wp.where(incident[1] >= 0, incident[1], incident[0])
            base_slot = int((wp.uint32(vertex) * wp.uint32(2654435761) + wp.uint32(step[0])) % wp.uint32(3))
            emitted = int(0)
            for rank in range(4):
                target = seed_result[rank]
                if target >= 0:
                    face = faces[target]
                    local = ring_contains(ring, face[0]) or ring_contains(ring, face[1]) or ring_contains(ring, face[2])
                    if not local:
                        if emitted == 0:
                            wp.atomic_exch(vertex_reverse, face[0], new_phase * 4 + base_slot, first)
                            wp.atomic_exch(vertex_reverse, face[1], new_phase * 4 + (base_slot + 1) % 3, last)
                            wp.atomic_exch(vertex_reverse, face[2], new_phase * 4 + (base_slot + 2) % 3, first)
                        else:
                            corner = select_three(face, (vertex + step[0] + emitted - 1) % 3)
                            wp.atomic_exch(vertex_reverse, corner, new_phase * 4 + (base_slot + emitted) % 3, wp.where((emitted & 1) == 1, last, first))
                        emitted += 1
                    else:
                        corner = wp.where(not ring_contains(ring, face[0]), face[0], wp.where(not ring_contains(ring, face[1]), face[1], wp.where(not ring_contains(ring, face[2]), face[2], -1)))
                        if corner >= 0:
                            wp.atomic_exch(vertex_reverse, corner, new_phase * 4 + 3, wp.where(((rank + step[0]) & 1) == 1, last, first))
        count = int(result[0] >= 0) + int(result[1] >= 0) + int(result[2] >= 0) + int(result[3] >= 0)
    sizes = wp.tile(count)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=0)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, thread_id % 128) - count
    for slot in range(count):
        query_ids[start + slot] = vertex
        target_ids[start + slot] = select_four(result, slot)


@wp.kernel
def edge_st_kernel(order: wp.array[int], positions: wp.array[wp.vec3], edges: wp.array[wp.vec2i], rings: wp.array[ring_type],
                   face_edges: wp.array[wp.vec3i], edge_neighbors: wp.array[ring_type],
                   vertices: wp.array2d[wp.vec4i], previous: wp.array2d[wp.vec4i], reverse: wp.array2d[int],
                   hash_counts: wp.array[int], slots: wp.array2d[int], cell_size: float, hash_mask: int, radius: float, step: wp.array[int],
                   counts: wp.array[int], query_ids: wp.array[int], target_ids: wp.array[int], motion: wp.array[int]):
    thread_id = wp.tid()
    raw_edge = (thread_id // 128) * 32 + thread_id % 32
    lane = (thread_id % 128) // 32
    edge_id = order[wp.min(raw_edge, edges.shape[0] - 1)]
    edge = edges[edge_id]
    p, q = positions[edge[0]], positions[edge[1]]
    ring0, ring1 = rings[edge[0]], rings[edge[1]]
    new_phase = step[0] & 1
    old_phase = 1 - new_phase
    own = previous[old_phase, edge_id]
    neighbors = edge_neighbors[edge_id]
    center = (p + q) / (2.0 * cell_size)
    bucket = hash_cell(int(wp.floor(center[0])), int(wp.floor(center[1])), int(wp.floor(center[2])), hash_mask)
    seed_distance = radius * radius
    seed_id = select_four(own, lane)
    if seed_id >= 0:
        seed_edge = edges[seed_id]
        distance = edge_distance_squared(p, q, positions[seed_edge[0]], positions[seed_edge[1]])
        if distance < CREASE_SQUARED or not (ring_contains(ring0, seed_edge[0]) or ring_contains(ring0, seed_edge[1]) or ring_contains(ring1, seed_edge[0]) or ring_contains(ring1, seed_edge[1])):
            seed_distance = wp.min(distance, seed_distance)
    seed_distances = wp.tile(seed_distance)
    ids, distances = wp.vec4i(-1), wp.vec4(radius * radius)
    for seed_slot in range(4):
        distance = wp.tile_extract(seed_distances, (raw_edge % 32) + seed_slot * 32)
        if distance < distances[3]:
            ids, distances = insert_contact(ids, distances, own[seed_slot], distance)
    epoch = step[0]
    scatter = raw_edge < edges.shape[0]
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
            ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, 0, False)
    first_faces = vertices[new_phase, edge[0]]
    second_faces = vertices[new_phase, edge[1]]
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
            ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + index + 16 + epoch) & 3, scatter)
    if own[0] >= 0:
        candidate = select_eight(edge_neighbors[own[0]], (lane + epoch) & 7)
        ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + lane + 40 + epoch) & 3, scatter)
        # Split Top-4 wing expansion (PR #63): also expand one rotating secondary live entry.
        sec_seed = select_four(own, 1 + epoch % 3)
        if sec_seed < 0:
            sec_seed = own[1]
        if sec_seed >= 0 and sec_seed != own[0]:
            candidate = select_eight(edge_neighbors[sec_seed], (lane + epoch + 4) & 7)
            ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + lane + 42 + epoch) & 3, scatter)
    if own[3] < 0 and ((epoch & 1) == 0 or motion[0] == epoch):
        for index_round in range(6):
            index = lane + 4 * index_round
            slot = index // 3
            if slot < hash_counts[bucket]:
                face = slots[bucket, slot]
                candidate = select_three(face_edges[face], index % 3)
                ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + index + 44 + epoch) & 3, scatter)
    # Virtual interior edge probes for long edges (> 2r, inspired by meshlet-knn).
    if wp.length_sq(q - p) > 4.0 * radius * radius and ((epoch & 1) == 0 or motion[0] == epoch):
        t = 0.2 + 0.2 * float(lane)
        probe_pt = (p + (q - p) * t) / cell_size
        ibucket = hash_cell(int(wp.floor(probe_pt[0])), int(wp.floor(probe_pt[1])), int(wp.floor(probe_pt[2])), hash_mask)
        icount = wp.min(hash_counts[ibucket], 8)
        for slot in range(icount):
            face = slots[ibucket, slot]
            fe = face_edges[face]
            for k in range(3):
                candidate = select_three(fe, k)
                ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + slot * 3 + k + epoch) & 3, scatter)
    hint = reverse[edge_id, old_phase * 4 + lane]
    if hint >= 0:
        candidate = hint
        ids, distances = evaluate_edge(edge_id, edge, p, q, ring0, ring1, candidate, positions, edges, ids, distances, reverse, new_phase, (edge_id + lane + 68 + epoch) & 3, scatter)
    result = wp.vec4i(-1)
    for rank in range(4):
        selected, minimum_distance = group_minimum(distances[0], ids[0], raw_edge)
        if selected < 2147483647:
            result[rank] = selected
        ids, distances = erase_contact(ids, distances, selected, radius * radius)
    count = int(0)
    if lane == 0 and raw_edge < edges.shape[0]:
        previous[new_phase, edge_id] = result
        count = int(result[0] >= 0) + int(result[1] >= 0) + int(result[2] >= 0) + int(result[3] >= 0)
    sizes = wp.tile(count)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=1)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, thread_id % 128) - count
    for slot in range(count):
        query_ids[start + slot] = edge_id
        target_ids[start + slot] = select_four(result, slot)


def propagation_topology(faces, edges):
    edge_map = {tuple(edge): index for index, edge in enumerate(edges)}
    face_edges = np.asarray([[edge_map[tuple(sorted((face[i], face[(i+1)%3])))] for i in range(3)] for face in faces], np.int32)
    incident_faces = [[] for _ in edges]
    for face, face_edge in enumerate(face_edges):
        for edge in face_edge:
            incident_faces[edge].append(face)
    face_neighbors = np.full((len(faces), 4), -1, np.int32)
    for face, face_edge in enumerate(face_edges):
        neighbors = list(dict.fromkeys(other for edge in face_edge for other in incident_faces[edge] if other != face))[:4]
        face_neighbors[face, :len(neighbors)] = neighbors
    direct = face_neighbors.copy()
    for face, neighbors in enumerate(direct):
        if neighbors[3] < 0:
            for neighbor in neighbors:
                if neighbor < 0:
                    continue
                jumps = [other for other in direct[neighbor] if other >= 0 and other != face and other not in neighbors]
                if jumps:
                    face_neighbors[face, np.count_nonzero(neighbors >= 0)] = jumps[0]
                    break
    return face_edges, face_neighbors


class WarpCollisionDetector(CollisionMesh):
    """Detect up to four vertex-triangle and canonical edge-edge contacts.

    This is an approximate spatio-temporal search, not an exhaustive broad phase.
    Edge IDs follow first occurrence in the face array. Incident pairs are always
    excluded; the first eight neighbors define the one-ring crease filter.
    The edge-neighbor and reverse-hint tables are ordered by rest geometry, so
    renumbering vertices or reordering faces does not change which neighbors are searched.
    Use one detector per trajectory and stream. Call reset() before an independent
    run. Discrete contact selection does not support autodiff.
    """
    def __init__(self, rest_positions, faces, query_radius=0.0075, device="cuda"):
        super().__init__(rest_positions, faces, query_radius, device)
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
        self.previous_vt = wp.full((2, self.vertex_count), -1, dtype=wp.vec4i, device=self.device)
        self.previous_ee = wp.full((2, self.edge_count), -1, dtype=wp.vec4i, device=self.device)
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
        self.cell_size = max(query_radius * 0.75 + float(lengths.mean()) * 0.65, float(lengths.mean()))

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
        """Enqueue approximate top-four contact detection on Warp's current stream.

        Args:
            positions: Finite, contiguous wp.vec3 values on this CUDA device,
                with the same vertex count used during construction.
            query_radius: The constructor's fixed radius, or None.

        Returns:
            Device counts for compact VT and EE buffers. The buffers and counts
            are overwritten by the next call. Graph replays advance temporal
            state without host readback.
        """
        radius = self._validate_positions(positions, query_radius)
        if radius != self.query_radius:
            raise ValueError("Changing the radius requires a new detector")
        wp.launch(clear_hash_kernel, max(self.hash_buckets, self.vertex_count), [self.hash_counts, self.counts, self.step, positions, self.last_positions, self.epochs, self.motion, self.query_radius], block_dim=128, device=self.device)
        wp.launch(insert_hash_kernel, self.face_count,
                  [positions, self.faces, self.cell_size, self.hash_mask, self.hash_counts, self.hash_slots, self.step, self.motion], block_dim=128, device=self.device)
        wp.launch(vertex_st_kernel, ((self.vertex_count + 31) // 32) * 128,
                  [self.vertex_order, positions, self.faces, self.adjacency, self.face_neighbors, self.previous_vt,
                   self.hash_counts, self.hash_slots, self.cell_size, self.hash_mask, self.query_radius, self.counts, self.vt_query, self.vt_target, self.step, self.motion, self.last_positions, self.vertex_reverse, self.vertex_faces],
                  block_dim=128, device=self.device)
        wp.launch(edge_st_kernel, ((self.edge_count + 31) // 32) * 128,
                  [self.edge_order, positions, self.edge_vertices, self.adjacency, self.face_edges, self.edge_neighbors,
                   self.previous_vt, self.previous_ee, self.reverse,
                   self.hash_counts, self.hash_slots, self.cell_size, self.hash_mask, self.query_radius, self.step, self.counts, self.ee_query, self.ee_target, self.motion],
                  block_dim=128, device=self.device)
        return self.counts
