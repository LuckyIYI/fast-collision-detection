"""Order propagation tables by rest geometry instead of by the caller's numbering.

NumPy port of `buildVertFace2` and `buildEdgeAdj8` in `core/src/collision_mesh.cpp` (PR #76), for
edges derived from the faces. Both tables equal the C++ ones entry for entry, so the arithmetic
keeps the same operation order and exact ties fall back to rest positions, then to list order.
"""

import numpy as np

# Most padded candidate entries (rows times the widest valence) ranked in one batch.
BATCH_CELLS = 1 << 21


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _unit(vectors):
    """Unit vectors and whether each is defined (false for a zero vector)."""
    squared = _dot(vectors, vectors)
    valid = squared > 0.0
    return vectors / np.sqrt(np.where(valid, squared, 1.0))[..., None], valid


def _lex_less(a, b):
    return np.where(a[..., 0] != b[..., 0], a[..., 0] < b[..., 0],
                    np.where(a[..., 1] != b[..., 1], a[..., 1] < b[..., 1], a[..., 2] < b[..., 2]))


def _first_per_group(groups, keys, group_count, values):
    """For each group, the value whose keys sort first; earlier entries win exact ties."""
    order = np.lexsort(tuple(reversed(keys)) + (groups,))
    sorted_groups = groups[order]
    leads = np.ones(len(order), bool)
    leads[1:] = sorted_groups[1:] != sorted_groups[:-1]
    result = np.full(group_count, -1, np.int64)
    result[sorted_groups[leads]] = values[order[leads]]
    return result


def _face_centroids(points, faces):
    """Centroids summed in lexicographic corner order, so corner rotation cannot change them."""
    p0, p1, p2 = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    swap = _lex_less(p1, p0)[:, None]
    p0, p1 = np.where(swap, p1, p0), np.where(swap, p0, p1)
    swap = _lex_less(p2, p1)[:, None]
    p1, p2 = np.where(swap, p2, p1), np.where(swap, p1, p2)
    swap = _lex_less(p1, p0)[:, None]
    p0, p1 = np.where(swap, p1, p0), np.where(swap, p0, p1)
    return (p0 + p1 + p2) / 3.0


def vertex_faces_by_rest_geometry(positions, faces):
    """Two incident faces per vertex: the widest corner, then the face most opposed to it."""
    points = np.asarray(positions, np.float64)
    faces = np.asarray(faces, np.int64)
    vertex_count, face_count = len(points), len(faces)
    centroids = _face_centroids(points, faces)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    u01, h01 = _unit(points[i1] - points[i0])
    u12, h12 = _unit(points[i2] - points[i1])
    u20, h20 = _unit(points[i0] - points[i2])
    cosines = np.stack((np.where(h01 & h20, _dot(u01, -u20), 2.0),
                        np.where(h01 & h12, _dot(-u01, u12), 2.0),
                        np.where(h20 & h12, _dot(u20, -u12), 2.0)), axis=1)
    # A face counts once per vertex: drop the later copies of a repeated corner.
    counted = np.ones((face_count, 3), bool)
    counted[:, 1] = i1 != i0
    counted[:, 2] = (i2 != i0) & (i2 != i1)
    for face in np.flatnonzero((i0 == i1) | (i1 == i2) | (i2 == i0)):
        for corner in range(3):
            vertex = faces[face, corner]
            others = [other for other in faces[face] if other != vertex]
            cosines[face, corner] = 2.0
            if len(others) == 2:
                u, hu = _unit(points[others[0]] - points[vertex])
                w, hw = _unit(points[others[1]] - points[vertex])
                if hu and hw:
                    cosines[face, corner] = _dot(u, w)
    face_ids = np.repeat(np.arange(face_count), 3).reshape(face_count, 3)
    vertices, face_of, cosine = faces[counted], face_ids[counted], cosines[counted]
    center = centroids[face_of]
    first = _first_per_group(vertices, (cosine, center[:, 0], center[:, 1], center[:, 2]), vertex_count, face_of)
    # Second choice: the incident face whose centroid direction opposes the first choice's most.
    rest = first[vertices] != face_of
    vertices, face_of, center = vertices[rest], face_of[rest], center[rest]
    first_direction, has_first = _unit(centroids[first[vertices]] - points[vertices])
    direction, has_direction = _unit(center - points[vertices])
    opposition = np.where(has_first & has_direction, _dot(direction, first_direction), 2.0)
    second = _first_per_group(vertices, (opposition, center[:, 0], center[:, 1], center[:, 2]), vertex_count, face_of)
    return np.stack((first, second), axis=1).astype(np.int32)


def edge_neighbors_by_rest_geometry(positions, faces, edges, face_edges):
    """Eight neighbours per edge: six alternating between its endpoints, then two straight jumps.

    Each endpoint ranks the edges it shares with the leading wing vertex, the trailing wing vertex,
    then its straightest edges. Each jump follows an endpoint's straightest edge and continues
    straight on to an edge touching neither endpoint.
    """
    points = np.asarray(positions, np.float64)
    faces = np.asarray(faces, np.int64)
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    face_edges = np.asarray(face_edges, np.int64)
    vertex_count, edge_count = len(points), len(edges)
    table = np.full((edge_count, 8), -1, np.int32)
    if edge_count == 0:
        return table
    a, b = edges[:, 0], edges[:, 1]
    loop = a == b
    # Half-edges grouped by vertex in edge order; a self-loop is listed once, with no direction.
    unit, valid = _unit(points[b] - points[a])
    unit[~valid] = 0.0
    owner = np.concatenate((a, b[~loop]))
    half_edge = np.concatenate((np.arange(edge_count), np.flatnonzero(~loop)))
    half_far = np.concatenate((b, a[~loop]))
    half_direction = np.concatenate((unit, -unit[~loop]))
    half_valid = np.concatenate((valid, valid[~loop]))
    order = np.lexsort((half_edge, owner))
    owner, half_edge, half_far = owner[order], half_edge[order], half_far[order]
    half_direction, half_valid = half_direction[order], half_valid[order]
    start = np.searchsorted(owner, np.arange(vertex_count + 1))
    degree = np.diff(start)
    far_point = points[half_far]

    # Apex of the face in which x -> y appears in winding order, per edge and direction (0: lower
    # ID first); several faces keep the apex with the lexicographically smallest rest position.
    x, y, z = faces.reshape(-1), faces[:, (1, 2, 0)].reshape(-1), faces[:, (2, 0, 1)].reshape(-1)
    side = face_edges.reshape(-1)
    keep = (x != y) & (y != z) & (z != x) & (side >= 0)
    x, y, z, side = x[keep], y[keep], z[keep], side[keep]
    apex_point = points[z]
    apex = _first_per_group(side * 2 + (x >= y), (apex_point[:, 0], apex_point[:, 1], apex_point[:, 2]), edge_count * 2, z)

    b_first = _lex_less(points[b], points[a])
    s, t = np.where(b_first, b, a), np.where(b_first, a, b)
    lead_s = np.where(loop, -1, apex[np.arange(edge_count) * 2 + (s >= t)])
    lead_t = np.where(loop, -1, apex[np.arange(edge_count) * 2 + (t >= s)])
    into_s = np.where((s == b)[:, None], unit, -unit)

    def candidates(vertices):
        """Padded half-edge indices at each vertex, and which entries exist."""
        width = max(int(degree[vertices].max()), 1)
        columns = np.arange(width)
        exists = columns[None, :] < degree[vertices][:, None]
        return np.where(exists, start[vertices][:, None] + columns[None, :], 0), exists

    def straightness(halves, query, query_valid):
        value = _dot(half_direction[halves], query[:, None, :])
        return np.where(query_valid[:, None] & half_valid[halves], value, -2.0)

    def batches(vertices):
        """Split rows so that each padded batch stays small, grouping similar valences."""
        by_degree = np.argsort(degree[vertices], kind="stable")
        widths = np.maximum(degree[vertices[by_degree]], 1)
        begin = 0
        while begin < len(by_degree):
            # Largest batch whose padded size (rows times its widest row) fits; always one row.
            low, high = begin + 1, len(by_degree)
            while low < high:
                middle = (low + high + 1) // 2
                if (middle - begin) * int(widths[middle - 1]) <= BATCH_CELLS:
                    low = middle
                else:
                    high = middle - 1
            yield by_degree[begin:low]
            begin = low

    def rank(vertices, others, lead, trail, query, query_valid):
        """Top six half-edges per row in rank order, and the straightest one."""
        top = np.full((len(vertices), 6), -1, np.int64)
        straightest = np.full(len(vertices), -1, np.int64)
        for rows in batches(vertices):
            halves, exists = candidates(vertices[rows])
            far = half_far[halves]
            is_loop = (vertices[rows] == others[rows])[:, None]
            allowed = exists & np.where(is_loop, half_edge[halves] != edge_ids[rows][:, None], far != others[rows][:, None])
            value = straightness(halves, query[rows], query_valid[rows])
            group = np.where(far == lead[rows][:, None], 2, np.where(far == trail[rows][:, None], 1, 0))
            point = far_point[halves]
            keys = (halves, point[..., 2], point[..., 1], point[..., 0], -value)
            ranked = np.lexsort(keys + (-group, ~allowed), axis=1)[:, :6]
            picked = np.take_along_axis(halves, ranked, axis=1)
            picked[~np.take_along_axis(allowed, ranked, axis=1)] = -1
            top[rows, :picked.shape[1]] = picked
            best = np.lexsort(keys + (~allowed,), axis=1)[:, :1]
            best_half = np.take_along_axis(halves, best, axis=1)[:, 0]
            straightest[rows] = np.where(np.take_along_axis(allowed, best, axis=1)[:, 0], best_half, -1)
        return top, straightest

    def jump(via):
        """Straightest edge beyond the half-edge `via` that touches neither endpoint."""
        result = np.full(edge_count, -1, np.int64)
        usable = via >= 0
        beyond = np.where(usable, half_far[np.maximum(via, 0)], 0)
        usable &= (beyond != a) & (beyond != b)
        chosen = np.flatnonzero(usable)
        for part in batches(beyond[chosen]):
            rows = chosen[part]
            halves, exists = candidates(beyond[rows])
            far = half_far[halves]
            allowed = exists & (far != a[rows][:, None]) & (far != b[rows][:, None])
            value = straightness(halves, half_direction[via[rows]], half_valid[via[rows]])
            point = far_point[halves]
            best = np.lexsort((halves, point[..., 2], point[..., 1], point[..., 0], -value, ~allowed), axis=1)[:, :1]
            best_half = np.take_along_axis(halves, best, axis=1)[:, 0]
            found = np.take_along_axis(allowed, best, axis=1)[:, 0]
            result[rows] = np.where(found, half_edge[best_half], -1)
        return result

    edge_ids = np.arange(edge_count)
    top_s, via_s = rank(s, t, lead_s, lead_t, into_s, valid)
    top_t, via_t = rank(t, s, lead_t, lead_s, -into_s, valid)
    top_t[loop] = -1
    via_t[loop] = -1
    # Alternate the endpoints, skipping an exhausted list.
    merged = np.stack((top_s, top_t), axis=2).reshape(edge_count, 12)
    present = merged >= 0
    front = np.argsort(~present, axis=1, kind="stable")[:, :6]
    direct = np.take_along_axis(merged, front, axis=1)
    table[:, :6] = np.where(direct >= 0, half_edge[np.maximum(direct, 0)], -1)
    jump_s, jump_t = jump(via_s), jump(via_t)
    jump_t[(jump_s >= 0) & (jump_t == jump_s)] = -1
    table[:, 6] = np.where(jump_s >= 0, jump_s, jump_t)
    table[:, 7] = np.where(jump_s >= 0, jump_t, -1)
    return table
