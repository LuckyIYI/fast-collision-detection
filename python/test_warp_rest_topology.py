"""Check the rest-geometry propagation tables on the CPU (no GPU needed)."""

import numpy as np

from warp_collision_base import build_topology
from warp_rest_topology import edge_neighbors_by_rest_geometry, vertex_faces_by_rest_geometry
import warp_rest_topology


def face_edge_table(faces, edges):
    edge_ids = {tuple(edge): index for index, edge in enumerate(edges.tolist())}
    return np.asarray([[edge_ids[tuple(sorted((int(face[i]), int(face[(i + 1) % 3]))))] for i in range(3)]
                       for face in faces], np.int32)


def tables(positions, faces):
    edges, _ = build_topology(len(positions), faces)
    neighbors = edge_neighbors_by_rest_geometry(positions, faces, edges, face_edge_table(faces, edges))
    return edges, vertex_faces_by_rest_geometry(positions, faces), neighbors


def grid(columns, rows, random=None, alternate=True):
    """A sheet with alternating, uniform or random diagonals; `random` also perturbs the vertices."""
    positions = np.array([(i, j, 0) for j in range(rows) for i in range(columns)], np.float32) * np.float32(0.01)
    if random is not None:
        positions += random.uniform(-0.003, 0.003, positions.shape).astype(np.float32)
    faces = []
    for j in range(rows - 1):
        for i in range(columns - 1):
            a = j * columns + i
            flip = (alternate and (i + j) % 2 == 1) if random is None else random.integers(0, 2) == 1
            faces += [(a, a + 1, a + columns + 1), (a, a + columns + 1, a + columns)] if flip else [(a, a + 1, a + columns), (a + 1, a + columns + 1, a + columns)]
    return positions, np.asarray(faces, np.int32)


def core_fixture():
    """Sheet, five-spoke fan and one repeated-vertex face, with the tables the C++ core builds."""
    positions, faces = [(i, j, 0) for j in range(3) for i in range(4)], []
    for j in range(2):
        for i in range(3):
            a = j * 4 + i
            faces += [(a, a + 1, a + 4), (a + 1, a + 5, a + 4)] if (i + j) % 2 == 0 else [(a, a + 1, a + 5), (a, a + 5, a + 4)]
    positions += [(10, 0, 0), (11, 0, 0), (10.309, 0.951, 0.25), (9.191, 0.588, 0), (9.191, -0.588, 0.25), (10.309, -0.951, 0)]
    faces += [(12, 13 + k, 13 + (k + 1) % 5) for k in range(5)] + [(0, 0, 1)]
    vertex_faces = [[0, 17], [0, 2], [2, 4], [4, 5], [0, 7], [1, 8], [3, 10], [5, 10], [7, -1], [7, 9], [9, 11], [11, 10],
                    [14, 16], [12, 16], [13, 12], [13, 14], [15, 14], [15, 16]]
    edge_neighbors = [
        [2, 1, 33, 5, 7, 3, 16, 9], [4, 0, 2, 3, 16, 5, 15, 9], [0, 1, 33, 16, 14, 4, 5, 15], [1, 8, 7, 4, 0, 13, 2, 15],
        [14, 3, 1, 13, 2, 8, 0, 12], [7, 6, 0, 9, 1, 3, 2, 11], [5, 10, 9, 7, 18, 17, 0, 19], [3, 6, 5, 8, 0, 21, 2, 22],
        [13, 7, 3, 17, 4, 12, 2, 11], [6, 10, 5, 11, -1, -1, 0, 20], [12, 9, 6, 11, 17, 8, 15, 5], [10, 12, 9, 20, -1, -1, 5, 22],
        [21, 11, 10, 20, 8, 7, 4, 9], [4, 17, 8, 14, 3, 15, 0, 16], [16, 13, 4, 15, 2, 19, 0, 22], [16, 14, 19, 17, 13, -1, 2, 22],
        [14, 15, 2, 1, 4, -1, 0, 19], [19, 8, 13, 18, 15, 10, 16, 9], [17, 22, 21, 19, 6, 7, 5, 15], [17, 18, 15, 22, 14, 13, 16, 20],
        [12, 21, 11, 22, -1, -1, 9, 19], [18, 20, 12, 22, 7, 8, 0, 19], [18, 21, 19, 20, -1, -1, 15, 11], [25, 32, 31, 24, 27, 29, 26, -1],
        [25, 23, 26, 32, -1, -1, 28, 30], [27, 24, 23, 26, 31, 29, 30, 28], [27, 25, 28, 24, -1, -1, 30, 32], [26, 29, 28, 25, 31, 23, 24, 30],
        [29, 27, 30, 26, -1, -1, 32, 24], [28, 31, 30, 27, 23, 25, 32, 24], [29, 31, 28, 32, -1, -1, 26, 24], [23, 30, 29, 32, 27, 25, 26, 28],
        [31, 23, 30, 24, -1, -1, 28, 26], [2, 0, -1, -1, -1, -1, 16, -1]]
    return np.asarray(positions, np.float32), np.asarray(faces, np.int32), vertex_faces, edge_neighbors


def test_matches_shared_core():
    """Equal the `vertFace2` and `edgeAdj8` tables of core/src/collision_mesh.cpp entry for entry."""
    positions, faces, vertex_faces, edge_neighbors = core_fixture()
    _, actual_faces, actual_neighbors = tables(positions, faces)
    np.testing.assert_array_equal(actual_faces, vertex_faces)
    np.testing.assert_array_equal(actual_neighbors, edge_neighbors)


def test_batching_does_not_change_tables(monkeypatch):
    """Ranking in batches of any size, down to one row, gives the same tables."""
    positions, faces, _, edge_neighbors = core_fixture()
    for cells in (1, 5, 64):
        monkeypatch.setattr(warp_rest_topology, "BATCH_CELLS", cells)
        np.testing.assert_array_equal(tables(positions, faces)[2], edge_neighbors)


def test_both_endpoints_are_covered():
    """An interior edge takes three direct neighbours from each endpoint, not five from one."""
    positions, faces = grid(8, 8, alternate=False)
    edges, _, neighbors = tables(positions, faces)
    degree = np.bincount(edges.ravel())
    interior = np.flatnonzero((degree[edges[:, 0]] == 6) & (degree[edges[:, 1]] == 6))
    assert len(interior) > 0
    for edge in interior:
        direct = edges[neighbors[edge, :6]]
        shares_first = (direct == edges[edge, 0]).any(axis=1)
        shares_second = (direct == edges[edge, 1]).any(axis=1)
        assert shares_first.sum() == 3 and shares_second.sum() == 3


def test_tables_ignore_numbering():
    """Renumbering vertices, reordering faces and rotating corners maps both tables back unchanged."""
    random = np.random.default_rng(7)
    for positions, faces in (grid(9, 7), grid(10, 8, random), core_fixture()[:2]):
        edges, vertex_faces, neighbors = tables(positions, faces)
        new_of_old = random.permutation(len(positions))
        face_order = random.permutation(len(faces))
        moved = np.empty_like(positions)
        moved[new_of_old] = positions
        renumbered = np.asarray([np.roll(face, random.integers(0, 3)) for face in new_of_old[faces][face_order]], np.int32)
        new_edges, new_vertex_faces, new_neighbors = tables(moved, renumbered)

        new_face = np.empty(len(faces) + 1, np.int64)
        new_face[face_order] = np.arange(len(faces))
        new_face[-1] = -1
        new_edge_ids = {tuple(edge): index for index, edge in enumerate(new_edges.tolist())}
        new_edge = np.asarray([new_edge_ids[tuple(sorted(new_of_old[edge].tolist()))] for edge in edges] + [-1])
        np.testing.assert_array_equal(new_vertex_faces[new_of_old], new_face[vertex_faces])
        np.testing.assert_array_equal(new_neighbors[new_edge[:-1]], new_edge[neighbors])
