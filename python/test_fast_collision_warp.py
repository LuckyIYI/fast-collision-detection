"""Exercise contact semantics, graph state, and input validation."""

import numpy as np
import pytest
import warp as wp

from fast_collision_warp import SerialWarpCollisionDetector, WarpCollisionDetector, group_minimum
from test_warp_geometry import edge_reference, triangle_reference
from warp_collision_base import build_topology


@wp.kernel
def group_minimum_kernel(distances: wp.array2d[float], identifiers: wp.array2d[int],
                         selected_ids: wp.array[int], selected_distances: wp.array[float]):
    thread_id = wp.tid()
    query = (thread_id // 128) * 32 + thread_id % 32
    lane = (thread_id % 128) // 32
    source = wp.min(query, distances.shape[0] - 1)
    identifier, distance = group_minimum(distances[source, lane], identifiers[source, lane], query)
    if lane == 0 and query < distances.shape[0]:
        selected_ids[query] = identifier
        selected_distances[query] = distance


def test_cooperative_minimum():
    """Select across warp boundaries while preserving large integer IDs and ties."""
    random = np.random.default_rng(42)
    distances = random.uniform(0, 1, (35, 4)).astype(np.float32)
    identifiers = random.integers(1, 200_000_000, (35, 4), dtype=np.int32)
    distances[0], identifiers[0] = [0, 0, 0, 0], [16_777_219, 16_777_218, 16_777_217, 16_777_220]
    distances[1], identifiers[1] = [2, 2, 2, 2], [-1, -1, -1, -1]
    distances[2], identifiers[2] = [0.2, 0.1, 0.1, 0.3], [50, 23, 23, 10]
    selected_ids = wp.empty(len(distances), dtype=int, device="cuda")
    selected_distances = wp.empty(len(distances), dtype=float, device="cuda")
    wp.launch(group_minimum_kernel, 256,
              [wp.array(distances, dtype=float, device="cuda"), wp.array(identifiers, dtype=int, device="cuda"),
               selected_ids, selected_distances], block_dim=128, device="cuda")
    expected = [min((float(distance), int(identifier) if identifier >= 0 else 2147483647)
                    for distance, identifier in zip(row_distances, row_ids))
                for row_distances, row_ids in zip(distances, identifiers)]
    np.testing.assert_array_equal(selected_distances.numpy(), [item[0] for item in expected])
    np.testing.assert_array_equal(selected_ids.numpy(), [item[1] for item in expected])


def layered_grid(size=5, spacing=0.02, gap=0.003):
    positions = np.array([(i * spacing, layer * gap, j * spacing)
                          for layer in range(2) for j in range(size) for i in range(size)], np.float32)
    faces = []
    for layer in range(2):
        for j in range(size - 1):
            for i in range(size - 1):
                a = layer * size * size + j * size + i
                faces.extend(((a, a + 1, a + size), (a + 1, a + size + 1, a + size)))
    return positions, np.asarray(faces, np.int32)


def validate_pairs(detector, positions, faces):
    vertex_pairs, edge_pairs = detector.pairs()
    edges, rings = build_topology(len(positions), faces)
    precise = positions.astype(np.float64)
    for pairs, query_count in ((vertex_pairs, len(positions)), (edge_pairs, len(edges))):
        np.testing.assert_array_less(-1, pairs)
        np.testing.assert_array_less(pairs[:, 0], query_count)
        np.testing.assert_array_less(np.bincount(pairs[:, 0], minlength=query_count), 5)
        np.testing.assert_equal(len(np.unique(pairs, axis=0)), len(pairs))
    np.testing.assert_array_less(vertex_pairs[:, 1], len(faces))
    np.testing.assert_array_less(edge_pairs[:, 1], len(edges))
    for vertex, face in vertex_pairs:
        np.testing.assert_equal(np.any(faces[face] == vertex), False)
        distance = triangle_reference(precise[vertex], *precise[faces[face]])
        local = np.isin(faces[face], rings[vertex]).any()
        cutoff = min(detector.query_radius, 0.0024) if local else detector.query_radius
        np.testing.assert_array_less(distance, cutoff * cutoff + 1e-10)
    for first, second in edge_pairs:
        np.testing.assert_array_less(first, second)
        a, b = edges[first], edges[second]
        np.testing.assert_equal(np.intersect1d(a, b).size, 0)
        distance = edge_reference(*precise[a], *precise[b])
        local = np.isin(b, rings[a].ravel()).any()
        cutoff = min(detector.query_radius, 0.0024) if local else detector.query_radius
        np.testing.assert_array_less(distance, cutoff * cutoff + 1e-10)
    return vertex_pairs, edge_pairs


def test_graph_replay_and_motion_trigger():
    """Advance graph state and refresh the hash after motion on an off-stride frame."""
    positions, faces = layered_grid()
    detector = WarpCollisionDetector(positions, faces)
    detector.encode(detector.positions)
    wp.synchronize()
    detector.reset()
    with wp.ScopedCapture() as capture:
        detector.encode(detector.positions)
    wp.capture_launch(capture.graph)
    np.testing.assert_equal(detector.step.numpy(), [0])
    np.testing.assert_equal(detector.hash_counts.numpy().sum(), len(faces))
    vertex_pairs, _ = validate_pairs(detector, positions, faces)
    np.testing.assert_array_less(0, len(vertex_pairs))

    wp.capture_launch(capture.graph)
    np.testing.assert_equal(detector.step.numpy(), [1])
    np.testing.assert_equal(detector.hash_counts.numpy().sum(), 0)
    validate_pairs(detector, positions, faces)

    detector.reset()
    wp.capture_launch(capture.graph)
    separated = positions.copy()
    separated[len(positions) // 2:, 1] += 1
    detector.positions.assign(separated)
    wp.capture_launch(capture.graph)
    np.testing.assert_equal(detector.step.numpy(), [1])
    np.testing.assert_equal(detector.hash_counts.numpy().sum(), len(faces))
    vertex_pairs, edge_pairs = validate_pairs(detector, separated, faces)
    np.testing.assert_equal((len(vertex_pairs), len(edge_pairs)), (0, 0))
    detector.reset()
    np.testing.assert_equal(detector.counts.numpy(), [0, 0])


@pytest.mark.parametrize("direct,height,expected", [(False, 0.0035, True), (True, 0.0035, False), (True, 0.0015, True)])
def test_one_ring_and_partial_block(direct, height, expected):
    """Filter direct neighbors while safely handling partially filled thread blocks."""
    positions = np.array([(0, 0, 0), (0.010, 0, 0), (0, 0.010, 0),
                          (-0.001, -0.001, height), (0.020, 0.010, 0),
                          (0.001, -0.001, height), (0, 0.001, height)], np.float32)
    bridge = (0, 3, 4) if direct else (1, 3, 4)
    faces = np.array([(0, 1, 2), bridge, (3, 5, 6)], np.int32)
    detector = WarpCollisionDetector(positions, faces)
    for _ in range(6):
        detector.encode(detector.positions)
        vertex_pairs, _ = validate_pairs(detector, positions, faces)
        np.testing.assert_equal(np.any((vertex_pairs[:, 0] == 0) & (vertex_pairs[:, 1] == 2)), expected)


def test_top_four_selection():
    """Retain the four nearest nonincident triangles after temporal discovery."""
    positions = [(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)]
    faces = [(0, 1, 2)]
    for layer in range(1, 9):
        first = len(positions)
        positions.extend([(-0.02, -0.02, layer * 0.001), (0.02, -0.02, layer * 0.001), (0, 0.02, layer * 0.001)])
        faces.append((first, first + 1, first + 2))
    positions, faces = np.asarray(positions, np.float32), np.asarray(faces, np.int32)
    detector = WarpCollisionDetector(positions, faces, query_radius=0.01)
    for _ in range(12):
        detector.encode(detector.positions)
    vertex_pairs, _ = validate_pairs(detector, positions, faces)
    np.testing.assert_array_equal(np.sort(vertex_pairs[vertex_pairs[:, 0] == 0, 1]), [1, 2, 3, 4])


def test_eight_neighbor_filter():
    """Apply the crease filter to all eight neighbors of high-valence vertices."""
    size = 8
    positions = np.array([(i * 0.005, 0, j * 0.005) for j in range(size) for i in range(size)], np.float32)
    faces = []
    for j in range(size - 1):
        for i in range(size - 1):
            a = j * size + i
            b, c, d = a + 1, a + size, a + size + 1
            faces.extend(((a, c, b), (b, c, d)) if (i + j) % 2 == 0 else ((a, c, d), (a, d, b)))
    faces = np.asarray(faces, np.int32)
    _, rings = build_topology(len(positions), faces)
    np.testing.assert_equal(np.max(np.count_nonzero(rings >= 0, axis=1)), 8)
    detector = WarpCollisionDetector(positions, faces)
    for _ in range(4):
        detector.encode(detector.positions)
        vertex_pairs, edge_pairs = validate_pairs(detector, positions, faces)
        np.testing.assert_array_less(0, len(vertex_pairs))
        np.testing.assert_array_less(0, len(edge_pairs))


@pytest.mark.parametrize("radius", [0, -1, np.nan, np.inf, 1e30, 1e-30])
def test_invalid_radius(radius):
    """Reject invalid radii before allocating device state."""
    positions, faces = layered_grid(2)
    with pytest.raises(ValueError, match="radius"):
        WarpCollisionDetector(positions, faces, radius)


def test_invalid_inputs():
    """Reject invalid topology, device arrays, gradients, and radius changes."""
    positions, faces = layered_grid(2)
    with pytest.raises(ValueError, match="indices"):
        WarpCollisionDetector(positions, np.array([[0, 1, len(positions)]]))
    with pytest.raises(ValueError, match="integer"):
        WarpCollisionDetector(positions, faces.astype(float))
    with pytest.raises(ValueError, match="CUDA"):
        WarpCollisionDetector(positions, faces, device="cpu")
    detector = WarpCollisionDetector(positions, faces)
    with pytest.raises(TypeError, match="Warp device array"):
        detector.encode(positions)
    with pytest.raises(ValueError, match="contiguous"):
        detector.encode(wp.array(positions, dtype=float, device="cuda"))
    with pytest.raises(ValueError, match="autodiff"):
        detector.encode(wp.array(positions, dtype=wp.vec3, device="cuda", requires_grad=True))
    with pytest.raises(ValueError, match="Changing the radius"):
        detector.encode(detector.positions, 0.01)
    invalid = positions.copy()
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        detector.detect(invalid)


@pytest.mark.parametrize("merged_expansion", [True, False])
def test_serial_reference(merged_expansion):
    """Run the serial CPU reference of the same kernels through the contact checks."""
    positions, faces = layered_grid()
    detector = SerialWarpCollisionDetector(positions, faces, merged_expansion=merged_expansion)
    for _ in range(4):
        detector.encode(detector.positions)
        vertex_pairs, edge_pairs = validate_pairs(detector, positions, faces)
    np.testing.assert_array_less(0, len(vertex_pairs))
    np.testing.assert_array_less(0, len(edge_pairs))
    positions = [(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)]
    faces = [(0, 1, 2)]
    for layer in range(1, 9):
        first = len(positions)
        positions.extend([(-0.02, -0.02, layer * 0.001), (0.02, -0.02, layer * 0.001), (0, 0.02, layer * 0.001)])
        faces.append((first, first + 1, first + 2))
    positions, faces = np.asarray(positions, np.float32), np.asarray(faces, np.int32)
    detector = SerialWarpCollisionDetector(positions, faces, query_radius=0.01, merged_expansion=merged_expansion)
    for _ in range(12):
        detector.encode(detector.positions)
    vertex_pairs, _ = validate_pairs(detector, positions, faces)
    np.testing.assert_array_equal(np.sort(vertex_pairs[vertex_pairs[:, 0] == 0, 1]), [1, 2, 3, 4])
