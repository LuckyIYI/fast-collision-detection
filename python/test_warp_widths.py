"""Exercise both Warp implementations at both widths, including graph reuse."""

import numpy as np
import pytest
import warp as wp

from fast_collision_warp import WarpCollisionDetector
from meshlet_knn_warp import WarpMeshletCollisionDetector


def layers(n=12):
    points = np.tile(np.array([[0, 0, 0], [.003, 0, 0], [0, .003, 0]], np.float32), (n, 1))
    points[:, 2] = np.repeat(np.arange(n) * .0002, 3)
    return points, np.arange(3 * n, dtype=np.int32).reshape(-1, 3)


@pytest.mark.parametrize("detector", [WarpCollisionDetector, WarpMeshletCollisionDetector])
def test_invalid_k(detector):
    with pytest.raises(ValueError, match="top_k"):
        detector(*layers(), top_k=6)


@pytest.mark.parametrize("detector", [WarpCollisionDetector, WarpMeshletCollisionDetector])
@pytest.mark.parametrize("k", [4, 8])
def test_cache_width(detector, k):
    d = detector(*layers(), top_k=k)
    d.encode(d.positions)
    wp.synchronize()
    d.reset()
    with wp.ScopedCapture() as capture:
        d.encode(d.positions)
    peak = np.zeros(2, int)
    for _ in range(16):
        wp.capture_launch(capture.graph)
        for i, pairs in enumerate(d.pairs()):
            assert len(np.unique(pairs, axis=0)) == len(pairs)
            x, y = pairs.T
            if i:
                assert np.all(x < y)
            else:
                assert np.all(x // 3 != y)
            peak[i] = max(peak[i], np.bincount(x).max(initial=0))
    np.testing.assert_array_equal(peak, [k, k])


def test_meshlet_k8_discovery_block_equivalence():
    # Multiple full blocks and a partial tail. Many equal-distance candidates
    # make ordering differences in the saved rows visible on reuse.
    points, faces = layers(13)
    points[:, 2] = np.round(points[:, 2], 3)
    d = WarpMeshletCollisionDetector(points, faces, top_k=8, stride=3)
    results = []
    for width in (8, 32):
        d._vt_block = width
        d.reset()
        rows = []
        for _ in range(4):
            vt, ee = d.detect(points)
            # Block reservations may change the global compact output order.
            for pairs in (vt, ee):
                rows.append(pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))])
            rows.extend((d.vt_prev.numpy(), d.ee_prev.numpy(), d.ee_rev.numpy()))
        results.append(rows)
    for small, full in zip(*results):
        np.testing.assert_array_equal(small, full)


@pytest.mark.parametrize("detector", [WarpCollisionDetector, WarpMeshletCollisionDetector])
def test_stride_and_radius(detector):
    points, faces = layers(2)
    with pytest.raises(ValueError, match="stride"):
        detector(points, faces, stride=0)
    d = detector(points, faces, stride=3)
    for expected in (True, False, False, True):
        d.encode(d.positions)
        discovery = d.hash_counts.numpy().sum() if hasattr(d, "hash_counts") else d.state.numpy()[2]
        assert bool(discovery) == expected
    assert all(len(p) == 0 for p in d.detect(points, .0001))
    assert all(len(p) > 0 for p in d.detect(points))


@pytest.mark.parametrize("detector", [WarpCollisionDetector, WarpMeshletCollisionDetector])
@pytest.mark.parametrize("gap", [.001, .004])
def test_ninth_neighbor(detector, gap):
    # Vertex 9 is adjacent to 0, but outside its eight propagation probes.
    points = np.array([[0, 0, 0]] + [[.1, .01*i, 0] for i in range(1, 9)]
                      + [[0, 0, gap], [.01, 0, gap], [0, .01, gap]], np.float32)
    faces = np.array([[0, i, i+1] for i in range(1, 9)] + [[9, 10, 11]], np.int32)
    d = detector(points, faces)
    vt, _ = d.detect(points)
    assert bool(np.any((vt[:, 0] == 0) & (vt[:, 1] == 8))) == (gap < .0024)


@pytest.mark.parametrize("k", [4, 8])
def test_frontier(k):
    d = WarpCollisionDetector(*layers(), top_k=k, frontier=True)
    for _ in range(3):
        _, ee = d.detect(layers()[0])
        assert np.all(ee[:, 0] < ee[:, 1])
        assert np.bincount(ee[:, 0]).max() == k
        assert len(np.unique(ee, axis=0)) == len(ee)


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_spatial_recovery(k):
    # Two edges cross away from either endpoint in the current frame.
    p = np.array([[-1, 0, 0], [1, 0, 0], [-1, -.1, 0],
                  [0, -1, .001], [0, 1, .001], [.1, -1, .001]], np.float32)
    f = np.arange(6, dtype=np.int32).reshape(-1, 3)
    d = WarpMeshletCollisionDetector(p * .001, f, top_k=k, stride=3, high_recall=True)
    for expected in (1, 0, 0, 1):
        _, ee = d.detect(p)
        assert d.state.numpy()[2] == expected
        assert np.any((ee[:, 0] == 0) & (ee[:, 1] == 3))
        assert len(np.unique(ee, axis=0)) == len(ee)


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_direct_spatial_graph_reset(k):
    # Cold mid-edge crossing has no endpoint VT seed. Replaying the same
    # captured graph must retain canonical ownership after a reset.
    current = np.array([[-1, 0, 0], [1, 0, 0], [-1, -.1, 0],
                        [0, -1, .001], [0, 1, .001], [.1, -1, .001]], np.float32)
    faces = np.arange(6, dtype=np.int32).reshape(-1, 3)
    detector = WarpMeshletCollisionDetector(current * .001, faces, top_k=k,
                                            stride=3, spatial_discovery=True)
    assert detector.spatial_discovery and detector.high_recall
    frame = wp.array(current, dtype=wp.vec3, device=detector.device)
    detector.encode(frame)
    wp.synchronize()
    detector.reset()
    with wp.ScopedCapture() as capture:
        detector.encode(frame)
    for _ in range(2):
        detector.reset()
        for step in range(4):
            wp.capture_launch(capture.graph)
            _, ee = detector.pairs()
            assert detector.state.numpy()[2] == (1 if step in (0, 3) else 0)
            assert np.any((ee[:, 0] == 0) & (ee[:, 1] == 3))
            assert np.all(ee[:, 0] < ee[:, 1])
            assert len(np.unique(ee, axis=0)) == len(ee)


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_direct_spatial_closing_fold(k):
    # No endpoint VT seed. Each increment is below r/8 and the entire
    # approach finishes before the next scheduled discovery.
    points = np.array([[-1, 0, 0], [1, 0, 0], [-1, -.1, 0],
                       [0, -1, .013], [0, 1, .013], [.1, -1, .013]], np.float32)
    faces = np.arange(6, dtype=np.int32).reshape(-1, 3)
    detector = WarpMeshletCollisionDetector(points * .001, faces, top_k=k,
                                            stride=64, spatial_discovery=True)
    for step in range(31):
        points[3:, 2] = .013 - .0004 * step
        detector.detect(points)
        _, ee = detector.pairs()
        if step == 0:
            assert len(ee) == 0
        if step == 1:
            assert detector.state.numpy()[2] == 0
        if step == 3:
            assert detector.state.numpy()[2] == 1
        if step == 30:
            assert np.any((ee[:, 0] == 0) & (ee[:, 1] == 3))


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_direct_spatial_partial_block_refit(k):
    points, faces = layers(90)  # 270 edges: complete + partial 256-edge blocks.
    detector = WarpMeshletCollisionDetector(points, faces, top_k=k, spatial_discovery=True)
    moved = points.copy()
    moved[-3:, 0] += .04
    detector.detect(moved)
    boxes = detector.spatial_boxes
    order = boxes.order.numpy()
    endpoints = moved[detector.edges[order]]
    np.testing.assert_allclose(boxes.edge_lo.numpy(), endpoints.min(axis=1))
    np.testing.assert_allclose(boxes.edge_hi.numpy(), endpoints.max(axis=1))
    width = 8
    assert detector.spatial_leaf_width == width
    assert detector.spatial_leaf_count == (len(order) + width - 1) // width
    for leaf in range(detector.spatial_leaf_count):
        selected = slice(width * leaf, min(width * (leaf + 1), len(order)))
        np.testing.assert_allclose(boxes.leaf_lo.numpy()[leaf], endpoints[selected].min(axis=(0, 1)))
        np.testing.assert_allclose(boxes.leaf_hi.numpy()[leaf], endpoints[selected].max(axis=(0, 1)))
        assert boxes.leaf_max.numpy()[leaf] == order[selected].max()
    blocks = np.arange(0, len(order), 256)
    np.testing.assert_allclose(boxes.block_lo.numpy(), np.minimum.reduceat(endpoints.min(axis=1), blocks))
    np.testing.assert_allclose(boxes.block_hi.numpy(), np.maximum.reduceat(endpoints.max(axis=1), blocks))
    np.testing.assert_array_equal(boxes.block_max.numpy(), np.maximum.reduceat(order, blocks))
    # K=8 refits four 64-edge subgroups per full block and one tail here.
    assert detector.sub_count == (5 if k == 8 else 0)
    if k == 8:
        starts = np.arange(0, len(order), 64)
        np.testing.assert_allclose(boxes.group_lo.numpy(), np.minimum.reduceat(endpoints.min(axis=1), starts))
        np.testing.assert_allclose(boxes.group_hi.numpy(), np.maximum.reduceat(endpoints.max(axis=1), starts))
        np.testing.assert_array_equal(boxes.group_max.numpy(), np.maximum.reduceat(order, starts))


def test_meshlet_direct_spatial_relative_refresh():
    points, faces = layers(2)
    spatial = WarpMeshletCollisionDetector(points, faces, spatial_discovery=True)
    standard = WarpMeshletCollisionDetector(points, faces)
    spatial.detect(points)
    standard.detect(points)
    moved = points.copy()
    moved[3:, 2] += .001  # Above r/8, below the existing absolute CFL threshold.
    spatial.detect(moved)
    standard.detect(moved)
    assert spatial.state.numpy()[2] == 1
    assert standard.state.numpy()[2] == 0
    spatial.detect(moved)
    assert spatial.state.numpy()[2] == 0


@pytest.mark.parametrize("blockers", [4, 7])
@pytest.mark.parametrize("high_recall", [False, True])
def test_meshlet_upper_vt_seeds_ee(blockers, high_recall):
    # As in #211, the closer faces all have edge IDs below the query.
    # The only eligible crossing edge is on the fifth or eighth face.
    points = [(x, y, .002 + .0005 * i) for i in range(blockers)
              for x, y in [(-.006, -.006), (.006, -.006), (0, .008)]]
    points += [(0, -.003, 0), (0, .003, 0), (0, 0, -.008),
               (-.0085, 0, .0065), (.0085, 0, .0065), (0, .008, .0135)]
    points = np.array(points, np.float32)
    faces = np.arange(len(points), dtype=np.int32).reshape(-1, 3)
    d = WarpMeshletCollisionDetector(points, faces, query_radius=.01, top_k=8, high_recall=high_recall)
    q = 3 * blockers
    rev_sentinel = 0 if high_recall else -1
    for discovery in (1, 0):
        # Isolate VT seeding from all previous EE and reverse hints.
        d.ee_prev.fill_(-1)
        d.ee_rev.fill_(rev_sentinel)
        vt, ee = d.detect(points)
        assert d.state.numpy()[2] == discovery
        assert vt[vt[:, 0] == q, 1].tolist()[-1] == blockers + 1
        assert np.count_nonzero((ee[:, 0] == q) & (ee[:, 1] == q + 3)) == 1


@pytest.mark.parametrize("high_recall", [False, True])
def test_meshlet_upper_vt_survivor_expansion(high_recall):
    # Expanding the first seed inserts face 9 and evicts the eighth seed.
    # Its neighbor (face 10) must still be visited using the original snapshot.
    points, faces = layers(9)
    points = np.vstack((points, np.array([[0, 0, .0001], [0, 0, .00015]], np.float32)))
    faces = np.vstack((faces, np.array([[3, 4, 27], [24, 25, 28]], np.int32)))
    d = WarpMeshletCollisionDetector(points, faces, top_k=8, high_recall=high_recall)
    d.detect(points)
    old = np.full_like(d.vt_prev.numpy(), -1)
    to_slot = np.argsort(d.slot_faces.numpy()[:, 3])
    old[0, 0] = to_slot[1:9]
    d.vt_prev.assign(old)
    vt, _ = d.detect(points)
    assert d.state.numpy()[2] == 0
    assert set(vt[vt[:, 0] == 0, 1]) == {1, 2, 3, 4, 5, 6, 9, 10}


def test_retained_width():
    with pytest.raises(ValueError, match="top_k=8"):
        WarpCollisionDetector(*layers(), retain_vt_candidates=True)
    assert WarpCollisionDetector(*layers(), top_k=8)._retained_vt is None


@pytest.mark.parametrize("options", [{}, {"frontier": True}, {"merged_expansion": False}])
def test_retained_candidates(options):
    points, faces = layers()
    d = WarpCollisionDetector(points, faces, top_k=8, stride=8, retain_vt_candidates=True, **options)
    d.encode(d.positions)
    wp.synchronize()
    with wp.ScopedCapture() as capture:
        d.encode(d.positions)

    # Force a crowded row without relying on hash insertion order. Each lane
    # sees the eight common seeds and a closer private proposal.
    d.reset()
    d.encode(d.positions)
    d.vertex_reverse.fill_(-1)
    previous = np.full_like(d.previous_vt.numpy(), -1)
    previous[0, 0] = np.arange(4, 12)
    d.previous_vt.assign(previous)
    proposals = np.full_like(d._retained_vt.numpy(), -1)
    proposals[0, :4] = [1, 2, 3, 1]
    d._retained_vt.assign(proposals)
    wp.capture_launch(capture.graph)
    vt, ee = d.pairs()
    np.testing.assert_array_equal(np.sort(vt[vt[:, 0] == 0, 1]), np.arange(1, 9))
    assert set(d._retained_vt.numpy()[0]) == {9, 10}
    for pairs in (vt, ee):
        assert len(np.unique(pairs, axis=0)) == len(pairs)
        assert np.bincount(pairs[:, 0]).max(initial=0) <= 8

    # Remove all other paths to the saved targets. Moving layer 10 just
    # outside the new row's reach must leave only layer 9, once.
    d.vertex_reverse.fill_(-1)
    d.previous_vt.fill_(-1)
    points[30:33, 2] += .1
    d.positions.assign(points)
    d.last_positions.assign(points)  # Suppress a spatial rebuild for this isolated test.
    wp.capture_launch(capture.graph)
    vt, _ = d.pairs()
    assert d.hash_counts.numpy().sum() == 0
    assert vt[vt[:, 0] == 0, 1].tolist() == [9]
    assert np.all(d._retained_vt.numpy()[0] == -1)
    d._retained_vt.assign(proposals)
    d.reset()
    assert np.all(d._retained_vt.numpy() == -1)


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_mask_boundaries(k):
    # Keep the rest order fixed, then move the last face of the first
    # superbox and the only face of the next one into the query radius.
    points, faces = layers(1025)
    d = WarpMeshletCollisionDetector(points, faces, top_k=k, high_recall=True)
    order = d.slot_faces.numpy()[:, 3]
    query, last, tail = order[[0, 1023, 1024]]
    points[:, 2] = 1.0
    points[faces[query], 2] = 0.0
    points[faces[last], 2] = .001
    points[faces[tail], 2] = .003
    vt, ee = d.detect(points)
    for vertex in faces[query]:
        assert set(vt[vt[:, 0] == vertex, 1]) == {last, tail}
    assert len(np.unique(ee, axis=0)) == len(ee)


@pytest.mark.parametrize("k", [4, 8])
@pytest.mark.parametrize("n, blocks, groups", [
    (10837, 127, 0),   # 32511 edges, just below the group threshold.
    (10838, 128, 16),
    (10926, 129, 17),  # Only ten edges in the last group.
])
def test_meshlet_direct_spatial_group_graph_reset(k, n, blocks, groups):
    # Keep the grid sparse and put the last triangle at the end of Morton order.
    grid = np.arange(n)
    rest = np.tile(np.array([[0, 0, 0], [.003, 0, 0], [0, .003, 0]], np.float32), (n, 1))
    rest[:, 0] += np.repeat(grid % 128, 3) * .05
    rest[:, 1] += np.repeat(grid // 128, 3) * .05
    rest[-3:, 2] = 1.
    faces = np.arange(3 * n, dtype=np.int32).reshape(-1, 3)
    detector = WarpMeshletCollisionDetector(rest, faces, top_k=k, stride=3, spatial_discovery=True)
    assert detector.spatial_block_count == blocks
    assert detector.spatial_group_count == groups
    assert detector.sub_count == ((3 * n + 63) // 64 if k == 8 and not groups else 0)
    assert detector.spatial_leaf_width == (16 if groups else 8)
    boxes = detector.spatial_boxes
    order = boxes.order.numpy()
    tail = 3 * (n - 1)
    assert tail in order[-3:]

    # Cross the first and last triangles away from all other edges and VT seeds.
    crossed = rest.copy()
    crossed[:3] = [[-.12, 0, 0], [-.08, 0, 0], [-.12, -.003, 0]]
    crossed[-3:] = [[-.1, -.02, .001], [-.1, .02, .001], [-.097, -.02, .001]]
    frame = wp.array(rest, dtype=wp.vec3, device=detector.device)
    detector.encode(frame)
    wp.synchronize()
    detector.reset()
    with wp.ScopedCapture() as capture:
        detector.encode(frame)

    for points, hit in ((crossed, True), (rest, False), (crossed, True)):
        detector.reset()
        frame.assign(points)
        for step in range(4):
            wp.capture_launch(capture.graph)
            _, ee = detector.pairs()
            assert detector.state.numpy()[2] == (1 if step in (0, 3) else 0)
            assert np.count_nonzero((ee[:, 0] == 0) & (ee[:, 1] == tail)) == int(hit)
            assert np.all(ee[:, 0] < ee[:, 1])
            assert len(np.unique(ee, axis=0)) == len(ee)

            if groups and step == 0:
                starts = np.arange(0, len(order), 8 * 256)
                endpoints = points[detector.edges[order]]
                lo = np.minimum.reduceat(endpoints.min(axis=1), starts, axis=0)
                hi = np.maximum.reduceat(endpoints.max(axis=1), starts, axis=0)
                np.testing.assert_allclose(boxes.group_lo.numpy(), lo)
                np.testing.assert_allclose(boxes.group_hi.numpy(), hi)
                np.testing.assert_array_equal(boxes.group_max.numpy(), np.maximum.reduceat(order, starts))


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_direct_spatial_last_leaf_bit(k):
    # Pick the final Morton slot so the crossing requires the highest
    # mask bit even though the block has only 255 edges.
    rest, faces = layers(85)
    rest[:, 2] = np.repeat(np.arange(85, dtype=np.float32) * .04, 3)
    d = WarpMeshletCollisionDetector(rest, faces, top_k=k, spatial_discovery=True)
    assert d.spatial_leaf_count == 32
    tail = int(d.spatial_boxes.order.numpy()[-1])
    a, b = d.edges[tail]
    assert a // 3 == b // 3 and a // 3 != 0
    crossed = rest.copy()
    crossed[:3] = [[-.02, 0, 0], [.02, 0, 0], [-.02, -.003, 0]]
    third = next(v for v in faces[a // 3] if v != a and v != b)
    crossed[[a, b, third]] = [[0, -.02, .001], [0, .02, .001], [.003, -.02, .001]]
    _, ee = d.detect(crossed)
    assert np.count_nonzero((ee[:, 0] == 0) & (ee[:, 1] == tail)) == 1


def test_spatial_k8_compact_vt_rows():
    # The isolated triangle emits nothing. The other vertices can fill
    # their rows, including vertices in the last partial warp.
    points, faces = layers(13)
    points[:3, 2] = 1.0
    d = WarpMeshletCollisionDetector(points, faces, top_k=8, stride=3, spatial_discovery=True)
    face_ids = d.slot_faces.numpy()[:, 3]
    for phase in (0, 1):
        vt, _ = d.detect(points)
        history = d.vt_prev.numpy()[phase, :len(points)]
        owners, slots = np.nonzero(history >= 0)
        sizes = np.bincount(owners, minlength=len(points))
        assert sizes[:3].sum() == 0 and sizes[-1] == 8
        expected = np.column_stack((owners, face_ids[history[owners, slots]]))
        np.testing.assert_array_equal(vt[np.argsort(vt[:, 0], kind="stable")], expected)


def test_spatial_k8_compact_ee_rows():
    # 39 edges leave a partial warp. Empty and full queries share the
    # output buffer, and the reservation order between queries can vary.
    points, faces = layers(13)
    d = WarpMeshletCollisionDetector(points, faces, top_k=8, stride=1, spatial_discovery=True)
    for phase in (0, 1):
        _, ee = d.detect(points)
        history = d.ee_prev.numpy()[phase]
        owners, slots = np.nonzero(history >= 0)
        sizes = np.bincount(owners, minlength=d.edge_count)
        assert sizes.min() == 0 and sizes.max() == 8
        expected = np.column_stack((owners, history[owners, slots]))
        np.testing.assert_array_equal(ee[np.argsort(ee[:, 0], kind="stable")], expected)


def test_spatial_k8_mask_rechecks_tightened_cutoff():
    # All nine candidate faces pass the initial mask. The first seven
    # are closer, then two coplanar faces tie for the final slot.
    points, faces = layers(10)
    detector = WarpMeshletCollisionDetector(points, faces, top_k=8, spatial_discovery=True)
    order = detector.slot_faces.numpy()[:, 3]
    positions = points.copy()
    for slot, face in enumerate(order[:9]):
        # A power-of-two side gives an exact projection for slot 7.
        # For slot 8, FP32 can round the squared distance one ULP
        # below its box distance, which equals the tightened cutoff.
        side = 1.0 / 256 if slot == 7 else .003
        z = .00025 * (slot + 1) if slot < 7 else 0.0
        positions[faces[face]] = [[0, 0, z], [side, 0, z], [0, side, z]]
    query = faces[order[9], 0]
    positions[query] = [.00075, .00075, .003]
    vt, _ = detector.detect(positions)
    np.testing.assert_array_equal(np.sort(vt[vt[:, 0] == query, 1]), np.sort(order[:8]))


@pytest.mark.parametrize("n", [32, 33, 63, 64, 65])
def test_spatial_k8_vt_mask_boundaries(n):
    # Put the only nearby faces in the high bit of the first mask
    # and the final valid slot, including a one-face tail.
    rest, faces = layers(n)
    d = WarpMeshletCollisionDetector(rest, faces, top_k=8, spatial_discovery=True)
    assert d.sub_count and not d.virt_count
    order = d.slot_faces.numpy()[:, 3]
    query = faces[order[0], 0]
    selected = order[np.unique([31, n - 1])]
    points = rest.copy()
    points[:, 2] = 1.0
    points[faces[order[0]], 2] = 0.0
    points[faces[selected], 2] = .001
    for _ in range(2):
        vt, _ = d.detect(points)
        np.testing.assert_array_equal(np.sort(vt[vt[:, 0] == query, 1]), np.sort(selected))


def _two_layer_gap(gap, r=0.0075):
    points, faces = layers(2)
    points[:3, 2] = -0.5 * gap * r
    points[3:, 2] = 0.5 * gap * r
    return points, faces


def _sorted_pairs(pairs):
    if len(pairs) == 0:
        return np.empty((0, 2), dtype=np.int32)
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    return pairs[order]


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_high_recall_opposing_first_contact(k):
    # Two disconnected parallel triangles 1.1r apart move 0.35r toward each other
    # on step 2 (0.7r closing -> 0.4r gap), below the 0.45r single-vertex gate.
    r = 0.0075
    p0, faces = _two_layer_gap(1.1, r)
    p1, _ = _two_layer_gap(0.4, r)

    d = WarpMeshletCollisionDetector(p0, faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    ref = WarpMeshletCollisionDetector(p0, faces, query_radius=r, top_k=k, high_recall=True, stride=1)

    d.detect(p0)
    ref.detect(p0)
    vt, ee = d.detect(p1)
    ref_vt, ref_ee = ref.detect(p1)

    assert len(ref_vt) > 0 and len(ref_ee) > 0
    assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 1
    np.testing.assert_allclose(d.prev_disc_pos.numpy(), p0)
    np.testing.assert_array_equal(_sorted_pairs(vt), _sorted_pairs(ref_vt))
    np.testing.assert_array_equal(_sorted_pairs(ee), _sorted_pairs(ref_ee))


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_high_recall_separation_reversal(k):
    # Symmetric 0.21r/step separation and reversal: net displacement from discovery
    # returns to zero on step 2 after all cross-sheet witnesses were dropped at 1.32r.
    r = 0.0075
    gaps = [0.90, 1.32, 0.90, 0.48]
    poses = [_two_layer_gap(g, r)[0] for g in gaps]
    _, faces = _two_layer_gap(gaps[0], r)

    d = WarpMeshletCollisionDetector(poses[0], faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    ref = WarpMeshletCollisionDetector(poses[0], faces, query_radius=r, top_k=k, high_recall=True, stride=1)

    counts = []
    ee_ages = []
    for step, p in enumerate(poses):
        vt, ee = d.detect(p)
        ref_vt, ref_ee = ref.detect(p)
        counts.append(len(vt))
        ee_ages.append(int(d.state.numpy()[1]))
        np.testing.assert_array_equal(_sorted_pairs(vt), _sorted_pairs(ref_vt))
        if step == len(poses) - 1:
            np.testing.assert_array_equal(_sorted_pairs(ee), _sorted_pairs(ref_ee))

    assert counts == [6, 0, 6, 6]
    # VT-only refresh must preserve EE discovery age and anchor positions.
    assert ee_ages == [0, 1, 2, 3]
    np.testing.assert_allclose(d.prev_disc_pos.numpy(), poses[0])


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_high_recall_reversal_graph_reset(k):
    # Replaying the separation+reversal trajectory through a captured CUDA Graph
    # across resets must match eager execution (pairs and device state).
    r = 0.0075
    gaps = (0.90, 1.32, 0.90, 0.48)
    poses = [_two_layer_gap(g, r)[0] for g in gaps]
    _, faces = _two_layer_gap(gaps[0], r)

    d = WarpMeshletCollisionDetector(poses[0], faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    eager = WarpMeshletCollisionDetector(poses[0], faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    frame = wp.array(poses[0], dtype=wp.vec3, device=d.device)
    d.encode(frame)
    wp.synchronize()
    d.reset()
    with wp.ScopedCapture() as capture:
        d.encode(frame)

    for _ in range(2):
        d.reset()
        eager.reset()
        counts = []
        for p in poses:
            e_vt, e_ee = eager.detect(p)
            frame.assign(p)
            wp.capture_launch(capture.graph)
            g_vt, g_ee = d.pairs()
            counts.append(len(g_vt))
            np.testing.assert_array_equal(_sorted_pairs(g_vt), _sorted_pairs(e_vt))
            np.testing.assert_array_equal(_sorted_pairs(g_ee), _sorted_pairs(e_ee))
            np.testing.assert_array_equal(d.state.numpy(), eager.state.numpy())
        assert counts == [6, 0, 6, 6]


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_high_recall_crease_fold_reuse(k):
    # A 1-ring hinge fold crossing below CREASE_SQUARED (0.0024) on a reuse step
    # with sub-threshold motion (0.347r < 0.45r) must still recover VT and EE pairs.
    r = 0.0075
    faces = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int32)
    p0 = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.0027]], dtype=np.float32)
    p1 = p0.copy()
    p1[3, 2] = 0.0001

    d = WarpMeshletCollisionDetector(p0, faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    ref = WarpMeshletCollisionDetector(p0, faces, query_radius=r, top_k=k, high_recall=True, stride=1)

    vt0, ee0 = d.detect(p0)
    ref_vt0, ref_ee0 = ref.detect(p0)
    assert len(vt0) == 0 and len(ee0) == 0
    assert len(ref_vt0) == 0 and len(ref_ee0) == 0

    for _ in range(5):
        vt, ee = d.detect(p1)
        ref_vt, ref_ee = ref.detect(p1)
        assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 0
        assert len(ref_vt) == 2 and len(ref_ee) == 2
        np.testing.assert_array_equal(_sorted_pairs(vt), _sorted_pairs(ref_vt))
        np.testing.assert_array_equal(_sorted_pairs(ee), _sorted_pairs(ref_ee))


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_spatial_stationary_keeps_vt_discovery(k):
    # #254 integration regression: spatial_discovery=True skips reuse_vt, so a
    # stationary second step must still run VT discovery while reusing EE discovery state.
    r = 0.0075
    points, faces = layers(4)
    d = WarpMeshletCollisionDetector(points, faces, query_radius=r, top_k=k, stride=6, spatial_discovery=True)
    ref = WarpMeshletCollisionDetector(points, faces, query_radius=r, top_k=k, stride=1, spatial_discovery=True)

    vt0, _ = d.detect(points)
    ref_vt0, _ = ref.detect(points)
    assert len(vt0) > 0
    assert d.state.numpy()[2] == 1 and d.state.numpy()[3] == 1
    np.testing.assert_array_equal(_sorted_pairs(vt0), _sorted_pairs(ref_vt0))

    vt1, _ = d.detect(points)
    ref_vt1, _ = ref.detect(points)
    assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 1
    np.testing.assert_array_equal(_sorted_pairs(vt1), _sorted_pairs(ref_vt1))


@pytest.mark.parametrize("k", [4, 8])
@pytest.mark.parametrize("n_verts", [127, 128, 129])
def test_meshlet_high_recall_motion_reduction_block_boundaries(k, n_verts):
    # Test exact 128-lane reduction boundaries (127, 128, 129 real vertices):
    # moving only the final vertex opposite to all other vertices must trigger
    # a VT-only refresh, while uniform translation must stay at zero budget.
    r = 0.0075
    idx = np.arange(n_verts, dtype=np.float32)
    points = np.column_stack((idx * 0.05, (idx % 2) * 0.01, np.zeros(n_verts, dtype=np.float32)))
    faces = np.column_stack((
        np.arange(0, n_verts - 2, dtype=np.int32),
        np.arange(1, n_verts - 1, dtype=np.int32),
        np.arange(2, n_verts, dtype=np.int32),
    ))
    d = WarpMeshletCollisionDetector(points, faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    d.detect(points)

    translated = points.copy()
    translated[:, 0] += 0.15 * r
    d.detect(translated)
    assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 0
    assert float(d.vt_budget.numpy()[0]) == pytest.approx(0.0, abs=1e-6)

    # Opposite tail vertex: per-vertex travel is 0.25r (< 0.45r EE CFL),
    # relative diameter is 0.50r (> 0.45r VT budget).
    d.reset()
    d.detect(points)
    opp = points.copy()
    opp[:-1, 0] += 0.25 * r
    opp[-1, 0] -= 0.25 * r
    d.detect(opp)
    assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 1
    assert float(d.vt_budget.numpy()[0]) == 0.0


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_high_recall_padding_pure_translation(k):
    # Real vertex count spanning a partial 128-lane block: pure rigid translation
    # (positive and negative) below the EE CFL limit must not trigger a spurious
    # relative-motion VT refresh due to padding or virtual lanes.
    r = 0.0075
    points, faces = layers(43)  # 129 vertices -> 1 full 128-block + 1 tail vertex
    d = WarpMeshletCollisionDetector(points, faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    d.detect(points)
    shifted = points.copy()
    shifted[:, 0] += 0.15 * r
    d.detect(shifted)
    shifted2 = shifted.copy()
    shifted2[:, 0] -= 0.15 * r
    d.detect(shifted2)
    # Relative travel is 0 under pure translation (0.15r < 0.45r EE step/cum limit).
    assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 0
    assert float(d.vt_budget.numpy()[0]) == pytest.approx(0.0, abs=1e-6)

    # Same check when long edges (> 2r) introduce virtual interior query samples.
    long_pts, long_faces = layers(43)
    long_pts[:, 0] *= 10.0  # edge length 0.03 > 2r = 0.015 -> virtual queries exist
    dv = WarpMeshletCollisionDetector(long_pts, long_faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    assert dv.virt_count > 0
    dv.detect(long_pts)
    long_s1 = long_pts.copy()
    long_s1[:, 1] -= 0.15 * r
    dv.detect(long_s1)
    long_s2 = long_s1.copy()
    long_s2[:, 1] -= 0.15 * r
    dv.detect(long_s2)
    assert dv.state.numpy()[2] == 0 and dv.state.numpy()[3] == 0
    assert float(dv.vt_budget.numpy()[0]) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_high_recall_radius_override_resets_vt_budget(k):
    r = 0.0075
    p0, faces = _two_layer_gap(0.90, r)
    p1, _ = _two_layer_gap(1.10, r)  # 0.10r per vertex / 0.20r relative: accumulates below all thresholds
    d = WarpMeshletCollisionDetector(p0, faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    d.detect(p0)
    d.detect(p1)  # accumulates VT budget
    assert float(d.vt_budget.numpy()[0]) > 0.0
    d.detect(p1, query_radius=r * 1.1)  # radius change forces full discovery & clears budget
    assert d.state.numpy()[2] == 1
    assert float(d.vt_budget.numpy()[0]) == 0.0
    d.detect(p1, query_radius=r)  # returning to default radius also forces full discovery
    assert d.state.numpy()[2] == 1
    assert float(d.vt_budget.numpy()[0]) == 0.0


@pytest.mark.parametrize("k", [4, 8])
@pytest.mark.parametrize("opts", [{}, {"high_recall": True}, {"spatial_discovery": True}])
def test_meshlet_radius_sq_ulp_refresh(k, opts):
    # Two float64 radii with identical float32 value but 1-ULP distinct float32 radius_sq
    # must still trigger a full discovery refresh across all Meshlet presets.
    r1, r2 = 0.0074999997, 0.0075
    assert np.float32(r1) == np.float32(r2)
    assert np.float32(r1 * r1) != np.float32(r2 * r2)
    p0, faces = _two_layer_gap(0.90, r2)
    d = WarpMeshletCollisionDetector(p0, faces, query_radius=r1, top_k=k, stride=6, **opts)
    d.detect(p0)
    assert d.state.numpy()[2] == 1
    d.detect(p0)
    assert d.state.numpy()[2] == 0
    d.detect(p0, query_radius=r2)
    assert d.state.numpy()[2] == 1


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_high_recall_three_face_crease_fold_reuse(k):
    # Three-face manifold fan where faces 0 and 2 share only 1-ring vertex 2
    # (no shared edge). Folding below CREASE_SQUARED on a reuse step must still
    # recover all VT and EE contacts via 1-ring-vertex-sharing spare crease slots.
    r = 0.0075
    faces = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4]], dtype=np.int32)
    p0 = 0.001 * np.array([
        [0.0, 0.0, 0.0],
        [7.0, 0.0, 0.0],
        [7.0, 7.0, 0.0],
        [7.0, 7.0, 7.0],
        [0.0, 0.0, 2.7],
    ], dtype=np.float32)
    p1 = p0.copy()
    p1[4, 2] = 0.0001

    d = WarpMeshletCollisionDetector(p0, faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    ref = WarpMeshletCollisionDetector(p0, faces, query_radius=r, top_k=k, high_recall=True, stride=1)

    vt0, ee0 = d.detect(p0)
    ref_vt0, ref_ee0 = ref.detect(p0)
    assert len(vt0) == 0 and len(ee0) == 0
    assert len(ref_vt0) == 0 and len(ref_ee0) == 0

    for _ in range(5):
        vt, ee = d.detect(p1)
        ref_vt, ref_ee = ref.detect(p1)
        assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 0
        assert len(ref_vt) == 2 and len(ref_ee) == 3
        np.testing.assert_array_equal(_sorted_pairs(vt), _sorted_pairs(ref_vt))
        np.testing.assert_array_equal(_sorted_pairs(ee), _sorted_pairs(ref_ee))


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_high_recall_deterministic_reverse_hints(k):
    # Edges 5 and 33 land in distinct 32-thread blocks under Morton edge_order
    # and both hash to ee_rev[0, 6] on step 1 (5 % 4 == 33 % 4 == 1).
    # Inverted-ID atomic_max must deterministically preserve edge 5 over edge 33.
    r = 0.0075
    rest, faces = layers(12)  # 36 edges -> spans two 32-edge blocks
    tri = np.array([[0.0, 0.0, 0.0], [0.003, 0.0, 0.0], [0.0, 0.003, 0.0]], dtype=np.float32)
    for i in range(12):
        rest[3 * i:3 * i + 3] = tri
        if 2 <= i <= 10:
            rest[3 * i:3 * i + 3, 0] += 0.2 * (i - 1)
    # Place triangle 1 above face 0 (only vertex 4 in range at step 0, so edge 5=(3,5) is outside r)
    # and triangle 11 below face 0 (1.30r from triangle 1, so both see only face 0 at fj=0).
    p0 = rest.copy()
    p0[3] = [-0.003, 0.0, 1.02 * r]
    p0[4] = [0.0, 0.0, 0.99 * r]
    p0[5] = [0.0, -0.003, 1.02 * r]
    p0[33:36, 2] = -0.70 * r
    # Move vertices 3 and 5 down by 0.42r (< 0.45r) into range of face 0 on a pure reuse step.
    p1 = p0.copy()
    p1[[3, 5], 2] = 0.60 * r

    d = WarpMeshletCollisionDetector(p0, faces, query_radius=r, top_k=k, high_recall=True, stride=6)
    assert tuple(d.edges[0]) == (0, 1) and tuple(d.edges[5]) == (3, 5) and tuple(d.edges[33]) == (33, 34)
    inv_order = np.argsort(d.edge_order.numpy())
    assert int(inv_order[5]) // 32 != int(inv_order[33]) // 32
    first_rev = None
    first_ee = None
    for _ in range(5):
        d.reset()
        _, ee0 = d.detect(p0)
        assert not np.any((ee0[:, 0] == 0) & (ee0[:, 1] == 5))
        d.detect(p1)
        assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 0
        rev_now = d.ee_rev.numpy()[:3].copy()
        # Col 6 = new_phase(1)*4 + ((edge_id + qi(0) + fj(0) + step(1) + c_idx(0)) & 3)
        assert rev_now[0, 6] == 2147483647 - 5
        _, ee2 = d.detect(p1)
        assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 0
        assert np.any((ee2[:, 0] == 0) & (ee2[:, 1] == 5))
        ee_now = _sorted_pairs(ee2)
        if first_rev is None:
            first_rev = rev_now
            first_ee = ee_now
        else:
            np.testing.assert_array_equal(rev_now, first_rev)
            np.testing.assert_array_equal(ee_now, first_ee)

    # Strictly isolate reverse-hint decoding: clear all VT/EE history and every
    # other reverse-hint slot so ee_rev[0, 6] is the sole source of (0, 5).
    d.reset()
    d.detect(p0)
    d.detect(p1)
    assert d.ee_rev.numpy()[0, 6] == 2147483647 - 5
    rev_only = np.zeros_like(d.ee_rev.numpy())
    rev_only[0, 6] = 2147483647 - 5
    d.ee_rev.assign(rev_only)
    d.vt_prev.fill_(-1)
    d.ee_prev.fill_(-1)
    _, ee_iso = d.detect(p1)
    assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 0
    assert np.any((ee_iso[:, 0] == 0) & (ee_iso[:, 1] == 5))
    assert d.ee_rev.numpy()[0, 6] == 0

    # Negative control: with all history and reverse hints cleared, (0, 5) is absent.
    d.reset()
    d.detect(p0)
    d.detect(p1)
    d.ee_rev.fill_(0)
    d.vt_prev.fill_(-1)
    d.ee_prev.fill_(-1)
    _, ee_none = d.detect(p1)
    assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 0
    assert not np.any((ee_none[:, 0] == 0) & (ee_none[:, 1] == 5))


def test_meshlet_high_recall_k8_upper_vt_reverse_scatter():
    # In K=8 high_recall=True, upper-half VT slot fj=4 (rank 0 <= 1) must still
    # scatter deterministic reverse hints on reuse steps to a lower-ID owner.
    r = 0.01
    tri = np.array([[0.0, 0.0, 0.0], [0.003, 0.0, 0.0], [0.0, 0.003, 0.0]], dtype=np.float32)
    # Face 0 at z=0 (owner edge 0); blockers 1..4 above face 5 (> r from face 0);
    # face 5 at z=0.0065 sees blockers 1..4 in slots 0..3 and face 0 in slot 4.
    zs = [0.0, 0.0105, 0.0110, 0.0115, 0.0120, 0.0065]
    points = np.vstack([tri + np.array([0.0, 0.0, z], dtype=np.float32) for z in zs])
    faces = np.arange(len(points), dtype=np.int32).reshape(-1, 3)

    d = WarpMeshletCollisionDetector(points, faces, query_radius=r, top_k=8, high_recall=True, stride=6)
    assert tuple(d.edges[0]) == (0, 1) and tuple(d.edges[15]) == (15, 16)
    d.detect(points)
    d.ee_rev.fill_(0)
    vt1, _ = d.detect(points)
    assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 0
    assert vt1[vt1[:, 0] == 15, 1].tolist()[4] == 0
    # Step 1 (new_phase=1), edge 15, qi=0, fj=4 (rank=0, (fj>>2)*2=2), c_idx=0 -> col 6.
    assert d.ee_rev.numpy()[0, 6] == 2147483647 - 15

    # Isolate that single upper-half reverse hint and verify step 2 decodes (0, 15).
    rev_only = np.zeros_like(d.ee_rev.numpy())
    rev_only[0, 6] = 2147483647 - 15
    d.ee_rev.assign(rev_only)
    d.vt_prev.fill_(-1)
    d.ee_prev.fill_(-1)
    _, ee2 = d.detect(points)
    assert d.state.numpy()[2] == 0 and d.state.numpy()[3] == 0
    assert np.any((ee2[:, 0] == 0) & (ee2[:, 1] == 15))
    assert d.ee_rev.numpy()[0, 6] == 0
