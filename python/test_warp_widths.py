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


@pytest.mark.parametrize("blockers", [4, 7])
def test_meshlet_upper_vt_seeds_ee(blockers):
    # As in #211, the closer faces all have edge IDs below the query.
    # The only eligible crossing edge is on the fifth or eighth face.
    points = [(x, y, .002 + .0005 * i) for i in range(blockers)
              for x, y in [(-.006, -.006), (.006, -.006), (0, .008)]]
    points += [(0, -.003, 0), (0, .003, 0), (0, 0, -.008),
               (-.0085, 0, .0065), (.0085, 0, .0065), (0, .008, .0135)]
    points = np.array(points, np.float32)
    faces = np.arange(len(points), dtype=np.int32).reshape(-1, 3)
    d = WarpMeshletCollisionDetector(points, faces, query_radius=.01, top_k=8)
    q = 3 * blockers
    for discovery in (1, 0):
        # Isolate VT seeding from all previous EE and reverse hints.
        d.ee_prev.fill_(-1)
        d.ee_rev.fill_(-1)
        vt, ee = d.detect(points)
        assert d.state.numpy()[2] == discovery
        assert vt[vt[:, 0] == q, 1].tolist()[-1] == blockers + 1
        assert np.count_nonzero((ee[:, 0] == q) & (ee[:, 1] == q + 3)) == 1


def test_meshlet_upper_vt_survivor_expansion():
    # Expanding the first seed inserts face 9 and evicts the eighth seed.
    # Its neighbor (face 10) must still be visited using the original snapshot.
    points, faces = layers(9)
    points = np.vstack((points, np.array([[0, 0, .0001], [0, 0, .00015]], np.float32)))
    faces = np.vstack((faces, np.array([[3, 4, 27], [24, 25, 28]], np.int32)))
    d = WarpMeshletCollisionDetector(points, faces, top_k=8)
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
def test_meshlet_high_recall_opposing_first_contact(k):
    # Two disconnected parallel triangles 1.1r apart move 0.35r toward each other
    # on step 2 (0.7r closing -> 0.4r gap), below the 0.45r single-vertex gate.
    r = 0.0075
    points, faces = layers(2)
    points[faces[0], 2] = 0.0
    points[faces[1], 2] = 1.1 * r

    moved = points.copy()
    moved[faces[0], 2] += 0.35 * r
    moved[faces[1], 2] -= 0.35 * r

    d = WarpMeshletCollisionDetector(points, faces, query_radius=r, top_k=k, high_recall=True)
    ref = WarpMeshletCollisionDetector(points, faces, query_radius=r, top_k=k, high_recall=True, stride=1)

    d.detect(points)
    ref.detect(points)
    vt, ee = d.detect(moved)
    ref_vt, ref_ee = ref.detect(moved)

    assert len(ref_vt) > 0 and len(ref_ee) > 0
    assert set(map(tuple, vt.tolist())) == set(map(tuple, ref_vt.tolist()))
    assert set(map(tuple, ee.tolist())) == set(map(tuple, ref_ee.tolist()))
