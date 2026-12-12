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


@pytest.mark.parametrize("top_k, vt_k", [(4, 16), (8, 4), (8, 12), (8, 16.0)])
def test_invalid_vt_width(top_k, vt_k):
    with pytest.raises(ValueError, match="vt_k"):
        WarpCollisionDetector(*layers(), top_k=top_k, vt_k=vt_k)


@pytest.mark.parametrize("options", [{}, {"frontier": True}, {"merged_expansion": False}])
def test_wider_vertex_history(options):
    points, faces = layers(17)
    d = WarpCollisionDetector(points, faces, top_k=8, vt_k=16, **options)
    assert (d.vt_k, d.top_k) == (16, 8)
    assert (len(d.vt_query), len(d.ee_query)) == (16 * len(points), 8 * len(d.edges))
    d.encode(d.positions)
    wp.synchronize()
    with wp.ScopedCapture() as capture:
        d.encode(d.positions)
    d.reset()

    # One target per other layer. Exercising all 16 slots deterministically
    # avoids relying on hash bucket order to find the most distant layers.
    history = d.previous_vt.numpy()
    history[1, 0, :] = np.arange(1, 17)
    d.previous_vt.assign(history)
    wp.capture_launch(capture.graph)
    vt, ee = d.pairs()
    np.testing.assert_array_equal(np.sort(vt[vt[:, 0] == 0, 1]), np.arange(1, 17))
    for pairs, limit in ((vt, 16), (ee, 8)):
        assert len(np.unique(pairs, axis=0)) == len(pairs)
        assert np.bincount(pairs[:, 0]).max(initial=0) <= limit
    assert np.all(ee[:, 0] < ee[:, 1])

    # Cached far layers must drop out on graph replay with new positions.
    points[3 * 9:, 2] += .1
    d.positions.assign(points)
    wp.capture_launch(capture.graph)
    vt, _ = d.pairs()
    np.testing.assert_array_equal(np.sort(vt[vt[:, 0] == 0, 1]), np.arange(1, 9))
    d.reset()
    assert np.all(d.previous_vt.numpy() == -1)
    assert np.all(d.previous_ee.numpy() == -1)
