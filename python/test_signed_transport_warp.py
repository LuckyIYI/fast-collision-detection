"""Native Warp Signed Transport K4/K8 correctness, edge-case, and CUDA Graph replay tests (#280)."""

import numpy as np
import pytest
import warp as wp

from signed_transport_warp import SignedTransportWarpDetector


def _make_stacked(heights):
    pos = [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0]]
    faces = [[0, 1, 2]]
    bodies = [0, 0, 0]
    for s, z in enumerate(heights):
        base = len(pos)
        dx = 0.0001 * (s % 3)
        pos.extend([[-0.005 + dx, -0.005, z], [0.025 + dx, -0.005, z], [-0.005 + dx, 0.025, z]])
        faces.append([base, base + 1, base + 2])
        b = (s % 2) + 1
        bodies.extend([b, b, b])
    return np.array(pos, dtype=np.float32), np.array(faces, dtype=np.int32), np.array(bodies, dtype=np.int32)


@pytest.mark.parametrize("top_k", [4, 8])
@pytest.mark.parametrize("reuse", [False, True])
def test_stacked_k4_k8_and_ties(top_k, reuse):
    # Fewer than K, exact K, >K, and ties across ranks 4/5 and 8/9
    for heights, expected_v0 in [
        ([0.002, 0.004], [1, 2]),
        ([0.001 * i for i in range(1, top_k + 1)], list(range(1, top_k + 1))),
        ([0.001 * i for i in range(1, 13)], list(range(1, top_k + 1))),
        ([0.003] * 12, list(range(1, top_k + 1))),  # deterministic lowest-orig-ID tie break!
    ]:
        pos, faces, _ = _make_stacked(heights)
        det = SignedTransportWarpDetector(pos, faces, query_radius=0.015, top_k=top_k, reuse=reuse)
        for _ in range(2):
            vt, ee = det.detect(pos)
            v0 = sorted(vt[vt[:, 0] == 0, 1].tolist())
            assert v0 == expected_v0
            assert len(v0) == len(set(v0))
            if len(ee) > 0:
                assert (ee[:, 0] < ee[:, 1]).all()
        det.reset()
        vt, _ = det.detect(pos)
        assert sorted(vt[vt[:, 0] == 0, 1].tolist()) == expected_v0


@pytest.mark.parametrize("top_k", [4, 8])
def test_near_parallel_ee_278(top_k):
    pos = np.array(
        [
            [0.0013, -0.026041936, 0.0],
            [0.0, -0.02377742, 0.0],
            [0.0018, -0.026141936, 0.0],
            [-0.0026, -0.019248387, 0.0],
            [-0.0039, -0.01698387, 0.0],
            [-0.0011, -0.019348387, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    det = SignedTransportWarpDetector(pos, faces, query_radius=0.005, top_k=top_k, reuse=True)
    for r in (0.005, 0.0053, 0.005):
        _, ee = det.detect(pos, query_radius=r)
        found = any((a == 0 and b == 3) for a, b in ee.tolist())
        assert found == (r > 0.00522)


@pytest.mark.parametrize("top_k", [4, 8])
def test_edge_only_and_body_filters(top_k):
    pos = [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]]
    edges = [[0, 1]]
    for i in range(1, 12):
        base = len(pos)
        z = 0.001 * i
        pos.extend([[0.01, -0.01, z], [0.01, 0.01, z]])
        edges.append([base, base + 1])
    pos = np.array(pos, dtype=np.float32)
    edges = np.array(edges, dtype=np.int32)
    det = SignedTransportWarpDetector(pos, np.empty((0, 3), dtype=np.int32), query_radius=0.015, top_k=top_k, edges=edges)
    vt, ee = det.detect(pos)
    assert len(vt) == 0
    assert len(ee[ee[:, 0] == 0]) == top_k

    # Body filters (self vs external)
    s_pos, s_faces, bodies = _make_stacked([0.001 * i for i in range(1, 9)])
    det_self = SignedTransportWarpDetector(s_pos, s_faces, query_radius=0.015, top_k=top_k, body_ids=bodies, external_only=False)
    det_ext = SignedTransportWarpDetector(s_pos, s_faces, query_radius=0.015, top_k=top_k, body_ids=bodies, external_only=True)
    vt_s, _ = det_self.detect(s_pos)
    vt_e, _ = det_ext.detect(s_pos)
    assert len(vt_s[vt_s[:, 0] == 0]) == 0
    assert len(vt_e[vt_e[:, 0] == 0]) == top_k


@pytest.mark.parametrize("top_k", [4, 8])
def test_warp_cuda_graph_replay(top_k):
    if not wp.is_cuda_available():
        pytest.skip("CUDA required for graph replay")
    pos, faces, _ = _make_stacked([0.001 * i for i in range(1, 11)])
    det = SignedTransportWarpDetector(pos, faces, query_radius=0.015, top_k=top_k, reuse=True, device="cuda")
    pos_dev = wp.array(pos, dtype=wp.vec3, device="cuda")
    # Warmup compile before capture
    det.detect_device(pos_dev)
    wp.synchronize()
    det.reset()

    with wp.ScopedCapture() as cap:
        det.detect_device(pos_dev)
    for step in range(3):
        # Update positions in-place between graph replays to verify live-pose replay.
        shifted = pos.copy()
        if step == 1:
            # Move faces 1..top_k out of radius so faces (top_k+1)..(2*top_k) become nearest.
            shifted[3 : 3 * (top_k + 1), 2] += 1.0
        wp.copy(pos_dev, wp.array(shifted, dtype=wp.vec3, device="cpu"))
        wp.capture_launch(cap.graph)
        wp.synchronize()
        counts = det._counts.numpy()
        n_vt = min(int(counts[0]), det.max_vt_pairs)
        vt_v = det._vt_v.numpy()[:n_vt]
        vt_f = det._vt_f.numpy()[:n_vt]
        v0 = sorted(vt_f[vt_v == 0].tolist())
        if step == 1:
            expected = list(range(top_k + 1, min(11, 2 * top_k + 1)))
            assert v0 == expected
        else:
            assert v0 == list(range(1, top_k + 1))


def test_input_validation():
    pos, faces, _ = _make_stacked([0.001, 0.002])
    with pytest.raises(ValueError, match="body_ids"):
        SignedTransportWarpDetector(pos, faces, query_radius=0.015, external_only=True)
    with pytest.raises(ValueError, match="edges"):
        SignedTransportWarpDetector(pos, faces, query_radius=0.015, edges=np.array([[0, 1]], dtype=np.int32))
    det = SignedTransportWarpDetector(pos, faces, query_radius=0.015)
    with pytest.raises(ValueError, match="Expected positions"):
        det.detect(pos[:-1])
    with pytest.raises(ValueError, match="Expected positions"):
        det.detect(np.vstack([pos, pos[:1]]))
