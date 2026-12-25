import itertools

import numpy as np
import pytest
import warp as wp

from split_collision_warp import SearchConfig, WarpSplitCollisionDetector
from test_warp_widths import layers


@pytest.mark.parametrize("a,b,ka,kb", list(itertools.product(("hash", "meshlet"), ("hash", "meshlet"), (4, 8), (4, 8))))
def test_body_budgets(a, b, ka, kb):
    p, f = layers(24)
    labels = np.repeat(np.arange(24) % 2, 3)
    d = WarpSplitCollisionDetector(p, f, labels, self_contact=SearchConfig(a, ka),
                                   external_contact=SearchConfig(b, kb, 1))
    assert d.self_contacts.faces is d.external_contacts.faces
    d.encode(d.positions)
    wp.synchronize()
    d.reset()
    with wp.ScopedCapture() as capture:
        d.encode(d.positions)
    peak = np.zeros(2, int)
    edges = labels[d.edges[:, 0]]
    for _ in range(16):
        wp.capture_launch(capture.graph)
        results = d.pairs()
        for i, (src, dst) in enumerate(((labels, labels[f[:, 0]]), (edges, edges))):
            total = np.zeros(len(src), int)
            for cross, k in enumerate((ka, kb)):
                pairs = results[cross][i]
                x, y = pairs.T
                assert np.all((src[x] != dst[y]) == cross)
                assert len(np.unique(pairs, axis=0)) == len(pairs)
                counts = np.bincount(x, minlength=len(src))
                assert counts.max() <= k
                total += counts
            peak[i] = max(peak[i], total.max())
    np.testing.assert_array_equal(peak, [ka + kb, ka + kb])
    p[labels == 1, 2] += 1
    d.positions.assign(p)
    wp.capture_launch(capture.graph)
    assert not any(map(len, d.pairs()[1]))


def test_disabled_and_validation():
    p, f = layers()
    labels = np.repeat(np.arange(12), 3)
    spec = SearchConfig("meshlet")
    with pytest.raises(ValueError, match="triangle"):
        WarpSplitCollisionDetector(p, f, np.arange(len(p)), self_contact=spec)
    d = WarpSplitCollisionDetector(p, f, labels, external_contact=spec)
    a, b = d.detect(p)
    assert a is None and all(map(len, b))
    d = WarpSplitCollisionDetector(p, f, labels, self_contact=spec)
    a, b = d.detect(p)
    assert not any(map(len, a)) and b is None


def test_split_meshlet_high_recall_graph_replay():
    # Dual high-recall Meshlet searches (different K, stride, and query radius)
    # replayed in parallel under a captured CUDA Graph across resets.
    r = 0.0075
    # Body 0: 4-vertex folding hinge + 2 parallel triangles; body 1: 2 nearby triangles.
    hinge_p = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.0027]], dtype=np.float32)
    hinge_f = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int32)
    stack_p, stack_f = layers(4)
    stack_p[:, 0] += 0.05
    stack_p[:3, 2] = -0.45 * r
    stack_p[3:6, 2] = 0.45 * r
    stack_p[6:9, 2] = -0.30 * r
    stack_p[9:12, 2] = 0.30 * r
    rest = np.vstack((hinge_p, stack_p))
    faces = np.vstack((hinge_f, stack_f + len(hinge_p)))
    # Hinge (4 verts) + first two stack triangles (6 verts) = body 0; last two stack triangles = body 1.
    labels = np.array([0] * 10 + [1] * 6, dtype=np.int32)

    poses = []
    for step in range(5):
        p = rest.copy()
        if step >= 1:
            p[3, 2] = 0.0001  # fold hinge on body 0 (0.347r < 0.45r -> pure reuse on step 1)
        if step == 2:
            # Separate sheets: per-vertex <= 0.36r (< 0.45r EE CFL), relative 0.72r (> 0.54r ext budget).
            p[4:7, 2] = -0.66 * r
            p[7:10, 2] = 0.66 * r
            p[10:13, 2] = -0.66 * r
            p[13:16, 2] = 0.66 * r
        elif step == 3:
            # Reverse sheets back into contact.
            p[4:7, 2] = -0.45 * r
            p[7:10, 2] = 0.45 * r
            p[10:13, 2] = -0.30 * r
            p[13:16, 2] = 0.30 * r
        elif step == 4:
            # Step 4 hits external stride=4 (full EE discovery) while self stays on stride=6.
            p[4:7, 2] = -0.24 * r
            p[7:10, 2] = 0.24 * r
            p[10:13, 2] = -0.15 * r
            p[13:16, 2] = 0.15 * r
        poses.append(p)

    self_cfg = SearchConfig("meshlet", k=4, stride=6, query_radius=r, meshlet_high_recall=True)
    ext_cfg = SearchConfig("meshlet", k=8, stride=4, query_radius=r * 1.2, meshlet_high_recall=True)
    d = WarpSplitCollisionDetector(rest, faces, labels, self_contact=self_cfg, external_contact=ext_cfg, parallel=True)
    eager = WarpSplitCollisionDetector(rest, faces, labels, self_contact=self_cfg, external_contact=ext_cfg, parallel=False)

    frame = wp.array(poses[0], dtype=wp.vec3, device=d.device)
    d.encode(frame)
    wp.synchronize()
    d.reset()
    with wp.ScopedCapture() as capture:
        d.encode(frame)

    def _sort(arr):
        if len(arr) == 0:
            return np.empty((0, 2), dtype=np.int32)
        return arr[np.lexsort((arr[:, 1], arr[:, 0]))]

    edges = labels[d.edges[:, 0]]
    for _ in range(2):
        d.reset()
        eager.reset()
        for step, p in enumerate(poses):
            exp = eager.detect(p)
            frame.assign(p)
            wp.capture_launch(capture.graph)
            got = d.pairs()
            for cross, k_lim in enumerate((4, 8)):
                for i, (src, dst) in enumerate(((labels, labels[faces[:, 0]]), (edges, edges))):
                    g_pairs = _sort(got[cross][i])
                    e_pairs = _sort(exp[cross][i])
                    np.testing.assert_array_equal(g_pairs, e_pairs)
                    if len(g_pairs):
                        x, y = g_pairs.T
                        assert np.all((src[x] != dst[y]) == cross)
                        assert np.bincount(x, minlength=len(src)).max() <= k_lim
            if step == 1:
                assert d.self_contacts.state.numpy()[2] == 0 and d.self_contacts.state.numpy()[3] == 0
                assert d.external_contacts.state.numpy()[2] == 0 and d.external_contacts.state.numpy()[3] == 0
            if step == 4:
                assert d.self_contacts.state.numpy()[2] == 0
                assert d.external_contacts.state.numpy()[2] == 1
            if step >= 1:
                # Folded hinge on body 0 must appear in self-contact VT and never in external VT.
                self_vt = set(map(tuple, got[0][0].tolist()))
                ext_vt = set(map(tuple, got[1][0].tolist()))
                assert (0, 1) in self_vt and (3, 0) in self_vt
                assert (0, 1) not in ext_vt and (3, 0) not in ext_vt
