"""Deterministic tests for metal_fourth.HostFourth. NumPy only: no GPU, Warp or detector build.

The scenes and expected answers are those of check_fourth.py, which tests the CUDA helper.
"""

import numpy as np

from metal_fourth import HostFourth, row_order


def fourth_scene():
    # Six owners, four nearby faces, two exterior faces and one long one-ring neighbor.
    tri = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype=np.float32) * 0.001
    rest = np.zeros((27, 3), dtype=np.float32)
    faces = np.arange(6, 27, dtype=np.int32).reshape(-1, 3)
    for k, f in enumerate(faces):
        rest[f] = tri
        rest[f, 2] = 0.001 * (k + 1) if k < 4 else 0.012
    edges = [(i, i + 1) for i in range(17)] + [(18, 19), (19, 20), (21, 22), (22, 23),
                                                (3, 24), (24, 25), (25, 26)]
    return rest, faces, np.asarray(edges, dtype=np.int32)


def check_fourth():
    rest, faces, edges = fourth_scene()
    rows = [[0], [2, 1], [0, 2, 3, 1], [0, 1, 2, 3], [1, 2, 3], [0, 4, 1, 2]]
    owners = np.repeat(np.arange(len(rows)), [len(x) for x in rows]).astype(np.int32)
    initial = np.concatenate(rows).astype(np.int32)
    method = HostFourth(rest, faces, edges, 0.0075)
    # Slot indices 6 and 10 are the two unaligned full, rest-close rows.
    # Owner 3 alone has a one-ring edge to face 6, with the 2.4 mm crease exception.
    tests = [
        ((0.004, 0.004, 0.009), (4, 4)),  # lower id wins a tie
        ((0.006, 0.003, 0.009), (5, 5)),
        ((0.006, 0.005, 0.003), (6, 5)),
        ((0.006, 0.005, 0.002), (6, 6)),
        ((0.0075, 0.009, 0.012), (1, 3)),  # strict radius
        ((0.012, 0.012, 0.012), (1, 3)),
        ((0.002, 0.003, 0.012), (4, 4)),
    ]
    for heights, answer in tests:
        pos = rest.copy()
        pos[faces[4:], 2] = np.array(heights, dtype=np.float32)[:, None]
        expected = initial.copy()
        expected[[6, 10]] = answer
        for exhaustive in (False, True):
            ids = initial.copy()
            method.apply(pos, owners, ids, exhaustive)
            np.testing.assert_array_equal(ids, expected, err_msg=f"{heights} exhaustive={exhaustive}")
    # No entries, nothing to edit.
    ids = np.empty(0, dtype=np.int32)
    assert method.apply(pos, ids, ids) == 0


def check_interleaved():
    """Rows need not be contiguous: the last entry of each full row in output order is replaced."""
    rest, faces, edges = fourth_scene()
    owners = np.array([2, 3, 2, 3, 2, 3, 2, 3], dtype=np.int32)
    initial = np.array([0, 0, 2, 1, 3, 2, 1, 3], dtype=np.int32)
    pos = rest.copy()
    pos[faces[4:], 2] = np.array((0.006, 0.005, 0.003), dtype=np.float32)[:, None]
    ids = initial.copy()
    assert HostFourth(rest, faces, edges, 0.0075).apply(pos, owners, ids) == 2
    expected = initial.copy()
    expected[[6, 7]] = (6, 5)
    np.testing.assert_array_equal(ids, expected)
    layout = row_order(pos, owners, initial, faces)
    assert not layout["contiguous"] and layout["full_rows"] == 2


def check_boundary():
    rest, faces, edges = fourth_scene()
    # A fan makes owners 0–4 boundary vertices and owner 5 an interior vertex.
    fan = np.array([[5, i, (i + 1) % 5] for i in range(5)], dtype=np.int32)
    faces = np.vstack((faces, fan))
    angle = np.arange(5) * (2 * np.pi / 5)
    rest[:5, :2] = 1e-4 * np.column_stack((np.cos(angle), np.sin(angle)))
    rows = [[0, 4], [4, 0, 1, 2], [0, 4, 1, 2], [4, 5, 0, 1], [0, 1, 2, 4], [4, 0, 1, 2]]
    owners = np.repeat(np.arange(6), [len(row) for row in rows]).astype(np.int32)
    initial = np.concatenate(rows).astype(np.int32)
    method = HostFourth(rest, faces, edges, 0.0075, boundary=True)
    for delta in (0.002, 0.0, 5e-9, 20e-9):
        pos = rest.copy()
        pos[faces[4], 2] = 0.005
        pos[faces[5], 2] = 0.005 - delta
        expected = initial.copy()
        if delta > 1e-8:
            # Partial, multiple-exterior and interior rows keep all their entries.
            expected[[2, 7, 17]] = 5
        for exhaustive in (False, True):
            ids = initial.copy()
            method.apply(pos, owners, ids, exhaustive)
            np.testing.assert_array_equal(ids, expected, err_msg=f"delta={delta} exhaustive={exhaustive}")


def check_random():
    """The pruned search matches the all-faces scan on random two-sheet poses."""
    rng = np.random.default_rng(160)
    m = 8
    x, y = np.meshgrid(np.arange(m), np.arange(m))
    grid = np.column_stack((x.ravel(), y.ravel(), np.zeros(m * m))) * 0.0026
    quads = [(i * m + j, i * m + j + 1, (i + 1) * m + j, (i + 1) * m + j + 1) for i in range(m - 1) for j in range(m - 1)]
    sheet = np.array([t for a, b, c, d in quads for t in ((a, b, d), (a, d, c))], dtype=np.int64)
    rest = np.vstack((grid, grid + (0.0009, 0.0007, 0.012))).astype(np.float32)
    faces = np.vstack((sheet, sheet + m * m))
    edges = np.unique(np.sort(np.vstack([faces[:, p] for p in ([0, 1], [1, 2], [2, 0])]), axis=1), axis=0)
    for boundary in (False, True):
        method = HostFourth(rest, faces, edges, 0.0075, boundary=boundary)
        for _ in range(20):
            pos = rest.copy()
            pos[m * m:, 2] -= rng.uniform(0.006, 0.0125)
            pos += rng.normal(scale=4e-4, size=pos.shape).astype(np.float32)
            owners, ids = [], []
            for u in range(len(pos)):
                d = np.linalg.norm(pos[faces].mean(axis=1) - pos[u], axis=1)
                near = [t for t in np.argsort(d)[:8] if u not in faces[t]][:int(rng.integers(1, 5))]
                owners += [u] * len(near)
                ids += near
            order = rng.permutation(len(owners))
            owners, ids = np.asarray(owners)[order], np.asarray(ids)[order]
            fast, full = ids.copy(), ids.copy()
            method.apply(pos, owners, fast)
            method.apply(pos, owners, full, exhaustive=True)
            np.testing.assert_array_equal(fast, full)


if __name__ == "__main__":
    check_fourth()
    check_interleaved()
    check_boundary()
    check_random()
    print("Passed host fourth-slot and boundary checks")
