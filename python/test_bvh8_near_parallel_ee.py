"""Run after building the Metal or CUDA library: python3 python/test_bvh8_near_parallel_ee.py."""

import math
import unittest

import numpy as np

from fast_collision import CollisionDetector


class Bvh8NearParallelEeTest(unittest.TestCase):
    def _assert_skew_crossing_detected(self, p1, q1, p2, q2, w_dir, query_radius):
        # Build two disconnected triangles whose target edges are (0, 1) and (3, 4),
        # with the third vertices placed well outside query_radius.
        p1 = np.asarray(p1, dtype=np.float64)
        q1 = np.asarray(q1, dtype=np.float64)
        p2 = np.asarray(p2, dtype=np.float64)
        q2 = np.asarray(q2, dtype=np.float64)
        w = np.asarray(w_dir, dtype=np.float64)
        v2 = 0.5 * (p1 + q1) - 5.0 * w
        v5 = 0.5 * (p2 + q2) + 5.0 * w
        positions = np.asarray([p1, q1, v2, p2, q2, v5], dtype=np.float32)
        faces = np.array([(0, 1, 2), (3, 4, 5)], dtype=np.uint32)

        detector = CollisionDetector(positions, faces, backend="bvh8", query_radius=query_radius)
        try:
            _, ee, _ = detector.detect(positions)
            edge_ids = {tuple(sorted(edge)): i for i, edge in enumerate(detector.edges.tolist())}
            e0 = edge_ids[(0, 1)]
            e1 = edge_ids[(3, 4)]
            expected = (min(e0, e1), max(e0, e1))
            ee_set = {(int(a), int(b)) for a, b in ee.tolist()}
            self.assertIn(expected, ee_set)
        finally:
            detector.close()

    def test_axis_aligned_near_parallel_skew_crossing(self):
        # Two 10 m edges crossing at their midpoints at 0.01 deg with 1.0 mm vertical gap.
        # Under fma(a, e, -(b * b)), denom cancels to 0 so s falls back to 0 and the
        # reported endpoint distance (~1.327 mm) misses query_radius = 1.1 mm.
        rad = math.radians(0.01)
        hx = 5.0 * math.cos(rad)
        hy = 5.0 * math.sin(rad)
        self._assert_skew_crossing_detected(
            (-5.0, 0.0, 0.0), (5.0, 0.0, 0.0),
            (-hx, -hy, 0.001), (hx, hy, 0.001),
            (0.0, 0.0, 1.0),
            query_radius=0.0011,
        )

    def test_tilted_3d_near_parallel_skew_crossing(self):
        # Arbitrary 3D orthonormal frame, crossing at s = 0.37, t = 0.63 (tests both
        # denominator dot(n, n) and numerator dot(n, cross(d2, r)) cancellation).
        u = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
        v = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0)
        w = np.cross(u, v)
        rad = math.radians(0.01)
        d1 = 10.0 * u
        d2 = 10.0 * (math.cos(rad) * u + math.sin(rad) * v)
        p1 = -0.37 * d1
        q1 = 0.63 * d1
        p2 = 0.001 * w - 0.63 * d2
        q2 = 0.001 * w + 0.37 * d2
        self._assert_skew_crossing_detected(p1, q1, p2, q2, w, query_radius=0.0011)


if __name__ == "__main__":
    unittest.main()
