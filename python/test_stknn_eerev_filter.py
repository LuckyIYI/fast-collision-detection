"""Run after building the Metal or CUDA library: python3 python/test_stknn_eerev_filter.py."""

import unittest

import numpy as np

from fast_collision import CollisionDetector


class StKnnEeRevFilterTest(unittest.TestCase):
    def test_distant_face_edges_do_not_stomp_crossing_reverse_hint(self):
        # F0 is a triangle whose edge fe = (0, 1) runs along y = 0, x in [-0.04, 0.04].
        # Its centroid (+0.0033, +0.00467, 0) is the sole face in hash cell (0, 0, 0).
        # F1 crosses fe = (0, 1) at x = +0.008, z = 0.002:
        #   - v4 = (0.008, 0.005, 0.002) queries cell (0, 0, 0) and finds F0 via VT hash,
        #     so e_true = (3, 4) > fe discovers fe via Step 3 and scatters e_true -> eeRevOut[fe].
        #   - F1's centroid (+0.009, +0.0037, 0.002) hashes to cell (1, 0, 0), whereas fe's
        #     midpoint (0, 0, 0) hashes to (0, 0, 0), and fe's endpoints are >= 32 mm away.
        #     Thus eeRevOut[fe] is the unique discovery path for canonical owner fe.
        # 250 tiny junk triangles hover at z = 0.0001 strictly inside F0's interior at
        # y in [0.0085, 0.0103] (cell cy = 1, zero hash contention with F0, and >= 8.5 mm > qR
        # away from fe):
        #   - Every junk vertex sees F0 at 0.1 mm (closer than any neighboring junk triangle >= 0.3 mm).
        #   - Without reverse-hint filtering, all 750 junk edges scatter into eeRevOut[fe] and
        #     overwrite e_true before frame 1.
        positions = [
            (-0.04, 0.0, 0.0), (0.04, 0.0, 0.0), (0.01, 0.014, 0.0),
            (0.008, -0.001, 0.002), (0.008, 0.005, 0.002), (0.011, 0.005, 0.002),
        ]
        faces = [(0, 1, 2), (3, 4, 5)]
        for gy in range(5):
            for gx in range(50):
                base = len(positions)
                x = -0.001 + gx * 0.00035
                y = 0.0085 + gy * 0.00042
                z = 0.0001
                positions.extend([(x, y, z), (x + 0.00008, y, z), (x, y + 0.00008, z)])
                faces.append((base, base + 1, base + 2))

        positions = np.asarray(positions, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.uint32)

        detector = CollisionDetector(
            positions, faces, backend="st-knn", query_radius=0.0075, hash_stride=1
        )
        try:
            edge_ids = {tuple(sorted(edge)): i for i, edge in enumerate(detector.edges.tolist())}
            fe = edge_ids[(0, 1)]
            e_true = edge_ids[(3, 4)]
            self.assertLess(fe, e_true)
            expected = (fe, e_true)

            # Frame 0 populates vtCandOut and scatters eeRevOut[fe]; frame 1 consumes eeRevIn[fe].
            detector.detect(positions)
            _, ee1, _ = detector.detect(positions)
            ee_set = {(int(a), int(b)) for a, b in ee1.tolist()}
            self.assertIn(expected, ee_set)
        finally:
            detector.close()


if __name__ == "__main__":
    unittest.main()
