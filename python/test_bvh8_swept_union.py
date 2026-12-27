"""Exercise the sized Metal C entry point through the public Python detector."""

import sys
import unittest

import numpy as np

from fast_collision import CollisionDetector


@unittest.skipUnless(sys.platform == "darwin", "Metal swept output")
class SweptOutputTest(unittest.TestCase):
    def test_distinct_union_and_explicit_caps(self):
        n = 16
        rest = np.array([(x / 128, y / 128, z / 256)
                         for z in range(2) for y in range(n) for x in range(n)], dtype=np.float32)
        faces = []
        for z in range(2):
            for y in range(n - 1):
                for x in range(n - 1):
                    a = (z * n + y) * n + x
                    faces.extend([(a, a + 1, a + n), (a + n, a + 1, a + n + 1)])
        moved = rest.copy()
        moved[:, 2] += 0.125
        moved[:n*n, 0] += 0.015625
        moved[n*n:, 0] -= 0.015625

        def detector(**kwargs):
            d = CollisionDetector(rest, faces, backend="bvh8", bvh_stride=2, query_radius=0.03125, **kwargs)
            self.addCleanup(d.close)
            return d

        def read(d, pos):
            vt, ee, _ = d.detect(pos)
            return [set(map(tuple, vt)), set(map(tuple, ee))], (len(vt), len(ee))

        # The first detection has no motion history, so it evaluates one pose at K=8.
        reference = detector()
        middle, _ = read(reference, moved + 0.25 * (moved - rest))
        reference.reset()
        end, _ = read(reference, moved + 0.5 * (moved - rest))
        expected = [m | e for m, e in zip(middle, end)]
        self.assertGreater(len(expected[0]), len(rest) * 8)
        for caps in ({}, {"max_vt_pairs": 31, "max_ee_pairs": 53}):
            with self.subTest(caps=caps):
                d = detector(**caps)
                # Initialize motion history with empty warm-start slots so both
                # independently reconstructed poses use the same initial cache.
                vt0, ee0, _ = d.detect(rest, query_radius=1e-6)
                self.assertEqual((len(vt0), len(ee0)), (0, 0))
                # Keep the radius: a wider one would search on this step instead of reusing the pairs.
                d.detect(moved, query_radius=1e-6)
                actual, counts = read(d, moved)
                if caps:
                    self.assertEqual(counts, (31, 53))
                    self.assertTrue(all(a <= e for a, e in zip(actual, expected)))
                else:
                    self.assertEqual(counts, tuple(map(len, expected)))
                    self.assertTrue(actual == expected)


if __name__ == "__main__":
    unittest.main()
