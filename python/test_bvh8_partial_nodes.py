"""Check contacts in scenes with full and partially filled BVH8 levels."""

import unittest

import numpy as np

from fast_collision import CollisionDetector


class Bvh8PartialNodeTest(unittest.TestCase):
    def test_contacts_across_node_boundaries(self):
        # Each isolated pair of parallel triangles has six vertex-face contacts.
        # The odd triangle at the end of a scene has no partner.
        for count in (7, 8, 9, 63, 64, 65):
            with self.subTest(triangles=count):
                positions = []
                expected = set()
                for face in range(count):
                    x = 3.0 * (face // 2)
                    z = 0.01 * (face % 2)
                    positions.extend([(x, 0, z), (x + 1, 0, z), (x, 1, z)])
                    partner = face ^ 1
                    if partner < count:
                        expected.update((3 * face + vertex, partner) for vertex in range(3))
                positions = np.asarray(positions, dtype=np.float32)
                faces = np.arange(3 * count, dtype=np.uint32).reshape(-1, 3)
                detector = CollisionDetector(positions, faces, backend="bvh8", query_radius=0.02)
                try:
                    vt, ee, _ = detector.detect(positions)
                    self.assertEqual(set(map(tuple, vt.tolist())), expected)
                    # Parallel copies have one partner for each edge of the other triangle.
                    self.assertEqual(len(ee), 9 * (count // 2))
                    self.assertTrue(np.all(ee[:, 0] < ee[:, 1]))
                finally:
                    detector.close()


if __name__ == "__main__":
    unittest.main()
