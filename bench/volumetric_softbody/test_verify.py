"""Run with python3 -m unittest discover -s bench/volumetric_softbody."""
import unittest
from unittest.mock import patch

from scenes import Volume, det, pinch, shell
from verify import verify


class GeometryTests(unittest.TestCase):
    def test_interior_vertex_is_not_a_surface_query(self):
        v = Volume()
        v.grid(0, ([0,1,2],)*3)
        s = v.extract("cube", lambda x,y,z,b,l: (x,y,z), lambda *args: 0)
        self.assertEqual((s["volumeVertices"],len(s["body"]),s["tetCount"]), (27,26,48))
        self.assertEqual(len(s["faces"])//3, 48)
        self.assertEqual(sum(det(*(v.vertices[i][0] for i in tet)) for tet in v.tets)/6, 8)
        self.assertEqual(s["frames"][0], s["frames"][12])

    def test_opposing_labels_and_load_cycle(self):
        for s, labels in [(pinch(), {1,2,3}), (shell(0.2), {4,5,6})]:
            self.assertTrue(labels.issubset(s["patch"]))
            self.assertNotEqual(s["frames"][0], s["frames"][12])
            for a,b in zip(s["frames"][0],s["frames"][-1]):
                self.assertAlmostEqual(a,b)


class ArchiveTests(unittest.TestCase):
    def test_missing_fixture_fails_before_scoring(self):
        with patch("verify.rows", return_value=[]), self.assertRaisesRegex(ValueError, "geometry"):
            verify("metal", None)

if __name__ == "__main__":
    unittest.main()
