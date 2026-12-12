"""Run with python3 -m unittest discover -s bench/volumetric_softbody."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scenes import Volume, det, pinch, shell
from verify import rows, verify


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
    archive = Path(__file__).parent / "results"

    def test_committed_summary_matches_raw_rows(self):
        self.assertEqual(verify("metal", self.archive),
                         json.loads((self.archive/"summary.json").read_text()))

    def test_invalid_emission_is_rejected(self):
        def corrupted(path, name):
            data = rows(path, name)
            if name == "quality.csv":
                data[0]["invalid"] = "1"
            return data
        with patch("verify.rows", side_effect=corrupted), self.assertRaisesRegex(ValueError, "invalid emission"):
            verify("metal", self.archive)

    def test_missing_fixture_fails_before_scoring(self):
        with patch("verify.rows", return_value=[]), self.assertRaisesRegex(ValueError, "geometry"):
            verify("metal", None)

if __name__ == "__main__":
    unittest.main()
