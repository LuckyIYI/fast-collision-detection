"""Negative controls for the published comparison. No GPU required."""

import unittest

import summarize as study


class TestSummary(unittest.TestCase):
    def rows(self, name):
        return list(study.read(study.HERE / "results", name))

    def test_missing_replay(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            study.pinch(self.rows("grasp")[:-1])

    def test_duplicate_repeat(self):
        data = self.rows("time")
        data[-1] = data[0]
        with self.assertRaisesRegex(ValueError, "repeated"):
            study.timings(data)

    def test_changed_target(self):
        data = self.rows("score")
        data[0]["self_total"] = str(int(data[0]["self_total"]) + 1)
        with self.assertRaisesRegex(ValueError, "Target changed"):
            study.coverage(data)

    def test_same_body_in_external_control(self):
        data = self.rows("score")
        entry = next(
            r
            for r in data
            if r["mode"] == "cross4" and int(r["self_total"]) and int(r["emitted"])
        )
        entry["self_hit"] = "1"
        with self.assertRaisesRegex(ValueError, "cross4"):
            study.coverage(data)

    def test_committed_report(self):
        import contextlib
        import io

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            study.summary(study.HERE / "results")
        self.assertEqual(output.getvalue(), (study.HERE / "summary.md").read_text())


if __name__ == "__main__":
    unittest.main()
