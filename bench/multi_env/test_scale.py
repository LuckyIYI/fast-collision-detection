"""Parser invariants. No GPU needed."""

import gzip
import itertools
import tempfile
import unittest
from pathlib import Path

from analyze_scale import parse_run, timeline


class Validation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.p = Path(folder.name) / "sample.csv"
        self.data = (
            "".join(f"T,{r},{t},1,1,2,3,4,102\n" for r, t in itertools.product(range(1, 7), range(6, 30)))
            + "M,1,100,200,300,400\n"
        )
        self.data += "".join(
            f"Q,{w},{t},{(w + 3) % 8},30,45,30,30,41,46,10,10,20,20\n"
            for w, t in itertools.product((0, 5, 7), (6, 17, 29))
        )

    def parse(self, s):
        self.p.write_text(s)
        return parse_run(self.p, 8, 1, True)

    def test_complete(self):
        r, q, m = self.parse(self.data)
        self.assertEqual((len(r), len(q)), (6, 9))
        self.assertEqual(r[0]["event_wps"], 4000000.0)

    def test_control_modes(self):
        self.p.write_text(self.data.replace("M,1,", "M,0,"))
        for mode in (0, 2, 3):
            rolls, _, _ = parse_run(self.p, 8, mode, True)
            self.assertEqual(rolls[0]["scheduled_us_per_world"], 3 / 8)
            self.assertEqual(rolls[0]["other_us_per_world"], 3 / 8)

    def test_impossible_q(self):
        with self.assertRaises(ValueError):
            self.parse(self.data.replace("41,46", "47,46"))

    def test_bad_cycle(self):
        with self.assertRaises(ValueError):
            self.parse(self.data.replace("4,102", "4,90"))

    def test_alien_graph(self):
        self.p.write_text(self.data)
        with self.assertRaises(ValueError):
            parse_run(self.p, 8, 2, True)

    def test_dup_sample(self):
        with self.assertRaises(ValueError):
            self.parse(self.data.replace("Q,5,6,0", "Q,0,6,3"))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            self.parse(self.data.replace("T,6,29,", "T,5,29,"))

    def test_missing(self):
        with self.assertRaises(ValueError):
            self.parse(self.data.split("\n", 1)[1])

    def test_nan(self):
        with self.assertRaises(ValueError):
            self.parse(self.data.replace(",3,4,102", ",nan,4,102"))

    def test_wrong_phase(self):
        with self.assertRaises(ValueError):
            self.parse(self.data.replace("Q,5,6,0", "Q,5,6,1"))

    def test_wrong_world(self):
        with self.assertRaises(ValueError):
            self.parse(self.data.replace("Q,5,", "Q,7,"))

    def test_zero_build(self):
        with self.assertRaises(ValueError):
            self.parse(self.data.replace("M,1,", "M,0,"))

    def trace(self, s):
        with gzip.open(self.p, "wt") as f:
            f.write(s)
        return list(timeline(self.p, 1))

    def windows(self):
        s = ""
        for t in range(10, 16):
            s += f"W,{t},1,200,0\n"
            for a, b, k in [(10, 30, "pack"), (20, 60, "vt"), (70, 90, "ee"), (65, 80, "long")]:
                s += f"K,{t},{a},{b},0,16,128,{k}\n"
            if t % 2:
                s += f"K,{t},30,40,1,32,128,cfl\n"
        return s

    def test_overlap(self):
        self.assertAlmostEqual(self.trace(self.windows())[0]["gap_pct"], 6.25)

    def test_dropped(self):
        with self.assertRaises(ValueError):
            self.trace(self.windows().replace("200,0", "200,1"))

    def test_truncated(self):
        with self.assertRaises(ValueError):
            self.trace(self.windows().split("W,15")[0])

    def test_outside(self):
        with self.assertRaises(ValueError):
            self.trace(self.windows().replace(",70,90,", ",70,222,"))

    def test_wrong_kernel(self):
        with self.assertRaises(ValueError):
            self.trace(self.windows().replace(",long", ",ee"))


if __name__ == "__main__":
    unittest.main()
