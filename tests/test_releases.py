import csv
import tempfile
import unittest
from pathlib import Path

from relief.evaluation.score_releases import counts, match_events, rates, read_annotations, score


class ReleaseTests(unittest.TestCase):
    def test_order_cardinality_then_error(self):
        self.assertEqual(match_events([3, 4], [1, 3], 2), (2, 3))
        self.assertEqual(match_events([2, 4], [4], 3), (1, 0))
        self.assertEqual(match_events([1, 4], [6], 1), (0, 0))

    def test_misses_and_spurious(self):
        row = counts(("ok", [3, 10]), ("ok", [4, 7]), 1)
        self.assertEqual((row["matched"], row["missed"], row["spurious"]), (1, 1, 1))
        self.assertEqual(rates(row)["penalized_ms_per_reference_release"], 400)
        row = counts(("ok", [2, 6]), ("unreadable", []), 1)
        self.assertEqual(row["missed"], 2)
        self.assertEqual(rates(row)["penalized_ms_per_reference_release"], 750)
        self.assertIsNone(rates(row)["spurious_per_readable_window"])
        self.assertEqual(counts(("boundary", []), ("ok", [1]), 1)["evaluable_windows"], 0)
        self.assertEqual(counts(("ok", []), ("ok", [1]), 1)["spurious"], 1)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as dirname:
            root = Path(dirname)
            source = root / "events.csv"
            header = "subject,clip,rater,method,status,onsets\n"
            data = ("a,x,1,HR,ok,1 8\na,x,1,R,ok,1 8\n"
                    "a,y,1,HR,boundary,\na,y,1,R,ok,1\n"
                    "b,x,1,HR,ok,1\nb,x,1,R,unreadable,\n"
                    "c,x,1,HR,ok,\nc,x,1,R,ok,3\n")
            source.write_text(header + data)
            score(source, root / "scores", "HR", 1)
            with (root / "scores" / "summary.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(float(row["penalized_ms_per_reference_release"]), 375)
            self.assertEqual(int(row["penalized_ms_per_reference_release_subjects"]), 2)
            self.assertEqual(int(row["reference_boundary"]), 1)
            self.assertEqual(int(row["output_unreadable"]), 1)
            self.assertEqual(int(row["spurious"]), 1)
            source.write_text(header + data + "a,z,1,HR,ok,1\n")
            with self.assertRaisesRegex(ValueError, "unpaired"):
                read_annotations(source, "HR")
            for invalid in ["16", "9 1", "1 1"]:
                source.write_text(header + f"a,x,1,HR,ok,{invalid}\na,x,1,R,ok,2\n")
                with self.assertRaisesRegex(ValueError, "invalid onset"):
                    read_annotations(source, "HR")


if __name__ == "__main__":
    unittest.main()
