"""Controlled fixtures test metric arithmetic and pairing, not model performance."""
import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from relief.evaluation.compare import compare, measure, read_manifest, summarize


class ComparisonTests(unittest.TestCase):
    def test_signed_contrasts_and_mask(self):
        ref = np.zeros((2, 3, 4, 8), dtype=np.float32)
        restored = ref.copy()
        ref[:, :, :, :2] = 1
        restored[:, :, :, 2:6] = 1
        mask = np.zeros((2, 1, 2), dtype=bool)
        mask[0, 0, 0] = True
        result = measure(ref, restored, mask)
        self.assertAlmostEqual(result["mse_rgb"], 0.75)
        # Signed contrast reverses from +1 to -1, vertical contrast is unchanged.
        self.assertAlmostEqual(result["brow_error"], 1.0)
        self.assertEqual(result["brow_frames"], 1)
        self.assertTrue(math.isinf(measure(ref, ref, None)["psnr_rgb_db"]))

    def test_subject_weight(self):
        rows = [dict(subject=s, method="m", mse_rgb=v, brow_error=v)
                for s, v in [("s1", 0.0), ("s1", 0.0), ("s2", 1.0)]]
        _, summary = summarize(rows)
        self.assertAlmostEqual(summary[0]["mse_rgb"], 0.5)
        self.assertAlmostEqual(summary[0]["psnr_of_mean_mse_db"], -10 * math.log10(0.5))

    def test_manifest_pair_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "pairs.csv"
            header = "subject,clip,method,hr,output,brow\n"
            complete = "1,c,a,hr,a,m\n1,c,b,hr,b,m\n"
            for malformed, explanation in [
                (complete + "2,c,a,hr,a,m\n", "missing paired methods"),
                (complete + "1,c,a,hr,a,m\n", "duplicate method"),
                (complete.replace(",b,m", ",b,n"), "same HR and brow")]:
                manifest.write_text(header + malformed)
                with self.assertRaisesRegex(ValueError, explanation):
                    read_manifest(manifest)

    def test_paired_csv_and_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            hr = np.zeros((2, 3, 4, 4), dtype=np.float32)
            np.save(directory / "ref.npy", hr)
            np.save(directory / "out.npy", np.ones_like(hr))
            np.save(directory / "mask.npy", np.ones((2, 1, 1), dtype=bool))
            manifest = directory / "manifest.csv"
            manifest.write_text("subject,clip,method,hr,output,brow\n"
                                "p1,c,perfect,ref.npy,ref.npy,mask.npy\n"
                                "p1,c,flat,ref.npy,out.npy,mask.npy\n")
            report = directory / "report"
            compare(manifest, report, ("p1", "c", "0,1"))
            with (report / "summary.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(float(rows[1]["mse_rgb"]), 1.0)
            self.assertEqual(float(rows[1]["brow_error"]), 0.0)
            self.assertTrue((report / "frames.pdf").read_bytes().startswith(b"%PDF"))
            self.assertTrue((report / "paired.pdf").read_bytes().startswith(b"%PDF"))
            with self.assertRaisesRegex(ValueError, "outside clip"):
                compare(manifest, directory / "failed", ("p1", "c", "9"))
            self.assertFalse((directory / "failed").exists())


if __name__ == "__main__":
    unittest.main()
