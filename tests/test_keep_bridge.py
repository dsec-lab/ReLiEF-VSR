"""Interface tests using generated arrays and a stand-in for upstream inference."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from relief.baselines.keep_bridge import restore


class KeepBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.checkout = root / "KEEP"
        self.checkout.mkdir()
        (self.checkout / "inference_keep.py").touch()
        self.lr = root / "lr.npy"
        self.out = root / "result.npy"
        self.video = np.zeros((2, 3, 128, 128), dtype=np.float32)
        self.video[0, 0] = 0.303
        self.video[1, 2] = 0.711
        np.save(self.lr, self.video)

    def fake_upstream(self, args, cwd, check):
        self.assertTrue(check)
        self.assertEqual(cwd, self.checkout.resolve())
        self.assertIn("--has_aligned", args)
        self.assertNotIn("--save_video", args)
        frames = Path(args[args.index("--input_path") + 1])
        target = Path(args[args.index("--output_path") + 1]) / frames.name / "restored_faces"
        target.mkdir(parents=True)
        for path in sorted(frames.glob("*.png")):
            with Image.open(path) as frame:
                self.assertEqual(frame.size, (128, 128))
                frame.resize((512, 512)).save(target / path.name)
        return target

    def test_roundtrip_keeps_frame_order_and_original_measurements(self):
        with patch("relief.baselines.keep_bridge.subprocess.run", side_effect=self.fake_upstream):
            restore(self.lr, self.out, self.checkout)
        result = np.load(self.out)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape, (2, 3, 512, 512))
        np.testing.assert_allclose(result[:, :, 0, 0], np.rint(self.video[:, :, 0, 0] * 255) / 255)
        np.testing.assert_array_equal(np.load(self.lr), self.video)
        with self.assertRaises(FileExistsError):
            restore(self.lr, self.out, self.checkout)

    def test_missing_index_is_rejected_with_no_published_output(self):
        def missing_frame(args, cwd, check):
            target = self.fake_upstream(args, cwd, check)
            (target / "00000000.png").unlink()

        with patch("relief.baselines.keep_bridge.subprocess.run", side_effect=missing_frame):
            with self.assertRaisesRegex(ValueError, "indices"):
                restore(self.lr, self.out, self.checkout)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
