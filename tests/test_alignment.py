"""Controlled geometry and decoded-index checks without face-alignment weights."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from relief.data.align_window import TEMPLATE, align, coarse_rgb, read_window


def landmark_template():
    points = np.tile(TEMPLATE[2], (68, 1))
    points[36:42] = TEMPLATE[0]
    points[42:48] = TEMPLATE[1]
    points[30], points[48], points[54] = TEMPLATE[2:]
    return points


@unittest.skipUnless(find_spec("cv2"), "OpenCV is optional for video alignment")
class AlignmentTests(unittest.TestCase):
    def test_coarse_only_track_and_half_pixel_mapping(self):
        source = np.zeros((544, 544, 3), np.uint8)
        source[16:30, 16:30, 0] = 159
        offset = np.array([16., 16.])
        ref = landmark_template()
        calls = []

        def detect(image):
            calls.append(image.shape[:2])
            if image.shape[:2] == (136, 136):
                np.testing.assert_array_equal(image, coarse_rgb(source))
                return [(ref + offset - 1.5) / 4]
            self.assertEqual(image.shape[:2], (128, 128))
            np.testing.assert_array_equal(image, coarse_rgb(source[16:528, 16:528]))
            return [(ref - 1.5) / 4 + .25]

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "aligned"
            align([source]*16, range(41, 57), detect, out, {})
            meta = json.loads((out / "alignment.json").read_text())
            np.testing.assert_allclose(meta["source_to_crop"], [[1, 0, -16], [0, 1, -16]], atol=1e-8)
            self.assertEqual(meta["frame_ids"], list(range(41, 57)))
            with Image.open(out / "frames" / "00000041.png") as image:
                np.testing.assert_array_equal(image, source[16:528, 16:528])
            np.testing.assert_allclose(np.load(out / "track_landmarks_lr.npy")[0], (ref-1.5)/4)
            np.testing.assert_allclose(np.load(out / "landmarks_lr.npy")[0], (ref-1.5)/4+.25)
            self.assertEqual(calls, [(136, 136)]*16 + [(128, 128)]*16)

    def test_ambiguous_and_border_windows_are_excluded(self):
        frame = np.zeros((512, 512, 3), np.uint8)
        points = (landmark_template() - 10 - 1.5) / 4
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "output"
            for detections, reason in [([points, points], "one face"), ([points], "beyond the source")]:
                with self.assertRaisesRegex(ValueError, reason):
                    align([frame]*16, range(16), lambda _: detections, out, {})
                self.assertFalse(out.exists())

    def test_missing_final_track_keeps_aligned_video_for_uniform_control(self):
        source = np.zeros((544, 544, 3), np.uint8)
        points = (landmark_template() + 16 - 1.5) / 4
        crop_detections = iter([[points]]*5 + [None] + [[points]]*10)

        def detect(image):
            return [points] if image.shape[0] == 136 else next(crop_detections)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "aligned"
            align([source]*16, range(41, 57), detect, out, {})
            meta = json.loads((out / "alignment.json").read_text())
            self.assertFalse(meta["mask_track_complete"])
            self.assertEqual([x["frame_id"] for x in meta["mask_failures"]], [46])
            self.assertFalse((out / "landmarks_lr.npy").exists())
            self.assertTrue((out / "track_landmarks_lr.npy").is_file())
            self.assertEqual(len(list((out / "frames").glob("*.png"))), 16)

    def test_video_zero_maps_to_annotation_id(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20., (32, 32))
            if not writer.isOpened():
                self.skipTest("OpenCV build cannot encode Motion JPEG")
            try:
                for value in range(20):
                    writer.write(np.full((32, 32, 3), 5*value, np.uint8))
            finally:
                writer.release()
            frames, fps = read_window(path, video_zero_annotation_id=41, first=44)
            self.assertAlmostEqual(fps, 20)
            np.testing.assert_allclose([im.mean() for im in frames], 5*np.arange(3, 19), atol=2)
            with self.assertRaisesRegex(ValueError, "Missing decoded frame"):
                read_window(path, 41, 46)


if __name__ == "__main__":
    unittest.main()
