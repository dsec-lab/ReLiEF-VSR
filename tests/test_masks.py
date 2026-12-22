import tempfile
import unittest
from pathlib import Path

import numpy as np

from relief.core.masks import build_masks, save_masks


def fixed_track():
    face = np.full((68, 2), 16.0)
    for start, x in ((17, 6), (22, 22)):
        face[start:start + 5] = [(x + k, 7 - (k == 2)) for k in range(5)]
    for start, x in ((36, 6), (42, 22)):
        face[start:start + 6] = [(x, 12), (x+1, 11), (x+3, 11),
                                  (x+4, 12), (x+3, 13), (x+1, 13)]
    angle = np.linspace(0, 2*np.pi, 12, endpoint=False)
    face[48:60] = np.stack((16 + 4*np.cos(angle), 23 + 2*np.sin(angle)), axis=-1)
    return np.stack((face, face + [1, 0]))


class MaskTests(unittest.TestCase):
    def test_distinct_regions_and_lr_translation(self):
        mouth, brows, eval_cells = build_masks(fixed_track(), 32, 32)
        self.assertEqual(mouth.shape, (2, 1, 128, 128))
        self.assertEqual(eval_cells.dtype, np.bool_)
        self.assertTrue(eval_cells[0, 7, 8])
        self.assertFalse(eval_cells[0, 12, 8])  # eye outside the scoring support
        self.assertGreater(brows[0, 0, 50, 34], 0.9)
        self.assertLess(brows[0, 0, 50, 66], 0.01)  # no bridge between eyes
        self.assertGreater(mouth[0, 0, 94, 66], 0.95)
        self.assertLess(mouth[0, 0, 30, 34], 0.01)
        np.testing.assert_array_equal(eval_cells[1, :, 1:], eval_cells[0, :, :-1])
        np.testing.assert_array_equal(mouth[1, :, :, 4:], mouth[0, :, :, :-4])

    def test_save_and_invalid_track(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            lr, pts, out = folder/"lr.npy", folder/"pts.npy", folder/"masks"
            np.save(lr, np.zeros((2, 3, 32, 32), dtype=np.float32))
            np.save(pts, fixed_track())
            save_masks(pts, lr, out)
            self.assertEqual({p.stem for p in out.iterdir()}, {"mouth", "brow_mask", "brow"})
            with self.assertRaises(FileExistsError):
                save_masks(pts, lr, out)
            bad = fixed_track()
            bad[0, 0, :] = np.nan
            np.save(pts, bad)
            with self.assertRaises(ValueError):
                save_masks(pts, lr, folder/"invalid")
            self.assertFalse((folder/"invalid").exists())


if __name__ == "__main__":
    unittest.main()
