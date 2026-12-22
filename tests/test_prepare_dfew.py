"""Regression checks for the DFEW split release and aligned frame variants."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from relief.datasets.dfew.prepare_dfew import frame_paths, load_pair, main, split_tables


class ArchivedSplitTests(unittest.TestCase):
    def test_nested_single_label_archives_match_flat_csvs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with ZipFile(root / "release.zip", "w") as outer:
                for phase, clip, label in (("train", 101, 1), ("test", 405, 7)):
                    csv = f"video_name,label\n{clip},{label}\n".encode()
                    (root / f"single_{phase}set_1.csv").write_bytes(csv)
                    buffer = io.BytesIO()
                    with ZipFile(buffer, "w") as inner:
                        inner.writestr("wrapper/set_1.csv", csv)
                    outer.writestr(f"DFEW/{phase}(single-labeled).zip", buffer.getvalue())
                outer.writestr("train(multi-labeled)/set_1.csv", b"non-single-label data")
            expected = {1: {"00101": ("train", 0), "00405": ("test", 6)}}
            self.assertEqual(split_tables(root / "release.zip", [1]), expected)
            self.assertEqual(split_tables(root, [1]), expected)
            (root / "single_trainset_1.csv").write_text("video_name,label\n101,2\n")
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                split_tables(root, [1])

    def test_overlap_across_archived_partitions(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "release.zip"
            with ZipFile(path, "w") as archive:
                for phase in ("train", "test"):
                    archive.writestr(f"wrapper/{phase}(single-labeled)/set_1.csv",
                                     "video_name,label\n1,5\n")
            with self.assertRaisesRegex(ValueError, "overlap"):
                split_tables(path, [1])


class AlignedFrameTests(unittest.TestCase):
    def test_native_and_resized_frames_share_one_reference_grid(self):
        rng = np.random.default_rng(42)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            native = Image.fromarray(rng.integers(256, size=(224, 224, 3), dtype=np.uint8))
            larger = Image.fromarray(rng.integers(256, size=(256, 256), dtype=np.uint8))
            native.save(root / '01.png')
            larger.save(root / '02.png')
            low, ref = load_pair([root / '02.png', root / '01.png', root / '02.png'])

            resized = np.asarray(larger.convert('RGB').resize((224, 224), Image.Resampling.BICUBIC))
            expected = np.stack((resized, np.asarray(native), resized)).transpose(0, 3, 1, 2)
            np.testing.assert_array_equal(ref, expected.astype(np.float32) / 255)
            self.assertEqual(low.shape, (3, 3, 56, 56))
            expected_low = sum(expected[:, :, i::4, j::4].astype(np.float64)
                               for i in range(4) for j in range(4)) / (16 * 255)
            np.testing.assert_allclose(low, expected_low, rtol=0, atol=2e-7)

    def test_prepare_fold_and_reject_invalid_nonfirst_frame(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            splits = root / 'EmoLabel_DataSplit'
            splits.mkdir()
            (splits / 'single_trainset_1.csv').write_text('video_name,label\n1,1\n2,1\n')
            (splits / 'single_testset_1.csv').write_text('video_name,label\n3,1\n')
            source = root / 'Clip' / 'clip_224x224' / 'clip_224x224_part_1'
            for clip in ('00001', '00002', '00003'):
                folder = source / clip
                folder.mkdir(parents=True)
                for number, size in enumerate((256, 224), 1):
                    Image.new('RGB', (size, size), 'red').save(folder / f'{clip}_{number:05}.jpg')
            dest = root / 'prepared'
            args = ['prepare_dfew.py', 'prepare', str(root), str(dest), '--fold', '1']
            with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
                main()
            manifest = dest / 'fold_1' / 'manifest.csv'
            with manifest.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({r['split'] for r in rows}, {'train', 'dev', 'test'})
            self.assertEqual([r['clip_id'] for r in rows], ['00001', '00002', '00003'])
            for row in rows:
                frames = frame_paths(Path(row['frames_dir']))
                low, ref = load_pair(frames)
                self.assertEqual((len(frames), row['n_frames']), (2, '2'))
                self.assertEqual(low.shape, (2, 3, 56, 56))
                self.assertEqual(ref.shape, (2, 3, 224, 224))
            bad = source / '00003' / '00003_00002.jpg'
            bad_dest = root / 'bad'
            args[3] = str(bad_dest)
            for size, mode in (((256, 224), 'RGB'), ((256, 256), 'CMYK')):
                with self.subTest(size=size, mode=mode):
                    Image.new(mode, size).save(bad)
                    with self.assertRaisesRegex(ValueError, bad.name), patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
                        main()
                    self.assertFalse((bad_dest / 'fold_1' / 'manifest.csv').exists())


if __name__ == "__main__":
    unittest.main()
