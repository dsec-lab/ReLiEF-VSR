"""Regression tests for preparing mixed legacy and freshly aligned DISFA windows."""
import csv
import errno
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from relief.datasets.disfa import prepare_disfa_train as preparation


def plan(first, reference=False):
    return dict(subject='SN021', clip=f'w{first:06d}', split='train', video=Path('left.avi'),
                annotations=Path('annotations'), first=first, video_zero_annotation_id=1,
                reference_window=str(int(reference)))


def make_clip(target, first):
    target.mkdir(parents=True)
    ids = list(range(first, first + 16))
    (target / 'frames.json').write_text(json.dumps({'frame_ids': ids}))
    np.save(target / 'au.npy', np.zeros((16, 8), np.float32))
    for key in ('hr', 'lr'):
        np.save(target / (key + '.npy'), np.full((16, 3, 2, 2), first, np.float32))


class PrepareRecoveryTests(unittest.TestCase):
    def test_mixed_cache_and_rescues_have_original_reference_and_manifest_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'legacy'
            make_clip(old, 1)
            (old / 'alignment.json').write_text('{"old":true}')
            (old / 'landmarks.npz').write_bytes(b'locked landmark bytes')
            before = {p.name: p.read_bytes() for p in old.iterdir()}
            rows = [plan(33, True), plan(49), plan(1), plan(17)]
            decoded = []

            def decode(video, batch):
                for row in batch:
                    decoded.append(row['first'])
                    yield row, [], 20.

            def align(images, ids, detector, out, metadata, *, stage2_geometry):
                self.assertTrue(stage2_geometry)
                if ids[0] == 33:
                    raise preparation.TrackError('Frame 36: expression point outside')
                out.mkdir()
                (out / 'alignment.json').write_text(json.dumps({'stage2_geometry': {'route': 'refit'}}))

            def prepare(frames, annotations, subject, first, target, window):
                self.assertEqual(window, 16)
                make_clip(target, first)

            report = root / 'diagnostics' / 'attempt.json'
            with patch.object(preparation, 'decoded_windows', side_effect=decode), \
                 patch.object(preparation, 'align', side_effect=align), \
                 patch.object(preparation, 'prepare', side_effect=prepare):
                manifest = preparation.prepare_dataset(rows, root / 'new', None, 'synthetic',
                    log_alignment_exclusions=True, stage2_geometry=True,
                    cached_clips={('SN021', 'w000001'): old}, failure_report=report)
            self.assertEqual(decoded, [17, 33, 49])
            with manifest.open() as f:
                entries = list(csv.DictReader(f))
            self.assertEqual([r['clip'] for r in entries], ['w000001', 'w000017', 'w000049'])
            self.assertEqual([r['clip'] for r in entries if r['reference_window'] == '1'], ['w000049'])
            copied = root / 'new' / 'clips' / 'SN021' / 'w000001'
            self.assertEqual({p.name: p.read_bytes() for p in copied.iterdir()}, before)
            self.assertEqual({p.name: p.read_bytes() for p in old.iterdir()}, before)
            self.assertTrue((root / 'new' / entries[0]['landmarks']).is_file())
            self.assertEqual(entries[1]['landmarks'], '')
            audit = json.loads(report.read_text())
            self.assertEqual([audit[k] for k in ('planned', 'reused', 'freshly_aligned', 'excluded')],
                             [4, 1, 2, 1])
            self.assertEqual(audit['route_counts'], {'legacy': 1, 'refit': 2})
            self.assertEqual(audit['excluded_windows'][0]['clip'], 'w000033')

    def test_all_failed_persists_report_even_without_published_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [plan(17, True), plan(1)]
            report = root / 'alignment_attempt.json'
            report.write_text('stale')
            def decode(video, batch):
                return ((r, [], 20.) for r in batch)
            def fail(images, ids, *args, **kwargs):
                raise preparation.TrackError(f'Frame {ids[0]}: measured point outside')
            with patch.object(preparation, 'decoded_windows', side_effect=decode), \
                 patch.object(preparation, 'align', side_effect=fail):
                with self.assertRaisesRegex(ValueError, 'all planned windows failed alignment'):
                    preparation.prepare_dataset(rows, root / 'prepared', None, 'synthetic',
                                                log_alignment_exclusions=True, stage2_geometry=True)
            self.assertFalse((root / 'prepared').exists())
            self.assertEqual(list(root.iterdir()), [report])
            audit = json.loads(report.read_text())
            self.assertEqual(audit['reason_counts'], {'measured point outside': 2})
            self.assertEqual([r['first'] for r in audit['excluded_windows']], [1, 17])
            self.assertEqual((audit['planned'], audit['excluded'], audit['freshly_aligned']), (2, 2, 0))

    def test_cache_on_another_filesystem_is_copied(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = root / 'old', root / 'new'
            make_clip(old, 1)
            (old / 'alignment.json').write_text('{}')
            with patch.object(preparation.os, 'link', side_effect=OSError(errno.EXDEV, 'cross device')):
                preparation._reuse_verified_clip(old, new)
            self.assertFalse((old / 'hr.npy').samefile(new / 'hr.npy'))
            for src in old.iterdir():
                self.assertEqual(src.read_bytes(), (new / src.name).read_bytes())

    def test_all_cached_does_not_open_video_or_run_detector(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'legacy'
            make_clip(old, 1)
            (old / 'alignment.json').write_text('{}')
            with patch.object(preparation, 'decoded_windows', side_effect=AssertionError):
                manifest = preparation.prepare_dataset([plan(1, True)], root / 'new', None, 'old',
                    log_alignment_exclusions=True, stage2_geometry=True,
                    cached_clips={('SN021', 'w000001'): old})
            self.assertTrue(manifest.is_file())


if __name__ == '__main__':
    unittest.main()
