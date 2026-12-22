import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from relief.datasets.disfa.amplitude_diagnostics import A12, collect_amplitudes, write_amplitudes


class IdentityReader(torch.nn.Module):
    def __init__(self, scale=False):
        super().__init__()
        self.has_scale = scale
        self.calls = 0

    def forward(self, frames):
        self.calls += 1
        return (frames, torch.ones_like(frames) * 2) if self.has_scale else frames


def sample(root, roster):
    rows = {'dev': [], 'calibration': []}
    for split in rows:
        for i, sid in enumerate(roster[split]):
            for j in range(3):
                y = np.zeros((16, 8), dtype=np.float32)
                if j == 0:
                    y[:8, A12] = 2
                    y[8:, A12] = 3
                if j == 1 and i > 0:
                    y[:, A12] = 5
                p = root/f'y_{sid}_{j}.npy'
                np.save(p, y)
                rows[split].append(dict(split=split, subject=sid, clip=f'w{j}', reference_window=str(int(j == 1)), au=p))
    return rows


class AmplitudeTests(unittest.TestCase):
    def test_paired_readers_focused_diagnostic_and_frozen_references(self):
        roster = json.loads((Path(__file__).parents[1]/'relief/datasets/disfa/stage2_split.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = sample(root, roster)
            lr, hr = IdentityReader(True), IdentityReader()
            def reader_data(row, kind, device):
                y = torch.from_numpy(np.load(row['au'])) / 5
                if y[:, A12].max() == 0:
                    self.fail('focus-only should skip image I/O on inactive windows')
                return (.25*y if kind == 'lr-au' else .75*y), y
            with patch('relief.datasets.disfa.amplitude_diagnostics.reader_data', side_effect=reader_data):
                groups = {k: collect_amplitudes(k, v, lr, hr, 'cpu', focus_only=True) for k, v in rows.items()}
            self.assertEqual(lr.calls, 12+10)
            self.assertEqual(hr.calls, lr.calls)
            self.assertTrue((groups['dev'][0]['s'] > 5).all())
            self.assertIsNone(groups['dev'][1]['hr'])
            doc = write_amplitudes(root, groups)
            self.assertIn('1/9', doc)
            with (root/'calibration_references.csv').open() as f:
                ref = list(csv.DictReader(f))
            self.assertEqual(len(ref), 9)
            self.assertEqual(ref[0]['true_max_au12'], '0')
            self.assertEqual({r['clip'] for r in ref}, {'w1'})
            with (root/'amplitude_summary.csv').open() as f:
                table = list(csv.DictReader(f))
            query = lambda cohort,series: next(r for r in table if (r['split'], r['subject'], r['cohort'], r['series']) ==
                                                                  ('dev', 'ALL', cohort, series))
            active = query('active', 'lr')
            changed = query('changing', 'hr')
            self.assertEqual((active['windows_selected'], active['windows_total']), ('5', '9'))
            self.assertAlmostEqual(float(active['max_0_5']), 1.25)
            self.assertAlmostEqual(float(changed['max_0_5']), 2.25, places=5)
            self.assertAlmostEqual(float(active['max_delta_h8']), .25, places=6)
            self.assertAlmostEqual(float(changed['max_delta_h1']), .75, places=6)
            self.assertEqual((active['changing_pairs_h8'], active['pairs_below_half_grade_h8']), ('24', '24'))
            self.assertEqual(changed['pairs_below_half_grade_h1'], '0')
            # Cross-window jumps from grade 3 to 5 would create a spurious h=1 max.
            self.assertEqual(float(query('active', 'truth')['max_delta_h1']), 1)
            with (root/'amplitude_windows.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), (12+10)*3)

    def test_empty_cohort_remains_missing_and_sealed_ids_rejected(self):
        roster = json.loads((Path(__file__).parents[1]/'relief/datasets/disfa/stage2_split.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = {split: [dict(subject=sid, clip='only', reference=True, y=np.zeros((16, 8)),
                                   mu=None, s=None, hr=None) for sid in roster[split]] for split in ('dev', 'calibration')}
            self.assertIn('9/9', write_amplitudes(root, groups))
            with (root/'amplitude_summary.csv').open() as f:
                self.assertTrue(all(r['max_delta_h8'] == '' for r in csv.DictReader(f)))
            with self.assertRaisesRegex(ValueError, 'dev and calibration'):
                collect_amplitudes('test', [], None, None, 'cpu')
            groups['dev'][0]['subject'] = roster['test'][0]
            with self.assertRaisesRegex(ValueError, 'frozen subject'):
                collect_amplitudes('dev', groups['dev'], None, None, 'cpu')
