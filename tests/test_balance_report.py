import csv
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from relief.datasets.disfa import balance_report as report


class PairedReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roster = json.loads(Path(report.__file__).with_name('stage2_split.json').read_text())

    def predictions(self, group):
        base = []
        for sid in self.roster[group]:
            y = np.zeros((16, 8), dtype=float)
            y[6:12, report.A12] = 2
            base.append(dict(subject=sid,clip='one',reference=True,y=y,mu=y.copy(),
                             s=np.ones_like(y),z0=y.copy()))
        improved = deepcopy(base)
        for r in base:
            # HR-on-initializer predicts no movement despite informative LR.
            r['z0'][:] = 0
        return dict(baseline=base, balanced=improved)

    def test_validation_rejects_changed_labels_refs_and_wrong_subjects(self):
        for error in ('labels', 'reference', 'subject', 'negative'):
            with self.subTest(error=error):
                dev = self.predictions('dev')
                r = dev['balanced'][0]
                if error == 'labels':
                    r['y'][0, report.A12] += 1
                elif error == 'reference':
                    r['reference'] = False
                elif error == 'subject':
                    r['subject'] = 'unknown'
                else:
                    r['mu'][1, 0] = -1
                with self.assertRaises(ValueError):
                    report._validate_pairs(dev, self.roster['dev'])

    def test_end_to_end_counts_widths_and_paired_report(self):
        dev = self.predictions('dev')
        cal = self.predictions('calibration')
        people = [dict(subject=s, clips=1, mae_0_5=.0, direction_acc=1., rise_acc=1., fall_acc=1.,
                       rises=1,falls=1,correct_rises=1,correct_falls=1) for s in self.roster['dev']]
        health = dict(mae_0_5=0.,direction_acc=1.,rise_acc=1.,fall_acc=1.,rises=3,falls=3,
                      direction_subjects=3,per_subject=people)
        h = {arm: {k:health for k in report.READERS} for arm in report.ARMS}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for arm in report.ARMS:
                (out/arm).mkdir()
                amplitude = []
                for cohort in ('active','changing'):
                    for series in ('truth','lr','hr'):
                        amplitude.append(dict(split='dev',subject='ALL',cohort=cohort,series=series,
                                              windows_selected=3,min_0_5=0.,max_0_5=2.,max_delta_h1=2.,
                                              max_delta_h2=2.,max_delta_h4=2.,max_delta_h8=2.))
                report.csv_out(out/arm/'amplitude_summary.csv', amplitude)
            path = report.write_comparison(out, dev, cal, h)
            self.assertTrue(path.is_file())
            with (out/'balanced_intervals.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),2*2*4*3)
            field = lambda arm,lag:next(r for r in rows if (r['arm'],r['split'],r['method'],r['lag']) ==
                                       (arm,'dev','signed_delta',str(lag)))
            for lag in (1,2,4,8):
                old, new = field('baseline',lag), field('balanced',lag)
                self.assertEqual(int(new['pairs']),3*(16-lag))
                self.assertEqual(int(old['active']),0)
                self.assertGreater(int(new['supported']),0)
                self.assertEqual(new['supported'],new['active'])
                self.assertEqual(new['true_active'],new['active'])
                self.assertEqual(int(new['ref_hits_delta12']),3)
                self.assertEqual(new['ref_hits_au12'],'')
                self.assertEqual(float(new['delta_width']),0)
            people[0]['falls'] = 0
            with self.assertRaisesRegex(ValueError, 'development windows'):
                report.write_comparison(out, dev, cal, h)


if __name__ == '__main__':
    unittest.main()
