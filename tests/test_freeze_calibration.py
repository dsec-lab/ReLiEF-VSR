import tempfile
import unittest
from pathlib import Path
import torch
import numpy as np

from relief.datasets.disfa.freeze_calibration import A12, PRIMARY, add_initial, collect, fit_slope, local_configs, slope_statistics, summarize
from relief.datasets.disfa.interval_study import reference_scores, signed_center


def records(n):
    out=[]
    for i in range(n):
        mu=np.zeros((16,8))
        y=np.zeros_like(mu)
        t=np.linspace(0.,1.,16)
        mu[:,A12]=t
        y[:,A12]=t*(.3+i/10)
        out.append(dict(subject=str(i),clip='a',mu=mu,y=y,z0=mu,s=np.ones_like(y),reference=True))
    return out


class FreezeTest(unittest.TestCase):
    def test_train_only_ols_and_within_window(self):
        m = np.ones((16,8))
        m[:,A12]=np.linspace(.4,1.4,16)
        stat=slope_statistics(m,2.3*m+.2)
        self.assertEqual(stat[-1],20)
        self.assertAlmostEqual(fit_slope([stat,stat]),2.3)
        self.assertEqual(fit_slope([slope_statistics(m,3-m)]),0.)
        with self.assertRaises(ValueError):
            fit_slope([[0,0,20]])
        with self.assertRaises(ValueError):
            collect([dict(split='test')],None,None,None)

    def test_ranks_clipping_and_primary(self):
        rec=records(9)
        for r in rec:
            r.pop('s')  # absolute/signed scores need no scale predictor
        configs=local_configs(rec,2.)
        self.assertEqual(PRIMARY,(8,.10))
        chosen=[c for c in configs if c['h']==4 and c['arm']=='train_slope']
        self.assertEqual([c['rank'] for c in chosen],[9,8])
        scores=sorted(reference_scores(rec,'signed_delta',4,slope=2.).values())
        self.assertEqual([c['q'] for c in chosen],scores[-1:-3:-1])
        self.assertEqual(signed_center(rec[0]['mu'],8,100.).max(),5.)
        rows,people=summarize({'dev':rec[:3],'calibration_fit':rec},configs)
        self.assertEqual(len(rows),16)
        self.assertEqual(len(people),96)
        for r in rows:
            self.assertEqual(r['pairs'],(16-r['h'])*r['subjects'])
            self.assertLessEqual(r['correct'],r['active'])
            if r['split']=='calibration_fit':
                self.assertGreaterEqual(r['ref_hits'],r['rank'])

    def test_skip_hr_for_empty_support(self):
        rec=records(1)
        n=add_initial(rec,[dict(subject='0',clip='a')],[dict(h=4,slope=1.,q=5.)],
                      None,None,None,None)
        self.assertEqual(n,0)
        self.assertEqual(rec[0]['z0'].sum(),0.)

    def test_supported_windows_require_real_initializer_and_reuse_it(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            lr=np.broadcast_to(np.linspace(0,1,16,dtype=np.float32)[:,None,None,None],(16,3,2,2)).copy()
            np.save(root/'lr.npy',lr)
            rows=[dict(subject='0',clip='a',lr=root/'lr.npy')]
            rec=records(1)
            # A strictly rising LR band alone cannot activate on a descending initializer.
            cfg=dict(arm='train_slope',slope=1.,h=4,alpha=.10,rank=9,
                     scores={str(i):0. for i in range(9)},q=0.)
            def base(x):
                return x.repeat_interleave(4,dim=-1).repeat_interleave(4,dim=-2)
            def judge(x):
                return (1.-x.mean((1,2,3))[:,None]).expand(-1,8)
            self.assertEqual(add_initial(rec,rows,[cfg],lambda:base,judge,'cpu',root),1)
            metric=summarize({'dev':rec},[cfg])[0][0]
            self.assertEqual(metric['support_rate'],1.)
            self.assertEqual(metric['active'],0)
            self.assertTrue((root/'init-0-a.json').is_file())
            self.assertEqual(add_initial(rec,rows,[cfg],None,None,'cpu',root),1)


if __name__=='__main__':
    unittest.main()
