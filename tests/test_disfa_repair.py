import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from relief.core.temporal_au import make_reader
from relief.datasets.disfa.interval_study import A12,bands,comparison,delta,evaluate,radius,reference_scores
from relief.datasets.disfa.repair import dev_key,predictions,sources_for
from relief.datasets.disfa.repair_data import allowed_rows,fixed_eval_rows
from relief.evaluation.experiment import load_model
from relief.training.train import reader_data


def cohort(prefix,n,bias=.4):
    result=[]
    for i in range(n):
        y=np.repeat(np.linspace(1,3,16)[:,None],8,axis=1)
        mu=y+bias
        s=np.full_like(y,.25)
        result.append(dict(subject=f'{prefix}{i}',clip='0',reference=True,y=y,mu=mu,s=s,z0=y))
    return result


class RepairTests(unittest.TestCase):
    def test_static_bias_cancels_signed_spans_and_joint_scope(self):
        dev,cal=cohort('d',3),cohort('c',9)
        for r in dev+cal:
            r['mu'][:,0]=5.
        pairs=[]
        rows,_,_=comparison(dev,cal,pair_log=pairs.append)
        get=lambda m,h,g:next(r for r in rows if (r['method'],r['lag'],r['split'])==(m,h,g))
        self.assertEqual(len(rows),60)
        self.assertEqual(len(pairs),sum(r['supported'] for r in rows))
        self.assertTrue(all(p['g_0_5']>0 and p['end_offset']<16 for p in pairs))
        a=get('joint_absolute',1,'dev')
        self.assertEqual((a['active'],a['ref_hits_joint8']),(0,3))
        self.assertLess(get('per_au_absolute',1,'dev')['au12_width'],a['au12_width'])
        for h in (1,2,4,8):
            d=get('signed_delta',h,'dev')
            self.assertEqual(d['pairs'],3*(16-h))
            self.assertEqual((d['ref_hits_delta12'],d['active'],d['active_rise']), (3,d['pairs'],d['pairs']))
            self.assertIsNone(d['au12_width'])
            self.assertAlmostEqual(d['active_floor'],2*h/15)
            loo=get('signed_delta',h,'calibration_loo')
            self.assertEqual((loo['delta_width'],loo['active'],loo['ref_hits_delta12']),(10,0,9))
        self.assertEqual(get('per_au_scaled',1,'calibration_loo')['au12_width'],5)
        self.assertGreater(get('per_au_absolute',8,'dev')['active_rate'],get('per_au_absolute',1,'dev')['active_rate'])

    def test_actual_activation_and_boundary_equality(self):
        r=cohort('d',1)[0]
        # Exact touching of two intervals has no sign support.
        r['mu'][:,A12]=np.repeat([1.,2.],8)
        scores={'c'+str(i):.5 for i in range(9)}
        a,_=evaluate([r],scores,'joint_absolute',1)
        self.assertEqual(a['supported'],0)
        r['mu']=r['y'].copy()
        r['z0']=5-r['y']
        b,_=evaluate([r],{k:0. for k in scores},'signed_delta',4)
        self.assertEqual((b['supported'],b['active']),(12,0))

    def test_nine_paired_reference_scores_only(self):
        refs=cohort('c',9)
        refs[-1]['mu'][:,0]+=1.
        scores=reference_scores(refs,'per_au_scaled',1)
        np.testing.assert_allclose(radius(scores)[[0,A12]],[5.6,1.6])
        self.assertIsNone(radius(scores,refs[-1]['subject']))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            reference_scores(refs+[refs[0]],'joint_absolute',1)
        bad=cohort('c',3)
        with self.assertRaisesRegex(ValueError,'leakage'):
            comparison(bad,refs)

    def test_objective_penalizes_failed_release_and_unstable_q(self):
        h=dict(mae_0_5=.8,rise_acc=.8,fall_acc=.8,q90_spread=.1)
        self.assertLess(dev_key('lr-au',h),dev_key('lr-au',dict(h,fall_acc=0.)))
        self.assertLess(dev_key('lr-au',h),dev_key('lr-au',dict(h,q90_spread=.5)))
        self.assertLess(dev_key('lr-au',h),dev_key('lr-au',dict(h,mae_0_5=1.)))

    def test_floor_at_training_and_checkpoint_replay(self):
        torch.set_num_threads(1)
        model=make_reader('lr-au','temporal_diff',scale_floor=.05).eval()
        with torch.no_grad():
            model.head.weight[8:].zero_()
            model.head.bias[8:].fill_(-100.)
        clip=torch.rand(2,3,36,36)
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'lr.pt'
            torch.save(dict(model=model.state_dict(),meta=dict(stage='lr-au',subjects=['c'],
                        architecture='temporal_diff',scale_floor=.05)),f)
            loaded,_=load_model(f,'lr-au','cpu')
            with torch.no_grad():
                for m in (model,loaded):
                    _,s=m(clip)
                    self.assertTrue(torch.equal(s,torch.full_like(s,.05)))

    def test_sealed_subjects_cannot_be_requested(self):
        for fn,args in [(allowed_rows,(None,'test','SN001',{})),(fixed_eval_rows,(None,'test',{},None)),
                        (sources_for,({}, {}, ['test'],None)),(predictions,('test',[],{},None,'cpu'))]:
            with self.assertRaises(ValueError):
                fn(*args)

    def test_compact_rgb_training_input_is_identical_to_2259(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            codes=np.broadcast_to(np.arange(512,dtype=np.uint8),(16,3,512,512))
            np.save(root/'hr_u8.npy',codes)
            np.save(root/'au.npy',np.zeros((16,8),np.float32))
            inputs,_=reader_data({'hr':root/'hr_u8.npy','au':root/'au.npy'},'hr-au','cpu')
            np.testing.assert_array_equal(inputs.numpy(),codes.astype(np.float32)/255)
