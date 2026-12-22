import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn
import numpy as np

from relief.baselines import keep_bridge
from relief.core.phase_loss import WindowLoss
from relief.core.relief_vsr_core import RefinementConfig
from relief.core.shared_refinement import rollout


class Reader(nn.Module):
    def forward(self, x):
        return x.mean((1,2,3))[:,None].expand(-1,8)


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.strength=nn.Parameter(torch.tensor(.025))

    def forward(self, low, state, lo, hi):
        direction=torch.arange(len(low),device=state.device).to(state)[:,None,None,None]
        return -self.strength*direction.expand_as(state)


class Phase3Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.raw=torch.linspace(.3,.7,10)[:,None,None,None].expand(-1,3,8,8).clone()
        self.low=torch.nn.functional.avg_pool2d(self.raw,4)
        self.box=(torch.zeros(10,8),torch.ones(10,8))
        self.args=(self.raw,self.low,self.box,Reader(),Correction(),(None,None),'blind4',
                   RefinementConfig(horizon=3,decay=.5,pixel_budget=2,action_budget=3,beta=1,scales=2,
                                    tau_pixel=0,tau_loss=0))

    def test_strict_signed_delta_protects_cross_frame_floor(self):
        band=(8,torch.full((2,),.32),torch.full((2,),.45))
        y,trace,_=rollout(*self.args,rounds=1,local_band=band,audit_rgb8=True)
        self.assertEqual(trace[0]['active_pairs'],2)
        delta=Reader()(y)[8:]-Reader()(y)[:-8]
        self.assertTrue((delta>=.32).all())
        self.assertGreater(trace[0]['rejected_direction'],0)
        self.assertEqual(trace[0]['rgb8_audit']['active_pairs'],2)
        # Pointwise intensity intervals are deliberately full; ignoring the local band
        # therefore gives a different and unrestricted update.
        unrestricted,_,_=rollout(*self.args,rounds=1)
        self.assertFalse(torch.equal(unrestricted,y))

    def test_strict_tolerance_uses_the_frozen_calibration_units(self):
        tiny=torch.full((2,),1e-7)
        _,trace,_=rollout(*self.args,rounds=1,local_band=(8,tiny,tiny,2e-7))
        self.assertEqual(trace[0]['active_pairs'],0)

    def test_memory_checkpoint_preserves_outputs_and_gradients(self):
        from relief.core.motion_detail import PhaseProposer
        a=PhaseProposer(width=4,uses_motion=False)
        b=PhaseProposer(width=4,uses_motion=False,checkpoint_blocks=True)
        b.load_state_dict(a.state_dict())
        inputs=(self.low,self.raw,*self.box)
        y=a(*inputs)
        z=b(*inputs)
        torch.testing.assert_close(y,z)
        y.square().sum().backward()
        z.square().sum().backward()
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p.grad,q.grad)

    def test_no_span_or_overlap_does_not_manufacture_evidence(self):
        for h,b in [(8,torch.zeros(2)),(12,torch.zeros(0))]:
            _,trace,_=rollout(*self.args,rounds=1,local_band=(h,b,b),audit_rgb8=True,discard=1)
            self.assertEqual(trace[0]['active_pairs'],0)

    def test_three_round_hold_replay_and_stress_gradient(self):
        self.args[4].strength.data.zero_()
        for stress in (False,True):
            self.args[4].zero_grad(set_to_none=True)
            _,trace,loss=rollout(*self.args,target=self.raw*.5,rounds=3,train_full_depth=True,profile_stress=stress)
            self.assertEqual(len(trace),3)
            loss.backward()
            self.assertNotEqual(self.args[4].strength.grad.item(),0)
            self.assertEqual(sum(r.get('profile_stress',False) for r in trace),3*stress)

    def test_semantic_loss_grad_only_on_sr(self):
        class Learned(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder=nn.Linear(3,9)
                self.head=nn.Linear(9,8)
            def features(self,x):
                return self.encoder(x.mean((2,3)))
        class Metric(nn.Module):
            def forward(self,x,y):
                return (x-y).square().mean()
        reader=Learned().eval().requires_grad_(False)
        x=(self.raw*.8).requires_grad_(True)
        target=self.raw.detach()
        loss=WindowLoss(target,reader,Metric())(x,target)
        loss.backward()
        self.assertGreater(x.grad.abs().sum().item(),0)
        self.assertTrue(all(p.grad is None for p in reader.parameters()))

    def test_keep_cache_native_geometry_and_window_content(self):
        data=np.random.default_rng(10).random((4,3,56,56),dtype=np.float32)
        c=SimpleNamespace(pair=lambda start,n:(data[start:start+n],None))
        with TemporaryDirectory() as name:
            root=Path(name)
            w=root/'weights/KEEP'; w.mkdir(parents=True)
            (w/'KEEP-b76feb75.pth').touch()
            (root/'inference_keep.py').touch()
            def fake_restore(src,dest,*args):
                self.assertEqual(np.load(src).shape,(2,3,128,128))
                np.save(dest,np.full((2,3,512,512),.5,dtype='float32'))
            with patch.object(keep_bridge,'restore',side_effect=fake_restore) as mock, patch.object(
                    keep_bridge,'_keep_provenance',return_value={'frozen':'fixture'}):
                for _ in range(2):
                    keep_bridge.prepare_keep_window(c,1,2,root/'cache',root)
                self.assertEqual(mock.call_count,1)
            y=keep_bridge.read_keep_window(root/'cache', data[1:3])
            self.assertEqual(y.shape,(2,3,224,224))
            with self.assertRaises(FileNotFoundError):
                keep_bridge.read_keep_window(root/'cache', data[:2])

    def test_system_replays_with_each_initializer_and_shared_flow(self):
        from relief.study.fit import Stage3System
        from relief.core.basicvsr_backbone import build_basicvsr
        from relief.evaluation.experiment import digest
        import json

        class TestReader(nn.Module):
            def __init__(self, interval):
                super().__init__()
                self.head = nn.Linear(3,8)
                self.interval = interval
            def features(self,x):
                return x.mean((2,3))
            def forward(self,x):
                mu=self.head(self.features(x)).sigmoid()
                return (mu,mu.new_ones(mu.shape)) if self.interval else mu
        class Metric(nn.Module):
            def forward(self,x,y):
                return (x-y).square().mean()
        roster = json.loads(Path('relief/datasets/disfa/stage2_split.json').read_text())
        def fake_load(path,kind,device):
            return TestReader(kind=='lr-au'),set(roster['train'])
        data=np.random.default_rng(32).random((3,3,40,40),dtype=np.float32)
        ref=np.repeat(np.repeat(data,4,axis=-2),4,axis=-1)
        clip=SimpleNamespace(domain='disfa',group='SN002',split='train',protocol='blockmean4',
                             pair=lambda start,n:(data[start:start+n],ref[start:start+n]))
        with TemporaryDirectory() as temp:
            temp=Path(temp)
            base=temp/'base.pt'
            torch.save({'params':build_basicvsr(4,1).state_dict()},base)
            lock=temp/'lock.json'
            weights={}
            for k in ('lr-au','hr-au'):
                p=temp/k; p.write_text(k)
                weights[k]={'path':str(p),'sha256':digest(p)}
            lock.write_text(json.dumps(dict(schema=1,weights=weights,
                                anchor=dict(method='joint_absolute',alpha=.1,q=.2),
                                local=dict(method='signed_delta',h=8,q=.1,slope=1,au_index=5))))
            (temp/'keep_model.json').write_text('{}')
            key=keep_bridge._keep_key(data)
            store=temp/key[:2]/key; store.mkdir(parents=True)
            np.save(store/'frames.npy',(ref*255).astype('uint8'))
            (store/'sha256.txt').write_text(digest(store/'frames.npy'))
            with patch('relief.study.fit.load_model', side_effect=fake_load),patch(
                'relief.core.phase_loss.pretrained_lpips', return_value=Metric()),patch(
                'relief.study.data.Tracks.get',return_value=(None,None)):
                for backbone in ('basicvsr','keep'):
                    a=SimpleNamespace(device='cpu',out=temp,base=base,keep_cache=temp,width=4,lock=lock,
                                      cfg=RefinementConfig(horizon=3),backbone=backbone)
                    system=Stage3System(a,[clip])
                    objective,trace=system.step(clip,0,3)
                    objective.backward()
                    self.assertTrue(torch.isfinite(objective))
                    self.assertEqual(len(trace),3)
                    self.assertTrue(any(p.grad is not None for p in system.model.parameters()))
                    self.assertTrue(all(p.grad is None for p in system.reader.parameters()))
                    output,trace=system.infer(clip,0,3)
                    self.assertEqual(tuple(output.shape),ref.shape)
                    self.assertEqual(trace[0]['local_span'],8)
                    solo,_=system.infer_lr(data,(None,None),clip.protocol)
                    torch.testing.assert_close(solo,output)
