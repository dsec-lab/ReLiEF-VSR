"""Budget, memory selection, domain averaging and checkpoint resume of the formal runner."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from relief.study import stage3


def make_clips():
    clips=[]
    for domain in stage3.DOMAINS:
        for i in range(5):
            size=64 if i<2 else 32
            fields=dict(lr_height=size,lr_width=size)
            row=fields if domain=='dfew' else SimpleNamespace(source_row=fields)
            clips.append(SimpleNamespace(domain=domain,row=row,group=f'g{i}',name=f'c{i}',
                split='train' if i<3 else 'dev',length=8 if i==0 else 18))
    return clips


class SyntheticSystem:
    def __init__(self,a,clips):
        self.model=torch.nn.Linear(1,1)
        self.lpips_sha256='fixture'
    def step(self,c,start,n,stress=False):
        x=torch.ones((n,1))
        y=self.model(x)
        return y.square().mean(),[{'loss':1.}]*3
    def validation(self,c,start,n):
        return self.model(torch.ones(1,1)).square().mean().item(),.1


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.a=SimpleNamespace(seed=17,steps=2,passes=4,frames=16,epochs=2,dev_clips=1,
                               backbone='basicvsr',lr=.001)
        self.clips=make_clips()

    def test_memory_and_schedule(self):
        self.assertEqual(stage3.rank_width([dict(width=64,status='ok',peak_reserved=9,limit=11),
                                          dict(width=96,status='ok',peak_reserved=12,limit=11)]),64)
        self.assertIsNone(stage3.rank_width([dict(width=96,status='oom',peak_reserved=0,limit=10)]))
        for epoch in (1,2):
            ws=list(stage3.train_windows(self.a,self.clips,epoch))
            self.assertEqual(stage3.Counter(c.domain for c,_,_ in ws),dict.fromkeys(stage3.DOMAINS,2))
            self.assertTrue(all(c.split=='train' and s+n<=c.length for c,s,n in ws))
        largest=list(stage3.profile_windows(self.a,self.clips))
        self.assertEqual(len(largest),3)
        self.assertTrue(all(c.name=='c1' and n==16 for c,_,n in largest))
        timing=dict(trials=[dict(domain=d,train_seconds=2.,dev_seconds=1.) for d in stage3.DOMAINS])
        estimate=stage3.estimate(self.a,self.clips,timing)
        self.assertEqual(estimate['planned_updates'],12)
        self.assertAlmostEqual(estimate['estimated_training_hours'],30/3600)

    def test_training_checkpoint_resume(self):
        with TemporaryDirectory() as name:
            self.a.out=Path(name)
            result=dict(width=64,status='ok',peak_reserved=5000,total=20*stage3.GIB,
                        device='unit',lpips_sha256='fixture')
            stage3.json_write(self.a.out/'capacity.json',dict(design_sha256='s',selected_width=64,trials=[result]))
            with patch('torch.cuda.mem_get_info',return_value=(19*stage3.GIB,20*stage3.GIB)),patch(
                    'torch.cuda.get_device_name',return_value='unit'),patch('relief.study.fit.Stage3System',SyntheticSystem):
                stage3.fit(self.a,self.clips,'s')
                best=torch.load(self.a.out/'best.pt',weights_only=True)
                self.assertIn(best['epoch'],(1,2))
                self.assertEqual(best['width'],64)
                with patch.object(SyntheticSystem,'step',side_effect=AssertionError('completed epoch replayed')):
                    stage3.fit(self.a,self.clips,'s')
                self.assertTrue((self.a.out/'history/002.json').is_file())
