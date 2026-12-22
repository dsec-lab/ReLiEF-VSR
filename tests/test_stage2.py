"""Stage-2 regressions: membership, sealed access, score rank, gradients and file compatibility."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from relief.core.temporal_au import make_reader, reader_loss
from relief.datasets.disfa import stage2 as study
from relief.datasets.disfa import stage2_data as data
from relief.datasets.disfa.stage2_metrics import conformal_rule, box_health
from relief.evaluation.experiment import load_model


class Stage2Tests(unittest.TestCase):
    def test_split_frozen_and_metadata_only(self):
        frozen=json.loads(Path(data.__file__).with_name('stage2_split.json').read_text())
        people=sum(frozen.values(),[])
        self.assertEqual(len(set(people)),27)
        self.assertEqual(data.freeze_ids(people[::-1]),frozen)
        self.assertEqual({k:len(v) for k,v in frozen.items()},data.COUNTS)
        with self.assertRaises(ValueError):
            data.freeze_ids(people[:-1]+people[:1])
        with tempfile.TemporaryDirectory() as tmp:
            paths={s:Path(tmp)/s for s in people}
            a=SimpleNamespace(out=Path(tmp),project=Path(tmp),raw=None,stage='split')
            with patch.object(study,'find_release',return_value=(paths,paths)):
                study.run(a)   # All video and annotation paths are deliberately nonexistent.
            self.assertEqual(study.read(a.out/'split.json'),frozen)

    def test_early_calibration_test_payload_access_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split in ['calibration','test']:
                with self.assertRaises(ValueError), patch.object(data,'source_record',side_effect=AssertionError):
                    data.prepare_split(split,{},None,Path(tmp),'cpu')

    def test_ninth_and_leave_one_out(self):
        self.assertEqual(conformal_rule(list(range(1,10))),(9,9))
        self.assertEqual(conformal_rule(list(range(1,9))),(9,None))

    def test_masked_weighted_delta_and_scale_gradients(self):
        mu=torch.tensor([[.25],[.40],[.40],[.50],[.25]],requires_grad=True)
        y=torch.tensor([[.2],[.4],[.4],[float('nan')],[0.]])
        scale=torch.ones_like(mu,requires_grad=True)
        loss=reader_loss((mu,scale),y,True)
        self.assertAlmostEqual(loss.item(),np.log(2)+.30/4+.5*(4*.05/5),places=6)
        loss.backward()
        self.assertEqual(mu.grad[3].item(),0)
        self.assertEqual(scale.grad[3].item(),0)
        self.assertTrue(torch.isfinite(mu.grad).all() and torch.isfinite(scale.grad).all())

    def test_actual_temporal_reader_gradients_and_reload(self):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        clip=torch.rand(3,3,36,36)
        target=torch.rand(3,8)
        for kind in ('lr-au','hr-au'):
            model=make_reader(kind,'temporal_diff')
            model.eval()
            output=model(clip)
            loss=reader_loss(output,target,True)
            loss.backward()
            self.assertGreater(model.context[-1].weight.grad.abs().sum().item(),0)
            torch.optim.SGD(model.parameters(),lr=.005).step()
            image=clip.clone().requires_grad_()
            values=model(image)
            pred=values[0] if kind=='lr-au' else values
            pred[1].sum().backward()
            self.assertGreater(image.grad[0].abs().sum().item(),0)
            with tempfile.TemporaryDirectory() as tmp:
                file=Path(tmp)/'candidate.pt'
                torch.save(dict(model=model.state_dict(),meta=dict(stage=kind,architecture='temporal_diff',
                                    subjects=['one'])),file)
                restored,people=load_model(file,kind,'cpu')
                replay=restored(clip)
                self.assertTrue(torch.equal(replay[0] if kind=='lr-au' else replay,pred.detach()))
                self.assertEqual(people,{'one'})

    def test_rule_activation_uses_projected_initialization_and_all_pairs(self):
        t=16
        lr=torch.linspace(.2,.8,t).view(t,1,1,1).expand(t,3,2,2)
        mu=lr.mean((1,2,3))[:,None].repeat(1,8)
        class Init(torch.nn.Module):
            def forward(self,x):
                return x.repeat_interleave(4,-2).repeat_interleave(4,-1)
        rows=[dict(subject='s1',clip='ref',reference_window='1')]
        with patch('relief.datasets.disfa.stage2_metrics.reader_data',return_value=(lr,mu)):
            for sign,expected in [(1,1.),(-1,0.)]:
                result=box_health(lambda x:(mu,torch.ones_like(mu)*.001),
                      lambda x:sign*x.mean((1,2,3))[:,None].repeat(1,8),
                      Init(),rows,1.,'cpu')
                self.assertEqual(result['reference_hits'],1)
                self.assertEqual(result['separated_fraction'],1.)
                self.assertEqual(result['active_fraction'],expected)

    def test_raw_alignment_and_corruption(self):
        import cv2
        from tests.test_alignment import landmark_template
        from relief.datasets.disfa.prepare_disfa_train import prepare_dataset
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            sid='SN001'
            video=path/'left.avi'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),20.,(544,544))
            self.assertTrue(writer.isOpened())
            for i in range(32):
                writer.write(np.full((544,544,3),i,dtype=np.uint8))
            writer.release()
            for au in data.AUS:
                (path/f'{sid}_au{au}.txt').write_text(''.join(f'{i},{(i+au)%6}\n' for i in range(1,33)))
            starts,zero=data.available_windows(video,path,sid,None)
            self.assertEqual((starts,zero),([1,17],1))
            plan=[dict(subject=sid,clip='w000017',split='dev',video=video,annotations=path,first=17,
                       video_zero_annotation_id=1,reference_window='1')]
            points=landmark_template()
            def detector(im):
                return [(points+(16 if im.shape[0]==136 else 0)-1.5)/4]
            manifest=data.manifest(prepare_dataset(plan,path/'prepared',detector,'synthetic'))
            source=data.source_record(video,path,sid)
            data.audit_annotations(manifest,source,path,sid,zero)
            with self.assertRaises(ValueError):
                data.audit_annotations(manifest,source,path,sid,0)
            au_file=manifest[0]['au']
            values=np.load(au_file); values[0,0]=(values[0,0]+1)%6; np.save(au_file,values)
            with self.assertRaisesRegex(ValueError,'differ'):
                data.audit_annotations(manifest,source,path,sid,zero)


if __name__=='__main__':
    unittest.main()
