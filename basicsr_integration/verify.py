"""Exercise the real BasicSR native train/test commands and compare both backends on CPU."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml

from relief.core.basicvsr_backbone import build_basicvsr, load_basicvsr
from .runtime import CHECKOUT


HERE = Path(__file__).resolve().parent


class NativeBasicSR(unittest.TestCase):
    def test_registered_network_matches_compact(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        compact = build_basicvsr(4, 1)
        official = build_basicvsr(4, 1, backend='upstream')
        self.assertEqual(Path(sys.modules[type(official).__module__].__file__).resolve(),
                         CHECKOUT / 'basicsr' / 'archs' / 'basicvsr_arch.py')
        official.load_state_dict(compact.state_dict(), strict=True)
        x = torch.rand(1, 3, 3, 33, 37)
        a = compact(x)
        b = official(x)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        a.square().mean().backward()
        b.square().mean().backward()
        for (_, p), (_, q) in zip(compact.named_parameters(), official.named_parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_native_training_checkpoint_and_heldout_test(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(52)
            with (root/'faces.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['dataset','subject','clip','split','protocol','lr','hr'])
                for subject, split in [('A','train'), ('B','test')]:
                    lr = rng.random((2,3,34,36), dtype=np.float32)
                    hr = lr.repeat(4,axis=2).repeat(4,axis=3)
                    np.save(root/(subject+'.npy'), lr)
                    np.save(root/(subject+'_hr.npy'), hr)
                    writer.writerow(['faces',subject,'clip',split,'blockmean4',subject+'.npy',subject+'_hr.npy'])
            env = dict(os.environ, OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                       PYTHONPATH=os.pathsep.join((str(HERE.parent),os.environ.get('PYTHONPATH',''))))
            def execute(command, opt):
                opt['name'] = command
                opt['num_gpu'] = 0
                opt['network_g'].update(num_feat=4,num_block=1)
                opt['datasets'][command]['manifests'] = [str(root/'faces.csv')]
                path = root/(command+'.yml')
                path.write_text(yaml.safe_dump(opt))
                cmd = [sys.executable,'-B','-m','basicsr_integration.native',command,'-opt',str(path)]
                res = subprocess.run(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                self.assertEqual(res.returncode,0,res.stdout[-6000:])

            train = yaml.safe_load((HERE/'train_manifest.yml').read_text())
            train['datasets']['train'].update(num_frame=2,lr_patch=33,num_worker_per_gpu=0)
            train['train']['total_iter'] = 1
            train['logger'].update(print_freq=1,save_checkpoint_freq=1)
            execute('train', train)
            ckpt = root/'experiments/train/models/net_g_latest.pth'
            state = torch.load(ckpt, map_location='cpu',weights_only=True)
            self.assertEqual(state['meta']['groups'], [('faces','A')])
            training = torch.load(root/'experiments/train/training_states/1.state', map_location='cpu',
                                  weights_only=True)
            self.assertTrue(training['optimizers'][0]['state'])
            # Check the original portable inference path can strictly load native training weights.
            self.assertEqual(load_basicvsr(ckpt).conv_last.weight.shape,(3,64,3,3))

            test = yaml.safe_load((HERE/'test_manifest.yml').read_text())
            test['path']['pretrain_network_g'] = str(ckpt)
            test['val']['save_img'] = True
            execute('test',test)
            self.assertEqual(len(list((root/'results/test/visualization').rglob('*.png'))), 2)
            log = next((root/'results/test').glob('test_*.log')).read_text()
            self.assertRegex(log, r'psnr:\s+\d+[.]\d+')


if __name__ == '__main__':
    unittest.main(verbosity=2)
