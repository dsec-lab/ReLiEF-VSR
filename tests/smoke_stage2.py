"""CPU integration on generated clips only; no DISFA data or test outcomes are used."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from relief.core.basicvsr_backbone import build_basicvsr
from relief.datasets.disfa import stage2 as study


def main():
    torch.set_num_threads(1)
    torch.manual_seed(101)
    rng=np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        roster=study.read(Path(study.__file__).with_name('stage2_split.json'))
        paths={s:root/s for s in sum(roster.values(),[])}
        base=root/'base.pt'
        torch.save({'params':build_basicvsr(4,1).state_dict()},base)
        a=SimpleNamespace(project=root,raw=None,out=root/'run',stage='all',base=base,
                          epochs=1,rate=.0001,device=torch.device('cpu'),encoder='random')
        a.out.mkdir()
        opened=[]
        def generate(split, roster, sources, out, device):
            if split=='test':
                study.verify_frozen(a)
                assert not (out/'test.started').exists()
            if split=='calibration':
                assert (out/'selected.json').exists() and not (out/'test.started').exists()
            opened.append(split)
            rows=[]
            for person in roster[split]:
                folder=root/person
                folder.mkdir()
                n=16
                hr=rng.random((n,3,144,144),dtype=np.float32)
                lr=hr.reshape(n,3,36,4,36,4).mean((3,5))
                au=rng.integers(6,size=(n,8))
                for key,val in [('lr',lr),('hr',hr),('au',au)]:
                    np.save(folder/(key+'.npy'),val)
                rows.append(dict(subject=person,split=split,clip='w1',reference_window='1',
                              **{k:folder/(k+'.npy') for k in ('lr','hr','au')}))
            return rows
        with patch.object(study,'find_release',return_value=(paths,paths)),patch.object(study,'prepare_split',generate):
            study.run(a)
            assert opened==['train','dev','calibration','test']
            before=(a.out/'final.json').read_bytes()
            study.run(a)
            assert opened==['train','dev','calibration','test'] and before==(a.out/'final.json').read_bytes()
            final=study.read(a.out/'final.json')
            assert final['intervals']['subjects']==6
            assert len(study.read(a.out/'development.json'))==6
            assert study.read(a.out/'calibration.json')['rank']==9
            (a.out/'calibration.json').write_text('{}')
            try:
                study.run(a)
            except ValueError as error:
                assert 'frozen bundle mismatch' in str(error)
            else:
                raise AssertionError('tampered calibration was accepted')
        print('PASS: six trained arms, dev selection, nine-person calibration, six-person final, repeat and tamper guards.')


if __name__=='__main__':
    main()
