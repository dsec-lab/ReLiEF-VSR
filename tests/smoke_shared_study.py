"""CPU software integration test with invented videos only; no external baseline scores."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torchvision.models.video import mc3_18
from relief.core.basicvsr_backbone import build_basicvsr
from relief.study.runner import main
from relief.study.data import Tracks


def save(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def fixture(root):
    rng = np.random.default_rng(82)
    flags = []
    for domain in ('disfa', 'vfhq', 'dfew'):
        rows = []
        if domain == 'disfa':
            splits = ['train'] * 3 + ['dev', 'calibration', 'test']
        elif domain == 'dfew':
            splits = ['train', 'dev'] + ['test'] * 7
        else:
            splits = ['train', 'dev', 'test']
        for i, split in enumerate(splits):
            sub = f'g{i}'
            folder = root / domain / sub
            folder.mkdir(parents=True)
            if domain == 'dfew':
                for j in range(2):
                    img = rng.integers(0, 256, size=(224, 224, 3), dtype='uint8')
                    Image.fromarray(img).save(folder / f'{j:08d}.png')
                rows.append(
                    dict(clip_id=f'{i:05d}',
                         split=split,
                         label=(i - 2) % 7,
                         fold=1,
                         frames_dir=str(folder),
                         n_frames=2))
                continue
            im = rng.random((2, 3, 132, 132), dtype=np.float32)
            lr = im.reshape(2, 3, 33, 4, 33, 4).mean((3, 5))
            np.save(folder / 'lr.npy', lr)
            np.save(folder / 'hr.npy', im)
            if domain == 'disfa':
                np.save(folder / 'au.npy', rng.integers(0, 6, size=(2, 8)))
                rows.append(
                    dict(dataset='disfa',
                         subject=sub,
                         source=sub,
                         clip='w000',
                         protocol='blockmean4',
                         split=split,
                         lr=folder / 'lr.npy',
                         hr=folder / 'hr.npy',
                         au=folder / 'au.npy',
                         reference_window='1'))
            else:
                rows.append(
                    dict(dataset='vfhq-custom',
                         subject='',
                         source=sub,
                         source_video=sub,
                         clip=f'Clip+{sub}+P0+C0+F0-1',
                         protocol='blind4',
                         split=split,
                         lr=folder / 'lr.npy',
                         hr=folder / 'hr.npy'))
        flags += ['--' + domain, str(save(root / (domain + '.csv'), rows))]
    base = root / 'base.pth'
    torch.save({'params': build_basicvsr(4, 1).state_dict()}, base)
    mc3 = root / 'mc3_fold1.pth'
    torch.save(mc3_18(weights=None, num_classes=7).state_dict(), mc3)
    return flags + [
        '--project',
        str(root), '--out',
        str(root / 'shared'), '--base',
        str(base), '--mc3',
        str(mc3), '--gan',
        str(base), '--device', 'cpu', '--epochs', '1', '--steps', '1', '--dev-clips', '1', '--au-epochs', '1',
        '--frames', '2', '--horizon', '1', '--train-rounds', '1', '--tau-pixel', '0', '--tau-loss', '0'
    ]


def run():
    torch.set_num_threads(1)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        flags = fixture(root)

        # Synthetic crops have no human landmarks. Exercise the defined uniform fallback.
        def stage(s):
            with patch.object(sys, 'argv', ['shared', s, *flags]):
                main()

        with patch.object(Tracks, 'get', return_value=(None, None)):
            stage('train')
            study = root / 'shared'
            train_history = json.loads((study / 'history/0001.json').read_text())
            assert train_history['validation_policy'] == 'full'
            assert all(v['windows'] == 1 and v['unique_clips'] == 1
                       for v in train_history['sampling'].values())
            assert 'probe_au_mae' in train_history['dev']['disfa']
            stage('test')
            folder = root / 'shared/test'
            with (folder / 'summary.csv').open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 15 and {r['domain'] for r in rows} == {'dfew', 'disfa', 'vfhq'}
            dfew = next(r for r in rows if r['domain'] == 'dfew' and r['method'] == 'full')
            assert int(dfew['rgb8_blocks']) == 7 * 2 * 3 * 56 * 56
            assert int(dfew['export_windows']) == 7
            disfa = next(r for r in rows if r['domain'] == 'disfa' and r['method'] == 'full')
            assert int(disfa['coverage_assessed']) == 1
            assert torch.load(root / 'shared/best.pt', weights_only=True)['epoch'] in (0, 1)
            before = (folder / 'summary.csv').read_bytes()
            stage('train')
            stage('test')
            assert (folder / 'summary.csv').read_bytes() == before

            # Test stage ordering and external-score plumbing separately from real baseline inference.
            def reference(c):
                for i in range(c.length):
                    yield c.pair(i, 1)[1][0]

            class FixtureDic:

                def __init__(self, _):
                    pass

                clip = staticmethod(reference)

            bf = root / 'runs/vfhq_blind4_source_holdout/full_accepted/bfvr_stc_cvpr2025'
            bf.mkdir(parents=True)
            (bf / 'run.json').write_text('{}')
            with patch('relief.study.baselines.DicFace',
                       FixtureDic), patch('relief.study.baselines.bfvr_source'), patch(
                           'relief.study.baselines.bfvr_frames', side_effect=lambda root, c: reference(c)):
                stage('compare')
            stage('ablate')
            assert (root / 'shared/uncapped_training/best.pt').is_file()
            control = torch.load(study / 'uncapped_training/best.pt', weights_only=True)
            assert control['validation_policy'] == 'uncapped_fixed'
            assert control['selected_initializer'] == (control['epoch'] == 0)
            control_history = json.loads((study / 'uncapped_training/history/0001.json').read_text())
            assert control_history['validation_policy'] == 'uncapped_fixed'
            with (root / 'shared/ablate/summary.csv').open() as f:
                assert len(list(csv.DictReader(f))) == 54
            stage('architecture')
            with (study / 'architecture/summary.csv').open() as f:
                comparisons = list(csv.DictReader(f))
            assert len(comparisons) == 12
            assert {r['method'] for r in comparisons} == {'full','phase_grid','legacy_grid','motion_grid'}
        print(
            'PASS joint optimizer, three adapters, held-out scores, paired comparisons, control retraining, resume.'
        )


if __name__ == '__main__':
    run()
