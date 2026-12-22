"""Exercise the public BasicVSR training-to-evaluation workflow on synthetic moving shapes."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from relief import ENTRY_POINT


def make_manifest(root):
    ids = [41, 42]
    yy, xx = np.mgrid[:132, :136]
    rows = []
    for number, split in enumerate(('train', 'train', 'train', 'calibration', 'test')):
        name = f'shape{number}'
        folder = root/name
        folder.mkdir()
        hr = []
        for t in range(len(ids)):
            square = ((xx > 26 + number + t) & (xx < 72 + number + t) & (yy > 35) & (yy < 85))
            stripes = np.sin((xx + 2*t + 3*number) / 7.) * .08
            hr.append(np.stack((.18 + .45*square + stripes, .28 + .33*square - stripes,
                                .35 + .22*square + .05*np.cos((yy+number)/9.))))
        hr = np.asarray(hr, dtype=np.float32)
        lr = hr.reshape(2,3,33,4,34,4).mean(axis=(3,5))
        au = (np.arange(16).reshape(2,8) + number) % 6
        au[:,5] = [3,2]
        mouth = ((yy > 65) & (yy < 90) & (xx > 38) & (xx < 90)).astype('f4')
        brow = ((yy > 32) & (yy < 51) & (xx > 35) & (xx < 95)).astype('f4')
        row = dict(dataset='synthetic_smoke', protocol='blockmean4', split=split, subject=name,
                   clip='window', frame_ids=json.dumps(ids), reference_window='1')
        for key, data in [('lr',lr), ('hr',hr), ('au',au.astype('f4')),
                          ('mouth',np.broadcast_to(mouth,(2,1,132,136))),
                          ('brow_mask',np.broadcast_to(brow,(2,1,132,136)))]:
            np.save(folder/(key+'.npy'),data)
            row[key] = f'{name}/{key}.npy'
        rows.append(row)
    path = root/'clips.csv'
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def run(root, device, backend='compact', schedule='geometric'):
    path = make_manifest(root)
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[key] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'

    def cli(script, *options):
        command = [sys.executable, str(ENTRY_POINT), script, *map(str,options)]
        print(f'[synthetic smoke] {script} {options[0]}',flush=True)
        subprocess.run(command, cwd=root, env=env, check=True)

    basic, au = 'basicvsr_run.py', 'train.py'
    training = ['--device',device,'--epochs','1']
    cli(basic,'train-base',path,'base',*training,'--backend',backend,'--frames','2','--features','4','--blocks','1')
    for stage, dest in [('lr-au','lr.pt'), ('hr-au','hr.pt'), ('crossfit','boxes')]:
        cli(au,stage,path,dest,*training)
    policy = ['--frames','2','--horizon','2','--beta','0.2','--schedule',schedule,'--fixed-depth']
    cli(basic,'train-proposal',path,'proposal',*training,*policy,'--backend',backend,'--boxes','boxes','--base','base/last.pt',
        '--train-rounds','2','--feature-weight','0','--hr-au','hr.pt')
    import torch
    checkpoint = torch.load(root/'proposal'/'last.pt', weights_only=True, map_location='cpu')
    states = checkpoint['history'][-1]['supervised_states']
    optimizer_states = checkpoint['optimizer']['state'].values()
    if (checkpoint['meta']['settings']['config']['schedule'] != schedule or
            states < 3 or not any(s['exp_avg'].abs().max().item() > 0 for s in optimizer_states)):
        raise AssertionError('expected the requested schedule and a nonzero proposal training gradient')
    print(f'[synthetic smoke] proposal trained with {schedule} caps on {states} states', flush=True)
    del checkpoint, optimizer_states
    # The tiny calibration cohort exercises a finite order statistic at alpha=.5.
    # This artificial setting supplies no empirical coverage evidence.
    cli('experiment.py','calibrate',path,'calibration.json','--alpha','.5','--lr-au','lr.pt','--device',device)
    cal = json.loads((root/'calibration.json').read_text())
    if cal['rank'] != 1 or cal['multiplier'] is None:
        raise AssertionError('the one-subject order statistic was not used')

    base_opts = ['--base','base/last.pt','--device',device,'--backend',backend,*policy]
    # Make unavailable oracle files a hard check: both inference modes must
    # succeed before the reference is restored for scoring.
    test = root/'shape4'
    (test/'hr.npy').rename(test/'hr.reserved')
    (test/'au.npy').rename(test/'au.reserved')
    cli(basic,'infer',path,'base_out','--mode','base',*base_opts)
    cli(basic,'infer',path,'regional_out','--mode','regional',*base_opts,'--proposal','proposal/last.pt',
        '--lr-au','lr.pt','--hr-au','hr.pt','--calibration','calibration.json')
    (test/'hr.reserved').rename(test/'hr.npy')
    (test/'au.reserved').rename(test/'au.npy')

    for mode in ('base','regional'):
        run_name = mode+'_out'
        with (root/run_name/'index.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        if len(rows) != 1 or rows[0]['subject'] != 'shape4':
            raise AssertionError('expected only the held-out synthetic clip')
        metadata = json.loads((root/run_name/rows[0]['trace']).read_text())
        if metadata['frame_ids'] != [41,42]:
            raise AssertionError('held-out frame IDs changed during inference')
        prediction = np.load(root/run_name/rows[0]['output'])
        if prediction.shape != (2,3,132,136) or not np.isfinite(prediction).all():
            raise AssertionError('invalid video prediction')
        if mode == 'regional':
            window = metadata['windows'][0]
            if window['uniform_fallback'] or window['calibration_scope'] != 'matched_calibration_domain':
                raise AssertionError('region masks or domain-matched calibration were not used')
            if not window['rounds'] or any(step['schedule'] != schedule for step in window['rounds']):
                raise AssertionError('inference did not apply the schedule requested for the smoke run')
            np.testing.assert_allclose(prediction.reshape(2,3,33,4,34,4).mean(axis=(3,5)),
                                       np.load(test/'lr.npy'),rtol=0,atol=2e-6)
        cli(basic,'evaluate',path,mode+'_score','--run',run_name)
        with (root/(mode+'_score')/'clips.csv').open(newline='') as file:
            mse = float(next(csv.DictReader(file))['mse_rgb'])
        reference = np.load(test/'hr.npy').astype('f8')
        np.testing.assert_allclose(mse,np.square(prediction-reference).mean(),rtol=1e-10,atol=1e-12)
    print('PASS: trained weights reloaded, held-out inference/paired scores agree; synthetic software check only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--backend',choices=('compact','upstream'),default='compact',
                        help='exercise the selected BasicVSR implementation throughout')
    parser.add_argument('--schedule',choices=('geometric','constant'),default='geometric',
                        help='use the same per-round schedule during proposal training and inference')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='relief-vsr-synthetic-') as tmp:
        run(Path(tmp),args.device,args.backend,args.schedule)
