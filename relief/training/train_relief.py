#!/usr/bin/env python3
"""Train the official BasicVSR backbone or the complete ReLiEF-VSR restoration model."""
import argparse
import fcntl
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from relief import ENTRY_POINT


def launch(script, *arguments):
    command = [sys.executable, str(ENTRY_POINT), script, *map(str, arguments)]
    print('+ ' + shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def base_options(a, epochs, frames, patch):
    return ['--backend', 'upstream', '--device', a.device, '--epochs', epochs,
            '--frames', frames, '--patch', patch, '--seed', a.seed]


def train_base(a):
    options = base_options(a, a.epochs, a.frames, a.patch)
    if a.pretrained:
        options.extend(['--pretrained', a.pretrained])
    if a.resume_from:
        options.extend(['--resume', a.resume_from])
    launch('basicvsr_run.py', 'train-base', a.manifest, a.out, *options)
    print('BasicVSR:', a.out / 'last.pt')


def validate_full(a):
    import numpy as np
    from relief.training.basicvsr_run import check_holdout, checkpoint_groups, selected_data
    from relief.data.clips import labels, manifest, one_per_subject

    samples, _ = selected_data(SimpleNamespace(manifest=a.manifest, add_manifest=[], dataset=None))
    if a.base or a.pretrained:
        used_groups = checkpoint_groups(a.base or a.pretrained)
        for sample in samples:
            check_holdout(sample, used_groups)
    rows = manifest(a.manifest)
    train = [r for r in rows if r['split'] == 'train']
    subjects = {r['subject'] for r in train}
    if len(subjects) < a.folds or a.folds < 3:
        raise ValueError('full training needs at least three training subjects and 3 <= folds <= training subjects')
    reference = one_per_subject(train)
    if a.calibrate:
        reference += one_per_subject([r for r in rows if r['split'] == 'calibration'])
    ref_keys = {(r['subject'], r['clip']) for r in reference}
    wanted = {'train', 'calibration'} if a.calibrate else {'train'}
    domains = {(s.dataset, s.protocol) for s in samples if s.split in wanted}
    if len(domains) != 1:
        raise ValueError('full training and calibration must use the same AU dataset and degradation protocol')
    masks = 0
    for sample in samples:
        key = (sample.subject, sample.clip)
        if sample.split != 'train' and key not in ref_keys:
            continue
        if not sample.lr.is_file() or sample.au is None or not sample.au.is_file():
            raise ValueError(f'{key}: full training needs prepared LR arrays and T x 8 AU label files')
        if sample.split == 'train':
            if sample.hr is None or not sample.hr.is_file():
                raise ValueError(f'{key}: training rows need prepared HR arrays')
            row = sample.source_row
            masks += bool(row.get('landmarks') or (row.get('mouth') and row.get('brow_mask')))
            for field in ('landmarks', 'mouth', 'brow_mask'):
                if row.get(field) and not (sample.base_dir / row[field]).is_file():
                    raise ValueError(f'{key}: declared {field} file is missing')
        levels = labels(sample.au, sample.length)
        if key in ref_keys and not np.isfinite(levels).all():
            raise ValueError(f'{key}: reference_window=1 requires complete annotations for all eight AUs')
    if masks < len(train):
        print(f'Regional masks or tracks declared for {masks}/{len(train)} training windows; '
              'windows without them use uniform candidates.', flush=True)


def train_component(out, name, stage, a, options, total, initial=None):
    """Expose only completed weights, resume interrupted native epochs in a fresh attempt."""
    import torch
    final = out / (name + '.pt')
    if final.exists():
        return final
    work = out / 'checkpoints' / name
    work.mkdir(parents=True, exist_ok=True)
    attempts = sorted(int(p.name) for p in work.iterdir() if p.is_dir() and p.name.isdecimal())
    previous = next((work / str(i) / 'last.pt' for i in reversed(attempts)
                     if (work / str(i) / 'last.pt').is_file()), None)
    epoch = 0
    if previous:
        state = torch.load(previous, map_location='cpu', weights_only=True)
        epoch = state['epoch']
        del state
    if epoch < total:
        dest = work / str(attempts[-1] + 1 if attempts else 1)
        start = ['--resume', previous] if previous else (['--pretrained', initial] if initial else [])
        launch('basicvsr_run.py', stage, a.manifest, dest, *options, *start)
        previous = dest / 'last.pt'
    os.link(previous, final)
    return final


def train_full(a):
    from relief.evaluation.experiment import digest
    validate_full(a)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
              if k not in ('out', 'continue_run', 'calibrate')}
    config['manifest_sha256'] = digest(a.manifest)
    for key in ('base', 'pretrained'):
        if getattr(a, key):
            config[key + '_sha256'] = digest(getattr(a, key))
    a.out.mkdir(parents=True, exist_ok=a.continue_run)
    with (a.out / '.train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = a.out / 'training.json'
        if settings.exists():
            if json.loads(settings.read_text()) != config:
                raise ValueError('--continue-run must use the original inputs and settings')
        else:
            temp = a.out / '.training.json.tmp'
            if any(p not in (Path(lock.name), temp) for p in a.out.iterdir()):
                raise ValueError('output contains files from an unrecognized run; use a new directory')
            temp.write_text(json.dumps(config, indent=2) + '\n')
            temp.replace(settings)
        base = a.base or train_component(a.out, 'base', 'train-base', a,
            base_options(a, a.base_epochs, a.base_frames, a.base_patch), a.base_epochs, a.pretrained)
        au_opts = ['--device', a.device, '--epochs', a.au_epochs, '--seed', a.seed,
                   '--folds', a.folds, '--alpha', a.alpha]
        if a.imagenet:
            au_opts.append('--imagenet')
        lr, hr, boxes = a.out / 'lr_au.pt', a.out / 'hr_au.pt', a.out / 'train_boxes'
        for stage, output in [('lr-au', lr), ('hr-au', hr), ('crossfit', boxes)]:
            if not output.exists():
                launch('train.py', stage, a.manifest, output, *au_opts)
        options = ['--base', base, '--backend', 'upstream', '--device', a.device,
                   '--epochs', a.proposal_epochs, '--frames', a.proposal_frames, '--seed', a.seed,
                   '--boxes', boxes, '--hr-au', hr, '--mode', 'regional', '--train-rounds', a.train_rounds,
                   '--schedule', a.schedule, '--horizon', a.horizon, '--feature-weight', a.feature_weight]
        proposal = train_component(a.out, 'proposal', 'train-proposal', a, options, a.proposal_epochs)
        print(f'BasicVSR: {base}\nReLiEF proposer: {proposal}\nLR/HR action readers: {lr}, {hr}', flush=True)
        if a.calibrate:
            calibration = a.out / 'calibration.json'
            if not calibration.exists():
                launch('experiment.py', 'calibrate', a.manifest, calibration, '--lr-au', lr,
                       '--alpha', a.alpha, '--device', a.device)
            print('Calibration:', calibration)
            if json.loads(calibration.read_text())['multiplier'] is None:
                print('Insufficient independent calibration subjects at this alpha: the full AU range applies.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    base = subs.add_parser('base', help='train/fine-tune x4 BasicVSR from independent pairs')
    full = subs.add_parser('full', help='train AU readers, training-only AU boxes and the limit-constrained proposer')
    for p in (base, full):
        p.add_argument('manifest', type=Path, help='CSV; full uses prepared DISFA-style arrays and 8 AU intensities')
        p.add_argument('out', type=Path, help='new run directory')
        p.add_argument('--device', default='cuda', help='cuda (single GPU) or cpu')
        p.add_argument('--seed', type=int, default=17)
    source = base.add_mutually_exclusive_group()
    source.add_argument('--pretrained', type=Path, help='fine-tune a strictly compatible BasicVSR checkpoint')
    source.add_argument('--resume-from', type=Path, help='continue a previous base last.pt in a new OUT')
    base.add_argument('--epochs', type=int, default=5, help='total epochs, including any resumed epochs')
    base.add_argument('--frames', type=int, default=7)
    base.add_argument('--patch', type=int, default=64, help='LR crop side in pixels, 0 for full frames')
    source = full.add_mutually_exclusive_group()
    source.add_argument('--base', type=Path, help='reuse and freeze this backbone without retraining it')
    source.add_argument('--pretrained', type=Path, help='fine-tune this backbone on the train split before freezing')
    full.add_argument('--base-epochs', type=int, default=5, help='used only when training the backbone')
    full.add_argument('--base-frames', type=int, default=7)
    full.add_argument('--base-patch', type=int, default=64)
    full.add_argument('--au-epochs', type=int, default=5, help='for each reader and each cross-fitting fold')
    full.add_argument('--proposal-epochs', type=int, default=5)
    full.add_argument('--proposal-frames', type=int, default=16, help='max consecutive full-face frames per proposal step')
    full.add_argument('--train-rounds', type=int, default=2)
    full.add_argument('--horizon', type=int, default=16)
    full.add_argument('--schedule', choices=('geometric','constant'), default='geometric')
    full.add_argument('--feature-weight', type=float, default=0.01,
                      help='VGG16 loss weight; use 0 for an offline ablation without VGG weights')
    full.add_argument('--imagenet', action='store_true', help='initialize both AU readers using torchvision weights')
    full.add_argument('--folds', type=int, default=3)
    full.add_argument('--alpha', type=float, default=0.1)
    full.add_argument('--calibrate', action='store_true', help='also calibrate using separately held-out calibration subjects')
    full.add_argument('--continue-run', action='store_true', help='retry the same full run using completed stages and native epoch checkpoints')
    a = parser.parse_args()
    a.manifest, a.out = a.manifest.resolve(), a.out.resolve()
    for key in ('base', 'pretrained', 'resume_from'):
        path = getattr(a, key, None)
        if path:
            setattr(a, key, path.resolve(strict=True))
    if a.mode == 'full' and (min(a.au_epochs, a.proposal_epochs, a.base_epochs) < 1 or
            min(a.base_frames, a.proposal_frames) < 2 or (a.base_patch and a.base_patch <= 32)
            or not 1 <= a.train_rounds <= a.horizon or not 0 < a.alpha < 1
            or not math.isfinite(a.feature_weight) or a.feature_weight < 0):
        parser.error('invalid epoch, frame, patch, round, alpha, or feature weight setting')
    import torch
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this Python environment; use a CUDA build or --device cpu')
    if a.mode == 'base':
        train_base(a)
    else:
        train_full(a)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (ValueError, FileNotFoundError, FileExistsError, BlockingIOError) as error:
        sys.exit(str(error))
