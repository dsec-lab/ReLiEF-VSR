"""Train and evaluate x4 BasicVSR and action-constrained regional refinement."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from relief.core.basicvsr_backbone import build_basicvsr, load_basicvsr
from relief.core.basicvsr_pipeline import make_perceptual, observation_for, restore_clip, train_proposal_step
from relief.evaluation.experiment import digest, load_model
from relief.core.models import Proposer
from relief.core.relief_vsr_core import RefinementConfig, project_observation
from relief.training.train import intervals, seed_all
from relief.data.video_data import load_samples, read_masks, read_sample


def selected_data(a):
    paths = [a.manifest, *a.add_manifest]
    stamp = hashlib.sha256()
    rows, groups, seen, dfew_folds = [], {}, set(), set()
    for path in paths:
        stamp.update(bytes.fromhex(digest(path)))
        for row in load_samples(path):
            if a.dataset and row.dataset.casefold() not in {d.casefold() for d in a.dataset}:
                continue
            group = (row.dataset.casefold(), row.group)
            key = (*group, row.clip, row.protocol)
            memberships = [(group[0], 'group', group[1]), ('*','pixels',str(row.lr.resolve()))]
            if row.hr is not None:
                memberships.append(('*','pixels',str(row.hr.resolve())))
            if row.source_row.get('source'):
                memberships.append((group[0],'source',row.source))
            if key in seen or any(groups.setdefault(g, row.split) != row.split for g in memberships):
                raise ValueError(f'duplicate sample or group crosses splits: {key}')
            seen.add(key)
            rows.append(row)
            if group[0] == 'dfew' and row.fold:
                dfew_folds.add(str(row.fold))
    if len(dfew_folds) > 1:
        raise ValueError('run each DFEW fold separately')
    if not rows:
        raise ValueError('empty dataset selection')
    return rows, stamp.hexdigest()


def cfg(a):
    return RefinementConfig(horizon=a.horizon, beta=a.beta, dense_scales=a.dense_scales,
                            schedule=a.schedule, decay=a.decay, pixel_budget=a.pixel_budget,
                            action_budget=a.action_budget, tau_pixel=a.tau_pixel, tau_loss=a.tau_loss,
                            use_au12=not a.disable_au12, early_stop=not a.fixed_depth)


def safe_torch_save(path, record):
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        new = Path(temp)/'weights.pt'
        torch.save(record, new)
        os.replace(new, path)


def to_tensor(arr, device):
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)


@torch.inference_mode()
def initial(base, lr, device):
    pred = base(to_tensor(lr, device).unsqueeze(0))[0]
    if not torch.isfinite(pred).all():
        raise ValueError('nonfinite BasicVSR output')
    # Use the same physical RGB range for the baseline and all refinement policies.
    return pred.clamp(0, 1).cpu().numpy()


def train_group_ids(rows):
    return sorted({(r.dataset.casefold(), r.group) for r in rows})


def check_holdout(row, trained):
    if row.split != 'train' and (row.dataset.casefold(), row.group) in trained:
        raise ValueError(f'evaluation group occurs in checkpoint training: {row.dataset}/{row.group}')


def checkpoint_groups(path, expected_dependencies=None):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    meta = payload.get('meta', {})
    settings = meta.get('settings', {})
    for key, actual in (expected_dependencies or {}).items():
        recorded = settings.get(key)
        if recorded is not None and recorded != actual:
            raise ValueError(f'{path}: checkpoint dependency differs from training ({key})')
    if 'groups' in meta:
        return {tuple(key) for key in meta['groups']}
    # Older local AU/proposer checkpoints came from the DISFA-only training entry.
    return {(meta.get('dataset', 'disfa').casefold(), name) for name in meta.get('subjects', [])}


def training_pair(row, rng, frames, patch):
    n = row.length
    t = min(n, frames) if frames else n
    start = rng.randrange(n - t + 1)
    lr, hr, _ = read_sample(row, need_hr=True, start=start, length=t)
    if patch:
        h,w = lr.shape[-2:]
        if patch > min(h,w):
            raise ValueError('LR training patch exceeds image size')
        top, left = rng.randrange(h-patch+1), rng.randrange(w-patch+1)
        lr = lr[:, :, top:top+patch, left:left+patch]
        hr = hr[:, :, 4*top:4*(top+patch), 4*left:4*(left+patch)]
    return start, lr, hr


class ProposalTrainer:
    def __init__(self, a, rows):
        self.a = a
        self.base = load_basicvsr(a.base, device=a.device, backend=a.backend)
        self.base.requires_grad_(False)
        base_groups = checkpoint_groups(a.base)
        for row in rows:
            check_holdout(row, base_groups)
        self.reader = None
        if a.hr_au:
            self.reader, _ = load_model(a.hr_au, 'hr-au', a.device)
            self.reader.requires_grad_(False)
        if a.train_rounds > 1 and self.reader is None:
            raise ValueError('multi-round training needs a frozen --hr-au reader')
        self.features = make_perceptual(a.device) if a.feature_weight else None
        if a.boxes:
            audit = json.loads((a.boxes/'crossfit.json').read_text())
            if a.add_manifest or audit['manifest_hash'] != digest(a.manifest):
                raise ValueError('--boxes must come from crossfit on this exact single manifest')
            self.box_groups = {}
            for g in audit['groups']:
                if set(g['target']) & (set(g['fit']) | set(g['width'])):
                    raise ValueError('crossfit target contributed to its own predictor or interval width')
                for subject in g['target']:
                    self.box_groups[subject] = g
        self.cfg = cfg(a)

    def step(self, model, optimizer, row, start, lr, hr):
        a = self.a
        if a.boxes:
            if row.subject not in self.box_groups:
                raise ValueError(f'no out-of-fold boxes for {row.subject}')
            path = a.boxes / row.subject / (row.clip + '.npy')
            all_boxes = np.load(path, allow_pickle=False, mmap_mode='r')
            if all_boxes.shape != (2, row.length, 8):
                raise ValueError('crossfit box and full source sequence do not match')
            box = all_boxes[:, start:start+len(lr)]
        else:
            box = np.empty((2, len(lr), 8), dtype=np.float32)
            box[0], box[1] = 0, 1
        mouth, brow = read_masks(row, start, len(lr))
        raw = initial(self.base, lr, a.device)
        return train_proposal_step(raw, lr, hr, box, self.reader, model, optimizer,
            protocol=row.protocol, observation_model=observation_for(row.protocol, a.observation),
            device=a.device, config=self.cfg, mode=a.mode, mouth_mask=mouth, brow_mask=brow,
            train_rounds=a.train_rounds, change_weight=a.change_weight,
            perceptual=self.features, feature_weight=a.feature_weight)


def train(a):
    rows, stamp = selected_data(a)
    train_rows = [s for s in rows if s.split == 'train']
    dev_rows = [s for s in rows if s.split == 'dev' and s.hr is not None]
    if not train_rows or any(s.hr is None for s in train_rows):
        raise ValueError('training requires paired LR/HR training rows; filter LR-only data with --dataset')
    if a.epochs < 1 or a.rate <= 0 or not np.isfinite(a.rate):
        raise ValueError('positive epochs and finite learning rate required')
    proposal = a.command == 'train-proposal'
    if proposal and (not 1 <= a.train_rounds <= a.horizon or
                     not all(np.isfinite(x) and x >= 0 for x in (a.change_weight, a.feature_weight))):
        raise ValueError('invalid training rounds or loss weights')
    if not proposal and a.patch and a.patch <= 32:
        raise ValueError('the SPyNet pyramid requires each LR patch side to exceed 32')
    if a.out.exists():
        raise FileExistsError('choose a new run directory (also when resuming): '+str(a.out))
    seed_all(a.seed)
    stage = 'proposal' if proposal else 'basicvsr'
    if proposal:
        trainer = ProposalTrainer(a, rows)
        model = Proposer().to(a.device)
        settings = dict(base_sha256=digest(a.base), config=asdict(trainer.cfg), mode=a.mode,
                        observation=a.observation, train_rounds=a.train_rounds,
                        crossfit_sha256=digest(a.boxes/'crossfit.json') if a.boxes else None,
                        reader_sha256=digest(a.hr_au) if a.hr_au else None, change_weight=a.change_weight,
                        feature_weight=a.feature_weight)
    else:
        if a.pretrained and a.resume:
            raise ValueError('choose --pretrained or --resume')
        if a.resume or a.pretrained:
            model = load_basicvsr(a.resume or a.pretrained, device=a.device, backend=a.backend)
            if a.pretrained:
                prior_groups = checkpoint_groups(a.pretrained)
                for row in dev_rows + [s for s in rows if s.split in ('test','calibration')]:
                    check_holdout(row, prior_groups)
        else:
            model = build_basicvsr(a.features, a.blocks, backend=a.backend).to(a.device)
        settings = dict(features=model.forward_trunk.main[0].out_channels,
                        blocks=len(model.forward_trunk.main[2]), lr_patch=a.patch)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.rate)
    training_groups = set(train_group_ids(train_rows))
    if not proposal and a.pretrained:
        training_groups |= checkpoint_groups(a.pretrained)
    if proposal:
        training_groups |= checkpoint_groups(a.base)
        if a.hr_au:
            training_groups |= checkpoint_groups(a.hr_au)
    for row in rows:
        check_holdout(row, training_groups)
    meta = dict(stage=stage, groups=sorted(training_groups), manifest_sha256=stamp, seed=a.seed,
                basicvsr_backend=a.backend,
                datasets=sorted({s.dataset for s in train_rows}), settings=settings, rate=a.rate,
                temporal_window=a.frames)
    history = []
    start_epoch = 0
    if a.resume:
        prev = torch.load(a.resume, map_location='cpu', weights_only=True)
        old = prev['meta']
        if old.get('basicvsr_backend', 'compact') != a.backend:
            raise ValueError('resume must use the same BasicVSR backend as the saved run')
        if old.get('stage') == 'proposal' and 'config' in old.get('settings', {}):
            # Checkpoints made before explicit schedules always used geometric caps.
            old['settings']['config'].setdefault('schedule', 'geometric')
        # Restore inherited external training groups as well as the optimizer.
        for field in ('stage','manifest_sha256','datasets','settings','seed','rate','temporal_window'):
            if old.get(field) != meta[field]:
                raise ValueError('resume configuration differs: ' + field)
        meta['groups'] = old['groups']
        for row in rows:
            check_holdout(row, set(map(tuple,meta['groups'])))
        model.load_state_dict(prev['model' if proposal else 'params'], strict=True)
        optimizer.load_state_dict(prev['optimizer'])
        start_epoch, history = prev['epoch'], list(prev['history'])
        if start_epoch >= a.epochs:
            raise ValueError('--epochs is the total target and must exceed the saved epoch')
    elif not proposal:
        meta['initial_weights_sha256'] = digest(a.pretrained) if a.pretrained else None
    if a.resume and 'initial_weights_sha256' in old:
        meta['initial_weights_sha256'] = old['initial_weights_sha256']
    a.out.mkdir(parents=True, exist_ok=False)
    for epoch in range(start_epoch, a.epochs):
        rng = random.Random(a.seed+epoch)
        torch.manual_seed(a.seed+epoch)
        order = list(train_rows)
        rng.shuffle(order)
        model.train()
        losses = []
        trajectory_states = 0
        for row in order:
            start, lr, hr = training_pair(row, rng, a.frames, 0 if proposal else a.patch)
            if proposal:
                stats = trainer.step(model, optimizer, row, start, lr, hr)
                loss_value = stats['loss']
                trajectory_states += stats['train_states']
            else:
                opt_input, target = to_tensor(lr, a.device), to_tensor(hr, a.device)
                prediction = model(opt_input.unsqueeze(0))[0]
                loss = F.l1_loss(prediction, target)
                if not loss.isfinite().item():
                    raise FloatingPointError('nonfinite backbone loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_value = loss.item()
            losses.append(loss_value)
        item = dict(epoch=epoch+1, train_clip_loss=float(np.mean(losses)), clips=len(losses))
        if proposal:
            item['supervised_states'] = trajectory_states
        elif dev_rows:
            model.eval()
            scores = []
            for row in dev_rows:
                size = min(a.frames, row.length) if a.frames else row.length
                window, truth, _ = read_sample(row, need_hr=True, length=size)
                scores.append(float(np.abs(initial(model, window, a.device)-truth).mean()))
            item['dev_first_window_rgb_mae'] = float(np.mean(scores))
        history.append(item)
        record = {('model' if proposal else 'params'):model.state_dict(), 'optimizer':optimizer.state_dict(),
                  'meta':meta, 'epoch':epoch+1, 'history':history}
        safe_torch_save(a.out/'last.pt', record)
        print(json.dumps(item, allow_nan=False), flush=True)
    (a.out/'history.json').write_text(json.dumps(history, indent=2, allow_nan=False))


def windows(total, size):
    """(context start, context length, number of prefix outputs to discard)."""
    if total < 2:
        raise ValueError('a video requires at least two observed frames')
    if not size:
        yield 0, total, 0
        return
    for start in range(0, total, size):
        count = min(size, total-start)
        if count == 1:
            # Use a real preceding frame to compute optical flow at a singleton tail.
            yield start-1, 2, 1
        else:
            yield start, count, 0


def aux_context(a):
    lr_model, _ = load_model(a.lr_au, 'lr-au', a.device)
    reader, _ = load_model(a.hr_au, 'hr-au', a.device)
    proposer, _ = load_model(a.proposal, 'proposal', a.device)
    if a.calibration:
        cal = json.loads(a.calibration.read_text())
        if cal['reader_sha256'] != digest(a.lr_au):
            raise ValueError('calibration and LR reader differ')
        if cal.get('multiplier') is not None and not 0 <= cal['multiplier'] < float('inf'):
            raise ValueError('invalid calibration multiplier')
    elif a.pilot_scale is not None:
        if not 0 <= a.pilot_scale < float('inf') or a.split not in ('train','dev'):
            raise ValueError('pilot scales are for training/development only')
        cal = None
    elif a.full_box:
        cal = None
    else:
        raise ValueError('select --calibration, --pilot-scale (train/dev), or --full-box (ablation)')
    return lr_model, reader, proposer, cal


def calibration_context(cal, row, ids, a, groups):
    if cal is None:
        return a.pilot_scale, 'full_range_ablation' if a.full_box else 'development_pilot'
    domain = (cal.get('dataset','disfa').casefold(), cal.get('protocol','blockmean4'))
    calibrated = {(domain[0], c['subject']) for c in cal['calibration']}
    if calibrated & groups or (row.dataset.casefold(), row.group) in calibrated:
        raise ValueError('a calibration group occurs in model training or in the evaluated clip')
    consecutive = all(right == left+1 for left,right in zip(ids,ids[1:]))
    if (domain != (row.dataset.casefold(),row.protocol) or len(ids) not in cal.get('calibration_lengths',[])
            or (domain[0]=='disfa' and not consecutive)):
        if not a.transfer_calibration:
            raise ValueError('dataset/protocol/window differs or is undocumented; use --transfer-calibration for exploratory transfer')
        return cal['multiplier'], 'transfer_without_coverage_claim'
    return cal['multiplier'], 'matched_calibration_domain'


def choose_rows(a, rows):
    return [r for r in rows if r.split == a.split and
            (not a.subject or r.subject == a.subject) and (not a.clip or r.clip == a.clip)]


def infer(a):
    rows, stamp = selected_data(a)
    rows = choose_rows(a, rows)
    if not rows:
        raise ValueError('no clips match the requested split and filters')
    if a.out.exists():
        raise FileExistsError('inference writes to a new run directory: '+str(a.out))
    method = a.mode
    learned = method in ('regional','uniform','dense_uniform')
    if not learned and (a.proposal or a.lr_au or a.hr_au or a.calibration or a.full_box or a.pilot_scale is not None):
        raise ValueError('reader/interval options apply only to refinement modes')
    base = load_basicvsr(a.base, device=a.device, backend=a.backend)
    groups = checkpoint_groups(a.base)
    aux = None
    hashes = {'base':digest(a.base)}
    if learned:
        for name in ('proposal','lr_au','hr_au'):
            path = getattr(a,name)
            if not path:
                raise ValueError('refined inference requires --proposal, --lr-au and --hr-au')
            hashes[name] = digest(path)
        dependencies = {'base_sha256': hashes['base'], 'reader_sha256': hashes['hr_au']}
        groups.update(checkpoint_groups(a.proposal, dependencies))
        groups.update(checkpoint_groups(a.lr_au))
        groups.update(checkpoint_groups(a.hr_au))
        aux = aux_context(a)
        if a.calibration:
            hashes['calibration'] = digest(a.calibration)
    for r in rows:
        check_holdout(r, groups)
    config = cfg(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        dest = Path(tmp)/'run'
        dest.mkdir()
        index = []
        for i, row in enumerate(rows):
            op = observation_for(row.protocol, a.observation) if method != 'base' else 'none'
            case = dest / f'{i:06d}'
            case.mkdir()
            output = None
            log = []
            for start, size, discard in windows(row.length, a.frames):
                began = time.monotonic()
                lr, _, ids = read_sample(row, need_hr=False, start=start, length=size)
                raw = initial(base, lr, a.device)
                item = dict(context_first=ids[0], context_last=ids[-1], context_count=size, discarded_prefix=discard)
                if method == 'base':
                    frames = raw
                elif method == 'projected':
                    frames = project_observation(raw, lr, 4, op)
                else:
                    lr_au, reader, proposer, cal = aux
                    q, scope = calibration_context(cal, row, ids, a, groups)
                    box = intervals(lr_au, lr, q, a.device)
                    mouth, brow = read_masks(row, start, size)
                    result = restore_clip(raw, lr, box, reader, proposer, protocol=row.protocol,
                        observation_model=op, device=a.device, config=config, mode=method,
                        mouth_mask=mouth, brow_mask=brow)
                    frames = result.frames
                    item.update(calibration_scope=scope, au_multiplier=q, action_calls=result.action_calls, rounds=result.history,
                                stop_reason=result.stop_reason, uniform_fallback=(method=='regional' and mouth is None))
                if output is None:
                    output = np.lib.format.open_memmap(case/'frames.npy', mode='w+', dtype=frames.dtype,
                                                       shape=(row.length,*frames.shape[1:]))
                if not np.isfinite(frames).all() or frames.shape != raw.shape:
                    raise ValueError(f'{row.clip}: invalid returned reconstruction')
                output[start+discard:start+size] = frames[discard:]
                item['seconds'] = time.monotonic()-began
                log.append(item)
            output.flush()
            del output
            (case/'trace.json').write_text(json.dumps(dict(dataset=row.dataset,subject=row.subject,
                clip=row.clip, source=row.source, fold=row.fold, split=row.split, protocol=row.protocol,
                observation_model=op, frame_ids=list(row.frame_ids), windows=log), indent=2, allow_nan=False))
            index.append(dict(dataset=row.dataset,subject=row.subject,source=row.source,clip=row.clip,
                              split=row.split,fold=row.fold,protocol=row.protocol,method=method,
                              output=f'{case.name}/frames.npy', trace=f'{case.name}/trace.json'))
        table(dest/'index.csv', index)
        (dest/'run.json').write_text(json.dumps(dict(manifest_sha256=stamp, models=hashes, mode=method,
            config=asdict(config), frames_per_window=a.frames, device=a.device, float_range=[0,1],
            basicvsr_backend=a.backend,
            observation_requested=a.observation, transfer_calibration=a.transfer_calibration,
            full_box=a.full_box, pilot_scale=a.pilot_scale), indent=2))
        dest.rename(a.out)
    print(f'{len(rows)} clips saved to {a.out}', flush=True)


def table(path, records):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def evaluate(a):
    rows, stamp = selected_data(a)
    lookup = {(r.dataset,r.group,r.clip,r.protocol,r.split,r.fold):r for r in rows}
    run = json.loads((a.run/'run.json').read_text())
    if run['manifest_sha256'] != stamp:
        raise ValueError('evaluation must use the source manifest(s) from this inference run')
    scores, skipped = [], []
    grouped = {}
    with (a.run/'index.csv').open(newline='') as stream:
        records = list(csv.DictReader(stream))
    for record in records:
        key = (record['dataset'],record['subject'] or record['source'],record['clip'],
               record['protocol'],record['split'],record['fold'])
        if key not in lookup:
            raise ValueError(f'run entry not found in selected manifest: {key}')
        row = lookup[key]
        if row.hr is None:
            skipped.append(dict(record, reason='no_paired_hr'))
            continue
        trace = json.loads((a.run/record['trace']).read_text())
        if tuple(trace['frame_ids']) != row.frame_ids:
            raise ValueError(f'{row.clip}: source and scored frame IDs differ')
        pred = np.load(a.run/record['output'], mmap_mode='r', allow_pickle=False)
        if pred.shape[0] != row.length:
            raise ValueError('output sequence length changed')
        total, count = 0., 0
        for start in range(0, row.length, 8):
            length = min(8,row.length-start)
            _, hr, _ = read_sample(row, need_hr=True, start=start, length=length)
            x = pred[start:start+length]
            if x.shape != hr.shape or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
                raise ValueError('invalid prediction/reference geometry, range or values')
            total += np.square(np.subtract(x,hr,dtype=np.float64)).sum().item()
            count += hr.size
        mse = total/count
        scores.append(dict(dataset=row.dataset,protocol=row.protocol,split=row.split,fold=row.fold,
                           subject=row.subject,source=row.source,clip=row.clip,frames=row.length,
                           mse_rgb=mse,psnr_rgb_db=psnr(mse)))
        group = (row.dataset,row.protocol,row.split,row.fold)
        grouped.setdefault(group,{}).setdefault(row.group,[]).append(mse)
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        dest = Path(tmp)/'report'
        dest.mkdir()
        if scores:
            table(dest/'clips.csv', scores)
            summary = []
            for key, subjects in grouped.items():
                mse = float(np.mean([np.mean(values) for values in subjects.values()]))
                summary.append(dict(dataset=key[0],protocol=key[1],split=key[2],fold=key[3],
                                    groups=len(subjects),clips=sum(map(len,subjects.values())),
                                    group_balanced_mse_rgb=mse,psnr_of_group_balanced_mse_db=psnr(mse)))
            table(dest/'summary.csv', summary)
        if skipped:
            table(dest/'unpaired.csv', skipped)
        dest.rename(a.out)
    print(f'{len(scores)} paired clips scored; {len(skipped)} without HR', flush=True)


def psnr(mse):
    return float(-10*np.log10(mse)) if mse else float('inf')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    t, m = sub.add_parser('train-base'), sub.add_parser('train-proposal')
    i, e = sub.add_parser('infer'), sub.add_parser('evaluate')
    for s in (t,m,i,e):
        s.add_argument('manifest',type=Path)
        s.add_argument('out',type=Path,help='new output directory')
        s.add_argument('--add-manifest',type=Path, action='append', default=[])
        s.add_argument('--dataset',action='append',help='select dataset (repeatable)')
    for s in (t,m,i):
        s.add_argument('--backend', choices=['upstream','compact'], default='compact',
                       help='upstream uses the full pinned BasicSR registry; compact runs the portable core')
        s.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
        s.add_argument('--frames',type=int,default=16,
                       help='frames per training/inference window; 0 uses whole clips')
    for s in (t,m):
        s.add_argument('--epochs',type=int,required=True,help='total target epoch count')
        s.add_argument('--rate',type=float,default=1e-4)
        s.add_argument('--seed',type=int,default=17)
        s.add_argument('--resume',type=Path,help='continue our last.pt in a new output directory')
    t.add_argument('--pretrained',type=Path,help='strict BasicSR x4 BasicVSR checkpoint')
    t.add_argument('--features',type=int,default=64,help='fresh model channels')
    t.add_argument('--blocks',type=int,default=15,help='fresh model residual blocks per direction')
    t.add_argument('--patch',type=int,default=0,help='train on this LR patch, 0 uses whole frame')
    for s in (m,i):
        s.add_argument('--base',type=Path,required=True)
        modes = ['regional','uniform','dense_uniform']
        s.add_argument('--mode',choices=(modes if s is m else ['base','projected']+modes),
                       default='regional' if s is m else 'base')
        s.add_argument('--observation',choices=['auto','block_mean','pixel_box'],default='auto')
        s.add_argument('--horizon',type=int,default=16)
        s.add_argument('--schedule',choices=('geometric','constant'),default='geometric',
                       help='geometric per-round caps or equal caps with the same finite-horizon total')
        s.add_argument('--decay',type=float,default=RefinementConfig.decay,
                       help='geometric decay, also used to match the constant control total')
        s.add_argument('--pixel-budget',type=float,default=RefinementConfig.pixel_budget)
        s.add_argument('--action-budget',type=float,default=RefinementConfig.action_budget)
        s.add_argument('--tau-pixel',type=float,default=RefinementConfig.tau_pixel,
                       help='remaining local pixel change threshold for stopping')
        s.add_argument('--tau-loss',type=float,default=RefinementConfig.tau_loss,
                       help='remaining action loss change threshold for stopping')
        s.add_argument('--beta',type=float,default=.001,help='development seed; lock on dev')
        s.add_argument('--dense-scales',type=int)
        s.add_argument('--disable-au12',action='store_true')
        s.add_argument('--fixed-depth',action='store_true')
        s.add_argument('--hr-au',type=Path)
    m.add_argument('--change-weight',type=float,default=1.)
    m.add_argument('--feature-weight',type=float,default=.01)
    m.add_argument('--train-rounds',type=int,default=1)
    b = m.add_mutually_exclusive_group(required=True)
    b.add_argument('--boxes',type=Path,help='training-only boxes from train.py crossfit')
    b.add_argument('--full-box',action='store_true',help='full-range AU ablation for paired datasets without AU labels')
    i.add_argument('--split',choices=['train','dev','calibration','test'],default='test')
    i.add_argument('--subject')
    i.add_argument('--clip')
    i.add_argument('--lr-au',type=Path)
    i.add_argument('--proposal',type=Path)
    refs = i.add_mutually_exclusive_group()
    refs.add_argument('--calibration',type=Path)
    refs.add_argument('--pilot-scale',type=float)
    refs.add_argument('--full-box',action='store_true')
    i.add_argument('--transfer-calibration',action='store_true',
                   help='explicitly apply external/other-window calibration without a coverage claim')
    e.add_argument('--run',type=Path,required=True)
    a = p.parse_args()
    if hasattr(a,'frames') and (a.frames < 0 or a.frames == 1):
        p.error('--frames must be 0 or at least 2')
    if a.command.startswith('train-'):
        train(a)
    elif a.command == 'infer':
        infer(a)
    else:
        evaluate(a)


if __name__ == '__main__':
    main()
