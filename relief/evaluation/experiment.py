"""Project raw KEEP frames, calibrate the frozen LR reader and run paired restoration policies."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from relief.data.clips import AUS, labels, manifest, one_per_subject, rgb
from relief.core.models import Proposer
from relief.core.temporal_au import make_reader
from relief.core.relief_vsr_core import RefinementConfig, project_blocks, refine
from relief.training.train import intervals, score


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def load_model(path, kind, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['meta']['stage'] != kind:
        raise ValueError(f'expected {kind} checkpoint at {path}')
    model = Proposer() if kind == 'proposal' else make_reader(
        kind, state['meta'].get('architecture', 'frame'), scale_floor=state['meta'].get('scale_floor', 1e-4))
    model.load_state_dict(state['model'])
    meta = state['meta']
    subjects = meta.get('subjects', [group[1] for group in meta.get('groups', [])])
    return model.eval().to(device), set(subjects)


def fresh_file(path, writer):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        work = Path(temp) / path.name
        writer(work)
        os.link(work, path)


def calibrate(a):
    if not 0 < a.alpha < 1:
        raise ValueError('alpha must lie in (0,1)')
    model, trained = load_model(a.lr_au, 'lr-au', a.device)
    refs = one_per_subject([r for r in manifest(a.manifest) if r['split'] == 'calibration'])
    if any(r['subject'] in trained for r in refs):
        raise ValueError('a calibration subject occurs in reader training')
    scores = [score(model, row, a.device) for row in refs]
    rank = math.ceil((len(refs)+1)*(1-a.alpha))
    multiplier = sorted(scores)[rank-1] if rank <= len(refs) else None
    domains = sorted({((r.get('dataset') or 'disfa').lower(), r.get('protocol') or 'blockmean4') for r in refs})
    if len(domains) != 1:
        raise ValueError('calibrate a single dataset and observation protocol at a time')
    lengths = sorted({len(rgb(r['lr'])) for r in refs})
    data = dict(alpha=a.alpha, rank=rank, multiplier=multiplier, reader_sha256=digest(a.lr_au),
                dataset=domains[0][0], protocol=domains[0][1], calibration_lengths=lengths,
                calibration=[dict(subject=r['subject'], clip=r['clip'], score=s) for r,s in zip(refs, scores)])
    fresh_file(a.out, lambda p: p.write_text(json.dumps(data, indent=2, allow_nan=False)))


@torch.inference_mode()
def check_readers(a):
    lr_model, lr_trained = load_model(a.lr_au, 'lr-au', a.device)
    hr_model, hr_trained = load_model(a.hr_au, 'hr-au', a.device)
    rows = [r for r in manifest(a.manifest) if r['split'] == 'dev']
    if not rows or any(r['subject'] in lr_trained | hr_trained for r in rows):
        raise ValueError('a separate development split is required')
    records = []
    for row in rows:
        for key, model in [('lr', lr_model), ('hr', hr_model)]:
            image = rgb(row[key])
            target = labels(row['au'], len(image))
            out = model(torch.from_numpy(image).to(a.device))
            pred = (out[0] if key == 'lr' else out).cpu().numpy()
            for index, au in enumerate(AUS):
                truth = target[:, index]
                known = np.isfinite(truth)
                move = np.diff(truth)
                d_pred = np.diff(pred[:, index])
                rise, fall = move > 0, move < 0
                records.append(dict(subject=row['subject'], clip=row['clip'], reader=key, au=au,
                    labeled_frames=int(known.sum()),
                    absolute_error_sum_normalized=float(np.abs(pred[known, index]-truth[known]).sum()),
                    rises=int(rise.sum()), positive_on_rises=int((d_pred[rise] > 0).sum()),
                    falls=int(fall.sum()), negative_on_falls=int((d_pred[fall] < 0).sum())))
    def write(path):
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    fresh_file(a.out, write)


@torch.inference_mode()
def restore(a):
    rows = [r for r in manifest(a.manifest) if r['subject'] == a.subject and r['clip'] == a.clip]
    if len(rows) != 1:
        raise ValueError('select an existing subject and clip')
    row = rows[0]
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.pilot_scale is not None and (row['split'] not in ('dev','train') or
            not math.isfinite(a.pilot_scale) or a.pilot_scale < 0):
        raise ValueError('pilot-scale is for train/dev only and must be finite and nonnegative')
    lr_au, lr_trained = load_model(a.lr_au, 'lr-au', a.device)
    reader, f_trained = load_model(a.hr_au, 'hr-au', a.device)
    proposal, p_trained = load_model(a.proposal, 'proposal', a.device)
    trained = lr_trained | f_trained | p_trained
    if row['split'] != 'train' and row['subject'] in trained:
        raise ValueError('evaluation subject occurs in training')
    if a.calibration:
        cal = json.loads(a.calibration.read_text())
        calibrated = {c['subject'] for c in cal['calibration']}
        if (cal['reader_sha256'] != digest(a.lr_au) or trained & calibrated or
                row['subject'] in calibrated):
            raise ValueError('incompatible calibration file or subject overlap')
        q = cal['multiplier']
    else:
        q = a.pilot_scale
    lr, raw = rgb(row['lr']), rgb(row['raw'])
    if lr.shape[0] != raw.shape[0]:
        raise ValueError('raw restoration and LR clip have different frame counts')
    lo, hi = intervals(lr_au, lr, q, a.device)
    t_lr, t_lo, t_hi = [torch.from_numpy(x).to(a.device) for x in (lr, lo, hi)]

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=a.device)

    def residual(x, k):
        return proposal(t_lr, tensor(x), t_lo, t_hi).cpu().numpy()

    def actions(x):
        return reader(tensor(x)).cpu().numpy()

    mouth, brow = [np.load(row[k], allow_pickle=False) if row.get(k) else None
                   for k in ('mouth', 'brow_mask')]
    config = RefinementConfig(beta=a.beta, horizon=a.horizon, dense_scales=a.dense_scales,
                              early_stop=not a.fixed_depth,
                              use_au12=not a.disable_au12)
    start = time.monotonic()
    result = refine(raw, lr, lo, hi, actions, residual, mouth, brow, mode=a.mode, config=config)
    elapsed = time.monotonic() - start
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as temp:
        dest = Path(temp) / 'result'
        dest.mkdir()
        np.save(dest / 'frames.npy', result.frames)
        if a.save_first:
            x0 = project_blocks(raw, lr)
            np.save(dest / 'full_first.npy', project_blocks(x0 + residual(x0, 0), lr))
        info = dict(subject=a.subject, clip=a.clip, split=row['split'], requested_mode=a.mode,
                    fallback_to_uniform=(a.mode=='regional' and mouth is None), config=asdict(config),
                    multiplier=q, calibration_sha256=digest(a.calibration) if a.calibration else None,
                    stop_reason=result.stop_reason, action_calls=result.action_calls,
                    seconds_selector=elapsed, device=a.device, rounds=result.history,
                    models={k:digest(getattr(a, k)) for k in ('lr_au','hr_au','proposal')})
        (dest / 'trace.json').write_text(json.dumps(info, indent=2, allow_nan=False))
        dest.rename(a.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    proj = sub.add_parser('project')
    proj.add_argument('raw', type=Path)
    proj.add_argument('lr', type=Path)
    proj.add_argument('out', type=Path)
    cal = sub.add_parser('calibrate')
    dev = sub.add_parser('check-readers')
    dev.add_argument('--hr-au', type=Path, required=True)
    run = sub.add_parser('restore')
    for s in (cal, run, dev):
        s.add_argument('manifest', type=Path)
        s.add_argument('out', type=Path)
        s.add_argument('--lr-au', type=Path, required=True)
        s.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    cal.add_argument('--alpha', type=float, default=.1)
    run.add_argument('--hr-au', type=Path, required=True)
    run.add_argument('--proposal', type=Path, required=True)
    run.add_argument('--subject', required=True)
    run.add_argument('--clip', required=True)
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument('--calibration', type=Path)
    group.add_argument('--pilot-scale', type=float, help='provisional multiplier on train/dev clips')
    run.add_argument('--mode', choices=['regional', 'uniform', 'dense_uniform'], default='regional')
    run.add_argument('--beta', type=float, required=True)
    run.add_argument('--horizon', type=int, default=16)
    run.add_argument('--dense-scales', type=int, help='dense uniform candidate count selected on dev')
    run.add_argument('--disable-au12', action='store_true')
    run.add_argument('--fixed-depth', action='store_true', help='disable tail stopping; stalls still terminate')
    run.add_argument('--save-first', action='store_true', help='also save the unguarded full first proposal')
    a = p.parse_args()
    if a.cmd == 'project':
        if a.out.suffix != '.npy':
            p.error('projection output must have .npy suffix')
        fresh_file(a.out, lambda path: np.save(path, project_blocks(rgb(a.raw), rgb(a.lr)).astype(np.float32)))
    elif a.cmd == 'calibrate':
        calibrate(a)
    elif a.cmd == 'check-readers':
        check_readers(a)
    else:
        restore(a)


if __name__ == '__main__':
    main()
