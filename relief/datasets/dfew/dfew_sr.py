"""Train and score the pixel-only ReLiEF refiner on a prepared DFEW fold."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from relief.core.basicvsr_backbone import load_basicvsr
from relief.training.basicvsr_run import safe_torch_save, table, windows
from relief.evaluation.experiment import digest
from relief.core.models import Proposer
from relief.datasets.dfew.prepare_dfew import frame_paths, load_pair
from relief.training.train import seed_all
from relief.datasets.vfhq.vfhq_external_score import new_directory, png
from relief.datasets.vfhq.vfhq_pixel_run import Settings, STAGE as VFHQ_STAGE, base_state, write_json
from relief.core.vfhq_pixel_step import pixel_step

STAGE = 'dfew-mean4-rgb8-pixel-v1'
CONDITIONS = ('lr', 'basicvsr', 'relief')


def load_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r['fold'] for r in rows}) != 1:
        raise ValueError('expected one nonempty DFEW fold per manifest')
    if {r['split'] for r in rows} != {'train', 'dev', 'test'}:
        raise ValueError('manifest must contain disjoint train/dev/test splits')
    ids, dirs = set(), set()
    for row in rows:
        key = row['clip_id']
        folder = Path(row['frames_dir']).resolve()
        if not re.fullmatch(r'[0-9]{5}', key) or key in ids or folder in dirs:
            raise ValueError(f'{key}: invalid or repeated clip ID/frame directory')
        ids.add(key)
        dirs.add(folder)
    return rows


def select(rows, split, limit=0, seed=42):
    subset = [r for r in rows if r['split'] == split]
    if limit:
        subset.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['clip_id']}".encode()).digest())
        subset = subset[:limit]
    return sorted(subset, key=lambda r: r['clip_id'])


def q8(image):
    return (image * 255).round().clamp(0, 255).to(torch.uint8)


def clip_frames(row):
    paths = frame_paths(Path(row['frames_dir']))
    if len(paths) < 2 or (row.get('n_frames') and len(paths) != int(row['n_frames'])):
        raise ValueError(f"{row['clip_id']}: invalid number of source frames or changed manifest")
    return paths


def tensors(paths, device):
    low, ref = load_pair(paths)
    low = q8(torch.from_numpy(np.ascontiguousarray(low)).to(device)).float().div_(255)
    ref = q8(torch.from_numpy(np.ascontiguousarray(ref)).to(device)).float().div_(255)
    if tuple(low.shape[1:]) != (3, 56, 56) or tuple(ref.shape[1:]) != (3, 224, 224):
        raise ValueError('DFEW experiment expects aligned 224x224 RGB crops and controlled 56x56 inputs')
    return low.unsqueeze(0), ref


def train_clip(base, model, optimizer, row, cfg, rng, device):
    paths = clip_frames(row)
    n = min(len(paths), cfg.frames)
    start = rng.randrange(len(paths)-n+1)
    low, ref = tensors(paths[start:start+n], device)
    current = base_state(base, low)
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.
    for cap in cfg.caps(cfg.schedule):
        current = pixel_step(model, current, low, cap)
        loss = F.mse_loss(current[0], ref) / cfg.rounds
        if not torch.isfinite(loss):
            raise ValueError(f"{row['clip_id']}: nonfinite train loss")
        loss.backward()
        loss_sum += loss.item()
        current = current.detach()
    optimizer.step()
    return loss_sum


def save_rgb(path, frame):
    Image.fromarray(frame.permute(1, 2, 0).contiguous().cpu().numpy()).save(path, compress_level=1)


@torch.inference_mode()
def evaluate(rows, cfg, base, model, device, export=None):
    scores = []
    lengths = {}
    for row in rows:
        clip = row['clip_id']
        paths = clip_frames(row)
        lengths[clip] = len(paths)
        if export:
            for name in (*CONDITIONS, 'lr_native', 'ref'):
                (export / name / clip).mkdir(parents=True)
        sums = dict.fromkeys(CONDITIONS, 0.)
        pixels, frames, attempts, attenuated = 0, 0, 0, 0
        for start, n, skip in windows(len(paths), cfg.frames):
            low, ref = tensors(paths[start:start+n], device)
            initial = base_state(base, low)
            current = initial
            for cap in cfg.caps(cfg.schedule):
                current, scale = pixel_step(model, current, low, cap, return_scale=True)
                if cap is not None:
                    attempts += 1
                    attenuated += int(scale.item() < 1)
            enlarged = F.interpolate(low[0, skip:], size=ref.shape[-2:], mode='bicubic', align_corners=False)
            encoded = {'lr': q8(enlarged), 'basicvsr': q8(initial[0, skip:]),
                       'relief': q8(current[0, skip:]), 'ref': q8(ref[skip:])}
            reference = encoded['ref'].double()
            for name in CONDITIONS:
                sums[name] += (encoded[name].double()-reference).square().sum().item()
            pixels += reference.numel()
            frames += len(reference)
            if export:
                encoded['lr_native'] = q8(low[0, skip:])
                for name, batch in encoded.items():
                    for idx, frame in enumerate(batch, start=start+skip):
                        save_rgb(export / name / clip / f'{idx:08d}.png', frame)
        if frames != len(paths):
            raise ValueError(f'{clip}: scored {frames}/{len(paths)} frames')
        for name in CONDITIONS:
            scores.append(dict(clip_id=clip, method=name, frames=frames,
                               mse_rgb=sums[name] / (pixels * 255**2),
                               cap_attempts=attempts if name == 'relief' else 0,
                               cap_binding=attenuated if name == 'relief' else 0))
    return scores, lengths


def summary(scores):
    result = []
    for name in dict.fromkeys(r['method'] for r in scores):
        items = [r for r in scores if r['method'] == name]
        mse = math.fsum(float(r['mse_rgb']) for r in items) / len(items)
        result.append(dict(method=name, clips=len(items), frames=sum(int(r['frames']) for r in items),
                           clip_balanced_mse_rgb=mse,
                           psnr_of_clip_balanced_mse_db=-10*math.log10(mse) if mse else float('inf'),
                           cap_attempts=sum(int(r['cap_attempts']) for r in items),
                           cap_binding=sum(int(r['cap_binding']) for r in items)))
    return result


def train(a):
    rows = load_rows(a.manifest)
    cfg = Settings(epochs=a.epochs, frames=a.frames, rounds=a.rounds, lr=a.lr, seed=a.seed,
                   width=a.width, patch=0, budget=a.budget, rho=a.rho,
                   schedule=a.schedule, base_context='full', supervision='accepted')
    if min(a.max_train_clips, a.max_dev_clips) < 0:
        raise ValueError('subset limits must be nonnegative')
    fit = select(rows, 'train', a.max_train_clips, cfg.seed)
    dev = select(rows, 'dev', a.max_dev_clips, cfg.seed)
    seed_all(cfg.seed)
    rng = random.Random(cfg.seed)
    base_hash = digest(a.base)
    base = load_basicvsr(a.base, device=a.device, backend='upstream').eval().requires_grad_(False)
    model = Proposer(cfg.width).to(a.device)
    if a.init_vfhq:
        init = torch.load(a.init_vfhq, weights_only=True, map_location='cpu')
        old = init['meta']
        if old.get('stage') != VFHQ_STAGE or old.get('base_sha256') != base_hash:
            raise ValueError('initialization requires a VFHQ pixel refiner trained with the same BasicVSR weights')
        if old['settings'].get('width', 64) != cfg.width:
            raise ValueError('initial checkpoint width differs from --width')
        model.load_state_dict(init['model'], strict=True)
    else:
        torch.nn.init.zeros_(model.out.weight)
        torch.nn.init.zeros_(model.out.bias)
    meta = dict(stage=STAGE, settings=asdict(cfg), fold=rows[0]['fold'], manifest_sha256=digest(a.manifest),
                base_sha256=base_hash, init_vfhq_sha256=digest(a.init_vfhq) if a.init_vfhq else None,
                max_train_clips=a.max_train_clips, max_dev_clips=a.max_dev_clips, train_clips=len(fit),
                dev_clips=len(dev), seed=cfg.seed, input='mean4-rgb8', selection='min RGB8 mean-clip dev MSE')
    if rows[0].get('reference_preprocessing'):
        meta['reference_preprocessing'] = rows[0]['reference_preprocessing']
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(a.out / 'run.json', meta)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    best = math.inf
    for epoch in range(1, cfg.epochs+1):
        model.train()
        rng.shuffle(fit)
        losses = []
        for i, row in enumerate(fit, 1):
            losses.append(train_clip(base, model, optimizer, row, cfg, rng, a.device))
            if i % 100 == 0:
                print(f'epoch={epoch} clips={i}/{len(fit)}', flush=True)
        model.eval()
        stats, _ = evaluate(dev, cfg, base, model, a.device)
        summaries = {r['method']:r for r in summary(stats)}
        mse = summaries['relief']['clip_balanced_mse_rgb']
        log = dict(epoch=epoch, train_mse=math.fsum(losses)/len(losses), dev_mse=mse,
                   dev_base_mse=summaries['basicvsr']['clip_balanced_mse_rgb'])
        if mse < best:
            best = mse
            safe_torch_save(a.out/'best.pt', dict(model=model.state_dict(), meta=meta, epoch=epoch, dev_mse=mse))
            table(a.out/'best_dev_clips.csv', stats)
        print(json.dumps(log), flush=True)
        with (a.out / 'history.jsonl').open('a', encoding='utf-8') as stream:
            print(json.dumps(log), file=stream)


def run_eval(a):
    if a.max_clips < 0 or (a.max_clips and a.split != 'dev'):
        raise ValueError('--max-clips is a validation-only subset; test always evaluates the complete official fold')
    rows = load_rows(a.manifest)
    payload = torch.load(a.checkpoint, weights_only=True, map_location='cpu')
    meta = payload['meta']
    if (meta.get('stage'), meta.get('manifest_sha256'), meta.get('base_sha256')) != (
            STAGE, digest(a.manifest), digest(a.base)):
        raise ValueError('checkpoint stage, official fold manifest or BasicVSR weights differ from training')
    cfg = Settings(**meta['settings'])
    model = Proposer(cfg.width).to(a.device).eval()
    model.load_state_dict(payload['model'], strict=True)
    base = load_basicvsr(a.base, device=a.device, backend='upstream').eval().requires_grad_(False)
    with new_directory(a.out) as ready:
        selected = select(rows, a.split, a.max_clips, cfg.seed)
        scores, lengths = evaluate(selected, cfg, base, model, a.device, ready if a.export else None)
        results = summary(scores)
        info = dict(meta, split=a.split, checkpoint_sha256=digest(a.checkpoint),
                    epoch=payload['epoch'], reference_hw=[224,224], lr_hw=[56,56],
                    reference='aligned source after prepare_dfew preprocessing', clip_lengths=lengths,
                    pixel_precision='rgb8', saved_pngs=a.export, evaluation_limit=a.max_clips)
        table(ready/'per_clip.csv', scores)
        table(ready/'summary.csv', results)
        write_json(ready/'run.json', info)
    for r in results:
        print(f"{r['method']}: {r['psnr_of_clip_balanced_mse_db']:.6f} dB ({r['clips']} clips)")


def score_external(a):
    label, sep, path = a.external.partition('=')
    if not sep or not label.strip() or label.strip() != label or label in CONDITIONS:
        raise ValueError('--external requires a unique NAME=folder')
    pred = Path(path)
    info = json.loads((a.native/'run.json').read_text())
    if (info['stage'], info['manifest_sha256'], info['saved_pngs']) != (STAGE, digest(a.manifest), True):
        raise ValueError('provide the matched native evaluate --export output')
    provenance = pred.with_name(pred.name + '.run.json')
    if label.casefold() == 'dicface' or provenance.is_file():
        evidence = json.loads(provenance.read_text())
        if evidence.get('native_sha256') != digest(a.native/'run.json') or evidence.get('method') != label:
            raise ValueError(f'{pred}: external model or native LR export differs from provenance')
    rows = select(load_rows(a.manifest), info['split'], info.get('evaluation_limit', 0), info['seed'])
    ids = {r['clip_id'] for r in rows}
    if set(info['clip_lengths']) != ids or {p.name for p in pred.iterdir()} != ids:
        raise ValueError('external prediction tree and exported roster must match the full split')
    with (a.native/'per_clip.csv').open() as f:
        scores = list(csv.DictReader(f))
    if (len(scores) != len(ids)*len(CONDITIONS) or
        {(r['clip_id'],r['method']) for r in scores} != {(clip,m) for clip in ids for m in CONDITIONS}):
        raise ValueError('incomplete native metric table')
    for row in rows:
        clip = row['clip_id']
        n = len(clip_frames(row))
        expected = [f'{i:08d}.png' for i in range(n)]
        if n != info['clip_lengths'][clip] or {p.name for p in (pred/clip).iterdir()} != set(expected):
            raise ValueError(f'{clip}: external predictions differ from exported frames')
        total = 0.
        for filename in expected:
            planes = []
            for image_path in (pred/clip/filename, a.native/'ref'/clip/filename):
                frame = png(image_path, image_path.read_bytes(), decode=True)
                if frame.shape != (3, 224, 224):
                    raise ValueError(f'{image_path}: expected aligned 224x224 RGB8 frame')
                planes.append(np.rint(frame * 255).astype(np.float64))
            total += np.square(planes[0] - planes[1]).sum()
        scores.append(dict(clip_id=clip, method=label, frames=n, mse_rgb=total/(n*224*224*3*255**2),
                           cap_attempts=0, cap_binding=0))
    with new_directory(a.out) as ready:
        table(ready/'per_clip.csv',scores)
        results = summary(scores)
        table(ready/'summary.csv',results)
        write_json(ready/'run.json',dict(info, external=label, predictions=str(pred.resolve()),
                                          external_provenance_sha256=digest(provenance) if provenance.is_file() else None,
                                          native_metadata_sha256=digest(a.native/'run.json')))
    for r in results:
        print(f"{r['method']}: {r['psnr_of_clip_balanced_mse_db']:.6f} dB ({r['clips']} clips)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    fit = sub.add_parser('train', help='fit the ReLiEF pixel refiner, selecting on inner dev clips')
    ev = sub.add_parser('evaluate', help='evaluate and optionally export aligned ordinal PNGs')
    for s in (fit,ev):
        s.add_argument('manifest', type=Path)
        s.add_argument('out', type=Path)
        s.add_argument('--base', type=Path, required=True)
        s.add_argument('--device', default='cuda')
    fit.add_argument('--init-vfhq', type=Path)
    fit.add_argument('--epochs', type=int, default=5)
    fit.add_argument('--frames', type=int, default=7)
    fit.add_argument('--rounds', type=int, default=3)
    fit.add_argument('--width', type=int, choices=(64,320), default=64)
    fit.add_argument('--lr', type=float, default=1.e-4)
    fit.add_argument('--seed', type=int, default=42)
    fit.add_argument('--budget', type=float, default=.08)
    fit.add_argument('--rho', type=float, default=.5)
    fit.add_argument('--schedule', choices=('capped','uncapped'), default='capped')
    fit.add_argument('--max-train-clips', type=int, default=0)
    fit.add_argument('--max-dev-clips', type=int, default=0)
    ev.add_argument('--checkpoint', type=Path, required=True)
    ev.add_argument('--split', choices=('dev','test'), default='test')
    ev.add_argument('--export', action='store_true')
    ev.add_argument('--max-clips', type=int, default=0, help='deterministic dev-only subset; zero selects all')
    ext = sub.add_parser('score', help='score external ordinal RGB8 PNGs against the saved reference')
    ext.add_argument('manifest', type=Path)
    ext.add_argument('native', type=Path)
    ext.add_argument('--external', required=True)
    ext.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'output already exists: {args.out}')
    {'train':train, 'evaluate':run_eval, 'score':score_external}[args.action](args)


if __name__ == '__main__':
    main()
