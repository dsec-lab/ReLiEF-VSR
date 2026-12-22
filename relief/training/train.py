"""Train separate AU readers, generate training-only provisional boxes, fit the first-round proposer."""
import argparse
import hashlib
import math
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from relief.data.clips import labels, manifest, one_per_subject, rgb
from relief.core.models import ActionReader, Proposer


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def paired_tensors(row, device):
    lr, hr, state = (rgb(row[k]) for k in ('lr', 'hr', 'x0'))
    t, c, h, w = lr.shape
    if hr.shape != (t, c, 4*h, 4*w) or state.shape != hr.shape:
        raise ValueError(f"{row['clip']}: inconsistent reference/reconstruction grid")
    for image in (hr, state):
        means = image.reshape(t, c, h, 4, w, 4).mean(axis=(3, 5))
        if not np.allclose(means, lr, atol=2e-6, rtol=0):
            raise ValueError(f"{row['clip']}: reference or X0 disagrees with supplied LR")
    return [torch.from_numpy(x).to(device) for x in (lr, hr, state)]


def reader_data(row, kind, device):
    path = Path(row['lr' if kind == 'lr-au' else 'hr'])
    if kind == 'hr-au' and path.name == 'hr_u8.npy':
        codes = np.load(path, allow_pickle=False)
        if codes.dtype != np.uint8 or codes.shape != (16, 3, 512, 512):
            raise ValueError(f'{path}: invalid compact DISFA HR')
        frames = torch.from_numpy(codes.astype(np.float32) / 255).to(device)
    else:
        frames = torch.from_numpy(rgb(path)).to(device)
    target = torch.from_numpy(labels(row['au'], len(frames))).to(device)
    return frames, target


def fit_reader(rows, kind, epochs, rate, device, imagenet):
    model = ActionReader(kind == 'lr-au', imagenet).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    order = list(rows)
    model.fit_history = []
    for epoch in range(epochs):
        model.train()
        random.shuffle(order)
        total = 0.0
        for row in order:
            frames, target = reader_data(row, kind, device)
            mask = torch.isfinite(target)
            prediction = model(frames)
            if kind == 'lr-au':
                mu, scale = (x[mask] for x in prediction)
                loss = ((mu - target[mask]).abs() / scale + scale.log()).mean()
            else:
                loss = F.l1_loss(prediction[mask], target[mask])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
        model.fit_history.append(total / len(order))
        print(f'{kind} epoch {epoch+1}/{epochs}, mean clip loss {model.fit_history[-1]:.6g}', flush=True)
    return model.eval()


@torch.inference_mode()
def score(model, row, device):
    frames, target = reader_data(row, 'lr-au', device)
    if not torch.isfinite(target).all():
        raise ValueError('calibration windows require complete annotations')
    mu, scale = model(frames)
    return ((mu - target).abs() / scale).max().item()


@torch.inference_mode()
def intervals(model, lr, multiplier, device):
    mu, scale = model(torch.from_numpy(lr).to(device))
    if multiplier is None:
        return np.stack((np.zeros(tuple(mu.shape), np.float32), np.ones(tuple(mu.shape), np.float32)))
    return torch.stack(((mu - multiplier * scale).clamp(0, 1),
                        (mu + multiplier * scale).clamp(0, 1))).cpu().numpy()


def crossfit(rows, args, out):
    people = sorted({r['subject'] for r in rows})
    if not 3 <= args.folds <= len(people):
        raise ValueError('crossfit needs at least three subject groups')
    random.Random(args.seed).shuffle(people)
    groups = [set(people[k::args.folds]) for k in range(args.folds)]
    audits = []
    for fold, held in enumerate(groups):
        width_subjects = groups[(fold+1) % len(groups)]
        fit = [r for r in rows if r['subject'] not in held | width_subjects]
        seed_all(args.seed + fold)
        model = fit_reader(fit, 'lr-au', args.epochs, args.rate, args.device, args.imagenet)
        width_rows = one_per_subject([r for r in rows if r['subject'] in width_subjects])
        # Provisional, training-only width. No coverage claim for this multiplier.
        scores = sorted(score(model, r, args.device) for r in width_rows)
        q = scores[math.ceil((1 - args.alpha)*len(scores))-1]
        for row in rows:
            if row['subject'] in held:
                path = out / row['subject']
                path.mkdir(exist_ok=True)
                np.save(path / (row['clip'] + '.npy'), intervals(model, rgb(row['lr']), q, args.device))
        audits.append(dict(fold=fold, train_loss=model.fit_history, fit=sorted({r['subject'] for r in fit}),
                           width=sorted(width_subjects), target=sorted(held), multiplier=q))
    return audits


def fit_proposer(rows, args):
    model = Proposer().to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate)
    extractor = None
    if args.feature_weight:
        from torchvision.models import VGG16_Weights, vgg16
        extractor = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].to(args.device).eval()
        extractor.requires_grad_(False)
    mean = torch.tensor([.485, .456, .406], device=args.device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=args.device)[None, :, None, None]

    def features(x):
        resized = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
        return extractor((resized-mean)/std)

    order = list(rows)
    model.fit_history = []
    for epoch in range(args.epochs):
        random.shuffle(order)
        total = 0.0
        for row in order:
            lr, hr, x0 = paired_tensors(row, args.device)
            box = np.load(args.boxes / row['subject'] / (row['clip']+'.npy'), allow_pickle=False)
            if (box.shape != (2, len(lr), 8) or not np.isfinite(box).all() or
                    box.min() < 0 or box.max() > 1 or np.any(box[0] > box[1])):
                raise ValueError(f"{row['clip']}: invalid training box")
            lo, hi = torch.as_tensor(box, device=args.device, dtype=lr.dtype)
            pred = (x0 + model(lr, x0, lo, hi)).clamp(0, 1)
            loss = F.l1_loss(pred, hr) + args.change_weight * F.l1_loss(pred.diff(dim=0), hr.diff(dim=0))
            if extractor is not None:
                with torch.no_grad():
                    ref_features = features(hr)
                loss = loss + args.feature_weight * F.l1_loss(features(pred), ref_features)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
        model.fit_history.append(total / len(order))
        print(f'proposal epoch {epoch+1}/{args.epochs}, mean clip loss {model.fit_history[-1]:.6g}', flush=True)
    return model.eval()


def train(args):
    import json
    rows = [r for r in manifest(args.manifest) if r['split'] == 'train']
    if not rows or args.epochs < 1 or args.rate <= 0 or not 0 < args.alpha < 1:
        raise ValueError('invalid training settings or no training subjects')
    if min(args.feature_weight, args.change_weight) < 0:
        raise ValueError('loss weights must be nonnegative')
    datasets = sorted({(r.get('dataset') or 'disfa').casefold() for r in rows})
    if len(datasets) != 1:
        raise ValueError('use a single AU-annotated dataset per reader/crossfit run')
    if args.stage == 'proposal' and args.boxes is None:
        raise ValueError('proposal warm-up requires --boxes from crossfit')
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    meta = dict(stage=args.stage, manifest_hash=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                subjects=sorted({r['subject'] for r in rows}), epochs=args.epochs, rate=args.rate,
                dataset=datasets[0],
                seed=args.seed, imagenet=args.imagenet, feature_weight=args.feature_weight,
                change_weight=args.change_weight, alpha=args.alpha, torch_version=str(torch.__version__))
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        if args.stage == 'crossfit':
            out = Path(temp) / 'boxes'
            out.mkdir()
            meta['groups'] = crossfit(rows, args, out)
            (out / 'crossfit.json').write_text(json.dumps(meta, indent=2))
            out.rename(args.out)
        else:
            if args.stage == 'proposal':
                audit = json.loads((args.boxes / 'crossfit.json').read_text())
                if audit['manifest_hash'] != meta['manifest_hash'] or audit['subjects'] != meta['subjects']:
                    raise ValueError('crossfit boxes and training manifest differ')
                model = fit_proposer(rows, args)
            else:
                model = fit_reader(rows, args.stage, args.epochs, args.rate, args.device, args.imagenet)
            meta['train_loss_by_epoch'] = model.fit_history
            tmp = Path(temp) / 'ckpt.pt'
            torch.save({'model': model.state_dict(), 'meta': meta}, tmp)
            os.link(tmp, args.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['lr-au', 'hr-au', 'crossfit', 'proposal'])
    p.add_argument('manifest', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs', type=int, required=True)
    p.add_argument('--rate', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--imagenet', action='store_true', help='initialize AU encoders from official torchvision weights')
    p.add_argument('--folds', type=int, default=3)
    p.add_argument('--alpha', type=float, default=.1)
    p.add_argument('--boxes', type=Path)
    p.add_argument('--feature-weight', type=float, default=.01)
    p.add_argument('--change-weight', type=float, default=1.)
    train(p.parse_args())
