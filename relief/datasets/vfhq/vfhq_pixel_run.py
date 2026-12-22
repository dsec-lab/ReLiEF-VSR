"""Train and test a pixel-only uniform residual on a source-disjoint VFHQ blind x4 split."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import tempfile

import torch
from torch.nn import functional as F

from relief.core.basicvsr_backbone import load_basicvsr
from relief.training.basicvsr_run import (check_holdout, checkpoint_groups, safe_torch_save, table, to_tensor,
                          train_group_ids, training_pair, windows)
from relief.evaluation.compare import measure, psnr
from relief.evaluation.experiment import digest
from relief.core.models import Proposer
from relief.training.train import seed_all
from relief.core.vfhq_pixel_step import pixel_step
from relief.datasets.vfhq.vfhq_source_split import source_video
from relief.data.video_data import load_samples, read_sample


BASE = 'BasicVSR'
STAGE = 'vfhq-blind4-pixel-v1'
SELECTION = 'minimum full-dev group-balanced RGB MSE; earliest epoch on ties'


@dataclass(frozen=True)
class Settings:
    epochs: int
    frames: int
    rounds: int
    patch: int
    lr: float
    budget: float
    rho: float
    seed: int
    schedule: str
    base_context: str = 'patch'
    supervision: str = 'accepted'
    width: int = 64

    def __post_init__(self):
        if self.frames < 2 or self.rounds < 1 or self.epochs < 1:
            raise ValueError('frames must be >=2, and epochs and rounds must be positive')
        if self.patch != 0 and self.patch <= 32:
            raise ValueError('training patch must be 0 (full image) or at least 33 LR pixels')
        if not (math.isfinite(self.lr) and self.lr > 0 and math.isfinite(self.budget)
                and self.budget > 0 and 0 < self.rho < 1):
            raise ValueError('require finite positive learning rate and budget, and 0 < rho < 1')
        if self.schedule not in ('capped', 'uncapped'):
            raise ValueError('unknown pixel schedule')
        if self.base_context not in ('patch', 'full'):
            raise ValueError('unknown backbone training context')
        if self.supervision not in ('accepted', 'proposal'):
            raise ValueError('unknown training supervision')
        if self.width not in (64, 320):
            raise ValueError('refiner width must be 64 or 320')
        if not 0 <= self.seed < 2**32:
            raise ValueError('seed must be a nonnegative 32-bit integer')

    def caps(self, schedule):
        if schedule == 'uncapped':
            return [None] * self.rounds
        return [(1 - self.rho) * self.budget * self.rho**k for k in range(self.rounds)]


def split_rows(manifest):
    splits = defaultdict(list)
    source_groups = {}
    for row in load_samples(manifest):
        if (row.dataset, row.protocol) != ('vfhq-custom', 'blind4') or row.subject or row.hr is None:
            raise ValueError('expected paired vfhq-custom blind4 data from vfhq_source_split.py')
        video = source_video(row.clip)
        if row.source_row.get('source_video') != video or not row.source_row.get('source'):
            raise ValueError(f'{row.clip}: missing or inconsistent source video or group')
        if source_groups.setdefault(video, row.group) != row.group:
            raise ValueError(f'{video}: clips from a source video must share one group')
        splits[row.split].append(row)
    if set(splits) != {'train', 'dev', 'test'}:
        raise ValueError('the custom manifest must contain train, dev and test splits')
    return splits


def frozen_backbone(path, device, holdouts):
    groups = checkpoint_groups(path)
    for row in holdouts:
        check_holdout(row, groups)
    return load_basicvsr(path, device=device, backend='upstream').requires_grad_(False)


@torch.no_grad()
def base_state(base, measurement):
    raw = base(measurement)
    if not torch.isfinite(raw).all():
        raise ValueError('nonfinite BasicVSR reconstruction')
    return raw.clamp_(0, 1)


def training_tensors(base, row, cfg, rng, device):
    # In both arms training_pair samples the temporal window first. The full
    # arm delays the identical two spatial draws until it has the whole window.
    patch = cfg.patch
    full_crop = cfg.base_context == 'full' and patch > 0
    _, low, high = training_pair(row, rng, cfg.frames, 0 if full_crop else patch)
    measurement = to_tensor(low, device).unsqueeze(0)
    if full_crop:
        h, w = low.shape[-2:]
        if patch > min(h, w):
            raise ValueError('LR training patch exceeds image size')
        top, left = rng.randrange(h - patch + 1), rng.randrange(w - patch + 1)
        ys, xs = slice(4*top, 4*(top+patch)), slice(4*left, 4*(left+patch))
        state = base_state(base, measurement)[..., ys, xs].contiguous()
        measurement = measurement[..., top:top+patch, left:left+patch].contiguous()
        high = high[..., ys, xs]
    else:
        state = base_state(base, measurement)
    return measurement, to_tensor(high, device).unsqueeze(0), state


def train_clip(proposer, base, optimizer, row, cfg, rng, device, counts=None):
    measurement, target, state = training_tensors(base, row, cfg, rng, device)
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    for cap in cfg.caps(cfg.schedule):
        if cfg.supervision == 'proposal':
            state, scale, prediction = pixel_step(proposer, state, measurement, cap,
                                                   return_scale=True, return_proposal=True)
        else:
            state, scale = pixel_step(proposer, state, measurement, cap, return_scale=True)
            prediction = state
        state = state.detach()
        loss = F.mse_loss(prediction, target) / cfg.rounds
        if not torch.isfinite(loss):
            raise ValueError(f'{row.clip}: nonfinite training loss')
        loss.backward()
        total += loss.item()
        if counts is not None and cap is not None:
            factor = scale.item()
            counts[0] += 1
            counts[1] += int(0 < factor < 1)
            counts[2] += int(factor == 0)
    optimizer.step()
    return total


def method_label(train_schedule, test_schedule):
    return f'pixel_train_{train_schedule}_test_{test_schedule}'


def cap_stats(attempts, attenuated, holds):
    return dict(cap_attempts=attempts, cap_attenuated=attenuated, cap_holds=holds,
                cap_binding_fraction=(attenuated + holds) / attempts if attempts else None)


def total_cap_stats(items):
    return cap_stats(*(sum(item[key] for item in items)
                       for key in ('cap_attempts', 'cap_attenuated', 'cap_holds')))


@torch.inference_mode()
def evaluate(rows, base, methods, frames, device, gan=None, rgb8=False):
    """Reuse a clipped backbone output across refiners. Score every target pixel exactly once."""
    clip_scores = []
    for row in rows:
        squares = defaultdict(float)
        counts = defaultdict(lambda: [0, 0, 0])
        pixels = 0
        scored = 0
        for start, length, skip in windows(row.length, frames):
            low, high, _ = read_sample(row, need_hr=True, start=start, length=length)
            measurement = to_tensor(low, device).unsqueeze(0)
            x0 = base_state(base, measurement)
            target = high[skip:]

            def accumulate(label, state):
                result = state[0, skip:].detach().cpu()
                if rgb8:
                    # Match RGB PNG prediction precision without encoding or altering the rollout.
                    result = result.mul(255).round().clamp(0, 255).div(255)
                result = result.numpy()
                metric = measure(target, result, None)['mse_rgb']
                if not math.isfinite(metric):
                    raise ValueError(f'{row.clip}/{label}: nonfinite RGB MSE')
                squares[label] += metric * target.size

            accumulate(BASE, x0)
            for label, (model, caps) in methods.items():
                state = x0
                for cap in caps:
                    if cap is None:
                        state = pixel_step(model, state, measurement, cap)
                    else:
                        state, selected = pixel_step(model, state, measurement, cap, return_scale=True)
                        scale = selected.item()  # Each scored window is one clip (B=1).
                        counter = counts[label]
                        counter[0] += 1
                        counter[1] += int(0 < scale < 1)
                        counter[2] += int(scale == 0)
                accumulate(label, state)
            if gan is not None:
                accumulate('BasicVSR-GAN', base_state(gan, measurement))
            pixels += target.size
            scored += len(target)
        if scored != row.length:
            raise RuntimeError(f'{row.clip}: evaluation windows did not cover all frames')
        for label, total in squares.items():
            mse = total / pixels
            clip_scores.append(dict(source=row.source, source_video=row.source_row['source_video'],
                                    clip=row.clip, frames=scored, method=label,
                                    mse_rgb=mse, psnr_rgb_db=psnr(mse), **cap_stats(*counts[label])))
    return clip_scores


def aggregate(clip_scores):
    clips = defaultdict(list)
    for item in clip_scores:
        clips[item['method'], item['source']].append(item)
    groups = []
    by_method = defaultdict(list)
    for (label, group), items in clips.items():
        mse = math.fsum(i['mse_rgb'] for i in items) / len(items)
        record = dict(method=label, source=group, clips=len(items),
                      frames=sum(i['frames'] for i in items), mse_rgb=mse,
                      psnr_of_mean_mse_db=psnr(mse), **total_cap_stats(items))
        groups.append(record)
        by_method[label].append(record)

    summary = {}
    for label, items in by_method.items():
        mse = math.fsum(i['mse_rgb'] for i in items) / len(items)
        summary[label] = dict(method=label, groups=len(items), clips=sum(i['clips'] for i in items),
                              frames=sum(i['frames'] for i in items), group_balanced_mse_rgb=mse,
                              psnr_of_group_balanced_mse_db=psnr(mse), **total_cap_stats(items))
    baseline = summary[BASE]
    for item in summary.values():
        item['delta_mse_vs_basicvsr'] = item['group_balanced_mse_rgb'] - baseline['group_balanced_mse_rgb']
        item['delta_psnr_db_vs_basicvsr'] = (0. if item['delta_mse_vs_basicvsr'] == 0 else
            item['psnr_of_group_balanced_mse_db'] - baseline['psnr_of_group_balanced_mse_db'])
    return groups, summary


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def train(a):
    cfg = Settings(**{name: getattr(a, name) for name in Settings.__dataclass_fields__ if hasattr(a, name)})
    split = split_rows(a.manifest)
    groups = train_group_ids(split['train'])
    holdouts = split['dev'] + split['test']
    for row in holdouts:
        check_holdout(row, set(groups))
    meta = dict(stage=STAGE, groups=groups, dev_groups=train_group_ids(split['dev']),
                manifest_sha256=digest(a.manifest), base_sha256=digest(a.base),
                settings=asdict(cfg), backend='upstream', selection=SELECTION)
    seed_all(cfg.seed)
    rng = random.Random(cfg.seed)
    base = frozen_backbone(a.base, a.device, holdouts)
    proposer = Proposer(width=cfg.width).to(a.device)
    # Start at the frozen baseline for both schedules, then learn the residual from paired HR.
    torch.nn.init.zeros_(proposer.out.weight)
    torch.nn.init.zeros_(proposer.out.bias)
    optimizer = torch.optim.Adam(proposer.parameters(), lr=cfg.lr)
    name = method_label(cfg.schedule, cfg.schedule)
    methods = {name: (proposer, cfg.caps(cfg.schedule))}
    history = []
    best_mse = math.inf
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(a.out / 'run.json', dict(meta, device=a.device))
    for epoch in range(1, cfg.epochs + 1):
        proposer.train()
        order = list(split['train'])
        rng.shuffle(order)
        counts = [0, 0, 0]
        train_mse = math.fsum(train_clip(proposer, base, optimizer, row, cfg, rng, a.device, counts)
                              for row in order) / len(order)
        proposer.eval()
        dev = evaluate(split['dev'], base, methods, cfg.frames, a.device)
        _, summary = aggregate(dev)
        mse = summary[name]['group_balanced_mse_rgb']
        item = dict(epoch=epoch, train_mse=train_mse, dev_group_balanced_mse_rgb=mse,
                    dev_base_group_balanced_mse_rgb=summary[BASE]['group_balanced_mse_rgb'],
                    dev_delta_mse_vs_basicvsr=summary[name]['delta_mse_vs_basicvsr'])
        item.update({f'train_{k}': v for k, v in cap_stats(*counts).items()})
        if mse < best_mse:
            best_mse = mse
            best_epoch = epoch
            safe_torch_save(a.out / 'best.pt', dict(model=proposer.state_dict(), meta=meta,
                                                     epoch=epoch, dev_group_balanced_mse_rgb=mse))
            table(a.out / 'best_dev_clips.csv', dev)
        item['best_epoch'] = best_epoch
        history.append(item)
        write_json(a.out / 'history.json', history)
        print(json.dumps(item, allow_nan=False), flush=True)


def load_fit(path, manifest_hash, base_hash, split, device):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    meta = payload['meta']
    if (meta.get('stage'), meta.get('manifest_sha256'), meta.get('base_sha256')) != (
            STAGE, manifest_hash, base_hash):
        raise ValueError(f'{path}: model type, manifest or frozen backbone differs from training')
    groups = {tuple(x) for x in meta['groups']}
    dev_groups = {tuple(x) for x in meta['dev_groups']}
    if groups != set(train_group_ids(split['train'])) or dev_groups != set(train_group_ids(split['dev'])):
        raise ValueError(f'{path}: saved training/selection groups differ from this split')
    for row in split['test']:
        check_holdout(row, groups | dev_groups)
    cfg = Settings(**meta['settings'])
    proposer = Proposer(width=cfg.width)
    proposer.load_state_dict(payload['model'], strict=True)
    return proposer.to(device).eval(), cfg, dict(sha256=digest(path), best_epoch=payload['epoch'],
        dev_group_balanced_mse_rgb=payload['dev_group_balanced_mse_rgb'], settings=asdict(cfg))


def test(a):
    split = split_rows(a.manifest)
    manifest_hash, base_hash = digest(a.manifest), digest(a.base)
    args = (manifest_hash, base_hash, split, a.device)
    primary, cfg, fit = load_fit(a.checkpoint, *args)
    fits = [fit]
    methods = {method_label(cfg.schedule, s): (primary, cfg.caps(s)) for s in ('capped', 'uncapped')}
    if a.uncapped_checkpoint:
        if cfg.schedule != 'capped':
            raise ValueError('--uncapped-checkpoint requires a capped primary checkpoint')
        other, opts, record = load_fit(a.uncapped_checkpoint, *args)
        if asdict(opts) != dict(asdict(cfg), schedule='uncapped'):
            raise ValueError('matched uncapped training must use the same settings and seed')
        fits.append(record)
        methods[method_label('uncapped', 'uncapped')] = (other, opts.caps('uncapped'))

    base = frozen_backbone(a.base, a.device, split['test'])
    gan = frozen_backbone(a.gan, a.device, split['test']) if a.gan else None
    rgb8 = getattr(a, 'rgb8', False)
    result = evaluate(split['test'], base, methods, cfg.frames, a.device, gan, rgb8=rgb8)
    groups, summary = aggregate(result)
    metadata = dict(dataset='vfhq-custom', protocol='blind4', split='test', backend='upstream',
        manifest_sha256=manifest_hash, base_sha256=base_hash, gan_sha256=digest(a.gan) if a.gan else None,
        fits=fits, selection=SELECTION, device=a.device, frames_per_window=cfg.frames,
        pixel_precision='rgb8' if rgb8 else 'float32',
        metric='Full-frame RGB [0,1], mean MSE over pixels per clip, then clips per group, then groups',
        cap_accounting='Window-rounds with a cap: attenuated for 0 < scale < 1; held for scale = 0. '
                       'Binding fraction is (attenuated + held) / attempts across the reported windows.')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as staging:
        ready = Path(staging) / 'report'
        ready.mkdir()
        table(ready / 'clips.csv', result)
        table(ready / 'groups.csv', groups)
        table(ready / 'summary.csv', list(summary.values()))
        write_json(ready / 'run.json', metadata)
        if a.out.exists() or a.out.is_symlink():
            raise FileExistsError(a.out)
        ready.rename(a.out)
    for item in summary.values():
        print(f"{item['method']}: {item['psnr_of_group_balanced_mse_db']:.4f} dB, "
              f"delta {item['delta_psnr_db_vs_basicvsr']:+.4f} dB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('train')
    score = commands.add_parser('test')
    for sub in (fit, score):
        sub.add_argument('manifest', type=Path, help='source-disjoint custom blind4 manifest')
        sub.add_argument('out', type=Path, help='new run directory')
        sub.add_argument('--base', required=True, type=Path, help='frozen BasicVSR checkpoint')
        sub.add_argument('--device', default='cuda')
    fit.add_argument('--epochs', type=int, default=10)
    fit.add_argument('--frames', type=int, default=7, help='frames per training, dev and test window')
    fit.add_argument('--rounds', type=int, default=3)
    fit.add_argument('--patch', type=int, default=48, help='training crop side in LR pixels, 0 for full frame')
    fit.add_argument('--lr', type=float, default=1e-4)
    fit.add_argument('--budget', type=float, default=.08)
    fit.add_argument('--rho', type=float, default=.5)
    fit.add_argument('--seed', type=int, default=42)
    fit.add_argument('--schedule', choices=['capped', 'uncapped'], default='capped')
    fit.add_argument('--base-context', choices=['patch', 'full'], default='patch',
                     help='run frozen BasicVSR on the training patch or the full LR window before cropping')
    fit.add_argument('--supervision', choices=['accepted', 'proposal'], default='accepted',
                     help='apply per-round MSE to the accepted update or the full projected proposal')
    fit.add_argument('--width', type=int, choices=(64, 320), default=64,
                     help='number of hidden channels in the trainable residual network')
    score.add_argument('--checkpoint', required=True, type=Path, help='best.pt selected on dev')
    score.add_argument('--uncapped-checkpoint', type=Path, help='matched, separately trained uncapped best.pt')
    score.add_argument('--gan', type=Path, help='optional frozen BasicVSR-GAN comparator')
    score.add_argument('--rgb8', action='store_true', help='round all predictions to 8-bit RGB for comparison to PNG outputs')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'{args.out} exists. Choose a new output directory.')
    (train if args.command == 'train' else test)(args)


if __name__ == '__main__':
    main()
