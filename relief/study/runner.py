"""Train, test, compare and ablate one shared regional ReLiEF-VSR restorer."""
import argparse
import csv
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile

import torch

from relief import project_root
from relief.core.relief_vsr_core import RefinementConfig
from relief.core.shared_refinement import MONOTONICITY_WEIGHT, POLICIES, ROUND_WEIGHTS, effective_policy
from relief.datasets.dfew.dfew_official_reader import load_model as load_mc3, select_path
from relief.evaluation.experiment import digest, load_model
from relief.study.data import rosters
from relief.study.fit import System, checked_metadata, json_write, train
from relief.study.score import MAIN, clip_record, external_clip, native_clip, summarize, paired_intervals


def csv_atomic(path, records):
    keys = list(dict.fromkeys(k for r in records for k in r))
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    os.replace(f.name, path)


def design(a):
    from relief import ENTRY_POINT
    src = ENTRY_POINT.parent / 'relief'
    h = hashlib.sha256()
    for path in sorted(src.rglob('*.py')):
        h.update(str(path.relative_to(src)).encode() + bytes.fromhex(digest(path)))
    return dict(
        version='20261207_2154',
        proposer=a.network,
        backbone_source_sha256=digest(src.parent / 'third_party/BasicSR/basicsr/archs/basicvsr_arch.py'),
        source_sha256=h.hexdigest(),
        fold=a.fold,
        seed=a.seed,
        protocols={
            d: {
                'path': str(p),
                'sha256': digest(p)
            }
            for d, p in a.paths.items()
        },
        base_sha256=digest(a.base),
        epochs=a.epochs,
        steps_per_domain=a.steps,
        sampling=a.sampling,
        max_dev_domain_relative_mse_increase=a.max_dev_regression,
        lr=a.lr,
        dev_clips_per_domain=a.dev_clips,
        frames=a.frames,
        train_rounds=a.train_rounds,
        au_epochs=a.au_epochs,
        alpha=a.alpha,
        config=asdict(a.cfg),
        policies={name: asdict(effective_policy(a.cfg, policy)) for name, policy in POLICIES.items()},
        selection='minimize mean domain log dev MSE ratio subject to each domain regression tolerance; '
                  'validate full training under full and uncapped training under uncapped_fixed',
        certificate_precision='floating point FP32 before RGB8 encoding; quantized endpoints audited separately',
        train_loss='weighted full/selected losses plus positive differences of consecutive selected-state losses',
        round_weights=list(ROUND_WEIGHTS), monotonicity_weight=MONOTONICITY_WEIGHT
    )


def verify_frozen(a):
    aux = a.out / 'aux'
    targets = [a.out / 'best.pt', a.out / 'design.json', a.out / 'weights.json', aux / 'calibration.json']
    expected = json.loads((a.out / 'frozen.json').read_text())
    if expected != {p.name: digest(p) for p in targets}:
        raise ValueError('frozen model dependencies changed')
    for name, h in json.loads((a.out / 'weights.json').read_text()).items():
        if digest(Path(name)) != h:
            raise ValueError(f'changed component {name}')


def load_readouts(a, roster):
    aux = a.out / 'aux'
    probe, seen = load_model(aux / 'probe.pt', 'hr-au', a.device)
    if seen & {c.group for c in roster if c.domain == 'disfa'}:
        raise ValueError('test subject used by evaluation probe')
    weight = a.mc3 or select_path(
        SimpleNamespace(checkpoint=None,
                        weights_root=a.project / 'data/DFEW/pretrained_weight/mc3_18',
                        arch='mc3_18'), a.fold)
    reader, _, _ = load_mc3(weight, 'mc3_18', a.fold, a.fold if a.mc3 else None)
    reader.eval().to(a.device)
    return aux, probe, weight, reader


def evaluate(a, clips):
    from relief.core.basicvsr_backbone import load_basicvsr
    from relief.study.baselines import cached_dfew, existing_dfew, gan_frames, DicFace, bfvr_source, bfvr_frames, REVISION, WEIGHTS_SHA256
    verify_frozen(a)
    stage = a.stage
    out = a.out / stage
    out.mkdir(exist_ok=True)
    roster = [c for c in clips if c.split == 'test']
    if stage != 'test' and not (a.out / 'test/complete.json').is_file():
        raise ValueError('complete test before the comparison or ablation')
    if stage == 'ablate' and not (a.out / 'compare/complete.json').is_file():
        raise ValueError('complete compare before ablate')
    aux, probe, weight, reader = load_readouts(a, roster)
    signature = dict(frozen=digest(a.out / 'frozen.json'),
                     mc3=digest(weight),
                     device=a.device,
                     torch=str(torch.__version__),
                     probe=digest(aux / 'probe.pt'),
                     stage=stage)
    control = None
    if stage == 'compare':
        bfvr = bfvr_source(a, clips)
        signature.update(dicface=WEIGHTS_SHA256, dicface_revision=REVISION, bfvr=digest(a.bfvr / 'run.json'))
        gan = load_basicvsr(a.gan, device=a.device, backend='compact').requires_grad_(False)
        signature['basicvsr_gan'] = digest(a.gan)
        cached = existing_dfew(a)
        signature['dfew_dicface'] = digest(cached / 'dicface.run.json') if cached else 'fresh'
        dic = DicFace(a)
    else:
        system = System(a, clips)
        system.freeze_for_test()
        if stage == 'ablate':
            control = a.out / 'uncapped_training/best.pt'
            signature['uncapped_train'] = digest(control)
            uncapped = torch.load(control, map_location='cpu', weights_only=True)
            if uncapped['config_sha256'] != digest(a.out / 'design.json'):
                raise ValueError('control checkpoint belongs to another design')
            uncapped_state = uncapped['model']
            capped_state = torch.load(a.out / 'best.pt', map_location='cpu', weights_only=True)['model']
    checked_metadata(out / 'settings.json', signature)
    all_rows = []
    for i, c in enumerate(roster, 1):
        dest = out / 'clips' / c.domain / c.group / (c.name + '.json')
        if dest.exists():
            rs = json.loads(dest.read_text())
        else:
            if stage == 'test':
                rs = native_clip(system, c, MAIN, probe, reader)
            elif stage == 'compare':
                methods = {
                    'BasicVSR-GAN': gan_frames(gan, c, a),
                    'DicFace': (cached_dfew(cached, c) if cached and c.domain == 'dfew' else dic.clip(c))
                }
                if c.domain == 'vfhq':
                    methods['BFVR-STC'] = bfvr_frames(bfvr, c)
                rs = external_clip(c, a, methods, probe, reader)
            else:
                rs = native_clip(system, c, [k for k in POLICIES if k != 'full'], probe, reader)
                # Same frozen backbone/readers and matched test policies, change only proposer weights.
                system.model.load_state_dict(uncapped_state, strict=True)
                extra = native_clip(system, c, ['fixed_depth', 'uncapped_fixed'], probe, reader)
                for row in extra:
                    row['method'] = 'uncapped_train_' + row['method']
                rs.extend(extra)
                system.model.load_state_dict(capped_state, strict=True)
            json_write(dest, rs)
        if stage != 'test':
            rs = rs + json.loads((a.out / 'test/clips' / c.domain / c.group / (c.name + '.json')).read_text())
        if any((r['clip'], r['domain'], r['group'], r['frames']) != (c.name, c.domain, c.group, c.length)
               for r in rs):
            raise ValueError(f'{dest}: mismatched cached clip')
        if len({(r['lr_sha256'], r['hr_sha256']) for r in rs}) != 1:
            raise ValueError(f'{c.name}: compared methods used different pixels')
        all_rows.extend(clip_record(r) for r in rs)
        if i % 25 == 0 or i == len(roster):
            print(f'{stage}: {i}/{len(roster)} test clips', flush=True)
    summary, pairs = summarize(all_rows)
    csv_atomic(out / 'summary.csv', summary)
    ci = paired_intervals(all_rows)
    if ci:
        csv_atomic(out / 'paired_intervals.csv', ci)
    csv_atomic(out / 'paired_groups.csv', pairs)
    csv_atomic(out / 'per_clip.csv', all_rows)
    json_write(
        out / 'complete.json',
        dict(settings=digest(out / 'settings.json'),
             clips=len(roster),
             summary=digest(out / 'summary.csv'),
             per_clip=digest(out / 'per_clip.csv'),
             paired_groups=digest(out / 'paired_groups.csv')))
    print(out / 'summary.csv', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['train', 'test', 'compare', 'ablate', 'architecture', 'reader-cache', 'multimodal'])
    p.add_argument('--project',
                   type=Path,
                   default=project_root())
    p.add_argument('--out', type=Path)
    p.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    for k in ('disfa', 'dfew', 'vfhq', 'base', 'gan', 'mc3', 'bfvr', 'dicface'):
        p.add_argument('--' + k, type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--qwen-model', type=Path)
    p.add_argument('--reader-epochs', type=int, default=3)
    p.add_argument('--reader-steps', type=int, default=512)
    p.add_argument('--epochs', type=int, default=24)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument('--steps', type=int, default=0, help='explicit windows per dataset per epoch')
    budget.add_argument('--passes', type=int, default=4,
                        help='minimum passes over the largest training roster over the whole run (default 4)')
    p.add_argument('--max-dev-regression', type=float, default=0.,
                   help='maximum allowed relative dev MSE increase on any domain for checkpoint selection')
    p.add_argument('--dev-clips', type=int, default=0, help='0 uses all development clips')
    p.add_argument('--au-epochs', type=int, default=8)
    p.add_argument('--frames', type=int, default=16)
    p.add_argument('--train-rounds', type=int, default=3)
    p.add_argument('--horizon', type=int, default=3)
    p.add_argument('--lr', type=float, default=0.0001)
    p.add_argument('--alpha', type=float, default=.1)
    p.add_argument('--seed', type=int, default=17)
    for k, v in [('pixel-budget', .1), ('action-budget', .1), ('decay', .75), ('beta', .001),
                 ('tau-pixel', .01), ('tau-loss', .01)]:
        p.add_argument('--' + k, type=float, default=v)
    a = p.parse_args()
    a.network = 'motion-phase'
    if (a.passes < 1 or not math.isfinite(a.max_dev_regression) or a.max_dev_regression < 0):
        p.error('invalid coverage or development tolerance')
    if min(a.epochs, a.au_epochs, a.reader_epochs, a.reader_steps) < 1 or min(
            a.dev_clips,
            a.steps) < 0 or a.frames < 2 or not 1 <= a.train_rounds <= a.horizon or not (0 < a.lr < 1
                                                                                         and 0 < a.alpha < 1):
        p.error('invalid training settings')
    a.project = a.project.resolve()
    runs = a.project / 'runs'
    vf = runs / 'vfhq_blind4_source_holdout'
    a.paths = dict(disfa=a.disfa or runs / 'disfa_blockmean4/prepared/manifest.csv',
                   dfew=a.dfew or a.project / f'data/dfew_prepared_mean4/fold_{a.fold}/manifest.csv',
                   vfhq=a.vfhq or vf / 'split/manifest.csv')
    a.paths = {k: p.resolve(strict=True) for k, p in a.paths.items()}
    a.base = (a.base or a.project / 'weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth').resolve(strict=True)
    a.gan = a.gan or a.project / 'weights/Blind-Setting-X4/BasicVSR-GAN/net_g_400000.pth'
    a.bfvr = a.bfvr or vf / 'full_accepted/bfvr_stc_cvpr2025'
    a.dicface = a.dicface or a.project / 'external/dicface_iccv2025'
    a.out = (a.out or runs / f'ReLiEF-VSR_20261207_2154/fold_{a.fold}').resolve()
    a.cfg = RefinementConfig(horizon=a.horizon,
                             pixel_budget=a.pixel_budget,
                             action_budget=a.action_budget,
                             decay=a.decay,
                             beta=a.beta,
                             tau_pixel=a.tau_pixel,
                             tau_loss=a.tau_loss)
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('selected CUDA device unavailable in this Python environment')
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        clips = rosters(a.paths, a.fold)
        counts = {d: sum(c.domain == d and c.split == 'train' for c in clips) for d in a.paths}
        if a.steps:
            a.sampling = dict(mode='fixed_steps', windows_per_domain_per_epoch=a.steps)
        else:
            a.sampling = dict(mode='roster_passes', passes=a.passes)
            a.steps = (a.passes * max(counts.values()) + a.epochs - 1) // a.epochs
        print(
            f'Training clips {counts}; {a.steps} windows per domain per epoch; '
            f'{3*a.epochs*a.steps} total joint optimizer steps planned for each training arm; '
            f'minimum full passes by domain: { {d: a.steps*a.epochs//n for d,n in counts.items()} }',
            flush=True)
        if a.stage != 'train' and not (a.out / 'frozen.json').exists():
            raise ValueError('train must complete before testing a frozen checkpoint')
        checked_metadata(a.out / 'design.json', design(a))
        if a.stage in ('reader-cache', 'multimodal'):
            from relief.study.multimodal import dicface_cache, run
            verify_frozen(a)
            if a.qwen_model is None:
                p.error('supply --qwen-model with the local Qwen3-VL-2B-Instruct folder')
            if a.stage == 'reader-cache':
                dicface_cache(a, clips)
            else:
                run(a, clips)
        elif a.stage == 'train':
            train(a, clips)
        elif a.stage == 'architecture':
            from relief.study.architecture import compare_architectures
            compare_architectures(a, clips)
        else:
            if a.stage == 'ablate':
                verify_frozen(a)
                if not (a.out / 'compare/complete.json').is_file():
                    raise ValueError('run compare before ablate')
                train(a, clips, control=True)
            evaluate(a, clips)


if __name__ == '__main__':
    main()
