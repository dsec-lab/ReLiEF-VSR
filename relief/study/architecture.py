"""Paired, independently fitted controls with common backbones, AU evidence and clip draws."""
from argparse import Namespace
import csv
import json

import torch

from relief.evaluation.experiment import digest
from relief.study.fit import System, checked_metadata, json_write, train
from relief.study.score import native_clip, summarize, paired_intervals, clip_record


ARMS = {'legacy_grid': 'legacy', 'phase_grid': 'phase-only', 'motion_grid': 'motion-phase'}


def compare_architectures(a, clips):
    from relief.study.runner import csv_atomic, load_readouts, verify_frozen
    verify_frozen(a)
    root = a.out / 'architecture'
    test = a.out / 'test'
    if not (test / 'complete.json').is_file():
        raise ValueError('complete the frozen main test before measuring architectural controls')
    roster = [c for c in clips if c.split == 'test']
    done = json.loads((test / 'complete.json').read_text())
    settings = json.loads((test / 'settings.json').read_text())
    if (done['settings'] != digest(test / 'settings.json') or done['clips'] != len(roster)
            or done['per_clip'] != digest(test / 'per_clip.csv')):
        raise ValueError('incomplete or changed primary test')
    aux, probe, weight, reader = load_readouts(a, roster)
    for key, value in dict(mc3=digest(weight), probe=digest(aux/'probe.pt'),
                           frozen=digest(a.out/'frozen.json'), device=a.device, torch=str(torch.__version__)).items():
        if settings[key] != value:
            raise ValueError(f'architecture readout differs from primary test: {key}')
    records = []
    pixels = {}
    text_keys = {'domain', 'group', 'clip', 'method', 'lr_sha256', 'hr_sha256'}
    with (test / 'per_clip.csv').open(newline='') as stream:
        for values in csv.DictReader(stream):
            if values['method'] != 'full':
                continue
            row = {k: (v if k in text_keys else json.loads(v)) for k, v in values.items() if v != ''}
            records.append(row)
            pixels[row['domain'], row['group'], row['clip']] = row['lr_sha256'], row['hr_sha256']
    if len(records) != len(roster) or set(pixels) != {(c.domain,c.group,c.name) for c in roster}:
        raise ValueError('invalid primary clip roster')
    for name, network in ARMS.items():
        opts = Namespace(**{**vars(a), 'network': network})
        train(opts, clips, arm=name)
        directory = root / name
        checkpoint = directory / 'best.pt'
        checked_metadata(directory / 'test.json', dict(primary=digest(test / 'complete.json'),
                                                       weights=digest(checkpoint)))
        model = System(opts, clips)
        model.freeze_for_test(checkpoint, directory / 'arm.json')
        for c in roster:
            path = directory / 'clips' / c.domain / c.group / (c.name + '.json')
            if path.exists():
                row = json.loads(path.read_text())
            else:
                row, = native_clip(model, c, ['grid_only'], probe, reader)
                row['method'] = name
                json_write(path, row)
            key = c.domain, c.group, c.name
            if ((row['domain'], row['group'], row['clip']) != key or row['method'] != name or
                    row['frames'] != c.length or (row['lr_sha256'], row['hr_sha256']) != pixels[key]):
                raise ValueError(f'{name}: unmatched comparison for {key}')
            records.append(clip_record(row))
        del model
    totals, _ = summarize(records)
    csv_atomic(root / 'summary.csv', totals)
    csv_atomic(root / 'per_clip.csv', records)
    contrasts = []
    intervals = []
    for earlier, later in zip(ARMS, [*list(ARMS)[1:], 'full']):
        pair = [dict(r, method='full' if r['method'] == later else earlier)
                for r in records if r['method'] in (earlier, later)]
        _, deltas = summarize(pair)
        contrasts.extend(dict(r, later=later) for r in deltas)
        intervals.extend(dict(r, later=later) for r in paired_intervals(pair))
    csv_atomic(root / 'paired_groups.csv', contrasts)
    if intervals:
        csv_atomic(root / 'paired_intervals.csv', intervals)
    json_write(root / 'complete.json', dict(primary=digest(test/'complete.json'),
               summary=digest(root/'summary.csv'), per_clip=digest(root/'per_clip.csv'),
               arms={name: digest(root/name/'best.pt') for name in ARMS}))
    print(root / 'summary.csv', flush=True)
