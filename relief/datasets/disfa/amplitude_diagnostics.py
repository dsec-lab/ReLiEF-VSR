"""Paired AU12 amplitude diagnostics on the fixed development and calibration windows.

All exported predictions and targets are on DISFA's 0--5 scale. No initial SR
image is used: the HR reader sees the annotated source HR frames.
"""
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from relief.data.clips import AUS, labels, one_per_subject
from relief.datasets.disfa.interval_study import LAGS
from relief.training.train import reader_data

A12 = AUS.index(12)
SERIES = {'truth': 'y', 'lr': 'mu', 'hr': 'hr'}
SPLITS = ('dev', 'calibration')


def _check_ids(split, rows):
    if split not in SPLITS:
        raise ValueError('amplitude diagnostics accept only dev and calibration')
    allowed = json.loads(Path(__file__).with_name('stage2_split.json').read_text())[split]
    if {r['subject'] for r in rows} != set(allowed):
        raise ValueError(f'{split}: expected the exact frozen subject roster')
    keys = {(r['subject'], r['clip']) for r in rows}
    if len(keys) != len(rows):
        raise ValueError(f'{split}: duplicate subject/window')


def _grades(tensor):
    return tensor.detach().cpu().numpy().astype(np.float64) * 5


@torch.inference_mode()
def collect_amplitudes(split, rows, lr_model, hr_model, device, *, focus_only=False):
    """Return ordered per-window y,mu,s,hr [T,8], in grades (s is a positive scale).

    focus_only skips image I/O for all-zero AU12 windows. Such records retain y
    and reference identity, but mu/s/hr are None. They cannot be used to fit or
    evaluate intervals. This is a read-only shortcut for the amplitude report.
    """
    _check_ids(split, rows)
    if any(r['split'] != split for r in rows):
        raise ValueError(f'{split}: manifest split mismatch')
    refs = {(r['subject'], r['clip']) for r in one_per_subject(rows)}
    lr_model.eval()
    hr_model.eval()
    records = []
    for row in rows:
        y = np.rint(5.0 * labels(row['au'], 16)).astype(np.float64)
        if not np.isfinite(y).all():
            raise ValueError(f"{row['subject']}/{row['clip']}: missing annotations")
        key = (row['subject'], row['clip'])
        r = dict(subject=key[0], clip=key[1], reference=key in refs,
                 y=y, mu=None, s=None, hr=None)
        if not focus_only or y[:, A12].max() > 0:
            low, _ = reader_data(row, 'lr-au', device)
            mu, scale = lr_model(low)
            r['mu'], r['s'] = _grades(mu), _grades(scale)
            del low, mu, scale
            high, _ = reader_data(row, 'hr-au', device)
            r['hr'] = _grades(hr_model(high))
            del high
        _validate_record(r)
        records.append(r)
    return records


def _validate_record(r):
    y = np.asarray(r['y'])
    if y.shape != (16, len(AUS)) or not np.isin(y, np.arange(6)).all():
        raise ValueError('expected 16 fully annotated frames in raw 0--5 grades')
    if all(r[k] is None for k in ('mu', 's', 'hr')) and not y[:, A12].any():
        return
    for k in ('mu', 's', 'hr'):
        x = np.asarray(r[k])
        if x.shape != y.shape or not np.isfinite(x).all():
            raise ValueError(f'{k}: incomplete or nonfinite reader output')
        if k == 's' and (x <= 0).any():
            raise ValueError('LR scale must be positive')
        if k != 's' and ((x < 0) | (x > 5)).any():
            raise ValueError(f'{k}: reader intensity outside 0--5')


def _stats(rows, key):
    """Pool extrema, retaining window boundaries for all lagged differences."""
    empty = len(rows) == 0
    y = np.stack([r['y'][:, A12] for r in rows]) if rows else np.empty((0, 16))
    x = np.stack([r[key][:, A12] for r in rows]) if rows else np.empty((0, 16))
    active = y > 0
    out = dict(min_0_5=None if empty else float(x.min()), max_0_5=None if empty else float(x.max()),
               positive_frames=int(active.sum()),
               mean_on_positive_frames=float(x[active].mean()) if active.any() else None)
    for h in LAGS:
        dx = np.abs(x[:, h:] - x[:, :-h])
        changed = y[:, h:] != y[:, :-h]
        matched = dx[changed]
        out[f'max_delta_h{h}'] = float(dx.max()) if dx.size else None
        out[f'changing_pairs_h{h}'] = int(matched.size)
        out[f'max_delta_on_changing_pairs_h{h}'] = float(matched.max()) if matched.size else None
        out[f'pairs_below_half_grade_h{h}'] = int((matched < .5).sum())
    return out


def _csv(path, values, fields):
    with NamedTemporaryFile('w', encoding='utf-8', newline='', dir=path.parent, delete=False) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)
    os.replace(tmp.name, path)


def _number(value):
    return '—' if value is None else f'{value:.3f}'


def write_amplitudes(out, by_split):
    """Write raw window metrics, subject/split metrics, reference census and printable Markdown.

    Each row of amplitude_summary.csv summarizes all frames in the selected
    windows. Separate columns use only actually positive frames or actually
    changing pairs. The overlapping active and changing cohorts are never added.
    """
    if set(by_split) != set(SPLITS):
        raise ValueError('need separate dev and calibration results')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, windows, references = [], [], []
    for split in SPLITS:
        records = by_split[split]
        _check_ids(split, records)
        subjects = sorted({r['subject'] for r in records})
        refs = [r for r in records if r['reference']]
        if sorted(r['subject'] for r in refs) != subjects:
            raise ValueError('expected exactly one prespecified reference per subject')
        for r in records:
            _validate_record(r)
            y = r['y'][:, A12]
            if split == 'calibration' and r['reference']:
                references.append(dict(subject=r['subject'], clip=r['clip'], true_max_au12=int(y.max()),
                                       positive_frames=int((y > 0).sum()), changing_pairs=int((np.diff(y) != 0).sum()),
                                       au12_16_frames=' '.join(str(int(v)) for v in y)))
            if y.max() > 0:
                for series, key in SERIES.items():
                    windows.append(dict(split=split, subject=r['subject'], clip=r['clip'], reference=r['reference'],
                                        changing=bool(np.diff(y).any()), series=series, **_stats([r], key)))
        for subject in ['ALL', *subjects]:
            pool = records if subject == 'ALL' else [r for r in records if r['subject'] == subject]
            for cohort in ('active', 'changing'):
                if cohort == 'active':
                    selected = [r for r in pool if (r['y'][:, A12] > 0).any()]
                else:
                    selected = [r for r in pool if np.diff(r['y'][:, A12]).any()]
                for series, key in SERIES.items():
                    summaries.append(dict(split=split, subject=subject, cohort=cohort, windows_total=len(pool),
                                          windows_selected=len(selected), series=series, **_stats(selected, key)))
    ref_sorted = sorted(references, key=lambda r: r['subject'])
    _csv(out/'amplitude_windows.csv', windows, ['split', 'subject', 'clip', 'reference', 'changing', 'series',
                                                *_stats([], 'y')])
    _csv(out/'amplitude_summary.csv', summaries, list(summaries[0]))
    _csv(out/'calibration_references.csv', ref_sorted, list(ref_sorted[0]))
    lines = ['# AU12 幅值体检', '',
             '强度与差值均以 0–5 级报告。lr 在原 LR 上计算，hr 在标注对应的 HR 上计算。'
             '活动窗含至少一帧 AU12>0，变化窗含至少一对相邻真值变化。两类可重叠。'
             '幅值范围使用入选窗口的全部帧，最大差值逐窗计算后取最大，均不跨窗口。',
             '', '| 分组 | 窗口类型 | 入选窗/全窗 | 序列 | 最小–最大 | 真值非零帧均值 | h=1 | h=2 | h=4 | h=8 |',
             '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in (r for r in summaries if r['subject'] == 'ALL'):
        fields = [row['split'], row['cohort'], f"{row['windows_selected']}/{row['windows_total']}", row['series'],
                  f"{_number(row['min_0_5'])}–{_number(row['max_0_5'])}", _number(row['mean_on_positive_frames']),
                  *[_number(row[f'max_delta_h{h}']) for h in LAGS]]
        lines.append('| ' + ' | '.join(fields) + ' |')
    lines.extend(['', '| 校准人 | 预定参考窗 | 最大真值 AU12 | 非零帧 | 相邻变化对 |',
                  '|---|---|---:|---:|---:|'])
    for r in ref_sorted:
        lines.append(f"| {r['subject']} | {r['clip']} | {r['true_max_au12']} | {r['positive_frames']} | {r['changing_pairs']} |")
    zeros = sum(r['true_max_au12'] == 0 for r in ref_sorted)
    lines.extend(['', f'预定参考窗中 {zeros}/{len(ref_sorted)} 个为 AU12 全零窗。逐窗极值和各距上真实变化对的配对统计见 CSV。',
                  '低于 0.5 级的计数属于幅值诊断，各区间设计仍使用自身校准的方向判据。'])
    doc = '\n'.join(lines) + '\n'
    with NamedTemporaryFile('w', encoding='utf-8', dir=out, delete=False) as tmp:
        tmp.write(doc)
    os.replace(tmp.name, out/'amplitude.md')
    return doc
