"""Paired stage-2 diagnostics on the unchanged development and calibration windows."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import os
from tempfile import NamedTemporaryFile

import numpy as np

from relief.datasets.disfa.interval_study import A12, LAGS, evaluate, fraction, radius, reference_scores
from relief.datasets.disfa.repair import csv_out
from relief.study.fit import json_write


ARMS = ('baseline', 'balanced')
SCORES = ('per_au_absolute', 'joint_absolute', 'signed_delta')
READERS = ('lr-au', 'hr-au')


def _validate_pairs(records, subjects):
    if set(records) != set(ARMS):
        raise ValueError('require baseline and balanced predictions')
    paired = {}
    for arm in ARMS:
        windows = {}
        refs = []
        for r in records[arm]:
            sid, clip = r['subject'], r['clip']
            if sid not in subjects or (sid, clip) in windows:
                raise ValueError(f'{arm}: sealed, foreign or duplicate subject/window')
            for k in ('mu', 's', 'y', 'z0'):
                v = r[k]
                if v.shape != (16, 8) or not np.isfinite(v).all():
                    raise ValueError(f'{sid}/{clip}: invalid {k} array')
                if (np.any(v <= 0) if k == 's' else np.any((v < 0) | (v > 5))):
                    raise ValueError(f'{sid}/{clip}: invalid {k} units')
            windows[sid, clip] = r
            if r['reference']:
                refs.append(sid)
        if sorted(refs) != sorted(subjects):
            raise ValueError(f'{arm}: require one reference per frozen subject')
        paired[arm] = windows
    first, second = paired['baseline'], paired['balanced']
    if first.keys() != second.keys():
        raise ValueError('before/after window sets differ')
    for key, ref in first.items():
        updated = second[key]
        if ref['reference'] != updated['reference'] or not np.array_equal(ref['y'], updated['y']):
            raise ValueError(f'{key}: before/after reference or ground truth changed')


def _reader_rows(dev_pred, dev_health):
    # A health.json from a different window pool must not silently enter the table.
    truth_counts = {}
    for r in dev_pred['baseline']:
        c = truth_counts.setdefault(r['subject'], np.zeros(3, dtype=int))
        delta = np.diff(r['y'][:, A12])
        c += [1, (delta > 0).sum(), (delta < 0).sum()]
    summaries, by_person = [], []
    for kind in READERS:
        for arm in ARMS:
            h = dev_health[arm][kind]
            observed = {p['subject']: (p['clips'], p['rises'], p['falls']) for p in h['per_subject']}
            if len(observed) != len(h['per_subject']) or observed.keys() != truth_counts.keys() or any(
                    not np.array_equal(observed[s], truth_counts[s]) for s in observed):
                raise ValueError(f'{kind}/{arm}: health file does not match development windows')
            fields = ('mae_0_5', 'direction_acc', 'rise_acc', 'fall_acc', 'rises', 'falls')
            summaries.append(dict(arm=arm, kind=kind, **{k: h[k] for k in fields},
                                  direction_subjects=h['direction_subjects']))
            for person in h['per_subject']:
                keys = ('subject', 'clips', *fields, 'correct_rises', 'correct_falls')
                by_person.append(dict(arm=arm, kind=kind, **{k: person[k] for k in keys}))
    return summaries, by_person


def _interval_rows(dev_pred, cal_pred):
    summary, subjects, quantiles = [], [], {}
    for arm in ARMS:
        for score in SCORES:
            for lag in LAGS:
                scores = reference_scores(cal_pred[arm], score, lag)
                q = radius(scores)
                if q is None:
                    raise ValueError('expected a finite 9th-order statistic from nine calibration references')
                key = f'{arm}/{score}/h{lag}'
                quantiles[key] = dict(rank=9, q=np.asarray(q).tolist(), units='AU grades (0-5)',
                                      reference_scores={s: np.asarray(v).tolist() for s, v in scores.items()})
                for group, records in [('dev', dev_pred[arm]), ('calibration_fit', cal_pred[arm])]:
                    # A run of adjacent pairs can be a single annotated event. Count
                    # distinct windows separately from all pair and subject counts.
                    active_clips = defaultdict(set)
                    def note_active(pair):
                        if pair['active']:
                            active_clips[pair['subject']].add(pair['clip'])
                    m, people = evaluate(records, scores, score, lag, pair_log=note_active)
                    setting = dict(arm=arm, split=group, method=score, lag=lag)
                    summary.append(dict(**setting, **m, active_windows=sum(map(len, active_clips.values())),
                                        supporting_subjects=sum(v['supported'] > 0 for v in people.values()),
                                        active_subjects=sum(v['active'] > 0 for v in people.values())))
                    for sid, v in sorted(people.items()):
                        hits = v['hits']
                        counts = ('pairs', 'supported', 'active', 'active_rise', 'active_fall', 'true_active')
                        subjects.append(dict(**setting, subject=sid, active_windows=len(active_clips[sid]), **{k:v[k] for k in counts},
                                             support_rate=fraction(v['supported'], v['pairs']),
                                             active_rate=fraction(v['active'], v['pairs']),
                                             ref_hit_au12=hits.get('au12'), ref_hit_joint8=hits.get('joint8'),
                                             ref_hit_delta12=hits['delta12'],
                                             direction_precision=fraction(v['true_active'], v['active'])))
    return summary, subjects, quantiles


def _num(v):
    return '—' if v is None or v == '' else f'{float(v):.4f}'


def _pct(v):
    return '—' if v is None else f'{100*v:.2f}%'


def _row(*values):
    return '| ' + ' | '.join(map(str, values)) + ' |'


def _amplitude_table(out):
    lines = ['## 开发集 AU12 输出幅值（0–5 级）', '',
             '范围在符合条件的整窗上计算。两次运行使用相同标签与时间索引。旧值 → 均衡重训值。',
             '', '| 窗口 | 模型 | 窗数 | 真值范围 | 预测范围 | 最大绝对预测变化 (h=1 / 2 / 4 / 8) |',
             '|---|---|---:|---|---|---|']
    measures = {}
    for arm in ARMS:
        with (out/arm/'amplitude_summary.csv').open(encoding='utf-8-sig', newline='') as stream:
            measures[arm] = {(r['cohort'], r['series']): r for r in csv.DictReader(stream)
                             if r['split'] == 'dev' and r['subject'] == 'ALL'}
    def extent(r):
        return _num(r['min_0_5'])+'–'+_num(r['max_0_5'])
    for cohort, name in [('active', '含非零 AU12'), ('changing', '含 AU12 变化')]:
        old_truth = measures['baseline'][cohort,'truth']
        new_truth = measures['balanced'][cohort,'truth']
        if old_truth != new_truth:
            raise ValueError('development amplitude diagnostics use different targets')
        for s in ('lr', 'hr'):
            old, new = (measures[arm][cohort,s] for arm in ARMS)
            if old['windows_selected'] != new['windows_selected']:
                raise ValueError('development amplitude diagnostics use different cohorts')
            diffs = [' / '.join(_num(r[f'max_delta_h{h}']) for h in LAGS) for r in (old,new)]
            lines.append(_row(name, s, old['windows_selected'], extent(old_truth),
                              extent(old)+' → '+extent(new), ' → '.join(diffs)))
    return lines


def write_comparison(out, dev_pred, cal_pred, dev_health):
    """Write the paired report after both independently exported amplitude summaries exist."""
    out = Path(out)
    roster = json.loads(Path(__file__).with_name('stage2_split.json').read_text())
    _validate_pairs(dev_pred, roster['dev'])
    _validate_pairs(cal_pred, roster['calibration'])
    readers, reader_subjects = _reader_rows(dev_pred, dev_health)
    intervals, subjects, quantiles = _interval_rows(dev_pred, cal_pred)
    lines = ['# DISFA 阶段 2 均衡训练复测', '', '## 相同开发窗上的双 AU 预测器', '',
             '| 模型 | 训练 | 8-AU MAE | AU12 方向 | 上升方向 | 回落方向 | 上升/回落帧对 | 有变化受试者 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in readers:
        lines.append(_row(r['kind'], r['arm'], _num(r['mae_0_5']), _pct(r['direction_acc']),
                          _pct(r['rise_acc']), _pct(r['fall_acc']), f"{r['rises']}/{r['falls']}",
                          r['direction_subjects']))
    lines += ['', '以上方向指标按有相应事件的受试者分别求均值。单个事件对方向均值的影响取决于该受试者的事件数。'
              '逐人命中数和配对分母见 dev_reader_subjects.csv。', '']
    lines += _amplitude_table(out)
    lines += ['', '校准参考窗、两组各跨度和逐窗读数见[旧权重幅值诊断](baseline/amplitude.md)与'
              '[均衡权重幅值诊断](balanced/amplitude.md)。', '',
              '## 校准与实际激活', '',
              '覆盖按每人一个预定参考窗计算。窗口内各帧均覆盖才判为该人命中。'
              '宽度、严格支持率和激活率先按人求均值。分母为该跨度全部可用窗内帧对。'
              '激活额外要求方向与冻结 HR 裁判在投影初值上的变化一致。激活中真向同号包含对真实静止帧对误激活的惩罚。', '',
              '| 分组 | 分数/跨度 | 训练 | AU12/8 AU/净变化覆盖（人） | 宽度 8 AU/AU12/净变化（级） | 严格支持率 | 激活率 | 激活/总对 | 有激活人数（窗口数） | 激活中真向同号/激活 |',
              '|---|---|---|---|---|---:|---:|---:|---:|---:|']
    intervals.sort(key=lambda r: (r['split'] != 'dev', SCORES.index(r['method']), r['lag'], ARMS.index(r['arm'])))
    for r in intervals:
        n = r['subjects']
        def coverage(key):
            return '—' if r[key] is None else f'{r[key]}/{n}'
        lines.append(_row(r['split'], f"{r['method']}/h{r['lag']}", r['arm'],
                          ' · '.join(coverage(k) for k in ('ref_hits_au12','ref_hits_joint8','ref_hits_delta12')),
                          ' · '.join(_num(r[k]) for k in ('eight_au_width','au12_width','delta_width')),
                          _pct(r['support_rate']), _pct(r['active_rate']), f"{r['active']}/{r['pairs']}",
                          f"{r['active_subjects']}/{n} ({r['active_windows']})", f"{r['true_active']}/{r['active']}" if r['active'] else '—'))
    hr_direction = dev_health['balanced']['hr-au']['direction_acc']
    active_cells = [r for r in intervals if r['arm'] == 'balanced' and r['split'] == 'dev'
                    and r['method'] in ('per_au_absolute', 'signed_delta') and r['active'] > 0]
    lines += ['', '联合绝对残差校准八 AU 整窗覆盖，分 AU 绝对残差分别校准单 AU。'
              'signed_delta 的覆盖对象是固定跨度的 AU12 净变化轨迹。不同跨度不共享同时覆盖保证。', '',
              '## 阶段决策', '',
              f"重训 HR 的开发集 AU12 方向准确率为 {_pct(hr_direction)}（目标 ≥80%）。"
              f"在 per_au_absolute 和 signed_delta 的八个开发集方法/跨度组合中，{len(active_cells)} 个至少激活一对。"]
    if hr_direction is None or hr_direction < .8 or not active_cells:
        lines += ['', '已量化的必要条件未满足，阶段 3 保持关闭。']
    else:
        lines += ['', 'HR 方向和非零激活通过初筛。请结合逐人覆盖、激活是否集中在单人或单一事件、'
                  '真实方向命中以及校准参考窗的活动程度，判断激活的稳定性，再锁定具体方法和跨度。']
    lines += ['', '同一窗口在多个跨度产生的帧对相关。九个拟合参考窗的覆盖属于样本内读数，'
              '三个开发人参与选模，均不足以单独验证新受试者的 90% 覆盖率。'
              '若利用校准数据选择分数或跨度，最终覆盖承诺还需独立校准或有效的选择校正。', '',
              '封存的六名测试受试者未进入本表。']
    csv_out(out/'dev_reader_comparison.csv', readers)
    csv_out(out/'dev_reader_subjects.csv', reader_subjects)
    csv_out(out/'balanced_intervals.csv', intervals)
    csv_out(out/'balanced_interval_subjects.csv', subjects)
    json_write(out/'balanced_quantiles.json', quantiles)
    with NamedTemporaryFile(mode='w', dir=out, encoding='utf-8', delete=False) as stream:
        stream.write('\n'.join(lines)+'\n')
    os.replace(stream.name, out/'comparison.md')
    return out/'comparison.md'
