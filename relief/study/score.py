"""Per-clip scores, fixed downstream readouts and paired group-level comparisons."""
from collections import defaultdict
from hashlib import sha256
import math
from itertools import islice

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from relief.core.shared_refinement import POLICIES, project, restore, rgb8_codes
from relief.data.clips import labels
from relief.datasets.dfew.dfew_expression import metrics
from relief.datasets.dfew.dfew_official_reader import author_indices
from relief.datasets.disfa.disfa_metrics import read_au, au_scores
from relief.evaluation.rgb_ssim import ssim_rgb
from relief.training.basicvsr_run import windows

MAIN = ('bicubic', 'BasicVSR', 'Projected-BasicVSR', 'full', 'reference')


def block_audit(codes, low):
    """Integer sum over each 4x4 block, inclusive half-code tolerance."""
    t, ch, h, w = codes.shape
    sums = codes.reshape(t, ch, h//4, 4, w//4, 4).sum((3, 5), dtype=torch.int32)
    measured = rgb8_codes(low).int()
    excess = ((sums - 16 * measured).abs() - 8).clamp_min(0)
    return excess.numel(), int((excess > 0).sum()), excess.max().item() / 16


def prescribed_window(c, start, n, cal):
    if c.domain != 'disfa' or start != 0 or n != c.length:
        return False
    ids = c.row.frame_ids
    return (cal['dataset'] == c.domain and cal['protocol'] == c.protocol and
            c.row.source_row.get('reference_window') == '1' and n in cal['calibration_lengths'] and
            all(b == a + 1 for a, b in zip(ids, ids[1:])))


def cell_contrast(frame):
    ch, h, w = frame.shape
    blocks = frame.reshape(ch, h//4, 4, w//4, 4)
    return blocks[..., :2].mean((2, 4)) - blocks[..., 2:].mean((2, 4))


class Scores:

    def __init__(self, c, a, probe, reader):
        self.c, self.a, self.probe, self.reader = c, a, probe, reader
        self.n = 0
        self.err = self.ssim = 0.
        self.au = []
        self.selected = {}
        self.ids = author_indices(c.length, 16) if c.domain == 'dfew' else ()
        self.log = []
        self.block_count = self.failed_blocks = 0
        self.max_excess = 0.
        self.region_error = self.region_weight = 0.

    def add(self, frames, ref, low, brow_eye_weights=None):
        c = self.c
        x = np.asarray(frames)
        if x.shape != ref.shape or not np.isfinite(x).all() or x.min() < -1e-8 or x.max() > 1 + 1e-8:
            raise ValueError(f'{c.name}: invalid reconstruction geometry, range or finite values')
        if c.domain != 'disfa':
            codes = rgb8_codes(torch.as_tensor(x))
            if c.protocol == 'mean4-rgb8':
                cells, failed, excess = block_audit(codes, torch.as_tensor(low))
                self.block_count += cells
                self.failed_blocks += failed
                self.max_excess = max(self.max_excess, excess)
            x = codes.float().div(255).numpy()
        for i, (pred, truth) in enumerate(zip(x, ref), self.n):
            self.err += float(np.square(np.subtract(pred, truth, dtype=np.float32)).mean())
            self.ssim += ssim_rgb(pred, truth)
            if brow_eye_weights is not None:
                weight = brow_eye_weights[i - self.n]
                error = np.abs(cell_contrast(pred) - cell_contrast(truth)).mean(0)
                self.region_error += float(np.sum(weight * error))
                self.region_weight += float(np.sum(weight))
            if i in self.ids:
                pixels = np.rint(pred.transpose(1, 2, 0) * 255).astype('uint8')
                self.selected[i] = np.array(
                    Image.fromarray(pixels).resize((112, 112), Image.Resampling.BILINEAR))
        if c.domain == 'disfa':
            self.au.append(read_au(self.probe, x, self.a.device))
        self.n += len(ref)

    def finish(self, method):
        c = self.c
        if self.n != c.length:
            raise ValueError(f'{c.name}: frame count mismatch')
        row = dict(domain=c.domain,
                   group=c.group,
                   clip=c.name,
                   method=method,
                   frames=self.n,
                   mse=self.err / self.n,
                   ssim=self.ssim / self.n,
                   windows=self.log)
        if self.block_count:
            row.update(rgb8_blocks=self.block_count, rgb8_inconsistent_blocks=self.failed_blocks,
                       rgb8_max_excess_code=self.max_excess)
        if self.region_weight:
            row['brow_eye_contrast_mae'] = self.region_error / self.region_weight
        if self.ids:
            data = np.stack([self.selected[i] for i in self.ids])
            video = torch.tensor(data, device=self.a.device).permute(0, 3, 1, 2).float().div_(255)
            with torch.no_grad():
                logits = self.reader(video.unsqueeze(0))
            if logits.shape != (1, 7) or not logits.isfinite().all():
                raise ValueError('invalid MC3 output')
            row.update(label=int(c.row['label']), prediction=logits.argmax().item())
        if self.au:
            pred = np.concatenate(self.au)
            truth = 5 * labels(c.row.au, c.length)
            row.update(au_scores(pred, truth))
            # Emitted frames on either side of a window boundary were selected separately.
            idx = [s + skip for s, _, skip in windows(c.length, self.a.frames) if s + skip]
            delta = np.diff(truth[:, 5])[np.asarray(idx, dtype=int) - 1]
            movement = np.diff(pred[:, 5])[np.asarray(idx, dtype=int) - 1]
            changing = np.isfinite(delta) & (np.abs(delta) >= .99)
            row.update(boundary_changing_pairs=int(changing.sum()),
                       boundary_correct_pairs=int((np.sign(delta[changing])*movement[changing] > 1e-6).sum()))
        return row


@torch.inference_mode()
def native_clip(sys, c, methods, probe, reader):
    a = sys.a
    out = {m: Scores(c, a, probe, reader) for m in methods}
    hashes = [sha256(), sha256()]
    for start, n, skip in windows(c.length, a.frames):
        low, ref, raw, masks, motion = sys.window(c, start, n)
        bounds = sys.evidence(c, start, low, False)
        truth = ref[skip:].cpu().numpy()
        observed = low[skip:].cpu().numpy()
        brow_eye = None if masks[1] is None else F.avg_pool2d(masks[1][skip:].float(), 4)[:, 0].cpu().numpy()
        for h, x in zip(hashes, (observed, truth)):
            h.update(np.ascontiguousarray(x, dtype='<f4').tobytes())
        for m, metric in out.items():
            if m == 'reference':
                x = ref
            elif m == 'bicubic':
                x = F.interpolate(low, scale_factor=4, mode='bicubic', align_corners=False).clamp(0, 1)
            elif m == 'BasicVSR':
                x = raw.clamp(0, 1)
            elif m == 'Projected-BasicVSR':
                x = project(raw, low, c.protocol)
            else:
                x, trace = restore(raw, low, bounds, sys.reader, sys.model, masks, c.protocol, a.cfg,
                                   POLICIES[m], audit_rgb8=c.domain != 'disfa', discard=skip, motion=motion,
                                   audit_continuation=(m == 'fixed_depth'))
                prescribed = prescribed_window(c, start, n, sys.cal)
                scope = ('prespecified_DISFA_window' if prescribed else
                         'other_DISFA_window' if c.domain == 'disfa' else 'transfer_without_coverage')
                window = dict(start=start,
                         length=n,
                         discard=skip,
                         rounds=trace,
                         au_scope=scope, mean_au_interval_width=(bounds[1] - bounds[0]).mean().item(),
                         full_range_box=bool((bounds[0] == 0).all() and (bounds[1] == 1).all()),
                         au_multiplier=sys.cal['multiplier'])
                if prescribed:
                    y = torch.as_tensor(labels(c.row.au, c.length), device=low.device)
                    window['complete_labels'] = bool(y.isfinite().all())
                    if window['complete_labels']:
                        window['covered'] = bool(((bounds[0] <= y) & (y <= bounds[1])).all())
                metric.log.append(window)
            metric.add(x[skip:].cpu().numpy(), truth, observed, brow_eye)
    return [
        dict(m.finish(k), lr_sha256=hashes[0].hexdigest(), hr_sha256=hashes[1].hexdigest())
        for k, m in out.items()
    ]


def external_clip(c, a, methods, probe, reader):
    records = []
    for name, stream in methods.items():
        metric = Scores(c, a, probe, reader)
        hashes = [sha256(), sha256()]
        for start in range(0, c.length, 16):
            n = min(16, c.length - start)
            low, truth = c.pair(start, n)
            for h, x in zip(hashes, (low, truth)):
                h.update(np.ascontiguousarray(x, dtype='<f4').tobytes())
            frames = list(islice(stream, n))
            if len(frames) != n:
                raise ValueError(f'{c.name}: missing {name} predictions')
            metric.add(np.stack(frames), truth, low)
        if next(stream, None) is not None:
            raise ValueError(f'{c.name}: excess predictions')
        records.append(
            dict(metric.finish(name), lr_sha256=hashes[0].hexdigest(), hr_sha256=hashes[1].hexdigest()))
    return records


DIAGNOSTICS = ('windows_scored', 'uniform_fallback', 'windows_with_active_pairs', 'mouth_steps', 'brow_steps',
               'tail_stops', 'holds', 'action_reads', 'candidates', 'rejected_pixel', 'rejected_action',
               'rejected_anchor', 'rejected_direction', 'nonzero_windows', 'rounds_with_active_check',
               'rounds_changed_by_direction', 'continuations', 'proposals_after_tail', 'tail_violations',
               'prespecified_windows', 'coverage_assessed', 'covered_windows')


def clip_record(record):
    """Keep the full per-round trace on disk; aggregate large test folds with scalar records."""
    row = {k: v for k, v in record.items() if k != 'windows'}
    wins = record['windows']
    if wins:
        steps = [step for win in wins for step in win['rounds']]
        row.update(windows_scored=len(wins),
                   budget_trials=sum(s['budget_trials'] for s in steps),
                   budget_offered_rounds=sum(s['budget_trials'] > 0 for s in steps),
                   budget_selected_rounds=sum(s['selected_budget'] for s in steps),
                   budget_limited_cells=sum(s['limited_cells'] for s in steps),
                   interval_width_sum=sum(w['mean_au_interval_width'] for w in wins),
                   full_range_windows=sum(w['full_range_box'] for w in wins),
                   nonzero_windows=sum(any(s['event'] == 'accepted' for s in w['rounds']) for w in wins),
                   rounds_with_active_check=sum(s['event'] != 'tail' and s['active_pairs'] > 0
                                                for w in wins if w['rounds'][0]['policy']['direction']
                                                for s in w['rounds']),
                   rounds_changed_by_direction=sum(s.get('direction_decision_changed', False) for s in steps),
                   prespecified_windows=sum(w['au_scope'] == 'prespecified_DISFA_window' for w in wins),
                   coverage_assessed=sum('covered' in w for w in wins),
                   covered_windows=sum(w.get('covered', False) for w in wins),
                   uniform_fallback=sum(w['rounds'][0]['fallback'] for w in wins),
                   windows_with_active_pairs=sum(w['rounds'][0]['active_pairs'] > 0 for w in wins),
                   mouth_steps=sum(s['selected'] == 'mouth' for s in steps),
                   brow_steps=sum(s['selected'] == 'brow' for s in steps),
                   tail_stops=sum(s['event'] == 'tail' for s in steps),
                   holds=sum(s['event'] == 'hold' for s in steps))
        for k in ('candidates', 'rejected_pixel', 'rejected_action', 'rejected_anchor', 'rejected_direction'):
            row[k] = sum(s[k] for s in steps)
        row['action_reads'] = len(wins) + row['candidates'] - row['rejected_pixel']
        if 'mean_motion_support' in wins[0]['rounds'][0]:
            row['motion_support_sum'] = sum(w['rounds'][0]['mean_motion_support'] for w in wins)
        continued = [s for s in steps if 'continuation' in s]
        row['continuations'] = len(continued)
        row['proposals_after_tail'] = sum(s['continuation']['additional_proposals'] for s in continued)
        row['tail_violations'] = sum(
            s['continuation']['pixel_change'] > s['pixel_tail'] + 1e-10 or
            s['continuation']['worst_absolute_loss_change'] > s['loss_tail'] + 1e-10 for s in continued)
        exports = [s['rgb8_audit'] for s in steps if 'rgb8_audit' in s]
        if exports:
            row['export_windows'] = len(exports)
            for k in exports[0]:
                row['export_' + k] = sum(e[k] for e in exports)
    return row


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[r['domain'], r['method']].append(r)
    rows = []
    pairs = []
    for (domain, method), items in groups.items():
        by = defaultdict(list)
        for r in items:
            by[r['group']].append(r)

        def mean(col):
            groups_with_values = []
            for vs in by.values():
                values = [r[col] for r in vs if r.get(col) is not None]
                if values:
                    groups_with_values.append(np.mean(values))
            return float(np.mean(groups_with_values)) if groups_with_values else None

        m = mean('mse')
        d = dict(domain=domain,
                 method=method,
                 groups=len(by),
                 clips=len(items),
                 frames=sum(r['frames'] for r in items),
                 mse=m,
                 psnr=(-10 * math.log10(m) if m > 0 else None),
                 ssim=mean('ssim'))
        if method == 'reference':
            d.update(mse=None, psnr=None, ssim=None)
        if any('brow_eye_contrast_mae' in r for r in items):
            d.update(brow_eye_contrast_mae=mean('brow_eye_contrast_mae'),
                     brow_eye_scored_clips=sum('brow_eye_contrast_mae' in r for r in items))
        if domain == 'dfew':
            d.update(metrics([r['label'] for r in items], [r['prediction'] for r in items]))
            total = sum(r['rgb8_blocks'] for r in items)
            failed = sum(r['rgb8_inconsistent_blocks'] for r in items)
            d.update(rgb8_blocks=total, rgb8_inconsistent_blocks=failed, rgb8_inconsistent_fraction=failed/total,
                     rgb8_max_excess_code=max(r['rgb8_max_excess_code'] for r in items))
        if domain == 'disfa':
            n = sum(r['changing_pairs'] for r in items)
            wrong = sum(r['au12_reversed_pairs'] + r['au12_flat_pairs'] for r in items)
            boundary = sum(r['boundary_changing_pairs'] for r in items)
            boundary_correct = sum(r['boundary_correct_pairs'] for r in items)
            d.update(probe_au_mae=mean('au_mae_0_5'),
                     probe_au12_mae=mean('au12_mae_0_5'),
                     au12_changing_pairs=n,
                     au12_direction_accuracy=(1 - wrong / n if n else None),
                     boundary_changing_pairs=boundary, within_window_changing_pairs=n-boundary,
                     boundary_direction_accuracy=boundary_correct / boundary if boundary else None,
                     within_window_direction_accuracy=((n-wrong-boundary_correct)/(n-boundary)
                                                       if n > boundary else None))
        if 'windows_scored' in items[0]:
            for k in DIAGNOSTICS:
                d[k] = sum(r[k] for r in items)
            for k in ('budget_trials', 'budget_offered_rounds', 'budget_selected_rounds', 'budget_limited_cells'):
                d[k] = sum(r[k] for r in items)
            if d['budget_offered_rounds']:
                d['budget_selected_fraction_when_offered'] = d['budget_selected_rounds']/d['budget_offered_rounds']
            if 'motion_support_sum' in items[0]:
                d['window_mean_motion_support'] = sum(r['motion_support_sum'] for r in items)/d['windows_scored']
            if d['coverage_assessed']:
                d['prespecified_joint_coverage'] = d['covered_windows'] / d['coverage_assessed']
            d['window_mean_au_interval_width'] = sum(r['interval_width_sum'] for r in items) / d['windows_scored']
            d['full_range_windows'] = sum(r['full_range_windows'] for r in items)
            if d['rounds_with_active_check']:
                d['direction_changed_fraction'] = d['rounds_changed_by_direction'] / d['rounds_with_active_check']
            for k in items[0]:
                if k.startswith('export_'):
                    d[k] = sum(r[k] for r in items)
        rows.append(d)
        if method != 'full' and method != 'reference' and (domain, 'full') in groups:
            full = {(r['group'], r['clip']): r for r in groups[domain, 'full']}
            if set(full) != {(r['group'], r['clip']) for r in items}:
                raise ValueError('unequal paired clip roster')
            for group, vs in by.items():
                matched = [full[group, r['clip']] for r in vs]
                before = np.mean([r['mse'] for r in vs])
                after = np.mean([r['mse'] for r in matched])
                p = dict(domain=domain,
                         group=group,
                         comparator=method,
                         clips=len(vs),
                         full_minus_other_mse=after - before,
                         full_minus_other_ssim=np.mean([r['ssim']
                                                        for r in matched]) - np.mean([r['ssim'] for r in vs]),
                         full_minus_other_psnr=10 *
                         math.log10(before / after) if min(before, after) > 0 else None)
                if domain == 'dfew':
                    p.update(
                        wrong_to_correct=sum(a['label'] == a['prediction'] and b['label'] != b['prediction']
                                             for a, b in zip(matched, vs)),
                        correct_to_wrong=sum(a['label'] != a['prediction'] and b['label'] == b['prediction']
                                             for a, b in zip(matched, vs)))
                pairs.append(p)
    return rows, pairs


def paired_intervals(records, replicates=2000):
    """Percentile bootstrap of independent comparison units, preserving method pairing."""
    by = defaultdict(dict)
    for row in records:
        by[row['domain'], row['method']][row['group'], row['clip']] = row
    out = []
    for (domain, method), other in sorted(by.items()):
        if method in ('full', 'reference'):
            continue
        ours = by[domain, 'full']
        if ours.keys() != other.keys():
            raise ValueError('unmatched paired records for bootstrap')
        grouped = defaultdict(list)
        for key in sorted(ours):
            grouped[key[0]].append(
                [ours[key]['mse'], other[key]['mse'], ours[key]['ssim'] - other[key]['ssim']])
        pairs = np.asarray([np.mean(v, axis=0) for v in grouped.values()])
        if len(pairs) < 2 or np.any(pairs[:, :2] <= 0):
            continue
        rng = np.random.default_rng(17)
        stats = []
        # Limit memory for thousands of DFEW clips.
        for start in range(0, replicates, 64):
            indices = rng.integers(0, len(pairs), (min(64, replicates - start), len(pairs)))
            avg = pairs[indices].mean(1)
            stats.extend(zip(10 * np.log10(avg[:, 1] / avg[:, 0]), avg[:, 2]))
        lo, hi = np.quantile(stats, [.025, .975], axis=0)
        avg = pairs.mean(0)
        out.append(
            dict(domain=domain,
                 comparator=method,
                 units=len(pairs),
                 replicates=replicates,
                 delta_psnr=10 * np.log10(avg[1] / avg[0]),
                 lo95_psnr=lo[0],
                 hi95_psnr=hi[0],
                 delta_ssim=avg[2],
                 lo95_ssim=lo[1],
                 hi95_ssim=hi[1]))
    return out
