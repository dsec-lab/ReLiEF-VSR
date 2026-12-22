"""Repeat the Stage 2 training comparison using only the prepared 9/3/9 subjects."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
from time import monotonic

import torch

from relief import project_root
from relief.core.basicvsr_backbone import load_basicvsr
from relief.data.clips import manifest, one_per_subject
from relief.datasets.disfa.activity_sampling import BALANCED_POLICY
from relief.datasets.disfa.amplitude_diagnostics import collect_amplitudes, write_amplitudes
from relief.datasets.disfa.balance_report import write_comparison
from relief.datasets.disfa.repair import FLOOR, KINDS, dev_key, predictions, verified_model
from relief.datasets.disfa.stage2 import check_device, train_arm
from relief.datasets.disfa.stage2_metrics import health
from relief.datasets.disfa.stage2_cache import below
from relief.evaluation.experiment import digest
from relief.study.fit import checked_metadata, json_write


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def cohort_rows(root, group, roster, saved_events=None):
    """Open only the specific subject manifest in the frozen split. Never scan sibling folders."""
    if group not in ('train', 'dev', 'calibration'):
        raise ValueError(f'unavailable split: {group}')
    combined = []
    stamp = hashlib.sha256()
    for sid in roster[group]:
        folder = below(root, 'data', group, sid)
        spec = below(folder, 'source.json')
        plan = read(spec)
        starts = plan['all_starts' if group == 'train' else 'ranked_frame_starts']
        requested = [f'w{n:06d}' for n in starts]
        prepared = below(folder, 'prepared')
        index = below(prepared, 'manifest.csv')
        rows = manifest(index)
        allowed = set(requested)
        if len(allowed) != len(requested):
            raise ValueError(f'{sid}: duplicate window in previous plan')
        for row in rows:
            clip = row['clip']
            if (row['split'], row['subject'], row['source'], row['dataset'], row['protocol']) != (
                    group, sid, sid, 'disfa', 'blockmean4') or clip not in allowed:
                raise ValueError(f'{sid}/{clip}: foreign row in frozen {group} roster')
            window = below(prepared, 'clips', sid, clip)
            for key in ('au', 'lr', 'hr'):
                path = row[key]
                valid_names = ('hr.npy', 'hr_u8.npy') if key == 'hr' else (key + '.npy',)
                if path.name not in valid_names or path != below(window, path.name):
                    raise ValueError(f'{sid}/{clip}: invalid {key} path')
                stat = path.stat()
                signature = (sid, clip, key, path.name, stat.st_size, stat.st_mtime_ns)
                stamp.update(json.dumps(signature).encode())
            stamp.update(bytes.fromhex(digest(row['au'])))
        clips = {r['clip'] for r in rows}
        if one_per_subject(rows)[0]['clip'] != next(c for c in requested if c in clips):
            raise ValueError(f'{sid}: preassigned reference changed')
        if group == 'train':
            excluded = read(below(folder, 'alignment_outcomes.json'))['excluded_windows']
            rejected = {row['clip'] for row in excluded}
            if (clips | rejected != allowed or clips & rejected or len(rows) != saved_events[sid]['full']['windows']
                    or len(requested) != saved_events[sid]['planned']):
                raise ValueError(f'{sid}: full 1129 training roster changed')
        stamp.update(bytes.fromhex(digest(index)))
        stamp.update(bytes.fromhex(digest(spec)))
        combined.extend(rows)
    return combined, stamp.hexdigest()


def baseline_metadata(baseline, original):
    roster = read(Path(__file__).with_name('stage2_split.json'))
    active = {g: roster[g] for g in ('train', 'dev', 'calibration')}
    config = read(baseline / 'design.json')
    lock = read(baseline / 'reader_lock.json')
    original_config = read(original / 'design.json')
    if (read(original / 'split.json') != roster or config['roster'] != active
            or original_config['subject_split'] != digest(original / 'split.json')
            or config['previous_design'] != digest(original / 'design.json')
            or config['previous_selection'] != digest(original / 'selected.json')
            or config['base_sha256'] != original_config['base_sha256']
            or config['scale_floor_0_5'] != 5 * FLOOR or lock['design'] != digest(baseline / 'design.json')):
        raise ValueError('frozen split, audit, base or baseline model lock does not match the 1129 run')
    return active, config, lock['weights']


def load_pair(root, weights, roster, device):
    return tuple(verified_model(root, weights[kind], kind, 'temporal_diff',
                                roster['train'], device).eval() for kind in KINDS)


def diagnose(dest, rows, models):
    start = monotonic()
    dev = next(models[0].parameters()).device
    records = {g: collect_amplitudes(g, samples, *models, dev, focus_only=True)
               for g, samples in rows.items()}
    dest.mkdir(parents=True, exist_ok=True)
    message = write_amplitudes(dest, records)
    print(message, flush=True)
    print(f'Amplitude report {dest / "amplitude.md"} | {monotonic()-start:.1f} s', flush=True)


def run(a):
    check_device(a.device)
    baseline = a.baseline.resolve()
    original = (a.original or Path(read(baseline / 'design.json')['previous'])).resolve()
    a.out = a.out.resolve()
    if any(a.out == r or a.out in r.parents or r in a.out.parents for r in (baseline, original)):
        raise ValueError('baseline, original manifests and new outputs must use separate directories')
    roster, baseline_design, old_weights = baseline_metadata(baseline, original)
    rows, row_hashes = {}, {}
    for g in ('dev', 'calibration'):
        rows[g], row_hashes[g] = cohort_rows(original, g, roster)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        package = Path(__file__).resolve().parents[2]
        # Bind both commands to the same baseline, draws, sources and prespecified policy.
        checked_metadata(a.out / 'protocol.json', {
            'baseline_design': digest(baseline / 'design.json'), 'baseline_weights': old_weights,
            'evaluation_rosters': row_hashes, 'training_policy': BALANCED_POLICY,
            'calibration': {'alpha': .10, 'lags': [1, 2, 4, 8]},
            'sources': {str(p.relative_to(package)): digest(p) for p in sorted(package.rglob('*.py'))},
        })
        old_pair = load_pair(baseline, old_weights, roster, a.device)
        # Commit outputs as a unit to permit diagnose -> all and interrupted retries.
        old_dir = a.out / 'baseline'
        if not old_dir.exists():
            with tempfile.TemporaryDirectory(dir=a.out) as tmp:
                stage = Path(tmp) / 'diagnosis'
                diagnose(stage, rows, old_pair)
                stage.rename(old_dir)
        else:
            print((old_dir / 'amplitude.md').read_text(), flush=True)
        if a.stage == 'diagnose':
            return
        if digest(a.base) != baseline_design['base_sha256']:
            raise ValueError('evaluation needs the identical BasicVSR base recorded in 1129/design.json')
        del old_pair
        train, train_stamp = cohort_rows(baseline, 'train', roster, read(baseline / 'training_events.json'))
        a.encoder, a.rate, a.epochs = (baseline_design[k] for k in ('encoder', 'rate', 'epochs'))
        checked_metadata(a.out / 'design.json', {
            'protocol': digest(a.out / 'protocol.json'), 'train': train_stamp,
            'subjects': roster['train'], 'epochs': a.epochs, 'rate': a.rate,
            'encoder': a.encoder, 'device': str(a.device), 'torch': str(torch.__version__),
            'base_sha256': baseline_design['base_sha256'], 'selection': '1129 dev_key unchanged',
        })
        weights, selected_health = {}, {'baseline': {}, 'balanced': {}}
        for kind in KINDS:
            old_info = read(baseline / 'candidates' / kind / 'temporal_diff/dev.json')
            if old_info['checkpoint_sha256'] != old_weights[kind]:
                raise ValueError(f'{kind}: baseline dev result/checkpoint mismatch')
            selected_health['baseline'][kind] = old_info['health']
            info = train_arm(a, kind, 'temporal_diff', train, rows['dev'],
                             scale_floor=FLOOR if kind == 'lr-au' else 1e-4,
                             dev_selector=dev_key, activity_balanced=True)
            weights[kind] = info['checkpoint_sha256']
            selected_health['balanced'][kind] = info['health']
        # This is a dev-only checkpoint identity; it does not qualify the protocol for Stage 3.
        checked_metadata(a.out / 'reader_lock.json', {'design': digest(a.out / 'design.json'), 'weights': weights})
        new_pair = load_pair(a.out, weights, roster, a.device)
        diagnose(a.out / 'balanced', rows, new_pair)
        pairs = {'baseline': load_pair(baseline, old_weights, roster, a.device), 'balanced': new_pair}
        # Replay both model pairs on exactly the same dev inputs. Archive any
        # difference from the selection-time score (e.g. a changed runtime).
        metrics, replay = {}, {}
        for arm, models in pairs.items():
            metrics[arm], replay[arm] = {}, {}
            for kind, model in zip(KINDS, models):
                current = health(model, rows['dev'], kind, a.device)
                metrics[arm][kind] = current
                replay[arm][kind] = {
                    key: {'selected': selected_health[arm][kind][key], 'replayed': current[key]}
                    for key in ('mae_0_5', 'direction_acc', 'rise_acc', 'fall_acc', 'rises', 'falls')}
        json_write(a.out / 'dev_replay.json', replay)
        base = load_basicvsr(a.base, device=a.device, backend='upstream').eval().requires_grad_(False)
        records = {g: predictions(g, samples, pairs, base, a.device) for g, samples in rows.items()}
        write_comparison(a.out, records['dev'], records['calibration'], metrics)
        print((a.out / 'comparison.md').read_text(), flush=True)
        print(f'Completed report: {a.out / "comparison.md"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('diagnose', 'all'))
    parser.add_argument('--project', type=Path, default=project_root())
    parser.add_argument('--baseline', type=Path, help='completed 1129 full-window training run')
    parser.add_argument('--original', type=Path, help='2259 run, if moved since 1129')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda:0'))
    a = parser.parse_args()
    a.baseline = a.baseline or a.project/'runs/disfa_repair_20261208_1129'
    a.out = a.out or a.project/'runs/disfa_balance_20261208_1447'
    a.base = a.base or a.project/'weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth'
    run(a)


if __name__ == '__main__':
    main()
