"""Report DFEW only once all five official folds have complete matched outputs."""
import argparse
from pathlib import Path
import json
import numpy as np

from relief.data.video_data import csv_rows
from relief.evaluation.experiment import digest
from relief.study.runner import csv_atomic


def aggregate(root):
    for stage in ('test', 'compare', 'ablate', 'architecture'):
        roster = set()
        rows_by_method = {}
        design = None
        for fold in range(1, 6):
            run = root / f'fold_{fold}'
            meta = json.loads((run / 'design.json').read_text())
            options = {k: v for k, v in meta.items() if k not in ('fold', 'protocols')}
            if meta.get('sampling', {}).get('mode') == 'roster_passes':
                # The same pass budget yields different integer step counts for different fold sizes.
                options.pop('steps_per_domain')
            options['matched_domains'] = {k: v for k, v in meta['protocols'].items() if k != 'dfew'}
            if (design is not None and design != options) or meta['fold'] != fold:
                raise ValueError(f'{run}: fold or model/training configuration mismatch')
            design = options
            path = run / stage
            complete = json.loads((path / 'complete.json').read_text())
            for name, key in [('summary.csv', 'summary'), ('per_clip.csv', 'per_clip')]:
                if digest(path / name) != complete[key]:
                    raise ValueError(f'{path}: incomplete or changed {name}')
            data = [r for r in csv_rows(path / 'per_clip.csv') if r['domain'] == 'dfew']
            summary = {r['method']: r for r in csv_rows(path / 'summary.csv') if r['domain'] == 'dfew'}
            expected = {
                r['clip_id']
                for r in csv_rows(Path(meta['protocols']['dfew']['path'])) if r['split'] == 'test'
            }
            if roster & expected or (rows_by_method and set(rows_by_method) != set(summary)):
                raise ValueError(f'{path}: repeated test clip or unmatched methods')
            for method, row in summary.items():
                ids = [r['clip'] for r in data if r['method'] == method]
                if set(ids) != expected or len(ids) != len(expected):
                    raise ValueError(f'{path}: incomplete or duplicate {method} test predictions')
                rows_by_method.setdefault(method, []).append(row)
            roster.update(expected)
        results = []
        for method, rows in rows_by_method.items():
            item = dict(method=method, folds=5, distinct_test_clips=len(roster))
            for k in ('psnr', 'ssim', 'war', 'uar', 'macro_f1'):
                if rows[0][k]:
                    item['mean_fold_' + k] = float(np.mean([float(r[k]) for r in rows]))
            results.append(item)
        csv_atomic(root / f'dfew_five_fold_{stage}.csv', results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    aggregate(p.parse_args().root)
