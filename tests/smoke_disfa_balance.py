"""Run both Stage 2 entries on a synthetic AVI fixture; never use these metrics as evidence."""
import csv
import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from relief.datasets.disfa import balance_run, repair
from tests.smoke_disfa_repair import setup


def main():
    torch.manual_seed(7431)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        baseline, detector = setup(root)
        with patch.dict(sys.modules, {'face_alignment': detector}), redirect_stdout(io.StringIO()):
            repair.run(baseline)
        print('Synthetic prior completed; exercising diagnose -> all.', flush=True)
        a = SimpleNamespace(stage='diagnose', baseline=baseline.out, original=None,
                            out=root/'balanced', base=baseline.base, device=torch.device('cpu'))
        with redirect_stdout(io.StringIO()):
            balance_run.run(a)
        assert not (a.out/'candidates').exists()
        with (a.out/'baseline/calibration_references.csv').open() as f:
            assert len(list(csv.DictReader(f))) == 9
        a.stage = 'all'
        with redirect_stdout(io.StringIO()):
            balance_run.run(a)
        assert (a.out/'comparison.md').stat().st_size > 0
        assert (a.out/'balanced_intervals.csv').stat().st_size > 0
        for k in ('hr-au','lr-au'):
            info = balance_run.read(a.out/'candidates'/k/'temporal_diff/dev.json')
            assert info['history'][0]['training_draw']
        assert not (baseline.previous/'data/test').exists()
        assert not (a.out/'data/test').exists()
        print('PASS: two fresh CPU fits, paired threshold/report replay, no test data on disk.')


if __name__ == '__main__':
    main()
