#!/usr/bin/env bash
# Compare the released CVPR 2025 blind face video restorer on the existing source holdout.
set -euo pipefail
code="$(cd "$(dirname "$0")" && pwd)"
project="${RELIEF_PROJECT:-$(cd "$code/.." && pwd -P)}"
py="${RELIEF_PYTHON:-$project/.venv/bin/python}"
store="${BFVR_STORE:-$project/external/bfvr_stc_cvpr2025}"
weight="${BFVR_WEIGHT:-$store/ckpt-bfvr.pth}"
arm="${RELIEF_EXPERIMENT:-$project/runs/vfhq_blind4_source_holdout}/full_accepted"
release=https://github.com/Dixin-Lab/BFVR-STC/releases/download/init/ckpt-bfvr.pth
expected_bytes=568967721
export PYTHONPATH="${DICFACE_STORE:-$project/external/dicface_iccv2025}/python-deps${PYTHONPATH:+:$PYTHONPATH}"

test -s "$arm/dicface_iccv2025/psnr_ssim/summary.csv" || {
    echo "Expected the completed VFHQ blind4 comparison at $arm/dicface_iccv2025/psnr_ssim" >&2
    exit 1
}
"$py" -c 'import cv2, einops, numpy, torch, torchvision; print(torch.cuda.get_device_name(0))'
mkdir -p "$store"
repo="$("$py" - "$code" "$store" "${BFVR_SOURCE_ZIP:-}" <<'PY'
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

code, store = map(Path, sys.argv[1:3])
sys.path.insert(0, str(code))
from relief.datasets.vfhq.vfhq_bfvr_stc import REVISION, SOURCES, verify_sources

archive = Path(sys.argv[3]) if sys.argv[3] else None
target = store / ('source-' + REVISION)
for folder in (target, store / 'BFVR-STC'):
    if folder.is_dir():
        try:
            verify_sources(folder)
        except (ValueError, FileNotFoundError):
            if folder == target:
                raise
        else:
            print(folder.resolve())
            sys.exit(0)

with tempfile.TemporaryDirectory(dir=store) as scratch:
    ready = Path(scratch) / 'source'
    for name in SOURCES:
        (ready / name).parent.mkdir(exist_ok=True, parents=True)
    if archive is not None:
        with zipfile.ZipFile(archive) as upstream:
            for name in SOURCES:
                (ready / name).write_bytes(upstream.read(f'BFVR-STC-{REVISION}/{name}'))
    else:
        for name in SOURCES:
            url = f'https://raw.githubusercontent.com/Dixin-Lab/BFVR-STC/{REVISION}/{name}'
            result = subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error',
                                     '--retry', '2', '--connect-timeout', '15', '--max-time', '60',
                                     '--output', str(ready / name), url])
            if result.returncode:
                sys.exit('Source download failed. Set BFVR_SOURCE_ZIP to the official ZIP at '
                         f'https://github.com/Dixin-Lab/BFVR-STC/archive/{REVISION}.zip and rerun.')
    verify_sources(ready)
    try:
        ready.rename(target)
    except OSError:
        if not target.is_dir():
            raise
        verify_sources(target)
print(target.resolve())
PY
)"
if [[ ! -f "$weight" ]]; then
    if [[ -n "${BFVR_WEIGHT:-}" ]]; then
        echo "BFVR_WEIGHT points to a missing checkpoint: $weight" >&2; exit 1
    fi
    if [[ ! -f "$weight.part" || "$(wc -c < "$weight.part")" -ne "$expected_bytes" ]]; then
        if ! curl --fail --location --retry 3 --connect-timeout 25 --continue-at - --output "$weight.part" "$release"; then
            echo "Checkpoint download interrupted. Rerun to resume, or download $release and set BFVR_WEIGHT to the uploaded file." >&2
            exit 1
        fi
    fi
    [[ "$(wc -c < "$weight.part")" -eq "$expected_bytes" ]] || { echo "Incomplete BFVR-STC checkpoint download." >&2; exit 1; }
    mv "$weight.part" "$weight"
fi
[[ "$(wc -c < "$weight")" -eq "$expected_bytes" ]] || { echo "$weight: incorrect release size." >&2; exit 1; }
"$py" "$code/run.py" vfhq_bfvr_stc --repo "$repo" --weights "$weight" --arm "$arm" "$@"
