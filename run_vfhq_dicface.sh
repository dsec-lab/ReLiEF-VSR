#!/usr/bin/env bash
# Compare the frozen blind4 run with the released ICCV 2025 DicFace blind-restoration model.
set -euo pipefail

code="$(cd "$(dirname "$0")" && pwd)"
project="${RELIEF_PROJECT:-$(cd "$code/.." && pwd -P)}"
py="${RELIEF_PYTHON:-$project/.venv/bin/python}"
run="${RELIEF_EXPERIMENT:-$project/runs/vfhq_blind4_source_holdout}"
arm="$(bash "$code/run_vfhq_pixel.sh" output-dir)"
manifest="$run/split/manifest.csv"
work="${RELIEF_COMPARE_DIR:-$arm/dicface_iccv2025}"
inputs="$work"
prior="$run/dicface_iccv2025"
if [[ "$arm" != "$run" && -f "$prior/inputs.json" && -d "$prior/dicface_png" && -f "$prior/dicface_png.provenance.json" ]]; then
    inputs="$prior"
fi
store="${DICFACE_STORE:-$project/external/dicface_iccv2025}"
repo="$store/DicFace"
weight="$store/bfr_100k.pth"
revision=df08bb76d0512899d24dad2732fcb1adb79433a4
checksum=fb14b9d74f6b629d0b3f1f824cc7213eaa68a4759fbf2aa6a559a58cd7e297af
weight_url=https://huggingface.co/fudan-generative-ai/DicFace_model/resolve/165124a7c51e74d191ae9bbafec8eb80d4a6f81b/CodeFormer/bfr_100k.pth
weights="${RELIEF_WEIGHTS_DIR:-$project/weights/Blind-Setting-X4}"
device="${RELIEF_DEVICE:-cuda}"
model_pythonpath="$store/python-deps${PYTHONPATH:+:$PYTHONPATH}"

verify_weight() {
    printf '%s  %s\n' "$checksum" "$1" | sha256sum -c -
}

require_run() {
    for f in "$manifest" "$arm/test/clips.csv" "$arm/test/run.json" "$arm/fit/best.pt" "$arm/control/best.pt" \
             "$weights/BasicVSR/net_g_300000.pth" "$weights/BasicVSR-GAN/net_g_400000.pth"; do
        if [[ ! -s "$f" ]]; then echo "Missing completed blind4 run input: $f" >&2; exit 1; fi
    done
}

setup() {
    mkdir -p "$store"
    if [[ ! -e "$repo" ]]; then
        clone_dir="$(mktemp -d "$store/clone-XXXXXXXX")"
        (git -C "$clone_dir" init --quiet &&
         git -C "$clone_dir" fetch --quiet --depth 1 https://github.com/fudan-generative-vision/DicFace.git "$revision" &&
         git -C "$clone_dir" checkout --quiet --detach FETCH_HEAD)
        mv -T "$clone_dir" "$repo"
    fi
    if [[ "$(git -C "$repo" rev-parse HEAD)" != "$revision" ]]; then
        echo "DicFace checkout differs from the verified revision: $repo" >&2; exit 1
    fi
    git -C "$repo" diff --quiet HEAD -- basicsr || { echo "DicFace model sources have been edited: $repo" >&2; exit 1; }
    if ! PYTHONPATH="$model_pythonpath" "$py" -c 'import einops' 2>/dev/null; then
        "$py" -m pip install --target "$store/python-deps" --no-deps einops==0.8.1
    fi
    PYTHONPATH="$model_pythonpath" "$py" -c 'import cv2, einops, numpy, PIL, torch'
    if [[ "$device" == cuda* ]]; then
        "$py" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else "CUDA is unavailable in this Python environment")'
    fi
    if [[ ! -f "$weight" ]]; then
        curl --fail --location --retry 3 --continue-at - --output "$weight.part" "$weight_url"
        if ! verify_weight "$weight.part"; then
            invalid="$(mktemp "$store/rejected-weight-XXXXXXXX")"
            mv "$weight.part" "$invalid"
            echo "Incomplete or unexpected download saved at $invalid. Rerun to fetch a fresh copy." >&2
            exit 1
        fi
        mv "$weight.part" "$weight"
    else
        verify_weight "$weight"
    fi
}

prepare() {
    if [[ ! -f "$inputs/inputs.json" ]]; then
        "$py" "$code/run.py" vfhq_external_score prepare --run "$arm" --manifest "$manifest" --work "$inputs"
    fi
    if [[ ! -f "$work/reference_rgb8/run.json" ]]; then
        "$py" "$code/run.py" vfhq_pixel_run test "$manifest" "$work/reference_rgb8" \
            --base "$weights/BasicVSR/net_g_300000.pth" --checkpoint "$arm/fit/best.pt" \
            --uncapped-checkpoint "$arm/control/best.pt" --gan "$weights/BasicVSR-GAN/net_g_400000.pth" \
            --rgb8 --device "$device"
    fi
}

compare() {
    local pred="$inputs/dicface_png"
    if [[ ! -f "$pred.provenance.json" || ! -d "$pred" ]]; then
        PYTHONPATH="$model_pythonpath" "$py" "$code/run.py" vfhq_recent_infer --repo "$repo" --weights "$weight" \
            --input "$inputs/lr" --output "$pred" --device "$device" --window 5 --seed 0
    fi
    "$py" "$code/run.py" vfhq_external_score score --run "$arm" --manifest "$manifest" --work "$inputs" --reference "$work/reference_rgb8" \
        --predictions "$pred" --name DicFace --out "$work/comparison" --provenance "$pred.provenance.json"
    cat "$work/comparison/summary.csv"
}

case "${1:-all}" in
    all)
        require_run
        if [[ -f "$work/comparison/summary.csv" ]]; then
            "$py" - "$work/comparison/run.json" "$arm/test/run.json" <<'PY'
import hashlib, json, sys
from pathlib import Path

report, native = map(Path, sys.argv[1:])
expected = json.loads(report.read_text())['native_test_metadata_sha256']
if hashlib.sha256(native.read_bytes()).hexdigest() != expected:
    raise SystemExit(f'Existing comparison belongs to a different test run: {report}')
PY
            echo "Existing comparison: $work/comparison/summary.csv"
            cat "$work/comparison/summary.csv"; exit 0
        fi
        if [[ ! -d "$inputs/dicface_png" || ! -f "$inputs/dicface_png.provenance.json" ]]; then setup; fi
        prepare
        compare
        ;;
    setup) setup ;;
    prepare) require_run; prepare ;;
    compare) require_run; compare ;;
    *) echo "Usage: bash run_vfhq_dicface.sh [all|setup|prepare|compare]" >&2; exit 2 ;;
esac
