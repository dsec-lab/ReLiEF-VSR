#!/usr/bin/env bash
# Numeric experiments for the received VFHQ/DFEW/DISFA releases.
set -euo pipefail
code="$(cd "$(dirname "$0")" && pwd)"
cd "$code"
export RELIEF_PROJECT="${RELIEF_PROJECT:-$(cd "$code/.." && pwd -P)}"
export RELIEF_PYTHON="${RELIEF_PYTHON:-$RELIEF_PROJECT/.venv/bin/python}"
export RELIEF_DEVICE="${RELIEF_DEVICE:-cuda}"
export DICFACE_STORE="${DICFACE_STORE:-$RELIEF_PROJECT/external/dicface_iccv2025}"
export PYTHONPATH="$DICFACE_STORE/python-deps${PYTHONPATH:+:$PYTHONPATH}"
export RELIEF_BASE_CONTEXT="${RELIEF_BASE_CONTEXT:-full}"
export RELIEF_WIDTH="${RELIEF_WIDTH:-64}"
py="$RELIEF_PYTHON"
project="$RELIEF_PROJECT"
dev="$RELIEF_DEVICE"

check_training() {
    "$py" - "$@" <<'PY'
import hashlib, json, sys
from pathlib import Path
folder, manifest, wanted = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
settings = json.loads((folder / 'run.json').read_text())
history = folder / 'history.jsonl'
rows = ([json.loads(line) for line in history.read_text().splitlines()] if history.is_file()
        else json.loads((folder / 'history.json').read_text()))
epochs = [r['epoch'] for r in rows]
if (settings['settings']['epochs'] != wanted or epochs != list(range(1, wanted+1))
        or settings['manifest_sha256'] != hashlib.sha256(manifest.read_bytes()).hexdigest()
        or not (folder/'best.pt').is_file()):
    raise SystemExit(f'Incomplete training or different configuration in {folder}. '
                     'Use the original settings or a fresh run directory (DFEW_RUN or RELIEF_EXPERIMENT).')
PY
}

case "${1:-}" in
  vfhq)
    exp="${RELIEF_EXPERIMENT:-$project/runs/vfhq_blind4_source_holdout}"
    manifest="$exp/split/manifest.csv"
    weights="${RELIEF_WEIGHTS_DIR:-$project/weights/Blind-Setting-X4}"
    if [[ ! -s "$manifest" ]]; then
        if [[ ! -s "${RELIEF_VFHQ_MANIFEST:-$project/data/VFHQ-Test/prepared_blind4/manifest.csv}" ]]; then
            "$py" "$code/run.py" prepare_vfhq_test --data-root "$project/data/VFHQ-Test" --weights "$weights/BasicVSR/net_g_300000.pth" --device "$dev"
        fi
        bash run_vfhq_pixel.sh split
    fi
    arm="$(bash run_vfhq_pixel.sh output-dir)"
    for stage in train control; do
        folder="$arm/control"
        if [[ "$stage" == train ]]; then folder="$arm/fit"; fi
        if [[ ! -d "$folder" ]]; then bash run_vfhq_pixel.sh "$stage"; fi
        check_training "$folder" "$manifest" "${RELIEF_EPOCHS:-10}"
    done
    if [[ ! -s "$arm/test/run.json" ]]; then bash run_vfhq_pixel.sh test; fi
    bash run_vfhq_dicface.sh
    comparison="${RELIEF_COMPARE_DIR:-$arm/dicface_iccv2025}/comparison"
    report="$(dirname "$comparison")/psnr_ssim"
    if [[ ! -s "$report/summary.csv" ]]; then
        "$py" "$code/run.py" vfhq_sr_metrics --manifest "$manifest" --arm "$arm" --weights-dir "$weights" \
            --comparison "$comparison" --out "$report" --device "$dev"
    fi
    echo "$report/summary.csv"
    cat "$report/summary.csv"
    ;;
  disfa)
    # Pass study options (e.g. --windows 16) through to the native DISFA runner.
    shift
    work="${DISFA_RUN:-$project/runs/disfa_blockmean4}"
    raw="$("$py" "$code/run.py" disfa_sources "${DISFA_RAW:-$project/data}" "$project/data/disfa_left_au")"
    bash run_vfhq_dicface.sh setup
    if ! "$py" -c 'import face_alignment; assert hasattr(face_alignment.LandmarksType, "TWO_D")' >/dev/null 2>&1; then
        "$py" -m pip install 'face-alignment==1.4.1'
    fi
    "$py" "$code/run.py" run_disfa_study all --project "$project" --device "$dev" --raw "$raw" --work "$work" --dicface "$@"
    echo "$work/test/summary.csv"
    cat "$work/test/summary.csv"
    ;;
  dfew)
    export DFEW_FOLD="${2:-${DFEW_FOLD:-1}}"
    export DFEW_RUN="${DFEW_RUN:-$project/runs/dfew_mean4}"
    arm="$DFEW_RUN/fold_$DFEW_FOLD"
    manifest="${DFEW_PREPARED:-$project/data/dfew_prepared_mean4}/fold_$DFEW_FOLD/manifest.csv"
    if [[ ! -s "$manifest" ]]; then bash run_dfew.sh prepare; fi
    bash run_vfhq_dicface.sh setup
    if [[ ! -d "$arm/sr" ]]; then
        if [[ -z "${DFEW_INIT:-}" && ! -s "$project/runs/vfhq_blind4_source_holdout/full_accepted/fit/best.pt" ]]; then
            export DFEW_INIT=none
        fi
        echo "Training DFEW pixel refiner. Initialization: ${DFEW_INIT:-VFHQ full_accepted/fit/best.pt}"
        bash run_dfew.sh train
    fi
    check_training "$arm/sr" "$manifest" "${DFEW_EPOCHS:-5}"
    if [[ ! -s "$arm/export/run.json" ]]; then bash run_dfew.sh test; fi
    if [[ ! -s "$arm/sr_vs_dicface/run.json" ]]; then bash run_dfew.sh dicface; fi
    if [[ ! -s "$arm/sr_metrics/summary.csv" ]]; then "$py" "$code/run.py" dfew_sr_metrics "$arm"; fi
    echo "$arm/sr_metrics/summary.csv"
    cat "$arm/sr_metrics/summary.csv"
    if [[ "${DFEW_READER:-official}" == official ]]; then
        reader="${DFEW_OFFICIAL_ARCH:-mc3_18}_with_dicface"
        if [[ ! -s "$arm/$reader/metrics.csv" ]]; then bash run_dfew.sh official; fi
    elif [[ "$DFEW_READER" == compact ]]; then
        reader=compact_with_dicface
        if [[ ! -s "$arm/reader/best.pt" ]]; then bash run_dfew.sh reader; fi
        if [[ ! -s "$arm/$reader/metrics.csv" ]]; then bash run_dfew.sh score; fi
    else
        echo 'DFEW_READER must be official or compact' >&2
        exit 2
    fi
    echo "$arm/$reader/metrics.csv"
    cat "$arm/$reader/metrics.csv"
    ;;
  dfew-five)
    for fold in 1 2 3 4 5; do bash "$code/run_numeric.sh" dfew "$fold"; done
    reader="${DFEW_OFFICIAL_ARCH:-mc3_18}_with_dicface"
    if [[ "${DFEW_READER:-official}" == compact ]]; then reader=compact_with_dicface; fi
    report="${DFEW_RUN:-$project/runs/dfew_mean4}/mean_$reader/five_fold_mean.csv"
    if [[ ! -s "$report" ]]; then bash run_dfew.sh aggregate "$reader"; fi
    echo "$report"
    cat "$report"
    ;;
  *)
    echo 'bash run_numeric.sh {vfhq | disfa | dfew [1..5] | dfew-five}'
    exit 2
    ;;
esac
