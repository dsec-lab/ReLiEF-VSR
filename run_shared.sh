#!/usr/bin/env bash
set -euo pipefail
code="$(cd "$(dirname "$0")" && pwd)"
project="${RELIEF_PROJECT:-$(cd "$code/.." && pwd -P)}"
py="${RELIEF_PYTHON:-$project/.venv/bin/python}"
export PYTHONPATH="${DICFACE_STORE:-$project/external/dicface_iccv2025}/python-deps${PYTHONPATH:+:$PYTHONPATH}"
stage="${1:-help}"
if [[ "$stage" == help || "$stage" == --help ]]; then
    echo "bash run_shared.sh {all|train|test|compare|ablate|architecture|five|multimodal} [--fold 1] [study options]"
    exit 0
fi
shift
cd "$code"
if [[ "$stage" == multimodal ]]; then
    "$py" -u -m relief.study.runner reader-cache --project "$project" "$@"
    exec "$py" -u -m relief.study.runner multimodal --project "$project" "$@"
elif [[ "$stage" == five ]]; then
    for arg in "$@"; do
        case "$arg" in --fold*|--out*|--dfew*) echo 'five sets its own per-fold manifest and output folder' >&2; exit 2 ;; esac
    done
    for fold in 1 2 3 4 5; do
        if [[ ! -f "$project/data/dfew_prepared_mean4/fold_$fold/manifest.csv" ]]; then
            RELIEF_PROJECT="$project" DFEW_FOLD="$fold" DFEW_PREPARED="$project/data/dfew_prepared_mean4" bash run_dfew.sh prepare
        fi
        bash "$code/run_shared.sh" all --fold "$fold" "$@"
    done
    exec "$py" -m relief.study.folds "$project/runs/ReLiEF-VSR_20261207_2154"
elif [[ "$stage" == all ]]; then
    for step in train test compare ablate architecture; do
        "$py" -u -m relief.study.runner "$step" --project "$project" "$@"
    done
else
    exec "$py" -u -m relief.study.runner "$stage" --project "$project" "$@"
fi
