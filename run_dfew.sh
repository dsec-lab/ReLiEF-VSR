#!/usr/bin/env bash
# One official DFEW fold. Commands use separate pilot, fitting and held-out outputs.
set -euo pipefail
code="$(cd "$(dirname "$0")" && pwd)"
project="${RELIEF_PROJECT:-$(cd "$code/.." && pwd -P)}"
py="${RELIEF_PYTHON:-$project/.venv/bin/python}"
data="${DFEW_DATA:-$project/data/DFEW}"
out="${DFEW_RUN:-$project/runs/dfew_mean4}"
fold="${DFEW_FOLD:-1}"
case "$fold" in 1|2|3|4|5) ;; *) echo "DFEW_FOLD must be 1..5" >&2; exit 2 ;; esac
prep="${DFEW_PREPARED:-$project/data/dfew_prepared_mean4}"
manifest="$prep/fold_$fold/manifest.csv"
arm="$out/fold_$fold"
base="${DFEW_BASE:-$project/weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth}"
init="${DFEW_INIT:-$project/runs/vfhq_blind4_source_holdout/full_accepted/fit/best.pt}"
store="${DICFACE_STORE:-$project/external/dicface_iccv2025}"
export PYTHONPATH="$store/python-deps${PYTHONPATH:+:$PYTHONPATH}"
device="${RELIEF_DEVICE:-cuda}"
init_args=()
if [[ "$init" != none ]]; then init_args+=(--init-vfhq "$init"); fi
source_args=()
if [[ -n "${DFEW_FRAMES_ROOT:-}" ]]; then source_args+=(--frames-root "$DFEW_FRAMES_ROOT"); fi
reader_args=(--device "$device" --workers "${DFEW_WORKERS:-2}" --batch-size "${DFEW_BATCH:-4}")
# Bash 3.2 treats expansion of an empty array as unbound under set -u.
prepare_fold() {
    "$py" "$code/run.py" prepare_dfew prepare "$data" "$prep" --fold "$1" ${source_args[@]+"${source_args[@]}"}
}

case "${1:-}" in
  pilot|train|reader)
    if [[ ! -e "$manifest" ]]; then
        printf 'Preparing DFEW fold %s from %s before training. Manifest: %s\n' "$fold" "$data" "$manifest"
        prepare_fold "$fold"
    fi
    ;;
esac

case "${1:-help}" in
  inspect) exec "$py" "$code/run.py" prepare_dfew inspect "$data" --fold "$fold" ${source_args[@]+"${source_args[@]}"} ;;
  prepare|prepare-all)
    selected="$fold"
    if [[ "$1" == prepare-all ]]; then selected=all; fi
    prepare_fold "$selected"
    ;;
  pilot|train)
    dest="$arm/sr"
    epochs="${DFEW_EPOCHS:-5}"
    limits=()
    if [[ "$1" == pilot ]]; then
        dest="$arm/pilot/sr"
        epochs=1
        limits=(--max-train-clips 256 --max-dev-clips 64)
    fi
    exec "$py" "$code/run.py" dfew_sr train "$manifest" "$dest" --base "$base" ${init_args[@]+"${init_args[@]}"} \
      --device "$device" --width 64 --frames 7 --rounds 3 --epochs "$epochs" ${limits[@]+"${limits[@]}"}
    ;;
  test)
    exec "$py" "$code/run.py" dfew_sr evaluate "$manifest" "$arm/export" --split test --export \
      --base "$base" --checkpoint "$arm/sr/best.pt" --device "$device"
    ;;
  reader)
    exec "$py" "$code/run.py" dfew_expression train "$manifest" "$arm/reader" \
        --epochs "${DFEW_READER_EPOCHS:-10}" "${reader_args[@]}"
    ;;
  dicface)
    if [[ ! -d "$store/DicFace" || ! -f "$store/bfr_100k.pth" ]]; then
        echo "DicFace assets missing under $store. Run bash run_vfhq_dicface.sh setup." >&2
        exit 2
    fi
    "$py" "$code/run.py" dfew_dicface "$arm/export" "$arm/dicface" \
        --repo "$store/DicFace" --weights "$store/bfr_100k.pth" --device "$device"
    exec "$py" "$code/run.py" dfew_sr score "$manifest" "$arm/export" --external "DicFace=$arm/dicface" --out "$arm/sr_vs_dicface"
    ;;
  score|official|mae)
    extras=()
    suffix=native
    if [[ -f "$arm/sr_vs_dicface/summary.csv" ]]; then
        suffix=with_dicface
        extras=(--condition "DicFace=$arm/dicface")
    fi
    if [[ "$1" == official ]]; then
        arch="${DFEW_OFFICIAL_ARCH:-mc3_18}"
        exec "$py" "$code/run.py" dfew_official_reader score "$manifest" "$arm/export" "$arm/${arch}_$suffix" \
            --weights-root "$data/pretrained_weight/$arch" --arch "$arch" "${reader_args[@]}" ${extras[@]+"${extras[@]}"}
    elif [[ "$1" == mae ]]; then
        weight="${DFEW_MAE_WEIGHT:-$project/weights/MAE-DFER/fold_$fold.pth}"
        exec "$py" "$code/run.py" dfew_mae "$manifest" "$weight" "$arm/export" "$arm/mae_$suffix" \
            --checkpoint-fold "$fold" "${reader_args[@]}" ${extras[@]+"${extras[@]}"}
    else
        exec "$py" "$code/run.py" dfew_expression score "$manifest" "$arm/reader/best.pt" "$arm/export" "$arm/compact_$suffix" \
             "${reader_args[@]}" ${extras[@]+"${extras[@]}"}
    fi
    ;;
  aggregate)
    reader="${2:-compact_native}"
    sets=()
    for i in 1 2 3 4 5; do sets+=("$out/fold_$i/$reader"); done
    exec "$py" "$code/run.py" dfew_expression aggregate "$out/mean_$reader" "${sets[@]}"
    ;;
  help|-h|--help) echo 'bash run_dfew.sh {inspect|prepare|prepare-all|pilot|train|test|reader|dicface|score|official|mae|aggregate [reader_directory]}' ;;
  *) echo "Unknown stage: $1" >&2; exit 2 ;;
esac
