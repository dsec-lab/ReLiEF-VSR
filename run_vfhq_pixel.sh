#!/usr/bin/env bash
# VFHQ blind x4, source-disjoint, paired reconstruction experiment.
set -euo pipefail

code_dir="$(cd "$(dirname "$0")" && pwd)"
project="${RELIEF_PROJECT:-$(cd "$code_dir/.." && pwd -P)}"
python_bin="${RELIEF_PYTHON:-$project/.venv/bin/python}"
official="${RELIEF_VFHQ_MANIFEST:-$project/data/VFHQ-Test/prepared_blind4/manifest.csv}"
weights_root="${RELIEF_WEIGHTS_DIR:-$project/weights/Blind-Setting-X4}"
experiment="${RELIEF_EXPERIMENT:-$project/runs/vfhq_blind4_source_holdout}"
split="$experiment/split"
context="${RELIEF_BASE_CONTEXT:-patch}"
supervision="${RELIEF_SUPERVISION:-accepted}"
width="${RELIEF_WIDTH:-64}"
case "$context/$supervision" in
  patch/accepted) arm="$experiment" ;;
  full/accepted|patch/proposal|full/proposal) arm="$experiment/${context}_${supervision}" ;;
  *) echo "Expected RELIEF_BASE_CONTEXT=patch|full and RELIEF_SUPERVISION=accepted|proposal" >&2; exit 2 ;;
esac
case "$width" in
  64) ;;
  320) arm="$experiment/${context}_${supervision}_w$width" ;;
  *) echo "Expected RELIEF_WIDTH=64 or 320" >&2; exit 2 ;;
esac
fit="$arm/fit"
control="$arm/control"
scores="$arm/test"
base="$weights_root/BasicVSR/net_g_300000.pth"
gan="$weights_root/BasicVSR-GAN/net_g_400000.pth"
device="${RELIEF_DEVICE:-cuda}"

case "${1:-}" in
  -h|--help)
    cat <<'HELP'
Usage: bash run_vfhq_pixel.sh {split|train|control|audit|test|output-dir}
split    Create the source-disjoint manifest once.
train    Fit the capped refiner and select the checkpoint on validation videos.
control  Fit a matched uncapped refiner with the same settings.
audit    Replay the selected capped checkpoint on validation videos.
test     Score the selected capped/uncapped models and baselines on the holdout.
output-dir  Print the training and evaluation directory for the selected settings.

Set RELIEF_BASE_CONTEXT=full to run BasicVSR on the full training frames before cropping.
Set RELIEF_SUPERVISION=proposal to supervise the full RGB proposal with the same MSE.
Set RELIEF_WIDTH=320 to train the wider refiner. The default width is 64.
Each variant has its own output directory and reuses the original split.
Apply the same settings to train, control, audit and test for a given variant.
HELP
    ;;
  output-dir)
    printf '%s\n' "$arm"
    ;;
  split)
    args=(--manifest "$official" --out "$split" --seed 42)
    if [[ -n "${RELIEF_GROUPS_CSV:-}" ]]; then
      args+=(--groups-csv "$RELIEF_GROUPS_CSV")
    fi
    exec "$python_bin" "$code_dir/run.py" vfhq_source_split "${args[@]}"
    ;;
  train|control)
    schedule=capped
    destination="$fit"
    if [[ "$1" == control ]]; then
      schedule=uncapped
      destination="$control"
    fi
    exec "$python_bin" "$code_dir/run.py" vfhq_pixel_run train "$split/manifest.csv" "$destination" \
      --base "$base" --schedule "$schedule" --epochs "${RELIEF_EPOCHS:-10}" \
      --base-context "$context" --supervision "$supervision" --width "$width" --frames 7 --rounds 3 --device "$device"
    ;;
  audit)
    exec "$python_bin" "$code_dir/run.py" audit_vfhq_dev --run "$experiment" --checkpoint "$fit/best.pt" \
      --base "$base" --device "$device"
    ;;
  test)
    exec "$python_bin" "$code_dir/run.py" vfhq_pixel_run test "$split/manifest.csv" "$scores" \
      --base "$base" --checkpoint "$fit/best.pt" --uncapped-checkpoint "$control/best.pt" \
      --gan "$gan" --device "$device"
    ;;
  *)
    echo "Usage: bash run_vfhq_pixel.sh {split|train|control|audit|test|output-dir}" >&2
    exit 2
    ;;
esac
