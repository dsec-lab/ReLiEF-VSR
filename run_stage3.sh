#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
project="${RELIEF_PROJECT:-$(cd .. && pwd -P)}"
py="${RELIEF_PYTHON:-$project/.venv/bin/python}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
export PYTHONPATH="${DICFACE_STORE:-$project/external/dicface_iccv2025}/python-deps${PYTHONPATH:+:$PYTHONPATH}"
action="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
    calibrate) exec "$py" -m relief.datasets.disfa.freeze_calibration --project "$project" "$@" ;;
    prepare) exec "$py" -m relief.study.stage3_data --project "$project" "$@" ;;
    deps)
        "$py" -c 'from importlib.metadata import version; assert version("lpips")=="0.1.4"' 2>/dev/null || "$py" -m pip install 'lpips==0.1.4'
        exec "$py" -c "from relief.core.phase_loss import pretrained_lpips; pretrained_lpips('cpu'); print('LPIPS-Squeeze v0.1 ready')"
        ;;
    profile|train|keep-cache|transfer) exec "$py" -m relief.study.stage3 "$action" --project "$project" "$@" ;;
    help|--help|-h) echo 'bash run_stage3.sh {calibrate|prepare|deps|profile|train|keep-cache|transfer} [options]' ;;
    *) echo "unknown action: $action" >&2; exit 2 ;;
esac
