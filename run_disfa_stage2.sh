#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
project="${RELIEF_PROJECT:-$(cd .. && pwd -P)}"
args=()
if [[ -n "${DISFA_RAW:-}" ]]; then args+=(--raw "$DISFA_RAW"); fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTHONPATH="${DICFACE_STORE:-$project/external/dicface_iccv2025}/python-deps${PYTHONPATH:+:$PYTHONPATH}"
exec "${RELIEF_PYTHON:-$project/.venv/bin/python}" -m relief.datasets.disfa.stage2 "${1:-all}" \
  --project "$project" --device cuda:0 "${args[@]}" "${@:2}"
