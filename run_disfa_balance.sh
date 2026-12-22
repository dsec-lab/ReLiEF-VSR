#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
project="${RELIEF_PROJECT:-$(cd .. && pwd -P)}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
export PYTHONPATH="${DICFACE_STORE:-$project/external/dicface_iccv2025}/python-deps${PYTHONPATH:+:$PYTHONPATH}"
exec "${RELIEF_PYTHON:-$project/.venv/bin/python}" -m relief.datasets.disfa.balance_run --project "$project" "$@"
