#!/usr/bin/env bash
# Install the published KEEP model separately, then score the VFHQ blind4 holdout.
set -euo pipefail
code="$(cd "$(dirname "$0")" && pwd)"
project="${RELIEF_PROJECT:-$(cd "$code/.." && pwd -P)}"
repo="${KEEP_REPO:-$project/external/KEEP}"
prefix="${KEEP_ENV:-$project/external/keep-env}"
py="${KEEP_PYTHON:-$prefix/bin/python}"
revision=f382730e329d5924fcaf5344b392a6036ba59a4d

case "${1:-run}" in
  setup)
    mkdir -p "$(dirname "$repo")"
    if [[ ! -e "$repo" ]]; then
        git clone --recursive https://github.com/jnjaby/KEEP.git "$repo"
        git -C "$repo" checkout --detach "$revision"
        git -C "$repo" submodule update --init --recursive
    fi
    if [[ "$(git -C "$repo" rev-parse HEAD)" != "$revision" ]]; then
        echo "Existing KEEP checkout differs from the benchmark revision; set KEEP_REPO to a new path." >&2
        exit 1
    fi
    if [[ ! -x "$py" ]]; then
        conda create -y --prefix "$prefix" --override-channels -c conda-forge python=3.10 pip ffmpeg
    fi
    # Leave an existing GPU-enabled torch/torchvision pair intact.
    if ! "$py" -c 'import torch, torchvision; assert torch.cuda.is_available()' 2>/dev/null; then
        "$py" -m pip install torch==2.4.1 torchvision==0.19.1 --index-url "${KEEP_TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"
    fi
    "$py" -c 'import torch; print(torch.cuda.get_device_name(0), (torch.ones(1, device="cuda") + 1).item())'
    "$py" -m pip install 'setuptools<76' wheel cython 'numpy<2' 'opencv-python<4.12'
    # The benchmark only needs TensorBoard's importable runtime, not nightly training builds.
    "$py" -m pip install 'numpy<2' 'opencv-python<4.12' -r <(sed 's/^tb-nightly$/tensorboard/' "$repo/requirements.txt")
    # Upstream generates basicsr/version.py during setup. Inference imports the checkout directly.
    (cd "$repo" && "$py" setup.py --version && "$py" inference_keep.py --help >/dev/null)
    echo "KEEP environment ready."
    ;;
  run)
    test -x "$py" || { echo "Run bash run_vfhq_keep.sh setup first." >&2; exit 1; }
    shift || true
    PATH="$(dirname "$py"):$PATH" "${RELIEF_PYTHON:-$project/.venv/bin/python}" "$code/run.py" vfhq_keep_compare \
        --keep "$repo" --keep-python "$py" "$@"
    ;;
  *) echo "Usage: bash run_vfhq_keep.sh {setup|run}" >&2; exit 2 ;;
esac
