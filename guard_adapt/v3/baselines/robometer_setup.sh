#!/usr/bin/env bash
set -euo pipefail
root=/home/dky/RoboDojo/outputs/guard_adapt_v3
out="$root/phase2b_baselines"
venv="$root/robometer_venv"
bootstrap="$out/runtime/robometer-bootstrap"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH VIRTUAL_ENV
export HF_HOME="$root/hf_cache" HF_HUB_CACHE="$root/hf_cache/hub"
export UV_CACHE_DIR="$out/runtime/robometer-uv" UV_PYTHON_INSTALL_DIR="$out/runtime/robometer-python"
export UV_LINK_MODE=hardlink HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
mkdir -p "$HF_HOME"
uv=/home/dky/vla-failure-recovery/.tools/bin/uv
if [[ ! -x "$uv" ]]; then
    if [[ ! -x "$bootstrap/bin/uv" ]]; then
        /home/dky/vla-failure-recovery/.venvs/openpi/bin/python -B -m venv "$bootstrap"
        "$bootstrap/bin/python" -m pip install --no-cache-dir --disable-pip-version-check uv
    fi
    uv="$bootstrap/bin/uv"
fi
if [[ ! -x "$venv/bin/python" ]]; then
    "$uv" venv --python 3.12 "$venv"
fi
packages=('lerobot[robometer]==0.7.0' 'torch==2.8.0' 'torchvision==0.23.0')
if ! "$uv" pip install --python "$venv/bin/python" "${packages[@]}"; then
    "$uv" pip install --python "$venv/bin/python" --default-index https://pypi.tuna.tsinghua.edu.cn/simple "${packages[@]}"
fi
"$venv/bin/python" -I -B -c 'from lerobot.rewards.robometer import RobometerRewardModel'
