#!/bin/bash
set -euo pipefail
cd /home/dky/RoboDojo
export PYTHONPATH="$PWD:$PWD/libero_probe/.policy_packages:$PWD/libero_probe"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TZ=Asia/Taipei
exec /home/dky/vla-failure-recovery/.venvs/openpi/bin/python -B -m "$@"
