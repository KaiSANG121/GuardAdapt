#!/usr/bin/env bash
set -euo pipefail
root=/home/dky/RoboDojo
out="$root/outputs/guard_adapt_v3/overnight_p1_p2a"
cd "$root"
export PYTHONPATH="$root:$root/libero_probe/.policy_packages:$root/libero_probe:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_COMPILE_THREADS=1 TZ=Asia/Taipei
exec /home/dky/vla-failure-recovery/.venvs/openpi/bin/python -B -m guard_adapt.v3.driver_v3 >> "$out/run.log" 2>&1
