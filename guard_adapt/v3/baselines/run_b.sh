#!/bin/bash
set -euo pipefail
cd /home/dky/RoboDojo
module=${1:?expected a Phase 2B module}
shift
venv=/home/dky/vla-failure-recovery/.venvs/openpi
export PYTHONPATH="$PWD:$PWD/libero_probe/.policy_packages:$PWD/libero_probe"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TZ=Asia/Taipei
python=("$venv/bin/python" -B -m)
audit=("${python[@]}" guard_adapt.v3.baselines.phase2b_paths)
if [[ $module == phase2b_paths ]]; then
    exec "${audit[@]}" "$@"
fi
"${audit[@]}"
rc=0
"${python[@]}" "guard_adapt.v3.baselines.$module" "$@" || rc=$?
"${audit[@]}"
exit "$rc"
