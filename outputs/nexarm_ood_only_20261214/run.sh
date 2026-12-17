#!/bin/bash
set -e
cd "$HOME/GuardAdapt"
source "$HOME/GuardAdapt/env_lerobot.sh"
exec "$HOME/GuardAdapt/venvs/lerobot/bin/python" -u "$HOME/GuardAdapt/outputs/nexarm_ood_only_20261214/run.py" "$@"
