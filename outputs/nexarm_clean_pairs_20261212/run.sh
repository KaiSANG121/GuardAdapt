#!/bin/bash
set -e
cd "$HOME/GuardAdapt"
source "$HOME/GuardAdapt/env_lerobot.sh"
exec "$HOME/GuardAdapt/venvs/lerobot/bin/python" -u "$HOME/GuardAdapt/outputs/nexarm_clean_pairs_20261212/run.py" "$@"
