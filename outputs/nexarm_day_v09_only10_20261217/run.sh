#!/bin/bash
set -e
cd "$HOME/GuardAdapt"
source "$HOME/GuardAdapt/env_lerobot.sh"
cd "$HOME/GuardAdapt/outputs/nexarm_day_v09_only10_20261217"
sha256sum --strict --quiet -c SHA256SUMS
exec "$HOME/GuardAdapt/venvs/lerobot/bin/python" -B -u run.py "$@"
