#!/bin/bash
set -e
cd "$HOME/GuardAdapt"
source "$HOME/GuardAdapt/env_lerobot.sh"
cd "$HOME/GuardAdapt/outputs/nexarm_u03_eval_20261214"
sha256sum --strict --quiet -c SHA256SUMS
exec "$HOME/GuardAdapt/venvs/lerobot/bin/python" -B -u run.py "$@"
