#!/bin/bash
set -e
cd "$HOME/GuardAdapt"
source "$HOME/GuardAdapt/env_lerobot.sh"
cd "$HOME/GuardAdapt/outputs/nexarm_short_v04_eval_20261215"
sha256sum --strict --quiet -c SHA256SUMS
exec "$HOME/GuardAdapt/venvs/lerobot/bin/python" -B -u run.py "$@"
