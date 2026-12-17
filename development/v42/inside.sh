set -euo pipefail
base=$(dirname "$0")
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1
py=/home/dky/vla-failure-recovery/.venvs/openpi/bin/python
o=outputs/guard_adapt_v4/dev_b0_b1
test ! -e /dev/nvidia0
test ! -e outputs/guard_adapt_v4/sealed_v2
test ! -e "$o/guardadapt_v4_dev_lock.json"
test ! -w guard_adapt/v4
test ! -w guard_adapt/v4_sealed_v2
test -w "$o"
test "$(stat -c %i "$o")" = "$(stat -c %i "$GA_CHECK_DIR/dev_b0_b1")"
sha256sum -c --quiet "$base/v4.sha256"
echo "mounts OK; historical v4 outputs hidden; source read-only; GPU devices hidden"
cp "$base/test_supervisor.py" /tmp/
ln -s "$PWD/guard_adapt" /tmp/guard_adapt
"$py" -B -W error /tmp/test_supervisor.py -v
export GA_DEADLINE_EPOCH=1 GA_WAIT_SECONDS=1 GA_WORKER_SECONDS=1 GA_MAX_ATTEMPTS=1
if bash guard_adapt/v3/phase3/run.sh guard_adapt.v4.v42_supervise > /tmp/negative 2>&1; then exit 1; fi
grep -q 'TimeoutError: Dev budget exhausted' /tmp/negative || { cat /tmp/negative; exit 1; }
echo 'real launcher and seal initialization OK; expired budget rejected'
test ! -e "$o/v42_gpu.log"
test ! -e "$o/v42_supervision.json"
# Fresh validation output for every run, unrelated to the future Dev workspace.
export GA_DEADLINE_EPOCH=$(($(date +%s)+60))
test ! -e "$o/v42_gpu.log"
printf '%s\n' '{"status":"HOLD","phase_c_released":false,"sealed_hits":0}' > "$o/phase_b_v42_seed0_gate.json"
bash guard_adapt/v3/phase3/run.sh guard_adapt.v4.v42_supervise
test ! -e "$o/v42_supervision.json" && test ! -e "$o/v42_gpu.log"
echo "real launcher HOLD exit OK"
mv "$o/phase_b_v42_seed0_gate.json" "$o/synthetic-hold.json"
exec 8>"$o/gpu.lock"
flock -n 8
if bash guard_adapt/v3/phase3/run.sh guard_adapt.v4.v42_supervise >/tmp/locked 2>&1; then exit 1; fi
grep -q 'TimeoutError: Dev budget exhausted' /tmp/locked || { cat /tmp/locked; exit 1; }
"$py" -B - "$o" <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1])
j=json.loads((p/'v42_supervision.json').read_bytes())
assert j['status']=='stopped' and j['attempts']==0 and j['reason']=='TimeoutError'
assert not (p/'v42_gpu.log').exists()
print('real lock wait timeout OK; worker attempts=0; no GPU worker log')
PY
