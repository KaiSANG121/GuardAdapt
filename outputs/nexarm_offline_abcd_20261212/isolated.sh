#!/usr/bin/env bash
# Private launcher. No connection to physical hardware.
set -eo pipefail
cd "$HOME/GuardAdapt"
D="$(cd "$(dirname "$0")" && pwd)"
source "$HOME/GuardAdapt/env.sh"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
P="$HOME/GuardAdapt/.venv/bin/python"
ep=http://127.0.0.1:8765
previous="$HOME/GuardAdapt/checkpoints/nexarm_arm_c_adapters/shift_v2_pool_ep08.pt"
id=$(cat outputs/serve_nexarm_pi05.pid)
[[ "$id" =~ ^[0-9]+$ ]] && [[ "$id" -gt 1 ]] || exit 4
[[ "$(ps -p "$id" -o args=)" == *"/real_robot/serve_nexarm_pi05.py --host 127.0.0.1 --port 8765"* ]] || exit 5
[[ "$(sha256sum "$previous"|cut -d' ' -f1)" == 7432f1ef026515f3fa77bc27e6f500e5d02e121bb1380166bd9f04dd3b4872ce ]] || exit 6
curl -fsS "$ep/health" > "$D/before_$1.json"
"$P" - "$D/before_$1.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d['weight_mode']=='base_only' and not d['adapting'] and not d['adapter_enabled'] and d['update_count']==1 and not d['rescue_dirs_count']
PY
sleep 2
curl -fsS "$ep/health" | cmp - "$D/before_$1.json"
if pgrep -f '[p]ython[^ ]* .*rollout_nexarm[.]py' || ss -Htn | grep -q ':8765 '; then echo 'busy'; exit 2; fi
cp -p outputs/serve_nexarm_pi05.log "$D/oldserver_$1.log"
restore() {
    status=$?
    trap - EXIT
    echo "Restoring prior policy mode $(date -Is) after status $status"
    if kill -0 "$id" 2>/dev/null; then exit "$status"; fi
    bash real_robot/start_policy_server.sh
    curl -fsS -H 'Content-Type: application/json' -d "{\"enabled\":false,\"merge_for_inference\":true,\"load_path\":\"$previous\"}" "$ep/adapter/mode"
    echo ""
    curl -fsS "$ep/health" | tee "$D/after_$1.json"
    echo ""
    "$P" - "$D/before_$1.json" "$D/after_$1.json" <<'PY'
import json,sys
a,b=[json.load(open(p)) for p in sys.argv[1:]]
assert all(a[k]==b[k] for k in a if k not in ['infer_count','vram_allocated_gib']), (a,b)
print("SERVICE_RESTORED")
PY
    exit "$status"
}
trap 'restore "$1"' EXIT
echo "Pausing idle policy process $id $(date -Is)"
kill -TERM "$id"
for i in $(seq 1 30); do if ! kill -0 "$id" 2>/dev/null; then break; fi; sleep 1; done
if kill -0 "$id" 2>/dev/null; then exit 7; fi
"$P" -u "$D/$1.py"

