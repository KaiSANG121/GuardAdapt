#!/bin/bash
set -euo pipefail
umask 077
base=$(cd "$(dirname "$0")" && pwd -P)
repo=/home/dky/RoboDojo
out=outputs/guard_adapt_v4
mode=${1:-verify}
cd "$base"
(cd code && sha256sum -c --quiet ../v4.sha256)
target=$base/validation
devices=(--dev /dev)
cmd=(bash guard_adapt/v3/phase3/run.sh guard_adapt.v4.v42_supervise)
case "$mode" in
 verify) target=$(mktemp -d "$base/validation/check.XXXXXXXX")
    mkdir "$target/dev_b0_b1"
    echo "Validation path: $target"
    cmd=(bash "$base/inside.sh");;
 run)
    : "${GA_DEADLINE_EPOCH:?}" "${GA_WAIT_SECONDS:?}" "${GA_WORKER_SECONDS:?}" "${GA_MAX_ATTEMPTS:?}"
    target=$base/dev
    for f in fast_eval_check.json b0_v42_cpu.json b0_v42_selection.json b0_v42_calibration.json b0_scan_calibration.json streams; do
      test -e "$target/dev_b0_b1/$f" || { echo "Missing new Dev prerequisite: $f" >&2; exit 1; }
    done
    devices=(--dev-bind /dev /dev);;
 *) exit 2;;
esac
test -d "$target/dev_b0_b1" && test "$(realpath "$target/dev_b0_b1")" = "$target/dev_b0_b1" || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
exec nice -n 15 bwrap --die-with-parent --new-session --unshare-pid --unshare-net \
 --ro-bind / / --proc /proc "${devices[@]}" --tmpfs /tmp --setenv TMPDIR /tmp \
 --ro-bind "$base/code/guard_adapt/v4" "$repo/guard_adapt/v4" \
 --setenv GA_CHECK_DIR "$target" --bind "$target" "$repo/$out" --chdir "$repo" -- "${cmd[@]}"
