"""Run the locked P/C holdout evaluator with a bounded host-memory recovery policy."""
import json

from ..frozen import fast_eval
from ..runtime import DEV, read

RAM_RESERVE_BYTES = 8 * 2**30
OPEN_MARGIN_BYTES = 2 * 2**30  # Already applied when opening a renderer in the frozen kernel.
ALLOWED_WIDTHS = (8, 4)
HOST_RESERVE_REASONS = (
    "Host RAM reserve insufficient for another renderer",
    "Host RAM reserve reached during rollout",
)
_frozen_buffers = fast_eval._run_buffers
_frozen_evaluate = fast_eval._evaluate


def is_host_reserve(error):
    if type(error) is not MemoryError or error.args not in tuple((s,) for s in HOST_RESERVE_REASONS):
        return False
    tb = error.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    return tb is not None and tb.tb_frame.f_code is _frozen_buffers.__code__


class _EndRecovery(Exception):
    """Cross the original evaluator's broad memory exception handler once."""

    def __init__(self, original):
        super().__init__()
        self.original = original


def _bounded_buffers(model, rows, pending, width, stats, commit):
    import torch
    if width not in ALLOWED_WIDTHS:
        raise RuntimeError(f"Unvalidated evaluation width {width}")
    try:
        return _frozen_buffers(model, rows, pending, width, stats, commit)
    except (MemoryError, torch.OutOfMemoryError) as error:
        eligible = is_host_reserve(error) or isinstance(error, torch.OutOfMemoryError)
        if width == 8 and eligible:
            print("holdout_width_recovery", json.dumps(dict(
                from_width=8, to_width=4, micro=4, reason=str(error),
                error_type=type(error).__name__, ram_reserve_bytes=RAM_RESERVE_BYTES,
                renderer_open_min_bytes=RAM_RESERVE_BYTES + OPEN_MARGIN_BYTES,
            )), flush=True)
            # The frozen function frees idle workers and recomputes pending from
            # its existing commit table, preserving order, seeds and the stats.
            raise
        raise _EndRecovery(error) from None


def _evaluate(model, folder, roster, mode, *, state=None, recover=True, stats=None):
    if mode not in ("P", "C"):
        raise ValueError(f"Unvalidated evaluation mode {mode!r}")
    try:
        return _frozen_evaluate(model, folder, roster, mode, state=state, recover=True, stats=stats)
    except _EndRecovery as stopped:
        original = stopped.original
    # Re-raise outside the except block so the public traceback has the original
    # exception type/message and innermost fault site, without the private sentinel.
    raise original.with_traceback(original.__traceback__)


def holdout(model, folder, rows):
    from ..runner import engine
    with engine.mode("evaluate"):
        return fast_eval._evaluate(model, folder, rows, "P", recover=True)


def install():
    from ..hw_replay import streams
    from ..runner import engine
    receipt = read(DEV / "fast_eval_check.json")
    if (receipt["status"] != "PASS" or receipt["selected_mode"] != "P"
            or receipt["source_sha256"] != fast_eval.source_hash()):
        raise RuntimeError("Dev calibration did not verify the frozen P/C evaluator")
    for mode in ("P", "C"):
        check = receipt["modes"][mode]
        if not (check["pass"] and check["action_max_abs"] == 0 and check["steps_match_20"]
                and check["success_matches_20"] == 20):
            raise RuntimeError(f"Dev parity did not pass for {mode}")
    if fast_eval._run_buffers not in (_frozen_buffers, _bounded_buffers):
        raise RuntimeError("Unexpected existing holdout buffer binding")
    if fast_eval._evaluate not in (_frozen_evaluate, _evaluate):
        raise RuntimeError("Unexpected existing holdout evaluator binding")
    fast_eval.RAM_RESERVE = RAM_RESERVE_BYTES
    fast_eval._run_buffers = _bounded_buffers
    fast_eval._evaluate = _evaluate
    engine.evaluate = streams.evaluate = holdout
