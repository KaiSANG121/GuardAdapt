"""Use the existing resident for optional Flow repeats within the stated experiment allowance."""
import time
import weakref
from .phase2b_paths import OUT, write
from .timelydagger_pca import read

_resident=None
def register(model):
    global _resident
    _resident=weakref.ref(model)


def run_if_time():
    from .online import run_stream, progress
    from .costs import measure_cells
    from .flowdagger_noise import FlowPolicy
    target=OUT/"b4_optional_flow.json"
    if target.is_file() and read(target).get("finished"):
        return
    model=_resident() if _resident else None
    if model is None:
        return
    flow=read(OUT/"b2_flowdagger.json")
    groups=("camera_view311","noise40_moka")
    def done(g):
        return all(flow.get("cells",{}).get(f"{g}/seed-0/k{k}",{}).get("status")=="PASS" for k in (5,10))
    if "locked_configuration" not in flow or not all(done(g) for g in groups):
        write(target,dict(finished=True,status="UNAVAILABLE",reason="required Flow paired cells or inversion gate incomplete"))
        return
    # Sum of the user's upper block estimates, measured from this continuation's audit snapshot.
    finish_by=read(OUT/"protected_audit.json")["audit_v2_epoch"]+8.25*3600
    remaining=finish_by-time.time()
    durations={}
    for g in groups:
        p=OUT/"cells"/"b2"/g/"seed-0"
        durations[g]=(p/"k10/cell.json").stat().st_mtime-(p/"protocol.json").stat().st_mtime
    projected=2*sum(durations.values())
    plan=dict(remaining_seconds_at_decision=remaining,estimated_seconds=projected,source_group_wall_s=durations,
              allowance_hours=8.25)
    if remaining<projected:
        write(target,dict(**plan,status="SKIPPED_TIME",finished=True))
        return
    original=type(model)
    model.__class__=FlowPolicy
    try:
        model.locked=flow["locked_configuration"]
        with measure_cells():
            for g in groups:
                for s in (1,2):
                    progress("optional_flow",group=g,seed=s)
                    run_stream(model,"b2",g,s)
    finally:
        model.set_arm("Base")
        model.__class__=original
    write(target,dict(**plan,status="EXECUTED",finished=True))
