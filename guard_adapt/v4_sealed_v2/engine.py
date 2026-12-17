"""One resident locked policy. The numerical evaluator and adaptation logic are imported verbatim."""
import os
from .runtime import DEV,OUT,gpu_lock,initialize_libraries,read,write
from .registration import ANCHOR_SOURCE
from .seal import registered
from .simulator import configure,mode,ROLE


def initialize():
    gpu_lock()
    initialize_libraries()
    configure()
    from guard_adapt.v3 import paired_v3,paired_eval,seal_v3
    seal_v3.OUT=OUT
    from guard_adapt.v3.baselines import online
    from guard_adapt import screen_shifts_and_probe as screening
    from guard_adapt.v3.baselines.timelydagger_pca import Bridge
    from guard_adapt.v3.merged_lora import MergedPolicy
    from guard_adapt.v4 import fast_eval
    gate=registered()
    for row in read(ANCHOR_SOURCE):gate.anchor(row)
    # paired_v3._anchors additionally verifies 100 public training provenance rows.
    anchors=paired_v3._anchors()
    assert len(anchors)==100
    screening.OUT=paired_v3.OUT=paired_eval.OUT=online.OUT=OUT
    paired_eval.check=lambda row:gate.require(row,os.environ.get(ROLE))
    fast_eval.configure=registered
    fast_eval.write=write
    receipt=read(DEV/"fast_eval_check.json")
    assert receipt["source_sha256"]==fast_eval.source_hash() and receipt["selected_mode"]=="P"
    assert receipt["modes"]["P"]["action_max_abs"]==0 and receipt["modes"]["P"]["steps_match_20"]
    assert fast_eval.RAM_RESERVE>=20*2**30
    model=MergedPolicy()
    return model,Bridge.load(),anchors


def evaluate(model,folder,rows):
    from guard_adapt.v4 import fast_eval
    with mode("evaluate"):
        return fast_eval._evaluate(model,folder,rows,"P",recover=False)


def base(model,p):
    model.set_arm("Base")
    groups={"clean":p["clean"],**{g:f["main"] for g,f in p["folds"].items()}}
    results={}
    for g,rows in groups.items():
        results[g]=evaluate(model,OUT/"base"/g,rows)
    from guard_adapt.v4 import fast_eval
    for g,f in p["folds"].items():
        if f["kind"] in ("light","background"):
            with mode("deploy"):
                results[g+"_deployment"]=fast_eval._evaluate(model,OUT/"base"/(g+"_deployment"),f["stream"],"P")
    return results
