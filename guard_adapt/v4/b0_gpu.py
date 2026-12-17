from .runtime import OUT,configure,read,write,progress
from .gpu import initialize


def inputs():
    from guard_adapt.v3 import paired_v3
    from guard_adapt.v3.baselines.timelydagger_pca import Bridge
    from .gpu import resident_policy
    from .stream import plans
    import numpy as np
    cfg=read(OUT/"b0_scan_calibration.json")
    for key in ("error","velocity","flat","lag","dd","ratio","progress_q20"):
        cfg[key]=np.asarray(cfg[key])
    model=resident_policy()
    return model,Bridge.load(),cfg,paired_v3._anchors(),plans()


def run(args):
    from .stream import stream
    model,bridge,cfg,anchors,folds=args
    results=[]
    for group in ("camera_view311","camera_view358"):
        for policy in ("dd_ratio60","Timely",*read(OUT/"b0_scan_selection.json")["shortlist"]):
            for rule in ("dynamic","fixed60"):
                name=policy+"-"+rule
                result=stream(model,bridge,cfg,anchors,group,folds[group],0,name,policy,rule)
                results.append(result)
                write(OUT/"b0_report.json",dict(status="RUNNING",cpu=read(OUT/"b0_scan_cpu.json"),streams=results))
    write(OUT/"b0_report.json",dict(status="COMPLETE",cpu=read(OUT/"b0_scan_cpu.json"),streams=results,sealed_hits=configure().sealed_hits))
    progress("b0_diagnostics_complete",streams=len(results))

def main():
    initialize()
    run(inputs())

if __name__=="__main__":
    main()
