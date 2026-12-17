"""Reconstruct identifiable historical controls independently of unavailable feature vectors."""
import hashlib
import json
import numpy as np
from .runtime import ROOT,OUT,configure,read,write
from .b0_cpu import HIST,measure
from .monitor import cdf


def main():
    guard=configure()
    cfg=read(OUT/"b0_calibration.json")
    plans=read(ROOT/"outputs/guard_adapt_diag_e/schedules_e.json")
    index=read(HIST/"part2_supplement_new_traces.json")
    assert index["sha256"]["schedule"]==hashlib.sha256((ROOT/"outputs/guard_adapt_diag_e/schedules_e.json").read_bytes()).hexdigest()
    sets={}
    pooled=[]
    sidecars=[]
    nested=[]
    for key,item in index["cells"].items():
        folder=(HIST/key).resolve()
        assert folder.is_relative_to(HIST/"cells") and str(folder)==item["source"]
        rows=[]
        sidecars.extend(str(p.relative_to(HIST)) for p in folder.iterdir() if p.suffix in (".npz",".npy",".pt",".h5",".hdf5",".zarr",".pkl"))
        digest=hashlib.sha256()
        for i,expected in enumerate(plans[item["group"]][item["cohort"]]):
            guard.check(expected)
            guard.assert_open("libero_10/"+expected["task"],expected["init_index"])
            payload=(folder/f"episode-{i:03d}.json").read_bytes()
            digest.update(hashlib.sha256(payload).digest())
            ep=json.loads(payload)
            assert ep["instance"]==expected and ep["sealed_hits"]==0
            tr=ep["monitor_trace"]
            if b'"z_minus4_mean"' in payload and "z_minus4_mean" not in tr:
                nested.append(str((folder/f"episode-{i:03d}.json").relative_to(HIST)))
            t=np.asarray(tr["t"])
            dd=np.maximum(cdf(tr["ema_dd"],cfg["dd"]),cdf(tr["ratio60"],cfg["ratio"]))
            assert np.isclose(dd.max(),ep["risk_peak"],rtol=0,atol=1e-12), (dd.max(),ep["risk_peak"])
            rows.append(dict(t=t,scores={"dd_ratio60":dd,"Elapsed":t},steps=ep["steps"],success=ep["success"],clean=item["cohort"]=="clean"))
        assert digest.hexdigest()==item["episodes_sha256"]
        sets[key]=measure(rows,cfg,methods=("dd_ratio60","Elapsed"))
        pooled.extend(rows)
    write(OUT/"b0_archive_controls.json",dict(cells=sets,feature_sidecars=sidecars,other_feature_fields=nested,pooled=measure(pooled,cfg,methods=("dd_ratio60","Elapsed")),sealed_hits=guard.sealed_hits))
    print("verified",len(sets),len(pooled))

if __name__=="__main__":
    main()
