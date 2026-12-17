"""CPU paired scoring on archived M0 holdouts which retain the original hidden vector."""
import numpy as np
from .phase2b_paths import OUT,ROOT,isolate,write
from .timelydagger_pca import read, Bridge, errors_by_k, smooth, operating_points

def main():
    guard=isolate()
    from guard_adapt.gate0a_v2 import FrozenMonitor, selected_config
    from p2c.common.probes import Readouts
    base=ROOT/"outputs/libero_m0_m1_probe/m0"
    roster=read(ROOT/"outputs/p2c_gate_a/phase0/splits_v2.json")["old_test_heldout"]
    assert len(roster)==155
    for r in roster:
        guard.check(r)
    probe=Readouts(base/"P-Linear.npz")
    config=read(OUT/"b1_timelydagger.json")
    scan=config["calibration_scan"]
    dimensions=sorted(map(int,scan))
    bridge=Bridge.load()
    rows=[]
    by_k={k: [] for k in dimensions}
    for r in roster:
        eid=r["id"]
        folder=base/"data/test_heldout"/eid
        m=read(folder/"episode.json")
        assert all(m[k]==r[k] for k in ("id","seed","variant_id","init_index","policy_seed"))
        a=read(base/"audit/test_heldout"/(eid+".json"))
        assert a["id"]==eid
        with np.load(folder/"public.npz",allow_pickle=False) as f:
            keep=f["t"]<a["terminal_step"]
            t,z,state=f["t"][keep],f["z_minus4_mean"][keep],f["proprio"][keep]
        monitor=FrozenMonitor()
        dd=[monitor.update(int(tt),float(p),x)["score"] for tt,p,x in
            zip(t,probe.score({"z_minus4_mean":z})["p_lin_clamped"],state,strict=True)]
        row=dict(t=t.tolist(),dd=dd,steps=a["terminal_step"],success=a["success"])
        rows.append(row)
        for k, raw in errors_by_k(z, bridge.mean, bridge.basis, dimensions).items():
            by_k[k].append(dict(**row,raw=raw,smooth3=smooth(raw)))
    table={}
    for k in dimensions:
        table[k]={}
        for method, fields in scan[str(k)].items():
            table[k][method] = {field:dict(threshold=cal["threshold"],
                                           **operating_points(by_k[k],field,cal["threshold"]))
                                for field,cal in fields.items()}
    default=table[config["k"]]["five_fold_oos"]
    result=dict(source="M0 old_test_heldout, supplemental; used historically to select dd_ratio60",
                n=len(rows),healthy=sum(r["success"] for r in rows),episode_ids=[r["id"] for r in roster],
                default_k=config["k"],calibration_method=config["calibration_method"],k_scan=table,
                dd_ratio60=operating_points(rows,"dd",selected_config()["threshold"]),
                **default,sealed_hits=guard.sealed_hits)
    config["fixed_k_scan"]=table
    write(OUT/"b1_timelydagger.json",config)
    assert guard.sealed_hits==0
    write(OUT/"b1_cpu_fixed_comparison.json",result)
if __name__=="__main__":
    main()
