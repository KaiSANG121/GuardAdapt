"""Resident policy for the gated, resumable v4.2 Dev matrix."""
from guard_adapt.v3.monitor_v3 import GROUPS
from .runtime import OUT, ROOT, configure, progress, read
from .stream import hashfile, immutable, stream
from .v42_gate import METHODS, SANITY, main as seed0_gate
from .v41_gate import committed
from functools import partial

v42_progress=partial(progress,progress_file="v42_progress.json")

POLICIES = {"v4.2":("NG2",True,True), "dd_ratio60-dynamic":("dd_ratio60",False,False),
            "Timely-dynamic":("Timely",False,False), "Elapsed-dynamic":("Elapsed",False,False),
            "v4.2-no-eguard":("dd_ratio60",True,True), "v4.2-no-pv":("NG2",True,False)}
METHOD_NAMES = {"v3.1":METHODS[1], "TimelyDAgger-Fair":METHODS[2], "Elapsed-ArmC":METHODS[3], "v4.2":"v4.2",
                "w/o E-Guard":"v4.2-no-eguard", "w/o PV-Filter":"v4.2-no-pv"}


def freeze():
    gate = read(OUT/"b0_v42_cpu.json")
    benchmark = read(OUT/"fast_eval_check.json")
    cfg = read(OUT/"b0_v42_calibration.json")
    assert cfg["selected"] == gate["selected"] and gate["selected"] in ("NG1","NG2")
    assert gate["phase_b_released"] and gate["status"] == "PASS" and all(c["passed"] for c in gate["gate"].values())
    assert gate["calibration_sha256"] == hashfile(OUT/"b0_v42_calibration.json")
    assert gate["selection_sha256"] == hashfile(OUT/"b0_v42_selection.json")
    mode = benchmark["selected_mode"]
    assert mode == "P" and benchmark["status"] == "PASS"
    assert benchmark["source_sha256"] == hashfile(ROOT/"guard_adapt/v4/fast_eval.py")
    assert benchmark["validation_source_sha256"] == hashfile(ROOT/"guard_adapt/v4/fast_eval_check.py")
    valid = {m:v for m,v in benchmark["modes"].items() if v["pass"] and v["action_max_abs"] == 0
             and v["steps_match_20"] and v["success_matches_20"] == 20}
    assert min(valid, key=lambda m:valid[m]["seconds"]) == mode
    modules = ("runtime","gpu","monitor","eguard","eguard_calibrate","v42_cpu","ng_eguard","deployment",
               "adaptation","adaptation_v42","stream","prior_baselines","fast_eval","fast_eval_check","v42_gpu",
               "v42_supervise","v42_gate","v41_gate","ledger_audit","inventory","test_v42","test_v4_invariants",
               "test_fast_eval","test_eguard","decision")
    immutable(OUT/"v42_source_manifest.json",{m+".py":hashfile(ROOT/"guard_adapt/v4"/(m+".py")) for m in modules})
    options = dict(cv=cfg["selected"],vs="original",arm="C",recipe="VelAnc",params=cfg["params"],
                   feedback=dict(alpha=.15,gamma=.015,failed_episode_increment=.025,limits=[.05,.35]),PV=True,
                   prior_dev_comparisons_informed_design=True,main_groups=list(GROUPS),sanity_groups=list(SANITY),
                   modes=POLICIES,holdout_mode=mode,micro=4,monitor=False,
                   evidence_sha256={n:hashfile(OUT/n) for n in ("fast_eval_check.json","b0_v42_selection.json",
                          "b0_v42_cpu.json","b0_v42_calibration.json","v42_source_manifest.json")})
    options["modes"] = {m:[cfg["selected"] if args[0]=="NG2" else args[0], *args[1:]] for m,args in POLICIES.items()}
    options["baseline_stream_sha256"] = {}
    for g in (*GROUPS,*SANITY):
        for m in METHODS[1:]:
            for k in ((5,) if g in SANITY else (5,10)):
                committed(m,g,0,k)
            path=OUT/"streams"/m/g/"seed-0/stream.json"
            options["baseline_stream_sha256"][str(path.relative_to(OUT))]=hashfile(path)
    immutable(OUT/"v42_configuration.json", options)
    return cfg, options


def main():
    guard = configure()
    ecfg, options = freeze()
    from .gpu import initialize
    initialize()
    from .b0_gpu import inputs
    model,bridge,legacy,anchors,folds = inputs()

    def run(method, group, seed):
        policy,aci,pv = options["modes"][method]
        cfg = ecfg if method.startswith("v4.2") else legacy
        stream(model,bridge,cfg,anchors,group,folds[group],seed,method,policy,aci=aci,pv=pv,vs="original",report_progress=v42_progress)

    for group in (*GROUPS,*SANITY):
        run("v4.2",group,0)
    from .ledger_audit import verify
    verify("v42_seed0_ledger_audit.json")
    gate = seed0_gate()
    if not gate["phase_c_released"]:
        v42_progress("phase_b_stopped", comparators=gate["stop_comparators"])
        return
    v42_progress("phase_c_started", gate=gate["status"])
    for group in GROUPS:
        for seed in (1,2):
            for method in METHODS:
                run(method,group,seed)
        for method in ("v4.2-no-eguard","v4.2-no-pv"):
            run(method,group,0)
    assert guard.sealed_hits == 0
    immutable(OUT/"v42_matrix.json", dict(configuration=options,methods=METHOD_NAMES,sealed_hits=0))
    from .inventory import main as inventory
    inventory("v42_inventory.json")
    from .ledger_audit import verify
    verify("v42_ledger_audit.json")
    import pytest
    tests=["guard_adapt.v4."+m for m in ("test_v4_invariants","test_fast_eval","test_eguard","test_v42")]
    if pytest.main(["-q","-p","no:cacheprovider","--import-mode=importlib","--basetemp="+str(OUT/"runtime/pytest42"),
                    "--junitxml="+str(OUT/"v42_invariants.xml"),"--pyargs",*tests]) != 0:
        raise RuntimeError("v4.2 invariant suite failed")
    from .decision import main as lock
    lock(version="v4.2")
    v42_progress("v42_dev_complete",verdict=read(OUT/"guardadapt_v4_dev_lock.json")["verdict"])


if __name__ == "__main__":
    main()
