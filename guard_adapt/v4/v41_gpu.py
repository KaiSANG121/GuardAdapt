"""Resident policy for the gated, resumable v4.1 Dev matrix."""
from guard_adapt.v3.monitor_v3 import GROUPS
from .runtime import OUT, ROOT, configure, progress, read
from .stream import hashfile, immutable, stream
from .v41_gate import METHODS, SANITY, main as seed0_gate

POLICIES = {"v4.1":("E2",True,True), "dd_ratio60-dynamic":("dd_ratio60",False,False),
            "Timely-dynamic":("Timely",False,False), "Elapsed-dynamic":("Elapsed",False,False),
            "v4.1-no-eguard":("dd_only",True,True), "v4.1-no-pv":("E2",True,False)}
METHOD_NAMES = {"v3.1":METHODS[1], "TimelyDAgger-Fair":METHODS[2], "Elapsed-ArmC":METHODS[3], "v4.1":"v4.1",
                "w/o E-Guard":"v4.1-no-eguard", "w/o PV-Filter":"v4.1-no-pv"}


def freeze():
    gate = read(OUT/"b0_eguard_cpu.json")
    benchmark = read(OUT/"fast_eval_check.json")
    cfg = read(OUT/"b0_eguard_calibration.json")
    assert cfg["selected"] == gate["selected"] == "E2"
    assert gate["phase_b_released"] and gate["status"] == "PASS" and all(c["passed"] for c in gate["gate"].values())
    assert gate["calibration_sha256"] == hashfile(OUT/"b0_eguard_calibration.json")
    assert gate["selection_sha256"] == hashfile(OUT/"b0_eguard_selection.json")
    mode = benchmark["selected_mode"]
    assert mode in ("P","C") and benchmark["status"] == "PASS"
    assert benchmark["source_sha256"] == hashfile(ROOT/"guard_adapt/v4/fast_eval.py")
    assert benchmark["validation_source_sha256"] == hashfile(ROOT/"guard_adapt/v4/fast_eval_check.py")
    valid = {m:v for m,v in benchmark["modes"].items() if v["pass"] and v["action_max_abs"] == 0
             and v["steps_match_20"] and v["success_matches_20"] == 20}
    assert min(valid, key=lambda m:valid[m]["seconds"]) == mode
    modules = ("runtime","gpu","monitor","eguard","eguard_calibrate","eguard_report","deployment",
               "adaptation","stream","prior_baselines","fast_eval","fast_eval_check","v41_gpu","v41_supervise","v41_gate",
               "decision","inventory","ledger_audit","test_v4_invariants","test_fast_eval","test_eguard")
    immutable(OUT/"v41_source_manifest.json",{m+".py":hashfile(ROOT/"guard_adapt/v4"/(m+".py")) for m in modules})
    options = dict(cv="E2",vs="original",arm="C",recipe="VelAnc",params=cfg["params"],
                   feedback=dict(alpha=.15,gamma=.015,limits=[.05,.30]),PV=True,
                   selection_after_dev_comparison=True,main_groups=list(GROUPS),sanity_groups=list(SANITY),
                   modes=POLICIES,holdout_mode=mode,micro=4,monitor=False,
                   evidence_sha256={n:hashfile(OUT/n) for n in ("fast_eval_check.json","b0_eguard_selection.json",
                          "b0_eguard_cpu.json","b0_eguard_calibration.json","v41_source_manifest.json")})
    options["modes"] = {m:list(args) for m,args in POLICIES.items()}
    immutable(OUT/"v41_configuration.json", options)
    return cfg, options


def main():
    guard = configure()
    ecfg, options = freeze()
    from .gpu import initialize
    initialize()
    from .b0_gpu import inputs
    model,bridge,legacy,anchors,folds = inputs()

    def run(method, group, seed):
        policy,aci,pv = POLICIES[method]
        cfg = ecfg if method.startswith("v4.1") else legacy
        stream(model,bridge,cfg,anchors,group,folds[group],seed,method,policy,aci=aci,pv=pv,vs="original")

    for group in (*GROUPS,*SANITY):
        for method in METHODS:
            run(method,group,0)
    gate = seed0_gate()
    if not gate["phase_c_released"]:
        progress("phase_b_stopped", comparators=gate["stop_comparators"])
        return
    progress("phase_c_started", gate=gate["status"])
    for group in GROUPS:
        for seed in (1,2):
            for method in METHODS:
                run(method,group,seed)
        for method in ("v4.1-no-eguard","v4.1-no-pv"):
            run(method,group,0)
    assert guard.sealed_hits == 0
    immutable(OUT/"v41_matrix.json", dict(configuration=options,methods=METHOD_NAMES,sealed_hits=0))
    from .inventory import main as inventory
    inventory()
    from .ledger_audit import verify
    verify()
    import pytest
    tests=["guard_adapt.v4."+m for m in ("test_v4_invariants","test_fast_eval","test_eguard")]
    if pytest.main(["-q","-p","no:cacheprovider","--import-mode=importlib","--basetemp="+str(OUT/"runtime/pytest41"),
                    "--junitxml="+str(OUT/"v41_invariants.xml"),"--pyargs",*tests]) != 0:
        raise RuntimeError("v4.1 invariant suite failed")
    from .decision import main as lock
    lock()
    progress("v41_dev_complete",verdict=read(OUT/"guardadapt_v4_dev_lock.json")["verdict"])


if __name__ == "__main__":
    main()
