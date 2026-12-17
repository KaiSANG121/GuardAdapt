from .runtime import ROOT, OUT, V3, configure, read, progress

def main():
    guard = configure()
    s = read(ROOT/"outputs/p2c_gate_a/phase0/splits_v2.json")
    ids = read(ROOT/"outputs/p2c_gate_a/phase0/healthy_slope_stats.json")["episode_ids"]
    for split, rows in (("dev_cal", [r for r in s["dev_cal"] if r["id"] in ids]), ("old_test_heldout", s["old_test_heldout"])):
        for row in rows:
            guard.check(row)
        path = ROOT / "outputs/libero_m0_m1_probe/m0/data" / ("test_heldout" if split.startswith("old") else split) / rows[0]["id"] / "public.npz"
        import numpy as np
        with np.load(path, allow_pickle=False) as f:
            print(split,len(rows),f.files,f["t"][:8],flush=True)
    plans = read(ROOT/"outputs/guard_adapt_diag_e/schedules_e.json")
    for name, fold in plans.items():
        print(name, {k:len(v) for k,v in fold.items() if isinstance(v,list)})
    for rec in read(V3/"overnight_p1_p2a/sanity/schedule.json"):
        print("sanity", rec["group"],rec["variant_id"] in guard.sealed_nonclean_variants)
    progress("preflight_complete")

if __name__ == "__main__":
    main()
