"""Compare three serial timed runs on a predeclared, production Clean queue."""
from contextlib import ExitStack
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import fast_eval as fast
from .runtime import OUT, V3, configure, disk, read, write


def warm_pool(rows, width):
    """Start each timer with exactly width resident renderers of the one timed engine."""
    from guard_adapt import env_loader
    engine = "original" if rows[0]["perturbation_type"] == "clean" else "plus"
    key = (engine, "episode")
    idle = env_loader._available
    for old_key in list(idle):
        keep = width if old_key == key else 0
        while len(idle[old_key]) > keep:
            env_loader._reap(idle[old_key].pop())
    if len(idle.get(key, [])) < width:
        with ExitStack() as stack:
            for row in rows[:width]:
                if fast.available_ram() < fast.RAM_RESERVE + 2 * 1024**3:
                    raise MemoryError("Host RAM reserve before renderer warmup")
                stack.enter_context(fast.Episode(row))
    assert len(idle[key]) == width and sum(map(len, idle.values())) == width
    return dict(engine=engine, workers=width, available_bytes=fast.available_ram())


def main():
    started = perf_counter()
    guard = configure()
    from .gpu import resident_policy
    model = resident_policy()
    from .stream import plans
    from guard_adapt.v3 import paired_eval as legacy, paired_v3
    from guard_adapt.pilot_data import ident
    import torch
    import numpy as np

    checkpoint = V3 / "overnight_p1_p2a/cells/camera_view311/C-tuned/adapter-10.pkl"
    paired_v3.load_adapter(model, checkpoint)
    assert model.arm == "C" and model.bypass and any(torch.count_nonzero(l.b).item() for l in model.adapters.values())
    assert any(l.base.weight.dtype == torch.bfloat16 for l in model.adapters.values())
    folds = plans()
    rows = folds["camera_view311"]["clean"]
    assert len(rows) == len({ident(r) for r in rows}) == 20
    assert all(row["perturbation_type"] == "clean" for row in rows)
    cases = [folds[g][side][i] for i in range(2) for g, side in (
        ("camera_view311","main"),("noise40_moka","main"),("camera_view311","clean"),("camera_view358","main"))]
    path = OUT / "fast_eval_check.json"
    prior_archive = OUT / "fast_eval_check_v0_cold_mixed.json"
    old = read(path)
    if old.get("selected_mode") in ("A","B"):
        if prior_archive.exists():
            assert read(prior_archive) == old
        else:
            write(prior_archive, old)
    assert prior_archive.exists()
    result = dict(status="RUNNING", source_sha256=fast.source_hash(),
                  validation_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  active_weights_sha256=paired_v3._weights_digest(model), arm=model.arm,
                  timing="Independent serial runs; resident policy and single-engine renderers already warm. Includes 20 full resets, rollouts and atomic commits.",
                  cohort="Full production camera_view311/clean queue, preselected for a single renderer engine and 600 s job budget.",
                  cases=[dict(instance_id=ident(r),seed=r["seed"]) for r in rows],
                  action_cases=[dict(instance_id=ident(r),seed=r["seed"]) for r in cases],
                  previous_check=prior_archive.name, selected_mode=None, modes={}, sealed_hits=guard.sealed_hits)
    write(path, result)
    observations, seeds = [], []
    for row in cases:
        with fast.Episode(row) as ep:
            observations.append(ep.obs)
            seeds.append(ep.seed())
    lanes = legacy._Lanes(model)
    ref = [pred[0] for i in (0,4) for pred in lanes.predict_many(observations[i:i+4], seeds[i:i+4])]
    assert lanes.micro == 4 and not lanes.retries
    for mode, width in (("P",8),("C",4)):
        actual = [pred for i in (0,4) for pred in fast.predict(model, observations[i:i+4], seeds[i:i+4], 4)]
        errors = [float(np.max(np.abs(a - b))) for a, (b, tap) in zip(ref, actual, strict=True)]
        assert all(tap is None for b,tap in actual)
        result["modes"][mode] = dict(action_errors=errors, action_max_abs=max(errors), width=width, micro=4, monitor=False)
    write(path, result)
    with TemporaryDirectory(dir=OUT/"runtime",prefix="fast-eval-pc-") as tmp:
        for mode, width in (("legacy",4), ("P",8), ("C",4)):
            pool_state = warm_pool(rows, width)
            stats = {}
            folder = Path(tmp)/mode
            trial_start = perf_counter()
            if mode == "legacy":
                records = legacy.evaluate(model, folder, rows)
                assert all(r["inference_microbatch"] == 4 and not r["oom_retries"] for r in records)
                slot = result.setdefault("legacy", dict(micro=4, width=4, monitor=True))
            else:
                records = fast._evaluate(model, folder, rows, mode, stats=stats)
                slot = result["modes"][mode]
            elapsed = perf_counter() - trial_start
            assert all(r["instance"] == row and r["instance_id"] == ident(row) and r["sealed_hits"] == 0
                       for row,r in zip(rows, records, strict=True))
            slot.update(seconds=elapsed, success=[r["success"] for r in records], steps=[r["steps"] for r in records],
                        warm_pool=pool_state, **stats)
            if mode != "legacy":
                ref = result["legacy"]
                slot.update(success_matches_20=sum(a==b for a,b in zip(ref["success"], slot["success"], strict=True)),
                            steps_match_20=ref["steps"] == slot["steps"], speedup_20=ref["seconds"]/elapsed)
                slot["pass"] = (slot["action_max_abs"] == 0 and slot["success_matches_20"] == 20 and slot["steps_match_20"]
                                and slot["peak_active"] == width and not slot["oom_retries"])
            result["elapsed_seconds"] = perf_counter()-started
            write(path, result)
            print("warm rollout", mode, elapsed, slot.get("pass"), flush=True)
    result["selected_mode"] = min((m for m,s in result["modes"].items() if s["pass"]),
                                  key=lambda m:result["modes"][m]["seconds"], default=None)
    result.update(status="PASS" if result["selected_mode"] else "FAIL", sealed_hits=guard.sealed_hits,
                  elapsed_seconds=perf_counter()-started, free_bytes=disk())
    assert guard.sealed_hits == 0
    write(path, result)
    if result["status"] != "PASS":
        raise RuntimeError("No fast mode reproduced the original actions, successes and terminal steps")


if __name__ == "__main__":
    main()
