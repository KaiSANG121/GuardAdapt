"""Run exactly one authorized Phase 2B repair block under the existing driver lock."""
import argparse
import fcntl

from .phase2b_paths import OUT, isolate, write
from .timelydagger_pca import read


def main(block):
    guard = isolate()
    with (OUT / "driver.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from .sim_worker import configure
        configure()
        from .online import BLOCKFILE, progress, publish, run_stream
        from guard_adapt.v3.merged_lora import MergedPolicy
        target = OUT / (BLOCKFILE[block] + ".json")
        if block == "b1":
            cal = read(target)
            assert cal["calibration_method"] == "five_fold_oos" and cal["k"] == 226
            assert read(OUT / "b1_cpu_fixed_comparison.json")["n"] == 155
            model = MergedPolicy()
            for group in ("camera_view311", "noise40_moka"):
                run_stream(model, block, group, 0)
        elif block == "b3":
            from .robometer_monitor import _run_block
            _run_block(None)
        publish(block)
        result = read(target)
        expected = 4 if block == "b1" else 3
        complete = len(result["cells"]) == expected and all(
            c["status"] in ("PASS","STREAM_EXHAUSTED") and
            all(c[part]["sr"]["denominator"] == 20 for part in ("main","clean"))
            for c in result["cells"].values())
        assert complete and guard.sealed_hits == 0
        result.update(status="PASS", finished=True)
        write(target, result)
        progress("fix_finished", block=block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("block", choices=("b1", "b3"))
    main(parser.parse_args().block)
