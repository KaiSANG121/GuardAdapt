"""Cold/warm resets and per-step public bytes, validated before the first new policy rollout."""
import hashlib
from datetime import datetime, timezone

from ..runtime import CODE, OUT, digest, gpu_lock, initialize_libraries, read, write
from ..registration import PROTOCOL, RECEIPT


def fingerprints(obs):
    import numpy as np
    keys = ("observation/image", "observation/wrist_image", "observation/state")
    return {k:hashlib.sha256(np.ascontiguousarray(obs[k]).tobytes()).hexdigest() for k in keys}


def cases(p):
    bad = read(OUT / "s2_interrupted_row_reset_digest.json")["row"]
    yield "sanity_light_08", "deploy", bad
    for g in p["fold_order"]:
        if g != "sanity_light_08":
            f = p["folds"][g]
            role = "deploy" if f["kind"] in ("light","background") else "evaluate"
            yield g, role, f["stream" if role=="deploy" else "main"][0]
    yield "clean","evaluate",p["clean"][0]


def main():
    import numpy as np
    gpu_lock()
    initialize_libraries()
    from guard_adapt import env_loader as loader
    from . import simulator
    from ..wire.compat import validate
    validate()
    simulator.configure()
    protocol=read(PROTOCOL)
    implementation={p.name:digest(p) for p in [CODE/"replay/rng.py",CODE/"replay/simulator.py",CODE/"replay/check.py"]}
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    result=dict(protocol_sha256=digest(PROTOCOL),unseal_sha256=digest(RECEIPT),implementation=implementation,
                order=["fresh","warm","fresh","warm"],cases={},fixed_action_steps=10,status="IN_PROGRESS")
    for g,role,row in cases(protocol):
        trials=[]
        with simulator.mode(role):
            for i in range(4):
                if i%2==0:
                    loader._close_idle_workers()
                with loader.VisualEnv(row,paired=role=="deploy") as env:
                    obs=env.reset()
                    frames=[fingerprints(obs)]
                    for step in range(10):
                        a=np.array([0., .04 if step<5 else -.04,0.,0.,0.,0.,-1.],dtype=np.float32)
                        obs,_=env.step(a)
                        frames.append(fingerprints(obs))
                    trials.append(frames)
        counts={k:len({r[0][k] for r in trials}) for k in trials[0][0]}
        ok=all(r==trials[0] for r in trials)
        result["cases"][g]=dict(role=role,row=row,unique_reset_hashes=counts,all_steps_equal=ok,trials=trials)
        print(g,counts,"all steps",ok,flush=True)
        if not ok:
            result["status"]="FAIL"
            write(OUT/f"reset_validation_attempts/{stamp}.json",result,once=True,readonly=True)
            raise RuntimeError("Cold/warm observation identity failed for "+g)
    assert len(result["cases"])==11
    result["status"]="PASS"
    write(OUT/"s2_reset_determinism_check.json",result,once=True,readonly=True)

if __name__=="__main__":
    main()
