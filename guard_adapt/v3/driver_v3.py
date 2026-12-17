"""Single-resident, serial, checkpointed overnight experiment driver."""
import fcntl
import gc
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from guard_adapt.v3.inventory_v3 import ROOT, OUT, atomic, bytes_used, inventory, write
from guard_adapt.v3.seal_v3 import SealV3, SealedAccess
CODE=ROOT/"guard_adapt/v3"
STAGES=("invariants","latency","cpu_audit","recipe","initial_states","matrix","forgetting","transfer","sanity")
CONTEXT={"current":"preflight"}
def state(event, **fields):
    if SealV3.from_disk().sealed_hits:
        raise SealedAccess("Live seal denials recorded")
    usage=bytes_used()
    if usage>=5_000_000_000:
        raise RuntimeError(f"Disk budget exceeded: {usage}")
    rec=dict(current=CONTEXT["current"],event=event,epoch=time.time(),pid=os.getpid(),allocated_bytes=usage,details=fields)
    write(OUT/"status.json",rec)
    with (OUT/"events.jsonl").open("a") as f:
        f.write(json.dumps(rec,ensure_ascii=False,default=str)+"\n")
        f.flush()
        os.fsync(f.fileno())
    done=[s for s in STAGES if (OUT/"stages"/(s+".json")).exists()]
    text=(f"# GuardAdapt v3.1 过夜进度\n\n最近更新 {time.strftime('%F %T %Z')}。进程 {os.getpid()}。\n\n"
          f"已落盘阶段 {', '.join(done) or '无'}。当前阶段 {CONTEXT['current']}。\n\n"
          f"事件 `{event}`。封存拒绝 {SealV3.from_disk().sealed_hits}。新增占用约 {usage/1e9:.3f} GB。\n\n"
          f"```json\n{json.dumps(fields,ensure_ascii=False,indent=2,default=str)}\n```\n")
    atomic(OUT/"PROGRESS_SUMMARY.md",text.encode())
    print(json.dumps(rec,ensure_ascii=False,default=str),flush=True)

def stage(name,policy):
    if name=="invariants":
        import pytest
        xml=OUT/"part1_pytest.xml"
        rc=pytest.main(["-v","-s","--tb=short","-p","no:cacheprovider",str(CODE/"tests/test_v3_invariants.py"),"--junitxml",str(xml)])
        from xml.etree import ElementTree
        cases=ElementTree.parse(xml).findall(".//testcase")
        if int(rc)!=0 or not cases or any(c.find(k) is not None for c in cases for k in ("failure","error","skipped")):
            raise RuntimeError(f"Mandatory pytest gate failed: exit={rc}, n={len(cases)}")
        return {"tests":len(cases)}
    if name=="latency":
        from guard_adapt.v3 import benchmark_v3
        return benchmark_v3.run(policy,OUT,progress=state)
    if name=="cpu_audit":
        from guard_adapt.v3 import monitor_v3
        return monitor_v3.run_part2(progress=state)
    if name in ("recipe","matrix","forgetting"):
        from guard_adapt.v3 import paired_v3
        return getattr(paired_v3,{"recipe":"run_part3","matrix":"run_part4","forgetting":"run_part5"}[name])(policy,state)
    from guard_adapt.v3 import shifts_v3
    return getattr(shifts_v3, "run_"+name)(policy,state)

def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()

def main():
    lock=(OUT/"run.lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from guard_adapt import runtime
    runtime.OUTPUT=OUT
    runtime.RUNTIME=OUT/"runtime"
    runtime.configure_runtime()
    os.chdir(runtime.RUNTIME/"tmp")
    from guard_adapt.v3.sim_v3 import configure
    configure()
    inventory()
    state("loading_model")
    from guard_adapt.model import ResidentPolicy
    policy=ResidentPolicy()
    from guard_adapt import screen_shifts_and_probe as screening
    screening.OUT=OUT
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,memory.total","--format=csv,noheader"],text=True).strip()
    write(OUT/"resident.json",dict(pid=os.getpid(),loaded_epoch=time.time(),model="pi05_libero_pytorch",gpu=gpu))
    state("model_resident",gpu=gpu)
    def review_failure(name,info):
        state("stage_needs_repair",reason=info)
        from guard_adapt.v3.report_v3 import report
        report(final=False)
    for name in STAGES:
        CONTEXT["current"]=name
        target=OUT/"stages"/(name+".json")
        if target.exists():
            continue
        # Code deployment is atomic; a stage is only dispatchable when its version is verified.
        marker=OUT/"dispatch"/name
        while not marker.exists():
            time.sleep(2)
        retry=OUT/"retry.json"
        while True:
            try:
                from guard_adapt.v3.policy_arm_c import configure_v3
                configure_v3(policy)
                state("stage_started")
                result=stage(name,policy)
                fields={"stage":name,"finished_epoch":time.time(),"status":"executed"}
                if name=="invariants":
                    fields.update(result)
                write(target,fields)
                state("stage_committed")
                break
            except (Exception,SystemExit) as exc:
                trace=traceback.format_exc()
            print(trace,flush=True)
            release()
            if SealV3.from_disk().sealed_hits:
                raise RuntimeError("Seal gate rejected production access")
            review_failure(name,trace)
            while not retry.exists():
                time.sleep(2)
            modules=json.loads(retry.read_text())
            retry.unlink()
            importlib.invalidate_caches()
            for module in modules:
                if module in sys.modules:
                    importlib.reload(sys.modules[module])
    inventory()
    CONTEXT["current"]="report"
    from guard_adapt.v3.report_v3 import report
    report(final=True)
    state("complete")

if __name__=="__main__":
    main()
