import fcntl
import os
import shutil
import time
from .phase3_seal import OUT, read, write, key

def progress(event,**details):
    cells=list((OUT/"main").glob("*/*/seed-*/stream.json"))
    sanity=list((OUT/"sanity").glob("*/seed-*/stream.json"))
    status=dict(event=event,epoch=time.time(),pid=os.getpid(),base_done=len(list((OUT/"frozen").glob("episode-*.json"))),
                sanity_done=len(sanity),main_done=len(cells),free_GB=shutil.disk_usage(OUT).free/1e9,**details)
    assert status["free_GB"]>150
    write(OUT/"state.json",status)
    counts={}
    for path in cells:
        name=path.relative_to(OUT/"main").parts[0]
        counts[name]=counts.get(name,0)+1
    lines=["# GuardAdapt v3.1 · Phase 3","",f"当前事件 `{event}`。冻结基座 {status['base_done']}/505 局，低偏移 {len(sanity)}/4 条流，终局 {len(cells)}/70 条流。","",
           *(f"- {name} 已提交 {n} 条流。" for name,n in counts.items()),"",f"剩余磁盘 {status['free_GB']:.2f} GB。"]
    if details:
        lines+=["",str(details)]
    write(OUT/"PROGRESS_P3_SUMMARY.md",("\n".join(lines)+"\n").encode())
    print(status,flush=True)

def main():
    from .audit import audit
    from .preregister import unseal
    lock=(OUT/"driver.lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit("pre")
    p=unseal()
    progress("P3-0")
    from guard_adapt import runtime
    original=runtime.configure_runtime
    def private():
        runtime.OUTPUT,runtime.RUNTIME=OUT,OUT/"runtime"
        return original()
    runtime.configure_runtime=private
    private()
    from guard_adapt.v3.merged_lora import MergedPolicy
    from guard_adapt.v3.baselines.timelydagger_pca import Bridge
    from . import simulator
    from .evaluate import evaluate
    from .streams import stream
    from .statistics import frozen_report
    from guard_adapt.v3.baselines import online
    online.OUT=OUT
    simulator.configure()
    model=MergedPolicy()
    model.set_arm("Base")
    bridge=Bridge.load()
    assert len(bridge.basis)==226
    progress("frozen")
    rows=evaluate(model,OUT/"frozen",p["original"]+p["extra"],bridge)
    write(OUT/"p3_1_frozen_sealed_audit.json",frozen_report(p,rows))
    progress("P3-1")
    base={key(r["instance"]):r for r in rows}
    san=[]
    for v,f in p["folds"].items():
        if f["kind"] not in ("light","background"):
            continue
        folder=OUT/"sanity"/v.split("/")[1]/"seed-0"
        stream(model,p,base,bridge,"GuardAdapt",v,0,[5],folder,progress)
        san.append(read(folder/"stream.json"))
    write(OUT/"p3_2_sanity_sealed.json",dict(n=60,seed=0,k_cap=5,streams=san))
    progress("P3-2")
    for method in p["method_order"]:
        for seed in (p["seeds"] if method=="GuardAdapt" else [0]):
            for v,f in p["folds"].items():
                if f["kind"] not in ("camera","noise"):
                    continue
                folder=OUT/"main"/method/v.split("/")[1]/f"seed-{seed}"
                stream(model,p,base,bridge,method,v,seed,p["targets"],folder,progress)
        progress("method_finished",method=method)
    from .report import finish
    finish(p,rows,audit("post"))
    progress("complete")

if __name__=="__main__":
    try:
        main()
    except BaseException:
        import traceback
        write(OUT/"last_error.json",dict(traceback=traceback.format_exc(),epoch=time.time()))
        raise
