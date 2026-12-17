"""Single resident pi05 policy across B1-B4."""
import fcntl
import gc
import json
import os
import subprocess
import time
import traceback

from .phase2b_paths import OUT, audit, isolate, write
from .timelydagger_pca import read

def main():
    lock=(OUT/"driver.lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    guard=isolate()
    assert read(OUT/"b0_merged_latency_vram.json")["pass"] and read(OUT/"b0_invariants.json")["pass"]
    from .online import BLOCKFILE, progress, run_stream, publish, pv
    from .sim_worker import configure
    configure()
    progress("preparing_gpu")
    # Previous B0 measured 8.18 GiB allocated even for B=1, excluding the CUDA context.
    while True:
        free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
        if free>=13*1024:
            break
        write(OUT/"gpu_wait.json",dict(epoch=time.time(),free_MiB=free,needed_for_inference_MiB=13*1024))
        time.sleep(30)
    from guard_adapt.v3.merged_lora import MergedPolicy
    import torch
    model=MergedPolicy()
    write(OUT/"resident.json",dict(pid=os.getpid(),load_epoch=time.time(),gpu=torch.cuda.get_device_name(0)))
    assert model.device is not None
    for block in BLOCKFILE:
        dest=OUT/(BLOCKFILE[block]+".json")
        if dest.is_file() and read(dest).get("finished"):
            continue
        progress("block_start",block=block)
        if block=="b1":
            for g in ("camera_view311","noise40_moka"):
                run_stream(model,block,g,0)
        elif block=="b2":
            from .flowdagger_noise import run_block
            run_block(model)
        elif block=="b3":
            from .robometer_monitor import run_block
            run_block(model)
        else:
            for g in pv.GROUPS:
                for seed in (1,2):
                    run_stream(model,block,g,seed)
        model.set_arm("Base")
        gc.collect()
        torch.cuda.empty_cache()
        publish(block)
        result=read(dest)
        result["finished"]=True
        if result.get("status","RUNNING")=="RUNNING":
            result["status"]="PASS" if all(c["status"]=="PASS" for c in result["cells"].values()) else "PARTIAL"
        if block=="b1":
            result["component_protocol"]="155 archived M0 trajectories plus all new paired holdouts; 960 old records lack original vectors"
            result["supplemental_m0"]=read(OUT/"b1_cpu_fixed_comparison.json")
            assert result["supplemental_m0"]["n"]==155
        write(dest,result)
        progress("block_finished",block=block,status=result["status"])
        assert guard.sealed_hits==0
    audit()
    from .report_b import finalize
    finalize()
    progress("finished")
if __name__=="__main__":
    main()
