import json
import subprocess
import time
from .phase2b_paths import OUT, isolate, write, atomic


def main():
    guard = isolate()
    from guard_adapt.v3.merged_lora import MergedPolicy
    from guard_adapt.v3.benchmark_v3 import fixture_data, timed, _cycle, ResidentPolicy, other_gpu_pids
    from .test_phase2b_invariants import test_merged_real
    while subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=10
    ).strip():
        atomic(OUT/"b0_wait.txt", f"Waiting for exclusive GPU before model load {time.time()}\n".encode())
        time.sleep(20)
    model = MergedPolicy()
    test_merged_real(model)
    fixtures = fixture_data()[0]
    target = OUT/"b0_merged_latency_vram.json"
    data = json.loads(target.read_bytes()) if target.exists() else dict(latencies={})
    for name,arm,stride,merge in [("base","Base",5,False),("legacy","C",5,False),
                  ("cached","C",5,False),("merged5","C",5,True),("merged10","C",10,True)]:
        if data["latencies"].get(name,{}).get("idle_gpu_at_boundaries"):
            continue
        model.set_arm(arm,31415,monitor_stride=stride)
        def sample(obs, noise, monitor):
            if name == "legacy":
                return ResidentPolicy.sample(model,obs,noise,bypass=True)
            return model.sample(obs,noise,bypass=arm=="C",monitor=monitor)
        with model.merging(merge):
            while True:
                if other_gpu_pids():
                    atomic(OUT/"b0_wait.txt",f"Waiting for exclusive benchmark {name} {time.time()}\n".encode())
                    time.sleep(20)
                    continue
                _cycle(model,fixtures,stride,sample)
                row = timed(model,fixtures,stride,sample)
                if row["idle_gpu_at_boundaries"]:
                    break
        data["latencies"][name] = row
        data["sealed_hits"] = guard.sealed_hits
        assert guard.sealed_hits==0
        write(target,data)
        atomic(OUT/"PROGRESS_B_SUMMARY.md",("# Phase 2B\n\nB0 已测 "+", ".join(data["latencies"])+"。\n").encode())
    data["pass_accuracy"]=json.loads((OUT/"b0_invariants.json").read_bytes())["pass"]
    data["pass_250ms_stride5"]=data["latencies"]["merged5"]["mean_chunk_ms"]<=250
    data["pass"]=data["pass_accuracy"] and data["pass_250ms_stride5"]
    write(target,data)
    print("B0",data["pass"],flush=True)


if __name__ == "__main__":
    main()
