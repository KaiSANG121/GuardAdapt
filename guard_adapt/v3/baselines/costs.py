"""Synchronized, single-lane timing supplement for non-Arm-C inference paths."""
from contextlib import contextmanager
from statistics import mean, stdev
import time
from unittest.mock import patch
import torch
from . import online
from .phase2b_paths import write
from .timelydagger_pca import read
from guard_adapt.v3.benchmark_v3 import fixture_data, other_gpu_pids

@contextmanager
def measure_cells():
    evaluate=online.evaluate
    def measured(model,folder,rows,kind,bridge,worker,tau):
        result=evaluate(model,folder,rows,kind,bridge,worker,tau)
        receipt=folder.parent/"system_cost.json"
        if not receipt.exists():
            obs=fixture_data()[0][0]
            gate=online.Scores(kind,bridge,worker)
            def sample(i):
                action,z=model.predict(obs,seed=2026+i)
                gate.get(obs,z)
                return action
            for i in range(worker.ready["max_frames"] if worker else 2):
                sample(i)
            torch.cuda.reset_peak_memory_stats()
            external=other_gpu_pids()
            latencies=[]
            for i in range(5):
                torch.cuda.synchronize()
                start=time.perf_counter()
                sample(2*i)
                sample(2*i+1)
                torch.cuda.synchronize()
                latencies.append((time.perf_counter()-start)*500)
            external+=other_gpu_pids()
            if worker:
                external=[line for line in external if len(line.split(","))!=3 or line.split(",")[1].strip()!=str(worker.proc.pid)]
            stats=dict(batch=1,chunk_ms=mean(latencies),step_ms=mean(latencies)/5,sd_ms=stdev(latencies),
                       mean_two_block_trials_ms=latencies,pi05_peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                       foreign_compute_processes=sorted(set(external)),protocol="fixed nonsealed observation, steady-state, synchronized")
            if worker:
                from .robometer_monitor import resources
                stats["process_memory"]=resources(worker.proc.pid)
            write(receipt,stats)
        result["single_lane_cost"]=read(receipt)
        return result
    with patch.object(online,"evaluate",measured):
        yield
