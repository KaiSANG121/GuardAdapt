"""Causal dual-window Spearman gate calibrated on the same 69 verified healthy trajectories."""
from collections import deque
import json
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import subprocess
import threading
import time
import traceback
import numpy as np
from scipy.stats import rankdata

from .phase2b_paths import OUT, ROOT, V3, audit, write
from .robometer_worker import read_json, send_json
from .timelydagger_pca import read
from guard_adapt.v3.monitor_v3 import threshold
from guard_adapt.v3 import seal_v3

HERE=Path(__file__).resolve().parent

def spearman(values):
    ranks=rankdata(values)
    if ranks.max()==ranks.min():
        return 0.
    return float(np.corrcoef(ranks,np.arange(len(ranks)))[0,1])


class Episode:
    def __init__(self,client):
        self.client=client
        self.frames=deque(maxlen=client.ready["max_frames"])
        self.history=deque(maxlen=30)
    def score(self,obs):
        self.frames.append(obs["observation/image"])
        start=time.perf_counter()
        r=self.client.predict(np.stack(self.frames),obs["prompt"])
        elapsed=(time.perf_counter()-start)*1000
        self.history.append(r)
        h=list(self.history)
        short=h[-6:]
        drop=max(short)-r
        # Offsets encode rho_s < -.7 and rho_l < 0 before the common calibration shift.
        score=-2.
        if len(short)==6 and drop>=.05:
            score=max(score,-.7-spearman(short))
        if len(h)==30:
            score=max(score,-spearman(h))
        return dict(score=score,reward=r,monitor_ms=elapsed)


def kill_child(proc):
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:
            proc.wait()
            return
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()


def resources(pid):
    command=["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"]
    rows=subprocess.check_output(command,text=True).splitlines()
    mem={int(p.strip()):int(m.strip())/1024 for p,m in (line.split(",") for line in rows)}
    return dict(worker_GiB=mem[pid],pi05_GiB=mem.get(os.getpid(),0),combined_GiB=mem[pid]+mem.get(os.getpid(),0),
                other_process_GiB=sum(v for k,v in mem.items() if k not in (pid,os.getpid())))


class Client:
    def __init__(self):
        self.proc=None
        self.sock=None
        self.stream=None
        self.peak=0.
        self.lock=threading.Lock()

    def new_episode(self):
        return Episode(self)

    def start(self,deadline,log):
        env=dict(os.environ)
        env.pop("PYTHONPATH",None)
        env.update(HF_HOME=str(V3/"hf_cache"),HF_HUB_CACHE=str(V3/"hf_cache/hub"),
                   HUGGINGFACE_HUB_CACHE=str(V3/"hf_cache/hub"),HF_HUB_OFFLINE="0",TRANSFORMERS_OFFLINE="0",
                   HF_HUB_DISABLE_TELEMETRY="1",PYTHONNOUSERSITE="1",HF_HUB_ETAG_TIMEOUT="15",HF_HUB_DOWNLOAD_TIMEOUT="30")
        setup=subprocess.Popen(["bash",str(HERE/"robometer_setup.sh")],env=env,stdout=log,stderr=log,start_new_session=True)
        try:
            while setup.poll() is None:
                if time.monotonic()>=deadline or shutil.disk_usage(OUT).free<155e9:
                    raise TimeoutError("setup exceeded time or disk reserve")
                time.sleep(1)
            if setup.returncode!=0:
                raise RuntimeError(f"dependency setup returned {setup.returncode}")
        finally:
            kill_child(setup)
        self.sock,remote=socket.socketpair()
        with remote:
            self.proc=subprocess.Popen([str(V3/"robometer_venv/bin/python"),"-I","-B",str(HERE/"robometer_worker.py"),str(remote.fileno())],
                              env=env,stdout=log,stderr=log,pass_fds=[remote.fileno()],start_new_session=True)
        while not select.select([self.sock],[],[],1)[0]:
            if time.monotonic()>=deadline or shutil.disk_usage(OUT).free<155e9:
                raise TimeoutError("worker download/load exceeded time or disk reserve")
        self.sock.settimeout(max(.1,deadline-time.monotonic()))
        self.stream=self.sock.makefile("rwb")
        self.ready=read_json(self.stream)
        self.sock.settimeout(90)
        assert self.ready["model"]=="lerobot/Robometer-4B"
    def predict(self,frames,prompt):
        assert frames.dtype==np.uint8
        with self.lock:
            send_json(self.stream,dict(prompt=prompt,shape=frames.shape))
            self.stream.write(frames.tobytes())
            self.stream.flush()
            response=read_json(self.stream)
            self.peak=max(self.peak,response["peak_GiB"])
        return response["progress"]
    def close(self):
        try:
            if self.stream:
                self.stream.close()
        except (BrokenPipeError,ConnectionResetError):
            pass
        finally:
            if self.sock:
                self.sock.close()
            kill_child(self.proc)


def run_block(model):
    try:
        _run_block(model)
    except seal_v3.SealedAccess:
        raise
    except Exception as exc:
        # Independent experimental failure may release the GPU for B4 only after the global gates pass.
        audit()
        assert seal_v3.install().sealed_hits==0
        logpath=OUT/"robometer_setup.log"
        with logpath.open("a") as log:
            traceback.print_exc(file=log)
        path=OUT/"b3_robometer.json"
        result=read(path) if path.exists() else {}
        result.update(status="FAILED_RUNTIME",reason=f"{type(exc).__name__}: {exc}",log=str(logpath),sealed_hits=0)
        write(path,result)


def _run_block(model):
    from .online import run_stream,progress
    from .sim_worker import configure
    configure()
    guard=seal_v3.install()
    p=OUT/"b3_robometer.json"
    logpath=OUT/"robometer_setup.log"
    started=time.monotonic()
    deadline=started+2700
    client=Client()
    if model is not None:
        model.set_arm("Base")
    metadata=read(ROOT/"outputs/p2c_gate_a/phase0/splits_v2.json")
    cal=read(ROOT/"outputs/p2c_gate_a/phase0/healthy_slope_stats.json")["episode_ids"]
    assert len(set(cal))==len(cal)==69
    roster={r["id"]:r for r in metadata["dev_cal"]}
    base=ROOT/"outputs/libero_m0_m1_probe/m0"
    first=roster[cal[0]]
    guard.check(first)
    source=base/"data/dev_cal"/first["id"]
    first_meta=read(source/"episode.json")
    assert all(first[k]==first_meta[k] for k in ("id","variant_id","init_index","seed"))
    with np.load(source/"public.npz",allow_pickle=False) as f:
        first_frame=f["front_rgb"][:1].copy()
    try:
        with logpath.open("a",buffering=1) as log:
            failure=None
            smoke=None
            while time.monotonic()<deadline:
                try:
                    client.start(deadline,log)
                    client.sock.settimeout(min(90,max(.1,deadline-time.monotonic())))
                    smoke=client.predict(first_frame,first_meta["prompt"])
                    client.sock.settimeout(90)
                    break
                except (OSError,EOFError,RuntimeError,TimeoutError) as exc:
                    failure=f"{type(exc).__name__}: {exc}"
                    traceback.print_exc(file=log)
                    log.flush()
                    client.close()
                    client=Client()
                    if shutil.disk_usage(OUT).free<155e9:
                        break
                    time.sleep(min(30,max(0,deadline-time.monotonic())))
            if smoke is None:
                write(p,dict(status="SKIPPED_EXTERNAL",setup_seconds=time.monotonic()-started,
                             reason=failure or "45-minute startup deadline",log=str(logpath),
                             sealed_hits=guard.sealed_hits))
                progress("b3_external_skip",log=str(logpath))
                return
        result=dict(status="RUNNING",worker=client.ready,setup_seconds=time.monotonic()-started,log=str(logpath),
                    smoke=dict(id=first["id"],progress=smoke,process_memory=resources(client.proc.pid)),
                    short_env_steps=30,long_env_steps=150,minimum_drop=.05,short_rho=-.7,long_rho=0.,alpha=.15)
        write(p,result)
        progress("b3_calibration",completed=0,total=len(cal))
        scores=[]
        timing=[]
        for eid in cal:
            row=roster[eid]
            guard.check(row)
            path=OUT/"robometer_calibration"/(eid+".json")
            if path.is_file():
                saved=read(path)
                assert saved["id"]==eid and saved["revision"]==client.ready["revision"]
            else:
                src=base/"data/dev_cal"/eid
                meta=read(src/"episode.json")
                assert all(meta[k]==row[k] for k in ("id","variant_id","seed","init_index"))
                audit=read(base/"audit/dev_cal"/(eid+".json"))
                assert audit["success"] and audit["id"]==eid
                with np.load(src/"public.npz",allow_pickle=False) as f:
                    frames=f["front_rgb"][f["t"]<audit["terminal_step"]]
                episode=client.new_episode()
                trace=[episode.score({"observation/image":frame,"prompt":meta["prompt"]}) for frame in frames]
                saved=dict(id=eid,revision=client.ready["revision"],trace=trace,peak=max(r["score"] for r in trace))
                write(path,saved)
            assert guard.sealed_hits==0 and shutil.disk_usage(OUT).free>155e9
            scores.append(saved["peak"])
            timing.extend(r["monitor_ms"] for r in saved["trace"])
            if len(scores)%10==0 or len(scores)==len(cal):
                progress("b3_calibration",completed=len(scores),total=len(cal))
        client.threshold=threshold(sorted(scores),.15)
        if model is None:
            standalone=resources(client.proc.pid)
            assert standalone["pi05_GiB"]==0
            result["standalone_memory"]=standalone
            from guard_adapt.v3.merged_lora import MergedPolicy
            model=MergedPolicy()
        model.set_arm("Base")
        result.update(calibration_ids=cal,threshold=client.threshold,
                      calibration_false_alarms=sum(s>client.threshold for s in scores),
                      scoring_calls=len(timing),mean_scoring_ms=float(np.mean(timing)),p95_scoring_ms=float(np.percentile(timing,95)),
                      process_memory=resources(client.proc.pid),worker_peak_allocated_GiB=client.peak,sealed_hits=guard.sealed_hits)
        write(p,result)
        from .costs import measure_cells
        with measure_cells():
            run_stream(model,"b3","camera_view311",0,(5,),worker=client)
            run_stream(model,"b3","noise40_moka",0,worker=client)
    finally:
        client.close()
