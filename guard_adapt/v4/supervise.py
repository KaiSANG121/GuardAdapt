"""Continue the requested two stages after an existing B0 worker or from a fresh run."""
import fcntl
import os
import subprocess
import time
from .runtime import OUT,configure,read,write,disk
from .gpu import LAUNCH


def sample():
    path=OUT/"disk_samples.json"
    old=read(path) if path.exists() else {}
    now=disk()
    write(path,dict(utc_epoch=time.time(),samples=old.get("samples",0)+1,
                    minimum_free_bytes=min(now,old.get("minimum_free_bytes",now)),free_bytes=now))


def busy():
    with (OUT/"gpu.lock").open("a+") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def done(filename,status=None):
    p=OUT/filename
    return p.exists() and (status is None or read(p)["status"]==status)


def stage(module,filename,status=None):
    while not done(filename,status) and busy():
        sample()
        time.sleep(5)
    if done(filename,status):
        return
    with (OUT/(module+".log")).open("a") as log:
        proc=subprocess.Popen(["bash",str(LAUNCH),"guard_adapt.v4."+module],stdout=log,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            sample()
            time.sleep(5)
        if proc.returncode or not done(filename,status):
            raise RuntimeError(f"{module} ended with {proc.returncode}, check {log.name}")


def main():
    guard=configure()
    if (OUT/"b0_eguard_selection.json").exists():
        from .b1_gpu import main as show_status
        return show_status()
    with (OUT/"supervisor.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stage("b0_gpu","b0_report.json","COMPLETE")
        from .b0_report import main as report
        report()
        stage("b1_gpu","guardadapt_v4_dev_lock.json")
        assert guard.sealed_hits==0 and not list(OUT.rglob("samples-*.pkl.gz"))
        print(read(OUT/"guardadapt_v4_dev_lock.json")["verdict"],flush=True)

if __name__=="__main__":
    main()
