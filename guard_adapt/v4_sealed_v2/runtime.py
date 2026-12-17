"""Isolated, atomic storage and content provenance for the sealed-v2 experiment."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path("/home/dky/RoboDojo")
OUT=ROOT/"outputs/guard_adapt_v4/sealed_v2"
DEV=ROOT/"outputs/guard_adapt_v4/dev_b0_b1"
V3=ROOT/"outputs/guard_adapt_v3"
CODE=ROOT/"guard_adapt/v4_sealed_v2"
LAUNCH=ROOT/"guard_adapt/v3/phase3/run.sh"
FLOOR=150_000_000_000
LIMIT=1_500_000_000
_active=False
_gpu=None


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def free():
    n=shutil.disk_usage(OUT).free
    if n<=FLOOR:
        raise RuntimeError(f"Disk floor: {n}")
    return n


def resolve(path,fd=None):
    if isinstance(path,int):
        return Path(f"/proc/self/fd/{path}").resolve()
    p=Path(os.fsdecode(path))
    if not p.is_absolute() and isinstance(fd,int) and fd>=0:
        p=Path(f"/proc/self/fd/{fd}")/p
    return p.resolve()


def audit(event,args):
    if event=="open":
        target,_,flags=args
        if not flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
            return
        if target=="/dev/null":
            return
        paths=[(target,None)]
    elif event in ("os.rename","os.replace"):
        paths=[(args[0],args[2]),(args[1],args[3])]
    elif event in ("os.chmod","os.chown","os.remove","os.rmdir","os.mkdir","os.utime","os.truncate","os.setxattr","os.removexattr"):
        paths=[(args[0],args[-1] if event not in ("os.truncate","os.setxattr","os.removexattr") else None)]
    elif event in ("os.link","os.symlink"):
        raise PermissionError("No hard or symbolic links in sealed evaluation")
    else:
        return
    for p,fd in paths:
        target=resolve(p,fd)
        if target in (OUT/"sealed_v2_protocol.json",OUT/"UNSEAL_V2_RECEIPT.json") and target.exists():
            raise PermissionError(f"Preregistration is read-only: {target}")
        if not target.is_relative_to(OUT):
            raise PermissionError(f"Write outside sealed-v2 output: {p}")
    if event not in ("os.remove","os.rmdir"):
        free()


def isolate():
    global _active
    if _active:
        return
    assert ROOT.resolve()==ROOT and OUT.resolve()==OUT and OUT.is_dir()
    assert __debug__ and sys.dont_write_bytecode and os.environ.get("HF_HUB_OFFLINE")=="1"
    assert Path(sys.executable)==Path("/home/dky/vla-failure-recovery/.venvs/openpi/bin/python")
    free()
    sys.addaudithook(audit)
    original=os.open
    def absolute_open(p,flags,mode=0o777,*,dir_fd=None):
        if dir_fd is not None and not os.path.isabs(p):
            p=os.path.join(f"/proc/self/fd/{dir_fd}",os.fsdecode(p))
            dir_fd=None
        return original(p,flags,mode,dir_fd=dir_fd)
    os.open=absolute_open
    _active=True


def used_bytes():
    import stat
    total=0
    for top in (OUT,CODE):
        for root,_,names in os.walk(top):
            for name in names:
                try:entry=os.stat(os.path.join(root,name),follow_symlinks=False)
                except FileNotFoundError:continue
                if stat.S_ISREG(entry.st_mode):total+=entry.st_size
    return total


def write(p,value,*,once=False,readonly=False):
    data=value if isinstance(value,bytes) else value.encode() if isinstance(value,str) else (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if once and p.exists():
        if p.read_bytes()!=data or (readonly and p.stat().st_mode&0o777!=0o444):
            raise RuntimeError(f"Changed committed evidence {p}")
        return
    if not resolve(p).is_relative_to(OUT) or free()-len(data)<=FLOOR:
        raise PermissionError(str(p))
    if len(data)>1_000_000 and used_bytes()+len(data)>=LIMIT:
        raise RuntimeError("Projected footprint exceeds the 1.5 GB budget")
    p.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix="."+p.name+".",suffix=".tmp",dir=p.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(data)
            if readonly:
                os.fchmod(f.fileno(),0o444)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name,p)
        fd=os.open(p.parent,os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        Path(name).unlink(missing_ok=True)


def gpu_lock():
    global _gpu
    isolate()
    if _gpu is not None:
        return
    f=(OUT/"gpu.lock").open("a+")
    try:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        busy=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
        if busy:
            raise RuntimeError(f"GPU busy: {busy}")
    except BaseException:
        f.close()
        raise
    _gpu=f


def initialize_libraries():
    isolate()
    from guard_adapt import runtime
    runtime.OUTPUT,runtime.RUNTIME=OUT,OUT/"runtime"
    runtime.configure_runtime()
    os.environ.update(TORCH_EXTENSIONS_DIR=str(OUT/"runtime/torch_extensions"),TORCHINDUCTOR_FORCE_DISABLE_CACHES="1")


def old_trees():
    """Raw fingerprint only. Never parse outcomes or select cohorts from them."""
    result={}
    for root in sorted(V3.glob("phase3_sealed*")):
        h=hashlib.sha256()
        n=0
        for p in sorted(root.rglob("*")):
            if p.is_file():
                h.update(str(p.relative_to(root)).encode()+b"\0"+digest(p).encode()+b"\0")
                n+=1
        result[root.name]=dict(files=n,sha256=h.hexdigest())
    return result
