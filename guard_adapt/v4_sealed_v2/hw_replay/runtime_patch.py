"""Use the hardware EGL vendor and keep the sealed runtime's per-run storage cap."""
import fcntl
import os
import subprocess
import time

from .. import runtime

FLOOR = 2_000_000_000
MIN_FREE_MIB = 45_000
_admission = None
SOFTWARE = ("LIBGL_ALWAYS_SOFTWARE", "GALLIUM_DRIVER", "LP_NUM_THREADS",
            "EGL_PLATFORM", "MESA_SHADER_CACHE_DISABLE", "MESA_SHADER_CACHE_DIR")
NVIDIA = {
    "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
    "MUJOCO_GL": "egl",
    "PYOPENGL_PLATFORM": "egl",
    "MUJOCO_EGL_DEVICE_ID": "0",
    "PYTHONHASHSEED": "0",
}


def hardware_environment(env):
    for key in SOFTWARE:
        env.pop(key, None)
    env.update(NVIDIA)
    return env


def apply():
    runtime.FLOOR = FLOOR
    if runtime.LIMIT != 1_500_000_000:
        raise RuntimeError("Unexpected sealed footprint limit")
    hardware_environment(os.environ)
    runtime.gpu_lock = shared_gpu_lock


class GpuBusy(RuntimeError):
    """A competing same-user process, the local sealed lock, or insufficient free VRAM."""


def _gpu_query(field):
    return subprocess.check_output(
        ["nvidia-smi", "-i", "0", field, "--format=csv,noheader,nounits"],
        text=True, timeout=20
    ).strip()


def _process_uid(pid):
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except FileNotFoundError:
        # A short-lived process can exit after the driver's PID snapshot.
        return None


def gpu_availability(min_free_mib=MIN_FREE_MIB):
    if type(min_free_mib) is not int or min_free_mib < 1:
        raise ValueError("A positive integer VRAM minimum in MiB is required")
    # Resolve only the current compute PID list of physical GPU 0. GL/MIG/other
    # GPUs are not inferred from global process names or usernames.
    pids = set()
    for line in _gpu_query("--query-compute-apps=pid").splitlines():
        if not line.strip().isdecimal() or int(line) <= 0:
            raise RuntimeError(f"Invalid compute PID from NVIDIA: {line!r}")
        pids.add(int(line))
    pid, uid = os.getpid(), os.getuid()
    own, foreign, vanished = [], [], []
    for other in sorted(pids - {pid}):
        owner = _process_uid(other)
        if owner is None:
            vanished.append(other)
        elif owner == uid:
            own.append(other)
        else:
            foreign.append(other)
    memory = _gpu_query("--query-gpu=memory.free")
    if not memory.isdecimal():
        raise RuntimeError(f"Invalid free VRAM from NVIDIA: {memory!r}")
    free = int(memory)
    return dict(ready=not own and free >= min_free_mib, gpu_index=0, free_mib=free,
                min_free_mib=min_free_mib, own_other_pids=own, other_user_pids=foreign,
                vanished_pids=vanished, pid=pid, uid=uid, epoch=time.time())


def shared_gpu_lock(min_free_mib=MIN_FREE_MIB):
    """Lock this evaluation's own GPU lease and return the actual admission sample."""
    global _admission
    apply()
    runtime.isolate()
    if runtime._gpu is not None:
        if _admission is None or _admission["pid"] != os.getpid():
            raise RuntimeError("Sealed GPU lease lacks a local admission record")
        return dict(_admission)
    handle = (runtime.OUT / "gpu.lock").open("a+")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise GpuBusy("Another sealed process holds gpu.lock") from error
        snapshot = gpu_availability(min_free_mib)
        if not snapshot["ready"]:
            raise GpuBusy(f"GPU 0 shared admission pending: {snapshot}")
        runtime._gpu = handle
        _admission = snapshot
        return dict(_admission)
    except BaseException:
        handle.close()
        raise
