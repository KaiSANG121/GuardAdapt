"""Role-checked, RNG-seeded NVIDIA EGL simulator and in-context hardware probe."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from ..runtime import LAUNCH, OUT, ROOT, isolate, write
from ..seal import registered
from .runtime_patch import apply, hardware_environment

ROLE = "GUARDADAPT_S2_ROLE"
_last = None
_channel = ContextVar("s2_hw_channel", default=None)


@contextmanager
def mode(purpose):
    global _last
    if purpose not in ("deploy", "evaluate"):
        raise ValueError(purpose)
    from guard_adapt import env_loader as loader
    if _last != purpose:
        loader._close_idle_workers()
        _last = purpose
    before = os.environ.get(ROLE)
    os.environ[ROLE] = purpose
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(ROLE, None)
        else:
            os.environ[ROLE] = before


def configure(worker_role=None):
    apply()
    isolate()
    from guard_adapt import env_loader as loader

    if getattr(loader, "_s2_hw_configured", False):
        return
    if getattr(loader, "_s2_configured", False):
        raise RuntimeError("A different sealed simulator is already installed")
    gate = registered()
    loader.OUT = OUT

    def checked(row):
        channel = _channel.get() or worker_role or "episode"
        gate.require(row, os.environ.get(ROLE), channel)
        metadata = loader._metadata()[row["variant_id"]]
        if any(metadata.get(k) != v for k, v in row.items() if k not in ("init_index", "seed")):
            gate.deny("Vendor metadata disagrees with registered row")
        return row

    class Channel(loader._Channel):
        def __init__(self, row, channel, paired=False):
            gate.require(row, os.environ.get(ROLE), channel, paired)
            token = _channel.set(channel)
            try:
                super().__init__(row, channel, paired)
            finally:
                _channel.reset(token)

    receive = loader.receive

    def authorized_receive(stream):
        msg = receive(stream)
        if isinstance(msg, dict) and msg.get("command") == "open":
            gate.require(json.loads(str(msg["row"])), os.environ.get(ROLE), worker_role, bool(msg["paired"]))
        return msg

    class Worker:
        TimeoutExpired = subprocess.TimeoutExpired

        @staticmethod
        def Popen(args, **kwargs):
            i = args.index("-m")
            assert args[i+1] == "guard_adapt.env_loader" and os.environ[ROLE] in ("deploy", "evaluate")
            env = kwargs["env"]
            hardware_environment(env)
            env["GUARDADAPT_S2_SIM_PATH"] = env["PYTHONPATH"]
            return subprocess.Popen(["bash", str(LAUNCH), __package__ + ".simulator", *args[i+2:]], **kwargs)

    endpoint = loader._socket_endpoint

    @contextmanager
    def bounded():
        with endpoint() as (local, remote):
            local.settimeout(150)
            yield local, remote

    loader._checked = checked
    loader._Channel = Channel
    if worker_role:
        loader.receive = authorized_receive
    loader.subprocess = Worker
    loader._socket_endpoint = bounded
    loader._s2_configured = loader._s2_hw_configured = True


def install_probe(loader, role, token):
    """Capture renderer identity on the serving thread while its GL context is current."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", token):
        raise ValueError("Invalid renderer probe token")
    receive, send = loader.receive, loader.send
    pending, recorded = None, False

    def tracked_receive(stream):
        nonlocal pending
        msg = receive(stream)
        if not recorded and isinstance(msg, dict) and str(msg.get("command", "")) == "reset":
            pending = stream
        return msg

    def tracked_send(stream, msg):
        nonlocal pending, recorded
        if pending is stream:
            pending = None
            if "error" not in msg:
                from OpenGL import GL
                def gl_string(which):
                    text = GL.glGetString(which)
                    if not text:
                        raise RuntimeError("GL identity is unavailable in the active renderer")
                    return text.decode("utf8")

                vendor = gl_string(GL.GL_VENDOR)
                renderer = gl_string(GL.GL_RENDERER)
                threads = [p.read_text().strip() for p in Path("/proc/self/task").glob("*/comm") if p.exists()]
                libraries = set()
                for line in Path("/proc/self/maps").read_text().splitlines():
                    parts = line.split(maxsplit=5)
                    if len(parts) == 6 and parts[5].startswith("/"):
                        path = parts[5]
                        name = Path(path).name.lower()
                        if ".so" in name and ("nvidia" in name or "libegl" in name) and Path(path).is_file():
                            libraries.add(path)
                info = dict(pid=os.getpid(), ppid=os.getppid(), role=role, gl_vendor=vendor, gl_renderer=renderer,
                            llvmpipe_threads=[n for n in threads if "llvmpipe" in n.lower()],
                            libraries=sorted(libraries), egl_vendor_library=os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"])
                write(OUT / "runtime/hw_probes" / token / f"{os.getpid()}.json", info, once=True)
                recorded = True
        return send(stream, msg)

    loader.receive = tracked_receive
    loader.send = tracked_send


def worker():
    apply()
    private = os.environ["GUARDADAPT_S2_SIM_PATH"]
    os.environ["PYTHONPATH"] = private
    sys.path[:0] = [*private.split(os.pathsep), str(ROOT / "libero_probe/sim_env/lib/python3.11/site-packages")]
    role = sys.argv[2]
    assert role in ("episode", "renderer")
    os.chdir(os.environ["TMPDIR"])
    configure(role)
    from guard_adapt import env_loader
    from ..replay.rng import install
    install(env_loader)
    token = os.environ.get("GUARDADAPT_S2_HW_PROBE")
    if token:
        install_probe(env_loader, role, token)
    env_loader._serve(int(sys.argv[1]), role)


if __name__ == "__main__":
    worker()
