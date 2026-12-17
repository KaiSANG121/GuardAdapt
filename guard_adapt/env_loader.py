"""LIBERO-plus vision shifts and a synchronized clean renderer in separate simulator processes."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import atexit
import gc
import json
import os
from pathlib import Path
import pickletools
import re
import socket
import struct
import subprocess
import sys
import traceback
import zipfile

import numpy as np

from guard_adapt.seal import load_seal
from libero_probe.transport import PUBLIC, receive, send

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "libero_probe"
OUT = ROOT / "outputs/guard_adapt_gate0"
TYPES = {
    "Background Textures": ("background", r"(?P<task>.+)_(?P<shift>(?:table|tb)_\d+)"),
    "Light Conditions": ("light", r"(?P<task>.+)_(?P<shift>light_\d+)"),
    "Camera Viewpoints": ("camera", r"(?P<task>.+)_(?P<shift>view_[\d_-]+_initstate_0)"),
    "Sensor Noise": ("noise", r"(?P<task>.+)_view_0_0_100_0_0_initstate_0_(?P<shift>noise_\d+)"),
}


def _entry(name, task, kind, shift):
    return dict(name=name, task=task, base_task=task, suite="libero_10", variant_id=f"libero_10/{name}",
                shift_id=shift, perturbation_type=kind)


@lru_cache(maxsize=1)
def _metadata():
    index = PROBE / "vendor/LIBERO-plus/libero/libero/benchmark/task_classification.json"
    rows = {}
    for item in json.loads(index.read_text())["libero_10"]:
        if item["category"] not in TYPES:
            continue
        kind, pattern = TYPES[item["category"]]
        name = item["name"]
        match = re.fullmatch(pattern, name)
        if not match:
            raise ValueError(f"Unrecognized published {kind} identifier {name}")
        task = match["task"]
        rows[f"libero_10/{task}"] = _entry(task, task, "clean", "clean")
        rows[f"libero_10/{name}"] = dict(_entry(name, task, kind, match["shift"]), difficulty_level=int(item["difficulty_level"]))
    return rows


def catalog():
    """Published metadata only. Exclude perturbation variants forbidden at every init."""
    sealed = load_seal()
    return [r.copy() for v, r in _metadata().items() if v not in sealed.sealed_nonclean_variants]


def _clean(row):
    return dict(_metadata()[f'libero_10/{row["task"]}'], init_index=row["init_index"], seed=row["seed"])


def _checked(row):
    seal = load_seal()
    seal.check(row)
    metadata = _metadata()[row["variant_id"]]
    if any(row.get(k, v) != v for k, v in metadata.items()):
        raise ValueError("Instance differs from the published assignment")
    canonical = dict(metadata, init_index=row["init_index"], seed=int(row["seed"]))
    # All four visual interventions share the pristine task's authored initial states.
    # The source clean instance must be eligible even in an unpaired rollout.
    seal.check(_clean(canonical))
    return canonical


def make_instance(entry, init_index, seed):
    return _checked(dict(entry, init_index=init_index, seed=seed))


def _initial_row(path, index):
    """Read only the requested NumPy row from LIBERO's torch protocol-2 ZIP.

    These archives contain one UTF-8 encoded Latin-1 pickle string, without torch
    storage records. Count codepoint boundaries to locate the requested row. No
    other row is decoded into numbers, unpickled or supplied to a simulator.
    """
    with zipfile.ZipFile(path) as archive:
        meta, = (name for name in archive.namelist() if name.endswith("/data.pkl"))
        with archive.open(meta) as src:
            history = []
            shape = None
            while len(history) < 128:
                code = src.read(1)
                op = pickletools.code2op.get(code.decode("latin1"))
                if op is None:
                    raise ValueError("Unsupported initial-state archive")
                if op.name == "BINUNICODE":
                    size, = struct.unpack("<I", src.read(4))
                    if size > 100:
                        break
                    arg = src.read(size).decode("utf8")
                else:
                    arg = op.arg.reader(src) if op.arg else None
                if op.name == "TUPLE2" and len(history) >= 2 and all(
                    name in {"BININT1", "BININT2", "BININT"} for name, _ in history[-2:]
                ):
                    shape = tuple(n for _, n in history[-2:])
                history.append((op.name, arg))
            else:
                raise ValueError("Initial-state pickle metadata exceeds supported header")
            if (not shape or not 0 <= index < shape[0] or ("BINUNICODE", "f8") not in history
                    or ("BINUNICODE", "<") not in history or history[-2][0] != "NEWFALSE"
                    or not shape[0] * shape[1] * 8 <= size <= 2 * shape[0] * shape[1] * 8):
                raise ValueError(f"Unexpected initial-state layout or index {index} for shape {shape}")
            stride = shape[1] * 8
            def character(skip):
                head = src.read(1)
                if not head:
                    raise EOFError("Truncated initial state")
                h = head[0]
                if h < 128:
                    return h
                if h not in (194, 195):
                    raise ValueError("Unsupported initial-state encoding")
                continuation = src.read(1)
                if not continuation or continuation[0] & 192 != 128:
                    raise ValueError("Invalid Latin-1 UTF-8 continuation")
                if not skip:
                    return ((h & 3) << 6) | (continuation[0] & 63)
            for _ in range(index * stride):
                character(True)
            data = bytes(character(False) for _ in range(stride))
    state = np.frombuffer(data, dtype="<f8").copy()
    if not np.isfinite(state).all():
        raise ValueError("Nonfinite initial state")
    return state


def _process_env(engine):
    runtime = OUT / "runtime/simulator"
    private = runtime / "config" / engine
    private.mkdir(parents=True, exist_ok=True)
    source = PROBE / "vendor" / ("LIBERO-openpi" if engine == "original" else "LIBERO-plus")
    lib = source / "libero/libero"
    config = {"benchmark_root": lib, "assets": lib/"assets", "bddl_files": lib/"bddl_files",
              "init_states": lib/"init_files", "datasets": runtime/"datasets"}
    config_path = private / "config.yaml"
    content = json.dumps({k: str(v) for k, v in config.items()})
    if not config_path.exists():
        tmp = private / f"config.{os.getpid()}.tmp"
        tmp.write_text(content)
        os.replace(tmp, config_path)
    if config_path.read_text() != content:
        raise ValueError("Unexpected private LIBERO configuration")
    env = os.environ.copy()
    client = "/home/dky/vla-failure-recovery/third_party/openpi/packages/openpi-client/src"
    native = PROBE / "sim_env_native/usr"
    env.update(LIBERO_CONFIG_PATH=str(private), PYTHONPATH=os.pathsep.join(map(str, (ROOT, source, PROBE, client))),
               LD_LIBRARY_PATH=str(native/"lib/x86_64-linux-gnu")+os.pathsep+env.get("LD_LIBRARY_PATH", ""),
               MAGICK_HOME=str(native),
               MAGICK_CODER_MODULE_PATH=str(native/"lib/x86_64-linux-gnu/ImageMagick-6.9.11/modules-Q16/coders"),
               MAGICK_THREAD_LIMIT="1", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", MUJOCO_EGL_DEVICE_ID=env.get("MUJOCO_EGL_DEVICE_ID", "0"))
    for var, folder in {"TMPDIR":"tmp", "XDG_CACHE_HOME":"cache", "NUMBA_CACHE_DIR":"numba",
                        "MPLCONFIGDIR":"matplotlib", "__GL_SHADER_DISK_CACHE_PATH":"gl",
                        "CUDA_CACHE_PATH":"cuda", "PYTHONPYCACHEPREFIX":"pycache"}.items():
        path = runtime / folder
        path.mkdir(exist_ok=True)
        env[var] = str(path)
    return env


# A resident driver may reload this module after a diagnosed simulator error.
if "_close_idle_workers" in globals():
    _close_idle_workers()
_available = {}


def _reap(resources):
    sock, stream, proc = resources
    stream.close()
    sock.close()
    try:
        proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait()


@atexit.register
def _close_idle_workers():
    for key in list(_available):
        while _available[key]:
            _reap(_available[key].pop())


class _Channel:
    def __init__(self, row, role, paired=False):
        self.row = _checked(row)
        engine = "original" if row["perturbation_type"] == "clean" else "plus"
        self.key = (engine, role)
        idle = _available.setdefault(self.key, [])
        if idle:
            self.socket, self.stream, self.proc = idle.pop()
        else:
            env = _process_env(engine)
            with _socket_endpoint() as endpoints:
                local, remote = endpoints
                self.socket = local
                self.stream = local.makefile("rwb")
                try:
                    self.proc = subprocess.Popen(
                        [str(PROBE/"sim_env/bin/python"), "-B", "-m", "guard_adapt.env_loader", str(remote.fileno()), role],
                        pass_fds=(remote.fileno(),), cwd=env["TMPDIR"], env=env)
                except BaseException:
                    self.stream.close()
                    local.close()
                    raise
        try:
            self.call("open", row=json.dumps(self.row), paired=paired)
        except BaseException:
            self.close()
            raise

    def call(self, command, **fields):
        send(self.stream, dict(command=command, **fields))
        reply = receive(self.stream)
        if reply is None:
            raise RuntimeError(f"Simulator process stopped, exit code {self.proc.poll()}")
        if "error" in reply:
            raise RuntimeError(str(reply["error"]))
        return reply

    def close(self):
        resources = self.socket, self.stream, self.proc
        try:
            self.call("release")
        except (BrokenPipeError, OSError, EOFError, RuntimeError):
            _reap(resources)
        else:
            _available[self.key].append(resources)


@contextmanager
def _socket_endpoint():
    local, remote = socket.socketpair()
    try:
        yield local, remote
    finally:
        remote.close()


def _public(reply):
    if reply.keys() != PUBLIC:
        raise ValueError("Unexpected fields at public policy boundary")
    reply["prompt"] = str(reply["prompt"])
    return reply


class VisualEnv:
    def __init__(self, row, paired=False):
        self.row = _checked(row)
        self.paired = paired
        self.worker = None

    def __enter__(self):
        if self.worker is not None:
            raise RuntimeError("Environment already open")
        self.worker = _Channel(self.row, "episode", self.paired)
        return self

    def reset(self):
        return _public(self.worker.call("reset"))

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected finite 7D physical action")
        reply = self.worker.call("step", action=action)
        success = bool(reply.pop("terminal_success"))
        return _public(reply), success

    def step_chunk(self, actions):
        actions = np.asarray(actions)
        if actions.ndim != 2 or actions.shape[1] != 7 or not 1 <= len(actions) <= 10 or not np.isfinite(actions).all():
            raise ValueError("Expected 1..10 finite physical 7D actions")
        reply = self.worker.call("step_chunk", actions=actions)
        success = bool(reply.pop("terminal_success"))
        advanced = int(reply.pop("advanced"))
        return _public(reply), success, advanced

    def paired_observations(self):
        packet = self.worker.call("pair")
        shifted = _public({k: packet["shifted_" + k] for k in PUBLIC})
        clean = _public({k: packet["clean_" + k] for k in PUBLIC})
        if shifted["prompt"] != clean["prompt"]:
            raise ValueError("Clean oracle prompt differs from deployment prompt")
        return shifted, clean

    def clean_observation(self):
        return self.paired_observations()[1]

    def sync_audit(self):
        """Test-only scalar diagnostics, kept separate from the observation protocol."""
        return {k: v.item() for k, v in self.worker.call("audit").items()}

    def __exit__(self, *exc):
        self.worker.close()
        self.worker = None
        gc.collect()


def _object_xyz(env):
    return {name: env.sim.data.body_xpos[idx].copy() for name, idx in env.env.obj_body_id.items()}


def _object_rotations(env):
    return {name: env.sim.data.body_xmat[idx].copy() for name, idx in env.env.obj_body_id.items()}


def _current_shifted_observation(env, row):
    """Sample the published sensors at the exact state forwarded to the clean renderer.

    Robosuite's periodic observation cache may lag the final physics substep.
    Direct sensor reads leave that stock policy cache and its clocks untouched.
    """
    from sim_variants import RAW_SENSORS, public_observation
    env.sim.forward()
    cache = {}
    raw = {k: env.env._observables[k]._sensor(cache) for k in sorted(RAW_SENSORS)}
    noise = getattr(env, "noise", 0)
    if noise:
        from PIL import Image
        from libero.libero.envs import env_wrapper as vendor
        transforms = (vendor.motion_blur, vendor.gaussian_blur, vendor.zoom_blur, vendor.fog, vendor.glass_blur)
        family, severity0 = divmod(noise - 1, 10)
        # Re-rendering a rescue pair cannot advance the deployment sensor RNG.
        rng = np.random.get_state()
        try:
            np.random.seed((row["seed"] ^ round(env.sim.data.time * 1_000_000)) % 2**32)
            raw["agentview_image"] = np.asarray(transforms[family](Image.fromarray(raw["agentview_image"]),
                                                  severity=severity0+1), dtype=np.uint8)
        finally:
            np.random.set_state(rng)
    return public_observation(raw, env.language_instruction)


def _serve(fd, role):
    # Pinned LIBERO-plus fog uses NumPy 1.x's name for its float64 dtype.
    # Limit this compatibility alias to the isolated simulator interpreter.
    if "float_" not in np.__dict__:
        np.float_ = np.float64
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.errors import RandomizationError
    from sim_variants import public_observation
    import random
    env = clean = raw = None
    with socket.socket(fileno=fd) as sock, sock.makefile("rwb") as stream:
        try:
            while (msg := receive(stream)) is not None:
                cmd = str(msg["command"])
                if cmd == "open" and env is None:
                    row = _checked(json.loads(str(msg["row"])))
                    kind = row["perturbation_type"]
                    if role == "renderer" and kind != "clean":
                        raise ValueError("Oracle renderer only accepts a clean instance")
                    lib = Path(os.environ["PYTHONPATH"].split(os.pathsep)[1])/"libero/libero"
                    initial = lib/"init_files/libero_10"/f'{row["task"]}.pruned_init'
                    bddl = lib/"bddl_files/libero_10"/f'{row["name"]}.bddl'
                    random.seed(row["seed"])
                    np.random.seed(row["seed"])
                    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256,
                                             camera_widths=256, hard_reset=False, ignore_done=True)
                    env.seed(row["seed"])
                    if bool(msg["paired"]):
                        clean = _Channel(_clean(row), "renderer")
                    reply = {}
                elif cmd == "release":
                    if clean is not None:
                        clean.close()
                    if env is not None:
                        env.close()
                    clean = env = raw = None
                    gc.collect()
                    reply = {}
                elif cmd == "reset":
                    _checked(row)
                    for attempt in range(20):
                        try:
                            env.env.reset()
                            break
                        except RandomizationError:
                            if attempt == 19:
                                raise
                    if role == "episode":
                        state = _initial_row(initial, row["init_index"])
                        if state.shape != (1+env.sim.model.nq+env.sim.model.nv,):
                            raise ValueError("Authored initial state and simulator geometry differ")
                        raw = env.set_init_state(state)
                        for _ in range(10):
                            raw = env.step([0.]*6+[-1.])[0]
                        if clean:
                            clean.call("reset")
                        reply = public_observation(raw, env.language_instruction)
                    else:
                        reply = {}
                elif cmd == "step_chunk" and role == "episode" and raw is not None:
                    success = False
                    for advanced, action in enumerate(msg["actions"], start=1):
                        raw, _, done, _ = env.step(action.tolist())
                        success = bool(done and env.check_success())
                        if success:
                            break
                    reply = dict(public_observation(raw, env.language_instruction), terminal_success=success, advanced=advanced)
                elif cmd == "step" and role == "episode" and raw is not None:
                    raw, _, done, _ = env.step(msg["action"].tolist())
                    reply = dict(public_observation(raw, env.language_instruction),
                                 terminal_success=bool(done and env.check_success()))
                elif cmd in {"pair", "audit"} and clean and raw is not None:
                    _checked(row)
                    shifted = _current_shifted_observation(env, row)
                    packet = {"state": env.sim.get_state().flatten()}
                    pristine = clean.call("render", **packet)
                    if cmd == "pair":
                        reply = {**{"shifted_"+k:v for k,v in shifted.items()},
                                 **{"clean_"+k:v for k,v in pristine.items()}}
                    else:
                        pos = _object_xyz(env)
                        rotations = _object_rotations(env)
                        packet.update(names=np.array(sorted(pos)), xyz=np.array([pos[n] for n in sorted(pos)]),
                                      rotations=np.array([rotations[n] for n in sorted(pos)]),
                                      proprio=shifted["observation/state"])
                        reply = clean.call("sync_audit", **packet)
                        stale = public_observation(raw, env.language_instruction)
                        reply["stock_sensor_age_max_abs"] = float(np.max(np.abs(stale["observation/state"]-shifted["observation/state"])))
                elif cmd in {"render", "sync_audit"} and role == "renderer":
                    _checked(row)
                    state = msg["state"]
                    if state.shape != (1+env.sim.model.nq+env.sim.model.nv,):
                        raise ValueError("Clean and shifted model state layouts differ")
                    # This wrapper calls sim.set_state_from_flattened, sim.forward,
                    # updates observables and renders both cameras in the clean engine.
                    raw = env.regenerate_obs_from_state(state)
                    public = public_observation(raw, env.language_instruction)
                    if cmd == "render":
                        reply = public
                    else:
                        pos = _object_xyz(env)
                        if sorted(pos) != list(msg["names"]):
                            raise ValueError("Different body names in clean and shifted scenes")
                        xyz = np.array([pos[n] for n in sorted(pos)])
                        rotations = _object_rotations(env)
                        object_matrices = np.array([rotations[n] for n in sorted(pos)])
                        rerender = public_observation(env.regenerate_obs_from_state(state), env.language_instruction)
                        reply = dict(flat_state_max_abs=float(np.max(np.abs(env.sim.get_state().flatten()-state))),
                                     object_xyz_max_abs=float(np.max(np.abs(xyz-msg["xyz"]))),
                                     object_rotation_max_abs=float(np.max(np.abs(object_matrices-msg["rotations"]))),
                                     proprio_max_abs=float(np.max(np.abs(public["observation/state"]-msg["proprio"]))),
                                     clean_engine="original", clean_rgb_equal=all(np.array_equal(public[k], rerender[k])
                                         for k in ("observation/image", "observation/wrist_image")))
                else:
                    raise ValueError(f"Invalid simulator operation {cmd} for role {role}")
                send(stream, reply)
        except BaseException:
            send(stream, {"error": traceback.format_exc()})
        finally:
            if clean:
                clean.close()
            if env is not None:
                env.close()
            gc.collect()


def sync_audit_four():
    """Check paired clean poses and rendering on a physical state reached by motion."""
    screened = [json.loads(line) for line in (OUT / "step1_episodes.jsonl").read_text().splitlines() if line]
    reports = {}
    for kind, _ in TYPES.values():
        row = next(rec["instance"] for rec in screened if rec["instance"]["perturbation_type"] == kind)
        with VisualEnv(row, paired=True) as env:
            env.reset()
            env.step_chunk(np.tile([.21, -.12, .15, .10, .06, -.08, -1.], (5, 1)))
            shifted, clean = env.paired_observations()
            audit = env.sync_audit()
            paired_error = float(np.max(np.abs(shifted["observation/state"] - clean["observation/state"])))
            if abs(audit["proprio_max_abs"] - paired_error) > 1e-12:
                raise ValueError("Public rescue packets and independent physics audit disagree")
            audit["proprio_max_abs"] = paired_error
            for k in ("image", "wrist_image"):
                rgb = "observation/" + k
                audit[k + "_mean_abs_shift"] = float(np.abs(shifted[rgb].astype(np.float32) - clean[rgb]).mean())
        reports[kind] = dict(audit, variant_id=row["variant_id"], init_index=row["init_index"])
    return reports


if __name__ == "__main__":
    _serve(int(sys.argv[1]), sys.argv[2])
