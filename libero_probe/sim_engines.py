"""Activate an unmodified native simulator checkout at a between-episode boundary.

Both upstream repositories publish a package named libero and register robot
classes in Robosuite singletons. Preserve each package's module objects and
registrations so a clean episode uses exactly the engine shipped by OpenPI.
"""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from weakref import WeakSet


ROOT=Path(__file__).resolve().parent
SOURCES={"original":ROOT/"vendor/LIBERO-openpi","plus":ROOT/"vendor/LIBERO-plus"}
_active=None
_packages={}
_registrations={}
_live=WeakSet()


def private_config(name):
    root=SOURCES[name]/"libero/libero"
    config=ROOT/"sim_config"/name
    config.mkdir(parents=True,exist_ok=True)
    values={"benchmark_root":root,"assets":root/"assets","bddl_files":root/"bddl_files",
            "init_states":root/"init_files","datasets":ROOT.parent/"outputs/libero_m0_m1_probe/phase0"}
    expected={k:str(v) for k,v in values.items()}
    path=config/"config.yaml"
    if path.exists():
        if json.loads(path.read_text())!=expected:
            raise ValueError(f"Simulator path configuration does not match {name} checkout")
    else:
        with tempfile.NamedTemporaryFile(mode="w",dir=config,delete=False) as f:
            json.dump(expected,f,indent=2)
        os.replace(f.name,path)
    return config


def _registries():
    from robosuite.environments.base import REGISTERED_ENVS
    from robosuite.models.robots.robot_model import REGISTERED_ROBOTS
    from robosuite.robots import ROBOT_CLASS_MAPPING
    return REGISTERED_ENVS, REGISTERED_ROBOTS, ROBOT_CLASS_MAPPING


def _state():
    from robosuite.models.objects import MujocoXMLObject
    return [d.copy() for d in _registries()], MujocoXMLObject._get_object_subtree


def activate(name):
    global _active
    if _active==name:
        return
    if any(hasattr(env,"env") for env in _live):
        raise RuntimeError("Concurrent different LIBERO engines require separate simulator processes")
    from robosuite.models.objects import MujocoXMLObject
    # Plus also replaces the shared XML object loader to support added objects.
    # Store/restore it together with Robosuite's robot and environment registries.
    if not _registrations:
        _registrations[None]=_state()
    loaded={k:v for k,v in sys.modules.items() if k=="libero" or k.startswith("libero.")}
    if _active is not None:
        _packages[_active]=loaded
        _registrations[_active]=_state()
    for k in loaded:
        del sys.modules[k]
    registries,loader=_registrations.get(name,_registrations[None])
    for live,snapshot in zip(_registries(),registries,strict=True):
        live.clear()
        live.update(snapshot)
    MujocoXMLObject._get_object_subtree=loader
    source=SOURCES[name]
    os.environ["LIBERO_CONFIG_PATH"]=str(private_config(name))
    locations={str(v) for v in SOURCES.values()}
    sys.path[:]=[str(source)]+[p for p in sys.path if p not in locations]
    sys.modules.update(_packages.get(name,{}))
    importlib.invalidate_caches()
    module=importlib.import_module("libero.libero.envs")
    if Path(module.__file__).resolve().parent!=source/"libero/libero/envs":
        raise RuntimeError(f"Failed to load requested {name} LIBERO implementation")
    _active=name


def track(env):
    _live.add(env)
