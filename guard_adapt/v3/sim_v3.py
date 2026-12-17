"""Isolate every renderer, guard row access and restore the published robot joint offset."""
from functools import lru_cache
import json
import re
import subprocess
import sys
from pathlib import Path

from guard_adapt.v3.inventory_v3 import OUT
from guard_adapt.v3.seal_v3 import INDEX, install

def configure():
    install()
    from guard_adapt import env_loader as loader
    if getattr(loader, "_v3_configured", False):
        return
    loader.OUT = OUT
    previous = loader._metadata
    @lru_cache(maxsize=1)
    def metadata():
        rows = previous().copy()
        for r in json.loads(INDEX.read_bytes())["libero_10"]:
            if r["category"] == "Robot Initial States":
                name=r["name"]
                task, sep, shift=name.partition("_view_")
                if not sep or not re.fullmatch(r"[\d_-]+_initstate_\d+",shift):
                    raise ValueError(name)
                entry=loader._entry(name,task,"init_state","view_"+shift)
                rows[entry["variant_id"]]=dict(entry,difficulty_level=r["difficulty_level"])
        return rows
    loader._metadata=metadata
    class Worker:
        TimeoutExpired=subprocess.TimeoutExpired
        @staticmethod
        def Popen(args, **kwargs):
            args=list(args)
            where=args.index("-m")+1
            assert args[where]=="guard_adapt.env_loader"
            args[where]="guard_adapt.v3.sim_v3"
            return subprocess.Popen(args,**kwargs)
    loader.subprocess=Worker
    socket_endpoint=loader._socket_endpoint
    from contextlib import contextmanager
    @contextmanager
    def bounded_socket():
        with socket_endpoint() as (local,remote):
            local.settimeout(150)
            yield local,remote
    loader._socket_endpoint=bounded_socket
    loader._v3_configured=True

def serve():
    configure()
    import numpy as np
    from guard_adapt import env_loader as loader
    import libero.libero.envs as envs
    Base=envs.OffScreenRenderEnv
    class StateAwareRenderEnv(Base):
        def __init__(self, *, bddl_file_name, **kwargs):
            self._v3_name=Path(bddl_file_name).stem
            super().__init__(bddl_file_name=bddl_file_name,**kwargs)

        def set_init_state(self,state):
            variant="libero_10/"+self._v3_name
            row=loader._metadata()[variant]
            if row["perturbation_type"]!="init_state":
                return super().set_init_state(state)
            robot=self.robots[0]
            number=self._v3_name.rsplit("_",1)[1]
            assert type(robot.robot_model).__name__.endswith("Panda"+number)
            joints=np.asarray(robot._ref_joint_pos_indexes,dtype=int)
            expected=np.asarray(robot.robot_model.init_qpos)
            state=state.copy()
            state[1+joints]=expected
            state[1+self.sim.model.nq+np.asarray(robot._ref_joint_vel_indexes,dtype=int)]=0
            raw=super().set_init_state(state)
            assert np.allclose(self.sim.data.qpos[joints],expected,rtol=0,atol=1e-10)
            return raw
    envs.OffScreenRenderEnv=StateAwareRenderEnv
    loader._serve(int(sys.argv[1]),sys.argv[2])

if __name__=="__main__":
    serve()
