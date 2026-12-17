"""Wake on the end of preflight, commit the amendment, then hand off to one supervisor."""
import fcntl
import os
from pathlib import Path
import select
import subprocess
import sys
from ..runtime import LAUNCH, OUT, isolate


def main(pid):
    isolate()
    with (OUT/"replay_launch.lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            fd=os.pidfd_open(pid)
        except ProcessLookupError:
            pass
        else:
            try:
                cmd=(Path("/proc")/str(pid)/"cmdline").read_bytes().split(b"\0")
                assert b"guard_adapt.v4_sealed_v2.replay.validate" in cmd
                select.select([fd],[],[])
            finally:
                os.close(fd)
        if not (OUT/"s2_reset_determinism_check.json").is_file():
            raise RuntimeError("Validation stopped before publishing a passing receipt")
        for module,args in (("amendment",[]),("driver",["supervise"])):
            subprocess.run(["bash",str(LAUNCH),"guard_adapt.v4_sealed_v2.replay."+module,*args],check=True)

if __name__=="__main__":
    main(int(sys.argv[1]))
