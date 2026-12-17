"""Use Phase3Seal with the original registration and a private renderer runtime."""
import os
import subprocess
import sys

from guard_adapt.v3.phase3.phase3_seal import ROOT, V3

OUT = V3 / 'phase3_sealed_fair'
_guard_installed = False


def guard_writes():
    """Protect archived evidence even when imported helpers use a historical default."""
    global _guard_installed
    if _guard_installed:
        return
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
    root = str(ROOT) + os.sep
    allowed = str(OUT)

    def check(event, args):
        if event == 'open' and args[2] & write_flags:
            paths = args[:1]
        elif event in ('os.mkdir', 'os.rmdir', 'os.remove', 'os.utime', 'os.chmod', 'os.truncate'):
            paths = args[:1]
        elif event in ('os.rename', 'os.link'):
            paths = args[:2]
        elif event == 'os.symlink':
            paths = args[1:2]
        else:
            return
        for path in paths:
            if isinstance(path, (str, bytes, os.PathLike)):
                name = os.path.abspath(os.fsdecode(path))
                if name.startswith(root) and name != allowed and not name.startswith(allowed + os.sep):
                    raise PermissionError(f'Phase 3 fair write outside continuation output: {name}')

    sys.addaudithook(check)
    _guard_installed = True


def configure():
    guard_writes()
    from guard_adapt import env_loader
    from guard_adapt.v3 import seal_v3, sim_v3
    from guard_adapt.v3.phase3 import simulator

    # registration() continues to check the archived protocol against its receipt.
    # configure() installs the original role-separated renderer pools and guards.
    simulator.configure()
    env_loader.OUT = sim_v3.OUT = seal_v3.OUT = OUT

    class Worker:
        TimeoutExpired = subprocess.TimeoutExpired

        @staticmethod
        def Popen(argv, **kwargs):
            argv = list(argv)
            index = argv.index('-m') + 1
            assert argv[index] == 'guard_adapt.env_loader'
            argv[index] = 'guard_adapt.v3.phase3_fair.simulator_fair'
            return subprocess.Popen(argv, **kwargs)

    env_loader.subprocess = Worker


if __name__ == '__main__':
    from guard_adapt.v3.sim_v3 import serve
    configure()
    serve()
