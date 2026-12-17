"""Initialize the private runtime before importing archive readers shared with the GPU stack."""
import os
import sys
from pathlib import Path
from . import v42_phase_c as phase
from .runtime import OUT, configure
from .stream import hashfile, immutable


def main():
    os.environ["GUARD_ADAPT_VERSION"]="4.2"
    configure()
    immutable(OUT/"v42_phase_c_runtime.json",dict(module=__spec__.name,
              source_sha256=hashfile(Path(__file__)),release_sha256=hashfile(phase.RELEASE)))
    phase.MODULE=__spec__.name
    if sys.argv[1]=="work":
        from .gpu import initialize
        initialize()
        phase.work()
    elif sys.argv[1]=="supervise":
        phase.supervise()
    else:
        raise ValueError(sys.argv[1])


if __name__=="__main__":
    main()
