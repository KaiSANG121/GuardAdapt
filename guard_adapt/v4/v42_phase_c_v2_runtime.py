"""Original offline launcher entry for the ordered v4.2 Dev run."""
import os
import sys

if __name__=="__main__":
    os.environ["GUARD_ADAPT_VERSION"]="4.2"
    from . import v42_phase_c_v2 as phase
    {"work":phase.work,"supervise":phase.supervise,"wait-event":phase.wait_event}[sys.argv[1]]()
