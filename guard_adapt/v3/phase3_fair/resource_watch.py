"""Sample disk headroom between episode commits, including during GPU updates."""
import fcntl
import shutil
import sys
import time
from guard_adapt.v3.phase3.phase3_seal import V3, read, write


def main(stage):
    folder = V3 / {"dev":"phase3_fair_dev","main":"phase3_sealed_fair"}[stage]
    report = folder / "resource_samples.json"
    with (folder / "resource_watch.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            free = shutil.disk_usage(folder).free / 1e9
            prior = read(report) if report.exists() else {}
            write(report,dict(min_free_GB=min(free,prior.get("min_free_GB",free)),
                              latest_free_GB=free,observations=prior.get("observations",0)+1,last_epoch=time.time()))
            if stage == "dev":
                if all((folder / name).is_file() and read(folder / name)["status"]=="PASS"
                       for name in ("flowdagger_fair_lock.json","timelydagger_fair_lock.json")):
                    return
            elif (folder / "state.json").exists() and read(folder/"state.json")["event"] == "stage2_complete":
                return
            time.sleep(15)


if __name__ == "__main__":
    main(sys.argv[1])
