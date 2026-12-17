"""Compare the two alert rules on stored observations, using only data already seen at each step."""
import argparse
import json
from pathlib import Path
from statistics import median

from base import ROOT, write_csv
from stall import alarm_source, fast_stall


def replay(ep):
    meta = json.loads((ep/"meta.json").read_text())
    chunks = [json.loads(line) for line in (ep/"monitor.jsonl").read_text().splitlines()]
    log = ep/("rollout.jsonl" if (ep/"rollout.jsonl").exists() else "trajectory.jsonl")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    old = new = source = None
    for j, c in enumerate(chunks):
        if c["phase"] != "pre":
            break
        i, mon = c["step"], c["monitor"]
        if mon["alarm"] and old is None:
            old = c
        if new is None and i < len(rows) and rows[i]["phase"] == "pre":
            fast = fast_stall(rows[:i], chunks[:j], rows[i]["state"], mon)
            source = alarm_source(mon, fast)
            if source:
                new = c
    return dict(group=ep.parents[1].name, episode=ep.name, point=meta["point"], model=meta["model"],
                opened=meta.get("opened"), outcome=meta["outcome"],
                old_step=old and old["step"], old_s=old and old["t"],
                new_step=new and new["step"], new_s=new and new["t"], source=source,
                earlier_s=round(old["t"]-new["t"], 4) if old and new else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT/"outputs")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    results = []
    for group in ["short_corrections_1342_20261214", "ood_pairs_*_1342_20261214"]:
        for p in sorted(args.outputs.glob(group+"/session_*/trial_*/monitor.jsonl")):
            if (p.parent/"meta.json").is_file():
                results.append(replay(p.parent))
    for r in results:
        if r["group"].startswith("short"):
            print(r["episode"], r["old_s"], "→", r["new_s"], r["source"])
    base = [r for r in results if r["group"].startswith("ood_pairs_") and r["model"]=="Base"]
    paired = [r for r in base if r["earlier_s"] is not None]
    if paired:
        print("历史 Base", len(base), "原提示", sum(r["old_s"] is not None for r in base),
              "新提示", sum(r["new_s"] is not None for r in base),
              "两者均提示的局数", len(paired), "提前中位秒数", median(r["earlier_s"] for r in paired))
    if args.csv and results:
        write_csv(args.csv, results)


if __name__ == "__main__":
    main()
