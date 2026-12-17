"""Read atomic receipts, summarize committed streams, and sample disk headroom."""
import fcntl
import os
import shutil
import time
from collections import defaultdict
from datetime import datetime
from statistics import mean,stdev
from .phase3_seal import OUT,read,write

def live(pid):
    from pathlib import Path
    stat=Path(f"/proc/{pid}/stat")
    try:
        return stat.read_text().split(") ",1)[1].split()[0]!="Z"
    except FileNotFoundError:
        return False

def totals(records):
    data=defaultdict(list)
    for r in records:
        for c in r["cells"]:
            for fam in (c["kind"],"all"):
                data[c["method"],c["stream_seed"],c["target_k"],fam].append(c)
    rows=[]
    for (method,seed,k,fam),cells in sorted(data.items()):
        n=sum(c["main"]["sr"]["n"] for c in cells)
        good=sum(c["main"]["sr"]["count"] for c in cells)
        clean=mean(c["clean"]["sr"]["value"] for c in cells)
        steps=sum(c["human_steps"] for c in cells)
        rows.append(dict(method=method,seed=seed,k=k,family=fam,shifts=len(cells),ood_success=good,n=n,
            ood_sr=good/n,clean_macro_sr=clean,proxy_steps=steps,
            exhausted=sum(c["status"]=="STREAM_EXHAUSTED" for c in cells)))
    return rows

def main():
    lock=(OUT/"observer.lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=None
    while True:
        state=read(OUT/"state.json")
        fb=len(list((OUT/"frozen").glob("episode-*.json")))
        paths=sorted((OUT/"main").glob("*/*/seed-*/stream.json"))
        sanity=sorted((OUT/"sanity").glob("*/seed-*/stream.json"))
        low=read(OUT/"disk_samples.json") if (OUT/"disk_samples.json").exists() else {}
        free=shutil.disk_usage(OUT).free/1e9
        low.update(min_free_GB=min(low.get("min_free_GB",free),free),latest_free_GB=free,
                   last_epoch=time.time(),observations=low.get("observations",0)+1)
        write(OUT/"disk_samples.json",low)
        state_key=fb,len(paths),len(sanity),state["event"]
        running=live(state["pid"])
        if previous!=state_key or not running:
            rows=totals([read(path) for path in paths])
            if rows:
                write(OUT/"p3_3_committed_summary.json",dict(completed_streams=len(paths),rows=rows))
            lines=["# GuardAdapt v3.1 · Phase 3","",
                   f"冻结基座 {fb}/505 局。低偏移 {len(sanity)}/4 条流。持久化偏移 {len(paths)}/70 条流。", "",
                   f"当前事件 `{state['event']}`。最近检查 {datetime.now().astimezone().isoformat(timespec='seconds')}。"
                   f"剩余磁盘 {free:.2f} GB，采样最低 {low['min_free_GB']:.2f} GB。"]
            if rows:
                lines+=["","|方法|种子|K|已完偏移|OOD 成功 / 局数|Clean SR|代理步数|耗尽流|","|---|---:|---:|---:|---:|---:|---:|---:|"]
                for r in rows:
                    if r["family"]=="all":
                        lines.append(f"|{r['method']}|{r['seed']}|{r['k']}|{r['shifts']}|{r['ood_success']} / {r['n']}|{100*r['clean_macro_sr']:.1f}%|{r['proxy_steps']}|{r['exhausted']}|")
            if not running and state["event"]!="complete":
                lines+=["","驱动进程已退出，已提交的逐局结果和检查点可续跑。"]
            write(OUT/"PROGRESS_P3_SUMMARY.md",("\n".join(lines)+"\n").encode())
            previous=state_key
        if state["event"]=="complete" or not running:
            return
        time.sleep(20)

if __name__=="__main__":
    main()
