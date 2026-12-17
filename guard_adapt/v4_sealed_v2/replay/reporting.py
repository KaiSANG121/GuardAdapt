"""Add transparent descriptive comparisons with the archived, interrupted first attempt."""
import json
import tarfile
from ..runtime import OUT,digest,read
from ..wire import tables
from .. import report
from .archive import ARCHIVE,MANIFEST
from .amendment import AMENDMENT,CHECK

_original_metrics=report.metrics


def comparison():
    base={}
    flows=[]
    with tarfile.open(ARCHIVE/"base_and_streams.tar") as tar:
        for member in tar:
            n=member.name
            if not (n.startswith("base/") or n.startswith("streams/") and n.endswith("/stream.json")):
                continue
            if n.startswith("base/") and not n.rsplit("/",1)[1].startswith("episode-"):
                continue
            with tar.extractfile(member) as fp:
                old=json.load(fp)
            new=read(OUT/n)
            if n.startswith("base/"):
                assert old["instance"]==new["instance"]
                block=base.setdefault(n.split("/")[1],dict(n=0,original_successes=0,repeat_successes=0,
                                                           success_disagreements=0,step_disagreements=0))
                block["n"]+=1
                block["original_successes"]+=old["success"]
                block["repeat_successes"]+=new["success"]
                block["success_disagreements"]+=old["success"]!=new["success"]
                block["step_disagreements"]+=old["steps"]!=new["steps"]
            else:
                flows.append({**{k:old[k] for k in ("method","group","seed")},
                              "original_bill":old["bill"],"repeat_bill":new["bill"]})
    assert sum(a["n"] for a in base.values())==270 and len(flows)==6
    return dict(original_archive=ARCHIVE.name,archive_sha256=read(MANIFEST)["tar_sha256"],
                amendment_sha256=digest(AMENDMENT),reset_validation_sha256=digest(CHECK),
                original_missing_costs="Rescues on aborted shadow assertions were not committed. Their steps are unknown and excluded from neither an imputed zero nor a combined bill.",
                base=base,committed_streams=flows)


def metrics(seeds):
    doc=_original_metrics(seeds)
    doc["attempt_comparison"]=comparison()
    return doc


def render(d):
    c=d["attempt_comparison"]
    lines=[tables.render(d),"","## 首次尝试与确定性复评","",
           "Light D5 的同一登记实例在首次尝试的四次重置中产生三种主相机图像。部署和反事实首报不一致触发停机；监督器曾重试，部分已报警的救援步数无法复原。原始文件与失败记录保存在 attempt1_unseeded_archive/，归档 SHA-256 为 "+c["archive_sha256"]+"。","",
           "本表单独列出已落盘的首次记录。上文的主结果仅计算修订后的完整对称复评，沿用原变体、初态、随机种子和方法参数。每个登记折及共享 Clean 均进行了两次冷启动、两次热复用及固定动作逐步验证。","","| Base 队列 | 局数 | 初次成功 | 复评成功 | 成败不同 | 步数不同 |","|---|---:|---:|---:|---:|---:|"]
    for name,b in sorted(c["base"].items()):
        lines.append(f"| {name} | {b['n']} | {b['original_successes']} | {b['repeat_successes']} | {b['success_disagreements']} | {b['step_disagreements']} |")
    lines+=["","| 安全折 | 方法 | 初次已落盘求助 / 步数 | 复评求助 / 步数 |","|---|---|---:|---:|"]
    for entry in c["committed_streams"]:
        old,new=entry["original_bill"],entry["repeat_bill"]
        lines.append(f"| {entry['group']} | {entry['method']} | {old['calls']} / {old['human_steps']} | {new['calls']} / {new['human_steps']} |")
    return "\n".join(lines)+"\n"
