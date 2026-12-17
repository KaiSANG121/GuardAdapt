"""Render matching machine-readable and Chinese reports from committed output only."""
from __future__ import annotations

import datetime
import json
import re
import time
import sys
import traceback
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

from guard_adapt.v3.inventory_v3 import OUT, V3, atomic, bytes_used, write
from guard_adapt.v3.seal_v3 import SealV3
from guard_adapt.v3.tables_v3 import render


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def pytest_evidence():
    xml = OUT / "part1_pytest.xml"
    if not xml.exists():
        return {}
    cases = ElementTree.parse(xml).findall(".//testcase")
    details = []
    for c in cases:
        status = next((s for s in ("failure", "error", "skipped") if c.find(s) is not None), "passed")
        details.append(dict(name=c.get("name"), result=status, time_s=float(c.get("time",0)),
                            message=(c.find(status).get("message","") if status != "passed" else None)))
    return dict(tests=len(details), passed=sum(c["result"]=="passed" for c in details),
                failures=sum(c["result"]=="failure" for c in details), errors=sum(c["result"]=="error" for c in details),
                skipped=sum(c["result"]=="skipped" for c in details), cases=details)


def report(final=False, destination=None):
    if destination is None:
        metrics_path, markdown_path = OUT/"overnight_v3_metrics.json", OUT/"OVERNIGHT_V3_SUMMARY.md"
    elif isinstance(destination, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,64}",destination) and not destination.lower().startswith("part"):
        metrics_path, markdown_path = OUT/(destination+"_metrics.json"), OUT/(destination+".md")
    else:
        raise ValueError("Snapshot destination must be a filename stem inside the overnight output directory")
    artifact_audit=None
    if final:
        from guard_adapt.v3 import final_audit, supplement_v3
        try:
            artifact_audit=final_audit.run()
        except Exception:
            artifact_audit={"status":"FAIL","reason":traceback.format_exc()}
            write(OUT/"final_artifact_audit.json",artifact_audit)
        try:
            progress=getattr(sys.modules.get("__main__"),"state",None)
            supplement_v3.run(OUT,progress)
        except Exception:
            where=OUT/"part2_supplement_new_traces.json"
            partial=read(where,{})
            partial.update(status="FAIL",reason=traceback.format_exc())
            write(where,partial)
    audit=read(OUT/"protected_audit.json", {})
    seal=SealV3.from_disk()
    now=time.time()
    stamp=datetime.datetime.fromtimestamp(now, ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")
    safety=dict(artifact_audit=artifact_audit, sealed_hits=seal.sealed_hits, sealed_counts={k:len(v) for k,v in seal.manifest_rows.items()},
                manifest_sha256=read(V3/"sealed_manifests/sha256.json"), protected=audit,
                bytes_added=bytes_used(), elapsed_s=now-audit["start_epoch"], gpu=read(OUT/"resident.json",{}).get("gpu"))
    parts={p.stem:read(p) for p in sorted(OUT.glob("part*.json"))}
    current=read(OUT/"status.json")
    payload=dict(status="REVIEW" if final else "IN_PROGRESS", final=final, report_time=stamp, safety=safety,
                 parts=parts, current=current, pytest=pytest_evidence(),
                 committed_stages={p.stem:read(p) for p in sorted((OUT/"stages").glob("*.json"))})
    # Account for both delivered files' own allocated blocks, including on their
    # first creation. All data writes use the same atomic fsync/rename helper.
    for _ in range(4):
        measured=bytes_used()
        safety["bytes_added"]=measured
        lines=["# GuardAdapt v3.1 过夜验收报告", "", f"生成时间为 {stamp}（台北）。", "",
               f"已复核 {audit['paths']:,} 项受保护路径，差异 {audit['differences']}。封存命中 {seal.sealed_hits}。"
               f"v3 新增文件占用 {measured/1e9:.3f} GB，累计运行 {safety['elapsed_s']/3600:.2f} 小时。", "",
               f"GPU 为 {safety['gpu']}。"]
        lines+=render(payload)
        write(metrics_path,payload)
        atomic(markdown_path,("\n".join(lines)+"\n").encode())
        if bytes_used()==measured:
            break
    return payload
