"""Independent end-of-run artifact and resident-process checks, using CPU tensors only."""
import hashlib
import json
import os
import pickle
import re
from pathlib import Path

from guard_adapt.v3.inventory_v3 import OUT, V3, ROOT, write
from guard_adapt.v3.seal_v3 import SealV3

def digest(path):
    sha=hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(2**20),b""):
            sha.update(block)
    return sha.hexdigest()

def run():
    import torch
    guard=SealV3()
    events=[json.loads(line) for line in (OUT/"events.jsonl").read_text().splitlines()]
    pids=sorted({e["pid"] for e in events})
    loads=sum(e["event"]=="model_resident" for e in events)
    protected=json.loads((OUT/"protected_audit.json").read_bytes())
    path_specs=[]
    for p in V3.rglob("*"):
        if p.is_file() and ("adapter" in p.name or p.suffix in {".pt",".pth",".safetensors",".ckpt",".bin"}):
            path_specs.append(p)
    entries=[]
    bad=[]
    for p in sorted(path_specs):
        # Executable/kernel caches are build outputs, never model checkpoints.
        if (OUT/"runtime") in p.parents:
            continue
        if p.name not in ("adapter-5.pkl","adapter-10.pkl"):
            bad.append(str(p.relative_to(V3)))
            continue
        with p.open("rb") as handle:
            obj=pickle.load(handle)
        layers=obj.get("layers",{})
        tensors=[t for pair in layers.values() for t in pair]
        ok=(set(obj)=={"arm","layers"} and len(layers)>0 and all(len(pair)==2 for pair in layers.values())
            and all(isinstance(t,torch.Tensor) and t.device.type=="cpu" and t.dtype==torch.bfloat16 for t in tensors))
        entries.append(dict(path=str(p.relative_to(V3)),arm=obj.get("arm"),bytes=p.stat().st_size,
                            numel=sum(v.numel() for v in tensors),sha256=digest(p),bf16_lora_only=ok))
        if not ok:
            bad.append(str(p.relative_to(V3)))
    actual={"status":"PASS" if (loads==1 and len(pids)==1 and not bad and not guard.sealed_hits and protected["differences"]==0) else "FAIL",
            "policy_pids":pids,"resident_load_events":loads,"heldout_lanes":4,"adapter_count":len(entries),
            "checkpoints":entries,"unexpected_model_archives":bad,"sealed_hits":guard.sealed_hits,
            "protected_paths_checked":protected["paths"],"protected_changed":protected["differences"]}
    write(OUT/"final_artifact_audit.json",actual)
    return actual
