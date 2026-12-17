"""Exact registry membership for autonomous holds, deployment rows and public anchors."""
from functools import lru_cache
from .registration import PROTOCOL,RECEIPT,ANCHOR_SOURCE,SealV3
from .runtime import OUT,read,digest
import fcntl, json, os


class LeakageError(ValueError):
    pass


class SealedV2Seal:
    def __init__(self,p,production=False):
        self.hold={};self.stream={};self.clean=set();self.clean_render={};self.local_denials=0;self.production=production
        folds=p["folds"]
        if len(folds)!=10 or len({f["task"] for f in folds.values()})!=10:
            raise LeakageError("Ten distinct tasks required")
        def add(reg,row):
            key=(row["variant_id"],row["init_index"])
            if key in reg:raise LeakageError("Duplicate registry entry")
            reg[key]=row
        for r in p["clean"]:
            if r["perturbation_type"]!="clean":raise LeakageError("Invalid clean panel")
            add(self.hold,r)
            self.clean.add((r["task"],r["init_index"]))
        for f in folds.values():
            for side,reg in (("main",self.hold),("stream",self.stream)):
                for r in f[side]:
                    if (r["task"],r["init_index"]) in self.clean:raise LeakageError("Sealed clean reset alias")
                    add(reg,r)
                    if side=="stream":
                        name=r["task"]
                        self.clean_render[(name,r["init_index"],r["seed"])]=dict(task=name,base_task=name,suite="libero_10",
                            name=name,variant_id="libero_10/"+name,init_index=r["init_index"],seed=r["seed"],
                            perturbation_type="clean",shift_id="clean")
        if len(self.hold)!=210 or len(self.stream)!=210 or self.hold.keys() & self.stream.keys():
            raise LeakageError("Incomplete or overlapping registry")
        self.anchors={tuple(sorted(a.items())) for a in read(ANCHOR_SOURCE)}

    @property
    def sealed_hits(self):
        if not self.production:return self.local_denials
        p=OUT/"role_denials.jsonl"
        return len(p.read_bytes().splitlines()) if p.exists() else 0

    def deny(self,why):
        self.local_denials+=1
        if self.production:
            with (OUT/"role_denials.jsonl").open("a") as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                f.write(json.dumps({"pid":os.getpid(),"reason":why})+"\n")
                f.flush()
                os.fsync(f.fileno())
        raise LeakageError(why)

    def require(self,row,purpose,channel="episode",paired=False):
        if not isinstance(row,dict) or type(row.get("init_index")) is not int or type(row.get("seed")) is not int:
            return self.deny("Invalid row identity")
        k=(row.get("variant_id"),row["init_index"])
        if purpose=="evaluate" and channel=="episode" and not paired and self.hold.get(k)==row:return row
        if purpose=="deploy":
            if channel=="episode" and self.stream.get(k)==row:return row
            if channel=="renderer" and not paired and (row.get("task"),row["init_index"]) not in self.clean and self.clean_render.get((row.get("task"),row["init_index"],row["seed"]))==row:
                SealV3.from_disk().assert_open(row["variant_id"],row["init_index"])
                return row
        if purpose=="train" and channel=="episode" and not paired and self.stream.get(k)==row:return row
        return self.deny(f"Unauthorized {purpose}/{channel} {k}")

    def anchor(self,row):
        if tuple(sorted(row.items())) not in self.anchors:return self.deny("Unregistered Dev anchor")
        if (row["variant_id"],row["init_index"]) in self.hold.keys()|self.stream.keys():return self.deny("Anchor overlaps sealed assignment")
        SealV3.from_disk().assert_open(row["variant_id"],row["init_index"])


@lru_cache(None)
def registered():
    rec=read(RECEIPT)
    if rec["protocol_sha256"]!=digest(PROTOCOL) or any(p.stat().st_mode & 0o222 for p in (PROTOCOL,RECEIPT)):
        raise LeakageError("Sealed registration hash or file mode mismatch")
    return SealedV2Seal(read(PROTOCOL),production=True)
