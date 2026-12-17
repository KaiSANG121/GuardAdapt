"""Two synthetic episodes and a restart. Stub every serial, camera, training and HTTP operation."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import simulate as sim
from simulate import base, f, s, h, run
import interepisode as online
import b2pool as pool
from quality import sha


def test_online():
    with TemporaryDirectory() as folder:
        root=Path(folder)
        with (patch.object(pool,"RESULT",root),patch.object(pool,"PRE",()),
              patch.object(pool,"WORK",root/"short_b2"),patch.object(online,"RECORDS",root/"updates"),
              patch.object(online,"ADAPTERS",root)):
            exercise(root)


def exercise(root):
    state=dict(version=11,enabled=False,dirs=0,calls=0)
    keys=iter(["u","k","u"])
    versions=[]
    adapt_calls=[]
    seed=root/"seed.pt"
    seed.write_bytes(b"test")
    seed_ep=Path(online.read(online.WORK/"updates/v01/committed.json")["episodes"][0])
    first=dict(version=1,model=online.name(1),saved_path=str(seed),sha256=sha(seed),parent=None,
               episodes=[str(seed_ep)],items=[],
               steps=45)
    # Use a synthetic starter slice from the first saved correction, never train or change that file.
    with patch.object(pool,"RESULT",seed_ep.parents[1]):
        first["items"]=[pool.human(seed_ep)]
    original=pool.human
    def select(ep):
        return first["items"][0] if ep==seed_ep else original(ep)
    base.write_json(root/"updates/v01/committed.json",first)
    wires={}

    def fake_post(api,body):
        if api=="/adapter/mode":
            state.update(enabled=body["enabled"],dirs=0)
            target=Path(body["load_path"])
            state["version"]=11 if not state["enabled"] else 1 if target==seed else 2
            return dict(status="ok")
        assert api=="/adapt" and state["enabled"]
        assert not body["reset_lora"] and not body["accumulate"] and body["steps"]==10
        assert body["lr"]==1e-4 and body["anchor_weight"]==1.5 and not body["include_policy_tail"]
        assert len(body["rescue_dirs"])==2+len(adapt_calls)
        assert all("trial_02" not in d for d in body["rescue_dirs"])
        adapt_calls.append(body)
        target=root/(body["save_tag"]+".pt")
        target.write_bytes(body["save_tag"].encode())
        state.update(version=state["version"]+1,dirs=len(body["rescue_dirs"]))
        order=[dict(path=d,source=d+"/correction",windows=len(pool.sample_info(Path(d)))) for d in body["rescue_dirs"]]
        _,_,touched=online.sample_plan(order,state["version"]-1,body["steps"],order[-1]["path"])
        return dict(body,num_rescue_dirs=state["dirs"],num_rescue_samples=sum(
            len(pool.sample_info(Path(p))) for p in body["rescue_dirs"]),update_count=state["version"],
            cache_hits=0,cache_misses=touched,
            saved_path=str(target),adapter_enabled=True,adapters_merged=True,
            loss_first_5=.08,loss_last_5=.04,weight_mode="merged",train_s=1.0)

    class Client(sim.TestHTTP):
        def health(self):
            return dict(base.BASE_EXPECTED,update_count=state["version"],adapter_enabled=state["enabled"],
                        adapters_merged=state["enabled"],weight_mode="merged" if state["enabled"] else "base_only",
                        merge_for_inference=True,rescue_dirs_count=state["dirs"],velanc_pool_size=100,
                        infer_count=state["calls"])

        def infer(self,q,front,wrist,prompt,use_monitor):
            assert state["enabled"] and self.expected_enabled and self.expected_count==state["version"]
            state["calls"]+=1
            if use_monitor and self.phase_calls==0 and self.phases%2==1:
                versions.append(state["version"])
            self.phase_calls+=1
            return np.tile(q,(20,1)),10.,11.,dict(active=True,metric="max_stall",threshold=6,
                                                 alarm=False,score=0.,progress=.2,ema=.2)

    class Terminal:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def flush(self):pass
        def wait_key(self,valid,*args):
            if valid=="uk":return next(keys)
            return {"ndx":"n","bx":"b","yn":"y","sfa":"s"}[valid]
        def poll_key(self):
            bus=wires[False].bus
            if bus.phase=="align":return "g"
            if bus.trial==3 and bus.phase=="human" and bus.step==37:return "q"
            return {("pre",12):"h", ("human",37):"r", ("post",49):"q"}.get((bus.phase,bus.step))

    def connect(bus):
        wire=sim.Wire(bus,"ok")
        wires[wire.leader]=bus._serial=wire

    make=h.hardware
    def hardware(out):
        robot,leader=make(out)
        robot.cameras=dict(front=sim.Cam(),wrist=sim.Cam())
        return robot,leader

    def start(session,row,q,im):
        session.observed=dict(ok=True)
        return True

    read_leader=h.Episode.read_leader
    def leader(self):
        lead=read_leader(self)
        if self.phase=="human":
            lead[5]=1361+min(10,max(0,len(self.rows)-17))*100
        return lead

    with (patch.object(h,"hardware",hardware),patch.object(h.Episode,"read_leader",leader),
          patch.object(sim.NexArmMotorsBus,"connect",connect),patch.object(s,"CbreakTerminal",Terminal),
          patch.object(s,"PolicyHTTPClient",Client),patch.object(base.Session,"check_start",start),
          patch("time.sleep",lambda *x:None),patch("signal.signal",lambda *x:None),
          patch.object(pool,"human",select),patch.object(online,"post",fake_post),
          patch.object(online,"check_file",lambda *x:None),patch("http.client.HTTPConnection",sim.reject)):
        for j,order in enumerate((run.plan()[:2],run.plan()[2:3])):
            dst=root/f"session_{j}"
            dst.mkdir()
            run.live(dst,order,11,online.history())
            assert not state["enabled"] and state["version"]==11 and not state["dirs"]
            assert len(online.history())==j+2
            assert run.score(root)[0]["trial"]==j+3
        assert versions==[1,2,2] and len(adapt_calls)==2
        records=[online.read(p) for p in sorted(root.glob("session_*/*/meta.json"))]
        assert [v["update_decision"] for v in records]==["ShortB2_02","operator_skip","ShortB2_03"]
        assert all(v["learning"] and v["accepted"] for v in records)
        assert all(v["pre_alarm_step"] is None and v["request_source"]=="operator" for v in records)
        assert records[-1]["end_reason"]=="human_end" and records[-1]["post_first"] is None
        (root/"updates/v04").mkdir()
        try:online.history()
        except SystemExit as ex:assert "禁止重复提交" in str(ex)
        else:raise AssertionError("pending update was ignored")


if __name__=="__main__":
    out=io.StringIO()
    try:
        with redirect_stdout(out):
            test_online()
    except BaseException:
        print(out.getvalue()[-1500:])
        raise
    print("PASS online u → next model, k → no training, restart → reload, next u excludes skipped data")
    print("PASS unconfirmed update blocks replay, exit restores Base")
    print("PASS operator handoff without alert, verified human-only end eligible for u")
