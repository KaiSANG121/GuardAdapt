"""Model selection for the paired DayB2_09 evaluation. No training requests."""
import http.client
import json
import csv
from pathlib import Path
from base import ROOT, BASE_EXPECTED, need, verify, base, plan as points
import support as s
import numpy as np
import cv2

CANDIDATE="DayB2_09"
CHECKPOINT=ROOT/"checkpoints/nexarm_arm_c_adapters/dayB2_1342_20261215_163800_404218_v09.pt"
SHA="1adc7227d94ffb4dc97013bc6db0feddc3dfd094a96945c1c3990a9fd74b1ebc"
SOURCE_SHA="1cca09328333c0da8a76cd3ad3fe56a50780bb4a4369f3fd36ab5e4460fd2360"
MANIFEST=ROOT/"outputs/short_corrections_1342_20261215/day_b2/updates/v09/committed.json"
STANDBY=ROOT/"checkpoints/nexarm_arm_c_adapters/diag_bal_B2_prehum_s45_aw15.pt"
STANDBY_SHA="4130444d3bab9b61ff0fe3d771e564ff11b994c6be47adca52b997265ab7a8d8"
EXPECTED_COUNT=9
MODELS=('Base',CANDIDATE)

def verify_chain():
    verify(CHECKPOINT,SHA)
    verify(MANIFEST,SOURCE_SHA)
    m=json.loads(MANIFEST.read_text())
    need(m["model"]==CANDIDATE and m["version"]==EXPECTED_COUNT and m["saved_path"]==str(CHECKPOINT)
         and m["sha256"]==SHA and len(m["episodes"])==len(set(m["episodes"]))==12 and m["windows"]==935,"候选模型来源异常")

def plan():
    src=Path(__file__).with_name("paired_plan.csv")
    verify(src,"5b2c6319520fb693bb448e9307cface2c40b3354838c40f0bfa35695b7dd3e6c")
    reference={r["point"]:r for r in points()}
    rows=[]
    with src.open(encoding="utf-8-sig") as fp:
        for i,entry in enumerate(csv.DictReader(fp)):
            r=reference[entry["点位"]]
            trained=r["point"] in ("P01","P03","P05","P08")
            model=entry["模型"]
            need(int(entry["局次"])==i+1 and int(entry["配对"])==i//2+1 and model in MODELS
                 and float(entry["目标横坐标"])==r["x_px"] and float(entry["目标纵坐标"])==r["y_px"]
                 and (entry["参与短纠正训练"]=="是")==trained, "排程字段不一致")
            rows.append(dict(r,trial=i+1,pair=i//2+1,stage="ood_pairs_DayB2_09",model=model,
                             condition=model,training_point=trained))
    need(len(rows)==20 and len({x["point"] for x in rows[::2]})==10 and
         all(a["point"]==b["point"] and a["model"]!=b["model"] for a,b in zip(rows[::2],rows[1::2])),
         "配对不完整")
    return rows

def initial(h):
    need(base(h) and h['merge_for_inference'] and h['velanc_pool_size']==100 and
         h['update_count'] in (0,11) and h['rescue_dirs_count']==0,
         '需要空闲的 Base 和预期服务状态，请复核。')
    if h['update_count']==11:
        verify(STANDBY,STANDBY_SHA)

def change(payload):
    conn=http.client.HTTPConnection("127.0.0.1",8765,timeout=30)
    try:
        conn.request("POST","/adapter/mode",json.dumps(payload).encode(),{"Content-Type":"application/json"})
        response=conn.getresponse()
        result=json.loads(response.read())
        need(response.status==200 and result['status']=='ok','切换未确认，请复核服务。')
        return result
    finally:
        conn.close()

class Client(s.PolicyHTTPClient):
    expected_count=EXPECTED_COUNT
    expected_enabled=False

    def confirm(self):
        active=self.expected_enabled
        h=self.health()
        expected=dict(BASE_EXPECTED,weight_mode='merged' if active else 'base_only',
                      adapter_enabled=active,adapters_merged=active,merge_for_inference=True,update_count=EXPECTED_COUNT,
                      velanc_pool_size=100,rescue_dirs_count=self.pool)
        bad=[k for k,v in expected.items() if h.get(k)!=v]
        need(not bad,f"模型、更新次数或监控配置改变 {bad}，停止。")
        return h

    def prepare(self):
        verify_chain()
        h=self.health()
        initial(h)
        self.before_count=h['update_count']
        self.pool=h['rescue_dirs_count']
        self.expected_enabled=False
        change(dict(enabled=False,load_path=str(CHECKPOINT),merge_for_inference=True))
        return self.confirm()

    def select(self,model):
        need(model in MODELS,"未知模型")
        h=self.confirm()
        flag=model==CANDIDATE
        if self.expected_enabled!=flag:
            change(dict(enabled=flag,merge_for_inference=True))
            self.expected_enabled=flag
            h=self.confirm()
        return h

    def restore(self):
        h=self.health()
        need(not h['adapting'] and h['update_count']==EXPECTED_COUNT and h['rescue_dirs_count']==self.pool,
             '服务版本有变，无法自动复位，请复核。')
        cfg=dict(enabled=False,merge_for_inference=True)
        if self.before_count==11:
            verify(STANDBY,STANDBY_SHA)
            cfg["load_path"]=str(STANDBY)
        else:
            cfg["reset"]=True
        change(cfg)
        self.expected_enabled=False
        h=self.health()
        initial(h)
        need(h["update_count"]==self.before_count,"待机状态恢复失败")
        print("已核验恢复待机 Base。")
        return h

def probe(client,order):
    """Archived observations only. No robot or camera opened. Outputs are never sent to hardware."""
    archive=ROOT/"outputs/ood_base_only_20261214"
    with (archive/"ood_trials.csv").open(encoding="utf-8-sig") as f:
        starts={row["point"]:Path(row["episode_dir"]) for row in csv.DictReader(f)}
    before=client.confirm()
    records=[]
    for row in order:
        ep=starts[row["point"]]
        need(ep.is_relative_to(archive),"录像路径异常")
        with (ep/"trajectory.jsonl").open() as f:
            a=json.loads(next(f))
        q=np.asarray(a["state"],np.float32)
        imgs=[cv2.cvtColor(cv2.imread(str(ep/"frames"/(k+"_00000.jpg"))),cv2.COLOR_BGR2RGB) for k in ("front","wrist")]
        client.select(row['model'])
        chunk,ms,_,_=client.infer(q,*imgs,s.DEFAULT_PROMPT,use_monitor=False)
        d=float(abs(chunk[0,:5]-q[:5]).max())
        need(np.isfinite(chunk).all() and d<=350,"录像试推理未通过，停止。")
        records.append(dict(trial=row['trial'],point=row['point'],model=row['model'],arm_max_ticks=d,
                            infer_ms=ms,first=chunk[0].tolist()))
        print(row["point"],row["model"],"录像试推理通过",ms,"ms，首步关节最大差",round(d,2))
    after=client.select('Base')
    need(after['infer_count']-before['infer_count']==len(order),"有其他客户端推理，停止")
    return records
