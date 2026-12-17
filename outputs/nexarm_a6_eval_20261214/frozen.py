"""Model selection for the paired A6 evaluation. Never train, reset weights or change the rescue pool."""
import http.client
import json
import csv
from pathlib import Path
from base import ROOT, BASE_EXPECTED, need, verify, base, plan as points
import support as s
import numpy as np
import cv2

CHECKPOINT=ROOT/"checkpoints/nexarm_arm_c_adapters/diag_ablation_A6_clean5_s50_lr1e4_aw1.pt"
SHA="e952c02b0e7599d1fab38f8b62168b0462124a70eba010efe5d6f243deee58d7"
SOURCE_SHA=SHA
EXPECTED_COUNT=9
MODELS=('Base','A6')

def verify_chain():
    verify(CHECKPOINT,SHA)
    need((ROOT/"outputs/diag_u03_ablation_20261214/results.json").is_file(),"消融记录缺失")

def plan():
    rows=[]
    for r in points():
        i=r['trial']
        first_base=i in {1,3,6,8,10}
        for model in (MODELS if first_base else MODELS[::-1]):
            rows.append(dict(r,trial=len(rows)+1,pair=i,stage="ood_pairs_A6",model=model,condition=model,
                             training_point=r['point'] in ('P03','P08')))
    return rows

def initial(h):
    need(base(h) and h['merge_for_inference'] and h['velanc_pool_size']==100 and
         h['update_count'] in (0,3,EXPECTED_COUNT),
         '需要空闲的 Base 和预期服务状态，请复核。')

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
        self.pool=h['rescue_dirs_count']
        self.expected_enabled=False
        change(dict(enabled=False,load_path=str(CHECKPOINT),merge_for_inference=True))
        return self.confirm()

    def select(self,model):
        need(model in MODELS,"未知模型")
        h=self.confirm()
        flag=model=='A6'
        if self.expected_enabled!=flag:
            change(dict(enabled=flag,merge_for_inference=True))
            self.expected_enabled=flag
            h=self.confirm()
        return h

    def restore(self):
        h=self.health()
        need(not h['adapting'] and h['update_count']==EXPECTED_COUNT and h['rescue_dirs_count']==self.pool,
             '服务版本有变，无法自动复位，请复核。')
        if h["adapter_enabled"] or h["weight_mode"]!="base_only":
            change(dict(enabled=False,merge_for_inference=True))
        self.expected_enabled=False
        h=self.confirm()
        print("已核验恢复 Base 推理，A6 文件保留。")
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
