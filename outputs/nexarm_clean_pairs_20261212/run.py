"""Clean paired audit. --check is read-only. No live operation without an interactive confirmation."""
import argparse, csv, datetime, fcntl, hashlib, json, pathlib, subprocess, sys
from pathlib import Path
ROOT = Path.home() / 'GuardAdapt'
HERE = Path(__file__).resolve().parent
BASE = str(ROOT / 'checkpoints/pi05_nexarm_drawer_run1_final')
MODELS = {
 'ep08': (ROOT/'checkpoints/nexarm_arm_c_adapters/shift_v2_pool_ep08.pt',
          '7432f1ef026515f3fa77bc27e6f500e5d02e121bb1380166bd9f04dd3b4872ce', 1),
 'D12': (ROOT/'outputs/nexarm_offline_abcd_20261212/weights/D12.pt',
         '4c4528fc1095b02014e055be8512cb7ed6248f380bd2d2f95ded5c4b473564af', 12),
}
def require(cond, message):
    if not cond:
        raise RuntimeError(message)

def verify(path, checksum):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == checksum, f'文件内容变化，请复核 {path}')

def check_server(h, enabled=None, count=None):
    expected = dict(status='ok', checkpoint=BASE, guardadapt_enabled=True, adapting=False,
                    merge_for_inference=True, action_horizon=20)
    if enabled is not None:
        expected.update(adapter_enabled=enabled, adapters_merged=enabled, weight_mode='merged' if enabled else 'base_only')
    if count is not None:
        expected.update(update_count=count)
    for k, v in expected.items():
        require(h.get(k) == v, f'服务状态不符 {k}={h.get(k)}，预期 {v}。请暂停并核对。')

def plan(model):
    return [dict(trial=2*i-1+j, point=f'D{i:02}', condition=mode)
            for i in range(1,11) for j,mode in enumerate(('Base',model) if i%2 else (model,'Base'))]

def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def score(out, model):
    records = {}
    for file in sorted(out.glob('clean_ep*/meta.json')):
        m = json.loads(file.read_text())
        k = (m['point'], m['condition'])
        require(k not in records, f'重复记录 {k}')
        records[k] = m['outcome'] if m.get('weight_verified') and not m['guardadapt'] and not m['human_steps'] else 'invalid'
    pairs = []
    for i in range(1,11):
        point = f'D{i:02}'
        a,b = [records.get((point, key), 'missing') for key in ('Base', model)]
        valid = all(v in ('success','fail') for v in (a,b))
        change = {(True,True):'both_success',(False,False):'both_fail',(True,False):'loss',(False,True):'gain'}
        pairs.append(dict(point=point, Base=a, adapted=b, model=model,
                          result=change[a=='success',b=='success'] if valid else 'incomplete'))
    write_csv(out/'pairs.csv',pairs)
    valid = [p for p in pairs if p['result']!='incomplete']
    n = len(valid)
    a,b = (sum(p[k]=='success' for p in valid) for k in ('Base','adapted'))
    pts = lambda result: [p['point'] for p in pairs if p['result']==result]
    summary = dict(model=model, completed_pairs=n, base_success=a, adapted_success=b,
                   delta_pp=round((b-a)*100/n,2) if n else None, loss=pts('loss'),
                   gain=pts('gain'), incomplete=pts('incomplete'))
    (out/'paired_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f"\n[配对] 有效 {n}/10 对，Base 成功 {a} 局，{model} 成功 {b} 局，变化 {summary['delta_pp']} 个百分点" if n else '\n[配对] 暂无有效配对')
    print('成功→失败', pts('loss'), '失败→成功', pts('gain'), '未配对', pts('incomplete'))
    print('配对结果', out/'pairs.csv')
    return summary

class Session:
    def __init__(self, model, out):
        self.model, self.out, self.order = model, out, plan(model)
        self.path, self.sha, self.count = MODELS[model]
        self.touched = False
    def prompt(self, i):
        item = self.order[i-1]
        print(f"\n>>> 下一局 {i}/20  黄色方块中心放在 {item['point']}  ({'同点第二次' if i%2==0 else '该点第一次'})，抽屉全闭，方块朝向固定，夹爪空。")
    def select(self, client, i):
        item = self.order[i-1]
        active = item['condition'] == self.model
        check_server(client.health())
        kwargs = {}
        if active:
            verify(self.path, self.sha)
            kwargs['load_path'] = str(self.path)
        self.touched = True
        r = client.set_adapter_mode(enabled=active, merge_for_inference=True, **kwargs)
        require(r.get('status')=='ok','权重切换失败')
        h = client.health()
        check_server(h,active,self.count if active else None)
        self.before = h
        with (self.out/'switches.jsonl').open('a') as f:
            print(json.dumps(dict(**item,health=h,sha256=self.sha if active else None)),file=f)
        print(f"[已核验] {item['point']} | {item['condition']} | {h['weight_mode']}")
        return h
    def metadata(self, i, h):
        item = self.order[i-1]
        active = item['condition']==self.model
        ok = True
        try:
            check_server(h,active,self.before['update_count'])
        except RuntimeError as exc:
            ok = False
            print(exc)
        return dict(**item, weight_verified=ok, weight_mode=h.get('weight_mode'),
                    adapter_sha256=self.sha if active else None, adapter_file=str(self.path) if active else None)
    def record(self, m):
        score(self.out,self.model)
        require(m['weight_verified'] and not m['guardadapt'] and not m['human_steps'],'局末状态异常，停止测试')
    def restore(self, client):
        if not self.touched:
            return
        check_server(client.health())
        kwargs = {}
        if self.model!='ep08':
            path, sha, _ = MODELS['ep08']
            verify(path,sha)
            kwargs['load_path'] = str(path)
        client.set_adapter_mode(enabled=False, merge_for_inference=True, **kwargs)
        check_server(client.health(),False)
        print('已核验服务返回 Base。')


def preflight(client, model):
    check_server(client.health(),False)
    for key in {model,'ep08'}:
        verify(*MODELS[key][:2])
    devs = ['/dev/cam_third','/dev/cam_wrist','/dev/nexarm_follower']
    for d in devs:
        require(Path(d).exists(),f'找不到 {d}')
    check = subprocess.run(['fuser',*devs], capture_output=True,text=True)
    require(check.returncode==1 and not check.stderr.strip(),f'设备占用或检查异常 {check.stderr} {check.stdout}')
    print(f"预检通过 | Base 已启用 | {model} 文件哈希通过 | 设备空闲 | 20 Hz，10 步执行，3 步平滑，600 步上限")
    print(f"D01 至 D10，奇数点 Base → {model}，偶数点 {model} → Base。")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--live',action='store_true')
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--score',type=Path,metavar='SESSION')
    parser.add_argument('--model',choices=MODELS,default='ep08')
    args = parser.parse_args()
    if args.score:
        config = json.loads((args.score/'config.json').read_text())
        score(args.score,config['model'])
        return
    verify(ROOT/'real_robot/rollout_nexarm.py','c4c887e5e2176255b8bb7591b1d28ae3c1db578f1bb070ba77a155c1a5f7c19c')
    verify(HERE/'paired_rollout.py','f2bc1e600b57c36eae897c04463d88b36c9b2fe3cd614c603ec4c4aaecbd42a8')
    import paired_rollout as rollout
    def client():
        return rollout.PolicyHTTPClient(rollout.DEFAULT_SERVER_URL)
    c = client()
    try:
        preflight(c,args.model)
    finally:
        c.close()
    if not args.live:
        print('只读预检完成，未切换权重、未连接机械臂或打开相机。')
        return
    require(sys.stdin.isatty() and sys.stdout.isatty(),'请在真机现场终端操作')
    lock = (HERE/'session.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('注意：确认后连接机械臂，可能立即自动回 Home。首局会另等 n。每局 q 结束后仍可能回位。')
    if input('现场已检查，工作区无人，准备就绪请输入 READY 并回车，其他输入取消 > ').strip()!='READY':
        return
    c = client()
    try:
        preflight(c,args.model)
    finally:
        c.close()
    out = ROOT/'outputs'/('clean_pairs_'+args.model+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False)
    session = Session(args.model,out)
    write_csv(out/'plan.csv',session.order)
    sys.argv = [str(HERE/'paired_rollout.py'),'--live','--num-episodes','20','--fps','20',
                '--execute-steps','10','--chunk-blend-steps','3','--max-steps','600',
                '--save-episode-dir',str(out),'--episode-tag','clean','--log-jsonl',str(out/'last.jsonl')]
    (out/'config.json').write_text(json.dumps(dict(model=args.model,sha256=session.sha,base=BASE,argv=sys.argv),indent=2)+'\n')
    print('会话目录',out)
    try:
        rollout.main(session)
    finally:
        c = client()
        try:
            session.restore(c)
        finally:
            c.close()
            score(out,args.model)
if __name__=='__main__':
    main()
