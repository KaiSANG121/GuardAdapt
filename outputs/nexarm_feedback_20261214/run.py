"""NexArm 12/14 standalone OOD pilot. Default: camera and health check only."""
import argparse, csv, datetime, fcntl, hashlib, json, os, subprocess, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RESULT=ROOT/'outputs/ood_base_only_20261214'
BASE=str(ROOT/'checkpoints/pi05_nexarm_drawer_run1_final')
REF_SHA='429874616c24bddaf21dcd643a052b9f2b8972184a4b1318b9f24f4cc3bc09ae'
BASE_EXPECTED=dict(status='ok',checkpoint=BASE,action_horizon=20,weight_mode='base_only',
                   adapter_enabled=False,adapters_merged=False,adapting=False)

def need(ok,msg):
    if not ok:
        raise SystemExit(msg)

def verify(path,digest):
    need(hashlib.sha256(path.read_bytes()).hexdigest()==digest,'校验失败，请核对 '+str(path))

def plan():
    verify(HERE/'pilot.csv','914946678c65e245bed7e46a8805455cae44788170d88cbcf9c7817e3cc48e0e')
    rows=[]
    with (HERE/'pilot.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['scene']!='Shift_A':
                continue
            rows.append(dict(trial=len(rows)+1,source_trial=int(r['trial']),stage='ood',block=r['block'],
                point=r['point'],x_px=float(r['x_px']),y_px=float(r['y_px']),scene='OOD_1342',
                model='Base',condition='Base',target_offset_mm=None,reference_sha256=REF_SHA))
    need(len(rows)==10 and len({r['point'] for r in rows})==10,'点位数异常')
    return rows

def write_json(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(p)

def write_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def base(h):
    return all(h.get(k)==v for k,v in BASE_EXPECTED.items()) and type(h.get('update_count')) is int

def valid(m):
    return (m.get('weight_verified') is True and m.get('mode')=='LIVE' and
            m.get('guardadapt') is False and m.get('human_steps')==0 and not m.get('had_handoff') and
            m.get('steps_executed',0)>0 and m.get('checkpoint')==BASE and m.get('adapter_enabled') is False and
            (m.get('fps'),m.get('execute_steps'),m.get('chunk_blend_steps'))==(20,10,3))

def history(folder,rows):
    done={}
    rejected=[]
    for p in sorted(folder.glob('*/*/meta.json')):
        m=json.loads(p.read_text())
        t=m['trial']
        need(1<=t<=len(rows) and all(m.get(k)==v for k,v in rows[t-1].items()),f'排程不一致 {p}')
        if not valid(m) or m['outcome'] not in ('success','fail'):
            rejected.append(str(p))
            continue
        need(t not in done,f'第 {t} 局出现重复有效记录，请先复核')
        done[t]=m
    return done,rejected

def remaining(rows,done):
    return [r for r in rows if r['trial'] not in done]

def score(folder,rows,save=False):
    done,rejected=history(folder,rows)
    data=[dict(trial=r['trial'],point=r['point'],outcome=done.get(r['trial'],{}).get('outcome',''),
               episode_dir=done.get(r['trial'],{}).get('episode_dir','')) for r in rows]
    wins=sum(r['outcome']=='success' for r in data)
    result=dict(experiment='OOD_1342',model='Base',success=wins,valid=len(done),excluded=rejected,
                planned=len(rows),rate=wins/len(done) if done else None,paired_clean=False)
    print(f'OOD Base  成功 {wins}  已计分 {len(done)}/10  未计分 {len(rejected)}  以录像复核为准。')
    if save:
        write_json(folder/'ood_summary.json',result)
        write_csv(folder/'ood_trials.csv',data)
    return result

def preflight(rollout):
    client=rollout.PolicyHTTPClient(rollout.DEFAULT_SERVER_URL)
    try:
        h=client.health()
        need(base(h),'服务未处于指定的 Base 状态，请复核。未切换权重。')
    finally:
        client.close()
    devs=[Path('/dev')/n for n in ('cam_third','cam_wrist','nexarm_follower')]
    for d in devs:
        need(d.exists() and os.access(d,os.R_OK|os.W_OK),f'设备缺失或权限异常 {d}')
    need(devs[0].resolve()!=devs[1].resolve(),'双相机映射错误')
    follower=Path('/dev/serial/by-path/pci-0000:00:14.0-usb-0:1:1.0-port0')
    need(follower.exists() and follower.resolve()==devs[2].resolve(),'从臂端口与已核对的 R2 连接不一致')
    check=subprocess.run(['fuser',*devs],capture_output=True,text=True)
    need(check.returncode==1 and not check.stderr.strip(),f'设备忙或占用检查异常 {check.stderr} {check.stdout}')
    print('Base 核验通过，设备空闲。全程冻结，20 Hz，执行 10 步，平滑 3 步，上限 600 步。')
    return h

def photo(stage):
    from cabinet import capture,match
    im=capture()
    votes,patches=match(im)
    print('与 13:42 OOD 工位一致的局部区域',str(votes)+'/3',patches)
    need(votes>=2,'柜体与本轮 OOD 参考不一致或遮挡，请核对工位后重查。未连接机械臂。')
    print('画面仅用于粗查，距离、朝向、抽屉行程及现场条件请现场确认。')
    return im,patches

class Session:
    def __init__(self,out,order,count):
        self.out,self.order,self.count=out,order,count

    def prompt(self,i):
        r=self.order[i-1]
        print(f"\n第 {r['trial']:02}/10 局  {r['scene']}  Base  ▶ {r['point']} ◀  参考像素 ({r['x_px']:.0f}, {r['y_px']:.0f})")
        print('按 P 点位卡摆块。抽屉关好，工作区清空后再开始。顺序错误、未完成含超时按 f，外部中止按 a。')

    def select(self,client,i):
        h=client.health()
        need(base(h) and h['update_count']==self.count,'权重状态有变化，停止本段。')
        with (self.out/'switches.jsonl').open('a') as f:
            print(json.dumps(dict(**self.order[i-1],health=h)),file=f)
        return h

    def check_start(self,i,state,bgr):
        from cabinet import cube,match
        import cv2
        need(1700<=float(state[4])<=2850,'启动时 J5 回读超出原工作范围，请停止排查。')
        row=self.order[i-1]
        observed=cube(bgr,row,plan())
        votes,patches=match(bgr)
        view_ok=votes>=2
        check=dict(**row,cube=observed,view_ok=view_ok,cabinet_patches=patches)
        with (self.out/'starts.jsonl').open('a') as f:
            print(json.dumps(check,ensure_ascii=False),file=f)
        self.observed=observed
        if not observed['ok'] or not view_ok:
            print('请核对目标点',row['point'],'检测结果',observed,'柜体场景一致',view_ok)
            stamp=datetime.datetime.now().strftime('%H%M%S_%f')
            cv2.imwrite(str(self.out/f"check_{row['point']}_{stamp}.jpg"),bgr)
            return False
        print('首帧摆位通过',observed)
        return True

    def metadata(self,i,h):
        return dict(**self.order[i-1],weight_verified=base(h) and h.get('update_count')==self.count,
                    start_cube=self.observed,weight_mode=h.get('weight_mode'),adapters_merged=h.get('adapters_merged'))

    def record(self,m):
        p=Path(m['episode_dir'])
        events=[]
        need((p/'trajectory.jsonl').is_file(),'本局没有轨迹，已停止并保留现场记录。')
        with (p/'trajectory.jsonl').open() as f:
            for line in f:
                row=json.loads(line)
                if row['state'][4]==544:
                    events.append(row['step'])
        write_json(p/'audit.json',dict(j5_544_steps=events,frames_dropped=m.get('frames_dropped'),feedback_recoveries=m.get('feedback_recoveries')))
        if events:
            print('注意，J5 再次回读 544，步号',events,'。本局记录保留，暂停并按现场流程排查。')
            raise SystemExit('已停止后续局。')
        need(valid(m),'本局的 Base 或执行参数核验失败，已保留记录并停止。')
        need(m['outcome'] in ('success','fail'),'本局中止，保留原始记录。排查后重启本段可续跑。')
        if m.get('frames_dropped') or m.get('frame_writer_error'):
            print('帧写入异常，已保留原始成绩，请核对录像。')


def launch_args(out,order):
    return [str(HERE/'paired_rollout.py'),'--live','--num-episodes',str(len(order)),'--fps','20',
            '--execute-steps','10','--chunk-blend-steps','3','--max-steps','600',
            '--save-episode-dir',str(out),'--episode-tag','ood','--log-jsonl',str(out/'last.jsonl')]

def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--plan',action='store_true')
    mode.add_argument('--score',action='store_true')
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--live',action='store_true')
    args=parser.parse_args()
    rows=plan()
    if args.plan:
        print('OOD Base',' → '.join(r['point'] for r in rows))
        return
    if args.score:
        score(RESULT,rows)
        return
    if args.live:
        need(sys.stdin.isatty() and sys.stdout.isatty(),'请使用现场交互终端')
        lock=(ROOT/'outputs/nexarm_clean_pairs_20261212/session.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    done,_=history(RESULT,rows)
    order=remaining(rows,done)
    if not order:
        print('已完成全部 10 局。')
        score(RESULT,rows)
        return
    stage=order[0]['stage']
    print('本段',stage,' → '.join(r['point'] for r in order),'完成后退出。')
    verify(ROOT/'real_robot/rollout_nexarm.py','c4c887e5e2176255b8bb7591b1d28ae3c1db578f1bb070ba77a155c1a5f7c19c')
    verify(HERE/'paired_rollout.py','39979679c2dc894b5ef091b5d434e006cfa736987737d0f59204d405289489ab')
    verify(HERE/'feedback.py','0264b89dd70a7035abcdf52b4fc16bfa91e99a35e1aafd817b7f3a77663759e6')
    verify(ROOT/'third_party/lerobot-nexarm/src/lerobot/motors/nexarm/nexarm.py','ae46974a10ed1df26e9c888fbecd9dc851325ce38c5a9d8761f45d9b917ef4d7')
    verify(ROOT/'third_party/lerobot-nexarm/src/lerobot/robots/nexarm_follower/nexarm_follower.py','baa57b96744ac9222e026455b59e04eda7cb3ca789623d79ef8797ec588bbd8a')
    verify(HERE/'ood_fixed_1342.jpg',REF_SHA)
    import paired_rollout as rollout
    print('从臂反馈检查',rollout.VERSION,'| 原始帧审计已启用，检查失败停止下发。')
    preflight(rollout)
    im,patches=photo(stage)
    if not args.live:
        print('只读预检完成。仅查看服务、设备映射、占用和第三视角，未检查运动或关节回读。')
        return
    print('保持 13:42 OOD 工位。未标定厘米数。请先确认抽屉全行程、夹爪和方块无干涉，尤其 P08、P04、P05。')
    print('确认后会连接从臂，可能立即回 Home。黄块先移出回位区，首局等 n。q 结束本局后仍可能回位。')
    print('只计按顺序开指定抽屉、抓黄块、放入、关好。外部故障才标 a。')
    print('如提示反馈锁存，程序不再发运动或回位指令。扭矩状态未知，请按现场急停流程处理。')
    if input('现场确认工位、夹爪、回读及回位路径正常，工作区无人，可随时急停后输入 READY 回车，其他输入取消 > ').strip()!='READY':
        return
    h=preflight(rollout)
    im,patches=photo(stage)
    out=RESULT/(stage+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    import cv2
    need(cv2.imwrite(str(out/'third_before.jpg'),im),'预检照片写入失败')
    write_csv(out/'plan.csv',order)
    sys.argv=launch_args(out,order)
    write_json(out/'config.json',dict(stage=stage,base=BASE,argv=sys.argv,frame_matches=patches,feedback_version=rollout.VERSION,
           order=order,health=h,rule='open target drawer, grasp, deposit, close in order. Timeout incomplete = fail.'))
    print('会话目录',out)
    try:
        rollout.main(Session(out,order,h['update_count']))
    finally:
        score(RESULT,rows,save=True)

if __name__=='__main__':
    main()
