"""NexArm OOD fixed-policy pairs. Default checks are read-only."""
import argparse,datetime,fcntl,json,shutil,signal,subprocess,sys
from pathlib import Path
import base as b
from base import ROOT,HERE,RESULT,need,verify,write_json,write_csv
import frozen as z
import support as s
import feedback,episode
import numpy as np
import cv2

FAIL={"1":("open",False),"2":("pick",True),"3":("place",True),"4":("close",True),
      "5":("order_not_opened",False),"6":("order_opened",True)}

def judge(term,stop,reason,steps):
    if not steps:
        return "abort","no_actions",None
    if reason=="help_requested":
        print("收到 h，本局已停止，没有接管。[f] 需要帮助 [a] 外部中断")
        key=term.wait_key("fa",stop)
    else:
        print("按顺序开目标抽屉、抓黄块、放入并关好 [s]。失败、错序或超时未完成 [f]。外部原因中止 [a]。")
        key=term.wait_key("sfa",stop)
    if key=="s":return "success","complete",True
    if key=="a":return "abort","external",None
    print("选首个失败阶段。目标抽屉拉开到可放块才算已开。")
    print("[1] 未开到位  [2] 已开，抓取失败  [3] 放入失败  [4] 关屉失败  [5] 错序且未开  [6] 错序但已开")
    stage,opened=FAIL[term.wait_key("123456",stop)]
    return "fail",stage,opened

def history(folder, save=False):
    order=z.plan()
    done=[]; excluded=[]; attempts=[]
    for ep in sorted(folder.glob("session_*/trial_*")):
        mp=ep/"meta.json"
        if not mp.exists():
            excluded.append(dict(path=str(ep),reason="incomplete"))
            continue
        m=json.loads(mp.read_text())
        need(len(done)<len(order) and all(m[k]==v for k,v in order[len(done)].items())
             and m["episode_dir"]==str(ep),"配对记录顺序异常，先复核。")
        enabled=m["model"]==z.CANDIDATE
        need(m["weight_verified"] and m["mode"]=="LIVE" and m["checkpoint"]==b.BASE
             and m["update_count"]==z.EXPECTED_COUNT and m["adapter_enabled"]==enabled and m["adapters_merged"]==enabled
             and m["weight_mode"]==("merged" if enabled else "base_only")
             and m["candidate_sha256"]==z.SHA and m["adapter_sha256"]==(z.SHA if enabled else None)
             and m["monitor_only"] and not m["learning"] and not m["human_steps"] and not m["had_handoff"]
             and (m["fps"],m["execute_steps"],m["chunk_blend_steps"],m["limit"])==(20,10,3,600)
             and m["start_cube"]["ok"] and m["outcome"] in ("success","fail","abort"),"评估配置或权重不符")
        attempts.append(m)
        if m["outcome"]=="abort":
            excluded.append(dict(path=str(ep),reason=m["stage_result"]))
            continue
        need(0<m["steps_executed"]<=600 and m["steps_executed"]==m["policy_steps"] and
             ((m["outcome"]=="success" and m["opened"] and m["stage_result"]=="complete" and m["end_reason"]!="help_requested")
              or (m["outcome"]=="fail" and (m["stage_result"],m["opened"]) in FAIL.values())),
             "判分或轨迹异常")
        done.append(m)
    valid=2*(len(done)//2)
    def metrics(a):
        return dict(n=len(a),opened=sum(m["opened"] for m in a),success=sum(m["outcome"]=="success" for m in a))
    def counts(a):
        return {model:metrics([m for m in a if m["model"]==model]) for model in z.MODELS}
    paired=done[:valid]
    groups={key:counts([m for m in paired if m["training_point"]==x]) for key,x in (("used",True),("other",False))}
    totals=counts(paired)
    pairs=[]
    for i in range(0,valid,2):
        group={m["model"]:m for m in paired[i:i+2]}
        item=dict(pair=paired[i]["pair"],point=paired[i]["point"],training_point=paired[i]["training_point"])
        for model,m in group.items():
            for k in ["opened","outcome","stage_result","episode_dir"]:
                item[model+"_"+k]=m[k]
        pairs.append(item)
    summary=dict(complete_pairs=len(pairs),scored=len(done),planned=20,excluded=excluded,paired=totals,by_point_group=groups,
                 all_scored=counts(done),remaining=order[len(done):],candidate_sha256=z.SHA,exploratory=True,candidate=z.CANDIDATE)
    if folder.exists() and save:
        write_json(folder/"summary.json",summary)
        fields="trial pair point training_point model opened outcome stage_result end_reason steps_executed first_alarm bounds_clips rate_clips feedback_recoveries frames_dropped frame_writer_error home_reached episode_dir".split()
        if attempts:write_csv(folder/"trials.csv",[{k:m[k] for k in fields} for m in attempts])
        if pairs:write_csv(folder/"pairs.csv",pairs)
    print(f"已判分 {len(done)}/20，完整配对 {len(pairs)}/10，中止或未完成 {len(excluded)}。")
    for name,m in totals.items():
        print(name,"完整配对内 自主开屉",m["opened"],"全程成功",m["success"],"局数",m["n"])
    if len(done)<len(order):
        r=order[len(done)]
        print(f"下一局 {r['trial']:02}/20 · {r['point']} · {r['model']}")
    else:print("配对已完成，请复核录像。")
    return order[len(done):]

def last_feedback_stop(folder):
    """Show why the last connected run ended, even when a trial lacks meta.json."""
    for path in sorted(folder.glob("session_*/feedback.jsonl"),reverse=True):
        rows=path.read_text().splitlines()
        if not rows:
            continue
        try:
            last=json.loads(rows[-1])
        except ValueError:
            return "上段反馈日志不完整，先按现场规程排查。"
        if last.get("event")=="stop":
            return (f"上段第 {last.get('trial')} 局第 {last.get('step')} 步反馈停机，"
                    f"{last.get('reason')}。当时未自动回位。"
                    "若从臂仍在柜前，会遮挡柜体。故障未排除前勿靠近或重启。")
        break
    return None


def play(out, order, client, robot, term, stop, *, start_requested):
    session=b.Session(out,order)
    init=s.read_valid_observation(robot)[0]
    episode.check_stop(stop)
    if robot.bus.recoveries:
        print("初始回读重查，停止。")
        return
    if np.max(np.abs(init-s.DEFAULT_HOME_POSE))>80:
        start_requested=False
        print("距 Home 较远。仅在夹爪空、脱离物体且路径清空后 [b] 回位。[x] 退出，可能释放扭矩。")
        if term.wait_key("bx",stop)!="b":return
        s.move_to_home_safely(robot,s.DEFAULT_HOME_POSE,stop,countdown_s=2)
    for i,row in enumerate(order,1):
        episode.check_stop(stop)
        if robot.bus.recoveries:
            print("回读重查，停止。")
            return
        client.select(row["model"])
        print(f"\n第 {row['trial']:02}/20 局 · 第 {row['pair']}/10 对 · {row['point']} · {row['model']} · 黄块中心 ({row['x_px']:.0f},{row['y_px']:.0f})")
        print("每对两局都从同点、抽屉全闭开始。保持工位不变，不接管，不更新。")
        robot.bus.trial=row["trial"]
        robot.bus.phase="initial"
        while True:
            if not start_requested:
                print("按现场规程复位，确认夹爪空、路径安全且工作区无人 [n] 开局，[x] 结束本段。")
                if term.wait_key("nx",stop)!="n":return
            # Consume the request before checking. A rejection or a later
            # trial must always wait for another deliberate keypress.
            start_requested=False
            before=client.confirm()
            first=s.read_valid_observation(robot)
            if robot.bus.recoveries:
                print("起点回读重查，停止。")
                return
            need(np.max(np.abs(first[0]-s.DEFAULT_HOME_POSE))<=80,"起点偏离 Home。")
            if session.check_start(i,first[0],cv2.cvtColor(first[1],cv2.COLOR_RGB2BGR)):break
        ep=out/f"trial_{row['trial']:02}_{row['point']}_{row['model']}"
        ep.mkdir()
        with (out/"switches.jsonl").open("a") as f:
            print(json.dumps(dict(**row,health=before)),file=f)
        e=episode.Episode(robot,client,term,stop,ep,row['trial'])
        reason=e.execute(first)
        episode.check_stop(stop)
        print("本局已停止推进。仅当夹爪空、脱离物体、路径清空时 [b] 回 Home。")
        print("不能回位先按现场停机规程处理。[x] 不回位，判分后断开，可能释放扭矩。")
        back=term.wait_key("bx",stop)=="b"
        reached=False
        if back:
            pose=s.move_to_home_safely(robot,s.DEFAULT_HOME_POSE,stop)
            episode.check_stop(stop)
            reached=bool(np.max(np.abs(pose-s.DEFAULT_HOME_POSE))<=80)
            if not reached:print("未核实回到 Home，判分后停止。")
        result,stage,opened=judge(term,stop,reason,len(e.rows))
        h=client.confirm()
        need(h["infer_count"]-before["infer_count"]==len(e.chunks),"推理计数不符，停止。")
        m=dict(**row,**e.stats(),mode="LIVE",episode_dir=str(ep),weight_verified=True,weight_mode=h["weight_mode"],
               checkpoint=h["checkpoint"],adapter_enabled=h["adapter_enabled"],adapters_merged=h["adapters_merged"],
               update_count=h["update_count"],adapter_sha256=z.SHA if h["adapter_enabled"] else None,candidate_sha256=z.SHA,
               feedback_version=feedback.VERSION,feedback_recoveries=robot.bus.recoveries,start_cube=session.observed,camera_view=session.view,
               guardadapt=True,monitor_only=True,learning=False,fps=20,execute_steps=10,chunk_blend_steps=3,
               limit=episode.POLICY_LIMIT,prompt=s.DEFAULT_PROMPT,home_requested=back,home_reached=reached,
               outcome=result,stage_result=stage,opened=opened,end_reason=reason)
        write_json(ep/"meta.json",m)
        history(out.parent,True)
        if not reached or result=="abort" or robot.bus.recoveries or m["frames_dropped"] or m["frame_writer_error"] or m["frames_saved"]!=m["steps_executed"]:
            print("保留本局，停止本段。")
            return

def live(out, order, client):
    import support as s
    import feedback
    from episode import hardware, check_stop
    from feedback import near as handoff_near

    stop = {"flag": False}

    def request_stop(signum, frame):
        stop["flag"] = True

    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, request_stop)
    row=order[0]
    print(f"待开局 {row['trial']:02}/20 · {row['point']} · {row['model']}。尚未连接从臂。")
    print("确认故障已排除、急停可用、夹爪空且已脱离物体、路径清空、工作区无人。")
    print("[n] 连接从臂并请求开局，可能启用扭矩。复核通过后倒计时 2 秒执行。[x] 退出。")
    with s.CbreakTerminal() as term:
        if term.wait_key("nx",stop)!="n":return
    check_stop(stop)
    robot = hardware(out)
    try:
        client.confirm()
        check_stop(stop)
        robot.connect(calibrate=False)
        check_stop(stop)
        for bus in [robot.bus]:
            bus.phase = "stationary"
            before = bus.recoveries
            for _ in range(10):
                check_stop(stop)
                q = bus.read_positions(confirm=True)
                if _ == 0:
                    reference = q
                elif not handoff_near(q, reference, 30, 60):
                    bus.fault("静态检查时关节变化过大")
                s.time.sleep(0.03)
            if bus.recoveries != before:
                bus.fault("静态检查出现异常")
            if bus.recoveries:
                bus.fault("连接阶段出现过反馈异常")
        print("从臂静态回读已通过，尚未开始任务。")
        with s.CbreakTerminal() as term:
            play(out, order, client, robot, term, stop, start_requested=True)
    except feedback.FeedbackFault as exc:
        robot.bus.tripped = True
        raise SystemExit(f"反馈异常，停止本段，不自动回位，扭矩状态未知。按现场急停流程处理。{exc}")
    except KeyboardInterrupt:
        robot.bus.tripped = True
        print("收到退出请求，停止下发，不自动回位。扭矩可能保留，请按现场急停流程处理。")
    except BaseException:
        robot.bus.tripped = True
        print("异常退出，停止下发，不自动回位。扭矩可能保留，请按现场急停流程处理。")
        raise
    finally:
        if robot.bus.is_connected:
            robot.disconnect()
        else:
            robot.bus.log.close()


def check_files():
    verify(HERE / "ood_fixed_1342.jpg", b.REF_SHA)
    src = ROOT / "third_party/lerobot-nexarm/src/lerobot"
    verify(
        src / "motors/nexarm/nexarm.py", "ae46974a10ed1df26e9c888fbecd9dc851325ce38c5a9d8761f45d9b917ef4d7"
    )
    verify(
        src / "robots/nexarm_follower/nexarm_follower.py",
        "baa57b96744ac9222e026455b59e04eda7cb3ca789623d79ef8797ec588bbd8a",
    )
    verify(
        ROOT / "real_robot/lock_cameras.sh",
        "008ee51b1df41adebc800582157c436a5a3176d888e70c3ad7ffeed13add227d",
    )
    verify(ROOT/"real_robot/serve_nexarm_pi05.py","de6c7ac433ce07bfb33da88886bae4c4738f0aab4436899b12e5dbba7c050a72")
    verify(ROOT/"checkpoints/nexarm_guardadapt_cal/velanc_anchor_pool.pt","321a311a42d8a3e04faeba244e63912e91b55c152bc8968445de970c1452fcc5")
    need(shutil.disk_usage(ROOT).free>2*1024**3,
         "磁盘空间不足。")


def main():
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    g=ap.add_mutually_exclusive_group()
    for name in ["plan","score","check","live"]:
        g.add_argument("--"+name,action="store_true")
    args=ap.parse_args()
    print("NexArm · 13:42 OOD · Base / ShortB2_04 冻结配对 · 只用从臂 · 不接管、不更新")
    order=z.plan()
    if args.plan:
        for r in order:print(f"{r['trial']:02}  {r['point']}  {r['model']}")
        return
    if args.score:
        history(RESULT)
        return
    if args.live:need(sys.stdin.isatty() and sys.stdout.isatty(),"请使用现场交互终端。")
    lock=(ROOT/"outputs/nexarm_clean_pairs_20261212/session.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    todo=history(RESULT)
    if not todo:return
    previous=last_feedback_stop(RESULT)
    if previous:print(previous)
    check_files()
    z.verify_chain()
    print("已核验候选模型",z.CANDIDATE,"· 11 条纠正 · SHA256",z.SHA[:12])
    print("从臂反馈",feedback.VERSION,"每局 600 步，max_stall 只记录。h 表示需要帮助，结束本局，不接管。")
    h=b.preflight(s)
    z.initial(h)
    im,view=b.photo("pairs")
    from cabinet import cube
    r=todo[0]
    placement=cube(im,r,b.plan(),view=view)
    print(f"下一局 {r['point']} 参考中心 ({r['x_px']:.0f},{r['y_px']:.0f})，当前检测",placement)
    if not placement['ok']:
        print("黄块尚未就位。按现场规程安全复位，按 n 时程序会重新检查，偏差超过 10 px 或点位不匹配不开局。")
    if not args.live:
        print("设备和柜体只读预检通过。黄块按上方结果另核对。未连接机械臂、未检查运动或实际关节，未切换模型。")
        return
    print("正在核验相机、模型和录像。按 n 前不连接从臂。q 仅结束本局。异常按现场急停规程处理。")
    h=b.preflight(s)
    z.initial(h)
    subprocess.run(["bash",str(s.LOCK_CAMERAS_SH)],check=True)
    im,view=b.photo("pairs")
    out=RESULT/("session_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    need(cv2.imwrite(str(out/"third_before.jpg"),im),"预检图片保存失败")
    write_csv(out/"plan.csv",todo)
    write_json(out/"config.json",dict(order=todo,health_before=h,patches=view["patches"],camera_view=view,feedback_version=feedback.VERSION,
               monitor_only=True,learning=False,handoff=False,policy_limit=episode.POLICY_LIMIT,sha256=z.SHA,
               source_sha256=z.SOURCE_SHA,checksums=(HERE/"SHA256SUMS").read_text()))
    client=z.Client(s.DEFAULT_SERVER_URL)
    try:
        write_json(out/"prepared.json",client.prepare())
        probes=z.probe(client,[dict(todo[0],model=m) for m in z.MODELS])
        write_json(out/"probe.json",probes)
        print("已核验 Base 和 ShortB2_04。全程冻结，h 只结束本局。")
        live(out,todo,client)
    finally:
        try:
            if hasattr(client,"pool"):write_json(out/"after.json",client.restore())
        except (Exception,SystemExit) as exc:
            print("未确认恢复 Base，停止续跑并保留日志。",exc)
            raise
        finally:
            client.close()
            history(RESULT,True)

if __name__=="__main__":
    main()
