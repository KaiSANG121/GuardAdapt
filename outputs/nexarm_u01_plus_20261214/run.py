"""NexArm OOD · supervised online D. Default mode performs a read-only preflight."""
import argparse
import datetime
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
import base as b
from base import HERE, ROOT, RESULT, need, write_json, write_csv, verify
import online as o


def judge(e, reason):
    stats = e.stats()
    print(f"策略 {stats['policy_steps']} 步，人工 {stats['human_steps']} 步，交还后 {stats['post_policy_steps']} 步。")
    opening = None
    if stats["human_steps"]:
        print("人工只开屉、已松开把手，没抓黄块？[y] 是  [n] 否")
        opening = e.term.wait_key("yn",e.stop)=="y"
    print("本局按序全部完成 [s]，失败、错序或超时 [f]，外部中止 [a]。")
    result = {"s":"success","f":"fail","a":"abort"}[e.term.wait_key("sfa",e.stop)]
    if result=="success" and reason!="end":
        print("请注意本局结束原因",reason,"不纳入训练。")
    valid = bool(opening and stats["post_policy_steps"] and reason=="end" and result=="success")
    auto = bool(not stats["human_steps"] and reason=="end" and result=="success" and stats["policy_steps"])
    return dict(**stats,opening_only=opening,outcome=result,autonomous_success=auto,single_success=valid,
                end_reason=reason)


def play(out, order, client, robot, leader, term, stop, updates):
    import cv2
    import numpy as np
    import support as s
    import feedback
    from handoff import Episode, check_stop
    session = b.Session(out,order.copy())
    init = s.read_valid_observation(robot)[0]
    check_stop(stop)
    if robot.bus.recoveries:
        print("初始反馈重查，停止本段。")
        return
    if np.max(np.abs(init-s.DEFAULT_HOME_POSE))>80:
        print("距 Home 较远。仅在夹爪空、脱离柜体、回位路径清空后按 [b] 回位。[x] 断开退出，可能释放扭矩。")
        if term.wait_key("bx",stop)!="b":
            return
        s.move_to_home_safely(robot,s.DEFAULT_HOME_POSE,stop,countdown_s=2)
    for i, planned in enumerate(order,1):
        check_stop(stop)
        if robot.bus.recoveries:
            print("前序出现回读重查，停止本段。")
            return
        if len(updates)>=o.GOAL:
            return
        name = f"U{len(updates):02d}" if updates else "Base"
        row = dict(planned,model=name,condition=name)
        session.order[i-1] = row
        print(f"\n第 {row['trial']}/{len(o.POINTS)} 局   {name}   ▶ {row['point']} ◀   黄块中心约 ({row['x_px']:.0f}, {row['y_px']:.0f})")
        print("抽屉关好，黄块按卡摆放，清场。只在把手前确认停滞才按 h，报警只记录。")
        robot.bus.trial = leader.bus.trial = row["trial"]
        robot.bus.phase="initial"
        while True:
            print("按现场规程复位、确认工作区无人及路径安全后 [n] 开始，[x] 结束本段。")
            if term.wait_key("nx",stop)!="n":
                return
            before = client.confirm()
            first = s.read_valid_observation(robot)
            if robot.bus.recoveries:
                print("起点出现回读重查，停止本段。")
                return
            need(np.max(np.abs(first[0]-s.DEFAULT_HOME_POSE))<=80,"起点偏离 Home。")
            if session.check_start(i,first[0],cv2.cvtColor(first[1],cv2.COLOR_RGB2BGR)):
                break
        ep = out/("trial_"+row["point"])
        ep.mkdir()
        with (out/"switches.jsonl").open("a") as f:
            print(json.dumps(dict(**row,health=before)),file=f)
        e = Episode(robot,leader,client,term,stop,ep,row["trial"])
        reason=e.execute(first)
        check_stop(stop)
        print("本局停止推进。仅在夹爪空、已脱离物体、路径清空时按 [b] 回 Home。")
        print("不能回位请按现场停机流程处理。[x] 跳过回位，判分后断开，可能释放扭矩。")
        back = term.wait_key("bx",stop)=="b"
        if back:
            pose = s.move_to_home_safely(robot,s.DEFAULT_HOME_POSE,stop)
            check_stop(stop)
            if np.max(np.abs(pose-s.DEFAULT_HOME_POSE))>80:
                print("回位未达起点要求，本局仅记录，停止本段。")
                back=False
        verdict=judge(e,reason)
        h=client.confirm()
        need(h["infer_count"]-before["infer_count"]==len(e.chunks),"服务推理计数不一致，停止。")
        m=dict(**row,**verdict,mode="LIVE",episode_dir=str(ep),guardadapt=True,weight_verified=True,
               weight_mode=h["weight_mode"],start_cube=session.observed,adapters_merged=h["adapters_merged"],
               feedback_version=feedback.VERSION,feedback_recoveries=robot.bus.recoveries,
               checkpoint=h["checkpoint"],adapter_enabled=h["adapter_enabled"],update_count=h["update_count"],
               adapter_sha256=updates[-1]["sha256"] if updates else None,added_to_rescue_pool=False,
               monitor_only=True,fps=20,execute_steps=10,chunk_blend_steps=3,prompt=s.DEFAULT_PROMPT,
               home_requested=back,episode_index=row["trial"],decision="recorded")
        write_json(ep/"meta.json",m)
        m["decision"],m["quality"]=o.inspect_human(ep,m,e.rows)
        write_json(ep/"meta.json",m)
        if m["decision"]=="eligible":
            if any(m["quality"][k+"_duplicates"] for k in ("front","wrist")):
                print("静止裁切区有重复图像，保留段无重复。请核实交还时已脱离把手、无重抓。")
            print("通过检查，新增可用窗口",m["quality"]["windows"],"。确认本段纠正干净且无误抓、反复重抓或人工代做。")
            print("仅在机械臂已停在 Home 且工作区清空后按 [u] 训练 4 步。[k] 仅存档不训练。")
            if term.wait_key("uk",stop)=="u":
                check_stop(stop)
                print("局间训练中。请勿操作机械臂、切换模型、重启或重复提交。")
                try:
                    o.train(client,ep,m,updates)
                except (Exception,SystemExit) as exc:
                    print("更新未通过核对。保留现场记录，停止本段，不会重试。",exc)
                    return
            else:
                m["decision"]="operator_skip"
                write_json(ep/"meta.json",m)
        if m["decision"]=="review_repeats":
            print("训练保留段出现相邻重复图像，本局先存档复核，不更新。")
        if not m["added_to_rescue_pool"]:
            print("已记录，不更新。",m["decision"],m["quality"])
        o.history(out.parent,report=True)
        if (not back or m["outcome"]=="abort" or not m["steps_executed"] or robot.bus.recoveries
                or m["frames_dropped"] or m["frame_writer_error"] or m["frames_saved"]!=m["steps_executed"]):
            print("停止本段，保留记录。")
            return
        if len(updates)>=o.GOAL:
            return


def live(out, order, client, updates):
    import support as s
    import feedback
    from handoff import hardware, check_stop
    from feedback import near as handoff_near

    stop = {"flag": False}

    def request_stop(signum, frame):
        stop["flag"] = True

    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, request_stop)
    robot, leader = hardware(out)
    try:
        client.confirm()
        check_stop(stop)
        robot.connect(calibrate=False)
        check_stop(stop)
        leader.connect(calibrate=False)
        # With both arms stationary, check the raw response and repeatability before any path.
        for bus in [robot.bus, leader.bus]:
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
        print("主从臂静态回读已通过，尚未开始任务。")
        with s.CbreakTerminal() as term:
            play(out, order, client, robot, leader, term, stop, updates)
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
        try:
            if leader.is_connected:
                leader.disconnect()
            else:
                leader.bus.log.close()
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
        src / "teleoperators/nexarm_leader/nexarm_leader.py",
        "198c352b81748a07c4f48a6886cff31c761c98e266c5e97da409bda066e9405a",
    )
    verify(
        ROOT / "real_robot/lock_cameras.sh",
        "008ee51b1df41adebc800582157c436a5a3176d888e70c3ad7ffeed13add227d",
    )
    verify(ROOT/"real_robot/serve_nexarm_pi05.py","de6c7ac433ce07bfb33da88886bae4c4738f0aab4436899b12e5dbba7c050a72")
    verify(ROOT/"checkpoints/nexarm_guardadapt_cal/velanc_anchor_pool.pt","321a311a42d8a3e04faeba244e63912e91b55c152bc8968445de970c1452fcc5")
    need(os.access(o.ADAPTERS,os.W_OK) and shutil.disk_usage(ROOT).free>2*1024**3,
         "检查点目录不可写或磁盘空间不足。")


def main():
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=ap.add_mutually_exclusive_group()
    for name in ["check","plan","score","live"]:
        modes.add_argument("--"+name,action="store_true")
    args=ap.parse_args()
    print("NexArm · OOD 13:42 · U01 补测，Arm C + VelAnc，每次 4 步，最多新增 2 次更新或补测 3 局。")
    if args.plan:
        print(" → ".join(o.POINTS))
        return
    if args.score:
        o.history(RESULT)
        return
    if args.live:
        need(sys.stdin.isatty() and sys.stdout.isatty(),"请用现场交互终端。")
    lock=(ROOT/"outputs/nexarm_clean_pairs_20261212/session.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    order,updates=o.history(RESULT)
    if not order:
        return
    check_files()
    import support as s
    import feedback
    import handoff

    class OnlineClient(s.PolicyHTTPClient):
        def confirm(self):
            return o.check_health(self.health(),self.expected_count,self.pool_size)

    print("从臂反馈",feedback.VERSION,"监控仅记录，操作员决定接管。")
    h=b.preflight(s)
    need(h["velanc_pool_size"]==100 and h["merge_for_inference"],"锚点或合并配置不符。")
    print("预检时服务计数",h["update_count"],"。含首轮累计已确认更新",len(updates),"次。")
    im,patches=b.photo("online")
    if not args.live:
        print("只读预检通过。没有连接机械臂、切换权重或训练。")
        return
    print(f"READY 后会重建内存缓存，加载已核验的 U{len(updates):02d}。纠正池保留原 P03，排除首轮其余四局。")
    print("将连接两臂，进入桥接并可能启用扭矩。确认设备及现场急停正常，两臂静止、夹爪空。")
    print("从臂工作区无人，抽屉行程和回位路径清空。q 只能结束本局。反馈异常按现场急停流程处理，禁止直接重启。")
    if input("全部确认后输入 READY 回车，其他输入取消 > ").strip()!="READY":
        return
    h=b.preflight(s)
    subprocess.run(["bash",str(s.LOCK_CAMERAS_SH)],check=True)
    im,patches=b.photo("online")
    out=RESULT/("session_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    need(s.cv2.imwrite(str(out/"third_before.jpg"),im),"预检照片写入失败")
    write_csv(out/"plan.csv",order)
    info=dict(order=order,health_before=h,patches=patches,feedback_version=feedback.VERSION,
              policy_steps_per_phase=handoff.POLICY_LIMIT,max_human_steps=handoff.HUMAN_LIMIT,
              monitor_only=True,learning=True,settings=o.CFG,previous_updates=updates.copy(),
              checksums=(HERE/"SHA256SUMS").read_text())
    write_json(out/"config.json",info)
    client=OnlineClient(s.DEFAULT_SERVER_URL)
    try:
        info["health"]=o.activate(client,updates)
        write_json(out/"config.json",info)
        print("补测策略已核验",info["health"]["weight_mode"],"更新次数",client.expected_count)
        need(client.expected_count>=1, "补测不能从 Base 开始")
        probe=o.probe(client,Path(updates[-1]["episode_dir"]))
        write_json(out/"resume_probe.json",probe)
        print("已恢复检查点，录像试推理",probe)
        live(out,order,client,updates)
    finally:
        try:
            write_json(out/"after.json",o.disable(client))
        except (Exception,SystemExit) as exc:
            print("警告，未确认服务已恢复 Base，请勿续跑。",exc)
        finally:
            client.close()
            o.history(RESULT,report=True)


if __name__=="__main__":
    main()
