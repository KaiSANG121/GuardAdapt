"""Operator-initiated corrections. Add --online for supervised B2 updates between trials."""

import argparse
import datetime
import fcntl
import json
import shutil
import signal
import subprocess
import sys
from contextlib import nullcontext

from pathlib import Path
import quality
import base as b
from stall import FAST
from base import HERE, ROOT, RESULT, need, verify, write_csv, write_json

SEEN_POINTS = ("P08", "P03", "P05", "P01")
ROUNDS = 3


def plan():
    by_point = {r["point"]: r for r in b.plan()}
    order = []
    for rep in range(1, ROUNDS + 1):
        for p in SEEN_POINTS:
            order.append(
                dict(
                    by_point[p],
                    trial=len(order) + 1,
                    round=rep,
                    rep=rep,
                    stage="short_correction", model="Base",
                    block=f"round_{rep}",
                    base_trial=by_point[p]["trial"],
                )
            )
    return order


def load_record(ep):
    """A review can credit a retry at the same point. Never rewrite the recorded round."""
    path = ep / "meta.json"
    m = json.loads(path.read_text())
    dst = ep / "correction"
    review_path = dst / "review.json"
    if review_path.exists():
        review = json.loads(review_path.read_text())
        verify(path, review["meta_sha256"])
        verify(ep / "rollout.jsonl", review["rollout_sha256"])
        need(not m["accepted"] and m["clean_confirmed"] is None and review["confirmed"] is True
             and review["episode_dir"] == str(ep), f"复核记录与原始判分不符 {path}")
        m.update(accepted=True, clean_confirmed=True, quality=review["quality"],
                 credited_trial=review["credited_trial"], confirmation_source="review",
                 correction_dir=str(dst), correction_sha256=review["correction_sha256"])
    return m


def score(folder, save=False, details=False):
    planned = plan()
    accepted = {}
    records, incomplete = [], []
    chain = None
    for ep in sorted(folder.glob("session_*/trial_*")):
        path = ep / "meta.json"
        if not path.exists():
            incomplete.append(str(ep))
            continue
        m = load_record(ep)
        i = m["trial"]
        online = bool(m.get("online"))
        if online:
            import interepisode as adaptive
            if chain is None:
                chain = adaptive.history()
            version = m["update_count"]
            if m.get("confirmation_source")=="review":
                trained = next((v for v in chain if str(ep) in v["episodes"]), None)
                if trained:
                    m.update(added_to_rescue_pool=True,update_decision=trained["model"])
            need(0 < version <= len(chain) and m["model"]==chain[version-1]["model"]
                 and m["adapter_sha256"]==chain[version-1]["sha256"] and m["weight_verified"]
                 and m["weight_mode"]=="merged" and m["adapters_merged"] and m["adapter_enabled"],
                 f"训练模型记录不符 {path}")
        need(1 <= i <= len(planned) and m["episode_dir"] == str(ep) and
             all(m[k] == v for k,v in planned[i-1].items() if not (online and k=="model")), f"排程字段不符 {path}")
        records.append(m)
        if not m["accepted"]:
            continue
        i = m.get("credited_trial", i)
        need(1 <= i <= len(planned) and planned[i-1]["point"] == m["point"], f"复核点位不符 {path}")
        dst = ep / "correction"
        need(i not in accepted and m["clean_confirmed"] and m["weight_verified"]
             and not m["quality"]["flags"] and m["outcome"] in ("success","fail")
             and m["correction_dir"] == str(dst) and m["learning"]==online and m["adapter_enabled"]==online,
             f"重复或无效的采纳记录 {path}")
        verify(dst/"trajectory.jsonl", m["correction_sha256"])
        short = json.loads((dst/"meta.json").read_text())
        need(short["trajectory_sha256"] == m["correction_sha256"] and
             short["source_episode"] == str(ep) and short["point"] == m["point"] and
             short.get("credited_trial", short["trial"]) == i and short["windows"] == m["quality"]["windows"] and
             short.get("quality", m["quality"]) == m["quality"] and
             short["human_steps"] == m["human_steps"] and
             len(list((dst/"frames").glob("*.jpg"))) == 2*m["human_steps"], "短纠正文件缺失")
        accepted[i] = m

    remaining = [r for r in planned if r["trial"] not in accepted]
    chosen = [accepted[i] for i in sorted(accepted)]
    per_point = {p: sum(m["point"] == p for m in chosen) for p in SEEN_POINTS}
    wins = [m["correction_dir"] for m in chosen if m["outcome"] == "success"]
    fails = [m["correction_dir"] for m in chosen if m["outcome"] == "fail"]
    print(f"已采纳短纠正 {len(chosen)}/{len(planned)}，其中整局成功 {len(wins)}，未完成 {len(fails)}。", per_point)
    print("只留档", len(records)-len(chosen), "条，未判分", len(incomplete), "条。")
    windows = sum(m["quality"]["windows"] for m in chosen)
    print(f"有效候选窗口 {windows} 个，复核采纳 {sum(m.get('confirmation_source') == 'review' for m in chosen)} 条。")
    if details:
        for m in records:
            q = m["quality"]
            if m["accepted"]:
                decision = "复核采纳" if m.get("confirmation_source") == "review" else "现场采纳"
                reason = f'{q["windows"]} 个窗口 ' + " / ".join(q.get("warnings", []))
            else:
                decision = "只留档"
                reason = " / ".join(q["flags"]) or ("外部中止" if m["outcome"] == "abort" else "现场未确认采纳")
            print(Path(m["episode_dir"]).name, decision, reason)
    if remaining:
        nxt = remaining[0]
        print(f"待采列表首项 {nxt['point']} 第 {nxt['rep']} 次。现场以当前轮终端提示为准。")
    if save:
        write_json(folder / "summary.json", dict(
            accepted=len(chosen), planned=len(planned), per_point=per_point, incomplete=incomplete,
            archived=len(records)-len(chosen), pending=remaining, accepted_dirs=[m["correction_dir"] for m in chosen],
            success_dirs=wins, post_fail_dirs=fails, learning=bool(chain), review_before_training=True,
            latest_model=chain[-1]["model"] if chain else None,
            windows=windows, loader=dict(include_policy_tail=False, trim_still=True, stride=2, min_chunk_len=5),
            credited_trials={i:m["episode_dir"] for i,m in accepted.items()}))
        if records:
            fields = ("trial round point rep pre_alarm_step human_first human_last human_steps human_seconds "
                      "post_first post_policy_steps end_reason outcome clean_confirmed accepted "
                      "frames_dropped feedback_recoveries episode_dir correction_dir").split()
            write_csv(folder / "trials.csv", [dict({k:m[k] for k in fields},
                      model=m["model"], online=m.get("online",False), update_decision=m.get("update_decision"),
                      request_source=m.get("request_source"), intervention=m.get("intervention"),
                      total_human_steps=m.get("total_human_steps",m["human_steps"]),
                      credited_trial=m.get("credited_trial",m["trial"]) if m["accepted"] else None,
                      confirmation_source=m.get("confirmation_source","terminal" if m["clean_confirmed"] is not None else None),
                      pre_alarm_source=m.get("pre_alarm_source","max_stall" if m["pre_alarm_step"] is not None else None),
                      pre_alarm_s=m.get("pre_alarm_s"), warnings=" / ".join(m["quality"].get("warnings", [])),
                      flags=" / ".join(m["quality"]["flags"]), windows=m["quality"]["windows"]) for m in records])
    return remaining


def unique_trial_dir(out, row):
    stamp = datetime.datetime.now().strftime("%H%M%S")
    base_name = f"trial_{row['trial']:02d}_{row['point']}_r{row['rep']}_{stamp}"
    cand = out / base_name
    n = 2
    while cand.exists():
        cand = out / f"{base_name}_{n}"
        n += 1
    cand.mkdir(parents=True, exist_ok=False)
    return cand


def play(out, order, client, robot, leader, term, stop, trainer=None, *, start_requested=False):
    import cv2
    import numpy as np
    import feedback
    import support as s
    from handoff import Episode, check_stop

    total = len(plan())
    base_done = total - len(order)
    accepted_now = 0
    session = b.Session(out, b.plan())
    init = s.read_valid_observation(robot)[0]
    check_stop(stop)
    if robot.bus.recoveries:
        print("起点回读重查，先复核。")
        return
    if np.max(np.abs(init - s.DEFAULT_HOME_POSE)) > 80:
        print("距 Home 较远。仅在夹爪空、已脱离物体、路径清空后按 [b] 回位。[x] 退出，可能释放扭矩。")
        if term.wait_key("bx", stop) != "b":
            return
        s.move_to_home_safely(robot, s.DEFAULT_HOME_POSE, stop, countdown_s=2)

    idx = 0
    while idx < len(order):
        row = order[idx]
        check_stop(stop)
        if robot.bus.recoveries or leader.bus.recoveries:
            print("回读重查，先复核。")
            return
        session.prompt(row, base_done + accepted_now, total)
        if trainer:
            print("本局模型",trainer.current["model"],"· 局末可选择更新。")
        robot.bus.trial = leader.bus.trial = row["trial"]
        robot.bus.phase = "initial"
        if not start_requested:
            print("复位并清场后 [n] 启动策略，[d] 暂跳过这条，[x] 退出。")
            key = term.wait_key("ndx", stop)
            if key == "x":
                return
            if key == "d":
                idx += 1
                continue
        start_requested = False
        before = client.confirm()
        first = s.read_valid_observation(robot)
        if robot.bus.recoveries:
            print("起点回读重查，停止本段。")
            return
        need(np.max(np.abs(first[0]-s.DEFAULT_HOME_POSE)) <= 80, "起点偏离 Home。")
        if not session.check_start(row, first[0], cv2.cvtColor(first[1], cv2.COLOR_RGB2BGR)):
            continue

        path = unique_trial_dir(out, row)
        e = Episode(robot, leader, client, term, stop, path, row["trial"])
        reason = e.execute(first)
        check_stop(stop)
        print("本局停止推进。仅在空爪、已脱离物体、路径清空时按 [b] 回 Home。")
        print("不能回位先按现场停机规程处理。[x] 跳过回位，判分后退出，可能释放扭矩。")
        back = term.wait_key("bx", stop) == "b"
        reached = False
        if back:
            pose = s.move_to_home_safely(robot, s.DEFAULT_HOME_POSE, stop)
            check_stop(stop)
            reached = bool(np.max(np.abs(pose-s.DEFAULT_HOME_POSE)) <= 80)
            if not reached:
                print("未核实回到 Home，判分后停止。")
        h = client.confirm()
        need(h["infer_count"] - before["infer_count"] == len(e.chunks), "推理计数变化，保留记录并停止。")
        m = dict(**session.metadata(row, h), **e.stats(), mode="LIVE", episode_dir=str(path),
                 guardadapt=True, pure_teleop=False, learning=False, added_to_rescue_pool=False,
                 feedback_version=feedback.VERSION, feedback_recoveries=robot.bus.recoveries + leader.bus.recoveries,
                 checkpoint=h["checkpoint"], adapter_enabled=h["adapter_enabled"], update_count=h["update_count"],
                 fps=20, execute_steps=10, chunk_blend_steps=3, prompt=s.DEFAULT_PROMPT,
                 home_requested=back, home_reached=reached, end_reason=reason)
        if trainer:
            v = trainer.current
            m.update(online=True, learning=True, model=v["model"], adapter_sha256=v["sha256"],
                     weight_verified=True, update_decision="not_eligible")
        q, approved = judge(path, m, e.rows, term, stop, trainer.current["sha256"] if trainer else None)
        print("再判整局。按序全部完成 [s]，未完成或错序 [f]，外部中止并退出 [a]。")
        result = {"s":"success", "f":"fail", "a":"abort"}[term.wait_key("sfa", stop)]
        accepted = bool(approved and result != "abort" and not q["flags"])
        m.update(quality=q, clean_confirmed=approved, outcome=result, accepted=accepted,
                 correction_dir=None, correction_sha256=None)
        if accepted:
            m["correction_dir"], m["correction_sha256"] = quality.export(path, m, e.rows)
        write_json(path / "meta.json", m)
        print("已采纳短纠正" if accepted else "原始记录已保存，未采纳", path)
        score(out.parent, True)
        if not reached or result == "abort" or m["feedback_recoveries"] or m["frames_dropped"] or m["frame_writer_error"] or m["frames_saved"] != m["frames_expected"]:
            print("停止本段，保留记录。")
            return
        if accepted:
            if trainer:
                check_stop(stop)
                update_between(trainer, path, m, term, stop)
                score(out.parent, True)
            idx += 1
            accepted_now += 1
        else:
            print("下次 [n] 重录当前条目。[d] 本次先跳过，之后可补采。")


def judge(path, m, rows, term, stop, adapter_sha):
    parts = m["interventions"]
    if len(parts)>1:
        print(f"本局有 {len(parts)} 次接管，按时间顺序选一段有效纠正。其余保留原始记录，训练不拼接。")
    m["segment_reviews"] = []
    approved = None
    for i,part in enumerate(parts or [{}],1):
        m.update(part)
        q = quality.inspect(path, m, rows, adapter_sha=adapter_sha)
        if part:
            print(f"第 {i} 段，共 {m['human_steps']} 步，{m['human_seconds']:.2f} 秒。")
        if q["warnings"]:
            print("质量提示", " / ".join(q["warnings"]))
        result = None
        if q["flags"]:
            print("这段仅留档。", " / ".join(q["flags"]))
        else:
            print(f"保留第 {q['kept_first']} 至 {q['kept_last']} 步内的有效动作，共 {q['kept']} 步，{q['windows']} 个窗口。")
            skip = "看下一段" if i<len(parts) else "只留档"
            print(f"只判断保留部分。纠正已完成、动作有效？[y] 采纳这段 [n] {skip}")
            result = approved = term.wait_key("yn", stop) == "y"
        m["segment_reviews"].append(dict(intervention=part.get("intervention"),quality=q,confirmed=result))
        if approved:
            break
    return q,approved


def update_between(trainer, path, m, term, stop):
    from b2pool import source, usable
    from handoff import check_stop
    need(m["accepted"] and m["home_reached"] and m["online"] and m["clean_confirmed"]
         and m["outcome"] in ("success","fail") and not m["quality"]["flags"]
         and not m["feedback_recoveries"] and m["adapter_sha256"]==trainer.current["sha256"],
         "局间更新前检查未通过")
    _, rows = source(path)
    if not usable(rows):
        print("短纠正已采纳。没有适合 B2 的闭合后连续窗口，本局不更新。")
        return
    print("仅在已回 Home、工作区清空并确认是有效开屉纠正后按 [u] 继续微调 10 步。")
    print("[k] 采纳但不加入训练池。若后续任务失败，仅在人工开屉确实有效时选择 u。")
    check_stop(stop)
    if term.wait_key("uk",stop)=="k":
        m.update(update_decision="operator_skip")
    else:
        check_stop(stop)
        print("局间训练中，请勿操作机械臂或重复提交。")
        m.update(update_decision="pending")
        write_json(path/"meta.json",m)
        v=trainer.train(trainer.current["episodes"]+[str(path)])
        m.update(update_decision=v["model"],added_to_rescue_pool=True)
    write_json(path/"meta.json",m)


def live(out, order, count, chain=None):
    import support as s
    import interepisode as adaptive

    class Client(s.PolicyHTTPClient):
        trainer = None

        def confirm(self):
            if self.trainer:
                return self.trainer.confirm()
            h = self.health()
            need(b.base(h) and h["update_count"]==count, "Base、监控或更新次数发生改变，停止。")
            return h

    client = Client(s.DEFAULT_SERVER_URL)
    client.expected_count = count
    try:
        client.confirm()
        with adaptive.session(client,chain) if chain else nullcontext() as trainer:
            client.trainer = trainer
            connected(out,order,client,trainer)
    finally:
        client.close()


def connected(out, order, client, trainer):
    import feedback
    import support as s
    from feedback import near as teleop_near
    from handoff import check_stop, hardware

    stop = {"flag": False}

    def request_stop(signum, frame):
        stop["flag"] = True

    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, request_stop)

    nxt = order[0]
    model_tag = trainer.current["model"] if trainer else "Base"
    print(f"待采第 {nxt['trial']:02d}/12 条 · {nxt['point']} · {model_tag}。尚未连接主从臂。")
    print("确认急停可用、两臂静止空爪、路径清空、工作区无人。[n] 连接主从臂并开始，[x] 退出。")
    with s.CbreakTerminal() as term:
        if term.wait_key("nx", stop) != "n":
            return
    check_stop(stop)
    robot, leader = hardware(out)
    try:
        client.confirm()
        check_stop(stop)
        robot.connect(calibrate=False)
        check_stop(stop)
        leader.connect(calibrate=False)
        for bus in [robot.bus, leader.bus]:
            bus.phase = "stationary"
            before = bus.recoveries
            for step_i in range(10):
                check_stop(stop)
                q = bus.read_positions(confirm=True)
                if step_i == 0:
                    reference = q
                elif not teleop_near(q, reference, 30, 60):
                    bus.fault("静态检查时关节变化过大")
                s.time.sleep(0.03)
            if bus.recoveries != before:
                bus.fault("静态检查出现异常")
            if bus.recoveries:
                bus.fault("连接阶段出现过反馈异常")
        print("主从臂静态回读已通过，立即进行开局摆位检查。")
        with s.CbreakTerminal() as term:
            play(out, order, client, robot, leader, term, stop, trainer, start_requested=True)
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


def home_only():
    import feedback
    import support as s
    from handoff import check_stop

    b.preflight(s, need_leader=False)
    print("将仅连接从臂并验证静止回读；不会自动移动。确认工作区无人、急停可用。")
    with s.CbreakTerminal() as term:
        print("按 [n] 连接从臂并核对当前位置，[x] 退出。")
        if term.wait_key("nx", {"flag": False}) != "n":
            return

    stop = {"flag": False}

    def request_stop(signum, frame):
        stop["flag"] = True

    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, request_stop)

    from lerobot.robots.nexarm_follower import NexArmFollowerConfig
    from feedback import FeedbackFollower, near as f_near

    log_dir = RESULT / ("home_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    log_dir.mkdir(parents=True, exist_ok=False)
    cfg = NexArmFollowerConfig(
        port="/dev/nexarm_follower",
        baudrate=1_000_000,
        id="nexarm_follower",
        disable_torque_on_disconnect=True,
        motion_acc=100,
        motion_speed=1500,
        cameras={},
    )
    robot = FeedbackFollower(cfg, log_dir, s.SAFE_MIN, s.SAFE_MAX)
    try:
        robot.connect(calibrate=False)
        robot.bus.phase = "stationary"
        before = robot.bus.recoveries
        for step_i in range(10):
            check_stop(stop)
            q = robot.bus.read_positions(confirm=True)
            if step_i == 0:
                ref = q
            elif not f_near(q, ref, 30, 60):
                robot.bus.fault("静态检查时关节变化过大")
            s.time.sleep(0.03)
        if robot.bus.recoveries != before or robot.bus.recoveries:
            robot.bus.fault("静态检查出现异常")
        print(f"从臂当前位置：{ref}（目标 Home：{s.DEFAULT_HOME_POSE.tolist()}）")
        with s.CbreakTerminal() as term:
            print("确认夹爪已张开、未勾住把手或桌物、回位路径完全清空后按 [b] 回 Home，[x] 取消退出。")
            if term.wait_key("bx", stop) == "b":
                s.move_to_home_safely(robot, s.DEFAULT_HOME_POSE, stop, countdown_s=2)
    except feedback.FeedbackFault as exc:
        robot.bus.tripped = True
        raise SystemExit(f"反馈异常，停止回位，请按现场急停流程处理。{exc}")
    finally:
        if robot.bus.is_connected:
            robot.disconnect()
        else:
            robot.bus.log.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = ap.add_mutually_exclusive_group()
    for name in ["check", "plan", "score", "live", "bootstrap", "home"]:
        modes.add_argument("--" + name, action="store_true")
    ap.add_argument("--online", action="store_true", help="载入上次训练版本，局末 u 微调，k 跳过")
    args = ap.parse_args()

    import interepisode as adaptive
    print("NexArm · 13:42 OOD 日间重采 · 零旧数据 · 随时 h 接管 → g 跟随 → r 交还 · 4 点 × 3 轮")
    if not args.score:
        print("B2 首次训练，仅用已存数据" if args.bootstrap else
              "B2 局间微调 · u 更新 / k 跳过" if args.online else "冻结 Base，不训练。需要局间微调请加 --online。")
    if args.plan:
        for r in plan():
            print(f"{r['trial']:02d}  第{r['round']}轮  {r['point']} (r{r['rep']})  ({r['x_px']:.0f}, {r['y_px']:.0f})")
        return
    if args.score:
        score(RESULT, details=True)
        adaptive.status()
        return
    if args.live or args.home:
        need(sys.stdin.isatty() and sys.stdout.isatty(), "请使用现场交互终端。")

    lock = (ROOT / "outputs/nexarm_clean_pairs_20261212/session.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.bootstrap:
        adaptive.bootstrap()
        return
    chain=adaptive.status() if args.online else None
    need(not args.online or chain, "尚无已验证模型。先执行 --bootstrap。")
    if args.home:
        home_only()
        return
    order = score(RESULT)
    if not order:
        return

    verify(HERE / "ood_fixed_1342.jpg", b.REF_SHA)
    src = ROOT / "third_party/lerobot-nexarm/src/lerobot"
    verify(src / "motors/nexarm/nexarm.py", "ae46974a10ed1df26e9c888fbecd9dc851325ce38c5a9d8761f45d9b917ef4d7")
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

    verify(ROOT / "real_robot/serve_nexarm_pi05.py", "de6c7ac433ce07bfb33da88886bae4c4738f0aab4436899b12e5dbba7c050a72")
    need(shutil.disk_usage(ROOT).free > 2*1024**3, "磁盘空间不足。")
    import feedback
    import support as s

    from handoff import HUMAN_LIMIT, POLICY_LIMIT
    print("从臂反馈", feedback.VERSION, "报警只提醒。自主时随时 h 请求对齐，g 跟随，r 交还，可再次接管。")
    health=b.preflight(s,online=args.online)
    if args.online:
        adaptive.standby(health)
    im, view = b.photo("demo")
    from cabinet import cube

    nxt = order[0]
    placement = cube(im, nxt, b.plan(), view=view)
    print(f"下一条 {nxt['point']} 参考中心 ({nxt['x_px']:.0f},{nxt['y_px']:.0f})，当前检测", placement)
    if not placement["ok"]:
        print("黄块尚未就位。按现场规程摆好黄块并合紧抽屉，按 [n] 时会重新检查。")

    if not args.live:
        print("只读预检通过。未打开主从臂串口，尚未验证回读和运动。")
        return

    print("正在核验相机与服务。按 [n] 前不连接主从臂。q 仅结束本局，异常按现场急停规程处理。")

    h = b.preflight(s,online=args.online)
    subprocess.run(["bash", str(s.LOCK_CAMERAS_SH)], check=True)
    im, view = b.photo("demo")
    out = RESULT / ("session_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    need(s.cv2.imwrite(str(out / "third_before.jpg"), im), "预检照片写入失败")
    write_csv(out / "plan.csv", order)
    write_json(
        out / "config.json",
        dict(
            order=order,
            health=h,
            patches=view["patches"],camera_view=view,
            feedback_version=feedback.VERSION,
            max_human_steps=HUMAN_LIMIT,
            policy_steps_per_phase=POLICY_LIMIT, learning=args.online,
            initial_model=chain[-1]["model"] if chain else "Base",
            fps=20,
            pure_teleop=False, alarm_required=False, repeated_handoff=True, fast_stall=FAST,
            checksums=(HERE / "SHA256SUMS").read_text(),
        ),
    )
    try:
        live(out, order, h["update_count"],chain)
    finally:
        score(RESULT, True)


if __name__ == "__main__":
    main()
