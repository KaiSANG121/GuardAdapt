"""Pure-teleop clean OOD demonstration collector. Default only runs read-only preflight checks."""

import argparse
import datetime
import fcntl
import json
import shutil
import signal
import subprocess
import sys

import base as b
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
                    stage="clean_demo",
                    block=f"round_{rep}",
                    base_trial=by_point[p]["trial"],
                )
            )
    return order


def is_valid_accepted(m):
    return (
        m.get("outcome") == "success"
        and int(m.get("steps_executed", 0)) > 0
        and m.get("frames_saved") == m.get("steps_executed")
        and not m.get("frames_dropped")
        and not m.get("frame_writer_error")
        and int(m.get("feedback_recoveries", 0)) == 0
    )


def score(folder, save=False):
    planned = plan()
    slot_map = {(r["point"], r["rep"]): r for r in planned}
    accepted = {}
    discarded = 0
    if folder.exists():
        for path in sorted(folder.glob("session_*/trial_*/meta.json")):
            m = json.loads(path.read_text())
            key = (m.get("point"), int(m.get("rep", 0)))
            need(key in slot_map, f"排程不一致 {path}")
            exp = slot_map[key]
            for k in ("trial", "round", "rep", "point", "x_px", "y_px", "stage", "reference_sha256"):
                need(m.get(k) == exp[k], f"排程字段不一致 {k} in {path}")
            if is_valid_accepted(m):
                need(key not in accepted, f"发现重复已采纳槽位 {key}: {path}")
                accepted[key] = m
            else:
                discarded += 1

    per_point = {p: sum(1 for rep in range(1, ROUNDS + 1) if (p, rep) in accepted) for p in SEEN_POINTS}
    pts_str = ", ".join(f"{p}:{per_point[p]}/{ROUNDS}" for p in SEEN_POINTS)
    remaining = [r for r in planned if (r["point"], r["rep"]) not in accepted]
    print(f"已采纳 {len(accepted)}/{len(planned)} 条干净示范（{pts_str}），废弃或中止 {discarded} 条。")
    if remaining:
        nxt = remaining[0]
        print(f"下一条：第 {nxt['trial']:02d}/{len(planned)} 条 · 第 {nxt['round']}/3 轮 · {nxt['point']} 第 {nxt['rep']} 次。")
    else:
        print("12 条干净示范全部采纳完成。")

    if save:
        cols = (
            "trial round rep point outcome duration_s steps_executed first_close_step "
            "pull_min_j3 pull_delta_j3 open_near_handle_steps bounds_clips rate_clips "
            "feedback_recoveries frames_dropped episode_dir"
        ).split()
        rows = []
        for r in planned:
            m = accepted.get((r["point"], r["rep"]))
            q = (m or {}).get("quality") or {}
            merged = dict(r)
            if m:
                merged.update(m)
            merged.setdefault("outcome", "")
            merged["first_close_step"] = q.get("first_close_step", "")
            merged["pull_min_j3"] = q.get("pull_min_j3", "")
            merged["pull_delta_j3"] = q.get("pull_delta_j3", "")
            merged["open_near_handle_steps"] = q.get("open_near_handle_steps", "")
            rows.append({k: merged.get(k, "") for k in cols})
        write_csv(folder / "trials.csv", rows)
        write_json(
            folder / "summary.json",
            dict(
                accepted=len(accepted),
                planned=len(planned),
                discarded=discarded,
                per_point=per_point,
                pending=[dict(trial=r["trial"], point=r["point"], rep=r["rep"]) for r in remaining],
                accepted_dirs=[accepted[(r["point"], r["rep"])]["episode_dir"] for r in planned if (r["point"], r["rep"]) in accepted],
            ),
        )
    return remaining


def judge(e, reason):
    stats = e.stats()
    q = stats["quality"]
    pose_str = str(q["grasp_pose"]) if q["grasp_pose"] is not None else "无"
    pull_str = f"min_J3={q['pull_min_j3']} (ΔJ3={q['pull_delta_j3']})" if q["pull_min_j3"] is not None else "无"
    print(
        f"录制 {stats['steps_executed']} 步（{stats['duration_s']}s），结束原因 {reason}，"
        f"限幅/限速 {stats['bounds_clips']}/{stats['rate_clips']}，丢帧 {stats['frames_dropped']}。"
    )
    print(
        f"轨迹自检：首次闭合步={q['first_close_step']}，抓把手姿态={pose_str}，"
        f"拉屉={pull_str}，把手前张爪停顿={q['open_near_handle_steps']}步。"
    )
    if q["warnings"]:
        print("质量提醒：", "；".join(q["warnings"]))
    else:
        print("质量提醒：干净完整（压腕/闭合/拉足行程均正常）。")
    print("是否采纳这条干净示范？[s] 采纳（完整顺畅）  [f] 废弃并重录本条  [a] 外部中止并退出")
    result = {"s": "success", "f": "fail", "a": "abort"}[e.term.wait_key("sfa", e.stop)]
    return dict(**stats, outcome=result, end_reason=reason)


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


def play(out, order, client, robot, leader, term, stop):
    import cv2
    import numpy as np
    import feedback
    import support as s
    from teleop import DemoEpisode, check_stop

    total = len(plan())
    base_done = total - len(order)
    accepted_now = 0
    session = b.Session(out, b.plan())

    init = s.read_valid_observation(robot)[0]
    check_stop(stop)
    if np.max(np.abs(init - s.DEFAULT_HOME_POSE)) > 80:
        print("距 Home 较远。仅在夹爪空、已脱离柜体、回位路径清空后按 [b] 回位。[x] 退出并断开。")
        if term.wait_key("bx", stop) != "b":
            return
        s.move_to_home_safely(robot, s.DEFAULT_HOME_POSE, stop, countdown_s=2)

    idx = 0
    while idx < len(order):
        row = order[idx]
        check_stop(stop)
        session.prompt(row, base_done + accepted_now, total)
        robot.bus.trial = leader.bus.trial = row["trial"]
        robot.bus.phase = "initial"

        while True:
            print("按现场流程复位并清场后按 [n] 开始，[x] 退出。")
            if term.wait_key("nx", stop) != "n":
                return
            first = s.read_valid_observation(robot)
            if np.max(np.abs(first[0] - s.DEFAULT_HOME_POSE)) > 80:
                print("起点偏离 Home，按 [b] 回位，[x] 退出。")
                if term.wait_key("bx", stop) != "b":
                    return
                s.move_to_home_safely(robot, s.DEFAULT_HOME_POSE, stop, countdown_s=2)
                continue
            if session.check_start(row, first[0], cv2.cvtColor(first[1], cv2.COLOR_RGB2BGR)):
                break

        path = unique_trial_dir(out, row)
        e = DemoEpisode(robot, leader, term, stop, path, row["trial"])
        reason = e.execute()
        check_stop(stop)
        if reason == "cancel":
            shutil.rmtree(path, ignore_errors=True)
            print("已取消本条，未计入，可复位后重新开始。")
            continue

        print("本条录制结束。确认夹爪空、已脱离把手、回位路径清空后按 [b] 回 Home。")
        print("如不能回位，按现场停机流程处理。[x] 跳过回位，判分后退出。")
        back = term.wait_key("bx", stop) == "b"
        if back:
            s.move_to_home_safely(robot, s.DEFAULT_HOME_POSE, stop)
        check_stop(stop)

        verdict = judge(e, reason)
        h = client.health()
        need(b.base(h), "服务状态变化，停止。")
        meta = dict(
            **session.metadata(row, h),
            **verdict,
            mode="LIVE",
            episode_dir=str(path),
            guardadapt=False,
            pure_teleop=True,
            feedback_version=feedback.VERSION,
            feedback_recoveries=robot.bus.recoveries - e.initial_recoveries,
            checkpoint=h["checkpoint"],
            adapter_enabled=h["adapter_enabled"],
            update_count=h["update_count"],
            fps=20,
            prompt=s.DEFAULT_PROMPT,
            home_requested=back,
        )
        write_json(path / "meta.json", meta)
        print("已保存", path, "结论：", meta["outcome"])

        if not back or meta["outcome"] == "abort" or not meta["steps_executed"]:
            break
        if (
            robot.bus.recoveries
            or meta["frames_dropped"]
            or meta["frame_writer_error"]
            or meta["frames_saved"] != meta["steps_executed"]
        ):
            print("本次出现过回读重查或图像异常，暂停后续条，请先复核。")
            break

        if meta["outcome"] == "success":
            accepted_now += 1
            idx += 1
        else:
            print("已废弃本条，复位抽屉和黄块后可直接重录同一槽位（或按 [x] 退出）。")


def live(out, order):
    import feedback
    import support as s
    from feedback import near as teleop_near
    from teleop import check_stop, hardware

    stop = {"flag": False}

    def request_stop(signum, frame):
        stop["flag"] = True

    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, request_stop)

    client = s.PolicyHTTPClient(s.DEFAULT_SERVER_URL)
    robot, leader = hardware(out)
    try:
        need(b.base(client.health()), "服务未处于 Base 空闲状态，停止。")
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
        print("主从臂静态回读已通过，尚未开始录制。")
        with s.CbreakTerminal() as term:
            play(out, order, client, robot, leader, term, stop)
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
            client.close()
            if robot.bus.is_connected:
                robot.disconnect()
            else:
                robot.bus.log.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = ap.add_mutually_exclusive_group()
    for name in ["check", "plan", "score", "live"]:
        modes.add_argument("--" + name, action="store_true")
    args = ap.parse_args()

    print("NexArm · 13:42 OOD · 纯人工干净示范采集（4点位×3轮=12条，全流程 Open→Pick→Place→Close）")
    if args.plan:
        for r in plan():
            print(f"{r['trial']:02d}  第{r['round']}轮  {r['point']} (r{r['rep']})  ({r['x_px']:.0f}, {r['y_px']:.0f})")
        return
    if args.score:
        score(RESULT)
        return
    if args.live:
        need(sys.stdin.isatty() and sys.stdout.isatty(), "请使用现场交互终端。")

    lock = (ROOT / "outputs/nexarm_clean_pairs_20261212/session.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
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

    import feedback
    import support as s

    print("从臂反馈", feedback.VERSION, "主臂完整回包校验，仅录制人工示范，不改模型权重。")
    b.preflight(s)
    im, patches = b.photo("demo")
    from cabinet import cube

    nxt = order[0]
    placement = cube(im, nxt, b.plan())
    print(f"下一条 {nxt['point']} 参考中心 ({nxt['x_px']:.0f},{nxt['y_px']:.0f})，当前检测", placement)
    if not placement["ok"]:
        print("黄块尚未就位。按现场规程摆好黄块并合紧抽屉，按 [n] 时会重新检查。")

    if not args.live:
        print("只读预检通过。未打开主从臂串口，尚未验证回读和运动。")
        return

    print("READY 后连接主从臂（可能启用从臂扭矩）。确认两臂静止、夹爪空、急停可用、工作区无人。")
    if input("现场确认后输入 READY 回车，其他输入取消 > ").strip() != "READY":
        return

    h = b.preflight(s)
    subprocess.run(["bash", str(s.LOCK_CAMERAS_SH)], check=True)
    im, patches = b.photo("demo")
    out = RESULT / ("session_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    need(s.cv2.imwrite(str(out / "third_before.jpg"), im), "预检照片写入失败")
    write_csv(out / "plan.csv", order)
    write_json(
        out / "config.json",
        dict(
            order=order,
            health=h,
            patches=patches,
            feedback_version=feedback.VERSION,
            max_human_steps=800,
            fps=20,
            pure_teleop=True,
            checksums=(HERE / "SHA256SUMS").read_text(),
        ),
    )
    try:
        live(out, order)
    finally:
        score(RESULT, True)


if __name__ == "__main__":
    main()
