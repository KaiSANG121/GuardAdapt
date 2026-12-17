"""Frozen OOD opening pilot. Default only checks service, device mappings and front camera."""

import argparse
import datetime
import fcntl
import json
import signal
import subprocess
import sys

import base as b
from base import HERE, ROOT, RESULT, need, write_json, write_csv, verify

POINTS = ("P01", "P03", "P08")


def plan():
    by_point = {r["point"]: r for r in b.plan()}
    return [
        dict(by_point[p], trial=i, stage="handoff", block="open_only", base_trial=by_point[p]["trial"])
        for i, p in enumerate(POINTS, 1)
    ]


def score(folder, save=False):
    planned = plan()
    by_point = {}
    for path in sorted(folder.glob("session_*/trial_*/meta.json")):
        m = json.loads(path.read_text())
        p = m["point"]
        need(
            p in POINTS and all(m[k] == v for k, v in planned[POINTS.index(p)].items()), f"排程不一致 {path}"
        )
        if m["outcome"] == "abort" or not m["weight_verified"] or not m["steps_executed"]:
            print("中止或无效，另存", path)
            continue
        need(p not in by_point, "发现重复有效点位，请复核 " + p)
        by_point[p] = m
    cols = "trial point outcome opening_only human_first human_last human_steps human_seconds request_s engaged_s return_s post_first post_policy_steps end_reason single_success first_alarm feedback_recoveries frames_dropped episode_dir".split()
    rows = [{k: by_point.get(r["point"], r).get(k, "") for k in cols} for r in planned]
    wins = sum(int(m["single_success"]) for m in by_point.values())
    remaining = [r for r in planned if r["point"] not in by_point]
    print(f"一次开屉纠正后自主完成 {wins} 局，已记录 {len(by_point)}/3。需按录像复核。")
    if save:
        write_csv(folder / "trials.csv", rows)
        write_json(
            folder / "summary.json",
            dict(
                single_success=wins,
                recorded=len(by_point),
                planned=3,
                pending=[r["point"] for r in remaining],
                review_required=True,
            ),
        )
    return remaining


def judge(e, reason):
    stats = e.stats()
    print(
        f"策略 {stats['policy_steps']} 步，人工 {stats['human_steps']} 步，交还后 {stats['post_policy_steps']} 步，结束原因 {reason}。"
    )
    opening = None
    if stats["human_steps"]:
        print("人工仅纠正开屉，已拉开并松开把手，尚未抓黄块？[y] 是  [n] 否")
        opening = e.term.wait_key("yn", e.stop) == "y"
    print("任务最终是否按序完成？[s] 成功  [f] 失败或超时  [a] 外部中止")
    result = {"s": "success", "f": "fail", "a": "abort"}[e.term.wait_key("sfa", e.stop)]
    valid = bool(opening and stats["post_policy_steps"] and reason != "extra_request" and result == "success")
    return dict(**stats, opening_only=opening, outcome=result, single_success=valid, end_reason=reason)


def play(out, order, client, robot, leader, term, stop):
    import cv2
    import numpy as np
    import support as s
    import feedback
    from handoff import Episode, check_stop, confirm_base

    session = b.Session(out, order, client.expected_count)
    init = s.read_valid_observation(robot)[0]
    check_stop(stop)
    if np.max(np.abs(init - s.DEFAULT_HOME_POSE)) > 80:
        print("距 Home 较远。仅在夹爪空、已脱离柜体、回位路径清空后按 [b] 回位。[x] 退出并按驱动流程断开。")
        if term.wait_key("bx", stop) != "b":
            return
        s.move_to_home_safely(robot, s.DEFAULT_HOME_POSE, stop, countdown_s=2)
    for i, row in enumerate(order, 1):
        check_stop(stop)
        session.prompt(i)
        robot.bus.trial = leader.bus.trial = row["trial"]
        robot.bus.phase = "initial"
        while True:
            print("按现场流程复位并清场后 [n] 开始，[x] 退出。")
            if term.wait_key("nx", stop) != "n":
                return
            session.select(client, i)
            first = s.read_valid_observation(robot)
            need(np.max(np.abs(first[0] - s.DEFAULT_HOME_POSE)) <= 80, "起点偏离 Home，停止。")
            if session.check_start(i, first[0], cv2.cvtColor(first[1], cv2.COLOR_RGB2BGR)):
                break
        path = out / ("trial_" + row["point"])
        path.mkdir()
        e = Episode(robot, leader, client, term, stop, path, row["trial"])
        reason = e.execute(first)
        check_stop(stop)
        print("本局停止推进。确认夹爪空、已脱离把手、回位路径清空后按 [b] 回 Home。")
        print("如不能回位，按现场停机流程处理。[x] 跳过回位，判分后退出并按驱动流程断开，可能释放扭矩。")
        back = term.wait_key("bx", stop) == "b"
        if back:
            s.move_to_home_safely(robot, s.DEFAULT_HOME_POSE, stop)
        check_stop(stop)
        verdict = judge(e, reason)
        h = confirm_base(client)
        meta = dict(
            **session.metadata(i, h),
            **verdict,
            mode="LIVE",
            episode_dir=str(path),
            guardadapt=True,
            feedback_version=feedback.VERSION,
            feedback_recoveries=robot.bus.recoveries - e.initial_recoveries,
            checkpoint=h["checkpoint"],
            adapter_enabled=h["adapter_enabled"],
            update_count=h["update_count"],
            added_to_rescue_pool=False,
            monitor_only=True,
            fps=20,
            execute_steps=10,
            chunk_blend_steps=3,
            prompt=s.DEFAULT_PROMPT,
            home_requested=back,
            episode_index=i,
        )
        write_json(path / "meta.json", meta)
        print("已保存", path, "一次纠正后自主完成", meta["single_success"])
        if not back or meta["outcome"] == "abort" or not meta["steps_executed"]:
            break
        if (
            robot.bus.recoveries
            or meta["frames_dropped"]
            or meta["frame_writer_error"]
            or meta["frames_saved"] != meta["steps_executed"]
        ):
            print("本次出现过回读重查或图像异常，暂停后续局，请先复核。")
            break


def live(out, order, count):
    import support as s
    import feedback
    from handoff import hardware, check_stop, confirm_base
    from feedback import near as handoff_near

    stop = {"flag": False}

    def request_stop(signum, frame):
        stop["flag"] = True

    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, request_stop)
    client = s.PolicyHTTPClient(s.DEFAULT_SERVER_URL)
    client.expected_count = count
    robot, leader = hardware(out)
    try:
        confirm_base(client)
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
    if args.plan:
        print("冻结 Base，只纠正开屉，按 r 交还。", " → ".join(POINTS))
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
    print("本段", " → ".join(r["point"] for r in order))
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
    import support as s
    import feedback
    import handoff

    print("从臂反馈", feedback.VERSION, "主臂完整回包校验，监控只记录，禁止在线训练。")
    h = b.preflight(s)
    im, patches = b.photo("handoff")
    if not args.live:
        print("只读预检通过。未打开主从臂串口，尚未验证回读和运动。")
        return
    print("READY 后连接主从臂，进入桥接，可能带扭矩。保持两臂静止、夹爪空。")
    print("确认设备与回位路径正常，抽屉全程和方块无干涉，从臂工作区无人，现场急停可用。")
    print("q 仅结束本局。反馈锁存后停止下发，不回位，扭矩可能保留，按现场急停流程处理。")
    if input("现场确认后输入 READY 回车，其他输入取消 > ").strip() != "READY":
        return
    h = b.preflight(s)
    subprocess.run(["bash", str(s.LOCK_CAMERAS_SH)], check=True)
    im, patches = b.photo("handoff")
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
            policy_steps_per_phase=handoff.POLICY_LIMIT,
            max_human_steps=handoff.HUMAN_LIMIT,
            monitor_only=True,
            learning=False,
            checksums=(HERE / "SHA256SUMS").read_text(),
        ),
    )
    try:
        live(out, order, h["update_count"])
    finally:
        score(RESULT, True)


if __name__ == "__main__":
    main()
