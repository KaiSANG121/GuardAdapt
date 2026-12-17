"""Base, cabinet, and USB checks for short OOD corrections collection."""

import csv
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULT = ROOT / "outputs/short_corrections_1342_20261215"
BASE = str(ROOT / "checkpoints/pi05_nexarm_drawer_run1_final")
REF_SHA = "429874616c24bddaf21dcd643a052b9f2b8972184a4b1318b9f24f4cc3bc09ae"
BASE_EXPECTED = dict(
    status="ok",
    checkpoint=BASE,
    action_horizon=20,
    weight_mode="base_only",
    adapter_enabled=False,
    adapters_merged=False,
    adapting=False,
    guardadapt_enabled=True,
    monitor_metric="max_stall",
    monitor_alpha=0.1,
    monitor_threshold=6.0,
)


def need(ok, msg):
    if not ok:
        raise SystemExit(msg)


def verify(path, digest):
    need(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "校验失败，请核对 " + str(path))


def plan():
    verify(HERE / "pilot.csv", "914946678c65e245bed7e46a8805455cae44788170d88cbcf9c7817e3cc48e0e")
    rows = []
    with (HERE / "pilot.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["scene"] != "Shift_A":
                continue
            rows.append(
                dict(
                    trial=len(rows) + 1,
                    source_trial=int(r["trial"]),
                    stage="ood",
                    block=r["block"],
                    point=r["point"],
                    x_px=float(r["x_px"]),
                    y_px=float(r["y_px"]),
                    scene="OOD_1342",
                    reference_sha256=REF_SHA,
                )
            )
    need(len(rows) == 10 and len({r["point"] for r in rows}) == 10, "点位数异常")
    return rows


def write_json(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(p)


def write_csv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def base(h):
    return all(h.get(k) == v for k, v in BASE_EXPECTED.items()) and type(h.get("update_count")) is int


def preflight(rollout, *, online=False, need_leader=True):
    client = rollout.PolicyHTTPClient(rollout.DEFAULT_SERVER_URL)
    try:
        h = client.health()
        need(base(h), "服务未处于指定的 Base 空闲状态，请复核。")
    finally:
        client.close()
    dev_names = ("cam_third", "cam_wrist", "nexarm_follower", "nexarm_leader") if need_leader else ("cam_third", "cam_wrist", "nexarm_follower")
    devs = [Path("/dev") / n for n in dev_names]
    for d in devs:
        need(d.exists() and os.access(d, os.R_OK | os.W_OK), f"设备缺失或权限异常 {d}")
    need(devs[0].resolve() != devs[1].resolve(), "双相机映射错误")
    follower = Path("/dev/serial/by-path/pci-0000:00:14.0-usb-0:1:1.0-port0")
    need(follower.exists() and follower.resolve() == devs[2].resolve(), "从臂端口与已核对的连接不一致")
    if need_leader:
        leader = Path("/dev/serial/by-path/pci-0000:00:14.0-usb-0:2:1.0-port0")
        need(
            leader.exists() and leader.resolve() == devs[3].resolve() and devs[2].resolve() != devs[3].resolve(),
            "主臂端口异常",
        )
    need(
        devs[0].resolve()
        == Path("/dev/v4l/by-id/usb-icSpring_icspring_camera_202404160005-video-index0").resolve()
        and devs[1].resolve() == Path("/dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0").resolve(),
        "相机标识不符",
    )
    check = subprocess.run(["fuser", *devs], capture_output=True, text=True)
    need(
        check.returncode == 1 and not check.stderr.strip(),
        f"设备忙或占用检查异常 {check.stderr} {check.stdout}",
    )
    print("设备空闲，主从臂与双相机映射核验通过。20 Hz，接管前、交还后各最多 600 步。每次跟随约 45 秒。")
    print("局间微调模式，按 u 才更新。" if online else "冻结 Base，只采集、不训练。")
    return h


def report_top(view):
    extra = view.get("top_check")
    if extra:
        status = "通过" if extra["ok"] else "未通过"
        print(
            f"柜顶细节匹配 {view['patches'][0][0]:.3f}，补充复核{status}。"
            f"三处轮廓 {extra['contours']}，抽屉前沿 {extra['front']}。"
        )


def photo(stage):
    from cabinet import capture, inspect_view

    im = capture()
    view = inspect_view(im)
    if view["raw_votes"] >= 2:
        print("13:42 OOD 工位匹配通过", str(view["raw_votes"]) + "/3", view["raw_patches"])
    if "angle_deg" in view:
        print(f"固定参照校正 {view['angle_deg']}°，最大残差 {view['max_error_px']} 像素。")
        if view.get("aligned_landmarks"):
            print("校正后固定参照复核通过 4/4。")
        report_top(view)
        print("校正后柜体复核通过 3/3" if view["ok"] else "柜体复核未通过", view["patches"])
    need(view["ok"], view.get("reason","工位不一致") + "，请核对工位后重查。未连接机械臂。")
    print("画面仅用于粗查，距离、朝向、抽屉行程及现场条件请现场确认。")
    return im, view


class Session:
    def __init__(self, out, points):
        self.out = out
        self.points = points
        self.observed = None
        self.view = None

    def prompt(self, row, done_count, total_count):
        print(
            f"\n第 {row['trial']:02d}/{total_count} 条（已完成 {done_count}/{total_count} · "
            f"第 {row['round']}/3 轮 · ▶ {row['point']} 第 {row['rep']} 次）  "
            f"参考像素 ({row['x_px']:.0f}, {row['y_px']:.0f})"
        )
        print("操作前确认抽屉完全合紧、从臂空爪在 Home、黄块放到指定点、工作区清场。")

    def check_start(self, row, state, bgr):
        from cabinet import cube, inspect_view
        import cv2

        need(1700 <= float(state[4]) <= 2850, "启动时 J5 回读超出工作范围，请停止排查。")
        self.view = inspect_view(bgr)
        observed = cube(bgr, row, self.points, view=self.view)
        view_ok = self.view["ok"]
        check = dict(**row, cube=observed, view_ok=view_ok, cabinet_patches=self.view["patches"],camera_view=self.view)
        with (self.out / "starts.jsonl").open("a") as f:
            print(json.dumps(check, ensure_ascii=False), file=f)
        self.observed = observed
        if not observed["ok"] or not view_ok:
            print("请核对目标点", row["point"], "检测结果", observed, "柜体场景一致", view_ok, self.view.get("reason",""))
            stamp = datetime.datetime.now().strftime("%H%M%S_%f")
            cv2.imwrite(str(self.out / f"check_{row['point']}_{stamp}.jpg"), bgr)
            return False
        print("首帧摆位通过", observed)
        return True

    def metadata(self, row, h):
        return dict(
            **row,
            weight_verified=base(h),
            start_cube=self.observed,
            camera_view=self.view,
            weight_mode=h.get("weight_mode"),
            adapters_merged=h.get("adapters_merged"),
        )
