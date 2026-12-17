"""Base, cabinet and USB checks from nexarm_feedback_20261214/run.py."""

import csv, datetime, hashlib, json, os, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULT = ROOT / "outputs/ood_pairs_DayB2_09_1342_20261215"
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
                    model="Base",
                    condition="Base",
                    target_offset_mm=None,
                    reference_sha256=REF_SHA,
                )
            )
    need(len(rows) == 10 and len({r["point"] for r in rows}) == 10, "点位数异常")
    return rows


def write_json(p, v):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(p)


def write_csv(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def base(h):
    return all(h.get(k) == v for k, v in BASE_EXPECTED.items()) and type(h.get("update_count")) is int


def preflight(rollout):
    client = rollout.PolicyHTTPClient(rollout.DEFAULT_SERVER_URL)
    try:
        h = client.health()
        need(base(h), "服务未处于指定的 Base 状态，请复核。未切换权重。")
    finally:
        client.close()
    devs = [Path("/dev") / n for n in ("cam_third", "cam_wrist", "nexarm_follower")]
    for d in devs:
        need(d.exists() and os.access(d, os.R_OK | os.W_OK), f"设备缺失或权限异常 {d}")
    need(devs[0].resolve() != devs[1].resolve(), "双相机映射错误")
    follower = Path("/dev/serial/by-path/pci-0000:00:14.0-usb-0:1:1.0-port0")
    need(follower.exists() and follower.resolve() == devs[2].resolve(), "从臂端口与已核对的 R2 连接不一致")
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
    print("Base 预检通过，设备空闲。冻结评估，20 Hz，执行 10 步，平滑 3 步，全局最多 600 步。")
    return h


def report_top(view):
    extra = view.get("top_check")
    if extra:
        status = "通过" if extra["ok"] else "未通过"
        print(f"柜顶细节匹配 {view['patches'][0][0]:.3f}，补充复核{status}。"
              f"三处轮廓 {extra['contours']}，抽屉前沿 {extra['front']}。")


def photo(stage):
    from cabinet import capture, inspect_view

    im = capture()
    view = inspect_view(im)
    if "angle_deg" in view:
        print(f"固定参照校正 {view['angle_deg']}°，最大残差 {view['max_error_px']} 像素。")
        if view.get("aligned_landmarks"):
            ref_label="13:42" if view["anchor_sha256"]==REF_SHA else "P03"
            print(f"校正后固定参照复核通过 4/4，使用 {ref_label} 参考图。")
        report_top(view)
        print("校正后柜体复核通过 3/3" if view["ok"] else "柜体复核未通过", view["patches"])
    need(view["ok"], view.get("reason","工位不一致") + "。未连接机械臂。")
    print("画面仅用于粗查，距离、朝向、抽屉行程及现场条件请现场确认。")
    return im, view


class Session:
    def __init__(self, out, order):
        self.out, self.order = out, order
        self.view = None

    def check_start(self, i, state, bgr):
        row = self.order[i - 1]
        from cabinet import cube, inspect_view
        import cv2

        need(1700 <= float(state[4]) <= 2850, "启动时 J5 回读超出工作范围，请停止排查。")
        self.view = inspect_view(bgr)
        report_top(self.view)
        observed = cube(bgr, row, plan(), view=self.view)
        view_ok = self.view["ok"]
        check = dict(**row, cube=observed, view_ok=view_ok, cabinet_patches=self.view["patches"],camera_view=self.view)
        with (self.out / "starts.jsonl").open("a") as f:
            print(json.dumps(check, ensure_ascii=False), file=f)
        self.observed = observed
        if not observed["ok"] or not view_ok:
            if not view_ok:
                print("开局被工位检查拦下。",self.view.get("reason","请核对相机和柜体。"), self.view["patches"],
                      "画面未校正，暂不判定黄块位置。")
            else:
                print("工位通过，请核对黄块点位",row["point"],"检测结果",observed)
            stamp = datetime.datetime.now().strftime("%H%M%S_%f")
            cv2.imwrite(str(self.out / f"check_{row['point']}_{stamp}.jpg"), bgr)
            return False
        print("首帧摆位通过", observed)
        return True

