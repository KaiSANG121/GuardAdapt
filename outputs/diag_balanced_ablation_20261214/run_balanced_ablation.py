import http.client
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "GuardAdapt"
OUT_DIR = ROOT / "outputs/diag_balanced_ablation_20261214"
DS_ROOT = OUT_DIR / "datasets"
sys.path.insert(0, str(ROOT / "outputs/nexarm_u03_eval_20261214"))
import support as s  # noqa: E402

U03_CKPT = "/home/kaisang/GuardAdapt/checkpoints/nexarm_arm_c_adapters/ood1342_Dplus_session_20261214_173336_544931_trial_P08_u03.pt"
A6_CKPT = "/home/kaisang/GuardAdapt/checkpoints/nexarm_arm_c_adapters/diag_ablation_A6_clean5_s50_lr1e4_aw1.pt"

SRC_EPS = [
    ("hf_P03", ROOT / "outputs/handoff_frozen_1342_20261214/session_20261214_164113_112072/trial_P03"),
    ("hf_P08", ROOT / "outputs/handoff_frozen_1342_20261214/session_20261214_164113_112072/trial_P08"),
    ("d1_P03", ROOT / "outputs/online_D_1342_20261214/session_20261214_171033_450958/trial_P03"),
    ("d1_P08", ROOT / "outputs/online_D_1342_20261214/session_20261214_171033_450958/trial_P08"),
    ("d2_P03", ROOT / "outputs/online_D_u01_plus_20261214/session_20261214_173336_544931/trial_P03"),
    ("d2_P08", ROOT / "outputs/online_D_u01_plus_20261214/session_20261214_173336_544931/trial_P08"),
]


def post_json(path: str, payload: dict, timeout: float = 240.0) -> dict:
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", 8765, timeout=timeout)
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"POST {path} HTTP {resp.status}: {raw.decode('utf-8', 'ignore')}")
        return json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


def write_slice_dataset(kind: str, name: str, src_dir: Path, keep_indices: set[int]) -> str:
    dst_dir = DS_ROOT / kind / name
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True)
    os.symlink(src_dir / "frames", dst_dir / "frames")
    shutil.copy2(src_dir / "meta.json", dst_dir / "meta.json")
    rows = [json.loads(l) for l in (src_dir / "trajectory.jsonl").read_text().splitlines() if l.strip()]
    for idx, r in enumerate(rows):
        r["control_mode"] = "human" if idx in keep_indices else "excluded"
    with (dst_dir / "trajectory.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return str(dst_dir)


def build_datasets():
    if DS_ROOT.exists():
        shutil.rmtree(DS_ROOT)
    hum_dirs, pre_dirs, post_dirs = [], [], []
    for name, src_dir in SRC_EPS:
        rows = [json.loads(l) for l in (src_dir / "trajectory.jsonl").read_text().splitlines() if l.strip()]
        hum_idx = [i for i, r in enumerate(rows) if r.get("control_mode") == "human"]
        pre_idx = [i for i, r in enumerate(rows) if r.get("phase") == "pre"]
        post_idx = [i for i, r in enumerate(rows) if r.get("phase") == "post"]

        # 1. hum: from max(0, i_close - 20) to end of human
        ic = next(k for k, idx in enumerate(hum_idx) if float(rows[idx]["safe_act"][5]) > 1700.0)
        keep_hum = set(hum_idx[max(0, ic - 20) :])

        # 2. pre: moving Home -> handle approach
        pre_arr = next((k for k, idx in enumerate(pre_idx) if float(rows[idx]["state"][2]) >= 2000.0), len(pre_idx))
        if pre_arr <= 75:
            p0, p1 = 0, max(10, pre_arr - 5)
        else:
            p0, p1 = max(0, pre_arr - 55), max(10, pre_arr - 5)
        keep_pre = set(pre_idx[p0:p1])

        # 3. post: capped to first 260 steps
        keep_post = set(post_idx[: min(len(post_idx), 260)])

        hum_dirs.append(write_slice_dataset("hum", name, src_dir, keep_hum))
        pre_dirs.append(write_slice_dataset("pre", name, src_dir, keep_pre))
        post_dirs.append(write_slice_dataset("post", name, src_dir, keep_post))
        print(f"Dataset {name:8s}: pre={len(keep_pre):3d} (arr@{pre_arr}) | hum={len(keep_hum):3d} (ic@{ic}) | post={len(keep_post):3d}/{len(post_idx)}")
    return hum_dirs, pre_dirs, post_dirs


def load_frame(ep_dir: Path, step: int, with_gt_chunk: bool = False) -> dict:
    rows = [json.loads(l) for l in (ep_dir / "trajectory.jsonl").read_text().splitlines() if l.strip()]
    rec = rows[step]
    assert int(rec["step"]) == step
    f_bgr = cv2.imread(str(ep_dir / rec["front_frame"]))
    w_bgr = cv2.imread(str(ep_dir / rec["wrist_frame"]))
    assert f_bgr is not None and w_bgr is not None
    gt = None
    if with_gt_chunk:
        chunk_acts = [np.asarray(rows[min(len(rows) - 1, step + j)]["safe_act"], dtype=np.float32) for j in range(20)]
        gt = np.stack(chunk_acts, axis=0)
    return dict(
        label=f"{ep_dir.name}@{step}",
        state=np.asarray(rec["state"], dtype=np.float32),
        front_rgb=cv2.cvtColor(f_bgr, cv2.COLOR_BGR2RGB),
        wrist_rgb=cv2.cvtColor(w_bgr, cv2.COLOR_BGR2RGB),
        prompt=s.DEFAULT_PROMPT,
        gt=gt,
    )


def main():
    hum_dirs, pre_dirs, post_dirs = build_datasets()

    # Group E: Home -> Approach Stability (12 frames)
    a6_s1 = ROOT / "outputs/ood_pairs_A6_1342_20261214/session_20261214_190059_452438"
    a6_s2 = ROOT / "outputs/ood_pairs_A6_1342_20261214/session_20261214_190547_347970"
    group_e = (
        [load_frame(a6_s1 / "trial_01_P08_Base", st) for st in (0, 20, 40, 60)]
        + [load_frame(a6_s2 / "trial_04_P05_Base", st) for st in (0, 20, 40, 60)]
        + [load_frame(a6_s2 / "trial_05_P01_Base", st) for st in (0, 20, 40, 60)]
    )

    # Group A: Stalled OOD Handle Frames (8 frames)
    u03_s = ROOT / "outputs/ood_pairs_U03_1342_20261214/session_20261214_175651_307919"
    group_a = (
        [load_frame(u03_s / "trial_02_P08_U03", st) for st in (150, 250, 300, 400)]
        + [load_frame(u03_s / "trial_03_P05_U03", st) for st in (200, 300, 400)]
        + [load_frame(u03_s / "trial_04_P05_Base", 250)]  # misaligned negative
    )

    # Group C: Held-Out Unseen P01 Grasp Onset (2 frames with GT)
    p01_ep = ROOT / "outputs/handoff_frozen_1342_20261214/session_20261214_164113_112072/trial_P01"
    p01_rows = [json.loads(l) for l in (p01_ep / "trajectory.jsonl").read_text().splitlines() if l.strip()]
    p01_post_steps = [int(r["step"]) for r in p01_rows if r.get("phase") == "post"]
    group_c = [load_frame(p01_ep, 100, with_gt_chunk=True), load_frame(p01_ep, 95, with_gt_chunk=True)]

    # Group F: Held-Out OOD Post-Opening Preservation (4 P01 post + 2 P05 post where A6 pushed J3->2550)
    group_f_p01 = [load_frame(p01_ep, p01_post_steps[idx]) for idx in (50, 150, 250, 350)]
    group_f_p05 = [load_frame(a6_s1 / "trial_03_P05_A6", st) for st in (240, 300)]

    # Group D: Clean R2 Full-Task Preservation (6 frames)
    clean_ep = ROOT / "outputs/clean_pairs_r2_ep08_20261214_122540/clean_ep03_20261214_122835"
    group_d = [load_frame(clean_ep, st) for st in (0, 80, 150, 260, 380, 480)]

    client = s.PolicyHTTPClient("http://127.0.0.1:8765", timeout_s=30.0)
    print("Initial /health:", json.dumps(client.health()))

    common_adapt = dict(sup_count=8, anchor_count=4, micro=4, lr=1e-4, stride=2, min_chunk_len=5,
                        trim_still=True, trim_start_steps=0, include_policy_tail=False,
                        reset_lora=True, accumulate=False, seed=0)
    conditions = [
        ("Base", dict(kind="mode", enabled=False, merge_for_inference=True)),
        ("A6_prev", dict(kind="mode", enabled=True, load_path=A6_CKPT, merge_for_inference=True)),
        ("B1_prehum_s30_aw2", dict(kind="adapt", rescue_dirs=hum_dirs + pre_dirs, steps=30, anchor_weight=2.0, save_tag="diag_bal_B1_prehum_s30_aw2", **common_adapt)),
        ("B2_prehum_s45_aw15", dict(kind="adapt", rescue_dirs=hum_dirs + pre_dirs, steps=45, anchor_weight=1.5, save_tag="diag_bal_B2_prehum_s45_aw15", **common_adapt)),
        ("B3_full2xh_s40_aw15", dict(kind="adapt", rescue_dirs=hum_dirs + hum_dirs + pre_dirs + post_dirs, steps=40, anchor_weight=1.5, save_tag="diag_bal_B3_full2xh_s40_aw15", **common_adapt)),
        ("B4_full2xh_s60_aw15", dict(kind="adapt", rescue_dirs=hum_dirs + hum_dirs + pre_dirs + post_dirs, steps=60, anchor_weight=1.5, save_tag="diag_bal_B4_full2xh_s60_aw15", **common_adapt)),
        ("B5_full2xh_s50_aw2", dict(kind="adapt", rescue_dirs=hum_dirs + hum_dirs + pre_dirs + post_dirs, steps=50, anchor_weight=2.0, save_tag="diag_bal_B5_full2xh_s50_aw2", **common_adapt)),
    ]

    all_results = {}
    base_e_chunks = base_f_p01_chunks = base_d_chunks = None

    try:
        for name, spec in conditions:
            t0 = time.perf_counter()
            if spec["kind"] == "mode":
                payload = {k: v for k, v in spec.items() if k != "kind"}
                mode_res = post_json("/adapter/mode", payload, timeout=60.0)
                train_info = dict(mode=mode_res)
            else:
                payload = {k: v for k, v in spec.items() if k != "kind"}
                res = post_json("/adapt", payload, timeout=240.0)
                mode_res = post_json("/adapter/mode", {"enabled": True, "merge_for_inference": True}, timeout=60.0)
                train_info = res
            client.expected_enabled = bool(mode_res["adapter_enabled"])
            client.expected_count = int(mode_res["update_count"])

            def run_group(frames):
                out = []
                for fr in frames:
                    chunk, ms, _, _ = client.infer(fr["state"], fr["front_rgb"], fr["wrist_rgb"], fr["prompt"], use_monitor=False)
                    rec = dict(
                        label=fr["label"],
                        state=fr["state"].tolist(),
                        max_J6=float(chunk[:, 5].max()),
                        max_J3=float(chunk[:, 2].max()),
                        end_J1=float(chunk[-1, 0]),
                        chunk=chunk.tolist(),
                    )
                    if fr["gt"] is not None:
                        rec["gt_j6_l1"] = float(np.mean(np.abs(chunk[:, 5] - fr["gt"][:, 5])))
                        rec["gt_arm_l1"] = float(np.mean(np.abs(chunk[:, :5] - fr["gt"][:, :5])))
                    out.append(rec)
                return out

            res_e = run_group(group_e)
            res_a = run_group(group_a)
            res_c = run_group(group_c)
            res_f1 = run_group(group_f_p01)
            res_f5 = run_group(group_f_p05)
            res_d = run_group(group_d)

            if name == "Base":
                base_e_chunks = [np.asarray(r["chunk"], dtype=np.float32) for r in res_e]
                base_f_p01_chunks = [np.asarray(r["chunk"], dtype=np.float32) for r in res_f1]
                base_d_chunks = [np.asarray(r["chunk"], dtype=np.float32) for r in res_d]

            e_arm_drifts = [float(np.mean(np.abs(np.asarray(r["chunk"])[:, :5] - bch[:, :5]))) for r, bch in zip(res_e, base_e_chunks)]
            e_dj1_list = [float(np.asarray(r["chunk"])[-1, 0] - bch[-1, 0]) for r, bch in zip(res_e, base_e_chunks)]
            f1_arm_drifts = [float(np.mean(np.abs(np.asarray(r["chunk"])[:, :5] - bch[:, :5]))) for r, bch in zip(res_f1, base_f_p01_chunks)]
            f1_grip_drifts = [float(np.mean(np.abs(np.asarray(r["chunk"])[:, 5] - bch[:, 5]))) for r, bch in zip(res_f1, base_f_p01_chunks)]
            d_arm_drifts = [float(np.mean(np.abs(np.asarray(r["chunk"])[:, :5] - bch[:, :5]))) for r, bch in zip(res_d, base_d_chunks)]
            d_grip_drifts = [float(np.mean(np.abs(np.asarray(r["chunk"])[:, 5] - bch[:, 5]))) for r, bch in zip(res_d, base_d_chunks)]

            a_aligned = res_a[:7]
            a_mis = res_a[7]

            summ = dict(
                train=train_info,
                E_arm_drift_mean=round(float(np.mean(e_arm_drifts)), 1),
                E_dJ1_min=round(float(np.min(e_dj1_list)), 1),
                E_max_J6=round(float(np.max([r["max_J6"] for r in res_e])), 1),
                A_aligned_meanJ6=round(float(np.mean([r["max_J6"] for r in a_aligned])), 1),
                A_gt1900=sum(1 for r in a_aligned if r["max_J6"] > 1900),
                A_gt2100=sum(1 for r in a_aligned if r["max_J6"] > 2100),
                A_misaligned_J6=round(float(a_mis["max_J6"]), 1),
                C_mean_maxJ6=round(float(np.mean([r["max_J6"] for r in res_c])), 1),
                C_j6_l1=round(float(np.mean([r["gt_j6_l1"] for r in res_c])), 1),
                C_arm_l1=round(float(np.mean([r["gt_arm_l1"] for r in res_c])), 1),
                F_arm_drift_mean=round(float(np.mean(f1_arm_drifts)), 1),
                F_grip_drift_mean=round(float(np.mean(f1_grip_drifts)), 1),
                F_p01_max_J3=round(float(np.max([r["max_J3"] for r in res_f1])), 1),
                F_p05_max_J3=round(float(np.max([r["max_J3"] for r in res_f5])), 1),
                D_arm_drift_mean=round(float(np.mean(d_arm_drifts)), 1),
                D_grip_drift_mean=round(float(np.mean(d_grip_drifts)), 1),
                per_frame_A=[{k: round(r[k], 1) if isinstance(r[k], float) else r[k] for k in ("label", "max_J6", "max_J3")} for r in res_a],
                per_frame_E=[{k: round(r[k], 1) if isinstance(r[k], float) else r[k] for k in ("label", "max_J6", "end_J1")} for r in res_e],
            )
            all_results[name] = summ
            wall = time.perf_counter() - t0
            loss_s = f"{train_info['loss_first_5']:.4f}->{train_info['loss_last_5']:.4f} n={train_info['num_rescue_samples']}" if "loss_first_5" in train_info else "-"
            print(
                f"[{name:20s}] {wall:5.1f}s ({loss_s:21s}) | "
                f"E: arm={summ['E_arm_drift_mean']:4.1f} min_dJ1={summ['E_dJ1_min']:+5.1f} maxJ6={summ['E_max_J6']:6.1f} | "
                f"A: meanJ6={summ['A_aligned_meanJ6']:6.1f} >19={summ['A_gt1900']}/7 >21={summ['A_gt2100']}/7 mis={summ['A_misaligned_J6']:6.1f} | "
                f"C(P01): J6={summ['C_mean_maxJ6']:6.1f} L1={summ['C_j6_l1']:5.1f} | "
                f"F(post): arm={summ['F_arm_drift_mean']:4.1f} p05J3={summ['F_p05_max_J3']:6.1f} | "
                f"D(Clean): arm={summ['D_arm_drift_mean']:4.1f} grip={summ['D_grip_drift_mean']:4.1f}"
            )
    finally:
        restored = post_json(
            "/adapter/mode",
            {"enabled": False, "reset": True, "clear_rescue_dirs": True, "load_path": U03_CKPT, "merge_for_inference": True},
            timeout=60.0,
        )
        h = client.health()
        client.close()
        print("Restored /adapter/mode:", json.dumps(restored))
        print("Final /health:", json.dumps(h))
        assert h["weight_mode"] == "base_only"
        assert h["adapter_enabled"] is False
        assert h["update_count"] == 3
        assert h["rescue_dirs_count"] == 0

    (OUT_DIR / "results.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False))
    print("Saved:", OUT_DIR / "results.json")


if __name__ == "__main__":
    main()
