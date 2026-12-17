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
OUT_DIR = ROOT / "outputs/diag_u03_ablation_20261214"
CLEAN_ROOT = OUT_DIR / "cleaned"
sys.path.insert(0, str(ROOT / "outputs/nexarm_u03_eval_20261214"))
import support as s  # noqa: E402

U03_CKPT = "/home/kaisang/GuardAdapt/checkpoints/nexarm_arm_c_adapters/ood1342_Dplus_session_20261214_173336_544931_trial_P08_u03.pt"

RAW_3 = [
    str(ROOT / "outputs/online_D_1342_20261214/session_20261214_171033_450958/trial_P03"),
    str(ROOT / "outputs/online_D_u01_plus_20261214/session_20261214_173336_544931/trial_P03"),
    str(ROOT / "outputs/online_D_u01_plus_20261214/session_20261214_173336_544931/trial_P08"),
]
EXTRA_2 = [
    str(ROOT / "outputs/handoff_frozen_1342_20261214/session_20261214_164113_112072/trial_P03"),
    str(ROOT / "outputs/online_D_1342_20261214/session_20261214_171033_450958/trial_P08"),
]


def post_json(path: str, payload: dict, timeout: float = 180.0) -> dict:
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


def find_first_close_idx(rows: list[dict]) -> int:
    human = [r for r in rows if r.get("control_mode") == "human"]
    for idx, r in enumerate(human):
        if float(r["safe_act"][5]) > 1700.0:
            return idx
    raise RuntimeError("No grasp closing found in human segment")


def build_cleaned_episode(src_dir: Path, dst_name: str, pre_context: int = 20) -> str:
    dst_dir = CLEAN_ROOT / dst_name
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True)
    os.symlink(src_dir / "frames", dst_dir / "frames")
    shutil.copy2(src_dir / "meta.json", dst_dir / "meta.json")

    rows = [json.loads(l) for l in (src_dir / "trajectory.jsonl").read_text().splitlines() if l.strip()]
    hum_indices = [i for i, r in enumerate(rows) if r.get("control_mode") == "human"]
    hum_rows = [rows[i] for i in hum_indices]
    i_close = None
    for idx, r in enumerate(hum_rows):
        if float(r["safe_act"][5]) > 1700.0:
            i_close = idx
            break
    assert i_close is not None
    keep_start = max(0, i_close - pre_context)

    for k, row_idx in enumerate(hum_indices):
        if k < keep_start:
            rows[row_idx]["control_mode"] = "pre_trimmed"

    with (dst_dir / "trajectory.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    kept = [rows[i] for i in hum_indices[keep_start:]]
    n_open = sum(1 for r in kept if float(r["safe_act"][5]) <= 1700.0)
    n_closed = sum(1 for r in kept if float(r["safe_act"][5]) > 1700.0)
    print(
        f"Cleaned {dst_name:18s}: raw_human={len(hum_rows):3d} -> kept={len(kept):3d} "
        f"(trimmed={keep_start:3d}, i_close={i_close:3d} step={hum_rows[i_close]['step']:3d}) "
        f"open={n_open:3d} closed={n_closed:3d} ({100.0*n_closed/len(kept):.1f}% closed)"
    )
    return str(dst_dir)


def load_frame(ep_dir: Path, step: int, with_gt_chunk: bool = False) -> dict:
    rows = [json.loads(l) for l in (ep_dir / "trajectory.jsonl").read_text().splitlines() if l.strip()]
    rec = rows[step]
    assert int(rec["step"]) == step, f"Step mismatch at {ep_dir} {step}: got {rec['step']}"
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
    CLEAN_ROOT.mkdir(parents=True, exist_ok=True)
    clean_names = ["u01_P03", "u02_P03", "u03_P08", "extra_hf_P03", "extra_D_P08"]
    cleaned_paths = [build_cleaned_episode(Path(src), nm) for src, nm in zip(RAW_3 + EXTRA_2, clean_names)]
    CLEAN_3 = cleaned_paths[:3]
    CLEAN_5 = cleaned_paths

    # Group A: Stalled OOD eval handle frames (8 frames)
    eval_sess = ROOT / "outputs/ood_pairs_U03_1342_20261214/session_20261214_175651_307919"
    group_a = (
        [load_frame(eval_sess / "trial_02_P08_U03", st) for st in (150, 250, 300, 400)]
        + [load_frame(eval_sess / "trial_03_P05_U03", st) for st in (200, 300, 400)]
        + [load_frame(eval_sess / "trial_04_P05_Base", 250)]
    )

    # Group B: Training grasp-onset frames (3 frames with GT chunks)
    group_b = []
    for src in RAW_3:
        ep = Path(src)
        rows = [json.loads(l) for l in (ep / "trajectory.jsonl").read_text().splitlines() if l.strip()]
        hum = [r for r in rows if r.get("control_mode") == "human"]
        ic = find_first_close_idx(rows)
        step_ic = int(hum[ic]["step"])
        group_b.append(load_frame(ep, step_ic, with_gt_chunk=True))

    # Group C: Held-out OOD P01 grasp-onset frames (2 frames with GT chunks)
    p01_ep = ROOT / "outputs/handoff_frozen_1342_20261214/session_20261214_164113_112072/trial_P01"
    p01_rows = [json.loads(l) for l in (p01_ep / "trajectory.jsonl").read_text().splitlines() if l.strip()]
    p01_hum = [r for r in p01_rows if r.get("control_mode") == "human"]
    p01_ic = find_first_close_idx(p01_rows)
    p01_step = int(p01_hum[p01_ic]["step"])
    print(f"Held-out P01 grasp onset at step {p01_step}")
    group_c = [
        load_frame(p01_ep, p01_step, with_gt_chunk=True),
        load_frame(p01_ep, p01_step - 5, with_gt_chunk=True),
    ]

    # Group D: Clean R2 full-task anti-forgetting (6 frames)
    clean_ep = None
    for cand in sorted((ROOT / "outputs/clean_pairs_r2_ep08_20261214_122540").glob("clean_ep*")):
        mp = cand / "meta.json"
        if mp.exists() and json.loads(mp.read_text()).get("outcome") == "success":
            clean_ep = cand
            break
    if clean_ep is None:
        clean_ep = sorted((ROOT / "outputs/clean_pairs_r2_ep08_20261214_122540").glob("clean_ep*"))[0]
    print(f"Clean R2 ref episode: {clean_ep.name}")
    group_d = [load_frame(clean_ep, st) for st in (0, 80, 150, 260, 380, 480)]

    client = s.PolicyHTTPClient("http://127.0.0.1:8765", timeout_s=30.0)
    print("Initial /health:", json.dumps(client.health()))

    conditions = [
        ("Base", dict(kind="mode", enabled=False, merge_for_inference=True)),
        ("U03_existing", dict(kind="mode", enabled=True, load_path=U03_CKPT, merge_for_inference=True)),
        ("A1_raw3_s30_lr1e4_aw2", dict(kind="adapt", rescue_dirs=RAW_3, steps=30, sup_count=8, anchor_count=4, anchor_weight=2.0, micro=4, lr=1e-4, stride=2, min_chunk_len=5, trim_still=True, trim_start_steps=0, include_policy_tail=False, reset_lora=True, accumulate=False, seed=0, save_tag="diag_ablation_A1_raw3_s30_lr1e4_aw2")),
        ("A2_raw3_s50_lr1e4_aw1", dict(kind="adapt", rescue_dirs=RAW_3, steps=50, sup_count=8, anchor_count=4, anchor_weight=1.0, micro=4, lr=1e-4, stride=2, min_chunk_len=5, trim_still=True, trim_start_steps=0, include_policy_tail=False, reset_lora=True, accumulate=False, seed=0, save_tag="diag_ablation_A2_raw3_s50_lr1e4_aw1")),
        ("A3_clean3_s30_lr1e4_aw1", dict(kind="adapt", rescue_dirs=CLEAN_3, steps=30, sup_count=8, anchor_count=4, anchor_weight=1.0, micro=4, lr=1e-4, stride=2, min_chunk_len=5, trim_still=True, trim_start_steps=0, include_policy_tail=False, reset_lora=True, accumulate=False, seed=0, save_tag="diag_ablation_A3_clean3_s30_lr1e4_aw1")),
        ("A4_clean3_s50_lr1e4_aw1", dict(kind="adapt", rescue_dirs=CLEAN_3, steps=50, sup_count=8, anchor_count=4, anchor_weight=1.0, micro=4, lr=1e-4, stride=2, min_chunk_len=5, trim_still=True, trim_start_steps=0, include_policy_tail=False, reset_lora=True, accumulate=False, seed=0, save_tag="diag_ablation_A4_clean3_s50_lr1e4_aw1")),
        ("A5_clean3_s50_lr2e4_aw05", dict(kind="adapt", rescue_dirs=CLEAN_3, steps=50, sup_count=8, anchor_count=4, anchor_weight=0.5, micro=4, lr=2e-4, stride=2, min_chunk_len=5, trim_still=True, trim_start_steps=0, include_policy_tail=False, reset_lora=True, accumulate=False, seed=0, save_tag="diag_ablation_A5_clean3_s50_lr2e4_aw05")),
        ("A6_clean5_s50_lr1e4_aw1", dict(kind="adapt", rescue_dirs=CLEAN_5, steps=50, sup_count=8, anchor_count=4, anchor_weight=1.0, micro=4, lr=1e-4, stride=2, min_chunk_len=5, trim_still=True, trim_start_steps=0, include_policy_tail=False, reset_lora=True, accumulate=False, seed=0, save_tag="diag_ablation_A6_clean5_s50_lr1e4_aw1")),
    ]

    all_results = {}
    base_d_chunks = None

    try:
        for name, spec in conditions:
            t0 = time.perf_counter()
            train_info = {}
            if spec["kind"] == "mode":
                payload = {k: v for k, v in spec.items() if k != "kind"}
                mode_res = post_json("/adapter/mode", payload, timeout=60.0)
                train_info = dict(mode=mode_res)
            else:
                payload = {k: v for k, v in spec.items() if k != "kind"}
                res = post_json("/adapt", payload, timeout=180.0)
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
                        end_J6=float(chunk[-1, 5]),
                        dJ3=float(chunk[-1, 2] - fr["state"][2]),
                        jump=float(np.max(np.abs(chunk[0, :5] - fr["state"][:5]))),
                        chunk=chunk.tolist(),
                    )
                    if fr["gt"] is not None:
                        rec["gt_j6_l1"] = float(np.mean(np.abs(chunk[:, 5] - fr["gt"][:, 5])))
                        rec["gt_arm_l1"] = float(np.mean(np.abs(chunk[:, :5] - fr["gt"][:, :5])))
                    out.append(rec)
                return out

            res_a = run_group(group_a)
            res_b = run_group(group_b)
            res_c = run_group(group_c)
            res_d = run_group(group_d)

            if name == "Base":
                base_d_chunks = [np.asarray(r["chunk"], dtype=np.float32) for r in res_d]

            arm_drifts = []
            grip_drifts = []
            for r, bch in zip(res_d, base_d_chunks):
                ch = np.asarray(r["chunk"], dtype=np.float32)
                arm_drifts.append(float(np.mean(np.abs(ch[:, :5] - bch[:, :5]))))
                grip_drifts.append(float(np.mean(np.abs(ch[:, 5] - bch[:, 5]))))

            summary = dict(
                train=train_info,
                A_mean_maxJ6=round(float(np.mean([r["max_J6"] for r in res_a])), 1),
                A_max_maxJ6=round(float(np.max([r["max_J6"] for r in res_a])), 1),
                A_gt1900=sum(1 for r in res_a if r["max_J6"] > 1900),
                A_gt2100=sum(1 for r in res_a if r["max_J6"] > 2100),
                A_mean_dJ3=round(float(np.mean([r["dJ3"] for r in res_a])), 1),
                A_max_jump=round(float(np.max([r["jump"] for r in res_a])), 1),
                B_mean_maxJ6=round(float(np.mean([r["max_J6"] for r in res_b])), 1),
                B_j6_l1=round(float(np.mean([r["gt_j6_l1"] for r in res_b])), 1),
                B_arm_l1=round(float(np.mean([r["gt_arm_l1"] for r in res_b])), 1),
                C_mean_maxJ6=round(float(np.mean([r["max_J6"] for r in res_c])), 1),
                C_j6_l1=round(float(np.mean([r["gt_j6_l1"] for r in res_c])), 1),
                C_arm_l1=round(float(np.mean([r["gt_arm_l1"] for r in res_c])), 1),
                D_arm_drift_mean=round(float(np.mean(arm_drifts)), 1),
                D_arm_drift_max=round(float(np.max(arm_drifts)), 1),
                D_grip_drift_mean=round(float(np.mean(grip_drifts)), 1),
                D_grip_drift_max=round(float(np.max(grip_drifts)), 1),
                per_frame_A=[{k: round(r[k], 1) if isinstance(r[k], float) else r[k] for k in ("label", "max_J6", "end_J6", "dJ3", "jump")} for r in res_a],
                per_frame_C=[{k: round(r[k], 1) if isinstance(r[k], float) else r[k] for k in ("label", "max_J6", "end_J6", "dJ3", "gt_j6_l1", "gt_arm_l1")} for r in res_c],
            )
            all_results[name] = summary
            wall = time.perf_counter() - t0
            loss_s = (
                f"{train_info['loss_first_5']:.4f}->{train_info['loss_last_5']:.4f} n={train_info['num_rescue_samples']}"
                if "loss_first_5" in train_info
                else "-"
            )
            print(
                f"[{name:24s}] {wall:5.1f}s loss=({loss_s:21s}) | "
                f"A: meanJ6={summary['A_mean_maxJ6']:6.1f} max={summary['A_max_maxJ6']:6.1f} >1900={summary['A_gt1900']}/8 >2100={summary['A_gt2100']}/8 dJ3={summary['A_mean_dJ3']:+6.1f} | "
                f"B(train): J6={summary['B_mean_maxJ6']:6.1f} L1={summary['B_j6_l1']:5.1f} | "
                f"C(P01): J6={summary['C_mean_maxJ6']:6.1f} L1={summary['C_j6_l1']:5.1f} | "
                f"D(Clean): arm={summary['D_arm_drift_mean']:4.1f}/{summary['D_arm_drift_max']:4.1f} grip={summary['D_grip_drift_mean']:4.1f}"
            )
    finally:
        restored = post_json(
            "/adapter/mode",
            {
                "enabled": False,
                "reset": True,
                "clear_rescue_dirs": True,
                "load_path": U03_CKPT,
                "merge_for_inference": True,
            },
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
