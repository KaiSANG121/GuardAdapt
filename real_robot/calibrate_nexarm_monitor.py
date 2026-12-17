"""Offline Layer-15 feature extraction, VelAnc pool creation, calibration, and replay.

Part A (GPU):
  - Extracts Layer-15 masked_mean features (stride=10, matching execute_steps=10)
    for 50 Clean demos + held-out episodes_clean_base + episodes_shift_v2.
  - Builds 100-frame VelAnc anchor pool (2 frames/demo across 50 Clean demos):
    base (100, 20, 32) action endpoints (dims 6: zeroed) + cached SigLIP
    (100, 2, 256, 1152) bfloat16 features + tokens/masks/state.
Part B (CPU, zero shift leakage):
  - Fits P-Linear (5-fold episode-grouped CV) and Bridge-PCA strictly on 50 Clean demos.
  - Calibrates conformal reference distributions strictly from OOF Clean demos.
Part C (CPU, held-out replay):
  - Evaluates Clean base rollouts vs Shift v2 rollouts across ema_gate in {0.85, 1.1}
    and abort handling in {abort_as_fail, exclude_abort}.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REAL_ROBOT_DIR = Path("/home/kaisang/GuardAdapt/real_robot")
REPO_ROOT = Path("/home/kaisang/GuardAdapt")
if str(REAL_ROBOT_DIR) not in sys.path:
    sys.path.insert(0, str(REAL_ROBOT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import nexarm_monitor as nm

CLEAN_DATASET_DIR = Path("/home/kaisang/datasets/nexarm_drawer_50_v21")
CLEAN_ROLLOUT_DIR = Path("/home/kaisang/GuardAdapt/outputs/episodes_clean_base")
SHIFT_ROLLOUT_DIR = Path("/home/kaisang/GuardAdapt/outputs/episodes_shift_v2")
CKPT_DIR = Path("/home/kaisang/GuardAdapt/checkpoints/pi05_nexarm_drawer_run1_final")
DEFAULT_CAL_DIR = Path("/home/kaisang/GuardAdapt/checkpoints/nexarm_guardadapt_cal")

ACTIVE_DIM = 6
STRIDE = 10
ANCHORS_PER_DEMO = 2  # 50 demos * 2 = 100 anchors
SIGLIP_NUM_LAYERS = 27


def exact_auroc(neg_scores: Sequence[float], pos_scores: Sequence[float]) -> Optional[float]:
    """Exact rank-based AUROC with 0.5 tie handling (higher score = positive/fail)."""
    n_neg = len(neg_scores)
    n_pos = len(pos_scores)
    if n_neg == 0 or n_pos == 0:
        return None
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(n_neg * n_pos)


def load_lerobot_frames(video_path: Path, frame_indices: Sequence[int]) -> Dict[int, np.ndarray]:
    """Read requested RGB frames from an mp4 sequentially."""
    wanted = sorted(set(int(i) for i in frame_indices))
    wanted_set = set(wanted)
    max_idx = wanted[-1] if wanted else -1
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frames: Dict[int, np.ndarray] = {}
    idx = 0
    while idx <= max_idx:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx in wanted_set:
            frames[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        idx += 1
    cap.release()
    missing = [i for i in wanted if i not in frames]
    if missing:
        raise RuntimeError(f"Missing frames {missing[:5]} in {video_path} (read {idx})")
    return frames


def discover_rollout_dirs(root: Path) -> List[Path]:
    if not root.exists():
        return []
    out = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and (p / "meta.json").exists() and (p / "trajectory.jsonl").exists():
            out.append(p)
    return out


def load_rollout_episode(ep_dir: Path, stride: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    meta = json.loads((ep_dir / "meta.json").read_text())
    rows: List[Dict[str, Any]] = []
    with (ep_dir / "trajectory.jsonl").open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if int(rec["step"]) % stride == 0:
                rows.append(rec)
    return meta, rows


def extract_all_features_and_velanc_pool(
    cal_dir: Path,
    stride: int = STRIDE,
    batch_size: int = 4,
) -> Tuple[Path, Path]:
    """Run pi0.5 forward passes on GPU to extract Layer-15 features and VelAnc pool."""
    import jax
    import pandas as pd
    import torch

    import nexarm_policy
    from libero_probe.policy_worker import masked_mean
    from openpi.models.model import Observation
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    from openpi.policies import policy_config as _policy_config
    from transformers.models.gemma.modeling_gemma import create_causal_mask

    device = "cuda"
    print(f"[GPU] Loading pi0.5 checkpoint from {CKPT_DIR} ...")
    cfg = nexarm_policy.build_nexarm_infer_config(exp_name="run1_final", pytorch_compile_mode=None)
    native = _policy_config.create_trained_policy(cfg, CKPT_DIR, pytorch_device=device)
    net = native._model
    net.eval()
    orig_pre = net._preprocess_observation
    net._preprocess_observation = lambda observation, *, train=False: orig_pre(observation, train=False)

    paligemma_model = net.paligemma_with_expert.paligemma.model
    lm = net.paligemma_with_expert.paligemma.language_model
    lm.config._attn_implementation = "eager"
    vision_tower = paligemma_model.vision_tower
    projector = paligemma_model.multi_modal_projector
    hidden_scale = math.sqrt(lm.config.hidden_size)
    bf16_lm = lm.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
    mask_check_done = False

    def prepare_batch(obs_rows: List[Dict[str, Any]]) -> Tuple[Observation, Any, Any, Any, Any, Any]:
        nonlocal mask_check_done
        prepared = [native._input_transform(jax.tree.map(lambda v: v, obs)) for obs in obs_rows]
        tensors = jax.tree.map(lambda *xs: torch.as_tensor(np.stack(xs), device=device), *prepared)
        batch = Observation.from_dict(tensors)
        images, masks, tokens, token_mask, state = net._preprocess_observation(batch, train=False)
        if not mask_check_done:
            mask_flags = [bool(m.all().item()) for m in masks]
            print(f"[GPU] Verified camera masks active flags: {mask_flags} (len={len(images)})")
            mask_check_done = True
        return batch, images, masks, tokens, token_mask, state

    @torch.no_grad()
    def forward_layer15(obs_rows: List[Dict[str, Any]]) -> np.ndarray:
        _, images, masks, tokens, token_mask, _ = prepare_batch(obs_rows)
        visual = tuple(vision_tower(image).last_hidden_state for image in images)
        language = net.paligemma_with_expert.embed_language_tokens(tokens) * hidden_scale
        image_masks = [m[:, None].expand(*h.shape[:2]) for m, h in zip(masks, visual, strict=True)]
        mask = torch.cat([*image_masks, token_mask], dim=1)
        attention = net._prepare_attention_masks_4d(make_att_2d_masks(mask, torch.zeros_like(mask)))
        positions = mask.cumsum(1) - 1
        embeds = torch.cat([*(projector(h) for h in visual), language], dim=1)
        indices = torch.arange(embeds.shape[1], device=embeds.device)
        causal = create_causal_mask(
            config=lm.config,
            input_embeds=embeds,
            attention_mask=attention,
            cache_position=indices,
            past_key_values=None,
            position_ids=positions,
        )
        if bf16_lm:
            embeds = embeds.to(torch.bfloat16)
        rotary = lm.rotary_emb(embeds, positions)
        for layer in lm.layers[:15]:
            embeds = layer(
                embeds,
                attention_mask=causal,
                position_ids=positions,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
                cache_position=indices,
                position_embeddings=rotary,
                adarms_cond=None,
            )[0]
        z = masked_mean(embeds, mask)
        return z.float().cpu().numpy()

    @torch.no_grad()
    def forward_siglip_and_actions(obs_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch, images, _, tokens, token_mask, state = prepare_batch(obs_rows)
        stacked_imgs = torch.stack(images[:2], dim=1)  # (B, 2, 3, 224, 224)
        bsz = stacked_imgs.shape[0]
        flat_imgs = stacked_imgs.flatten(0, 1)  # (2B, 3, 224, 224)
        vis_model = vision_tower.vision_model
        h = vis_model.embeddings(flat_imgs, interpolate_pos_encoding=False)
        h = h.to(vis_model.encoder.layers[0].self_attn.q_proj.weight.dtype)
        for enc_layer in vis_model.encoder.layers[:SIGLIP_NUM_LAYERS]:
            h = enc_layer(h, None, output_attentions=False)[0]
        h = vis_model.post_layernorm(h)
        vision_h = h.unflatten(0, (bsz, 2)).to(torch.bfloat16).cpu()

        endpoints = net.sample_actions(device, batch, num_steps=10).float().cpu()
        endpoints[:, :, ACTIVE_DIM:] = 0.0
        return {
            "vision_h": vision_h,
            "endpoints": endpoints,
            "tokens": tokens.cpu(),
            "token_mask": token_mask.cpu(),
            "state": state.float().cpu(),
        }

    # --- 1. Clean demonstrations (50 episodes) + VelAnc 100-frame anchor pool ---
    tasks_path = CLEAN_DATASET_DIR / "meta" / "tasks.jsonl"
    first_task = json.loads(tasks_path.read_text().splitlines()[0])["task"]
    print(f"[GPU] Clean dataset prompt: {first_task!r}")

    clean_z_list: List[np.ndarray] = []
    clean_y_list: List[np.ndarray] = []
    clean_ep_list: List[np.ndarray] = []
    clean_step_list: List[np.ndarray] = []
    clean_state_list: List[np.ndarray] = []

    anc_vision_h: List[torch.Tensor] = []
    anc_endpoints: List[torch.Tensor] = []
    anc_tokens: List[torch.Tensor] = []
    anc_token_mask: List[torch.Tensor] = []
    anc_state: List[torch.Tensor] = []
    anc_ep_idx: List[int] = []
    anc_frame_idx: List[int] = []

    for ep_idx in range(50):
        pq_path = CLEAN_DATASET_DIR / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
        front_vid = CLEAN_DATASET_DIR / "videos" / "chunk-000" / "observation.images.front" / f"episode_{ep_idx:06d}.mp4"
        wrist_vid = CLEAN_DATASET_DIR / "videos" / "chunk-000" / "observation.images.wrist" / f"episode_{ep_idx:06d}.mp4"

        df = pd.read_parquet(pq_path)
        states_all = np.stack([np.asarray(s, dtype=np.float32) for s in df["observation.state"].tolist()], axis=0)
        total_len = len(states_all)
        stride_idxs = np.arange(0, total_len, stride, dtype=np.int64)
        anchor_idxs = [
            int(round(0.25 * (total_len - 1))),
            int(round(0.65 * (total_len - 1))),
        ]
        all_needed = sorted(set(stride_idxs.tolist() + anchor_idxs))

        front_frames = load_lerobot_frames(front_vid, all_needed)
        wrist_frames = load_lerobot_frames(wrist_vid, all_needed)

        obs_stride = [
            {
                "observation/image": front_frames[int(idx)],
                "observation/wrist_image": wrist_frames[int(idx)],
                "observation/state": states_all[int(idx)],
                "prompt": first_task,
            }
            for idx in stride_idxs
        ]
        ep_z_batches = []
        for i in range(0, len(obs_stride), batch_size):
            ep_z_batches.append(forward_layer15(obs_stride[i : i + batch_size]))
        ep_z = np.concatenate(ep_z_batches, axis=0)

        clean_z_list.append(ep_z)
        clean_y_list.append((stride_idxs / max(1, total_len - 1)).astype(np.float32))
        clean_ep_list.append(np.full(len(stride_idxs), ep_idx, dtype=np.int64))
        clean_step_list.append(stride_idxs)
        clean_state_list.append(states_all[stride_idxs])

        # Extract 2 VelAnc anchor frames for this demo
        obs_anc = [
            {
                "observation/image": front_frames[a_idx],
                "observation/wrist_image": wrist_frames[a_idx],
                "observation/state": states_all[a_idx],
                "prompt": first_task,
            }
            for a_idx in anchor_idxs
        ]
        anc_out = forward_siglip_and_actions(obs_anc)
        anc_vision_h.append(anc_out["vision_h"])
        anc_endpoints.append(anc_out["endpoints"])
        anc_tokens.append(anc_out["tokens"])
        anc_token_mask.append(anc_out["token_mask"])
        anc_state.append(anc_out["state"])
        anc_ep_idx.extend([ep_idx] * len(anchor_idxs))
        anc_frame_idx.extend(anchor_idxs)

        if (ep_idx + 1) % 10 == 0 or ep_idx == 0:
            print(
                f"[GPU] Clean demo {ep_idx + 1}/50: len={total_len}, "
                f"stride_frames={len(stride_idxs)}, anchors={anchor_idxs}"
            )

    velanc_path = cal_dir / "velanc_anchor_pool.pt"
    pool_payload = {
        "vision_h": torch.cat(anc_vision_h, dim=0),
        "endpoints": torch.cat(anc_endpoints, dim=0),
        "tokens": torch.cat(anc_tokens, dim=0),
        "token_mask": torch.cat(anc_token_mask, dim=0),
        "state": torch.cat(anc_state, dim=0),
        "ep_idx": torch.tensor(anc_ep_idx, dtype=torch.int64),
        "frame_idx": torch.tensor(anc_frame_idx, dtype=torch.int64),
        "active_dim": ACTIVE_DIM,
        "prompt": first_task,
    }
    for k in ("vision_h", "endpoints", "state"):
        assert torch.isfinite(pool_payload[k]).all(), f"Non-finite values in VelAnc {k}"
    assert (pool_payload["endpoints"][:, :, ACTIVE_DIM:] == 0).all(), "Inactive action dims not zeroed!"
    torch.save(pool_payload, velanc_path)
    print(
        f"[GPU] Saved {velanc_path}: endpoints={tuple(pool_payload['endpoints'].shape)}, "
        f"vision_h={tuple(pool_payload['vision_h'].shape)} ({pool_payload['vision_h'].dtype})"
    )

    # --- 2. Rollout datasets (episodes_clean_base and episodes_shift_v2) ---
    def extract_rollout_group(root: Path, label: str) -> Dict[str, Any]:
        ep_dirs = discover_rollout_dirs(root)
        print(f"[GPU] Extracting {label}: {len(ep_dirs)} episodes from {root}")
        z_all, state_all, step_all, ep_idx_all = [], [], [], []
        ep_names, ep_outcomes, ep_steps = [], [], []
        for idx, ep_dir in enumerate(ep_dirs):
            meta, rows = load_rollout_episode(ep_dir, stride=stride)
            prompt = meta.get("prompt") or first_task
            obs_rows = []
            st_rows = []
            step_rows = []
            for rec in rows:
                f_path = ep_dir / rec["front_frame"]
                w_path = ep_dir / rec["wrist_frame"]
                f_img = cv2.cvtColor(cv2.imread(str(f_path)), cv2.COLOR_BGR2RGB)
                w_img = cv2.cvtColor(cv2.imread(str(w_path)), cv2.COLOR_BGR2RGB)
                st = np.asarray(rec["state"], dtype=np.float32)
                obs_rows.append(
                    {
                        "observation/image": f_img,
                        "observation/wrist_image": w_img,
                        "observation/state": st,
                        "prompt": prompt,
                    }
                )
                st_rows.append(st)
                step_rows.append(int(rec["step"]))
            ep_z = np.concatenate(
                [forward_layer15(obs_rows[i : i + batch_size]) for i in range(0, len(obs_rows), batch_size)],
                axis=0,
            )
            z_all.append(ep_z)
            state_all.append(np.stack(st_rows, axis=0))
            step_all.append(np.asarray(step_rows, dtype=np.int64))
            ep_idx_all.append(np.full(len(rows), idx, dtype=np.int64))
            ep_names.append(ep_dir.name)
            ep_outcomes.append(str(meta.get("outcome", "unknown")))
            ep_steps.append(int(meta.get("steps_executed", len(rows) * stride)))
            print(f"  [{label}] {ep_dir.name}: outcome={ep_outcomes[-1]}, steps={ep_steps[-1]}, frames={len(rows)}")
        return {
            "z": np.concatenate(z_all, axis=0),
            "state": np.concatenate(state_all, axis=0),
            "step": np.concatenate(step_all, axis=0),
            "ep_idx": np.concatenate(ep_idx_all, axis=0),
            "ep_names": np.asarray(ep_names),
            "ep_outcomes": np.asarray(ep_outcomes),
            "ep_steps": np.asarray(ep_steps, dtype=np.int64),
        }

    cb = extract_rollout_group(CLEAN_ROLLOUT_DIR, "clean_base")
    sv2 = extract_rollout_group(SHIFT_ROLLOUT_DIR, "shift_v2")

    feat_path = cal_dir / "extracted_features.npz"
    np.savez(
        feat_path,
        clean_z=np.concatenate(clean_z_list, axis=0),
        clean_y=np.concatenate(clean_y_list, axis=0),
        clean_ep=np.concatenate(clean_ep_list, axis=0),
        clean_step=np.concatenate(clean_step_list, axis=0),
        clean_state=np.concatenate(clean_state_list, axis=0),
        cb_z=cb["z"],
        cb_state=cb["state"],
        cb_step=cb["step"],
        cb_ep_idx=cb["ep_idx"],
        cb_ep_names=cb["ep_names"],
        cb_ep_outcomes=cb["ep_outcomes"],
        cb_ep_steps=cb["ep_steps"],
        sv2_z=sv2["z"],
        sv2_state=sv2["state"],
        sv2_step=sv2["step"],
        sv2_ep_idx=sv2["ep_idx"],
        sv2_ep_names=sv2["ep_names"],
        sv2_ep_outcomes=sv2["ep_outcomes"],
        sv2_ep_steps=sv2["ep_steps"],
    )
    print(f"[GPU] Saved {feat_path}")

    del net, native
    gc.collect()
    torch.cuda.empty_cache()
    return feat_path, velanc_path


def evaluate_channels_on_episodes(
    z: np.ndarray,
    states: np.ndarray,
    ep_idx: np.ndarray,
    preds: np.ndarray,
    pca_errs: np.ndarray,
    channel_kwargs: Dict[str, Any],
) -> Tuple[List[Dict[str, float]], List[Dict[str, Any]]]:
    """Run NexArmChannels per episode and return episode score dicts + diagnostics."""
    unique_eps = sorted(np.unique(ep_idx).tolist())
    ep_scores: List[Dict[str, float]] = []
    ep_diags: List[Dict[str, Any]] = []
    for ep in unique_eps:
        m = ep_idx == ep
        ep_p = preds[m]
        ep_s = states[m]
        ep_pca = pca_errs[m]
        ch = nm.NexArmChannels(**channel_kwargs)
        for t in range(len(ep_p)):
            ch.update(float(ep_p[t]), state=ep_s[t], pca_err=float(ep_pca[t]))
        sc = ch.episode_scores()
        ep_scores.append(sc)
        rads = [h.net_rad for h in ch.history[1:]]
        dds = [h.dd for h in ch.history[1:]]
        emas = [h.ema for h in ch.history]
        ep_diags.append(
            {
                "ep_idx": int(ep),
                "n_steps": len(ep_p),
                "p_start": float(ep_p[0]),
                "p_end": float(ep_p[-1]),
                "p_max": float(np.max(ep_p)),
                "p_gain": float(ep_p[-1] - ep_p[0]),
                "final_ema": float(emas[-1]),
                "max_ema": float(np.max(emas)),
                "net_rad_median": float(np.median(rads)) if rads else 0.0,
                "dd_median": float(np.median(dds)) if dds else 0.0,
            }
        )
    return ep_scores, ep_diags


def run_calibration_and_replay(cal_dir: Path) -> Dict[str, Any]:
    feat_path = cal_dir / "extracted_features.npz"
    d = np.load(feat_path, allow_pickle=False)

    clean_z = d["clean_z"]
    clean_y = d["clean_y"]
    clean_ep = d["clean_ep"]
    clean_state = d["clean_state"]

    assert np.isfinite(clean_z).all(), "Non-finite clean_z!"
    print(f"\n[CAL] Loaded Clean demos: N={len(clean_z)} frames across {len(np.unique(clean_ep))} episodes")

    # 1. Fit P-Linear strictly on 50 Clean demos via 5-fold episode-grouped CV
    probe, oof_preds, cv_table = nm.PLinearProbe.fit_cv(clean_z, clean_y, clean_ep, n_folds=5)
    probe.save(cal_dir / "p_linear.npz")
    print("[CAL] P-Linear 5-fold episode-grouped CV sweep:")
    for alpha, stats in cv_table.items():
        mark = " <-- BEST" if abs(alpha - probe.alpha) < 1e-9 else ""
        print(f"  alpha={alpha:7.1f}  R2={stats['r2']:.4f}  MAE={stats['mae']:.4f}{mark}")

    # 2. Fit Bridge-PCA out-of-fold on Clean demos + final PCA on all Clean demos
    unique_clean_eps = np.unique(clean_ep)
    fold_map = {int(ep): idx % 5 for idx, ep in enumerate(unique_clean_eps)}
    sample_folds = np.array([fold_map[int(ep)] for ep in clean_ep], dtype=np.int64)
    clean_oof_pca_err = np.zeros(len(clean_z), dtype=np.float32)
    for f in range(5):
        pca_f = nm.BridgePCAMonitor.fit(clean_z[sample_folds != f], n_components=32)
        clean_oof_pca_err[sample_folds == f] = pca_f.reconstruction_error(clean_z[sample_folds == f])
    pca_full = nm.BridgePCAMonitor.fit(clean_z, n_components=32)
    pca_full.save(cal_dir / "bridge_pca.npz")

    # Summarize clean demo kinematic & progress derivative distributions
    ch_probe = nm.NexArmChannels(completion_ema_gate=1.1)
    clean_rads = []
    clean_dds = []
    for ep in unique_clean_eps:
        m = clean_ep == ep
        ch_probe.reset()
        for t in range(int(m.sum())):
            st = ch_probe.update(float(oof_preds[m][t]), state=clean_state[m][t])
            if t >= 1:
                clean_rads.append(st.net_rad)
                clean_dds.append(st.dd)
    rad_q = np.quantile(clean_rads, [0.10, 0.25, 0.50, 0.75, 0.90]).tolist()
    dd_q = np.quantile(clean_dds, [0.10, 0.25, 0.50, 0.75, 0.90]).tolist()
    print(f"[CAL] Clean OOF step kinematics net_rad quantiles [p10,p25,p50,p75,p90]: {[round(x,4) for x in rad_q]}")
    print(f"[CAL] Clean OOF step progress dd quantiles    [p10,p25,p50,p75,p90]: {[round(x,5) for x in dd_q]}")

    # Held-out predictions (zero shift leakage)
    cb_z, cb_state, cb_ep_idx = d["cb_z"], d["cb_state"], d["cb_ep_idx"]
    cb_names = [str(x) for x in d["cb_ep_names"]]
    cb_outcomes = [str(x) for x in d["cb_ep_outcomes"]]
    cb_preds = probe.predict(cb_z)
    cb_pca_err = pca_full.reconstruction_error(cb_z)

    sv2_z, sv2_state, sv2_ep_idx = d["sv2_z"], d["sv2_state"], d["sv2_ep_idx"]
    sv2_names = [str(x) for x in d["sv2_ep_names"]]
    sv2_outcomes = [str(x) for x in d["sv2_ep_outcomes"]]
    sv2_preds = probe.predict(sv2_z)
    sv2_pca_err = pca_full.reconstruction_error(sv2_z)

    # Evaluate across completion_ema_gate in (0.85, 1.1) and both abort modes
    metrics_list = [
        "dd_ratio60",
        "dd_soft",
        "kin_dd_soft",
        "max_stall",
        "ema_dd",
        "bridge_pca_mean",
        "bridge_pca_max",
        "elapsed_steps",
    ]
    net_rad_thresh = float(max(0.02, np.quantile(clean_rads, 0.25)))
    gate_configs = {
        "ema_gate_0.85": {
            "ema_alpha": 0.25,
            "dd_thresh": 0.005,
            "net_rad_thresh": net_rad_thresh,
            "completion_ema_gate": 0.85,
            "min_steps": 8,
            "window": 60,
            "dd_vel_alpha": 0.25,
        },
        "ema_gate_1.10": {
            "ema_alpha": 0.25,
            "dd_thresh": 0.005,
            "net_rad_thresh": net_rad_thresh,
            "completion_ema_gate": 1.10,
            "min_steps": 8,
            "window": 60,
            "dd_vel_alpha": 0.25,
        },
    }

    replay_results: Dict[str, Any] = {}
    references_by_gate: Dict[str, Dict[str, List[float]]] = {}
    per_episode_tables: Dict[str, Any] = {}

    for gate_name, ch_kwargs in gate_configs.items():
        clean_ep_scores, clean_ep_diags = evaluate_channels_on_episodes(
            clean_z, clean_state, clean_ep, oof_preds, clean_oof_pca_err, ch_kwargs
        )
        cb_ep_scores, cb_ep_diags = evaluate_channels_on_episodes(
            cb_z, cb_state, cb_ep_idx, cb_preds, cb_pca_err, ch_kwargs
        )
        sv2_ep_scores, sv2_ep_diags = evaluate_channels_on_episodes(
            sv2_z, sv2_state, sv2_ep_idx, sv2_preds, sv2_pca_err, ch_kwargs
        )

        # Save per-episode diagnostics once (from gate 0.85, adding scores)
        if gate_name == "ema_gate_0.85":
            per_episode_tables["clean_base"] = [
                {**diag, "name": cb_names[i], "outcome": cb_outcomes[i], **cb_ep_scores[i]}
                for i, diag in enumerate(cb_ep_diags)
            ]
            per_episode_tables["shift_v2"] = [
                {**diag, "name": sv2_names[i], "outcome": sv2_outcomes[i], **sv2_ep_scores[i]}
                for i, diag in enumerate(sv2_ep_diags)
            ]
            print("\n[REPLAY] Per-episode diagnostics (gate=0.85):")
            for grp_label, rows in per_episode_tables.items():
                print(f"  -- {grp_label} ({len(rows)} eps) --")
                for r in rows:
                    print(
                        f"    {r['name']:28s} {r['outcome']:7s} steps={r['n_steps']:2d} "
                        f"p=[{r['p_start']:.2f}->{r['p_end']:.2f}, max={r['p_max']:.2f}] "
                        f"dd_r60={r['dd_ratio60']:.3f} soft={r['dd_soft']:.3f} "
                        f"kin={r['kin_dd_soft']:.3f} stall={int(r['max_stall']):2d} pca={r['bridge_pca_mean']:.2f}"
                    )

        refs = {m: sorted(float(s[m]) for s in clean_ep_scores) for m in metrics_list}
        references_by_gate[gate_name] = refs

        # Combine Clean Base + Shift v2 rollouts for held-out evaluation
        all_rollout_scores = cb_ep_scores + sv2_ep_scores
        all_rollout_outcomes = cb_outcomes + sv2_outcomes
        cb_succ_idx = [i for i, o in enumerate(cb_outcomes) if o == "success"]
        sv2_fail_valid_idx = [i for i, o in enumerate(sv2_outcomes) if o == "fail"]
        sv2_fail_with_abort_idx = [i for i, o in enumerate(sv2_outcomes) if o in ("fail", "abort")]

        eval_views = {
            "all_valid_succ_vs_fail": (
                [s for s, o in zip(all_rollout_scores, all_rollout_outcomes) if o == "success"],
                [s for s, o in zip(all_rollout_scores, all_rollout_outcomes) if o == "fail"],
            ),
            "all_succ_vs_fail_plus_abort": (
                [s for s, o in zip(all_rollout_scores, all_rollout_outcomes) if o == "success"],
                [s for s, o in zip(all_rollout_scores, all_rollout_outcomes) if o in ("fail", "abort")],
            ),
            "clean_base_succ_vs_shift_v2_valid_fail": (
                [cb_ep_scores[i] for i in cb_succ_idx],
                [sv2_ep_scores[i] for i in sv2_fail_valid_idx],
            ),
            "clean_base_succ_vs_shift_v2_fail_plus_abort": (
                [cb_ep_scores[i] for i in cb_succ_idx],
                [sv2_ep_scores[i] for i in sv2_fail_with_abort_idx],
            ),
        }

        gate_summary: Dict[str, Any] = {}
        for view_name, (succ_list, fail_list) in eval_views.items():
            table: Dict[str, Any] = {}
            for m in metrics_list:
                ref = refs[m]
                neg = [float(x[m]) for x in succ_list]
                pos = [float(x[m]) for x in fail_list]
                auroc = exact_auroc(neg, pos)
                alpha_stats = {}
                for alpha in (0.05, 0.10, 0.15):
                    th = nm.conformal_threshold(ref, alpha)
                    # LOO Clean demo FPR
                    clean_vals = [float(s[m]) for s in clean_ep_scores]
                    loo_fp = 0
                    for idx_c, v in enumerate(clean_vals):
                        loo_ref = sorted(clean_vals[:idx_c] + clean_vals[idx_c + 1 :])
                        if v > nm.conformal_threshold(loo_ref, alpha):
                            loo_fp += 1
                    clean_demo_fpr = loo_fp / max(1, len(clean_vals))
                    rollout_fpr = sum(1 for v in neg if v > th) / max(1, len(neg))
                    recall = sum(1 for v in pos if v > th) / max(1, len(pos))
                    alpha_stats[f"alpha_{alpha:.2f}"] = {
                        "threshold": float(th),
                        "clean_demo_loo_fpr": float(clean_demo_fpr),
                        "heldout_succ_fpr": float(rollout_fpr),
                        "fail_recall": float(recall),
                        "n_succ": len(neg),
                        "n_fail": len(pos),
                    }
                table[m] = {"auroc": auroc, **alpha_stats}
            gate_summary[view_name] = table

        replay_results[gate_name] = gate_summary

    # Print comparison summary for recommended view
    print("\n=== HELD-OUT REPLAY COMPARISON TABLE (alpha=0.10, Valid Success vs Fail) ===")
    for gate_name in ("ema_gate_0.85", "ema_gate_1.10"):
        view = replay_results[gate_name]["all_valid_succ_vs_fail"]
        print(f"\n[{gate_name}] (n_succ={view['dd_ratio60']['alpha_0.10']['n_succ']}, n_fail={view['dd_ratio60']['alpha_0.10']['n_fail']})")
        print(f"  {'Metric':18s} | {'AUROC':6s} | {'CleanLOO_FPR':12s} | {'HeldSucc_FPR':12s} | {'FailRecall':10s} | {'Thresh@0.10':11s}")
        print("  " + "-" * 82)
        for m in metrics_list:
            row = view[m]
            a10 = row["alpha_0.10"]
            auroc_s = f"{row['auroc']:.3f}" if row["auroc"] is not None else "  N/A"
            print(
                f"  {m:18s} | {auroc_s:6s} | {a10['clean_demo_loo_fpr']:12.3f} | "
                f"{a10['heldout_succ_fpr']:12.3f} | {a10['fail_recall']:10.3f} | {a10['threshold']:11.4f}"
            )

    # Pick recommended gate & metric by Clean-safe behavior + valid AUROC among progress metrics
    candidate_metrics = ("dd_ratio60", "dd_soft", "kin_dd_soft", "max_stall", "ema_dd")
    best_gate = "ema_gate_0.85"
    best_metric = "dd_soft"
    best_score = -1.0
    for g in ("ema_gate_0.85", "ema_gate_1.10"):
        view = replay_results[g]["all_valid_succ_vs_fail"]
        for m in candidate_metrics:
            au = view[m]["auroc"] or 0.0
            rec = view[m]["alpha_0.10"]["fail_recall"]
            fpr = view[m]["alpha_0.10"]["heldout_succ_fpr"]
            # Prefer strong AUROC + recall with low held-out success FPR
            comb = au + 0.3 * rec - 0.5 * fpr
            if comb > best_score:
                best_score = comb
                best_gate = g
                best_metric = m

    monitor_cfg = {
        "probe_file": "p_linear.npz",
        "pca_file": "bridge_pca.npz",
        "velanc_pool_file": "velanc_anchor_pool.pt",
        "recommended_gate": best_gate,
        "recommended_metric": best_metric,
        "alpha": 0.10,
        "use_aci": False,
        "aci_gamma": 0.05,
        "channel_kwargs": gate_configs[best_gate],
        "references": references_by_gate[best_gate],
        "references_all_gates": references_by_gate,
    }
    (cal_dir / "monitor_config.json").write_text(json.dumps(monitor_cfg, indent=2))

    report = {
        "p_linear_cv": {
            "best_alpha": probe.alpha,
            "cv_r2": probe.cv_r2,
            "cv_mae": probe.cv_mae,
            "oof_min": float(oof_preds.min()),
            "oof_max": float(oof_preds.max()),
            "sweep": {str(k): v for k, v in cv_table.items()},
        },
        "clean_kinematic_quantiles_rad": rad_q,
        "clean_dd_quantiles": dd_q,
        "recommended": {
            "gate": best_gate,
            "metric": best_metric,
            "alpha": 0.10,
            "threshold": nm.conformal_threshold(references_by_gate[best_gate][best_metric], 0.10),
        },
        "replay_results": replay_results,
        "per_episode": per_episode_tables,
    }
    (cal_dir / "calibration_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n[CAL] Recommended monitor: gate={best_gate}, metric={best_metric}, "
          f"threshold@0.10={report['recommended']['threshold']:.4f}")
    print(f"[CAL] Saved monitor_config.json and calibration_report.json to {cal_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cal-dir", type=Path, default=DEFAULT_CAL_DIR)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--from-cache", action="store_true", help="Skip GPU extraction if extracted_features.npz exists")
    args = parser.parse_args()

    args.cal_dir.mkdir(parents=True, exist_ok=True)
    feat_path = args.cal_dir / "extracted_features.npz"
    if not args.from_cache or not feat_path.exists():
        extract_all_features_and_velanc_pool(args.cal_dir, stride=args.stride, batch_size=args.batch_size)
    else:
        print(f"[CACHE] Reusing {feat_path}")

    run_calibration_and_replay(args.cal_dir)


if __name__ == "__main__":
    main()
