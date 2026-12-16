"""Adapt raw FlowHMR SMPL-H FK `.npz` (+ optional WiLoR hands `.npz`) to native `CanonicalMotion v3`.

SMPL-22 forward kinematics and joint-index mapping live strictly at this FlowHMR/WiLoR raw input
boundary; the output `.npz` is a validated, skeleton-agnostic 22-joint `CanonicalMotion v3` clip
saved via `motion_contract.save_canonical_motion_v3()`.

When `--hands-npz` is provided, solves the exact Y-axis world yaw offset between the hands/GVHMR
coordinate frame and FlowHMR world space so WiLoR palm/thumb/hand vectors and the virtual source
camera align 100% with FlowHMR's canonical world coordinates.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import math
import os
import sys
from typing import Any

import numpy as np

_FUSE_DIR = os.path.dirname(os.path.abspath(__file__))
if _FUSE_DIR not in sys.path:
    sys.path.insert(0, _FUSE_DIR)

import motion_contract as mc

# ---------------------------------------------------------------------------
# Raw SMPL-22 Input Boundary Constants (Isolated to FlowHMR/WiLoR Ingestion)
# ---------------------------------------------------------------------------

SMPL_TOTAL_JOINTS = 22  # 0=Pelvis + 21 body_pose joints
SMPL_BODY_POSE_JOINTS = 21  # Number of local SMPL body_pose joints excluding pelvis
SMPL_BODY_POSE_FLAT_DIM = 63  # Flattened (21 * 3) axis-angle body_pose dimension
SMPL_WRIST_ANCHOR_IDS: tuple[int, int, int] = (0, 20, 21)  # Pelvis + L/R wrists for camera translation alignment
SMPL_MIN_JOINTS_FOR_WRISTS = 21  # Minimum joint index needed to include L/R wrists (0..21)

UNWRAP_NORM_EPS = 1e-6  # Minimum axis-angle norm before checking 2*pi sign flip
VEC_NORM_EPS = mc.VEC_NORM_EPS  # Unit-vector normalization floor for rotated hand axes
LEGACY_PRIOR_KEYS: tuple[str, ...] = ("video_jump_z_m", "video_staff_pitch_deg")
CAMERA_METADATA_KEYS: tuple[str, ...] = ("cam_K", "cam_R_w2c", "cam_t_w2c", "cam_wh")

# SMPL-22 parent indices: 0=Pelvis, 1..21=body_pose[0..20]
SMPL22_PARENTS: tuple[int, ...] = (
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
)

SMPL_INDEX_TO_CANONICAL: dict[int, str] = {
    0: "hips",
    3: "spine.001",
    6: "spine.002",
    9: "spine.003",
    12: "neck",
    15: "head",
    13: "clavicle.L",
    16: "upper_arm.L",
    18: "forearm.L",
    20: "hand.L",
    14: "clavicle.R",
    17: "upper_arm.R",
    19: "forearm.R",
    21: "hand.R",
    1: "thigh.L",
    4: "shin.L",
    7: "foot.L",
    10: "toe.L",
    2: "thigh.R",
    5: "shin.R",
    8: "foot.R",
    11: "toe.R",
}

CANONICAL_TO_SMPL_INDEX: dict[str, int] = {v: k for k, v in SMPL_INDEX_TO_CANONICAL.items()}


def rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def resample_linear(arr: np.ndarray, t_dst: int) -> np.ndarray:
    t_src = len(arr)
    if t_src == t_dst:
        return arr.copy()
    x_src = np.linspace(0.0, 1.0, t_src)
    x_dst = np.linspace(0.0, 1.0, t_dst)
    flat = arr.reshape(t_src, -1)
    out = np.empty((t_dst, flat.shape[1]), dtype=arr.dtype)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(x_dst, x_src, flat[:, c])
    return out.reshape((t_dst,) + arr.shape[1:])


def unwrap_axis_angle(aa: np.ndarray) -> np.ndarray:
    """Prevent 2*pi sign flips across frames before linear interpolation."""
    out = aa.astype(np.float64).copy()
    for t in range(1, len(out)):
        if np.dot(out[t], out[t - 1]) < 0.0:
            ang = np.linalg.norm(out[t])
            if ang > UNWRAP_NORM_EPS:
                alt = out[t] / ang * (ang - 2.0 * math.pi)
                if np.linalg.norm(alt - out[t - 1]) < np.linalg.norm(out[t] - out[t - 1]):
                    out[t] = alt
    return out


def _normalize_smpl_body_pose(raw_bp: np.ndarray) -> np.ndarray:
    bp = np.asarray(raw_bp, dtype=np.float64)
    if bp.ndim == 2 and bp.shape[1] == SMPL_BODY_POSE_FLAT_DIM:
        return bp.reshape(bp.shape[0], SMPL_BODY_POSE_JOINTS, 3).copy()
    if bp.ndim == 3 and bp.shape[1:] == (SMPL_BODY_POSE_JOINTS, 3):
        return bp.copy()
    raise ValueError(
        f"Expected SMPL body_pose shape (T, {SMPL_BODY_POSE_JOINTS}, 3) or "
        f"(T, {SMPL_BODY_POSE_FLAT_DIM}), got {bp.shape}."
    )


def _smpl22_fk_to_canonical_arrays(
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    joints_3d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run exact SMPL-22 FK and reorder joints into `CANONICAL_JOINT_NAMES` order."""
    go = np.asarray(global_orient, dtype=np.float64)
    bp = _normalize_smpl_body_pose(body_pose)
    j3 = np.asarray(joints_3d, dtype=np.float64)
    T = int(go.shape[0])
    if go.shape != (T, 3):
        raise ValueError(f"Expected global_orient shape (T, 3), got {go.shape}.")
    if bp.shape[0] != T or j3.ndim != 3 or j3.shape[0] != T or j3.shape[1] < SMPL_TOTAL_JOINTS or j3.shape[2] != 3:
        raise ValueError(
            f"SMPL-22 input shape mismatch: global_orient={go.shape}, body_pose={bp.shape}, joints_3d={j3.shape}."
        )

    R_smpl = np.empty((T, SMPL_TOTAL_JOINTS, 3, 3), dtype=np.float64)
    R_smpl[:, 0] = mc.rodrigues_batch(go)
    R_local = mc.rodrigues_batch(bp)
    for j in range(1, SMPL_TOTAL_JOINTS):
        p = SMPL22_PARENTS[j]
        R_smpl[:, j] = np.matmul(R_smpl[:, p], R_local[:, j - 1])

    sel = [CANONICAL_TO_SMPL_INDEX[name] for name in mc.CANONICAL_JOINT_NAMES]
    return R_smpl[:, sel, :, :], j3[:, sel, :]


def fuse_smpl_body_and_hands_to_v3(
    body_data: Mapping[str, Any],
    hands_data: Mapping[str, Any] | None = None,
) -> tuple[mc.CanonicalMotion, tuple[float, float] | None]:
    """Fuse raw FlowHMR SMPL-H body arrays with optional WiLoR hands/camera into `CanonicalMotion v3`.

    Returns `(motion, yaw_diag)` where `yaw_diag = (dyaw_deg, circ_std_deg)` when `hands_data`
    is provided, or `None` for body-only adaptation.
    """
    legacy_body = [k for k in LEGACY_PRIOR_KEYS if k in body_data]
    if legacy_body:
        raise ValueError(
            f"Unsupported legacy prior key(s) {legacy_body} in body NPZ; "
            "use canonical `jump_z_m` / `weapon_pitch_deg` keys."
        )
    if hands_data is not None:
        legacy_hands = [k for k in LEGACY_PRIOR_KEYS if k in hands_data]
        if legacy_hands:
            raise ValueError(
                f"Unsupported legacy prior key(s) {legacy_hands} in hands NPZ; "
                "use canonical `jump_z_m` / `weapon_pitch_deg` keys."
            )

    fps_key_fh = "fps" if "fps" in body_data else ("mocap_framerate" if "mocap_framerate" in body_data else None)
    if fps_key_fh is None:
        raise ValueError("Body SMPL-H NPZ is missing both `fps` and `mocap_framerate`.")
    fh_fps = mc.parse_motion_fps(body_data[fps_key_fh], context="body NPZ")

    go_raw = unwrap_axis_angle(np.asarray(body_data["global_orient"], dtype=np.float64))
    bp_raw = _normalize_smpl_body_pose(body_data["body_pose"])
    for j in range(bp_raw.shape[1]):
        bp_raw[:, j, :] = unwrap_axis_angle(bp_raw[:, j, :])

    if "transl" in body_data:
        tr_raw = np.asarray(body_data["transl"], dtype=np.float64)
    elif "trans" in body_data:
        tr_raw = np.asarray(body_data["trans"], dtype=np.float64)
    else:
        raise ValueError("Body SMPL-H NPZ is missing both `transl` and `trans`.")

    j3_full = np.asarray(body_data["joints_3d"], dtype=np.float64)
    if j3_full.ndim != 3 or j3_full.shape[1] < SMPL_TOTAL_JOINTS or j3_full.shape[2] != 3:
        raise ValueError(f"Expected body joints_3d shape (T, >={SMPL_TOTAL_JOINTS}, 3), got {j3_full.shape}.")
    j3_raw = j3_full[:, :SMPL_TOTAL_JOINTS, :]

    if hands_data is not None:
        if "global_orient" not in hands_data:
            raise ValueError("Hands NPZ must contain `global_orient` for world-yaw alignment.")
        T_out = int(len(hands_data["global_orient"]))
        fps_key = "fps" if "fps" in hands_data else ("mocap_framerate" if "mocap_framerate" in hands_data else None)
        fps_out = mc.parse_motion_fps(hands_data[fps_key], context="hands NPZ") if fps_key else fh_fps
    else:
        T_out = int(len(go_raw))
        fps_out = fh_fps

    go = resample_linear(go_raw, T_out)
    bp = resample_linear(bp_raw, T_out)
    tr = resample_linear(tr_raw, T_out)
    j3 = resample_linear(j3_raw, T_out)

    joint_rot_world, joint_pos_world = _smpl22_fk_to_canonical_arrays(go, bp, j3)

    palm_normal_world: np.ndarray | None = None
    thumb_axis_world: np.ndarray | None = None
    hand_fwd_world: np.ndarray | None = None
    hand_conf: np.ndarray | None = None
    finger_curl: np.ndarray | None = None
    jump_z_m: np.ndarray | None = None
    weapon_pitch_deg: np.ndarray | None = None
    foot_contact_prob: np.ndarray | None = None
    cam_K: np.ndarray | None = None
    cam_R_w2c: np.ndarray | None = None
    cam_t_w2c: np.ndarray | None = None
    cam_wh: tuple[int, int] | None = None
    yaw_diag: tuple[float, float] | None = None

    if hands_data is not None:
        # Compute exact Y-axis world yaw rotation mapping GVHMR/hands world -> FlowHMR world
        R_gv = mc.rodrigues_batch(np.asarray(hands_data["global_orient"], dtype=np.float64))
        R_fh = mc.rodrigues_batch(go)
        fwd_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        fwd_gv = R_gv @ fwd_axis
        fwd_fh = R_fh @ fwd_axis
        yaw_gv = np.arctan2(fwd_gv[:, 0], fwd_gv[:, 2])
        yaw_fh = np.arctan2(fwd_fh[:, 0], fwd_fh[:, 2])
        dyaw = np.arctan2(np.sin(yaw_fh - yaw_gv), np.cos(yaw_fh - yaw_gv))
        dyaw_med = math.atan2(float(np.mean(np.sin(dyaw))), float(np.mean(np.cos(dyaw))))
        ang_err = np.arctan2(np.sin(dyaw - dyaw_med), np.cos(dyaw - dyaw_med))
        R_align = rot_y(dyaw_med)
        yaw_diag = (math.degrees(dyaw_med), math.degrees(float(np.std(ang_err))))

        rotated_vecs: dict[str, np.ndarray] = {}
        for key in ("palm_normal_world", "thumb_axis_world", "hand_fwd_world"):
            if key in hands_data:
                vec = np.asarray(hands_data[key], dtype=np.float64)
                rot_v = np.einsum("ij,tsj->tsi", R_align, vec)
                rot_v /= np.maximum(np.linalg.norm(rot_v, axis=-1, keepdims=True), VEC_NORM_EPS)
                rotated_vecs[key] = rot_v
        palm_normal_world = rotated_vecs.get("palm_normal_world")
        thumb_axis_world = rotated_vecs.get("thumb_axis_world")
        hand_fwd_world = rotated_vecs.get("hand_fwd_world")

        if "hand_conf" in hands_data:
            hand_conf = np.asarray(hands_data["hand_conf"], dtype=np.float64)
        if "finger_curl" in hands_data:
            finger_curl = np.asarray(hands_data["finger_curl"], dtype=np.float64)
        if "jump_z_m" in hands_data:
            jump_z_m = np.asarray(hands_data["jump_z_m"], dtype=np.float64)
        if "weapon_pitch_deg" in hands_data:
            weapon_pitch_deg = np.asarray(hands_data["weapon_pitch_deg"], dtype=np.float64)
        if "foot_contact_prob" in hands_data:
            # Keep raw dtype so `mc.validate_canonical_motion()` rejects boolean arrays fail-closed.
            foot_contact_prob = np.asarray(hands_data["foot_contact_prob"])

        present_cam = [k for k in CAMERA_METADATA_KEYS if k in hands_data]
        if present_cam and len(present_cam) != len(CAMERA_METADATA_KEYS):
            missing_cam = [k for k in CAMERA_METADATA_KEYS if k not in hands_data]
            raise ValueError(
                f"Incomplete virtual camera metadata in hands NPZ: missing {missing_cam} "
                f"(must specify all four of {list(CAMERA_METADATA_KEYS)} or none)."
            )
        if len(present_cam) == len(CAMERA_METADATA_KEYS):
            R_w2c_gv = np.asarray(hands_data["cam_R_w2c"], dtype=np.float64)
            t_w2c_gv = np.asarray(hands_data["cam_t_w2c"], dtype=np.float64).reshape(3)
            # Align camera from GVHMR/hands world -> FlowHMR body world: p_fh = R_align @ p_gv + d_t
            R_w2c_fh = R_w2c_gv @ R_align.T
            if "joints_3d" in hands_data and j3.ndim == 3 and j3.shape[1] >= 1:
                j3_gv = np.asarray(hands_data["joints_3d"], dtype=np.float64)
                if j3_gv.ndim == 3 and j3_gv.shape[1] >= 1:
                    joint_ids = (
                        list(SMPL_WRIST_ANCHOR_IDS)
                        if min(j3.shape[1], j3_gv.shape[1]) > SMPL_MIN_JOINTS_FOR_WRISTS
                        else [0]
                    )
                    j3_gv_rs = resample_linear(
                        j3_gv[:, joint_ids, :].reshape(len(j3_gv), -1), T_out
                    ).reshape(T_out, len(joint_ids), 3)
                    j3_gv_rot = np.einsum("ij,tkj->tki", R_align, j3_gv_rs)
                    d_t = np.median((j3[:, joint_ids, :] - j3_gv_rot).reshape(-1, 3), axis=0)
                else:
                    d_t = np.zeros(3, dtype=np.float64)
            elif "transl" in hands_data or "trans" in hands_data:
                tr_gv = np.asarray(
                    hands_data["transl"] if "transl" in hands_data else hands_data["trans"],
                    dtype=np.float64,
                )
                tr_gv_rs = resample_linear(tr_gv, T_out)
                d_t = np.median(tr - (R_align @ tr_gv_rs.T).T, axis=0)
            else:
                d_t = np.zeros(3, dtype=np.float64)
            t_w2c_fh = t_w2c_gv - R_w2c_fh @ d_t
            cam_K = np.asarray(hands_data["cam_K"], dtype=np.float64)
            cam_R_w2c = R_w2c_fh
            cam_t_w2c = t_w2c_fh
            cam_wh = mc.parse_cam_wh(hands_data["cam_wh"], context="hands_npz")

    has_hands = hands_data is not None and (palm_normal_world is not None or hand_conf is not None)
    motion = mc.CanonicalMotion(
        joint_names=mc.CANONICAL_JOINT_NAMES,
        joint_rot_world=joint_rot_world,
        joint_pos_world=joint_pos_world,
        root_transl=tr,
        fps=fps_out,
        schema_version=mc.SCHEMA_VERSION,
        backend="flowhmr_wilor" if has_hands else "flowhmr",
        source_skeleton="smplh",
        license_tier="research_noncommercial",
        palm_normal_world=palm_normal_world,
        thumb_axis_world=thumb_axis_world,
        hand_fwd_world=hand_fwd_world,
        hand_conf=hand_conf,
        finger_curl=finger_curl,
        jump_z_m=jump_z_m,
        weapon_pitch_deg=weapon_pitch_deg,
        foot_contact_prob=foot_contact_prob,
        cam_K=cam_K,
        cam_R_w2c=cam_R_w2c,
        cam_t_w2c=cam_t_w2c,
        cam_wh=cam_wh,
    )
    mc.validate_canonical_motion(motion)
    if motion.foot_contact_prob is not None:
        motion.foot_contact_prob = np.asarray(motion.foot_contact_prob, dtype=np.float64)
    return motion, yaw_diag


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="BYOMocap — Fuse raw SMPL-H body FK NPZ with optional WiLoR hands NPZ into CanonicalMotion v3"
    )
    ap.add_argument(
        "--body-npz",
        required=True,
        help="Primary raw SMPL-H body FK NPZ (e.g. FlowHMR extraction output)",
    )
    ap.add_argument(
        "--hands-npz",
        default=None,
        help="Optional hand & camera/prior NPZ (e.g. WiLoR/GVHMR) to align and fuse into CanonicalMotion v3",
    )
    ap.add_argument("--out-npz", required=True, help="Output CanonicalMotion v3 `.npz` path")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    with np.load(args.body_npz, allow_pickle=False) as fh_npz:
        body_data = {k: fh_npz[k] for k in fh_npz.files}

    hands_data: dict[str, Any] | None = None
    if args.hands_npz:
        with np.load(args.hands_npz, allow_pickle=False) as gv_npz:
            hands_data = {k: gv_npz[k] for k in gv_npz.files}

    motion, yaw_diag = fuse_smpl_body_and_hands_to_v3(body_data, hands_data)
    if yaw_diag is not None:
        print(
            f"[ADAPT] World Y-yaw offset (GVHMR -> FlowHMR): "
            f"{yaw_diag[0]:+.2f} deg (circ_std={yaw_diag[1]:.2f} deg)"
        )

    out_p = mc.save_canonical_motion_v3(motion, args.out_npz)
    print(
        f"[ADAPT-OK] Saved CanonicalMotion v{motion.schema_version} -> {out_p} "
        f"(T={motion.num_frames}, J={motion.num_joints} @ {motion.fps:.1f}fps, backend={motion.backend})"
    )


if __name__ == "__main__":
    main()
