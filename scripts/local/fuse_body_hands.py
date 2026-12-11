"""Adapt FlowHMR SMPL-H FK `.npz` into our unified `motion_fullbody_v2.npz` contract.

Optionally fuses WiLoR-mini hand observations & locked-camera video priors from a matching
`*_fullbody.npz` (automatically solving the exact Y-axis world yaw offset between GVHMR
and FlowHMR so WiLoR palm/thumb normals align 100% with FlowHMR's world coordinates!).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import numpy as np


def rodrigues(aa: np.ndarray) -> np.ndarray:
    ang = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = np.divide(aa, np.maximum(ang, 1e-8))
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c = np.cos(ang[..., 0])
    s = np.sin(ang[..., 0])
    C = 1.0 - c
    R = np.empty(aa.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = c + x * x * C
    R[..., 0, 1] = x * y * C - z * s
    R[..., 0, 2] = x * z * C + y * s
    R[..., 1, 0] = y * x * C + z * s
    R[..., 1, 1] = c + y * y * C
    R[..., 1, 2] = y * z * C - x * s
    R[..., 2, 0] = z * x * C - y * s
    R[..., 2, 1] = z * y * C + x * s
    R[..., 2, 2] = c + z * z * C
    return R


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
            if ang > 1e-6:
                alt = out[t] / ang * (ang - 2.0 * math.pi)
                if np.linalg.norm(alt - out[t - 1]) < np.linalg.norm(out[t] - out[t - 1]):
                    out[t] = alt
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="BYOMocap — Fuse body FK SMPL-H NPZ with optional WiLoR hand/video-prior NPZ")
    ap.add_argument(
        "--body-npz",
        "--flowhmr-fk",
        dest="flowhmr_fk",
        required=True,
        help="Primary body FK SMPL-H NPZ (e.g. FlowHMR extraction output)",
    )
    ap.add_argument(
        "--hands-npz",
        "--wilor-fullbody",
        dest="wilor_fullbody",
        default=None,
        help="Optional hand & video-prior fullbody NPZ (e.g. WiLoR/GVHMR) to fuse hands and priors",
    )
    ap.add_argument("--out-npz", required=True, help="Output fused fullbody SMPL-H NPZ path")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    fh = np.load(args.flowhmr_fk, allow_pickle=True)
    fh_fps = float(np.asarray(fh["mocap_framerate"]).ravel()[0])

    go_raw = unwrap_axis_angle(np.asarray(fh["global_orient"], dtype=np.float64))
    bp_raw = np.asarray(fh["body_pose"], dtype=np.float64).copy()
    for j in range(bp_raw.shape[1]):
        bp_raw[:, j, :] = unwrap_axis_angle(bp_raw[:, j, :])
    tr_raw = np.asarray(fh["trans"], dtype=np.float64)
    j3_raw = np.asarray(fh["joints_3d"][:, :24, :], dtype=np.float64)
    betas_raw = np.asarray(fh["betas"], dtype=np.float64)

    if args.wilor_fullbody:
        gv = np.load(args.wilor_fullbody, allow_pickle=True)
        T_out = len(gv["global_orient"])
        fps_key = "fps" if "fps" in gv else ("mocap_framerate" if "mocap_framerate" in gv else None)
        fps_out = float(np.asarray(gv[fps_key]).ravel()[0]) if fps_key else fh_fps
    else:
        T_out = len(go_raw)
        fps_out = fh_fps
        gv = None

    go = resample_linear(go_raw, T_out).astype(np.float32)
    bp = resample_linear(bp_raw, T_out).astype(np.float32)
    tr = resample_linear(tr_raw, T_out).astype(np.float32)
    j3 = resample_linear(j3_raw, T_out).astype(np.float32)
    b10 = betas_raw[0, :10] if betas_raw.ndim == 2 else betas_raw[:10]
    betas = np.repeat(b10[None, :].astype(np.float32), T_out, axis=0)

    out_dict = {
        "global_orient": go,
        "body_pose": bp,
        "transl": tr,
        "betas": betas,
        "joints_3d": j3,
        "fps": np.array([fps_out], dtype=np.float32),
    }

    if gv is not None:
        # Compute exact Y-axis world yaw rotation mapping GVHMR world -> FlowHMR world
        R_gv = rodrigues(np.asarray(gv["global_orient"], dtype=np.float64))
        R_fh = rodrigues(go.astype(np.float64))
        fwd_gv = R_gv @ np.array([0.0, 0.0, 1.0])
        fwd_fh = R_fh @ np.array([0.0, 0.0, 1.0])
        yaw_gv = np.arctan2(fwd_gv[:, 0], fwd_gv[:, 2])
        yaw_fh = np.arctan2(fwd_fh[:, 0], fwd_fh[:, 2])
        dyaw = np.arctan2(np.sin(yaw_fh - yaw_gv), np.cos(yaw_fh - yaw_gv))
        dyaw_med = math.atan2(float(np.mean(np.sin(dyaw))), float(np.mean(np.cos(dyaw))))
        ang_err = np.arctan2(np.sin(dyaw - dyaw_med), np.cos(dyaw - dyaw_med))
        R_align = rot_y(dyaw_med)
        print(f"[ADAPT] World Y-yaw offset (GVHMR -> FlowHMR): {math.degrees(dyaw_med):+.2f} deg (circ_std={math.degrees(np.std(ang_err)):.2f} deg)")

        for key in ("palm_normal_world", "thumb_axis_world", "hand_fwd_world"):
            if key in gv:
                vec = np.asarray(gv[key], dtype=np.float64)  # (T, 2, 3)
                rot_v = np.einsum("ij,tsj->tsi", R_align, vec)
                rot_v /= np.maximum(np.linalg.norm(rot_v, axis=-1, keepdims=True), 1e-6)
                out_dict[key] = rot_v.astype(np.float32)
        for key in ("hand_conf", "finger_curl", "video_jump_z_m", "video_staff_pitch_deg"):
            if key in gv:
                out_dict[key] = np.asarray(gv[key])
        if all(k in gv for k in ("cam_K", "cam_R_w2c", "cam_t_w2c", "cam_wh")):
            R_w2c_gv = np.asarray(gv["cam_R_w2c"], dtype=np.float64)
            t_w2c_gv = np.asarray(gv["cam_t_w2c"], dtype=np.float64).reshape(3)
            # Align camera from GVHMR/hands world -> FlowHMR body world: p_fh = R_align @ p_gv + d_t
            # Prefer joints_3d (the exact 3D coordinate space used by extract_wilor_hands solvePnPRansac).
            R_w2c_fh = R_w2c_gv @ R_align.T
            if "joints_3d" in gv and j3.ndim == 3 and j3.shape[1] >= 1:
                j3_gv = np.asarray(gv["joints_3d"], dtype=np.float64)
                if j3_gv.ndim == 3 and j3_gv.shape[1] >= 1:
                    joint_ids = [0, 20, 21] if min(j3.shape[1], j3_gv.shape[1]) > 21 else [0]
                    j3_gv_rs = resample_linear(j3_gv[:, joint_ids, :].reshape(len(j3_gv), -1), T_out).reshape(T_out, len(joint_ids), 3)
                    j3_gv_rot = np.einsum("ij,tkj->tki", R_align, j3_gv_rs)
                    d_t = np.median((j3[:, joint_ids, :].astype(np.float64) - j3_gv_rot).reshape(-1, 3), axis=0)
                else:
                    d_t = np.zeros(3, dtype=np.float64)
            elif "transl" in gv or "trans" in gv:
                tr_gv = np.asarray(gv["transl"] if "transl" in gv else gv["trans"], dtype=np.float64)
                tr_gv_rs = resample_linear(tr_gv, T_out)
                d_t = np.median(tr.astype(np.float64) - (R_align @ tr_gv_rs.T).T, axis=0)
            else:
                d_t = np.zeros(3, dtype=np.float64)
            t_w2c_fh = t_w2c_gv - R_w2c_fh @ d_t
            out_dict["cam_K"] = np.asarray(gv["cam_K"], dtype=np.float32)
            out_dict["cam_R_w2c"] = R_w2c_fh.astype(np.float32)
            out_dict["cam_t_w2c"] = t_w2c_fh.astype(np.float32)
            out_dict["cam_wh"] = np.asarray(gv["cam_wh"], dtype=np.int32).reshape(2)

    out_p = Path(args.out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **out_dict)
    print(f"[ADAPT-OK] Saved {out_p} (T={T_out} @ {fps_out:.1f}fps, keys={sorted(out_dict.keys())})")


if __name__ == "__main__":
    main()
