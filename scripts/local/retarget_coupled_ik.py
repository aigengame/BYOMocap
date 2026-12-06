"""BYOMocap — Decoupled Weapon-Arc & Timing Coupled-IK Retargeter (`retarget_coupled_ik.py`).

Solves the 3 structural bottlenecks of monocular mocap for armed game characters:
  1. Breaks monocular lever-arm error (`~2.1m weapon / 0.3m grip`):
     Extracts authentic human body kinematics (pelvis, grounded legs, spine twist, head)
     from FlowHMR + WiLoR while stabilizing `CTRL-weapon` (6-DOF) onto the action's
     gameplay attack plane and solving closed-loop 2-bone analytical arm/leg IK.
  2. Supports Slow-Mo Video -> Game-Feel Timing Compression (`timing_knots`):
     Takes crisp `0.5x` slow-motion AI/self-filmed videos (zero motion blur!) and remaps
     time non-linearly (deliberate anticipation -> explosive strike -> brief hold -> recovery).
  3. Built-in Gate-4 Dual-Gate Scorecard verification (`validate_motion.evaluate_action`)
     enforcing BOTH Biomechanics (G2/G3) AND Gameplay Action Contract (G1).
"""
import argparse
import json
import math
import os
import sys
import numpy as np
import bpy
from mathutils import Vector, Matrix

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ik_core as base
import ik_core as rg
import validate_motion as g4


def build_timing_sample_grid(src_len: int, target_frames: int, timing_knots=None) -> np.ndarray:
    """Map target frame indices [0..target_frames-1] -> continuous source frame indices [0..src_len-1].
    `timing_knots`: list of [dst_norm, src_norm] pairs, e.g. [[0.0,0.0], [0.35,0.28], [0.58,0.72], [1.0,1.0]]
    for classic game animation pacing (deliberate anticipation -> explosive cleave -> follow-through!)."""
    dst_u = np.linspace(0.0, 1.0, target_frames)
    if not timing_knots or len(timing_knots) < 2:
        src_u = dst_u
    else:
        kd = np.array([k[0] for k in timing_knots], dtype=np.float64)
        ks = np.array([k[1] for k in timing_knots], dtype=np.float64)
        src_u = np.interp(dst_u, kd, ks)
        if target_frames >= 12:
            s_sm = rg.gaussian_smooth_1d(src_u[:, None], sigma=1.4)[:, 0]
            s_sm[0] = src_u[0]; s_sm[-1] = src_u[-1]
            src_u = np.maximum.accumulate(np.clip(s_sm, 0.0, 1.0))
    return src_u * max(src_len - 1, 1)


def resample_array_at_grid(arr: np.ndarray, grid: np.ndarray) -> np.ndarray:
    src_idx = np.arange(len(arr), dtype=np.float64)
    flat = arr.reshape(len(arr), -1)
    out = np.empty((len(grid), flat.shape[1]), dtype=np.float64)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(grid, src_idx, flat[:, c])
    return out.reshape((len(grid),) + arr.shape[1:])


def stabilize_weapon_axis_planar(raw_dirs: np.ndarray, max_pitch_deg: float = 14.0,
                                 smooth_sigma: float = 2.2) -> np.ndarray:
    """Break the 7x monocular lever-arm error:
    Smooth horizontal azimuth cleanly (unwrapped) and clamp elevation smoothly to `[-max_pitch_deg, +max_pitch_deg]`
    so monocular wrist depth noise NEVER turns a horizontal sweep into a vertical flagpole!"""
    n = len(raw_dirs)
    az = np.zeros(n, dtype=np.float64)
    el = np.zeros(n, dtype=np.float64)
    for t in range(n):
        v = raw_dirs[t]
        h = math.hypot(v[0], v[1])
        az[t] = math.atan2(v[0], -v[1]) if h > 1e-4 else (az[t - 1] if t > 0 else 0.0)
        el[t] = math.atan2(v[2], max(h, 1e-4))
    az_unw = np.unwrap(az)
    az_sm = rg.gaussian_smooth_1d(az_unw, sigma=smooth_sigma)
    el_sm = rg.gaussian_smooth_1d(el, sigma=max(smooth_sigma, 2.5))
    max_el = math.radians(max_pitch_deg)
    # Soft tanh clamp preserves subtle natural tilt while hard-bounding elevation!
    el_clamped = max_el * np.tanh(el_sm / max(max_el * 1.4, 1e-4))

    out = np.zeros((n, 3), dtype=np.float64)
    for t in range(n):
        ce = math.cos(el_clamped[t])
        out[t, 0] = ce * math.sin(az_sm[t])
        out[t, 1] = -ce * math.cos(az_sm[t])
        out[t, 2] = math.sin(el_clamped[t])
    return out


def compute_smooth_clavicle_world_rot(arm, side: str, hand_target_w: Vector) -> Matrix:
    """Singularity-free anatomical clavicle elevation (0°..20° upward shrug) in world space.
    Setting `CTRL-clavicle.{side}` to this world rotation AFTER arm IK cancels any ±180°
    Euler flip in `MCH-clavicle_auto.{side}` when arms sweep straight overhead!"""
    mw = arm.matrix_world
    pb_sp = arm.pose.bones["CTRL-spine.003"]
    R_sp = (mw @ pb_sp.matrix).to_3x3()
    rest_rel = arm.data.bones["CTRL-spine.003"].matrix_local.inverted() @ arm.data.bones[f"DEF-clavicle.{side}"].matrix_local
    R_clav_neutral = (R_sp @ rest_rel.to_3x3())

    # Elevation ratio based on how high hand_target_w is above neutral shoulder height
    S_ref = mw @ pb_sp.tail
    dz = hand_target_w.z - S_ref.z
    u = max(0.0, min(1.0, (dz + 0.04) / 0.48))
    shrug_deg = 20.0 * (u * u * (3.0 - 2.0 * u))
    # Rotate around chest forward axis (-Y local of spine.003 -> world chest forward)
    R_sp_rest = (mw @ arm.data.bones["CTRL-spine.003"].matrix_local).to_3x3()
    ch_fwd_w = (R_sp @ (R_sp_rest.transposed() @ Vector((0.0, -1.0, 0.0)))).normalized()
    # Verified right-hand rule around -Y (ch_fwd_w):
    #   +angle lifts L (+X) shoulder UP (+Z); -angle lifts R (-X) shoulder UP (+Z)!
    sgn = +1.0 if side == "L" else -1.0
    R_shrug = Matrix.Rotation(math.radians(shrug_deg * sgn), 3, ch_fwd_w)
    return R_shrug @ R_clav_neutral


def retarget_decoupled_action(arm, cfg: dict, M_align, sole_offsets, grip_r, grip_l, ctrl_names):
    """Retarget a GVHMR `.npz` clip with Decoupled Weapon-Arc stabilization & Game Timing."""
    action_name = cfg["action"]
    npz_path = cfg["npz"]
    if not os.path.isabs(npz_path):
        npz_path = os.path.abspath(npz_path)
    data = np.load(npz_path)

    src_fps = float(data["fps"][0])
    go_all = data["global_orient"]
    bp_all = data["body_pose"]
    tr_all = data["transl"]
    j3_all = data["joints_3d"]
    N_all = len(go_all)

    if "t_start" in cfg and "t_end" in cfg:
        i0 = max(0, min(N_all - 2, int(round(cfg["t_start"] * src_fps))))
        i1 = max(i0 + 2, min(N_all - 1, int(round(cfg["t_end"] * src_fps))))
    else:
        i0 = max(0, int(cfg.get("f_start", 0)))
        i1 = min(N_all - 1, int(cfg.get("f_end", N_all - 1)))

    sigma = float(cfg.get("smooth_sigma", 1.2))
    go_w = rg.gaussian_smooth_1d(go_all[i0 : i1 + 1], sigma=sigma)
    bp_w = rg.gaussian_smooth_1d(bp_all[i0 : i1 + 1], sigma=sigma)
    tr_w = rg.gaussian_smooth_1d(tr_all[i0 : i1 + 1], sigma=sigma)

    target_frames = int(cfg.get("target_frames", 47))
    if bool(cfg.get("ping_pong_loop", False)):
        u = np.linspace(0.0, 1.0, target_frames, dtype=np.float64)
        # Smooth C1 cosine ping-pong (0 -> 1 -> 0) so frame[0] == frame[-1] for seamless LOOP_LINEAR!
        src_u = 0.5 * (1.0 - np.cos(2.0 * math.pi * u))
        grid = src_u * max(len(go_w) - 1, 1)
    else:
        grid = build_timing_sample_grid(len(go_w), target_frames, cfg.get("timing_knots"))
    go = resample_array_at_grid(go_w, grid)
    bp = resample_array_at_grid(bp_w, grid)
    tr = resample_array_at_grid(tr_w, grid)
    j3_w = rg.gaussian_smooth_1d(j3_all[i0 : i1 + 1], sigma=sigma)
    j3 = resample_array_at_grid(j3_w, grid)

    # Optional WiLoR / Hand-Pose Observation Stream (unified `motion_fullbody_v2.npz` contract!)
    has_hands = ("palm_normal_world" in data) and ("thumb_axis_world" in data) and bool(cfg.get("use_hand_obs", True))
    if has_hands:
        h_palm_gv = resample_array_at_grid(data["palm_normal_world"][i0 : i1 + 1], grid)   # (T, 2, 3) [L, R]
        h_thumb_gv = resample_array_at_grid(data["thumb_axis_world"][i0 : i1 + 1], grid)   # (T, 2, 3) [L, R]
        h_conf = resample_array_at_grid(data["hand_conf"][i0 : i1 + 1], grid)              # (T, 2)
        h_curl = resample_array_at_grid(data["finger_curl"][i0 : i1 + 1], grid) if "finger_curl" in data else None
    else:
        h_palm_gv = h_thumb_gv = h_conf = h_curl = None

    # Optional locked-camera video priors (airborne silhouette height & rigid staff sagittal cleave pitch)
    vid_jump_z = (
        resample_array_at_grid(data["video_jump_z_m"][i0 : i1 + 1], grid)
        if "video_jump_z_m" in data and bool(cfg.get("use_video_jump", False))
        else None
    )
    vid_pitch_deg = (
        resample_array_at_grid(data["video_staff_pitch_deg"][i0 : i1 + 1], grid)
        if "video_staff_pitch_deg" in data and bool(cfg.get("use_video_pitch", False))
        else None
    )

    smpl_hip_y = float(np.median(j3_all[:, 0, 1]))
    smpl_ank_y = float(np.median(np.minimum(j3_all[:, 7, 1], j3_all[:, 8, 1])))
    mw = arm.matrix_world
    ws_hip_z = (mw @ arm.data.bones["DEF-hips"].head_local).z
    ws_ank_z = (mw @ arm.data.bones["DEF-foot.L"].head_local).z
    leg_ratio = (ws_hip_z - ws_ank_z) / max(smpl_hip_y - smpl_ank_y, 0.35)

    yaw_deg = cfg.get("yaw_deg", None)
    if yaw_deg is None:
        # Auto-align median pelvis forward across the middle 60% of the clip to dead-forward -Y!
        fwd_acc = Vector((0.0, 0.0, 0.0))
        for t in range(target_frames // 5, max(target_frames // 5 + 1, (4 * target_frames) // 5)):
            R0 = rg.R_GV2BL @ rg.axis_angle_to_mat3(go[t]) @ rg.R_GV2BL_T
            fwd = R0 @ Vector((0.0, -1.0, 0.0))
            fwd.z = 0.0
            if fwd.length > 1e-4:
                fwd_acc += fwd.normalized()
        yaw_deg = -math.degrees(math.atan2(fwd_acc.x, -fwd_acc.y))
    R_yaw = Matrix.Rotation(math.radians(float(yaw_deg)), 3, 'Z')

    root_bl = [R_yaw @ (rg.R_GV2BL @ Vector((float(tr[t, 0]), float(tr[t, 1]), float(tr[t, 2])))) for t in range(target_frames)]
    xy_origin = Vector((root_bl[0].x, root_bl[0].y, 0.0))
    xy_scale = float(cfg.get("xy_motion_scale", 0.35))
    z_base_smpl = float(np.percentile([p.z for p in root_bl], 12))
    hips_rest_pos = mw @ arm.data.bones["CTRL-hips"].head_local

    # Pass 1: Apply real-human body prior to measure grounding + live wrists & elbows
    if arm.animation_data is None:
        arm.animation_data_create()
    base.reset_all_ctrl_bones(arm)
    arm.animation_data.action = None
    sole_zs = []
    mocap_frames = []
    for t in range(target_frames):
        R_bl = rg.build_smpl_global_rots_bl(go[t], bp[t], R_yaw)
        dp_xy = (Vector((root_bl[t].x, root_bl[t].y, 0.0)) - xy_origin) * leg_ratio * xy_scale
        dp_z = (root_bl[t].z - z_base_smpl) * leg_ratio
        h_world = hips_rest_pos + Vector((dp_xy.x, dp_xy.y, dp_z))
        base.set_pose_bone_world_transform(arm, arm.pose.bones["CTRL-hips"], h_world, R_bl[0] @ M_align["CTRL-hips"])
        for sj, bn in rg.BODY_MAP[1:]:
            base.set_pose_bone_world_rot(arm, arm.pose.bones[bn], R_bl[sj] @ M_align[bn])
        for side in ("L", "R"):
            arm.pose.bones[f"CTRL-forearm.{side}"].rotation_euler.y = 0.0
            arm.pose.bones[f"CTRL-clavicle.{side}"].rotation_euler = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()

        zl = (mw @ arm.pose.bones["DEF-foot.L"].head).z - sole_offsets["L"]
        zr = (mw @ arm.pose.bones["DEF-foot.R"].head).z - sole_offsets["R"]
        sole_zs.append(min(zl, zr))

        mocap_frames.append({
            "R_bl": R_bl, "h_world": h_world,
            "C_ch": (mw @ arm.pose.bones["DEF-spine.002"].head).copy(),
            "S_r": (mw @ arm.pose.bones["DEF-upper_arm.R"].head).copy(),
            "E_r": (mw @ arm.pose.bones["DEF-forearm.R"].head).copy(),
            "W_r": (mw @ arm.pose.bones["DEF-hand.R"].head).copy(),
            "S_l": (mw @ arm.pose.bones["DEF-upper_arm.L"].head).copy(),
            "E_l": (mw @ arm.pose.bones["DEF-forearm.L"].head).copy(),
            "W_l": (mw @ arm.pose.bones["DEF-hand.L"].head).copy(),
        })

    dz_gnd = 0.002 - float(np.percentile(sole_zs, 10))

    # Weapon Trajectory Decoupling
    front_hand = cfg.get("front_hand", "L")
    weapon_mode = cfg.get("weapon_mode", "monocular_planar_fit")
    min_sep = float(cfg.get("min_sep", 0.28))
    max_sep = float(cfg.get("max_sep", 0.56))
    raw_dirs = np.zeros((target_frames, 3), dtype=np.float64)
    raw_seps = np.zeros(target_frames, dtype=np.float64)
    raw_poles_r = np.zeros((target_frames, 3), dtype=np.float64)
    raw_poles_l = np.zeros((target_frames, 3), dtype=np.float64)
    ch_fwds = np.zeros((target_frames, 3), dtype=np.float64)

    for t, mf in enumerate(mocap_frames):
        v_lr = mf["S_l"] - mf["S_r"]
        cf = Vector((v_lr.x, v_lr.y, 0.0)).cross(Vector((0.0, 0.0, 1.0)))
        cf = cf.normalized() if cf.length > 1e-4 else Vector((0.0, -1.0, 0.0))
        ch_fwds[t] = np.array(cf)

        d = (mf["W_l"] - mf["W_r"]) if front_hand == "L" else (mf["W_r"] - mf["W_l"])
        raw_seps[t] = max(min_sep, min(max_sep, d.length))
        if weapon_mode == "torso_whip_staff":
            az_ch = math.atan2(cf.x, -cf.y)
            d_xy = Vector((d.x, d.y, 0.0))
            az_raw = math.atan2(d_xy.x, -d_xy.y) if d_xy.length > 0.05 else az_ch
            base_ang = math.radians(float(cfg.get("staff_chest_angle_deg", -80.0 if front_hand == "R" else +80.0)))
            whip_raw = (az_raw - (az_ch + base_ang) + math.pi) % (2.0 * math.pi) - math.pi
            whip_gain = float(cfg.get("whip_gain", 0.55))
            whip_max = math.radians(float(cfg.get("whip_max_deg", 22.0)))
            whip = max(-whip_max, min(whip_max, whip_raw * whip_gain))
            az_staff = az_ch + base_ang + whip
            elev_rad = math.radians(float(cfg.get("staff_elev_deg", -2.0)))
            ce = math.cos(elev_rad)
            raw_dirs[t] = np.array([ce * math.sin(az_staff), -ce * math.cos(az_staff), math.sin(elev_rad)])
            raw_seps[t] = float(cfg.get("hand_sep", 0.38))
            Rb = Matrix.Rotation(az_ch, 3, 'Z')
            raw_poles_r[t] = np.array(Rb @ Vector((-0.65, 0.40, -0.65)))
            raw_poles_l[t] = np.array(Rb @ Vector((+0.65, 0.40, -0.65)))
        elif weapon_mode == "thrust_linear_staff":
            # Straight spear thrust along character forward attack axis (0, -1, 0), immune to monocular wrist-overlap yaw drift!
            p_rad = math.radians(float(cfg.get("thrust_pitch_deg", -1.5)))
            raw_dirs[t] = np.array([0.0, -math.cos(p_rad), math.sin(p_rad)])
            pr = mf["E_r"] - mf["S_r"].lerp(mf["W_r"], 0.5)
            pl = mf["E_l"] - mf["S_l"].lerp(mf["W_l"], 0.5)
            raw_poles_r[t] = np.array(pr) if pr.length > 0.025 else (raw_poles_r[t - 1] if t > 0 else np.array([-0.6, 0.3, -0.7]))
            raw_poles_l[t] = np.array(pl) if pl.length > 0.025 else (raw_poles_l[t - 1] if t > 0 else np.array([+0.6, 0.3, -0.7]))
        elif weapon_mode == "leap_sagittal_cleave" and vid_pitch_deg is not None:
            # 220-deg vertical sagittal overhead cleave arc directly from locked-camera video staff pixels!
            p_rad = math.radians(float(vid_pitch_deg[t]))
            raw_dirs[t] = np.array([0.0, -math.cos(p_rad), math.sin(p_rad)])
            pr = mf["E_r"] - mf["S_r"].lerp(mf["W_r"], 0.5)
            pl = mf["E_l"] - mf["S_l"].lerp(mf["W_l"], 0.5)
            raw_poles_r[t] = np.array(pr) if pr.length > 0.025 else (raw_poles_r[t - 1] if t > 0 else np.array([-0.6, 0.3, -0.7]))
            raw_poles_l[t] = np.array(pl) if pl.length > 0.025 else (raw_poles_l[t - 1] if t > 0 else np.array([+0.6, 0.3, -0.7]))
        elif weapon_mode == "block_diagonal_shield":
            # Preserve exact true-3D GVHMR wrist-to-wrist diagonal shield angle (immune to Pass-1 clavicle drop!)
            wl_gv = R_yaw @ (rg.R_GV2BL @ Vector((float(j3[t, 20, 0]), float(j3[t, 20, 1]), float(j3[t, 20, 2]))))
            wr_gv = R_yaw @ (rg.R_GV2BL @ Vector((float(j3[t, 21, 0]), float(j3[t, 21, 1]), float(j3[t, 21, 2]))))
            d_gv = (wl_gv - wr_gv) if front_hand == "L" else (wr_gv - wl_gv)
            raw_dirs[t] = np.array(d_gv.normalized()) if d_gv.length > 0.05 else np.array([0.85, 0.0, 0.52])
            raw_seps[t] = max(min_sep, min(max_sep, d_gv.length * float(cfg.get("sep_scale", 0.84))))
            pr = mf["E_r"] - mf["S_r"].lerp(mf["W_r"], 0.5)
            pl = mf["E_l"] - mf["S_l"].lerp(mf["W_l"], 0.5)
            raw_poles_r[t] = np.array(pr) if pr.length > 0.025 else np.array([-0.6, 0.3, -0.7])
            raw_poles_l[t] = np.array(pl) if pl.length > 0.025 else np.array([+0.6, 0.3, -0.7])
        else:
            raw_dirs[t] = np.array(d.normalized()) if d.length > 0.05 else (raw_dirs[t - 1] if t > 0 else np.array([0.0, -1.0, 0.0]))
            pr = mf["E_r"] - mf["S_r"].lerp(mf["W_r"], 0.5)
            pl = mf["E_l"] - mf["S_l"].lerp(mf["W_l"], 0.5)
            raw_poles_r[t] = np.array(pr) if pr.length > 0.025 else (raw_poles_r[t - 1] if t > 0 else np.array([-0.6, 0.3, -0.7]))
            raw_poles_l[t] = np.array(pl) if pl.length > 0.025 else (raw_poles_l[t - 1] if t > 0 else np.array([+0.6, 0.3, -0.7]))

    sm_ch_fwds = rg.gaussian_smooth_1d(ch_fwds, sigma=1.8)

    if weapon_mode in ("monocular_planar_fit", "wilor_faithful_staff"):
        max_pitch_deg = float(cfg.get("max_pitch_deg", 14.0))
        dir_sigma = float(cfg.get("dir_smooth_sigma", 1.6 if weapon_mode == "wilor_faithful_staff" else 2.2))
        sm_dirs = stabilize_weapon_axis_planar(raw_dirs, max_pitch_deg=max_pitch_deg, smooth_sigma=dir_sigma)
    elif weapon_mode == "block_diagonal_shield":
        dir_sigma = float(cfg.get("dir_smooth_sigma", 2.0))
        sm_dirs = rg.gaussian_smooth_1d(raw_dirs, sigma=dir_sigma)
        sm_dirs /= np.maximum(np.linalg.norm(sm_dirs, axis=1, keepdims=True), 1e-6)
    elif weapon_mode in ("thrust_linear_staff", "leap_sagittal_cleave"):
        sm_dirs = raw_dirs.copy()
    else:
        sm_dirs = rg.gaussian_smooth_1d(raw_dirs, sigma=2.0)

    sm_seps = rg.gaussian_smooth_1d(raw_seps, sigma=1.8 if weapon_mode == "wilor_faithful_staff" else 2.2)
    sm_poles_r = rg.gaussian_smooth_1d(raw_poles_r, sigma=2.0 if weapon_mode == "wilor_faithful_staff" else 2.4)
    sm_poles_l = rg.gaussian_smooth_1d(raw_poles_l, sigma=2.0 if weapon_mode == "wilor_faithful_staff" else 2.4)

    # Transform WiLoR hand observation vectors from GVHMR Y-up world into Blender Z-up world (including R_yaw!)
    palm_bl = None
    thumb_bl = None
    if has_hands:
        palm_bl = np.zeros((target_frames, 2, 3), dtype=np.float64)
        thumb_bl = np.zeros((target_frames, 2, 3), dtype=np.float64)
        for t in range(target_frames):
            for s_i in (0, 1):
                pv = R_yaw @ (rg.R_GV2BL @ Vector(h_palm_gv[t, s_i]))
                tv = R_yaw @ (rg.R_GV2BL @ Vector(h_thumb_gv[t, s_i]))
                palm_bl[t, s_i] = np.array(pv.normalized()) if pv.length > 1e-4 else np.array([0.0, 0.0, 1.0])
                thumb_bl[t, s_i] = np.array(tv.normalized()) if tv.length > 1e-4 else np.array([1.0, 0.0, 0.0])

    # Optionally stabilize grip anchor Z toward clean attack plane (reduces monocular vertical bounce!)
    plane_z = cfg.get("plane_z", None)
    plane_z_blend = float(cfg.get("plane_z_blend", 0.35))

    # Optional 6-DOF Weapon-Driven Sweep Arc mode (Body Prior from Mocap + Clean 6-DOF Weapon Arc)
    arc_cfg = cfg.get("weapon_arc", None)
    if weapon_mode == "weapon_driven_arc" and arc_cfg:
        az0 = math.radians(float(arc_cfg.get("az_start_deg", -100.0)))
        az1 = math.radians(float(arc_cfg.get("az_end_deg", +80.0)))
        el0 = math.radians(float(arc_cfg.get("elev_start_deg", -4.0)))
        el1 = math.radians(float(arc_cfg.get("elev_end_deg", +4.0)))
        # S-curve anticipation -> explosive cleave -> follow-through phase
        u_arr = np.linspace(0.0, 1.0, target_frames)
        # Smoothstep with deliberate anticipation (0..0.22) -> fast horizontal cleave (0.22..0.72) -> settle (0.72..1.0)
        s_phase = np.clip((u_arr - 0.14) / 0.64, 0.0, 1.0)
        s_phase = s_phase * s_phase * (3.0 - 2.0 * s_phase)
        # Small counter-windup dip at start
        s_phase = s_phase - 0.06 * np.sin(np.clip(u_arr / 0.25, 0.0, 1.0) * math.pi)
        sm_dirs = np.zeros((target_frames, 3), dtype=np.float64)
        for t in range(target_frames):
            az_t = az0 + (az1 - az0) * s_phase[t]
            el_t = el0 + (el1 - el0) * s_phase[t]
            ce = math.cos(el_t)
            sm_dirs[t] = [ce * math.sin(az_t), -ce * math.cos(az_t), math.sin(el_t)]
        sm_seps = np.full(target_frames, float(arc_cfg.get("hand_sep", 0.36)), dtype=np.float64)
        # Override torso/pelvis yaw smoothly to stay in the anatomical +45°..+75° sweet spot behind staff azimuth!
        body_lag_rad = math.radians(float(arc_cfg.get("body_lag_deg", 60.0)))
        pelvis_share = float(arc_cfg.get("pelvis_share", 0.45))
        body_yaws = np.zeros(target_frames, dtype=np.float64)
        for t in range(target_frames):
            az_t = az0 + (az1 - az0) * s_phase[t]
            by = max(math.radians(-105.0), min(math.radians(105.0), az_t - body_lag_rad))
            body_yaws[t] = by
            Rp = Matrix.Rotation(by * pelvis_share, 3, 'Z')
            sp = by * (1.0 - pelvis_share)
            Rs1 = Matrix.Rotation(sp * 0.30, 3, 'Z')
            Rs2 = Matrix.Rotation(sp * 0.35, 3, 'Z')
            Rs3 = Matrix.Rotation(sp * 0.35, 3, 'Z')
            mf = mocap_frames[t]
            R_bl = list(mf["R_bl"])
            R_bl[0] = Rp @ R_bl[0]
            R_bl[3] = Rs1 @ Rp @ R_bl[3]
            R_bl[6] = Rs2 @ Rs1 @ Rp @ R_bl[6]
            R_bl[9] = Rs3 @ Rs2 @ Rs1 @ Rp @ R_bl[9]
            R_bl[12] = Rs3 @ Rs2 @ Rs1 @ Rp @ R_bl[12]
            mf["R_bl"] = R_bl
        sm_poles_r = np.zeros((target_frames, 3), dtype=np.float64)
        sm_poles_l = np.zeros((target_frames, 3), dtype=np.float64)
        for t in range(target_frames):
            Rb = Matrix.Rotation(body_yaws[t], 3, 'Z')
            sm_poles_r[t] = np.array(Rb @ Vector((-0.65, 0.40, -0.65)))
            sm_poles_l[t] = np.array(Rb @ Vector((+0.65, 0.40, -0.65)))

    # Pick Yin-Yang grip signs: if WiLoR hand observation is available, vote directly from observed thumb_axis!
    r_gs = float(cfg.get("r_grip_sign", +1.0))
    l_gs = float(cfg.get("l_grip_sign", -1.0))
    if has_hands and ("r_grip_sign" not in cfg or "l_grip_sign" not in cfg):
        for side, s_i in (("R", 1), ("L", 0)):
            if f"{side.lower()}_grip_sign" in cfg:
                continue
            w_sum = 0.0
            dot_sum = 0.0
            for t in range(target_frames):
                w = max(0.05, float(h_conf[t, s_i]))
                dot_sum += w * float(np.dot(thumb_bl[t, s_i], sm_dirs[t]))
                w_sum += w
            mean_dot = dot_sum / max(w_sum, 1e-6)
            gs_obs = +1.0 if mean_dot >= 0.0 else -1.0
            mean_pz = float(np.mean(palm_bl[:, s_i, 2]))
            print(f"  [WILOR_GRIP {action_name}.{side}] thumb·staff={mean_dot:+.3f} -> gs={gs_obs:+.0f} | mean_palm_Z={mean_pz:+.2f} ({'阳手/UP' if mean_pz>0.1 else '阴手/DN'})", flush=True)
            if side == "R":
                r_gs = gs_obs
            else:
                l_gs = gs_obs
    elif "r_grip_sign" not in cfg or "l_grip_sign" not in cfg:
        sample_ts = np.linspace(0, target_frames - 1, min(7, target_frames), dtype=int)
        for side, gd in (("R", grip_r), ("L", grip_l)):
            if f"{side.lower()}_grip_sign" in cfg:
                continue
            scores = {}
            for gs in (+1.0, -1.0):
                tot = 0.0
                for t in sample_ts:
                    mf = mocap_frames[t]
                    sdir = Vector(sm_dirs[t]).normalized()
                    S, E, W = mf[f"S_{side.lower()}"], mf[f"E_{side.lower()}"], mf[f"W_{side.lower()}"]
                    pole = Vector(sm_poles_r[t] if side == "R" else sm_poles_l[t])
                    pole = pole.normalized() if pole.length > 1e-4 else Vector((-1.0 if side == "R" else 1.0, 0.3, -0.7)).normalized()
                    _, R_f_w = base.build_v2_arm_frames(S, E, W, pole)
                    ref = Vector((0, 0, 1)) if abs(sdir.z) < 0.9 else Vector((1, 0, 0))
                    u = (ref - sdir * ref.dot(sdir)).normalized(); v = sdir.cross(u).normalized()
                    best_c = 1e9
                    for k in range(16):
                        phi = k * math.pi / 8.0
                        pc = (u * math.cos(phi) + v * math.sin(phi)).normalized()
                        Rh = base.build_explicit_grip_hand_rot(sdir, gs, pc, gd)
                        wb, tw = base.decompose_forearm_hand_angles(R_f_w, Rh, gd["R_hand_to_forearm_rest"])
                        c = wb * 5.0 + tw * 0.15 + max(0.0, tw - 95.0) * 6.0
                        if c < best_c:
                            best_c = c
                    tot += best_c
                scores[gs] = tot
            best_gs = +1.0 if scores[+1.0] <= scores[-1.0] else -1.0
            print(f"  [GRIP_SIGN {action_name}.{side}] score(+1)={scores[+1.0]:.1f} vs score(-1)={scores[-1.0]:.1f} -> gs={best_gs:+.0f}", flush=True)
            if side == "R":
                r_gs = best_gs
            else:
                l_gs = best_gs

    s_r_rail = float(cfg.get("s_r_rail", -0.52 if front_hand == "L" else +0.14))
    r_preset = cfg.get("r_preset", "Grip_Tight")
    l_preset = cfg.get("l_preset", "Grip_ThumbSupport")

    # Pass 2: Bake clean 60fps Action on rig CTRL-* bones
    old = bpy.data.actions.get(action_name)
    if old:
        bpy.data.actions.remove(old)
    act = bpy.data.actions.new(name=action_name)
    act.use_fake_user = True
    base.reset_all_ctrl_bones(arm)
    arm.animation_data.action = act

    prev_eul = {}
    prev_palms = {}
    for t in range(target_frames):
        mf = mocap_frames[t]
        R_bl = mf["R_bl"]
        h_world = mf["h_world"] + Vector((0.0, 0.0, dz_gnd))
        base.set_pose_bone_world_transform(arm, arm.pose.bones["CTRL-hips"], h_world, R_bl[0] @ M_align["CTRL-hips"])
        for sj, bn in rg.BODY_MAP[1:]:
            if "upper_arm" in bn or "forearm" in bn or "hand" in bn:
                continue
            base.set_pose_bone_world_rot(arm, arm.pose.bones[bn], R_bl[sj] @ M_align[bn])
        for side in ("L", "R"):
            arm.pose.bones[f"CTRL-clavicle.{side}"].rotation_euler = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()

        # Smooth continuous airborne jump lift + C1-blended grounded dual-foot 2-bone IK (zero takeoff/touchdown snap!)
        raw_jl = float(vid_jump_z[t]) * float(cfg.get("jump_scale", 2.1)) if vid_jump_z is not None else 0.0
        air_th = float(cfg.get("airborne_thresh_m", 0.015))
        t_air = max(0.0, min(1.0, (raw_jl - air_th) / 0.10))
        w_air = t_air * t_air * (3.0 - 2.0 * t_air)
        w_gnd = 1.0 - w_air
        jump_lift = raw_jl * w_air
        hip_drop = 0.0

        if bool(cfg.get("plant_both_feet", False)) and w_gnd > 1e-4:
            if w_gnd >= 0.999:
                hip_drop = base.ground_both_feet_2bone_ik(arm, sole_offsets, floor_z=0.002)
            else:
                # Capture raw airborne leg pose, solve grounded IK, then smoothly SLERP by w_gnd!
                leg_bones = [f"CTRL-{p}.{s}" for s in ("L", "R") for p in ("thigh", "shin", "foot", "toe")]
                air_quats = {bn: arm.pose.bones[bn].rotation_euler.to_quaternion() for bn in leg_bones}
                air_hp = (mw @ arm.pose.bones["CTRL-hips"].head).copy()
                air_hR = (mw @ arm.pose.bones["CTRL-hips"].matrix).to_3x3()
                hd_full = base.ground_both_feet_2bone_ik(arm, sole_offsets, floor_z=0.002)
                gnd_quats = {bn: arm.pose.bones[bn].rotation_euler.to_quaternion() for bn in leg_bones}
                for bn in leg_bones:
                    q_bl = air_quats[bn].slerp(gnd_quats[bn], w_gnd)
                    arm.pose.bones[bn].rotation_euler = q_bl.to_euler('XYZ')
                hip_drop = hd_full * w_gnd
                base.set_pose_bone_world_transform(
                    arm, arm.pose.bones["CTRL-hips"],
                    air_hp + Vector((0.0, 0.0, jump_lift - hip_drop)), air_hR,
                )
                bpy.context.view_layer.update()
        elif jump_lift > 1e-4:
            pb_h = arm.pose.bones["CTRL-hips"]
            cur_hp = (mw @ pb_h.head).copy()
            cur_hR = (mw @ pb_h.matrix).to_3x3()
            base.set_pose_bone_world_transform(arm, pb_h, cur_hp + Vector((0.0, 0.0, jump_lift)), cur_hR)
            bpy.context.view_layer.update()

        pole_r = Vector(sm_poles_r[t]); pole_r = pole_r.normalized() if pole_r.length > 1e-4 else Vector((-0.6, 0.3, -0.7)).normalized()
        pole_l = Vector(sm_poles_l[t]); pole_l = pole_l.normalized() if pole_l.length > 1e-4 else Vector((+0.6, 0.3, -0.7)).normalized()
        sdir = Vector(sm_dirs[t]).normalized()

        # Step B (optional `overhead_cleave_align`): during airborne overhead cleave, square upper torso/head
        # toward the sagittal cleave plane (-Y) and add gentle thoracic backward extension (+8 deg) so:
        #   1) Staff passes straight overhead perpendicular to the character's face/coronal plane (eliminates 53° skew!)
        #   2) Arms rise symmetrically on either side of head instead of left arm cutting across forehead
        #   3) Combined with +20° clavicle shrug, shoulder sockets lift ~7-8 cm for reach-safe overhead clearance!
        ov_w = 0.0
        if weapon_mode == "leap_sagittal_cleave" and bool(cfg.get("overhead_cleave_align", False)) and vid_pitch_deg is not None:
            ov_u = max(0.0, min(1.0, (float(vid_pitch_deg[t]) - 25.0) / 75.0))
            ov_w = ov_u * ov_u * (3.0 - 2.0 * ov_u)
            if ov_w > 1e-4:
                # Measure current chest & head yaw relative to -Y attack plane
                def _bone_fwd_xy(bn_name):
                    pb_x = arm.pose.bones[bn_name]
                    db_x = arm.data.bones[bn_name]
                    R_cur = (mw @ pb_x.matrix).to_3x3()
                    R_rst = (mw @ db_x.matrix_local).to_3x3()
                    f_v = R_cur @ (R_rst.transposed() @ Vector((0.0, -1.0, 0.0)))
                    return math.atan2(f_v.x, -f_v.y)

                az_ch = _bone_fwd_xy("DEF-spine.003")
                # Counter-yaw torso smoothly so chest squares up to ~+4 deg (perpendicular to staff!)
                dyaw_total = -az_ch * 0.90 * ov_w
                # Airborne hips absorb 45% (legs follow cleanly in mid-air without foot slip since w_air~1),
                # spine.001/.002/.003 absorb remaining 55% cleanly!
                h_share = 0.45 * w_air
                R_hy = Matrix.Rotation(dyaw_total * h_share, 3, 'Z')
                pb_h = arm.pose.bones["CTRL-hips"]
                cur_hp = (mw @ pb_h.head).copy()
                cur_hR = (mw @ pb_h.matrix).to_3x3()
                base.set_pose_bone_world_transform(arm, pb_h, cur_hp, R_hy @ cur_hR)
                bpy.context.view_layer.update()

                # Apply remaining yaw + gentle thoracic backward extension (+8 deg around world +X) across spine
                rem_y = dyaw_total * (1.0 - h_share)
                ext_rad = math.radians(8.0 * ov_w)  # +X rotation tilts torso head (+Z) slightly backward (+Y) -> chest open!
                for bn_s, wy, wx in (
                    ("CTRL-spine.001", 0.25, 0.0),
                    ("CTRL-spine.002", 0.35, 0.45),
                    ("CTRL-spine.003", 0.40, 0.55),
                ):
                    pb_s = arm.pose.bones[bn_s]
                    R_cur = (mw @ pb_s.matrix).to_3x3()
                    # Note: around +X (character left), -angle tilts +Z backward toward +Y (thoracic extension)!
                    R_delta = Matrix.Rotation(rem_y * wy, 3, 'Z') @ Matrix.Rotation(-ext_rad * wx, 3, 'X')
                    base.set_pose_bone_world_rot(arm, pb_s, R_delta @ R_cur)
                    bpy.context.view_layer.update()

                # Square head yaw to dead-forward (0 deg) and counter-pitch chin forward (+10 deg) so eyes lock onto target!
                az_hd = _bone_fwd_xy("DEF-head")
                dyaw_hd = -az_hd * 0.92 * ov_w
                pitch_hd = math.radians(+10.0 * ov_w)  # +X tilts head slightly forward/down toward target
                for bn_n, frac in (("CTRL-neck", 0.35), ("CTRL-head", 0.65)):
                    pb_n = arm.pose.bones[bn_n]
                    R_cur = (mw @ pb_n.matrix).to_3x3()
                    R_nd = Matrix.Rotation(dyaw_hd * frac, 3, 'Z') @ Matrix.Rotation(pitch_hd * frac, 3, 'X')
                    base.set_pose_bone_world_rot(arm, pb_n, R_nd @ R_cur)
                    bpy.context.view_layer.update()

        if bool(cfg.get("head_forward_align", False)):
            # Gently align head/neck gaze straight forward (-Y) so defender stares directly at incoming threat
            hd_w = float(cfg.get("head_forward_weight", 0.85))
            pb_hd = arm.pose.bones["DEF-head"]
            R_hd = (mw @ pb_hd.matrix).to_3x3()
            R_hd_r = (mw @ arm.data.bones["DEF-head"].matrix_local).to_3x3()
            fwd_hd = R_hd @ (R_hd_r.transposed() @ Vector((0.0, -1.0, 0.0)))
            az_hd = math.atan2(fwd_hd.x, -fwd_hd.y)
            dyaw_hd = -az_hd * hd_w
            for bn_n, frac in (("CTRL-neck", 0.35), ("CTRL-head", 0.65)):
                pb_n = arm.pose.bones[bn_n]
                R_cur = (mw @ pb_n.matrix).to_3x3()
                base.set_pose_bone_world_rot(arm, pb_n, Matrix.Rotation(dyaw_hd * frac, 3, 'Z') @ R_cur)
                bpy.context.view_layer.update()

        sep = float(sm_seps[t])
        r_tgt = mf["W_r"] + Vector((0.0, 0.0, dz_gnd - hip_drop + jump_lift))
        if weapon_mode == "block_diagonal_shield":
            # Center diagonal iron-bar shield cleanly in front of chest with subtle live GVHMR breathing delta
            C_ch = mw @ arm.pose.bones["DEF-spine.002"].head
            cf = Vector(sm_ch_fwds[t]).normalized()
            guard_dist = float(cfg.get("guard_dist_m", 0.33))
            guard_z = float(cfg.get("guard_z_m", 1.04))
            w_mid_z = 0.5 * (mf["W_r"].z + mf["W_l"].z) + dz_gnd
            z_ref = float(np.mean([0.5 * (m["W_r"].z + m["W_l"].z) + dz_gnd for m in mocap_frames]))
            breath_dz = (w_mid_z - z_ref)
            guard_x_off = float(cfg.get("guard_x_offset_m", 0.0))
            grip_mid = Vector((C_ch.x + cf.x * guard_dist + guard_x_off, C_ch.y + cf.y * guard_dist, guard_z + breath_dz))
            r_tgt = grip_mid - sdir * (sep * 0.5) if front_hand == "L" else grip_mid + sdir * (sep * 0.5)
        elif weapon_mode == "leap_sagittal_cleave":
            # Center BOTH hands around live two-hand midpoint so neither arm over-reaches during 185-deg overhead cleave!
            grip_mid = mf["W_r"].lerp(mf["W_l"], 0.5) + Vector((0.0, 0.0, dz_gnd - hip_drop + jump_lift))
            r_tgt = grip_mid - sdir * (sep * 0.5) if front_hand == "L" else grip_mid + sdir * (sep * 0.5)
        elif weapon_mode == "torso_whip_staff":
            C_ch = mw @ arm.pose.bones["DEF-spine.002"].head
            cf = Vector(sm_ch_fwds[t]).normalized()
            arc_r = float(cfg.get("arc_radius", 0.41))
            w_opt_z = (mf["W_r"].z + mf["W_l"].z) * 0.5 + dz_gnd
            arc_z = float(cfg.get("arc_z", 1.04))
            z_blend = float(cfg.get("plane_z_blend", 0.65))
            grip_mid = Vector((C_ch.x + cf.x * arc_r, C_ch.y + cf.y * arc_r, w_opt_z * (1.0 - z_blend) + arc_z * z_blend))
            sep_h = float(sm_seps[t]) * 0.5
            r_tgt = grip_mid - sdir * sep_h if front_hand == "L" else grip_mid + sdir * sep_h
        elif weapon_mode == "weapon_driven_arc" and arc_cfg:
            C_ch = mw @ arm.pose.bones["DEF-spine.002"].head
            arc_r = float(arc_cfg.get("arc_radius", 0.42))
            arc_z = float(arc_cfg.get("arc_z", 1.04))
            # Exact axis-agnostic chest forward direction from body_yaws[t]!
            ch_fwd = (Matrix.Rotation(body_yaws[t], 3, 'Z') @ Vector((0.0, -1.0, 0.0))).normalized()
            pivot = Vector((C_ch.x, C_ch.y, arc_z))
            grip_mid = pivot + ch_fwd * arc_r
            sep_h = float(sm_seps[t]) * 0.5
            r_tgt = grip_mid - sdir * sep_h if front_hand == "L" else grip_mid + sdir * sep_h
        elif plane_z is not None and weapon_mode in ("monocular_planar_fit", "wilor_faithful_staff", "thrust_linear_staff"):
            r_tgt.z = r_tgt.z * (1.0 - plane_z_blend) + float(plane_z) * plane_z_blend

        sep = float(sm_seps[t])
        if ov_w > 1e-4 and weapon_mode == "leap_sagittal_cleave" and bool(cfg.get("overhead_cleave_align", False)):
            # Tighten two-hand grip spacing smoothly toward 0.26 m at overhead apex so hands lift
            # cleanly together above the head without colliding with headgear or back props!
            sep = sep * (1.0 - ov_w) + 0.26 * ov_w
        if "s_l_rail_fixed" in cfg:
            # Dynamic front-hand sliding rail (exact Wushu thrust slide & overhead leap-slam grip slide!)
            s_l_rail_t = float(cfg["s_l_rail_fixed"])
            s_r_rail_t = (s_l_rail_t - sep) if front_hand == "L" else (s_l_rail_t + sep)
        else:
            s_r_rail_t = s_r_rail
            s_l_rail_t = (s_r_rail + sep) if front_hand == "L" else (s_r_rail - sep)

        pref_r_p = Vector(palm_bl[t, 1]).normalized() if palm_bl is not None else None
        pref_l_p = Vector(palm_bl[t, 0]).normalized() if palm_bl is not None else None
        if ov_w > 1e-4 and weapon_mode == "leap_sagittal_cleave" and bool(cfg.get("overhead_cleave_align", False)):
            # When staff runs straight overhead along sagittal Y-Z plane, natural anatomical grip has
            # Right palm facing inward (+X) and Left palm facing inward (-X) -> neutral ~15 deg wrist!
            ov_pr = Vector((+0.92, 0.0, -0.38)).normalized()
            ov_pl = Vector((-0.92, 0.0, -0.38)).normalized()
            pref_r_p = pref_r_p.lerp(ov_pr, ov_w).normalized() if pref_r_p is not None else ov_pr
            pref_l_p = pref_l_p.lerp(ov_pl, ov_w).normalized() if pref_l_p is not None else ov_pl
        p_weight = float(cfg.get("palm_weight", 180.0 if palm_bl is not None else 4.0))
        if bool(cfg.get("conf_gate_palm", False)) and h_conf is not None:
            # Smooth C1 confidence ramp (ZERO 1-frame on/off step snap!)
            c_avg = 0.5 * (float(h_conf[t, 0]) + float(h_conf[t, 1]))
            u_c = max(0.0, min(1.0, (c_avg - 0.10) / 0.35))
            w_c = u_c * u_c * (3.0 - 2.0 * u_c)
            p_weight = 4.0 + (p_weight - 4.0) * w_c
        tw_free = float(cfg.get("tw_free_deg", 148.0 if palm_bl is not None else 95.0))
        l_reach = float(cfg.get("l_reach_ratio", 0.96 if weapon_mode == "wilor_faithful_staff" else 0.89))

        stab_clav = bool(cfg.get("stabilize_clavicles", False))
        clav_rots = {}
        auto_cons = []
        if stab_clav:
            l_tgt_approx = r_tgt - sdir * sep if front_hand == "R" else r_tgt + sdir * sep
            for side, ht in (("R", r_tgt), ("L", l_tgt_approx)):
                pb_auto = arm.pose.bones.get(f"MCH-clavicle_auto.{side}")
                if pb_auto:
                    for c in pb_auto.constraints:
                        auto_cons.append((c, c.mute))
                        c.mute = True
                clav_rots[side] = compute_smooth_clavicle_world_rot(arm, side, ht)
                base.set_pose_bone_world_rot(arm, arm.pose.bones[f"CTRL-clavicle.{side}"], clav_rots[side])
            bpy.context.view_layer.update()

            # Step B: After clavicles are naturally shrugged UP, place overhead grip_mid cleanly above
            # head top AND strictly inside BOTH arms' 87% comfortable reach sphere (zero wrist over-reach!).
            if ov_w > 1e-4 and weapon_mode == "leap_sagittal_cleave":
                S_L_live = mw @ arm.pose.bones["DEF-upper_arm.L"].head
                S_R_live = mw @ arm.pose.bones["DEF-upper_arm.R"].head
                S_mid_live = 0.5 * (S_L_live + S_R_live)
                H_top_live = mw @ arm.pose.bones["DEF-head"].tail
                arm_len = arm.data.bones["DEF-upper_arm.L"].length + arm.data.bones["DEF-forearm.L"].length
                # Ideal overhead anchor: centered on live shoulders X, slightly forward of skull (-0.02m Y),
                # cleanly +10cm above head top (strictly within ~88% of lifted shoulder-to-wrist reach!)
                ideal_z = min(S_mid_live.z + 0.435, max(H_top_live.z + 0.10, S_mid_live.z + 0.38))
                ideal_mid = Vector((S_mid_live.x, S_mid_live.y - 0.02, ideal_z))
                cur_mid = (r_tgt - sdir * (sep * 0.5)) if front_hand == "R" else (r_tgt + sdir * (sep * 0.5))
                blended_mid = cur_mid.lerp(ideal_mid, ov_w)

                # Hard reach-sphere safety cap: ensure BOTH hands stay <= 88% arm length so IK NEVER breaks wrist!
                max_r = 0.88 * arm_len
                for _ in range(3):
                    rt_chk = blended_mid + sdir * (sep * 0.5) if front_hand == "R" else blended_mid - sdir * (sep * 0.5)
                    lt_chk = blended_mid - sdir * (sep * 0.5) if front_hand == "R" else blended_mid + sdir * (sep * 0.5)
                    d_r = (rt_chk - S_R_live).length
                    d_l = (lt_chk - S_L_live).length
                    if max(d_r, d_l) <= max_r:
                        break
                    # Pull blended_mid gently toward S_mid_live proportionally
                    scale_in = max_r / max(d_r, d_l)
                    blended_mid = S_mid_live + (blended_mid - S_mid_live) * scale_in

                r_tgt = blended_mid + sdir * (sep * 0.5) if front_hand == "R" else blended_mid - sdir * (sep * 0.5)
                # Gentle outward elbow flare (keeps elbows cleanly outside ears without inverting forearms!)
                pole_r = pole_r.lerp(Vector((-0.90, -0.32, -0.15)).normalized(), ov_w * 0.65).normalized()
                pole_l = pole_l.lerp(Vector((+0.90, -0.32, -0.15)).normalized(), ov_w * 0.65).normalized()

        # Analytical staff floor-contact guard: prevent either staff ferrule (±1.072m, r=2.5cm)
        # from stabbing below Z=0 on low crouch/slam frames (zero effect whenever staff is above floor!).
        if bool(cfg.get("clamp_staff_floor", True)):
            half_len = 1.072
            z_tip_min = float(cfg.get("staff_floor_z", 0.028))  # 2.5cm end radius + 3mm clearance
            l_fwd = half_len - s_r_rail_t
            l_bck = -half_len - s_r_rail_t
            z_fwd = r_tgt.z + l_fwd * sdir.z
            z_bck = r_tgt.z + l_bck * sdir.z
            new_sz = None
            if z_fwd < z_tip_min and l_fwd > 1e-3:
                new_sz = max(-0.98, min(0.98, (z_tip_min - r_tgt.z) / l_fwd))
            elif z_bck < z_tip_min and l_bck < -1e-3:
                new_sz = max(-0.98, min(0.98, (z_tip_min - r_tgt.z) / l_bck))
            if new_sz is not None:
                h_xy = math.hypot(sdir.x, sdir.y)
                new_h = math.sqrt(max(1e-6, 1.0 - new_sz * new_sz))
                if h_xy > 1e-4:
                    sdir = Vector((sdir.x * (new_h / h_xy), sdir.y * (new_h / h_xy), new_sz)).normalized()
                else:
                    sdir = Vector((0.0, -new_h, new_sz)).normalized()

        base.place_weapon_and_solve_hands(
            arm, r_tgt, sdir, s_r_rail_t, s_l_rail_t,
            grip_r, grip_l, pole_r, pole_l,
            two_handed=True,
            pref_r_palm=pref_r_p, pref_l_palm=pref_l_p,
            r_grip_sign=r_gs, l_grip_sign=l_gs,
            prev_palms=prev_palms,
            max_swivel_deg=56,
            palm_weight=p_weight, tw_free_deg=tw_free, l_reach_ratio=l_reach,
        )

        if stab_clav:
            # Restore MCH-clavicle_auto constraints intact, then re-set CTRL-clavicle to exact same R_cl
            # so DEF-clavicle & DEF-upper_arm.head move 0.000mm and grip lock stays 0.00cm!
            for c, was_muted in auto_cons:
                c.mute = was_muted
            bpy.context.view_layer.update()
            for side in ("R", "L"):
                base.set_pose_bone_world_rot(arm, arm.pose.bones[f"CTRL-clavicle.{side}"], clav_rots[side])
            bpy.context.view_layer.update()
        base.set_hand_pose_preset(arm, "R", r_preset)
        base.set_hand_pose_preset(arm, "L", l_preset)
        # Subtle finger tightness modulation from WiLoR observed curl (strictly clamped to prevent shaft clipping!)
        if h_curl is not None and bool(cfg.get("use_finger_curl", True)):
            for side, s_i in (("R", 1), ("L", 0)):
                # Modulate thumb & index slightly toward observed curl [0.78..1.10] around calibrated Ø3.8cm grip
                th_scale = 0.82 + 0.28 * float(h_curl[t, s_i, 0])
                ix_scale = 0.85 + 0.22 * float(h_curl[t, s_i, 1])
                for seg in ("01", "02", "03"):
                    pb_th = arm.pose.bones.get(f"CTRL-thumb.{seg}.{side}")
                    if pb_th:
                        pb_th.rotation_euler = (pb_th.rotation_euler.x * th_scale, pb_th.rotation_euler.y, pb_th.rotation_euler.z)
                    pb_ix = arm.pose.bones.get(f"CTRL-index.{seg}.{side}")
                    if pb_ix:
                        pb_ix.rotation_euler = (pb_ix.rotation_euler.x * ix_scale, pb_ix.rotation_euler.y, pb_ix.rotation_euler.z)
        bpy.context.view_layer.update()
        base.keyframe_ctrl_bones(arm, ctrl_names, t + 1, prev_eul)

    for lay in act.layers:
        for st in lay.strips:
            for cb in st.channelbags:
                for fc in cb.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = 'LINEAR'
                    fc.update()

    arm.animation_data.action = None
    print(f"[DECOUPLED->V2] Built `{action_name}` ({target_frames}f, mode={weapon_mode}, yaw={yaw_deg:+.1f}°, gs=R:{r_gs:+.0f}/L:{l_gs:+.0f})", flush=True)
    return act


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="BYOMocap Coupled-IK Retargeter")
    ap.add_argument("--config", required=True, help="Action JSON config (single dict or list of dicts)")
    ap.add_argument("--blend-in", required=True, help="Input rigged character .blend file")
    ap.add_argument("--rig-profile", default="", help="Optional JSON rig profile (configs/rig_profiles/*.json)")
    ap.add_argument("--npz-override", default="", help="Optional fullbody .npz path overriding `npz` in every matched action config")
    ap.add_argument("--action-filter", default="", help="Optional comma-separated action names or tags to process from --config")
    ap.add_argument("--blend-out", default="", help="Optional output .blend path (defaults to in-place if --save)")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--anims-out", default="", help="Recommended animation-only .glb output path (e.g. anim_hero_combat.glb; 0 meshes, pure DEF-* 60fps clips without re-exporting character geometry)")
    ap.add_argument("--export-glb-dir", default="", help="Optional output directory to export both model and animation .glb files (defaults to character_model.glb + character_anims.glb)")
    ap.add_argument("--eval-dir", default="/tmp/byomocap_gate4_eval")
    ap.add_argument("--tag", default="byomocap")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args(argv)
    anims_out = args.anims_out.strip()
    export_glb_dir = args.export_glb_dir.strip()
    if anims_out and export_glb_dir:
        ap.error("--anims-out and --export-glb-dir are mutually exclusive; choose one export mode.")
    if bpy.app.version < (5, 2, 0):
        raise RuntimeError(
            f"BYOMocap requires Blender 5.2 LTS+ (verified on 5.2.1 LTS), got {bpy.app.version_string}."
        )

    profile = base.load_rig_profile(args.rig_profile or None)
    cfgs = json.loads(open(args.config).read())
    if isinstance(cfgs, dict):
        cfgs = [cfgs]
    if args.action_filter:
        allow = {s.strip() for s in args.action_filter.split(",") if s.strip()}
        cfgs = [c for c in cfgs if c.get("action") in allow or c.get("tag") in allow]
        assert cfgs, f"No action config matched --action-filter={args.action_filter!r}"
    if args.npz_override:
        for c in cfgs:
            c["npz"] = args.npz_override
            for key in ("f_start", "f_end", "t_start", "t_end"):
                c.pop(key, None)

    bpy.ops.wm.open_mainfile(filepath=args.blend_in)
    scene = bpy.context.scene
    scene.render.fps = 60
    scene.render.fps_base = 1.0

    arm = base.resolve_armature(profile)
    grip_r = base.measure_curled_grip_data(arm, "R")
    grip_l = base.measure_curled_grip_data(arm, "L")
    sole_offsets = base.measure_rest_sole_offsets(arm, profile.get("footwear_meshes"))
    M_align = rg.compute_rest_alignment(arm)

    ctrl_names = [
        "CTRL-root", "CTRL-hips", "CTRL-spine.001", "CTRL-spine.002", "CTRL-spine.003", "CTRL-neck", "CTRL-head",
        "CTRL-clavicle.L", "CTRL-clavicle.R",
        "CTRL-upper_arm.L", "CTRL-forearm.L", "CTRL-hand.L",
        "CTRL-upper_arm.R", "CTRL-forearm.R", "CTRL-hand.R",
        "CTRL-weapon", "MCH-grip.R", "MCH-grip.L",
        "CTRL-thigh.L", "CTRL-shin.L", "CTRL-foot.L", "CTRL-toe.L",
        "CTRL-thigh.R", "CTRL-shin.R", "CTRL-foot.R", "CTRL-toe.R",
    ] + [b.name for b in arm.pose.bones if any(b.name.startswith(f"CTRL-{f}.") for f in ("thumb", "index", "middle", "ring", "pinky"))]

    for cfg in cfgs:
        retarget_decoupled_action(arm, cfg, M_align, sole_offsets, grip_r, grip_l, ctrl_names)
        rep = g4.evaluate_action(arm, cfg["action"], profile=profile)
        os.makedirs(args.eval_dir, exist_ok=True)
        rp = os.path.join(args.eval_dir, f"{args.tag}_{cfg['action']}_scorecard.json")
        with open(rp, "w") as f:
            json.dump(rep, f, indent=2)
        print(f"\n=== SCORECARD [{args.tag} / {cfg['action']}] ===", flush=True)
        print(json.dumps(rep, indent=2), flush=True)
        if args.render:
            mp = g4.render_4view_contact_sheet(arm, cfg["action"], rep["key_frames"], args.eval_dir, args.tag)
            print(f"GATE4_RENDER_MANIFEST={mp}", flush=True)

    if args.save or args.blend_out or export_glb_dir or anims_out:
        all_acts = [a.name for a in bpy.data.actions]
        base.push_all_actions_to_nla(arm, all_acts)
        if anims_out:
            out_anim = base.export_anims_only_glb(arm, anims_out)
            print(f"EXPORTED_ANIMS_GLB={out_anim}", flush=True)
        elif export_glb_dir:
            base.export_decoupled_gltf_files(arm, export_glb_dir, profile=profile)
            print("EXPORTED_DECOUPLED_GLBS=OK", flush=True)
        arm.animation_data.action = bpy.data.actions[cfgs[-1]["action"]]
        if args.save or args.blend_out:
            out_p = args.blend_out or args.blend_in
            bpy.ops.wm.save_as_mainfile(filepath=out_p)
            print(f"SAVED_BLEND={out_p}", flush=True)
    print("DECOUPLED_RETARGET_DONE=OK", flush=True)


if __name__ == "__main__":
    main()
