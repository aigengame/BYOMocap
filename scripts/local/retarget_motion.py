"""BYOMocap — Strategy-Driven IK Retargeter (`retarget_motion.py`).

Decoupled, stateless AI-video / monocular SMPL-H retargeter implementing BYOMocap's
DDD Ubiquitous Language and 3-tier downstream extension contract:
  - Tier 1 (Declarative Config): `ActionRecipe` JSON selects `arm_mode`, `clavicle_mode`, `weapon_strategy`,
    `posture_modifiers`, `timing_knots`, `r_preset`/`l_preset`, and `quality_gate`; weapon
    geometry is sourced strictly from `RigProfile.weapon_spec` (zero hardcoded staff constants).
  - Tier 2 (Strategy Plugin): Pass `--plugin path/to/my_strategies.py` (`register(registry)`)
    to inject custom `weapon_strategy`, `posture_modifier`, or `quality_gate` entries.
  - Tier 3 (Solver Primitives): Composes `ik_core.py` and `retarget_strategies.py` primitives
    with explicit per-action `FrameSolverState`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = Path(__file__).resolve().parents[2]
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import contract_schemas as cs
import ik_core as base
import motion_contract as mc
import motion_filters as mflt
import retarget_strategies as strat
import validate_motion as qa_gate

# ---------------------------------------------------------------------------
# IK-Retarget Posture, Anchor, Grip-Vote & Bake Constants (Category 3)
# ---------------------------------------------------------------------------

MIN_BLENDER_VERSION: tuple[int, int, int] = (5, 2, 0)

EPS_NORM = 1e-4
EPS_DIST = 1e-5
EPS_QUAT = 1e-6
SENTINEL_COST = 1e9
SMOOTHSTEP_COEFF = 3.0
GROUND_FULL_WEIGHT_EPS = 0.999

HEAD_NECK_YAW_SHARE = 0.35
HEAD_SKULL_YAW_SHARE = 0.65

YAW_AUTO_WINDOW_DIV = 5
ROOT_Z_BASE_PERCENTILE = 12
SOLE_Z_GROUND_PERCENTILE = 10

BODY_YAW_SPINE1_SHARE = 0.30
BODY_YAW_SPINE2_SHARE = 0.35
BODY_YAW_SPINE3_SHARE = 0.35

HAND_OBS_MIN_CONF_WEIGHT = 0.05
HAND_OBS_GRIP_VOTE_MIN_ABS_DOT = 0.35
GRIP_VOTE_SAMPLE_COUNT = 7
GRIP_VOTE_POLE_Y = 0.3
GRIP_VOTE_POLE_Z = -0.7
GRIP_VOTE_ELBOW_OFFSET_M = 0.15
GRIP_VOTE_UP_REF_Z_THRESH = 0.9
GRIP_VOTE_PALM_SAMPLES = 16
GRIP_VOTE_WRIST_BEND_WEIGHT = 5.0
GRIP_VOTE_TWIST_LINEAR_WEIGHT = 0.15
GRIP_VOTE_TWIST_EXCESS_WEIGHT = 6.0

AIRBORNE_RAMP_HEIGHT_M = 0.10
CONF_GATE_PALM_MIN_CONF = 0.10
CONF_GATE_PALM_CONF_SPAN = 0.35

WEAPON_UP_REF_Z_THRESH = 0.92
FALLBACK_POLE_X = 0.6
FALLBACK_POLE_Y = 0.3
FALLBACK_POLE_Z = -0.7
TWO_HAND_MAX_SWIVEL_DEG = 56

CURL_THUMB_BASE = 0.82
CURL_THUMB_GAIN = 0.28
CURL_INDEX_BASE = 0.85
CURL_INDEX_GAIN = 0.22


def build_timing_sample_grid(src_len: int, target_frames: int, timing_knots=None) -> np.ndarray:
    """Map target frame indices `[0..target_frames-1]` -> continuous source indices `[0..src_len-1]`."""
    src_u = strat.build_normalized_timing_grid(target_frames, timing_knots)
    return src_u * max(src_len - 1, 1)


def resample_array_at_grid(arr: np.ndarray, grid: np.ndarray) -> np.ndarray:
    src_idx = np.arange(len(arr), dtype=np.float64)
    flat = arr.reshape(len(arr), -1)
    out = np.empty((len(grid), flat.shape[1]), dtype=np.float64)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(grid, src_idx, flat[:, c])
    return out.reshape((len(grid),) + arr.shape[1:])


def _resolve_body_map(profile: cs.RigProfile | None) -> list[tuple[str, str]]:
    """Resolve canonical topological `(joint, ctrl_bone)` pairs from `profile`."""
    prof = profile if profile is not None else cs.RigProfile()
    return prof.resolve_body_map()


def _bone_fwd_xy(arm, bn_name: str) -> float:
    mw = arm.matrix_world
    pb_x = arm.pose.bones[bn_name]
    db_x = arm.data.bones[bn_name]
    R_cur = (mw @ pb_x.matrix).to_3x3()
    R_rst = (mw @ db_x.matrix_local).to_3x3()
    f_v = R_cur @ (R_rst.transposed() @ Vector((0.0, -1.0, 0.0)))
    return math.atan2(f_v.x, -f_v.y)


def _apply_head_forward_gaze(arm, weight: float = cs.DEFAULT_HEAD_FORWARD_WEIGHT) -> None:
    """Align neck/head yaw smoothly toward dead-forward (-Y)."""
    mw = arm.matrix_world
    az_hd = _bone_fwd_xy(arm, "DEF-head")
    dyaw_hd = -az_hd * float(weight)
    for bn_n, frac in (("CTRL-neck", HEAD_NECK_YAW_SHARE), ("CTRL-head", HEAD_SKULL_YAW_SHARE)):
        pb_n = arm.pose.bones[bn_n]
        R_cur = (mw @ pb_n.matrix).to_3x3()
        base.set_pose_bone_world_rot(arm, pb_n, Matrix.Rotation(dyaw_hd * frac, 3, "Z") @ R_cur)
        bpy.context.view_layer.update()


def _clamp_wrist_world_rot(R_forearm_w, R_hand_w, R_hand_to_forearm_rest, max_bend_deg: float):
    R_neutral = R_forearm_w @ R_hand_to_forearm_rest
    R_rel = R_neutral.transposed() @ R_hand_w
    q = R_rel.to_quaternion()
    q_tw = Quaternion((q.w, 0.0, q.y, 0.0))
    if q_tw.magnitude > EPS_QUAT:
        q_tw.normalize()
    else:
        q_tw = Quaternion((1.0, 0.0, 0.0, 0.0))
    q_sw = q @ q_tw.conjugated()
    sw_rad = 2.0 * math.acos(max(-1.0, min(1.0, abs(q_sw.w))))
    max_rad = math.radians(max(1.0, float(max_bend_deg)))
    if sw_rad <= max_rad:
        return R_hand_w
    axis, _ = q_sw.to_axis_angle()
    if axis.length < EPS_QUAT:
        return R_hand_w
    q_sw_clamped = Quaternion(axis.normalized(), max_rad)
    return R_neutral @ (q_sw_clamped @ q_tw).to_matrix()


def _compute_anchor_from_plan(
    arm,
    t: int,
    mf: dict,
    plan: strat.WeaponTrajectoryPlan,
    recipe: cs.MotionActionRecipe,
    dz_gnd: float,
    hip_drop: float,
    jump_lift: float,
    sep: float,
    sdir: Vector,
    front_hand: str,
    default_chest_z: float,
    w_mid_z_ref: float,
    pin_in_world: bool = False,
) -> Vector:
    mw = arm.matrix_world
    z_shift = dz_gnd - hip_drop + jump_lift
    if plan.anchor_mode == "custom" and plan.custom_anchors is not None:
        if pin_in_world:
            return Vector(plan.custom_anchors[t])
        return Vector(plan.custom_anchors[t]) + Vector((0.0, 0.0, z_shift))

    if plan.anchor_mode == "chest_guard":
        C_ch = mw @ arm.pose.bones["DEF-spine.002"].head
        cf = Vector(plan.chest_fwds[t]).normalized()
        guard_dist = recipe.resolve_guard_dist_m(plan.defaults)
        guard_z = recipe.resolve_guard_z_m(default_chest_z, plan.defaults)
        w_mid_z = 0.5 * (mf["W_r"].z + mf["W_l"].z) + dz_gnd
        breath_dz = w_mid_z - w_mid_z_ref
        guard_x_off = recipe.resolve_guard_x_offset_m(plan.defaults)
        grip_mid = Vector((C_ch.x + cf.x * guard_dist + guard_x_off, C_ch.y + cf.y * guard_dist, guard_z + breath_dz))
        return (grip_mid - sdir * (sep * 0.5)) if front_hand == "L" else (grip_mid + sdir * (sep * 0.5))

    if plan.anchor_mode == "chest_arc":
        C_ch = mw @ arm.pose.bones["DEF-spine.002"].head
        cf = Vector(plan.chest_fwds[t]).normalized()
        arc_r = recipe.resolve_arc_radius(plan.defaults)
        arc_z = recipe.resolve_arc_z(default_chest_z, plan.defaults)
        w_opt_z = 0.5 * (mf["W_r"].z + mf["W_l"].z) + z_shift
        z_blend = recipe.resolve_plane_z_blend(plan.defaults, anchor_mode="chest_arc")
        grip_mid = Vector((C_ch.x + cf.x * arc_r, C_ch.y + cf.y * arc_r, w_opt_z * (1.0 - z_blend) + arc_z * z_blend))
        return (grip_mid - sdir * (sep * 0.5)) if front_hand == "L" else (grip_mid + sdir * (sep * 0.5))

    # Wrist-anchored modes (`wrist_midpoint` or default `wrist_r`), both honoring optional `plane_z`
    is_midpoint = plan.anchor_mode == "wrist_midpoint"
    anchor = (mf["W_r"].lerp(mf["W_l"], 0.5) if is_midpoint else mf["W_r"]) + Vector((0.0, 0.0, z_shift))
    if recipe.plane_z is not None:
        pz_blend = recipe.resolve_plane_z_blend(plan.defaults, anchor_mode=plan.anchor_mode)
        anchor.z = anchor.z * (1.0 - pz_blend) + recipe.plane_z * pz_blend
    if is_midpoint:
        return (anchor - sdir * (sep * 0.5)) if front_hand == "L" else (anchor + sdir * (sep * 0.5))
    return anchor


def _resolve_npz_path(raw_path: str, config_dir: Path | None = None) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    if config_dir is not None:
        cand = config_dir / p
        if cand.is_file():
            return str(cand.resolve())
    if p.is_file():
        return str(p.resolve())
    repo_cand = REPO_ROOT / p
    if repo_cand.is_file():
        return str(repo_cand.resolve())
    return str((config_dir / p).resolve()) if config_dir is not None else str(p.resolve())


def _fallback_hand_to_forearm_rest(arm, side: str, profile: cs.RigProfile | None = None) -> dict:
    prof = cs.coerce_rig_profile(profile)
    f_bn = prof.resolve_def_bone(f"forearm.{side}")
    h_bn = prof.resolve_def_bone(f"hand.{side}")
    if f_bn not in arm.data.bones or h_bn not in arm.data.bones:
        raise RuntimeError(f"Missing rest bone {f_bn!r} or {h_bn!r} needed for arm_mode='ik-hand'.")
    mw = arm.matrix_world
    R_f = (mw @ arm.data.bones[f_bn].matrix_local).to_3x3()
    R_h = (mw @ arm.data.bones[h_bn].matrix_local).to_3x3()
    return {"R_hand_to_forearm_rest": R_f.transposed() @ R_h}


def retarget_decoupled_action(
    arm,
    cfg: dict | cs.MotionActionRecipe,
    M_align,
    sole_offsets,
    grip_r,
    grip_l,
    ctrl_names,
    *,
    profile: cs.RigProfile | None = None,
    registry: strat.StrategyRegistry | None = None,
    base_policy: cs.HumanoidRetargetPolicy | None = None,
    config_dir: Path | None = None,
):
    """Retarget a `CanonicalMotion v3` `.npz` clip via `StrategyRegistry`, typed `MotionActionRecipe`, & `FrameSolverState`."""
    reg = registry if registry is not None else strat.create_default_registry()
    pol = base_policy if base_policy is not None else cs.DEFAULT_HUMANOID_POLICY
    recipe = strat.parse_action_recipe(
        cfg,
        solver="motion",
        registry=reg,
        base_policy=pol,
        recipe_dir=config_dir,
    )
    assert isinstance(recipe, cs.MotionActionRecipe)
    cfg_dict = recipe.to_dict()
    profile = cs.coerce_rig_profile(profile)
    weapon_spec = profile.weapon_spec
    action_name = recipe.action

    arm_mode = recipe.arm_mode
    if arm_mode in ("weapon-carry", "weapon-2hand") and not weapon_spec.enabled:
        raise ValueError(f"arm_mode={arm_mode!r} is disabled by RigProfile weapon_spec.enabled=False.")

    carry_hand = recipe.carry_hand
    if arm_mode in ("weapon-carry", "weapon-2hand"):
        required_bones = [weapon_spec.ctrl_weapon_bone]
        if arm_mode == "weapon-2hand":
            required_bones.extend([weapon_spec.mch_grip_r_bone, weapon_spec.mch_grip_l_bone])
        missing_wb = [b for b in required_bones if b not in arm.pose.bones]
        if missing_wb:
            raise RuntimeError(
                f"arm_mode={arm_mode!r} requires weapon bones {missing_wb} in armature {arm.name!r}."
            )
        if arm_mode == "weapon-carry" and (grip_r if carry_hand == "R" else grip_l) is None:
            raise RuntimeError(
                f"arm_mode='weapon-carry' requires curled finger grip measurements for carry_hand={carry_hand!r}."
            )
        if arm_mode == "weapon-2hand" and (grip_r is None or grip_l is None):
            raise RuntimeError("arm_mode='weapon-2hand' requires curled finger grip measurements for both hands.")

    weapon_strategy_name = recipe.weapon_strategy
    strategy_fn = reg.get_weapon_strategy(weapon_strategy_name) if arm_mode == "weapon-2hand" else None

    posture_mods = list(recipe.posture_modifiers)
    posture_set = set(posture_mods)
    clavicle_mode = recipe.clavicle.mode
    clavicle_gain = recipe.clavicle.gain
    clavicle_elev_limits = recipe.clavicle.elev_limits_deg
    clavicle_protract_limits = recipe.clavicle.protract_limits_deg
    r_preset, l_preset = recipe.r_preset, recipe.l_preset

    npz_path = _resolve_npz_path(recipe.npz, config_dir=config_dir)
    motion = mc.load_canonical_motion(npz_path)

    if clavicle_mode != "rig_auto":
        base.validate_clavicle_target_bones(arm, profile)

    src_fps = float(motion.fps)
    rot_all = motion.joint_rot_world  # (N_all, J, 3, 3)
    tr_all = motion.root_transl  # (N_all, 3)
    j3_all = motion.joint_pos_world  # (N_all, J, 3)
    N_all = motion.num_frames

    idx_hips = motion.joint_index("hips")
    idx_hand_l = motion.joint_index("hand.L")
    idx_hand_r = motion.joint_index("hand.R")

    if recipe.t_start is not None and recipe.t_end is not None:
        i0 = max(0, min(N_all - 2, int(round(recipe.t_start * src_fps))))
        i1 = max(i0 + 2, min(N_all - 1, int(round(recipe.t_end * src_fps))))
    else:
        i0 = max(0, recipe.f_start if recipe.f_start is not None else 0)
        i1 = min(N_all - 1, recipe.f_end if recipe.f_end is not None else N_all - 1)

    denoise_mode = recipe.denoise.mode
    denoise_fn = reg.get_denoise_strategy(denoise_mode)
    j3_slice = j3_all[i0 : i1 + 1]
    rot_slice = rot_all[i0 : i1 + 1]
    tr_slice = tr_all[i0 : i1 + 1]
    denoise_cfg = dict(cfg_dict)
    # `denoise.vel_smooth_s` is policy-level only (rejected as an ActionRecipe key per PR #38 REV-3).
    if recipe.denoise.vel_smooth_s != cs.DEFAULT_DENOISE_VEL_SMOOTH_S:
        denoise_cfg["denoise_vel_smooth_s"] = recipe.denoise.vel_smooth_s
    denoised = mflt.validate_denoised_motion(
        denoise_fn(j3_slice, rot_slice, tr_slice, src_fps, denoise_cfg),
        expected_pos_shape=j3_slice.shape,
        expected_rot_shape=rot_slice.shape,
        expected_transl_shape=tr_slice.shape,
        strategy_name=denoise_mode,
    )
    tr_w = denoised.root_transl
    j3_w = denoised.joint_pos_world

    target_frames = recipe.resolve_target_frames(
        source_frames=len(tr_w),
        src_fps=src_fps,
        fps_out=pol.solver.default_fps_out,
    )
    if recipe.ping_pong_loop:
        u = np.linspace(0.0, 1.0, target_frames, dtype=np.float64)
        src_u = 0.5 * (1.0 - np.cos(2.0 * math.pi * u))
        grid = src_u * max(len(tr_w) - 1, 1)
    else:
        grid = build_timing_sample_grid(len(tr_w), target_frames, recipe.timing_knots)
    if denoised.joint_quat_world is not None:
        rot_w = mc.resample_quats_to_mat3(denoised.joint_quat_world, grid)
    else:
        rot_w = mc.resample_rotations_at_grid(denoised.joint_rot_world, grid)
    tr = resample_array_at_grid(tr_w, grid)
    j3 = resample_array_at_grid(j3_w, grid)

    # Optional hand-pose observation stream (WiLoR or SOMA-77 derived)
    has_hands = (
        motion.palm_normal_world is not None
        and motion.thumb_axis_world is not None
        and motion.hand_conf is not None
        and recipe.use_hand_obs
    )
    if has_hands:
        h_palm_gv = resample_array_at_grid(motion.palm_normal_world[i0 : i1 + 1], grid)
        h_thumb_gv = resample_array_at_grid(motion.thumb_axis_world[i0 : i1 + 1], grid)
        h_conf = resample_array_at_grid(motion.hand_conf[i0 : i1 + 1], grid)
        h_curl = (
            resample_array_at_grid(motion.finger_curl[i0 : i1 + 1], grid)
            if motion.finger_curl is not None
            else None
        )
    else:
        h_palm_gv = h_thumb_gv = h_conf = h_curl = None

    # Optional external video priors
    vid_jump_z = (
        resample_array_at_grid(motion.jump_z_m[i0 : i1 + 1], grid)
        if motion.jump_z_m is not None and recipe.use_video_jump
        else None
    )
    vid_pitch_deg = (
        resample_array_at_grid(motion.weapon_pitch_deg[i0 : i1 + 1], grid)
        if motion.weapon_pitch_deg is not None and recipe.use_video_pitch
        else None
    )
    fc_weights: np.ndarray | None = None
    if recipe.foot_contact.use_foot_contact_grounding:
        if motion.foot_contact_prob is not None:
            fc_resamp = np.clip(resample_array_at_grid(motion.foot_contact_prob[i0 : i1 + 1], grid), 0.0, 1.0)
            fc_weights = mc.compute_foot_contact_weights(
                fc_resamp,
                low=recipe.foot_contact.foot_contact_low,
                high=recipe.foot_contact.foot_contact_high,
            )
        else:
            print(
                f"[MOTION->RIG] `{action_name}` requested use_foot_contact_grounding=True, "
                "but motion NPZ has no foot_contact_prob; degrading to legacy grounding.",
                flush=True,
            )

    src_leg_span = mc.compute_motion_leg_span_m(motion)
    mw = arm.matrix_world
    hips_def = profile.resolve_def_bone("hips")
    chest_def = profile.resolve_def_bone("chest")
    foot_l_def = profile.resolve_def_bone("foot.L")
    foot_r_def = profile.resolve_def_bone("foot.R")

    ws_hip_z = (mw @ arm.data.bones[hips_def].head_local).z
    ws_ank_z = (mw @ arm.data.bones[foot_l_def].head_local).z
    default_chest_z = (mw @ arm.data.bones[chest_def].head_local).z
    leg_ratio = (ws_hip_z - ws_ank_z) / src_leg_span

    yaw_deg = recipe.yaw_deg
    if yaw_deg is None:
        fwd_xy_arr = np.zeros((target_frames, 2), dtype=np.float64)
        for t in range(target_frames):
            m0 = rot_w[t, idx_hips]
            R_h_yup = Matrix((
                (float(m0[0, 0]), float(m0[0, 1]), float(m0[0, 2])),
                (float(m0[1, 0]), float(m0[1, 1]), float(m0[1, 2])),
                (float(m0[2, 0]), float(m0[2, 1]), float(m0[2, 2])),
            ))
            R0 = base.R_GV2BL @ R_h_yup @ base.R_GV2BL_T
            fwd = R0 @ Vector((0.0, -1.0, 0.0))
            fwd_xy_arr[t, 0] = float(fwd.x)
            fwd_xy_arr[t, 1] = float(fwd.y)
        yaw_deg = strat.compute_auto_facing_yaw_deg(fwd_xy_arr, mode=recipe.yaw_align_mode)
    R_yaw = Matrix.Rotation(math.radians(float(yaw_deg)), 3, "Z")

    root_bl = [
        R_yaw @ (base.R_GV2BL @ Vector((float(tr[t, 0]), float(tr[t, 1]), float(tr[t, 2]))))
        for t in range(target_frames)
    ]
    xy_origin = Vector((root_bl[0].x, root_bl[0].y, 0.0))
    xy_scale = recipe.xy_motion_scale
    z_base_src = float(np.percentile([p.z for p in root_bl], ROOT_Z_BASE_PERCENTILE))
    body_map = _resolve_body_map(profile)
    ctrl_map = dict(body_map)
    hips_ctrl = ctrl_map.get("hips", "CTRL-hips")
    clav_ctrl = profile.resolve_clavicle_ctrl_bones()
    clav_auto = profile.resolve_clavicle_auto_bones()
    upper_arm_ctrls = {
        side: ctrl_map.get(f"upper_arm.{side}", f"CTRL-upper_arm.{side}")
        for side in ("L", "R")
    }
    clavicle_canonical_joints = frozenset({"clavicle.L", "clavicle.R"})
    non_hip_body_map = [
        (cj, bn)
        for cj, bn in body_map
        if cj != "hips" and cj not in clavicle_canonical_joints
    ]
    arm_canonical_joints = frozenset(
        {"upper_arm.L", "forearm.L", "hand.L", "upper_arm.R", "forearm.R", "hand.R"}
    )
    hips_rest_pos = mw @ arm.data.bones[hips_ctrl].head_local

    # Pass 1: Apply real-human body prior to measure grounding + live shoulders, elbows & wrists
    if arm.animation_data is None:
        arm.animation_data_create()
    base.reset_all_ctrl_bones(arm)
    arm.animation_data.action = None
    sole_zs = []
    mocap_frames = []
    j3_wl_arr = np.zeros((target_frames, 3), dtype=np.float64)
    j3_wr_arr = np.zeros((target_frames, 3), dtype=np.float64)

    pass1_auto_cons = base.mute_clavicle_auto_bones(arm, clav_auto) if clavicle_mode != "rig_auto" else []
    head_def = profile.resolve_def_bone("head")
    shin_l_def = profile.resolve_def_bone("shin.L")
    shin_r_def = profile.resolve_def_bone("shin.R")
    try:
        for t in range(target_frames):
            R_bl = base.build_canonical_global_rots_bl(rot_w[t], motion.joint_names, R_yaw)
            dp_xy = (Vector((root_bl[t].x, root_bl[t].y, 0.0)) - xy_origin) * leg_ratio * xy_scale
            dp_z = (root_bl[t].z - z_base_src) * leg_ratio
            h_world = hips_rest_pos + Vector((dp_xy.x, dp_xy.y, dp_z))
            base.set_pose_bone_world_transform(arm, arm.pose.bones[hips_ctrl], h_world, R_bl["hips"] @ M_align[hips_ctrl])
            for side in ("L", "R"):
                if clav_ctrl[side] in arm.pose.bones:
                    arm.pose.bones[clav_ctrl[side]].rotation_euler = (0.0, 0.0, 0.0)
            for cj, bn in non_hip_body_map:
                if cj in R_bl and bn in arm.pose.bones and bn in M_align:
                    base.set_pose_bone_world_rot(arm, arm.pose.bones[bn], R_bl[cj] @ M_align[bn])
            for side in ("L", "R"):
                fa_bn = ctrl_map.get(f"forearm.{side}", f"CTRL-forearm.{side}")
                if fa_bn in arm.pose.bones:
                    arm.pose.bones[fa_bn].rotation_euler.y = 0.0
            bpy.context.view_layer.update()

            zl = (mw @ arm.pose.bones[foot_l_def].head).z - sole_offsets["L"]
            zr = (mw @ arm.pose.bones[foot_r_def].head).z - sole_offsets["R"]
            sole_zs.append(min(zl, zr))

            wl_gv = R_yaw @ (base.R_GV2BL @ Vector((float(j3[t, idx_hand_l, 0]), float(j3[t, idx_hand_l, 1]), float(j3[t, idx_hand_l, 2]))))
            wr_gv = R_yaw @ (base.R_GV2BL @ Vector((float(j3[t, idx_hand_r, 0]), float(j3[t, idx_hand_r, 1]), float(j3[t, idx_hand_r, 2]))))
            j3_wl_arr[t] = (wl_gv.x, wl_gv.y, wl_gv.z)
            j3_wr_arr[t] = (wr_gv.x, wr_gv.y, wr_gv.z)

            c_ch_pos = (mw @ arm.pose.bones[chest_def].head).copy()
            k_l_pos = (mw @ arm.pose.bones[shin_l_def].head).copy() if shin_l_def in arm.pose.bones else h_world.copy()
            k_r_pos = (mw @ arm.pose.bones[shin_r_def].head).copy() if shin_r_def in arm.pose.bones else h_world.copy()
            h_b_pos = (mw @ arm.pose.bones[head_def].head).copy() if head_def in arm.pose.bones else c_ch_pos.copy()
            h_t_pos = (mw @ arm.pose.bones[head_def].tail).copy() if head_def in arm.pose.bones else c_ch_pos.copy()

            mocap_frames.append(
                {
                    "R_bl": R_bl,
                    "h_world": h_world,
                    "C_ch": c_ch_pos,
                    "S_r": (mw @ arm.pose.bones["DEF-upper_arm.R"].head).copy(),
                    "E_r": (mw @ arm.pose.bones["DEF-forearm.R"].head).copy(),
                    "W_r": (mw @ arm.pose.bones["DEF-hand.R"].head).copy(),
                    "S_l": (mw @ arm.pose.bones["DEF-upper_arm.L"].head).copy(),
                    "E_l": (mw @ arm.pose.bones["DEF-forearm.L"].head).copy(),
                    "W_l": (mw @ arm.pose.bones["DEF-hand.L"].head).copy(),
                    "K_l": k_l_pos,
                    "K_r": k_r_pos,
                    "H_b": h_b_pos,
                    "H_t": h_t_pos,
                }
            )
    finally:
        if pass1_auto_cons:
            for c, was_muted in pass1_auto_cons:
                c.mute = was_muted
            bpy.context.view_layer.update()

    floor_z = recipe.foot_contact.floor_z
    dz_gnd = floor_z - float(np.percentile(sole_zs, SOLE_Z_GROUND_PERCENTILE))
    _frame_pos_keys = ("h_world", "C_ch", "S_r", "E_r", "W_r", "S_l", "E_l", "W_l", "K_l", "K_r", "H_b", "H_t")
    dz_v = Vector((0.0, 0.0, dz_gnd))
    for mf_t in mocap_frames:
        for k_pos in _frame_pos_keys:
            mf_t[k_pos] = mf_t[k_pos] + dz_v
    w_mid_z_ref = float(np.mean([0.5 * (m["W_r"].z + m["W_l"].z) for m in mocap_frames]))

    # Dispatch WeaponTrajectoryStrategy via StrategyRegistry (zero scattered if/elif!)
    front_hand = recipe.front_hand
    plan: strat.WeaponTrajectoryPlan | None = None
    world_axis_aux: strat._WorldAxisSolverAux | None = None
    if strategy_fn is not None:
        kin_in = strat.BodyKinematicsInput(
            C_ch=np.array([tuple(m["C_ch"]) for m in mocap_frames], dtype=np.float64),
            S_l=np.array([tuple(m["S_l"]) for m in mocap_frames], dtype=np.float64),
            E_l=np.array([tuple(m["E_l"]) for m in mocap_frames], dtype=np.float64),
            W_l=np.array([tuple(m["W_l"]) for m in mocap_frames], dtype=np.float64),
            S_r=np.array([tuple(m["S_r"]) for m in mocap_frames], dtype=np.float64),
            E_r=np.array([tuple(m["E_r"]) for m in mocap_frames], dtype=np.float64),
            W_r=np.array([tuple(m["W_r"]) for m in mocap_frames], dtype=np.float64),
            j3_wrist_l=j3_wl_arr,
            j3_wrist_r=j3_wr_arr,
            video_weapon_pitch_deg=vid_pitch_deg,
            hips=np.array([tuple(m["h_world"]) for m in mocap_frames], dtype=np.float64),
            knee_l=np.array([tuple(m["K_l"]) for m in mocap_frames], dtype=np.float64),
            knee_r=np.array([tuple(m["K_r"]) for m in mocap_frames], dtype=np.float64),
            head_base=np.array([tuple(m["H_b"]) for m in mocap_frames], dtype=np.float64),
            head_top=np.array([tuple(m["H_t"]) for m in mocap_frames], dtype=np.float64),
        )
        strategy_cfg = {**cfg_dict, "floor_z": floor_z}
        if weapon_strategy_name == "world_axis":
            plan, world_axis_aux = strat.solve_world_axis_with_aux(kin_in, strategy_cfg, weapon_spec)
        else:
            plan = strategy_fn(kin_in, strategy_cfg, weapon_spec)
        strat.validate_weapon_trajectory_plan(plan, target_frames, strategy_name=weapon_strategy_name)
        strat.apply_recipe_plan_overrides(plan, cfg_dict)

        if world_axis_aux is not None and world_axis_aux.body_tilt_rots is not None:
            for t in range(target_frames):
                rm_np = world_axis_aux.body_tilt_rots[t]
                R_t = Matrix(
                    (
                        (float(rm_np[0, 0]), float(rm_np[0, 1]), float(rm_np[0, 2])),
                        (float(rm_np[1, 0]), float(rm_np[1, 1]), float(rm_np[1, 2])),
                        (float(rm_np[2, 0]), float(rm_np[2, 1]), float(rm_np[2, 2])),
                    )
                )
                mf_t = mocap_frames[t]
                piv_t = mf_t["W_r"].lerp(mf_t["W_l"], 0.5)
                for k_pos in _frame_pos_keys:
                    mf_t[k_pos] = piv_t + R_t @ (mf_t[k_pos] - piv_t)
                mf_t["R_bl"] = {cj_k: R_t @ R_j for cj_k, R_j in mf_t["R_bl"].items()}

        if world_axis_aux is not None and world_axis_aux.root_offset_xyz is not None:
            for t in range(target_frames):
                ro_v = Vector(
                    (
                        float(world_axis_aux.root_offset_xyz[t, 0]),
                        float(world_axis_aux.root_offset_xyz[t, 1]),
                        float(world_axis_aux.root_offset_xyz[t, 2]),
                    )
                )
                mf_t = mocap_frames[t]
                for k_pos in _frame_pos_keys:
                    mf_t[k_pos] = mf_t[k_pos] + ro_v
            w_mid_z_ref = float(np.mean([0.5 * (m["W_r"].z + m["W_l"].z) for m in mocap_frames]))

        # Optional strategy-supplied body-yaw override
        if plan.body_yaws_rad is not None:
            pelvis_share = recipe.resolve_pelvis_share(plan.defaults)
            for t in range(target_frames):
                by = float(plan.body_yaws_rad[t])
                Rp = Matrix.Rotation(by * pelvis_share, 3, "Z")
                sp = by * (1.0 - pelvis_share)
                Rs1 = Matrix.Rotation(sp * BODY_YAW_SPINE1_SHARE, 3, "Z")
                Rs2 = Matrix.Rotation(sp * BODY_YAW_SPINE2_SHARE, 3, "Z")
                Rs3 = Matrix.Rotation(sp * BODY_YAW_SPINE3_SHARE, 3, "Z")
                mf = mocap_frames[t]
                R_bl = dict(mf["R_bl"])
                for cj_k, R_delta in (
                    ("hips", Rp),
                    ("spine.001", Rs1 @ Rp),
                    ("spine.002", Rs2 @ Rs1 @ Rp),
                    ("spine.003", Rs3 @ Rs2 @ Rs1 @ Rp),
                    ("clavicle.L", Rs3 @ Rs2 @ Rs1 @ Rp),
                    ("clavicle.R", Rs3 @ Rs2 @ Rs1 @ Rp),
                    ("neck", Rs3 @ Rs2 @ Rs1 @ Rp),
                ):
                    if cj_k in R_bl:
                        R_bl[cj_k] = R_delta @ R_bl[cj_k]
                mf["R_bl"] = R_bl

    # Transform WiLoR hand observation vectors into Blender Z-up world
    palm_bl = thumb_bl = None
    if has_hands:
        palm_bl = np.zeros((target_frames, 2, 3), dtype=np.float64)
        thumb_bl = np.zeros((target_frames, 2, 3), dtype=np.float64)
        for t in range(target_frames):
            for s_i in (0, 1):
                pv = R_yaw @ (base.R_GV2BL @ Vector(h_palm_gv[t, s_i]))
                tv = R_yaw @ (base.R_GV2BL @ Vector(h_thumb_gv[t, s_i]))
                palm_bl[t, s_i] = np.array(pv.normalized()) if pv.length > EPS_NORM else np.array([0.0, 0.0, 1.0])
                thumb_bl[t, s_i] = np.array(tv.normalized()) if tv.length > EPS_NORM else np.array([1.0, 0.0, 0.0])

    # Vote grip signs for weapon-2hand
    r_gs = recipe.resolve_r_grip_sign()
    l_gs = recipe.resolve_l_grip_sign()
    if arm_mode == "weapon-2hand" and plan is not None:
        voted_sides: set[str] = set()
        if has_hands and (recipe.r_grip_sign is None or recipe.l_grip_sign is None):
            for side, s_i, explicit_gs in (("R", 1, recipe.r_grip_sign), ("L", 0, recipe.l_grip_sign)):
                if explicit_gs is not None:
                    voted_sides.add(side)
                    continue
                w_sum = 0.0
                dot_sum = 0.0
                for t in range(target_frames):
                    w = max(HAND_OBS_MIN_CONF_WEIGHT, float(h_conf[t, s_i]))
                    dot_sum += w * float(np.dot(thumb_bl[t, s_i], plan.dirs[t]))
                    w_sum += w
                mean_dot = dot_sum / max(w_sum, EPS_QUAT)
                if abs(mean_dot) >= HAND_OBS_GRIP_VOTE_MIN_ABS_DOT:
                    gs_obs = +1.0 if mean_dot >= 0.0 else -1.0
                    if side == "R":
                        r_gs = gs_obs
                    else:
                        l_gs = gs_obs
                    voted_sides.add(side)
        if any(
            explicit_gs is None and side not in voted_sides
            for side, explicit_gs in (("R", recipe.r_grip_sign), ("L", recipe.l_grip_sign))
        ):
            sample_ts = np.linspace(0, target_frames - 1, min(GRIP_VOTE_SAMPLE_COUNT, target_frames), dtype=int)
            for side, gd, explicit_gs in (("R", grip_r, recipe.r_grip_sign), ("L", grip_l, recipe.l_grip_sign)):
                if explicit_gs is not None or side in voted_sides:
                    continue
                scores = {}
                for gs in (+1.0, -1.0):
                    tot = 0.0
                    for t_idx in sample_ts:
                        ti = int(t_idx)
                        mf = mocap_frames[ti]
                        sdir = Vector(plan.dirs[ti]).normalized()
                        pole = Vector(plan.poles_r[ti] if side == "R" else plan.poles_l[ti])
                        pole = (
                            pole.normalized()
                            if pole.length > EPS_NORM
                            else Vector((-1.0 if side == "R" else 1.0, GRIP_VOTE_POLE_Y, GRIP_VOTE_POLE_Z)).normalized()
                        )
                        c_ch = mf["C_ch"]
                        S = mf[f"S_{side.lower()}"]
                        if plan.body_yaws_rad is not None:
                            R_by = Matrix.Rotation(float(plan.body_yaws_rad[ti]), 3, "Z")
                            S = c_ch + R_by @ (S - c_ch)
                        if plan.anchor_mode == "custom" and plan.custom_anchors is not None:
                            r_anchor = Vector(plan.custom_anchors[ti])
                            sep_t = float(plan.seps[ti])
                            if side == "R":
                                W = r_anchor
                            else:
                                W = (r_anchor + sdir * sep_t) if front_hand == "L" else (r_anchor - sdir * sep_t)
                            E = S.lerp(W, 0.5) + pole * GRIP_VOTE_ELBOW_OFFSET_M
                        elif plan.anchor_mode in ("chest_arc", "chest_guard"):
                            cf = Vector(plan.chest_fwds[ti]).normalized()
                            r_d = (
                                recipe.resolve_arc_radius(plan.defaults)
                                if plan.anchor_mode == "chest_arc"
                                else recipe.resolve_guard_dist_m(plan.defaults)
                            )
                            grip_mid = Vector((c_ch.x + cf.x * r_d, c_ch.y + cf.y * r_d, c_ch.z))
                            sep_t = float(plan.seps[ti])
                            W = (grip_mid + sdir * (sep_t * 0.5)) if side == front_hand else (grip_mid - sdir * (sep_t * 0.5))
                            E = S.lerp(W, 0.5) + pole * GRIP_VOTE_ELBOW_OFFSET_M
                        else:
                            E = mf[f"E_{side.lower()}"]
                            W = mf[f"W_{side.lower()}"]
                            if plan.body_yaws_rad is not None:
                                E = c_ch + R_by @ (E - c_ch)
                                W = c_ch + R_by @ (W - c_ch)
                        _, R_f_w = base.build_v2_arm_frames(S, E, W, pole)
                        ref = Vector((0, 0, 1)) if abs(sdir.z) < GRIP_VOTE_UP_REF_Z_THRESH else Vector((1, 0, 0))
                        u_v = (ref - sdir * ref.dot(sdir)).normalized()
                        v_v = sdir.cross(u_v).normalized()
                        best_c = SENTINEL_COST
                        for k in range(GRIP_VOTE_PALM_SAMPLES):
                            phi = k * (2.0 * math.pi / float(GRIP_VOTE_PALM_SAMPLES))
                            pc = (u_v * math.cos(phi) + v_v * math.sin(phi)).normalized()
                            Rh = base.build_explicit_grip_hand_rot(sdir, gs, pc, gd)
                            wb, tw = base.decompose_forearm_hand_angles(R_f_w, Rh, gd["R_hand_to_forearm_rest"])
                            c = (
                                wb * GRIP_VOTE_WRIST_BEND_WEIGHT
                                + tw * GRIP_VOTE_TWIST_LINEAR_WEIGHT
                                + max(0.0, tw - pol.solver.tw_free_deg_no_obs) * GRIP_VOTE_TWIST_EXCESS_WEIGHT
                            )
                            if c < best_c:
                                best_c = c
                        tot += best_c
                    scores[gs] = tot
                best_gs = +1.0 if scores[+1.0] <= scores[-1.0] else -1.0
                if side == "R":
                    r_gs = best_gs
                else:
                    l_gs = best_gs

    s_r_rail = recipe.resolve_s_r_rail(weapon_spec) if arm_mode == "weapon-2hand" else 0.0
    carry_rail_pos = recipe.resolve_carry_rail_pos(weapon_spec) if arm_mode == "weapon-carry" else 0.0
    carry_abduction_rad = math.radians(recipe.carry_abduction_deg)
    max_wb_deg = recipe.max_wrist_bend_deg

    # Pass 2: Bake clean 60fps Action on rig CTRL-* bones with explicit FrameSolverState
    old = bpy.data.actions.get(action_name)
    if old:
        bpy.data.actions.remove(old)
    act = bpy.data.actions.new(name=action_name)
    act.use_fake_user = True
    base.reset_all_ctrl_bones(arm)
    arm.animation_data.action = act

    solver_state = strat.FrameSolverState()
    custom_posture_mods = [
        (m_name, reg.get_posture_modifier(m_name))
        for m_name in posture_mods
        if m_name not in strat.BUILTIN_POSTURE_MODIFIERS
    ]

    for t in range(target_frames):
        mf = mocap_frames[t]
        R_bl = mf["R_bl"]
        h_world = mf["h_world"]
        base.set_pose_bone_world_transform(arm, arm.pose.bones[hips_ctrl], h_world, R_bl["hips"] @ M_align[hips_ctrl])
        for side in ("L", "R"):
            if clav_ctrl[side] in arm.pose.bones:
                arm.pose.bones[clav_ctrl[side]].rotation_euler = (0.0, 0.0, 0.0)
        skip_arm_fk = arm_mode in ("ik-hand", "weapon-2hand")
        for cj, bn in non_hip_body_map:
            if skip_arm_fk and cj in arm_canonical_joints:
                continue
            if cj in R_bl and bn in arm.pose.bones and bn in M_align:
                base.set_pose_bone_world_rot(arm, arm.pose.bones[bn], R_bl[cj] @ M_align[bn])
        for side in ("L", "R"):
            if not skip_arm_fk:
                fa_bn = ctrl_map.get(f"forearm.{side}", f"CTRL-forearm.{side}")
                if fa_bn in arm.pose.bones:
                    arm.pose.bones[fa_bn].rotation_euler.y = 0.0
        bpy.context.view_layer.update()

        # Airborne jump lift + C1-blended grounded dual-foot 2-bone IK
        raw_jl = float(vid_jump_z[t]) * recipe.jump_scale if vid_jump_z is not None else 0.0
        air_th = recipe.airborne_thresh_m
        t_air = max(0.0, min(1.0, (raw_jl - air_th) / AIRBORNE_RAMP_HEIGHT_M))
        w_air = t_air * t_air * (SMOOTHSTEP_COEFF - 2.0 * t_air)
        w_gnd = 1.0 - w_air
        jump_lift = raw_jl * w_air
        hip_drop = 0.0

        def _offset_hips_z(dz_val: float) -> None:
            pb_h = arm.pose.bones["CTRL-hips"]
            cur_hp = (mw @ pb_h.head).copy()
            cur_hR = (mw @ pb_h.matrix).to_3x3()
            base.set_pose_bone_world_transform(arm, pb_h, cur_hp + Vector((0.0, 0.0, dz_val)), cur_hR)
            bpy.context.view_layer.update()

        if fc_weights is not None:
            sole_z_l = (mw @ arm.pose.bones["DEF-foot.L"].head).z - sole_offsets["L"] + jump_lift
            sole_z_r = (mw @ arm.pose.bones["DEF-foot.R"].head).z - sole_offsets["R"] + jump_lift
            w_l_fc, w_r_fc = mc.gate_foot_contact_by_height(
                float(fc_weights[t, 0]) * w_gnd,
                float(fc_weights[t, 1]) * w_gnd,
                sole_z_l,
                sole_z_r,
                height_low_m=recipe.foot_contact.height_low_m,
                height_high_m=recipe.foot_contact.height_high_m,
                penetration_ramp_m=recipe.foot_contact.penetration_ramp_m,
                floor_z=floor_z,
            )
            w_air = max(w_air, 1.0 - max(w_l_fc, w_r_fc))
            # Solve contact-weighted leg grounding from unlifted hips first (matching legacy
            # plant_both_feet transition contract), then apply jump_lift so grounding never cancels lift.
            hip_drop = base.ground_feet_weighted_2bone_ik(arm, sole_offsets, w_l_fc, w_r_fc, floor_z=floor_z)
            if jump_lift > EPS_NORM:
                _offset_hips_z(jump_lift)
        elif recipe.plant_both_feet and w_gnd > EPS_NORM:
            if w_gnd >= GROUND_FULL_WEIGHT_EPS:
                hip_drop = base.ground_both_feet_2bone_ik(arm, sole_offsets, floor_z=floor_z)
            else:
                leg_bones = [f"CTRL-{p}.{s}" for s in ("L", "R") for p in ("thigh", "shin", "foot", "toe")]
                air_quats = {bn: arm.pose.bones[bn].rotation_euler.to_quaternion() for bn in leg_bones}
                air_hp = (mw @ arm.pose.bones["CTRL-hips"].head).copy()
                air_hR = (mw @ arm.pose.bones["CTRL-hips"].matrix).to_3x3()
                hd_full = base.ground_both_feet_2bone_ik(arm, sole_offsets, floor_z=floor_z)
                gnd_quats = {bn: arm.pose.bones[bn].rotation_euler.to_quaternion() for bn in leg_bones}
                for bn in leg_bones:
                    q_bl = air_quats[bn].slerp(gnd_quats[bn], w_gnd)
                    arm.pose.bones[bn].rotation_euler = q_bl.to_euler("XYZ")
                hip_drop = hd_full * w_gnd
                base.set_pose_bone_world_transform(
                    arm,
                    arm.pose.bones["CTRL-hips"],
                    air_hp + Vector((0.0, 0.0, jump_lift - hip_drop)),
                    air_hR,
                )
                bpy.context.view_layer.update()
        elif jump_lift > EPS_NORM:
            _offset_hips_z(jump_lift)

        vid_pitch_t = float(vid_pitch_deg[t]) if vid_pitch_deg is not None else None
        # Ordered pre-arm posture modifiers (honoring exact recipe `posture_modifiers` sequence)
        custom_mod_map = dict(custom_posture_mods)
        for m_name in posture_mods:
            if m_name == "head_forward_gaze":
                _apply_head_forward_gaze(arm, recipe.head_forward_weight)
            elif m_name in custom_mod_map:
                custom_mod_map[m_name](
                    arm,
                    {
                        "frame": t,
                        "total_frames": target_frames,
                        "cfg": cfg_dict,
                        "w_air": w_air,
                        "phase": "pre_arm",
                        "video_weapon_pitch_deg": vid_pitch_t,
                        "profile": profile,
                    },
                )

        # Arm & Weapon Solve by arm_mode (with shared clavicle_mode + auto-clavicle protection)
        saved_auto_cons = base.mute_clavicle_auto_bones(arm, clav_auto) if clavicle_mode != "rig_auto" else []
        clav_rots: dict[str, Matrix] = {}
        arm_solve_ok = False
        r_clav_src = {"L": R_bl["clavicle.L"], "R": R_bl["clavicle.R"]} if clavicle_mode == "source_2dof" else None
        r_sp3_src = R_bl["spine.003"] if clavicle_mode == "source_2dof" else None
        try:
            if arm_mode == "fk":
                if clavicle_mode != "rig_auto":
                    clav_rots = base.compute_clavicle_world_targets(
                        arm,
                        clavicle_mode,
                        profile=profile,
                        R_sp3_bl=r_sp3_src,
                        R_clav_bl_map=r_clav_src,
                        gain=clavicle_gain,
                        elev_limits_deg=clavicle_elev_limits,
                        protract_limits_deg=clavicle_protract_limits,
                    )
                    base.apply_clavicle_world_targets(
                        arm, clav_rots, clav_ctrl, preserve_upper_arm_ctrls=upper_arm_ctrls
                    )

            elif arm_mode == "ik-hand":
                hand_tgts = {
                    side: mf[f"W_{side.lower()}"] + Vector((0.0, 0.0, -hip_drop + jump_lift))
                    for side in ("L", "R")
                }
                if clavicle_mode != "rig_auto":
                    clav_rots = base.compute_clavicle_world_targets(
                        arm,
                        clavicle_mode,
                        profile=profile,
                        R_sp3_bl=r_sp3_src,
                        R_clav_bl_map=r_clav_src,
                        hand_targets_w=hand_tgts,
                        gain=clavicle_gain,
                        elev_limits_deg=clavicle_elev_limits,
                        protract_limits_deg=clavicle_protract_limits,
                    )
                    base.apply_clavicle_world_targets(arm, clav_rots, clav_ctrl)
                for side, gd in (("L", grip_l), ("R", grip_r)):
                    gd_eff = gd if gd is not None else _fallback_hand_to_forearm_rest(arm, side, profile)
                    pole = mf[f"E_{side.lower()}"] - mf[f"S_{side.lower()}"].lerp(mf[f"W_{side.lower()}"], 0.5)
                    pole = (
                        pole.normalized()
                        if pole.length > EPS_NORM
                        else Vector((+1.0 if side == "L" else -1.0, FALLBACK_POLE_Y, FALLBACK_POLE_Z)).normalized()
                    )
                    base.solve_relaxed_free_arm_ik(arm, side, hand_tgts[side], gd_eff, pole, forearm_roll_deg=0.0)

            elif arm_mode == "weapon-carry":
                if clavicle_mode != "rig_auto":
                    clav_rots = base.compute_clavicle_world_targets(
                        arm,
                        clavicle_mode,
                        profile=profile,
                        R_sp3_bl=r_sp3_src,
                        R_clav_bl_map=r_clav_src,
                        gain=clavicle_gain,
                        elev_limits_deg=clavicle_elev_limits,
                        protract_limits_deg=clavicle_protract_limits,
                    )
                    base.apply_clavicle_world_targets(
                        arm, clav_rots, clav_ctrl, preserve_upper_arm_ctrls=upper_arm_ctrls
                    )
                gd_c = grip_r if carry_hand == "R" else grip_l
                if abs(carry_abduction_rad) > EPS_DIST:
                    s_l_live = mw @ arm.pose.bones["DEF-upper_arm.L"].head
                    s_r_live = mw @ arm.pose.bones["DEF-upper_arm.R"].head
                    v_lr_live = s_l_live - s_r_live
                    cf_live = Vector((v_lr_live.x, v_lr_live.y, 0.0)).cross(Vector((0.0, 0.0, 1.0)))
                    cf_live = cf_live.normalized() if cf_live.length > EPS_NORM else Vector((0.0, -1.0, 0.0))
                    sgn_ab = +1.0 if carry_hand == "L" else -1.0
                    R_abd = Matrix.Rotation(carry_abduction_rad * sgn_ab, 3, cf_live)
                    R_u_cur = (mw @ arm.pose.bones[f"DEF-upper_arm.{carry_hand}"].matrix).to_3x3()
                    base.set_pose_bone_world_rot(arm, arm.pose.bones[f"CTRL-upper_arm.{carry_hand}"], R_abd @ R_u_cur)
                    bpy.context.view_layer.update()

                R_f_cur = (mw @ arm.pose.bones[f"DEF-forearm.{carry_hand}"].matrix).to_3x3()
                R_h_cur = (mw @ arm.pose.bones[f"DEF-hand.{carry_hand}"].matrix).to_3x3()
                R_h_safe = _clamp_wrist_world_rot(R_f_cur, R_h_cur, gd_c["R_hand_to_forearm_rest"], max_wb_deg)
                base.set_pose_bone_world_rot(arm, arm.pose.bones[f"CTRL-hand.{carry_hand}"], R_h_safe)
                arm.pose.bones[f"CTRL-forearm.{carry_hand}"].rotation_euler.y = 0.0
                bpy.context.view_layer.update()

                hm_live = mw @ arm.pose.bones[f"DEF-hand.{carry_hand}"].matrix
                grip_ctr_w = hm_live @ gd_c["grip_ctr_loc"]
                s_ax = (hm_live.to_3x3() @ gd_c["weapon_ax_loc"]).normalized()
                if "weapon_floor_clamp" in posture_set:
                    s_ax_np = strat.clamp_weapon_axis_floor_np(
                        np.array([grip_ctr_w.x, grip_ctr_w.y, grip_ctr_w.z]),
                        np.array([s_ax.x, s_ax.y, s_ax.z]),
                        carry_rail_pos,
                        weapon_spec.half_length_m,
                        recipe.weapon_floor_z,
                    )
                    s_ax = Vector((float(s_ax_np[0]), float(s_ax_np[1]), float(s_ax_np[2]))).normalized()
                up_ref = Vector((0.0, 0.0, 1.0)) if abs(s_ax.z) < WEAPON_UP_REF_Z_THRESH else Vector((1.0, 0.0, 0.0))
                x_st = s_ax.cross(up_ref).normalized()
                z_st = x_st.cross(s_ax).normalized()
                R_weapon_w = Matrix((x_st, s_ax, z_st)).transposed()
                C_weapon = grip_ctr_w - s_ax * carry_rail_pos
                base.set_pose_bone_world_transform(arm, arm.pose.bones[weapon_spec.ctrl_weapon_bone], C_weapon, R_weapon_w)
                if carry_hand == "R":
                    if weapon_spec.mch_grip_r_bone in arm.pose.bones:
                        arm.pose.bones[weapon_spec.mch_grip_r_bone].location = Vector((0.0, carry_rail_pos, 0.0))
                    if weapon_spec.mch_grip_l_bone in arm.pose.bones:
                        # Park unused MCH-grip.L at rail offset (carry_rail_pos + grip_l_rest_offset_y) -> local Y = carry_rail_pos
                        arm.pose.bones[weapon_spec.mch_grip_l_bone].location = Vector((0.0, carry_rail_pos, 0.0))
                else:
                    if weapon_spec.mch_grip_l_bone in arm.pose.bones:
                        arm.pose.bones[weapon_spec.mch_grip_l_bone].location = Vector((0.0, carry_rail_pos - weapon_spec.grip_l_rest_offset_y, 0.0))
                    if weapon_spec.mch_grip_r_bone in arm.pose.bones:
                        # Park unused MCH-grip.R at rail offset (carry_rail_pos - grip_l_rest_offset_y)
                        arm.pose.bones[weapon_spec.mch_grip_r_bone].location = Vector((0.0, carry_rail_pos - weapon_spec.grip_l_rest_offset_y, 0.0))
                bpy.context.view_layer.update()

            elif arm_mode == "weapon-2hand" and plan is not None:
                pole_r = Vector(plan.poles_r[t])
                pole_r = (
                    pole_r.normalized()
                    if pole_r.length > EPS_NORM
                    else Vector((-FALLBACK_POLE_X, FALLBACK_POLE_Y, FALLBACK_POLE_Z)).normalized()
                )
                pole_l = Vector(plan.poles_l[t])
                pole_l = (
                    pole_l.normalized()
                    if pole_l.length > EPS_NORM
                    else Vector((+FALLBACK_POLE_X, FALLBACK_POLE_Y, FALLBACK_POLE_Z)).normalized()
                )
                sdir = Vector(plan.dirs[t]).normalized()
                sep = float(plan.seps[t])

                pin_in_world = bool(world_axis_aux.pin_in_world) if world_axis_aux is not None else False
                r_tgt = _compute_anchor_from_plan(
                    arm,
                    t,
                    mf,
                    plan,
                    recipe,
                    0.0,
                    hip_drop,
                    jump_lift,
                    sep,
                    sdir,
                    front_hand,
                    default_chest_z,
                    w_mid_z_ref,
                    pin_in_world=pin_in_world,
                )

                if recipe.s_l_rail_fixed is not None:
                    s_l_rail_t = recipe.s_l_rail_fixed
                    s_r_rail_t = (s_l_rail_t - sep) if front_hand == "L" else (s_l_rail_t + sep)
                elif world_axis_aux is not None and world_axis_aux.s_r_rails is not None and recipe.s_r_rail is None:
                    s_r_rail_t = float(world_axis_aux.s_r_rails[t])
                    s_l_rail_t = (s_r_rail_t + sep) if front_hand == "L" else (s_r_rail_t - sep)
                else:
                    s_r_rail_t = s_r_rail
                    s_l_rail_t = (s_r_rail + sep) if front_hand == "L" else (s_r_rail - sep)

                pref_r_p = Vector(palm_bl[t, 1]).normalized() if palm_bl is not None else None
                pref_l_p = Vector(palm_bl[t, 0]).normalized() if palm_bl is not None else None

                p_weight = recipe.resolve_palm_weight(palm_bl is not None, policy=pol)
                if recipe.conf_gate_palm and h_conf is not None:
                    c_avg = 0.5 * (float(h_conf[t, 0]) + float(h_conf[t, 1]))
                    u_c = max(0.0, min(1.0, (c_avg - CONF_GATE_PALM_MIN_CONF) / CONF_GATE_PALM_CONF_SPAN))
                    w_c = u_c * u_c * (SMOOTHSTEP_COEFF - 2.0 * u_c)
                    base_no_obs_w = pol.solver.palm_weight_no_obs
                    p_weight = base_no_obs_w + (p_weight - base_no_obs_w) * w_c
                tw_free = recipe.resolve_tw_free_deg(palm_bl is not None, policy=pol)
                l_reach = recipe.resolve_l_reach_ratio(plan.defaults)

                if clavicle_mode != "rig_auto":
                    l_tgt_approx = r_tgt - sdir * sep if front_hand == "R" else r_tgt + sdir * sep
                    clav_rots = base.compute_clavicle_world_targets(
                        arm,
                        clavicle_mode,
                        profile=profile,
                        R_sp3_bl=r_sp3_src,
                        R_clav_bl_map=r_clav_src,
                        hand_targets_w={"R": r_tgt, "L": l_tgt_approx},
                        gain=clavicle_gain,
                        elev_limits_deg=clavicle_elev_limits,
                        protract_limits_deg=clavicle_protract_limits,
                    )
                    base.apply_clavicle_world_targets(arm, clav_rots, clav_ctrl)

                if custom_posture_mods:
                    solve_inputs = strat.run_pre_weapon_solve_modifiers(
                        arm,
                        custom_posture_mods,
                        frame=t,
                        total_frames=target_frames,
                        cfg=cfg_dict,
                        w_air=w_air,
                        video_weapon_pitch_deg=vid_pitch_t,
                        profile=profile,
                        solve_inputs={
                            "r_tgt": r_tgt.copy(),
                            "sep": sep,
                            "sdir": sdir.copy(),
                            "front_hand": front_hand,
                            "pole_r": pole_r.copy(),
                            "pole_l": pole_l.copy(),
                            "pref_r_p": pref_r_p.copy() if pref_r_p is not None else None,
                            "pref_l_p": pref_l_p.copy() if pref_l_p is not None else None,
                            "s_r_rail": s_r_rail_t,
                            "s_l_rail": s_l_rail_t,
                        },
                        s_l_rail_fixed=recipe.s_l_rail_fixed,
                        vec_ctor=Vector,
                    )
                    r_tgt = solve_inputs["r_tgt"]
                    sep = solve_inputs["sep"]
                    sdir = solve_inputs["sdir"]
                    pole_r = solve_inputs["pole_r"]
                    pole_l = solve_inputs["pole_l"]
                    pref_r_p = solve_inputs["pref_r_p"]
                    pref_l_p = solve_inputs["pref_l_p"]
                    s_r_rail_t = solve_inputs["s_r_rail"]
                    s_l_rail_t = solve_inputs["s_l_rail"]
                    if palm_bl is None and (pref_r_p is not None or pref_l_p is not None):
                        p_weight = recipe.resolve_palm_weight(True, policy=pol)
                        tw_free = recipe.resolve_tw_free_deg(True, policy=pol)

                if "weapon_floor_clamp" in posture_set and not pin_in_world:
                    sdir_np = strat.clamp_weapon_axis_floor_np(
                        np.array([r_tgt.x, r_tgt.y, r_tgt.z]),
                        np.array([sdir.x, sdir.y, sdir.z]),
                        s_r_rail_t,
                        weapon_spec.half_length_m,
                        recipe.weapon_floor_z,
                    )
                    sdir = Vector((float(sdir_np[0]), float(sdir_np[1]), float(sdir_np[2]))).normalized()

                base.place_weapon_and_solve_hands(
                    arm,
                    r_tgt,
                    sdir,
                    s_r_rail_t,
                    s_l_rail_t,
                    grip_r,
                    grip_l,
                    pole_r,
                    pole_l,
                    two_handed=True,
                    pref_r_palm=pref_r_p,
                    pref_l_palm=pref_l_p,
                    r_grip_sign=r_gs,
                    l_grip_sign=l_gs,
                    prev_palms=solver_state.prev_palms,
                    max_swivel_deg=TWO_HAND_MAX_SWIVEL_DEG,
                    palm_weight=p_weight,
                    tw_free_deg=tw_free,
                    l_reach_ratio=l_reach,
                    ctrl_weapon_bone=weapon_spec.ctrl_weapon_bone,
                    mch_grip_r_bone=weapon_spec.mch_grip_r_bone,
                    mch_grip_l_bone=weapon_spec.mch_grip_l_bone,
                    grip_l_rest_offset_y=weapon_spec.grip_l_rest_offset_y,
                    pin_in_world=pin_in_world,
                )

            arm_solve_ok = True
        finally:
            base.restore_and_compensate_clavicle_auto(
                arm,
                saved_auto_cons,
                clav_rots,
                clav_ctrl,
                compensate=arm_solve_ok,
            )

        # Hands & optional WiLoR finger curl modulation
        base.set_hand_pose_preset(arm, "R", r_preset)
        base.set_hand_pose_preset(arm, "L", l_preset)
        if h_curl is not None and recipe.use_finger_curl:
            for side, s_i in (("R", 1), ("L", 0)):
                th_scale = CURL_THUMB_BASE + CURL_THUMB_GAIN * float(h_curl[t, s_i, 0])
                ix_scale = CURL_INDEX_BASE + CURL_INDEX_GAIN * float(h_curl[t, s_i, 1])
                for seg in ("01", "02", "03"):
                    pb_th = arm.pose.bones.get(f"CTRL-thumb.{seg}.{side}")
                    if pb_th:
                        pb_th.rotation_euler = (pb_th.rotation_euler.x * th_scale, pb_th.rotation_euler.y, pb_th.rotation_euler.z)
                    pb_ix = arm.pose.bones.get(f"CTRL-index.{seg}.{side}")
                    if pb_ix:
                        pb_ix.rotation_euler = (pb_ix.rotation_euler.x * ix_scale, pb_ix.rotation_euler.y, pb_ix.rotation_euler.z)

        # Custom downstream / reference --plugin posture modifiers (post-arm)
        for _m_name, m_fn in custom_posture_mods:
            m_fn(
                arm,
                {
                    "frame": t,
                    "total_frames": target_frames,
                    "cfg": cfg_dict,
                    "w_air": w_air,
                    "phase": "post_arm",
                    "video_weapon_pitch_deg": vid_pitch_t,
                    "profile": profile,
                },
            )

        bpy.context.view_layer.update()
        base.keyframe_ctrl_bones(arm, ctrl_names, t + 1, solver_state.prev_eul)

    for lay in act.layers:
        for st in lay.strips:
            for cb in st.channelbags:
                for fc in cb.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"
                    fc.update()

    # Persist resolved retarget metadata onto the Action for downstream SourceCam QA alignment
    act["byomocap_yaw_deg"] = float(yaw_deg)
    act["byomocap_xy_motion_scale"] = float(xy_scale)
    act["byomocap_src_frame_indices"] = json.dumps([round(float(i0 + float(g)), 4) for g in grid])

    arm.animation_data.action = None
    print(
        f"[MOTION->RIG] Built `{action_name}` ({target_frames}f, arm_mode={arm_mode}, "
        f"clavicle={clavicle_mode}, strategy={weapon_strategy_name}, yaw={yaw_deg:+.1f}°, "
        f"gs=R:{r_gs:+.0f}/L:{l_gs:+.0f})",
        flush=True,
    )
    return act


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="BYOMocap IK Retargeter")
    ap.add_argument("--config", required=True, help="ActionRecipe JSON config (single dict or list of dicts)")
    ap.add_argument("--blend-in", required=True, help="Input rigged character .blend file")
    ap.add_argument("--rig-profile", required=True, help="Required JSON RigProfile (configs/rig_profiles/*.json or configs/examples/rig_profiles/*.example.json)")
    ap.add_argument("--policy", action="append", default=[], help="Optional HumanoidRetargetPolicy JSON override(s) layered on SSOT before ActionRecipe")
    ap.add_argument("--contract-pack", action="append", default=[], help="Optional QualityGateContract JSON file(s) (single contract or named pack) registered before recipe parsing")
    ap.add_argument("--plugin", action="append", default=[], help="Optional StrategyPlugin .py path registering custom strategies/modifiers/contracts")
    ap.add_argument("--npz-override", default="", help="Optional fullbody .npz path overriding `npz` in every matched ActionRecipe")
    ap.add_argument("--action-filter", default="", help="Optional comma-separated action names or tags to process from --config")
    ap.add_argument("--blend-out", default="", help="Optional output .blend path (defaults to in-place if --save)")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--anims-out", default="", help="Recommended animation-only .glb output path (e.g. anim_hero_combat.glb; 0 meshes, pure DEF-* 60fps clips)")
    ap.add_argument("--export-glb-dir", default="", help="Optional output directory to export both model and animation .glb files")
    ap.add_argument("--eval-dir", default=os.path.join(tempfile.gettempdir(), "byomocap_quality_gate_eval"))
    ap.add_argument("--tag", default="byomocap")
    ap.add_argument("--render", action="store_true")
    ap.add_argument(
        "--render-mode",
        default=None,
        choices=qa_gate.QA_ACTIVE_RENDER_MODES,
        help="QA render scope when --render is enabled (default: all)",
    )
    ap.add_argument(
        "--tile-res",
        type=int,
        default=None,
        help="Optional QA tile width/size in pixels when --render is enabled (defaults to validate_motion SSOT)",
    )
    ap.add_argument(
        "--render-samples",
        type=int,
        default=None,
        help="Optional EEVEE TAA sample count when --render is enabled (defaults to validate_motion SSOT)",
    )
    ap.add_argument("--source-video", default="", help="Optional source video (.mp4) for matched SourceCam QA sheets when --render is enabled")
    ap.add_argument(
        "--strict-quality-gate",
        action="store_true",
        help="Abort with exit code 1 before writing .glb/.blend outputs if any clip fails Motion Quality Gate overall_pass",
    )
    args = ap.parse_args(argv)
    render_mode = args.render_mode or "all"
    render_tile_res: int | None = None
    render_samples: int | None = None
    if not args.render:
        if args.render_mode is not None or args.tile_res is not None or args.render_samples is not None:
            ap.error("--render-mode, --tile-res, and --render-samples require --render.")
    else:
        try:
            render_tile_res, render_samples = qa_gate.resolve_qa_render_quality(
                qa_gate.STUDIO_TILE_RES_PX if args.tile_res is None else args.tile_res,
                qa_gate.STUDIO_EEVEE_TAA_SAMPLES if args.render_samples is None else args.render_samples,
            )
        except ValueError as exc:
            ap.error(str(exc))
    anims_out = args.anims_out.strip()
    export_glb_dir = args.export_glb_dir.strip()
    if anims_out and export_glb_dir:
        ap.error("--anims-out and --export-glb-dir are mutually exclusive; choose one export mode.")
    if bpy.app.version < MIN_BLENDER_VERSION:
        raise RuntimeError(
            f"BYOMocap requires Blender 5.2 LTS+ (verified on 5.2.1 LTS), got {bpy.app.version_string}."
        )

    cfg_dir = Path(args.config).resolve().parent
    base_policy = cs.load_humanoid_policy_json(args.policy)
    registry = strat.create_default_registry(
        plugins=args.plugin,
        contract_packs=args.contract_pack,
    )
    profile = base.load_rig_profile(args.rig_profile)
    weapon_spec = profile.weapon_spec
    cfgs = json.loads(Path(args.config).read_text(encoding="utf-8"))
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
    recipes: list[cs.MotionActionRecipe] = [
        strat.parse_action_recipe(
            c,
            solver="motion",
            registry=registry,
            base_policy=base_policy,
            recipe_dir=cfg_dir,
        )
        for c in cfgs
    ]

    bpy.ops.wm.open_mainfile(filepath=args.blend_in)
    scene = bpy.context.scene
    base.configure_scene_fps(scene, base_policy.solver.default_fps_out)

    arm = base.resolve_armature(profile)
    grip_r = grip_l = None
    if weapon_spec.enabled:
        assert weapon_spec.grip_radius_m is not None
        try:
            grip_r = base.measure_curled_grip_data(arm, "R", grip_radius_m=weapon_spec.grip_radius_m)
            grip_l = base.measure_curled_grip_data(arm, "L", grip_radius_m=weapon_spec.grip_radius_m)
        except KeyError:
            # Target rig without standard DEF-index..pinky finger bones still supports fk / ik-hand modes
            pass
    sole_offsets = base.measure_rest_sole_offsets(
        arm,
        profile.footwear_meshes,
        def_bones=profile.def_bones,
    )
    M_align = base.compute_rest_alignment(arm, profile=profile)

    root_ctrl = profile.root_ctrl.strip() if profile.root_ctrl.strip() else "CTRL-root"
    finger_pref = (
        profile.ctrl_prefixes["finger_ctrl"]
        if profile.ctrl_prefixes and "finger_ctrl" in profile.ctrl_prefixes
        else cs.DEFAULT_FINGER_CTRL_PREFIX
    )
    clav_ctrls = profile.resolve_clavicle_ctrl_bones()
    body_ctrl_bones = [bn for _, bn in _resolve_body_map(profile)]
    explicit_fingers = list(profile.finger_bones.values()) if profile.finger_bones else []
    weapon_ctrl_bones = (
        [weapon_spec.ctrl_weapon_bone, weapon_spec.mch_grip_r_bone, weapon_spec.mch_grip_l_bone]
        if weapon_spec.enabled
        else []
    )
    ctrl_candidates = [
        root_ctrl,
        *body_ctrl_bones,
        clav_ctrls["L"],
        clav_ctrls["R"],
        *weapon_ctrl_bones,
        *explicit_fingers,
        *(
            b.name
            for b in arm.pose.bones
            if any(b.name.startswith(f"{finger_pref}{f}.") for f in ("thumb", "index", "middle", "ring", "pinky"))
        ),
    ]
    ctrl_names = list(dict.fromkeys(ctrl_candidates))

    failed_quality_gate: list[str] = []
    for recipe in recipes:
        act = retarget_decoupled_action(
            arm,
            recipe,
            M_align,
            sole_offsets,
            grip_r,
            grip_l,
            ctrl_names,
            profile=profile,
            registry=registry,
            base_policy=base_policy,
            config_dir=cfg_dir,
        )
        default_contract = cs.default_quality_gate_contract_for_arm_mode(recipe.arm_mode, carry_hand=recipe.carry_hand)
        contract_spec = recipe.quality_gate if recipe.quality_gate is not None else default_contract
        rep = qa_gate.evaluate_action(
            arm,
            recipe.action,
            contract=contract_spec,
            default_contract=default_contract,
            profile=profile,
            registry=registry,
            base_dir=cfg_dir,
        )
        if not rep.get("overall_pass", False):
            failed_quality_gate.append(recipe.action)
        os.makedirs(args.eval_dir, exist_ok=True)
        rp = os.path.join(args.eval_dir, f"{args.tag}_{recipe.action}_scorecard.json")
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        print(f"\n=== SCORECARD [{args.tag} / {recipe.action}] ===", flush=True)
        print(json.dumps(rep, indent=2), flush=True)
        if args.render:
            if render_mode in ("all", "4view"):
                mp = qa_gate.render_4view_contact_sheet(
                    arm,
                    recipe.action,
                    rep["key_frames"],
                    args.eval_dir,
                    args.tag,
                    profile=profile,
                    tile_res=render_tile_res,
                    samples=render_samples,
                )
                print(f"QUALITY_GATE_RENDER_MANIFEST={mp}", flush=True)
            if render_mode in ("all", "sourcecam"):
                npz_for_cam = str(_resolve_npz_path(recipe.npz, config_dir=cfg_dir))
                resolved_yaw = float(act.get("byomocap_yaw_deg", recipe.yaw_deg or 0.0))
                src_idx_raw = act.get("byomocap_src_frame_indices")
                src_idx_list = json.loads(src_idx_raw) if isinstance(src_idx_raw, str) else None
                sc_man = qa_gate.render_sourcecam_comparison_sheet(
                    arm,
                    recipe.action,
                    rep["key_frames"],
                    args.eval_dir,
                    args.tag,
                    motion_npz=npz_for_cam,
                    source_video=args.source_video,
                    yaw_deg=resolved_yaw,
                    src_frame_indices=src_idx_list,
                    profile=profile,
                    tile_width=render_tile_res,
                    samples=render_samples,
                )
                if sc_man is not None:
                    print(f"QUALITY_GATE_SOURCECAM_MANIFEST={sc_man['manifest_path']}", flush=True)

    strat.enforce_quality_gate_strict(failed_quality_gate, strict=bool(args.strict_quality_gate))

    if args.save or args.blend_out or export_glb_dir or anims_out:
        all_acts = [a.name for a in bpy.data.actions]
        base.push_all_actions_to_nla(arm, all_acts)
        if anims_out:
            out_anim = base.export_anims_only_glb(arm, anims_out)
            print(f"EXPORTED_ANIMS_GLB={out_anim}", flush=True)
        elif export_glb_dir:
            base.export_decoupled_gltf_files(arm, export_glb_dir, profile=profile)
            print("EXPORTED_DECOUPLED_GLBS=OK", flush=True)
        arm.animation_data.action = bpy.data.actions[recipes[-1].action]
        if args.save or args.blend_out:
            out_p = args.blend_out or args.blend_in
            os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=out_p)
            print(f"SAVED_BLEND={out_p}", flush=True)
    print("DECOUPLED_RETARGET_DONE=OK", flush=True)


if __name__ == "__main__":
    main()
