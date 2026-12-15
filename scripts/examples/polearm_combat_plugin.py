#!/usr/bin/env python3
"""BYOMocap — Reference Polearm Combat StrategyPlugin (`scripts/examples/polearm_combat_plugin.py`).

Gold-reference Tier-2 `--plugin` module demonstrating how concrete game/weapon specializations
extend BYOMocap strictly through the public `register(registry: StrategyRegistry)` entry point
without modifying generic core solver code.

Zero top-level `bpy` / `mathutils` imports so `StrategyRegistry.load_plugin()` and
`scripts/local/validate_config.py` work identically in pure-Python CI and headless Blender 5.2+ LTS.

Registered capabilities:
  - Posture modifier `polearm:overhead_torso_align`:
      Squares torso/gaze toward the sagittal plane (`pre_arm`) and blends overhead mid-hand anchor,
      grip separation, palm normals, and elbow poles (`pre_weapon_solve`) driven by optional
      `ctx["video_weapon_pitch_deg"]` (a clean no-op when `video_weapon_pitch_deg` is `None`).
  - Gate-4 combat gameplay contracts loaded dynamically at runtime from
    `configs/examples/action_presets/combat_gate4_contracts.example.json`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import retarget_strategies as strat

_REPO_ROOT = Path(__file__).resolve().parents[2]
COMBAT_GATE4_PACK_PATH = (
    _REPO_ROOT / "configs" / "examples" / "action_presets" / "combat_gate4_contracts.example.json"
)

# ---------------------------------------------------------------------------
# Overhead Polearm Cleave Alignment Constants (Category 3 — Plugin-Local)
# ---------------------------------------------------------------------------

EPS_WEIGHT = 1e-4
SMOOTHSTEP_COEFF = 3.0

OVERHEAD_PITCH_START_DEG = 25.0
OVERHEAD_PITCH_SPAN_DEG = 75.0

OVERHEAD_TORSO_YAW_GAIN = 0.90
OVERHEAD_HIP_YAW_SHARE = 0.45
OVERHEAD_SPINE_EXT_DEG = 8.0
OVERHEAD_SPINE1_YAW_SHARE = 0.25
OVERHEAD_SPINE2_YAW_SHARE = 0.35
OVERHEAD_SPINE2_EXT_SHARE = 0.45
OVERHEAD_SPINE3_YAW_SHARE = 0.40
OVERHEAD_SPINE3_EXT_SHARE = 0.55
OVERHEAD_HEAD_YAW_GAIN = 0.92
OVERHEAD_HEAD_PITCH_DEG = 10.0
HEAD_NECK_YAW_SHARE = 0.35
HEAD_SKULL_YAW_SHARE = 0.65

OVERHEAD_TARGET_HAND_SEP_M = 0.26
OVERHEAD_PALM_X = 0.92
OVERHEAD_PALM_Z = -0.38
OVERHEAD_MID_MAX_ABOVE_SHOULDER_M = 0.435
OVERHEAD_MID_MIN_ABOVE_HEAD_M = 0.10
OVERHEAD_MID_MIN_ABOVE_SHOULDER_M = 0.38
OVERHEAD_MID_FWD_OFFSET_M = 0.02
OVERHEAD_REACH_CLAMP_RATIO = 0.88
OVERHEAD_REACH_CLAMP_ITERS = 3
OVERHEAD_POLE_X = 0.90
OVERHEAD_POLE_Y = -0.32
OVERHEAD_POLE_Z = -0.15
OVERHEAD_POLE_BLEND_GAIN = 0.65


def compute_overhead_blend_weight(video_weapon_pitch_deg: float | None) -> float:
    """Compute smoothstep overhead blend weight in `[0.0, 1.0]` from optional 2D weapon pitch (deg)."""
    if video_weapon_pitch_deg is None:
        return 0.0
    pitch = float(video_weapon_pitch_deg)
    if not math.isfinite(pitch):
        return 0.0
    u = max(0.0, min(1.0, (pitch - OVERHEAD_PITCH_START_DEG) / OVERHEAD_PITCH_SPAN_DEG))
    return u * u * (SMOOTHSTEP_COEFF - 2.0 * u)


def _resolve_ctrl_bone(profile: Any, canonical_key: str, fallback: str) -> str:
    if profile is not None and hasattr(profile, "resolve_body_map"):
        body_map = dict(profile.resolve_body_map())
        mapped = body_map.get(canonical_key)
        if mapped:
            return str(mapped)
    return fallback


def _resolve_def_bone_safe(arm: Any, profile: Any, canonical_key: str, *fallbacks: str) -> str:
    candidates: list[str] = []
    if profile is not None and hasattr(profile, "resolve_def_bone"):
        candidates.append(str(profile.resolve_def_bone(canonical_key)))
    candidates.extend(fallbacks)
    for bn in candidates:
        if bn and bn in arm.pose.bones and bn in arm.data.bones:
            return bn
    return candidates[0]


def _bone_fwd_xy(arm: Any, bone_name: str) -> float:
    from mathutils import Vector

    mw = arm.matrix_world
    pb_x = arm.pose.bones[bone_name]
    db_x = arm.data.bones[bone_name]
    r_cur = (mw @ pb_x.matrix).to_3x3()
    r_rst = (mw @ db_x.matrix_local).to_3x3()
    f_v = r_cur @ (r_rst.transposed() @ Vector((0.0, -1.0, 0.0)))
    return math.atan2(f_v.x, -f_v.y)


def _apply_overhead_torso_align_pre_arm(arm: Any, ov_w: float, w_air: float, profile: Any) -> None:
    """Square upper torso and gaze smoothly toward sagittal plane (-Y) during overhead arcs."""
    import bpy
    from mathutils import Matrix
    import ik_core as base

    mw = arm.matrix_world
    hips_ctrl = _resolve_ctrl_bone(profile, "hips", "CTRL-hips")
    sp1_ctrl = _resolve_ctrl_bone(profile, "spine.001", "CTRL-spine.001")
    sp2_ctrl = _resolve_ctrl_bone(profile, "spine.002", "CTRL-spine.002")
    sp3_ctrl = _resolve_ctrl_bone(profile, "spine.003", "CTRL-spine.003")
    neck_ctrl = _resolve_ctrl_bone(profile, "neck", "CTRL-neck")
    head_ctrl = _resolve_ctrl_bone(profile, "head", "CTRL-head")
    upper_chest_ref = _resolve_def_bone_safe(arm, profile, "spine.003", "DEF-spine.003", sp3_ctrl)
    head_ref = _resolve_def_bone_safe(arm, profile, "head", "DEF-head", head_ctrl)

    az_ch = _bone_fwd_xy(arm, upper_chest_ref)
    dyaw_total = -az_ch * OVERHEAD_TORSO_YAW_GAIN * ov_w
    h_share = OVERHEAD_HIP_YAW_SHARE * w_air
    r_hy = Matrix.Rotation(dyaw_total * h_share, 3, "Z")
    pb_h = arm.pose.bones[hips_ctrl]
    cur_hp = (mw @ pb_h.head).copy()
    cur_hr = (mw @ pb_h.matrix).to_3x3()
    base.set_pose_bone_world_transform(arm, pb_h, cur_hp, r_hy @ cur_hr)
    bpy.context.view_layer.update()

    rem_y = dyaw_total * (1.0 - h_share)
    ext_rad = math.radians(OVERHEAD_SPINE_EXT_DEG * ov_w)
    for bn_s, wy, wx in (
        (sp1_ctrl, OVERHEAD_SPINE1_YAW_SHARE, 0.0),
        (sp2_ctrl, OVERHEAD_SPINE2_YAW_SHARE, OVERHEAD_SPINE2_EXT_SHARE),
        (sp3_ctrl, OVERHEAD_SPINE3_YAW_SHARE, OVERHEAD_SPINE3_EXT_SHARE),
    ):
        pb_s = arm.pose.bones[bn_s]
        r_cur = (mw @ pb_s.matrix).to_3x3()
        r_delta = Matrix.Rotation(rem_y * wy, 3, "Z") @ Matrix.Rotation(-ext_rad * wx, 3, "X")
        base.set_pose_bone_world_rot(arm, pb_s, r_delta @ r_cur)
        bpy.context.view_layer.update()

    az_hd = _bone_fwd_xy(arm, head_ref)
    dyaw_hd = -az_hd * OVERHEAD_HEAD_YAW_GAIN * ov_w
    pitch_hd = math.radians(OVERHEAD_HEAD_PITCH_DEG * ov_w)
    for bn_n, frac in ((neck_ctrl, HEAD_NECK_YAW_SHARE), (head_ctrl, HEAD_SKULL_YAW_SHARE)):
        pb_n = arm.pose.bones[bn_n]
        r_cur = (mw @ pb_n.matrix).to_3x3()
        r_nd = Matrix.Rotation(dyaw_hd * frac, 3, "Z") @ Matrix.Rotation(pitch_hd * frac, 3, "X")
        base.set_pose_bone_world_rot(arm, pb_n, r_nd @ r_cur)
        bpy.context.view_layer.update()


def _apply_overhead_pre_weapon_solve(arm: Any, ov_w: float, solve: dict[str, Any], profile: Any) -> None:
    """Blend grip separation, palm normals, overhead mid-hand reach clamp, and elbow poles before IK."""
    from mathutils import Vector

    mw = arm.matrix_world
    ua_l_ctrl = _resolve_ctrl_bone(profile, "upper_arm.L", "CTRL-upper_arm.L")
    ua_r_ctrl = _resolve_ctrl_bone(profile, "upper_arm.R", "CTRL-upper_arm.R")
    fa_l_ctrl = _resolve_ctrl_bone(profile, "forearm.L", "CTRL-forearm.L")
    head_ctrl = _resolve_ctrl_bone(profile, "head", "CTRL-head")
    ua_l_ref = _resolve_def_bone_safe(arm, profile, "upper_arm.L", "DEF-upper_arm.L", ua_l_ctrl)
    ua_r_ref = _resolve_def_bone_safe(arm, profile, "upper_arm.R", "DEF-upper_arm.R", ua_r_ctrl)
    fa_l_ref = _resolve_def_bone_safe(arm, profile, "forearm.L", "DEF-forearm.L", fa_l_ctrl)
    head_ref = _resolve_def_bone_safe(arm, profile, "head", "DEF-head", head_ctrl)

    front_hand = str(solve["front_hand"])
    sdir = Vector(solve["sdir"]).normalized()
    old_sep = float(solve["sep"])
    new_sep = old_sep * (1.0 - ov_w) + OVERHEAD_TARGET_HAND_SEP_M * ov_w
    r_tgt = Vector(solve["r_tgt"])

    cur_mid = (r_tgt - sdir * (old_sep * 0.5)) if front_hand == "R" else (r_tgt + sdir * (old_sep * 0.5))

    ov_pr = Vector((+OVERHEAD_PALM_X, 0.0, OVERHEAD_PALM_Z)).normalized()
    ov_pl = Vector((-OVERHEAD_PALM_X, 0.0, OVERHEAD_PALM_Z)).normalized()
    pref_r_p = solve["pref_r_p"]
    pref_l_p = solve["pref_l_p"]
    solve["pref_r_p"] = Vector(pref_r_p).lerp(ov_pr, ov_w).normalized() if pref_r_p is not None else ov_pr
    solve["pref_l_p"] = Vector(pref_l_p).lerp(ov_pl, ov_w).normalized() if pref_l_p is not None else ov_pl

    s_l_live = mw @ arm.pose.bones[ua_l_ref].head
    s_r_live = mw @ arm.pose.bones[ua_r_ref].head
    s_mid_live = 0.5 * (s_l_live + s_r_live)
    h_top_live = mw @ arm.pose.bones[head_ref].tail
    db_ua = arm.data.bones[ua_l_ref]
    db_fa = arm.data.bones[fa_l_ref]
    arm_len = (mw @ db_ua.tail_local - mw @ db_ua.head_local).length + (
        mw @ db_fa.tail_local - mw @ db_fa.head_local
    ).length
    ideal_z = min(
        s_mid_live.z + OVERHEAD_MID_MAX_ABOVE_SHOULDER_M,
        max(
            h_top_live.z + OVERHEAD_MID_MIN_ABOVE_HEAD_M,
            s_mid_live.z + OVERHEAD_MID_MIN_ABOVE_SHOULDER_M,
        ),
    )
    ideal_mid = Vector((s_mid_live.x, s_mid_live.y - OVERHEAD_MID_FWD_OFFSET_M, ideal_z))
    blended_mid = cur_mid.lerp(ideal_mid, ov_w)

    max_r = OVERHEAD_REACH_CLAMP_RATIO * arm_len
    for _ in range(OVERHEAD_REACH_CLAMP_ITERS):
        rt_chk = blended_mid + sdir * (new_sep * 0.5) if front_hand == "R" else blended_mid - sdir * (new_sep * 0.5)
        lt_chk = blended_mid - sdir * (new_sep * 0.5) if front_hand == "R" else blended_mid + sdir * (new_sep * 0.5)
        d_r = (rt_chk - s_r_live).length
        d_l = (lt_chk - s_l_live).length
        if max(d_r, d_l) <= max_r:
            break
        scale_in = max_r / max(d_r, d_l)
        blended_mid = s_mid_live + (blended_mid - s_mid_live) * scale_in

    solve["sep"] = new_sep
    solve["r_tgt"] = (
        blended_mid + sdir * (new_sep * 0.5) if front_hand == "R" else blended_mid - sdir * (new_sep * 0.5)
    )
    solve["pole_r"] = (
        Vector(solve["pole_r"])
        .lerp(
            Vector((-OVERHEAD_POLE_X, OVERHEAD_POLE_Y, OVERHEAD_POLE_Z)).normalized(),
            ov_w * OVERHEAD_POLE_BLEND_GAIN,
        )
        .normalized()
    )
    solve["pole_l"] = (
        Vector(solve["pole_l"])
        .lerp(
            Vector((+OVERHEAD_POLE_X, OVERHEAD_POLE_Y, OVERHEAD_POLE_Z)).normalized(),
            ov_w * OVERHEAD_POLE_BLEND_GAIN,
        )
        .normalized()
    )


def overhead_torso_align_modifier(arm: Any, ctx: dict[str, Any]) -> None:
    """Reference polearm posture modifier for overhead sagittal cleaves (`pre_arm` + `pre_weapon_solve`)."""
    ov_w = compute_overhead_blend_weight(ctx.get("video_weapon_pitch_deg"))
    if ov_w <= EPS_WEIGHT:
        return
    phase = ctx.get("phase")
    profile = ctx.get("profile")
    if phase == "pre_arm":
        _apply_overhead_torso_align_pre_arm(arm, ov_w, float(ctx.get("w_air") or 0.0), profile)
    elif phase == "pre_weapon_solve":
        solve = ctx.get("solve")
        if isinstance(solve, dict):
            _apply_overhead_pre_weapon_solve(arm, ov_w, solve, profile)


def register(registry: strat.StrategyRegistry) -> None:
    """Register polearm combat reference modifiers and non-clobbering Gate-4 contracts into `StrategyRegistry`."""
    registry.register_posture_modifier("polearm:overhead_torso_align", overhead_torso_align_modifier)
    existing = set(registry.list_gate4_contracts())
    for cname, contract in strat.load_gate4_contracts_json(COMBAT_GATE4_PACK_PATH).items():
        if cname not in existing:
            registry.register_gate4_contract(cname, contract)
