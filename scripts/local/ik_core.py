"""BYOMocap Core Math, Rest Alignment, Closed-Loop 2-Bone Arm/Leg IK & Decoupled glTF Export.

Rig-agnostic Blender helper library consumed by `retarget_motion.py`, `retarget_fbx.py`, and `validate_motion.py`.
Bone names and weapon specs are read from a JSON rig profile (`configs/rig_profiles/*.json` or `configs/examples/rig_profiles/*.example.json`).
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import os
from pathlib import Path
import sys
from typing import Any
import numpy as np
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

_IK_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
if _IK_CORE_DIR not in sys.path:
    sys.path.insert(0, _IK_CORE_DIR)

import contract_schemas as cs
import motion_contract as mc
import retarget_strategies as strat

# ---------------------------------------------------------------------------
# Kinematics, 2-Bone IK, Grip Measurement & Grounding Constants (Category 3)
# ---------------------------------------------------------------------------

EPS_AXIS_ANGLE = 1e-8
EPS_QUAT = 1e-6
EPS_DIST = 1e-5
EPS_NORM = 1e-4
BYTES_PER_MB = 1e6

GAUSSIAN_SIGMA_MIN = mc.MIN_SMOOTH_SIGMA
GAUSSIAN_MIN_FRAMES = mc.MIN_SMOOTH_FRAMES
GAUSSIAN_TRUNCATE_SIGMA = mc.GAUSSIAN_RADIUS_SIGMAS

CLAVICLE_IK_ELEV_Z_OFFSET_M = 0.04
CLAVICLE_IK_ELEV_Z_SPAN_M = 0.48
CLAVICLE_IK_ELEV_MAX_DEG = 20.0
SMOOTHSTEP_COEFF = 3.0

GRIP_PHALANX_MCP_WEIGHT = 0.22
GRIP_PHALANX_PIP_WEIGHT = 0.28
GRIP_PHALANX_DIP_WEIGHT = 0.28
GRIP_PHALANX_TIP_WEIGHT = 0.22
GRIP_FINGER_INDEX_WEIGHT = 0.22
GRIP_FINGER_MIDDLE_WEIGHT = 0.30
GRIP_FINGER_RING_WEIGHT = 0.28
GRIP_FINGER_PINKY_WEIGHT = 0.20
GRIP_AXIS_FORWARD_BIAS = 0.34
GRIP_MIN_RADIUS_CLEARANCE_M = 0.0025
MIN_SOLE_OFFSET_M = 0.02
METERS_TO_CM = 100.0

ARM_MAX_REACH_RATIO = 0.985
ARM_MIN_REACH_MARGIN_M = 0.055
ARM_DEFAULT_MAX_SWIVEL_DEG = 32
ARM_DEFAULT_ELBOW_CONT_WEIGHT = 0.14
ARM_UP_REF_Z_THRESH = 0.9
WEAPON_UP_REF_Z_THRESH = 0.92
ARM_FALLBACK_POLE_Y = 0.4
ARM_FALLBACK_POLE_Z = -0.6
ARM_PREV_PALM_PENALTY_WEIGHT = 0.08
ARM_REACH_PENALTY_GAIN = 2500.0
ARM_TORSO_ELBOW_MIN_R_M = 0.24
ARM_TORSO_FOREARM_MIN_R_M = 0.23
ARM_TORSO_CLEARANCE_Z_MIN_M = 0.72
ARM_TORSO_CLEARANCE_Z_MAX_M = 1.48
ARM_TORSO_SPINE_U_MIN = -0.25
ARM_TORSO_SPINE_U_MAX = 1.15
ARM_TORSO_PENALTY_GAIN = 2400.0
ARM_TWIST_LINEAR_WEIGHT = 0.06
ARM_TWIST_EXCESS_WEIGHT = 6.0
ARM_WRIST_BEND_WEIGHT = 5.0
ARM_SWIVEL_PENALTY_WEIGHT = 0.20
ARM_SWIVEL_COARSE_STEP_DEG = 6
ARM_PALM_COARSE_SAMPLES = 24
ARM_PALM_FINE_HALF_RANGE_DEG = 14

HAND_SEP_FALLBACK_MIN_M = 0.14
HAND_SEP_SEARCH_MIN_M = 0.12
HAND_SEP_SEARCH_STEPS = 24
SENTINEL_DIST_M = 999.0

LEG_MAX_REACH_RATIO = 0.978
LEG_MIN_REACH_MARGIN_M = 0.06
LEG_SOLVE_MIN_REACH_MARGIN_M = 0.04
LEG_POLE_MIN_LEN_M = 0.03
LEG_XY_REACH_MARGIN_M = 0.02
LEG_XY_CLAMP_RATIO = 0.94
GROUND_FULL_WEIGHT_EPS = 0.999

# Proper rotation canonical Y-up (+Y up, +Z facing, +X left) -> Blender Z-up (+Z up, -Y facing, +X left), det = +1
R_GV2BL = Matrix((
    (1.0,  0.0,  0.0),
    (0.0,  0.0, -1.0),
    (0.0,  1.0,  0.0),
))
R_GV2BL_T = R_GV2BL.transposed()

HAND_PRESETS = {
    "Grip_Tight": {
        "index":  (-66.0, -84.0, -56.0, +3.0),
        "middle": (-68.0, -86.0, -58.0,  0.0),
        "ring":   (-70.0, -88.0, -60.0, -2.0),
        "pinky":  (-72.0, -88.0, -62.0, -4.0),
        "thumb":  (-34.0, -32.0, +26.0, -40.0, -32.0),
    },
    "Grip_Slide": {
        "index":  (-48.0, -62.0, -40.0, +3.0),
        "middle": (-50.0, -64.0, -42.0,  0.0),
        "ring":   (-52.0, -66.0, -44.0, -2.0),
        "pinky":  (-54.0, -66.0, -46.0, -4.0),
        "thumb":  (-24.0, -22.0, +18.0, -26.0, -18.0),
    },
    "Grip_ThumbSupport": {
        "index":  (-60.0, -76.0, -50.0, +2.0),
        "middle": (-64.0, -80.0, -54.0,  0.0),
        "ring":   (-66.0, -82.0, -56.0, -2.0),
        "pinky":  (-68.0, -84.0, -58.0, -4.0),
        "thumb":  (-16.0, -14.0, +12.0, -12.0,  -6.0),
    },
    "Grip_Open": {
        "index":  (-16.0, -20.0, -12.0, +3.0),
        "middle": (-20.0, -24.0, -14.0,  0.0),
        "ring":   (-24.0, -28.0, -16.0, -2.0),
        "pinky":  (-28.0, -32.0, -18.0, -4.0),
        "thumb":  (-10.0, -12.0,  +8.0, -14.0, -10.0),
    },
}


def load_rig_profile(path: str | Path) -> cs.RigProfile:
    """Load and validate an explicit `RigProfile` JSON into a frozen `contract_schemas.RigProfile`."""
    if not path or not str(path).strip():
        raise ValueError("RigProfile path is required; zero hardcoded default rig profile fallback.")
    resolved_path = str(path).strip()
    if not os.path.isfile(resolved_path):
        repo_alt = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", resolved_path))
        if os.path.isfile(repo_alt):
            resolved_path = repo_alt
        else:
            raise FileNotFoundError(f"Rig profile not found: {path}")
    return cs.RigProfile.from_json_file(resolved_path)


def resolve_armature(profile: cs.RigProfile):
    name = profile.armature_name
    if name and name in bpy.data.objects and bpy.data.objects[name].type == "ARMATURE":
        return bpy.data.objects[name]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        raise RuntimeError("No ARMATURE object found in current .blend file")
    return arms[0]


def axis_angle_to_mat3(aa) -> Matrix:
    v = Vector((float(aa[0]), float(aa[1]), float(aa[2])))
    ang = v.length
    if ang < EPS_AXIS_ANGLE:
        return Matrix.Identity(3)
    return Quaternion(v / ang, ang).to_matrix()


def gaussian_smooth_1d(arr: np.ndarray, sigma: float = cs.DEFAULT_SMOOTH_SIGMA) -> np.ndarray:
    if sigma <= GAUSSIAN_SIGMA_MIN or len(arr) < GAUSSIAN_MIN_FRAMES:
        return arr.copy()
    rad = max(2, int(math.ceil(GAUSSIAN_TRUNCATE_SIGMA * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    pad_spec = [(rad, rad)] + [(0, 0)] * (arr.ndim - 1)
    padded = np.pad(arr, pad_spec, mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    for i, w in enumerate(k):
        out += w * padded[i : i + len(arr)]
    return out


def build_canonical_global_rots_bl(
    joint_rot_world_t: np.ndarray,
    joint_names: tuple[str, ...],
    R_yaw: Matrix,
) -> dict[str, Matrix]:
    """Convert canonical Y-up world rotation matrices `(J, 3, 3)` to Blender Z-up `{joint_name: Matrix}`."""
    R_conv = R_yaw @ R_GV2BL
    out: dict[str, Matrix] = {}
    for j, name in enumerate(joint_names):
        m = joint_rot_world_t[j]
        R_yup = Matrix((
            (float(m[0, 0]), float(m[0, 1]), float(m[0, 2])),
            (float(m[1, 0]), float(m[1, 1]), float(m[1, 2])),
            (float(m[2, 0]), float(m[2, 1]), float(m[2, 2])),
        ))
        out[name] = R_conv @ R_yup @ R_GV2BL_T
    return out


def compute_rest_alignment(arm, body_map=None, *, profile: cs.RigProfile | None = None) -> dict:
    """Compute exact rest-pose matrices mapping canonical T-pose to any A-pose/T-pose rig."""
    mw = arm.matrix_world
    R_mw = mw.to_3x3()
    if body_map is not None:
        bmap = body_map
    elif profile is not None:
        bmap = profile.resolve_body_map()
    else:
        bmap = cs.RigProfile().resolve_body_map()
    canonical_t_by_name = {
        "hips": Vector((0.0, 0.0, 1.0)),
        "spine.001": Vector((0.0, 0.0, 1.0)),
        "spine.002": Vector((0.0, 0.0, 1.0)),
        "spine.003": Vector((0.0, 0.0, 1.0)),
        "neck": Vector((0.0, 0.0, 1.0)),
        "head": Vector((0.0, 0.0, 1.0)),
        "thigh.L": Vector((0.0, 0.0, -1.0)),
        "shin.L": Vector((0.0, 0.0, -1.0)),
        "foot.L": Vector((0.0, -1.0, 0.0)),
        "toe.L": Vector((0.0, -1.0, 0.0)),
        "thigh.R": Vector((0.0, 0.0, -1.0)),
        "shin.R": Vector((0.0, 0.0, -1.0)),
        "foot.R": Vector((0.0, -1.0, 0.0)),
        "toe.R": Vector((0.0, -1.0, 0.0)),
        # Arm chain only: clavicles intentionally keep neutral M_align = R_rest (R_sp3.T @ R_clav == I in both T/A-pose)
        "upper_arm.L": Vector((+1.0, 0.0, 0.0)),
        "forearm.L": Vector((+1.0, 0.0, 0.0)),
        "hand.L": Vector((+1.0, 0.0, 0.0)),
        "upper_arm.R": Vector((-1.0, 0.0, 0.0)),
        "forearm.R": Vector((-1.0, 0.0, 0.0)),
        "hand.R": Vector((-1.0, 0.0, 0.0)),
    }
    arm_names = {"upper_arm.L", "upper_arm.R", "forearm.L", "forearm.R", "hand.L", "hand.R"}
    M_align = {}
    for key, bn in bmap:
        if bn not in arm.data.bones:
            continue
        cname = str(key)
        b = arm.data.bones[bn]
        R_rest = (mw @ b.matrix_local).to_3x3()
        t_dir = canonical_t_by_name.get(cname) if cname is not None else None
        if cname in arm_names and t_dir is not None:
            ws_dir = (R_mw @ (b.tail_local - b.head_local)).normalized()
            R_t_to_ws = t_dir.rotation_difference(ws_dir).to_matrix()
            M_align[bn] = R_t_to_ws.transposed() @ R_rest
        else:
            M_align[bn] = R_rest
    return M_align


def reset_all_ctrl_bones(arm):
    if arm.animation_data:
        arm.animation_data.action = None
        arm.animation_data.use_nla = False
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
        pb.rotation_mode = 'XYZ'
        pb.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()


def compute_rig_leg_length_m(
    arm,
    profile: cs.RigProfile,
    *,
    fallback_m: float | None = None,
) -> float:
    """Compute target rig rest-pose leg length (meters) as the mean of the left and right thigh+shin lengths.

    Matches the segment (`|shin - thigh| + |foot - shin|`) measured by
    `motion_contract.compute_motion_leg_length_m()` without clamping small rigs.
    """
    mw = arm.matrix_world
    bones = arm.data.bones
    leg_lens: list[float] = []
    for side in ("L", "R"):
        thigh_bn = profile.resolve_def_bone(f"thigh.{side}")
        shin_bn = profile.resolve_def_bone(f"shin.{side}")
        foot_bn = profile.resolve_def_bone(f"foot.{side}")
        if thigh_bn in bones and shin_bn in bones and foot_bn in bones:
            p_thigh = mw @ bones[thigh_bn].head_local
            p_shin = mw @ bones[shin_bn].head_local
            p_foot = mw @ bones[foot_bn].head_local
            leg_lens.append((p_shin - p_thigh).length + (p_foot - p_shin).length)
    if leg_lens:
        return sum(leg_lens) / len(leg_lens)
    if fallback_m is not None:
        return float(fallback_m)
    raise ValueError(
        f"Armature {arm.name!r} is missing required leg deform bones (thigh/shin/foot) to measure leg length."
    )


def set_pose_bone_world_rot(arm, pb, desired_rot_world_3x3):
    bpy.context.view_layer.update()
    bone = pb.bone
    if pb.parent is not None:
        parent_w = arm.matrix_world @ pb.parent.matrix
        rest_rel = bone.parent.matrix_local.inverted() @ bone.matrix_local
        basis_w = (parent_w @ rest_rel).to_3x3()
    else:
        basis_w = (arm.matrix_world @ bone.matrix_local).to_3x3()
    local_rot = basis_w.inverted() @ desired_rot_world_3x3
    pb.rotation_mode = 'XYZ'
    pb.rotation_euler = local_rot.to_euler('XYZ', pb.rotation_euler)


def set_pose_bone_world_transform(arm, pb, world_pos, world_rot_3x3):
    bpy.context.view_layer.update()
    bone = pb.bone
    if pb.parent is not None:
        parent_w = arm.matrix_world @ pb.parent.matrix
        rest_rel = bone.parent.matrix_local.inverted() @ bone.matrix_local
        basis_m = parent_w @ rest_rel
    else:
        basis_m = arm.matrix_world @ bone.matrix_local
    target_m = world_rot_3x3.to_4x4()
    target_m.translation = world_pos
    local_m = basis_m.inverted() @ target_m
    pb.location = local_m.to_translation()
    pb.rotation_mode = 'XYZ'
    pb.rotation_euler = local_m.to_3x3().to_euler('XYZ', pb.rotation_euler)


def _resolve_profile_ctrl_bone(
    canonical_joint: str,
    profile: cs.RigProfile | None = None,
    default_name: str | None = None,
) -> str:
    if profile is not None:
        if profile.ctrl_bones and canonical_joint in profile.ctrl_bones:
            return profile.ctrl_bones[canonical_joint]
        if profile.ctrl_prefixes and "body_ctrl" in profile.ctrl_prefixes:
            return f"{profile.ctrl_prefixes['body_ctrl']}{canonical_joint}"
    return default_name or f"{cs.DEFAULT_BODY_CTRL_PREFIX}{canonical_joint}"


def validate_clavicle_target_bones(arm, profile: cs.RigProfile | None = None) -> tuple[str, dict[str, str]]:
    """Fail-closed check that the target armature has `spine.003` and `clavicle.L/R` control bones."""
    spine3_ctrl = _resolve_profile_ctrl_bone("spine.003", profile, "CTRL-spine.003")
    clav_ctrl = strat.resolve_clavicle_ctrl_bones(profile)
    required = [spine3_ctrl, clav_ctrl["L"], clav_ctrl["R"]]
    missing = [bn for bn in required if bn not in arm.pose.bones or bn not in arm.data.bones]
    if missing:
        raise ValueError(
            f"Active clavicle_mode requires target control bones {missing} in armature {arm.name!r} "
            f"(resolved spine.003={spine3_ctrl!r}, clavicles={clav_ctrl!r})."
        )
    return spine3_ctrl, clav_ctrl


def _is_pose_bone_ancestor(pb_child, pb_ancestor) -> bool:
    cur = pb_child.parent
    while cur is not None:
        if cur == pb_ancestor:
            return True
        cur = cur.parent
    return False


def _mat3_to_np(m) -> np.ndarray:
    if isinstance(m, np.ndarray):
        return np.asarray(m, dtype=np.float64)
    return np.array(
        [
            [float(m[0][0]), float(m[0][1]), float(m[0][2])],
            [float(m[1][0]), float(m[1][1]), float(m[1][2])],
            [float(m[2][0]), float(m[2][1]), float(m[2][2])],
        ],
        dtype=np.float64,
    )


def compute_ik_elevate_clavicle_world_rot(
    arm,
    side: str,
    hand_target_w: Vector,
    *,
    profile: dict | None = None,
) -> Matrix:
    """Singularity-free anatomical 1-DOF clavicle elevation (0°..20° upward) from IK hand target height."""
    mw = arm.matrix_world
    spine3_ctrl, clav_ctrl_map = validate_clavicle_target_bones(arm, profile)
    clav_ctrl = clav_ctrl_map[side]
    pb_sp = arm.pose.bones[spine3_ctrl]
    R_sp = (mw @ pb_sp.matrix).to_3x3()
    R_sp_rest = (mw @ arm.data.bones[spine3_ctrl].matrix_local).to_3x3()
    R_clav_rest = (mw @ arm.data.bones[clav_ctrl].matrix_local).to_3x3()
    R_clav_neutral = (R_sp @ R_sp_rest.transposed()) @ R_clav_rest

    S_ref = mw @ pb_sp.tail
    dz = hand_target_w.z - S_ref.z
    u = max(0.0, min(1.0, (dz + CLAVICLE_IK_ELEV_Z_OFFSET_M) / CLAVICLE_IK_ELEV_Z_SPAN_M))
    elev_deg = CLAVICLE_IK_ELEV_MAX_DEG * (u * u * (SMOOTHSTEP_COEFF - 2.0 * u))
    ch_fwd_w = (R_sp @ (R_sp_rest.transposed() @ Vector((0.0, -1.0, 0.0)))).normalized()
    sgn = +1.0 if side == "L" else -1.0
    R_elev = Matrix.Rotation(math.radians(elev_deg * sgn), 3, ch_fwd_w)
    return R_elev @ R_clav_neutral


def compute_source_2dof_clavicle_world_rot(
    arm,
    side: str,
    R_sp3_bl,
    R_clav_bl,
    *,
    profile: dict | None = None,
    gain: float = strat.DEFAULT_CLAVICLE_GAIN,
    elev_limits_deg: tuple[float, float] = strat.DEFAULT_CLAVICLE_ELEV_LIMITS_DEG,
    protract_limits_deg: tuple[float, float] = strat.DEFAULT_CLAVICLE_PROTRACT_LIMITS_DEG,
) -> Matrix:
    """Apply twist-free clamped 2-DOF source clavicle swing onto the live posed torso in world space."""
    mw = arm.matrix_world
    spine3_ctrl, clav_ctrl_map = validate_clavicle_target_bones(arm, profile)
    clav_ctrl = clav_ctrl_map[side]

    R_swing_np = strat.compute_clamped_clavicle_2dof_swing_np(
        _mat3_to_np(R_sp3_bl),
        _mat3_to_np(R_clav_bl),
        side,
        gain=gain,
        elev_limits_deg=elev_limits_deg,
        protract_limits_deg=protract_limits_deg,
    )
    R_swing = Matrix(
        (
            (float(R_swing_np[0, 0]), float(R_swing_np[0, 1]), float(R_swing_np[0, 2])),
            (float(R_swing_np[1, 0]), float(R_swing_np[1, 1]), float(R_swing_np[1, 2])),
            (float(R_swing_np[2, 0]), float(R_swing_np[2, 1]), float(R_swing_np[2, 2])),
        )
    )
    R_sp_live = (mw @ arm.pose.bones[spine3_ctrl].matrix).to_3x3()
    R_sp_rest = (mw @ arm.data.bones[spine3_ctrl].matrix_local).to_3x3()
    R_clav_rest = (mw @ arm.data.bones[clav_ctrl].matrix_local).to_3x3()
    R_sp_delta = R_sp_live @ R_sp_rest.transposed()
    return R_sp_delta @ R_swing @ R_clav_rest


def compute_clavicle_world_targets(
    arm,
    clavicle_mode: str,
    *,
    profile: dict | None = None,
    R_sp3_bl=None,
    R_clav_bl_map: dict[str, object] | None = None,
    hand_targets_w: dict[str, Vector] | None = None,
    gain: float = strat.DEFAULT_CLAVICLE_GAIN,
    elev_limits_deg: tuple[float, float] = strat.DEFAULT_CLAVICLE_ELEV_LIMITS_DEG,
    protract_limits_deg: tuple[float, float] = strat.DEFAULT_CLAVICLE_PROTRACT_LIMITS_DEG,
) -> dict[str, Matrix]:
    """Dispatch bilateral world-space clavicle targets for `clavicle_mode` (`rig_auto` | `ik_elevate` | `source_2dof`)."""
    if clavicle_mode == "rig_auto":
        return {}
    if clavicle_mode == "source_2dof":
        if R_sp3_bl is None or not R_clav_bl_map or "L" not in R_clav_bl_map or "R" not in R_clav_bl_map:
            raise ValueError("clavicle_mode='source_2dof' requires R_sp3_bl and bilateral R_clav_bl_map['L'/'R'].")
        return {
            side: compute_source_2dof_clavicle_world_rot(
                arm,
                side,
                R_sp3_bl,
                R_clav_bl_map[side],
                profile=profile,
                gain=gain,
                elev_limits_deg=elev_limits_deg,
                protract_limits_deg=protract_limits_deg,
            )
            for side in ("L", "R")
        }
    if clavicle_mode == "ik_elevate":
        mw = arm.matrix_world
        if profile is None:
            prof = cs.RigProfile()
        elif isinstance(profile, cs.RigProfile):
            prof = profile
        else:
            raise TypeError(f"profile must be a RigProfile or None, got {type(profile).__name__}.")
        ht_map = hand_targets_w
        if ht_map is None:
            ht_map = {
                side: (mw @ arm.pose.bones[prof.resolve_def_bone(f"hand.{side}")].head).copy()
                for side in ("L", "R")
            }
        return {
            side: compute_ik_elevate_clavicle_world_rot(arm, side, ht_map[side], profile=profile)
            for side in ("L", "R")
        }
    raise ValueError(f"Unsupported clavicle_mode={clavicle_mode!r}; expected one of {strat.VALID_CLAVICLE_MODES}")


def mute_clavicle_auto_bones(arm, clav_auto: dict[str, str]) -> list[tuple[object, bool]]:
    """Temporarily mute all constraints on rig-profile `clavicle_auto_bones` and flush depsgraph."""
    saved_cons: list[tuple[object, bool]] = []
    for side in ("L", "R"):
        auto_bn = clav_auto.get(side)
        pb_auto = arm.pose.bones.get(auto_bn) if auto_bn else None
        if pb_auto is not None:
            for c in pb_auto.constraints:
                saved_cons.append((c, bool(c.mute)))
                c.mute = True
    if saved_cons:
        bpy.context.view_layer.update()
    return saved_cons


def apply_clavicle_world_targets(
    arm,
    clav_rots: dict[str, Matrix],
    clav_ctrl: dict[str, str],
    *,
    preserve_upper_arm_ctrls: dict[str, str] | None = None,
) -> None:
    """Apply world-space clavicle targets, preserving child upper-arm world rotations when hierarchically parented."""
    mw = arm.matrix_world
    saved_arms: list[tuple[object, Matrix]] = []
    if preserve_upper_arm_ctrls:
        bpy.context.view_layer.update()
        for side in clav_rots:
            pb_clav = arm.pose.bones.get(clav_ctrl.get(side, ""))
            pb_arm = arm.pose.bones.get(preserve_upper_arm_ctrls.get(side, ""))
            if pb_clav is not None and pb_arm is not None and _is_pose_bone_ancestor(pb_arm, pb_clav):
                saved_arms.append((pb_arm, (mw @ pb_arm.matrix).to_3x3().copy()))

    for side, R_tgt in clav_rots.items():
        pb_clav = arm.pose.bones.get(clav_ctrl.get(side, ""))
        if pb_clav is not None:
            set_pose_bone_world_rot(arm, pb_clav, R_tgt)

    for pb_arm, R_u_saved in saved_arms:
        set_pose_bone_world_rot(arm, pb_arm, R_u_saved)

    bpy.context.view_layer.update()


def restore_and_compensate_clavicle_auto(
    arm,
    saved_cons: list[tuple[object, bool]],
    clav_rots: dict[str, Matrix],
    clav_ctrl: dict[str, str],
    *,
    compensate: bool = True,
) -> None:
    """Restore muted `clavicle_auto_bones` constraints and counter-compensate `CTRL-clavicle` to hold `clav_rots` 1:1.

    Note: Do NOT snapshot/overwrite child `CTRL-upper_arm` here; because `CTRL-clavicle` is restored to its exact
    pre-unmute world rotation `clav_rots[side]`, any hierarchically parented child `CTRL-upper_arm` returns to its
    exact solved world rotation automatically without picking up the transient `MCH-clavicle_auto` deflection.
    """
    if not saved_cons:
        return
    for c, was_muted in saved_cons:
        c.mute = was_muted
    bpy.context.view_layer.update()
    if compensate and clav_rots:
        apply_clavicle_world_targets(arm, clav_rots, clav_ctrl)


def set_hand_pose_preset(arm, side, preset_a, preset_b=None, blend=0.0):
    sgn = +1.0 if side == "R" else -1.0
    pa = HAND_PRESETS[preset_a]
    pb_dict = HAND_PRESETS[preset_b] if preset_b is not None else pa
    t = float(max(0.0, min(1.0, blend)))

    for fname in ("index", "middle", "ring", "pinky"):
        a = pa[fname]
        b = pb_dict[fname]
        mx = a[0] * (1 - t) + b[0] * t
        px = a[1] * (1 - t) + b[1] * t
        dx = a[2] * (1 - t) + b[2] * t
        sz = a[3] * (1 - t) + b[3] * t
        for seg, ex, ez in (("01", mx, sz * sgn), ("02", px, 0.0), ("03", dx, 0.0)):
            pbn = arm.pose.bones.get(f"CTRL-{fname}.{seg}.{side}")
            if pbn:
                pbn.rotation_mode = 'XYZ'
                pbn.rotation_euler = (math.radians(ex), 0.0, math.radians(ez))

    ta = pa["thumb"]
    tb = pb_dict["thumb"]
    t1x = ta[0] * (1 - t) + tb[0] * t
    t1y = ta[1] * (1 - t) + tb[1] * t
    t1z = ta[2] * (1 - t) + tb[2] * t
    t2x = ta[3] * (1 - t) + tb[3] * t
    t3x = ta[4] * (1 - t) + tb[4] * t
    for seg, eul in (("01", (t1x, t1y * sgn, t1z * sgn)), ("02", (t2x, 0.0, 0.0)), ("03", (t3x, 0.0, 0.0))):
        pbn = arm.pose.bones.get(f"CTRL-thumb.{seg}.{side}")
        if pbn:
            pbn.rotation_mode = 'XYZ'
            pbn.rotation_euler = tuple(math.radians(v) for v in eul)


def measure_curled_grip_data(arm, side: str = "R", *, grip_radius_m: float):
    radius = cs.validate_finite_float(grip_radius_m, "grip_radius_m", positive=True)
    reset_all_ctrl_bones(arm)
    mw = arm.matrix_world
    R_fa_rest = (mw @ arm.data.bones[f"DEF-forearm.{side}"].matrix_local).to_3x3()
    R_h_rest = (mw @ arm.data.bones[f"DEF-hand.{side}"].matrix_local).to_3x3()
    R_hand_to_forearm_rest = R_fa_rest.transposed() @ R_h_rest

    set_hand_pose_preset(arm, side, "Grip_Tight")
    bpy.context.view_layer.update()

    pb_h = arm.pose.bones[f"DEF-hand.{side}"]
    hm_inv = (mw @ pb_h.matrix).inverted()

    finger_centers = {}
    for fname in ("index", "middle", "ring", "pinky"):
        b1 = arm.pose.bones[f"DEF-{fname}.01.{side}"]
        b2 = arm.pose.bones[f"DEF-{fname}.02.{side}"]
        b3 = arm.pose.bones[f"DEF-{fname}.03.{side}"]
        p_mcp = hm_inv @ (mw @ b1.head)
        p_pip = hm_inv @ (mw @ b1.tail)
        p_dip = hm_inv @ (mw @ b2.tail)
        p_tip = hm_inv @ (mw @ b3.tail)
        finger_centers[fname] = (
            p_mcp * GRIP_PHALANX_MCP_WEIGHT
            + p_pip * GRIP_PHALANX_PIP_WEIGHT
            + p_dip * GRIP_PHALANX_DIP_WEIGHT
            + p_tip * GRIP_PHALANX_TIP_WEIGHT
        )

    grip_ctr_loc = (
        finger_centers["index"] * GRIP_FINGER_INDEX_WEIGHT
        + finger_centers["middle"] * GRIP_FINGER_MIDDLE_WEIGHT
        + finger_centers["ring"] * GRIP_FINGER_RING_WEIGHT
        + finger_centers["pinky"] * GRIP_FINGER_PINKY_WEIGHT
    )
    raw_ax = (finger_centers["index"] - finger_centers["pinky"]).normalized()
    weapon_ax_loc = (raw_ax + Vector((0.0, GRIP_AXIS_FORWARD_BIAS, 0.0))).normalized()

    m_mcp = hm_inv @ (mw @ arm.pose.bones[f"DEF-middle.01.{side}"].head)
    m_pip = hm_inv @ (mw @ arm.pose.bones[f"DEF-middle.01.{side}"].tail)
    palm_raw = m_pip - m_mcp
    palm_n_loc = (palm_raw - weapon_ax_loc * palm_raw.dot(weapon_ax_loc)).normalized()

    rel_mcp = grip_ctr_loc - m_mcp
    rel_perp = rel_mcp - weapon_ax_loc * rel_mcp.dot(weapon_ax_loc)
    cur_r = rel_perp.length
    min_r = radius + GRIP_MIN_RADIUS_CLEARANCE_M
    if cur_r > EPS_NORM and cur_r < min_r:
        grip_ctr_loc = grip_ctr_loc + rel_perp.normalized() * (min_r - cur_r)

    i_mcp = hm_inv @ (mw @ arm.pose.bones[f"DEF-index.01.{side}"].head)
    p_mcp = hm_inv @ (mw @ arm.pose.bones[f"DEF-pinky.01.{side}"].head)
    true_palm_n_loc = (m_mcp.normalized()).cross((i_mcp - p_mcp).normalized()).normalized()
    if true_palm_n_loc.dot(grip_ctr_loc - m_mcp) < 0.0:
        true_palm_n_loc = -true_palm_n_loc

    reset_all_ctrl_bones(arm)
    return {
        "grip_ctr_loc": grip_ctr_loc,
        "weapon_ax_loc": weapon_ax_loc,
        "palm_n_loc": palm_n_loc,
        "true_palm_n_loc": true_palm_n_loc,
        "R_hand_to_forearm_rest": R_hand_to_forearm_rest,
    }


def _measure_rest_floor_z(
    arm,
    side: str,
    footwear_meshes: Mapping[str, str],
    deps,
    fallback_cache: list[float] | None = None,
) -> float:
    """Measure rest-pose sole floor Z (meters) for one foot side from footwear mesh or bound meshes."""
    mesh_name = footwear_meshes.get(side, "")
    if mesh_name and mesh_name in bpy.data.objects:
        obj = bpy.data.objects[mesh_name]
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        min_z = min((ev.matrix_world @ v.co).z for v in me.vertices) if me.vertices else None
        ev.to_mesh_clear()
        if min_z is not None:
            return min_z

    if fallback_cache is not None and fallback_cache:
        return fallback_cache[0]

    # Generic fallback: lowest vertex across all armature-bound meshes near floor
    zs = []
    for o in bpy.data.objects:
        if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers):
            ev = o.evaluated_get(deps)
            me = ev.to_mesh()
            if me.vertices:
                zs.append(min((ev.matrix_world @ v.co).z for v in me.vertices))
            ev.to_mesh_clear()
    fallback_min_z = min(zs) if zs else 0.0
    if fallback_cache is not None:
        fallback_cache.append(fallback_min_z)
    return fallback_min_z


def measure_rest_sole_offsets(
    arm,
    footwear_meshes: Mapping[str, str] | None = None,
    def_bones: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Measure exact ankle-to-sole vertical offset at rest pose (profile mesh or auto-fallback)."""
    reset_all_ctrl_bones(arm)
    mw = arm.matrix_world
    deps = bpy.context.evaluated_depsgraph_get()
    fm = footwear_meshes or {}
    db = def_bones or {}
    fallback_cache: list[float] = []
    info: dict[str, float] = {}
    for side in ("L", "R"):
        foot_bn = db.get(f"foot.{side}", f"DEF-foot.{side}")
        if foot_bn not in arm.pose.bones:
            raise KeyError(f"Foot bone {foot_bn!r} not found in armature {arm.name!r}")
        ankle_z = (mw @ arm.pose.bones[foot_bn].head).z
        min_z = _measure_rest_floor_z(arm, side, fm, deps, fallback_cache=fallback_cache)
        info[side] = max(MIN_SOLE_OFFSET_M, ankle_z - min_z)
        print(f"[SOLE .{side}] rest ankle_z={ankle_z:.4f}m, sole_min_z={min_z:.4f}m -> offset={info[side]:.4f}m", flush=True)
    return info


def measure_rest_toe_sole_offsets(
    arm,
    profile: cs.RigProfile | Mapping[str, Any],
    *,
    reset_pose: bool = True,
) -> dict[str, float]:
    """Measure rest-pose vertical offset from each resolved toe bone envelope to the sole floor."""
    prof = profile if isinstance(profile, cs.RigProfile) else cs.coerce_rig_profile(profile)
    if reset_pose:
        reset_all_ctrl_bones(arm)
    mw = arm.matrix_world
    deps = bpy.context.evaluated_depsgraph_get()
    fm = prof.footwear_meshes or {}
    fallback_cache: list[float] = []
    info: dict[str, float] = {}
    for side in ("L", "R"):
        toe_bn = prof.resolve_def_bone(f"toe.{side}")
        if toe_bn not in arm.pose.bones:
            continue
        pb_toe = arm.pose.bones[toe_bn]
        toe_rest_min_z = min((mw @ pb_toe.head).z, (mw @ pb_toe.tail).z)
        min_z = _measure_rest_floor_z(arm, side, fm, deps, fallback_cache=fallback_cache)
        info[side] = max(0.0, toe_rest_min_z - min_z)
        print(
            f"[TOE-SOLE .{side}] rest toe_min_z={toe_rest_min_z:.4f}m, sole_min_z={min_z:.4f}m -> offset={info[side]:.4f}m",
            flush=True,
        )
    return info


def compute_frame_min_sole_cm(
    arm,
    profile: cs.RigProfile | Mapping[str, Any],
    sole_offsets: Mapping[str, float],
    toe_sole_offsets: Mapping[str, float] | None = None,
    *,
    fallback_sole_offset_m: float | None = None,
) -> float | None:
    """Compute current-frame minimum sole clearance (cm) across ankle heads and resolved toe bone envelopes."""
    prof = profile if isinstance(profile, cs.RigProfile) else cs.coerce_rig_profile(profile)
    mw = arm.matrix_world
    samples_cm: list[float] = []
    for side in ("L", "R"):
        foot_bn = prof.resolve_def_bone(f"foot.{side}")
        if foot_bn in arm.pose.bones:
            ankle_off = sole_offsets.get(side, fallback_sole_offset_m)
            if ankle_off is not None:
                ankle_z = (mw @ arm.pose.bones[foot_bn].head).z
                samples_cm.append((ankle_z - ankle_off) * METERS_TO_CM)
        if toe_sole_offsets and side in toe_sole_offsets:
            toe_bn = prof.resolve_def_bone(f"toe.{side}")
            if toe_bn in arm.pose.bones:
                pb_toe = arm.pose.bones[toe_bn]
                toe_z = min((mw @ pb_toe.head).z, (mw @ pb_toe.tail).z)
                samples_cm.append((toe_z - toe_sole_offsets[side]) * METERS_TO_CM)
    return min(samples_cm) if samples_cm else None


def decompose_forearm_hand_angles(R_forearm_w, R_hand_w, R_hand_to_forearm_rest):
    R_neutral = R_forearm_w @ R_hand_to_forearm_rest
    R_rel = R_neutral.transposed() @ R_hand_w
    q = R_rel.to_quaternion()
    q_tw = Quaternion((q.w, 0.0, q.y, 0.0))
    if q_tw.magnitude > EPS_QUAT:
        q_tw.normalize()
    else:
        q_tw = Quaternion((1.0, 0.0, 0.0, 0.0))
    q_sw = q @ q_tw.conjugated()
    tw_deg = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, abs(q_tw.w)))))
    sw_deg = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, abs(q_sw.w)))))
    return sw_deg, tw_deg


def build_explicit_grip_hand_rot(weapon_dir_w, grip_sign, palm_dir_w, grip_data):
    s_tgt = (weapon_dir_w * grip_sign).normalized()
    p_tgt = palm_dir_w - s_tgt * palm_dir_w.dot(s_tgt)
    if p_tgt.length < EPS_NORM:
        p_tgt = Vector((0.0, 1.0, 0.0)) - s_tgt * s_tgt.y
    p_tgt.normalize()

    pl = grip_data["palm_n_loc"]
    sl = grip_data["weapon_ax_loc"]
    xl = pl.cross(sl).normalized()
    pl = sl.cross(xl).normalized()
    R_local_ref = Matrix((xl, pl, sl)).transposed()

    xw = p_tgt.cross(s_tgt).normalized()
    p_tgt = s_tgt.cross(xw).normalized()
    R_world_ref = Matrix((xw, p_tgt, s_tgt)).transposed()
    return R_world_ref @ R_local_ref.transposed()


def build_v2_arm_frames(S, E, W, fallback_out):
    u_dir = (E - S).normalized()
    f_dir = (W - E).normalized()
    elbow_out = E - S.lerp(W, 0.5)
    if elbow_out.length < EPS_NORM:
        elbow_out = fallback_out
    elbow_out = elbow_out.normalized()

    z_u = elbow_out - u_dir * elbow_out.dot(u_dir)
    if z_u.length < EPS_NORM:
        z_u = fallback_out - u_dir * fallback_out.dot(u_dir)
    z_u.normalize()
    x_u = u_dir.cross(z_u).normalized()
    z_u = x_u.cross(u_dir).normalized()
    R_u_w = Matrix((x_u, u_dir, z_u)).transposed()

    z_f = x_u.cross(f_dir)
    if z_f.length < EPS_NORM:
        z_f = elbow_out - f_dir * elbow_out.dot(f_dir)
    z_f.normalize()
    if z_f.dot(elbow_out) < 0.0:
        z_f = -z_f
    x_f = f_dir.cross(z_f).normalized()
    z_f = x_f.cross(f_dir).normalized()
    R_f_w = Matrix((x_f, f_dir, z_f)).transposed()
    return R_u_w, R_f_w


def solve_arm_on_weapon_closed_loop(
    arm, side, grip_target_w, weapon_dir_w, grip_data, elbow_pole_hint,
    grip_sign=+1.0, pref_palm_w=None, prev_palm_w=None, prev_pole_w=None,
    max_swivel_deg=ARM_DEFAULT_MAX_SWIVEL_DEG, lock_palm=False, iters=3,
    palm_weight=cs.DEFAULT_PALM_WEIGHT_NO_OBS,
    tw_free_deg=cs.DEFAULT_TW_FREE_DEG_NO_OBS,
    elbow_cont_weight=ARM_DEFAULT_ELBOW_CONT_WEIGHT,
    use_spine_axis_clearance: bool = False,
):
    pb_u = arm.pose.bones[f"CTRL-upper_arm.{side}"]
    pb_f = arm.pose.bones[f"CTRL-forearm.{side}"]
    pb_h = arm.pose.bones[f"CTRL-hand.{side}"]
    def_u = arm.pose.bones[f"DEF-upper_arm.{side}"]

    mw = arm.matrix_world
    L1 = (mw @ arm.data.bones[f"DEF-upper_arm.{side}"].tail_local - mw @ arm.data.bones[f"DEF-upper_arm.{side}"].head_local).length
    L2 = (mw @ arm.data.bones[f"DEF-forearm.{side}"].tail_local - mw @ arm.data.bones[f"DEF-forearm.{side}"].head_local).length
    max_reach = (L1 + L2) * ARM_MAX_REACH_RATIO
    min_reach = abs(L1 - L2) + ARM_MIN_REACH_MARGIN_M

    s_ax = weapon_dir_w.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(s_ax.z) < ARM_UP_REF_Z_THRESH else Vector((1.0, 0.0, 0.0))
    u_perp = (ref - s_ax * ref.dot(s_ax)).normalized()
    v_perp = s_ax.cross(u_perp).normalized()
    pole_v = elbow_pole_hint.normalized()
    prev_palm_n = prev_palm_w.normalized() if prev_palm_w is not None and prev_palm_w.length > EPS_NORM else None
    prev_pole_n = prev_pole_w.normalized() if prev_pole_w is not None and prev_pole_w.length > EPS_NORM else None

    best_palm = pref_palm_w.normalized() if pref_palm_w is not None else u_perp
    best_pole = pole_v
    wb_out, tw_out = 0.0, 0.0

    for it in range(iters):
        bpy.context.view_layer.update()
        S = mw @ def_u.head
        C_chest = mw @ arm.pose.bones["DEF-spine.002"].head
        pb_sp1 = arm.pose.bones.get("DEF-spine.001")
        pb_sp3 = arm.pose.bones.get("DEF-spine.003")
        torso_p0 = (mw @ pb_sp1.head) if pb_sp1 is not None else None
        torso_p1 = (mw @ pb_sp3.tail) if pb_sp3 is not None else None
        torso_vec = (torso_p1 - torso_p0) if (torso_p0 is not None and torso_p1 is not None) else None
        torso_len = torso_vec.length if torso_vec is not None else 0.0
        torso_ax = (torso_vec / torso_len) if torso_len > EPS_NORM else None

        def eval_cand(palm_c, sw_list):
            R_h_w = build_explicit_grip_hand_rot(s_ax, float(grip_sign), palm_c, grip_data)
            W_exact = grip_target_w - (R_h_w @ grip_data["grip_ctr_loc"])
            to_w = W_exact - S
            dist = to_w.length
            d_c = max(min_reach, min(max_reach, dist))
            dir_sw = to_w.normalized() if dist > EPS_DIST else Vector((0.0, -1.0, 0.0))
            W_c = S + dir_sw * d_c

            cos_a = max(-1.0, min(1.0, (L1 * L1 + d_c * d_c - L2 * L2) / (2.0 * L1 * d_c)))
            sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
            base_p = pole_v - dir_sw * pole_v.dot(dir_sw)
            if base_p.length < EPS_NORM:
                base_p = Vector((-1.0 if side == "R" else +1.0, ARM_FALLBACK_POLE_Y, ARM_FALLBACK_POLE_Z))
                base_p = base_p - dir_sw * base_p.dot(dir_sw)
            base_p.normalize()

            if pref_palm_w is not None:
                live_palm_w = (R_h_w @ grip_data.get("true_palm_n_loc", grip_data["palm_n_loc"])).normalized()
                pref_pen = (1.0 - live_palm_w.dot(pref_palm_w.normalized())) * float(palm_weight)
            else:
                pref_pen = 0.0
            if prev_palm_n is not None:
                dpalm_deg = math.degrees(math.acos(max(-1.0, min(1.0, palm_c.dot(prev_palm_n)))))
                prev_pen = (dpalm_deg * dpalm_deg) * ARM_PREV_PALM_PENALTY_WEIGHT
            else:
                prev_pen = 0.0
            reach_pen = max(0.0, dist - max_reach) * ARM_REACH_PENALTY_GAIN

            best_loc = None
            for sw_deg in sw_list:
                pp = (Quaternion(dir_sw, math.radians(sw_deg)) @ base_p).normalized()
                E = S + dir_sw * (L1 * cos_a) + pp * (L1 * sin_a)
                R_u_w, R_f_w = build_v2_arm_frames(S, E, W_c, pp)
                wb_deg, tw_deg = decompose_forearm_hand_angles(R_f_w, R_h_w, grip_data["R_hand_to_forearm_rest"])

                torso_pen = 0.0
                for pt_chk, min_r in ((E, ARM_TORSO_ELBOW_MIN_R_M), (E.lerp(W_c, 0.5), ARM_TORSO_FOREARM_MIN_R_M)):
                    if use_spine_axis_clearance and torso_ax is not None and torso_p0 is not None:
                        u_sp = (pt_chk - torso_p0).dot(torso_ax) / torso_len
                        if ARM_TORSO_SPINE_U_MIN <= u_sp <= ARM_TORSO_SPINE_U_MAX:
                            proj_sp = torso_p0 + torso_ax * (u_sp * torso_len)
                            r_torso = (pt_chk - proj_sp).length
                            if r_torso < min_r:
                                torso_pen += (min_r - r_torso) * ARM_TORSO_PENALTY_GAIN
                    elif ARM_TORSO_CLEARANCE_Z_MIN_M <= pt_chk.z <= ARM_TORSO_CLEARANCE_Z_MAX_M:
                        r_xy = math.hypot(pt_chk.x - C_chest.x, pt_chk.y - C_chest.y)
                        if r_xy < min_r:
                            torso_pen += (min_r - r_xy) * ARM_TORSO_PENALTY_GAIN

                if prev_pole_n is not None:
                    dpole_deg = math.degrees(math.acos(max(-1.0, min(1.0, pp.dot(prev_pole_n)))))
                    pole_cont_pen = (dpole_deg * dpole_deg) * float(elbow_cont_weight)
                else:
                    pole_cont_pen = 0.0

                tw_pen = tw_deg * ARM_TWIST_LINEAR_WEIGHT + max(0.0, tw_deg - float(tw_free_deg)) * ARM_TWIST_EXCESS_WEIGHT
                cost = (
                    wb_deg * ARM_WRIST_BEND_WEIGHT
                    + tw_pen
                    + reach_pen
                    + abs(sw_deg) * ARM_SWIVEL_PENALTY_WEIGHT
                    + torso_pen
                    + pref_pen
                    + prev_pen
                    + pole_cont_pen
                )
                if best_loc is None or cost < best_loc[0]:
                    best_loc = (cost, palm_c, pp, R_u_w, R_f_w, R_h_w, wb_deg, tw_deg)
            return best_loc

        if lock_palm and pref_palm_w is not None:
            best = eval_cand(pref_palm_w.normalized(), list(range(-max_swivel_deg, max_swivel_deg + 1, 2)))
        elif it == 0:
            best = None
            cand_phis = [k * (2.0 * math.pi / float(ARM_PALM_COARSE_SAMPLES)) for k in range(ARM_PALM_COARSE_SAMPLES)]
            # The first palm and elbow pole seed continuity for the whole action.
            # A coarse sample can reverse the ranking of two grip branches, so
            # search every fine window once. With a prior, track one window.
            if prev_palm_n is not None:
                p_proj = prev_palm_n - s_ax * prev_palm_n.dot(s_ax)
                if p_proj.length > EPS_NORM:
                    p_proj.normalize()
                    cand_phis.append(math.atan2(p_proj.dot(v_perp), p_proj.dot(u_perp)))
                sw_c = range(-max_swivel_deg, max_swivel_deg + 1, ARM_SWIVEL_COARSE_STEP_DEG)
                best_phi = 0.0
                for phi in cand_phis:
                    pc = (u_perp * math.cos(phi) + v_perp * math.sin(phi)).normalized()
                    c = eval_cand(pc, sw_c)
                    if best is None or c[0] < best[0]:
                        best = c
                        best_phi = phi
                cand_phis = [best_phi]

            sw_f = range(-max_swivel_deg, max_swivel_deg + 1, 2)
            for center in cand_phis:
                for dd in range(-ARM_PALM_FINE_HALF_RANGE_DEG, ARM_PALM_FINE_HALF_RANGE_DEG + 1, 2):
                    phi = center + math.radians(dd)
                    pc = (u_perp * math.cos(phi) + v_perp * math.sin(phi)).normalized()
                    c = eval_cand(pc, sw_f)
                    if best is None or c[0] < best[0]:
                        best = c
            best_palm = best[1]
        else:
            best = eval_cand(best_palm, list(range(-max_swivel_deg, max_swivel_deg + 1, 2)))

        _, best_palm, best_pole, R_u_w, R_f_w, R_h_w, wb_out, tw_out = best
        set_pose_bone_world_rot(arm, pb_u, R_u_w)
        set_pose_bone_world_rot(arm, pb_f, R_f_w)
        set_pose_bone_world_rot(arm, pb_h, R_h_w)

    bpy.context.view_layer.update()
    return best_palm, best_pole, wb_out, tw_out


def solve_relaxed_free_arm_ik(arm, side, wrist_target_w, grip_data, elbow_pole_hint, forearm_roll_deg=0.0):
    pb_u = arm.pose.bones[f"CTRL-upper_arm.{side}"]
    pb_f = arm.pose.bones[f"CTRL-forearm.{side}"]
    pb_h = arm.pose.bones[f"CTRL-hand.{side}"]
    def_u = arm.pose.bones[f"DEF-upper_arm.{side}"]
    mw = arm.matrix_world
    L1 = (mw @ arm.data.bones[f"DEF-upper_arm.{side}"].tail_local - mw @ arm.data.bones[f"DEF-upper_arm.{side}"].head_local).length
    L2 = (mw @ arm.data.bones[f"DEF-forearm.{side}"].tail_local - mw @ arm.data.bones[f"DEF-forearm.{side}"].head_local).length

    for _ in range(3):
        bpy.context.view_layer.update()
        S = mw @ def_u.head
        to_w = wrist_target_w - S
        dist = to_w.length
        d_c = max(abs(L1 - L2) + ARM_MIN_REACH_MARGIN_M, min((L1 + L2) * ARM_MAX_REACH_RATIO, dist))
        dir_sw = to_w.normalized() if dist > EPS_DIST else Vector((0.0, -1.0, 0.0))
        W_c = S + dir_sw * d_c
        cos_a = max(-1.0, min(1.0, (L1 * L1 + d_c * d_c - L2 * L2) / (2.0 * L1 * d_c)))
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
        bp = elbow_pole_hint - dir_sw * elbow_pole_hint.dot(dir_sw)
        if bp.length < EPS_NORM:
            bp = Vector((+1.0 if side == "L" else -1.0, ARM_FALLBACK_POLE_Y, ARM_FALLBACK_POLE_Z))
            bp = bp - dir_sw * bp.dot(dir_sw)
        bp.normalize()
        E = S + dir_sw * (L1 * cos_a) + bp * (L1 * sin_a)
        R_u_w, R_f_w = build_v2_arm_frames(S, E, W_c, bp)
        R_roll = Euler((0.0, math.radians(forearm_roll_deg), 0.0), 'XYZ').to_matrix()
        R_h_w = R_f_w @ grip_data["R_hand_to_forearm_rest"] @ R_roll
        set_pose_bone_world_rot(arm, pb_u, R_u_w)
        set_pose_bone_world_rot(arm, pb_f, R_f_w)
        set_pose_bone_world_rot(arm, pb_h, R_h_w)
    bpy.context.view_layer.update()


def place_weapon_and_solve_hands(
    arm, r_grip_world, weapon_dir_w, s_R, s_L, grip_r, grip_l, pole_r, pole_l,
    two_handed=True, pref_r_palm=None, pref_l_palm=None, prev_palms=None,
    r_grip_sign=+1.0, l_grip_sign=+1.0, lock_r_palm=False, lock_l_palm=False,
    l_free_wrist=None, max_swivel_deg=ARM_DEFAULT_MAX_SWIVEL_DEG,
    palm_weight=cs.DEFAULT_PALM_WEIGHT_NO_OBS,
    tw_free_deg=cs.DEFAULT_TW_FREE_DEG_NO_OBS,
    l_reach_ratio=cs.DEFAULT_L_REACH_RATIO,
    ctrl_weapon_bone=cs.DEFAULT_CTRL_WEAPON_BONE, mch_grip_r_bone=cs.DEFAULT_MCH_GRIP_R_BONE,
    mch_grip_l_bone=cs.DEFAULT_MCH_GRIP_L_BONE,
    *,
    grip_l_rest_offset_y: float,
    pin_in_world: bool = False,
):
    grip_l_off = cs.validate_finite_float(grip_l_rest_offset_y, "grip_l_rest_offset_y")
    mw = arm.matrix_world
    s_ax = weapon_dir_w.normalized()
    up_ref = Vector((0.0, 0.0, 1.0)) if abs(s_ax.z) < WEAPON_UP_REF_Z_THRESH else Vector((1.0, 0.0, 0.0))
    x_st = s_ax.cross(up_ref).normalized()
    z_st = x_st.cross(s_ax).normalized()
    R_weapon_w = Matrix((x_st, s_ax, z_st)).transposed()

    C_weapon = r_grip_world - s_ax * float(s_R)
    pb_w = arm.pose.bones[ctrl_weapon_bone]
    set_pose_bone_world_transform(arm, pb_w, C_weapon, R_weapon_w)

    pb_gr = arm.pose.bones[mch_grip_r_bone]
    pb_gl = arm.pose.bones[mch_grip_l_bone]
    pb_gr.location = Vector((0.0, float(s_R), 0.0))
    pb_gl.location = Vector((0.0, float(s_L) - grip_l_off, 0.0))
    bpy.context.view_layer.update()

    prev_r = prev_palms.get("R") if prev_palms is not None else None
    prev_rp = prev_palms.get("R_pole") if prev_palms is not None else None
    palm_r, pole_r_out, _, _ = solve_arm_on_weapon_closed_loop(
        arm, "R", r_grip_world, s_ax, grip_r, pole_r,
        grip_sign=r_grip_sign, pref_palm_w=pref_r_palm, prev_palm_w=prev_r, prev_pole_w=prev_rp,
        lock_palm=lock_r_palm, max_swivel_deg=max_swivel_deg,
        palm_weight=palm_weight, tw_free_deg=tw_free_deg,
        use_spine_axis_clearance=pin_in_world,
    )

    if pin_in_world:
        anchor_r_ref = r_grip_world
    else:
        live_r_grip = (mw @ arm.pose.bones["DEF-hand.R"].matrix) @ grip_r["grip_ctr_loc"]
        C_weapon_live = live_r_grip - s_ax * float(s_R)
        set_pose_bone_world_transform(arm, pb_w, C_weapon_live, R_weapon_w)
        bpy.context.view_layer.update()
        anchor_r_ref = live_r_grip

    if prev_palms is not None:
        prev_palms["R"] = palm_r
        prev_palms["R_pole"] = pole_r_out

    if two_handed:
        S_l = mw @ arm.pose.bones["DEF-upper_arm.L"].head
        L1_l = (mw @ arm.data.bones["DEF-upper_arm.L"].tail_local - mw @ arm.data.bones["DEF-upper_arm.L"].head_local).length
        L2_l = (mw @ arm.data.bones["DEF-forearm.L"].tail_local - mw @ arm.data.bones["DEF-forearm.L"].head_local).length
        R_safe = (L1_l + L2_l) * float(l_reach_ratio)
        s_sep = float(s_L - s_R)
        l_tgt = anchor_r_ref + s_ax * s_sep
        if (l_tgt - S_l).length > R_safe:
            sgn_sep = 1.0 if s_sep >= 0.0 else -1.0
            if pin_in_world:
                rel_s = S_l - anchor_r_ref
                s_proj = rel_s.dot(s_ax)
                d_perp = (rel_s - s_ax * s_proj).length
                if d_perp <= R_safe:
                    half_chord = math.sqrt(max(0.0, R_safe * R_safe - d_perp * d_perp))
                    if sgn_sep > 0.0:
                        lo_s = max(HAND_SEP_SEARCH_MIN_M, s_proj - half_chord)
                        hi_s = s_proj + half_chord
                        best_sep = max(lo_s, min(hi_s, s_sep)) if lo_s <= hi_s else max(HAND_SEP_SEARCH_MIN_M, s_proj)
                    else:
                        lo_s = s_proj - half_chord
                        hi_s = min(-HAND_SEP_SEARCH_MIN_M, s_proj + half_chord)
                        best_sep = max(lo_s, min(hi_s, s_sep)) if lo_s <= hi_s else min(-HAND_SEP_SEARCH_MIN_M, s_proj)
                else:
                    best_sep = (
                        max(HAND_SEP_SEARCH_MIN_M, s_proj)
                        if sgn_sep > 0.0
                        else min(-HAND_SEP_SEARCH_MIN_M, s_proj)
                    )
            else:
                abs_sep = abs(s_sep)
                best_sep = sgn_sep * HAND_SEP_FALLBACK_MIN_M
                best_d = SENTINEL_DIST_M
                for k in range(HAND_SEP_SEARCH_STEPS + 1):
                    sc = abs_sep * (1.0 - k / float(HAND_SEP_SEARCH_STEPS))
                    if sc < HAND_SEP_SEARCH_MIN_M:
                        break
                    dc = ((anchor_r_ref + s_ax * (sgn_sep * sc)) - S_l).length
                    if dc <= R_safe:
                        best_sep = sgn_sep * sc
                        break
                    if dc < best_d:
                        best_d = dc
                        best_sep = sgn_sep * sc
            s_sep = best_sep
            l_tgt = anchor_r_ref + s_ax * s_sep
            pb_gl.location = Vector((0.0, float(s_R + s_sep) - grip_l_off, 0.0))
            bpy.context.view_layer.update()

        prev_l = prev_palms.get("L") if prev_palms is not None else None
        prev_lp = prev_palms.get("L_pole") if prev_palms is not None else None
        palm_l, pole_l_out, _, _ = solve_arm_on_weapon_closed_loop(
            arm, "L", l_tgt, s_ax, grip_l, pole_l,
            grip_sign=l_grip_sign, pref_palm_w=pref_l_palm, prev_palm_w=prev_l, prev_pole_w=prev_lp,
            lock_palm=lock_l_palm, max_swivel_deg=max_swivel_deg,
            palm_weight=palm_weight, tw_free_deg=tw_free_deg,
            use_spine_axis_clearance=pin_in_world,
        )
        if prev_palms is not None:
            prev_palms["L"] = palm_l
            prev_palms["L_pole"] = pole_l_out
    elif l_free_wrist is not None:
        solve_relaxed_free_arm_ik(arm, "L", l_free_wrist, grip_l, pole_l, forearm_roll_deg=0.0)


def _measure_leg_ground_target(arm, side: str, sole_offsets: dict, floor_z: float):
    mw = arm.matrix_world
    H = (mw @ arm.pose.bones[f"DEF-thigh.{side}"].head).copy()
    K = (mw @ arm.pose.bones[f"DEF-shin.{side}"].head).copy()
    A = (mw @ arm.pose.bones[f"DEF-foot.{side}"].head).copy()
    f_tail = (mw @ arm.pose.bones[f"DEF-foot.{side}"].tail).copy()
    fwd_xy = Vector((f_tail.x - A.x, f_tail.y - A.y, 0.0))
    fwd_xy = fwd_xy.normalized() if fwd_xy.length > EPS_NORM else Vector((0.0, -1.0, 0.0))

    L1 = (mw @ arm.data.bones[f"DEF-thigh.{side}"].tail_local - mw @ arm.data.bones[f"DEF-thigh.{side}"].head_local).length
    L2 = (mw @ arm.data.bones[f"DEF-shin.{side}"].tail_local - mw @ arm.data.bones[f"DEF-shin.{side}"].head_local).length
    max_r = (L1 + L2) * LEG_MAX_REACH_RATIO
    min_r = abs(L1 - L2) + LEG_MIN_REACH_MARGIN_M

    A_tgt = Vector((A.x, A.y, sole_offsets[side] + floor_z))
    pole = K - H.lerp(A, 0.5)
    if pole.length < LEG_POLE_MIN_LEN_M:
        pole = fwd_xy
    pole = pole.normalized()

    drop_s = 0.0
    lift_s = 0.0
    d_xy = math.hypot(A_tgt.x - H.x, A_tgt.y - H.y)
    if d_xy < max_r - LEG_XY_REACH_MARGIN_M:
        max_dz = math.sqrt(max(0.0, max_r * max_r - d_xy * d_xy))
        cur_dz = H.z - A_tgt.z
        if cur_dz > max_dz:
            drop_s = cur_dz - max_dz
    else:
        scale_xy = (max_r * LEG_XY_CLAMP_RATIO) / max(d_xy, EPS_DIST)
        A_tgt.x = H.x + (A_tgt.x - H.x) * scale_xy
        A_tgt.y = H.y + (A_tgt.y - H.y) * scale_xy
        max_dz = math.sqrt(max(0.0, max_r * max_r - ((max_r * LEG_XY_CLAMP_RATIO) ** 2)))
        cur_dz = H.z - A_tgt.z
        if cur_dz > max_dz:
            drop_s = cur_dz - max_dz

    if A.z < A_tgt.z and d_xy < min_r:
        min_dz = math.sqrt(max(0.0, min_r * min_r - d_xy * d_xy))
        cur_dz = H.z - A_tgt.z
        if cur_dz < min_dz:
            lift_s = min_dz - cur_dz

    return A_tgt, pole, fwd_xy, L1, L2, max_r, drop_s, lift_s


def _solve_single_leg_ground_ik(arm, side: str, A_tgt, pole, fwd_xy, L1: float, L2: float, max_r: float) -> None:
    mw = arm.matrix_world
    H = (mw @ arm.pose.bones[f"DEF-thigh.{side}"].head).copy()
    to_a = A_tgt - H
    dist = to_a.length
    d_c = max(abs(L1 - L2) + LEG_SOLVE_MIN_REACH_MARGIN_M, min(max_r, dist))
    dir_ha = to_a.normalized() if dist > EPS_DIST else Vector((0.0, 0.0, -1.0))

    cos_a = max(-1.0, min(1.0, (L1 * L1 + d_c * d_c - L2 * L2) / (2.0 * L1 * d_c)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    p_perp = pole - dir_ha * pole.dot(dir_ha)
    if p_perp.length < EPS_NORM:
        p_perp = fwd_xy - dir_ha * fwd_xy.dot(dir_ha)
    p_perp.normalize()

    K_ik = H + dir_ha * (L1 * cos_a) + p_perp * (L1 * sin_a)
    A_ik = H + dir_ha * d_c
    thigh_dir = (K_ik - H).normalized()
    shin_dir = (A_ik - K_ik).normalized()

    # Rig-constant rest-pose +Z polarity (forward -Y => +1 toward knee pole, backward +Y => -1)
    # prevents 180-deg axial flips during partial slerp without snapping on >90-deg hip turnout.
    rest_t_z = arm.data.bones[f"DEF-thigh.{side}"].matrix_local.to_3x3().col[2]
    thigh_z_sign = -1.0 if float(rest_t_z.y) > 0.0 else 1.0
    z_t = p_perp - thigh_dir * p_perp.dot(thigh_dir)
    if z_t.length < EPS_NORM:
        z_t = fwd_xy - thigh_dir * fwd_xy.dot(thigh_dir)
    if z_t.length < EPS_NORM:
        z_t = Vector((0.0, -1.0, 0.0)) - thigh_dir * (-thigh_dir.y)
    z_t = z_t.normalized() * thigh_z_sign
    x_t = thigh_dir.cross(z_t).normalized()
    z_t = x_t.cross(thigh_dir).normalized()
    R_thigh = Matrix((x_t, thigh_dir, z_t)).transposed()

    rest_s_z = arm.data.bones[f"DEF-shin.{side}"].matrix_local.to_3x3().col[2]
    shin_z_sign = -1.0 if float(rest_s_z.y) > 0.0 else 1.0
    z_s = x_t.cross(shin_dir)
    z_s = z_s.normalized() if z_s.length > EPS_NORM else z_t
    if z_s.dot(p_perp) * shin_z_sign < 0.0:
        z_s = -z_s
    x_s = shin_dir.cross(z_s).normalized()
    z_s = x_s.cross(shin_dir).normalized()
    R_shin = Matrix((x_s, shin_dir, z_s)).transposed()

    set_pose_bone_world_rot(arm, arm.pose.bones[f"CTRL-thigh.{side}"], R_thigh)
    set_pose_bone_world_rot(arm, arm.pose.bones[f"CTRL-shin.{side}"], R_shin)
    pb_toe = arm.pose.bones[f"CTRL-toe.{side}"]
    pb_toe.rotation_mode = "XYZ"
    pb_toe.rotation_euler = (0.0, 0.0, 0.0)
    rest_b = arm.data.bones[f"DEF-foot.{side}"]
    rd = rest_b.tail_local - rest_b.head_local
    rest_pitch = math.atan2(rd.z, math.hypot(rd.x, rd.y))
    y_des = (fwd_xy * math.cos(rest_pitch) + Vector((0.0, 0.0, math.sin(rest_pitch)))).normalized()
    rest_foot_z_w = (mw.to_3x3() @ rest_b.matrix_local.to_3x3()).col[2]
    rest_foot_z_sign = -1.0 if float(rest_foot_z_w.z) < 0.0 else 1.0
    z_des = Vector((0.0, 0.0, rest_foot_z_sign))
    x_des = y_des.cross(z_des).normalized()
    z_des = x_des.cross(y_des).normalized()
    set_pose_bone_world_rot(arm, arm.pose.bones[f"CTRL-foot.{side}"], Matrix((x_des, y_des, z_des)).transposed())


def _write_pose_bone_local_quat(pb, quat: Quaternion, orig_mode: str) -> None:
    if orig_mode == "QUATERNION":
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = quat
    elif orig_mode == "AXIS_ANGLE":
        axis, angle = quat.to_axis_angle()
        pb.rotation_mode = "AXIS_ANGLE"
        pb.rotation_axis_angle = (angle, axis.x, axis.y, axis.z)
    else:
        pb.rotation_mode = orig_mode
        pb.rotation_euler = quat.to_euler(orig_mode)


def ground_both_feet_2bone_ik(arm, sole_offsets, floor_z=cs.DEFAULT_FLOOR_Z_M):
    mw = arm.matrix_world
    bpy.context.view_layer.update()

    leg_info = {}
    max_drop = 0.0
    for side in ("L", "R"):
        A_tgt, pole, fwd_xy, L1, L2, max_r, drop_s, _ = _measure_leg_ground_target(arm, side, sole_offsets, floor_z)
        max_drop = max(max_drop, drop_s)
        leg_info[side] = (A_tgt, pole, fwd_xy, L1, L2, max_r)

    if max_drop > EPS_NORM:
        pb_h = arm.pose.bones["CTRL-hips"]
        cur_hp = (mw @ pb_h.head).copy()
        cur_hR = (mw @ pb_h.matrix).to_3x3()
        set_pose_bone_world_transform(arm, pb_h, cur_hp - Vector((0.0, 0.0, max_drop)), cur_hR)
        bpy.context.view_layer.update()

    for side in ("L", "R"):
        A_tgt, pole, fwd_xy, L1, L2, max_r = leg_info[side]
        _solve_single_leg_ground_ik(arm, side, A_tgt, pole, fwd_xy, L1, L2, max_r)
    bpy.context.view_layer.update()
    return max_drop


def configure_scene_fps(scene, fps_out: float) -> float:
    """Configure Blender scene.render.fps and fps_base=1.0 using validated integer output FPS."""
    rate = cs.validate_output_fps(fps_out, "fps_out")
    scene.render.fps = int(rate)
    scene.render.fps_base = 1.0
    if scene.render.fps != rate or scene.render.fps_base != 1.0:
        raise ValueError(f"Blender stored fps={scene.render.fps}, fps_base={scene.render.fps_base} for fps_out={rate}.")
    return float(scene.render.fps)


def ground_feet_weighted_2bone_ik(
    arm,
    sole_offsets,
    w_left: float,
    w_right: float,
    floor_z: float = cs.DEFAULT_FLOOR_Z_M,
) -> float:
    """C1-blended per-foot 2-bone grounding driven by `[w_left, w_right]` in `[0.0, 1.0]`.

    - `w_side == 0.0`: preserves that leg's airborne/swing pose unless a stance-driven hip drop
      would push it below `min(sole_before, floor_z)`, in which case the swing knee bends cleanly
      to prevent induced floor penetration.
    - `w_side == 1.0`: plants that foot flat on `floor_z` (lifting penetrating feet and dropping hovering feet).
    - `0 < w_side < 1`: solves grounded IK at reachable full-shift hip height, then slerps that leg's
      CTRL rotations smoothly (rotation-mode agnostic) between pre-grounding and grounded poses.
    Returns signed hip drop (`> 0` downward, `< 0` upward lift).
    """
    w_map = {
        "L": max(0.0, min(1.0, float(w_left))),
        "R": max(0.0, min(1.0, float(w_right))),
    }
    if w_map["L"] <= EPS_NORM and w_map["R"] <= EPS_NORM:
        return 0.0

    mw = arm.matrix_world
    bpy.context.view_layer.update()

    pb_h = arm.pose.bones["CTRL-hips"]
    air_hp = (mw @ pb_h.head).copy()
    air_hR = (mw @ pb_h.matrix).to_3x3()

    sole_before: dict[str, float] = {}
    air_quats: dict[str, Quaternion] = {}
    orig_modes: dict[str, str] = {}
    leg_info: dict[str, tuple] = {}
    drop_weighted = 0.0
    lift_weighted = 0.0

    for side in ("L", "R"):
        sole_before[side] = (mw @ arm.pose.bones[f"DEF-foot.{side}"].head).z - sole_offsets[side]
        for p in ("thigh", "shin", "foot", "toe"):
            bn = f"CTRL-{p}.{side}"
            pb = arm.pose.bones[bn]
            orig_modes[bn] = pb.rotation_mode
            air_quats[bn] = pb.matrix_basis.to_quaternion()
        w_s = w_map[side]
        if w_s <= EPS_NORM:
            continue
        A_tgt, pole, fwd_xy, L1, L2, max_r, drop_s, lift_s = _measure_leg_ground_target(arm, side, sole_offsets, floor_z)
        drop_weighted = max(drop_weighted, drop_s * w_s)
        lift_weighted = max(lift_weighted, lift_s * w_s)
        leg_info[side] = (A_tgt, pole, fwd_xy, L1, L2, max_r)

    # Anti-singularity hip lift takes precedence over hip drop so a hovering leg cannot crush a planted leg
    dz_hip = lift_weighted if lift_weighted > EPS_NORM else -drop_weighted

    # Move hips to the final shared height BEFORE solving leg IK so fully planted feet never drift
    # when the opposite foot transitions across tiny non-zero weights (C1 support-foot continuity).
    if abs(dz_hip) > EPS_NORM:
        set_pose_bone_world_transform(arm, pb_h, air_hp + Vector((0.0, 0.0, dz_hip)), air_hR)
        bpy.context.view_layer.update()

    for side in ("L", "R"):
        w_s = w_map[side]
        if w_s <= EPS_NORM:
            continue
        A_tgt, pole, fwd_xy, L1, L2, max_r = leg_info[side]
        _solve_single_leg_ground_ik(arm, side, A_tgt, pole, fwd_xy, L1, L2, max_r)
        if w_s < GROUND_FULL_WEIGHT_EPS:
            for p in ("thigh", "shin", "foot", "toe"):
                bn = f"CTRL-{p}.{side}"
                pb = arm.pose.bones[bn]
                q_gnd = pb.matrix_basis.to_quaternion()
                _write_pose_bone_local_quat(pb, air_quats[bn].slerp(q_gnd, w_s), orig_modes[bn])
        else:
            for p in ("thigh", "shin", "foot", "toe"):
                bn = f"CTRL-{p}.{side}"
                pb = arm.pose.bones[bn]
                if orig_modes[bn] != "XYZ":
                    _write_pose_bone_local_quat(pb, pb.matrix_basis.to_quaternion(), orig_modes[bn])

    bpy.context.view_layer.update()

    # Prevent stance-driven hip drop from pushing an ungrounded/low-weight swing foot below floor
    if dz_hip < -EPS_NORM:
        clamped_any = False
        for side in ("L", "R"):
            if w_map[side] >= GROUND_FULL_WEIGHT_EPS:
                continue
            safe_sole_z = min(sole_before[side], floor_z)
            sole_now = (mw @ arm.pose.bones[f"DEF-foot.{side}"].head).z - sole_offsets[side]
            if sole_now < safe_sole_z - EPS_NORM:
                A_tgt_s, pole_s, fwd_s, L1_s, L2_s, max_r_s, _, _ = _measure_leg_ground_target(
                    arm, side, sole_offsets, safe_sole_z
                )
                _solve_single_leg_ground_ik(arm, side, A_tgt_s, pole_s, fwd_s, L1_s, L2_s, max_r_s)
                for p in ("thigh", "shin", "foot", "toe"):
                    bn = f"CTRL-{p}.{side}"
                    pb = arm.pose.bones[bn]
                    if orig_modes[bn] != "XYZ":
                        _write_pose_bone_local_quat(pb, pb.matrix_basis.to_quaternion(), orig_modes[bn])
                clamped_any = True
        if clamped_any:
            bpy.context.view_layer.update()

    return -dz_hip


def keyframe_ctrl_bones(arm, ctrl_names, frame, prev_eul):
    for bn in ctrl_names:
        pb = arm.pose.bones.get(bn)
        if pb is None:
            continue
        pb.rotation_mode = 'XYZ'
        if bn in prev_eul:
            pb.rotation_euler.make_compatible(prev_eul[bn])
        prev_eul[bn] = pb.rotation_euler.copy()
        pb.keyframe_insert(data_path="location", frame=frame)
        pb.keyframe_insert(data_path="rotation_euler", frame=frame)


def push_all_actions_to_nla(arm, action_order):
    if not arm.animation_data:
        arm.animation_data_create()
    arm.animation_data.action = None
    for trk in list(arm.animation_data.nla_tracks):
        arm.animation_data.nla_tracks.remove(trk)
    for aname in action_order:
        act = bpy.data.actions.get(aname)
        if act is None:
            continue
        trk = arm.animation_data.nla_tracks.new()
        trk.name = aname
        f0 = int(round(act.frame_range[0]))
        st = trk.strips.new(aname, f0, act)
        st.name = aname
        trk.mute = True
    arm.animation_data.use_nla = True
    print(f"[NLA] Pushed {len(arm.animation_data.nla_tracks)} actions to NLA tracks!", flush=True)


def _normalize_glb_path(raw_path: str) -> str:
    """Validate and normalize an explicit `.glb` file path (rejecting empty or directory paths)."""
    cleaned = raw_path.strip() if isinstance(raw_path, str) else ""
    if not cleaned:
        raise ValueError("GLB output path must be a non-empty string.")
    if cleaned.endswith((os.sep, "/", "\\")) or (os.altsep and cleaned.endswith(os.altsep)):
        raise ValueError(f"GLB output path must be a file path, not a directory: {raw_path!r}")
    abs_path = os.path.abspath(cleaned)
    if os.path.isdir(abs_path):
        raise ValueError(f"GLB output path points to an existing directory: {abs_path!r}")
    if not abs_path.lower().endswith(".glb"):
        abs_path = f"{abs_path}.glb"
    return abs_path


def _resolve_export_filename(export_names, key: str, default: str) -> str:
    """Validate an optional single-segment `.glb` filename inside `profile.export_names`."""
    if export_names is None:
        return default
    if not isinstance(export_names, Mapping):
        raise ValueError(f"profile.export_names must be a dict, got {type(export_names).__name__}")
    raw = export_names.get(key)
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise ValueError(f"profile.export_names[{key!r}] must be a string, got {type(raw).__name__}")
    if not raw.strip():
        return default
    name = cs.validate_single_segment_filename(raw, f"profile.export_names[{key!r}]")
    if not name.lower().endswith(".glb"):
        name = f"{name}.glb"
    return name


def export_anims_only_glb(arm, anims_glb: str) -> str:
    """Export animation-only glTF 2.0 `.glb` (0 meshes, pure `DEF-*` 60fps NLA clips).

    Recommended SSOT export mode when character geometry/materials are owned upstream by BYORig
    and imported downstream in Godot 4 as an `AnimationLibrary` (`.res`), allowing rapid motion
    iteration without touching or reimporting the character model.
    """
    out_path = _normalize_glb_path(anims_glb)
    if arm.animation_data is None or not getattr(arm.animation_data, "nla_tracks", None):
        raise ValueError(
            f"Armature {arm.name!r} has no animation_data/NLA tracks to export; call push_all_actions_to_nla() first."
        )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    arm.hide_viewport = False
    arm.hide_render = False
    arm.animation_data.action = None
    arm.animation_data.use_nla = True
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(
        filepath=out_path, export_format='GLB', use_selection=True, export_yup=True,
        export_apply=False, export_skins=True, export_def_bones=True, export_animations=True,
        export_animation_mode='NLA_TRACKS', export_bake_animation=True, export_force_sampling=True,
        export_frame_step=1, export_reset_pose_bones=True, export_optimize_animation_size=False,
        export_optimize_animation_keep_anim_armature=True,
    )
    print(f"[EXPORT] Anims: {out_path} ({os.path.getsize(out_path) / BYTES_PER_MB:.2f} MB)", flush=True)
    return out_path


def export_decoupled_gltf_files(arm, out_dir: str, profile: cs.RigProfile | None = None):
    """Export decoupled game-engine glTF 2.0 files (`character_model.glb` + `character_anims.glb`).

    Supports optional single-segment filename overrides via
    `profile.export_names = {"model": ..., "anims": ...}` (defaults:
    `character_model.glb` and `character_anims.glb`).
    """
    abs_out_dir = os.path.abspath(out_dir)
    os.makedirs(abs_out_dir, exist_ok=True)
    if profile is None:
        prof = cs.RigProfile()
    elif isinstance(profile, cs.RigProfile):
        prof = profile
    else:
        raise TypeError(f"profile must be a RigProfile or None, got {type(profile).__name__}.")
    export_names = prof.export_names
    model_name = _resolve_export_filename(export_names, "model", "character_model.glb")
    anims_name = _resolve_export_filename(export_names, "anims", "character_anims.glb")
    model_glb = _normalize_glb_path(os.path.join(abs_out_dir, model_name))
    anims_glb = _normalize_glb_path(os.path.join(abs_out_dir, anims_name))
    prefix = prof.character_mesh_prefix
    weapon_name = prof.weapon_mesh_name

    reset_all_ctrl_bones(arm)
    if arm.animation_data is not None:
        arm.animation_data.action = None
        arm.animation_data.use_nla = False
    bpy.context.view_layer.update()

    char_meshes = [
        o for o in bpy.data.objects
        if o.type == "MESH"
        and o.name != weapon_name
        and (not prefix or o.name.startswith(prefix))
    ]
    bpy.ops.object.select_all(action='DESELECT')
    arm.select_set(True)
    for m in char_meshes:
        m.hide_viewport = False
        m.hide_render = False
        m.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(
        filepath=model_glb, export_format='GLB', use_selection=True, export_yup=True,
        export_apply=False, export_texcoords=True, export_normals=True, export_tangents=True,
        export_materials='EXPORT', export_skins=True, export_all_influences=False,
        export_def_bones=True, export_animations=False,
    )
    print(f"[EXPORT] Model: {model_glb} ({os.path.getsize(model_glb) / BYTES_PER_MB:.2f} MB)", flush=True)

    anims_out = export_anims_only_glb(arm, anims_glb)
    return model_glb, anims_out
