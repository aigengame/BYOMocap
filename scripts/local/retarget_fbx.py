#!/usr/bin/env python3
"""BYOMocap — Generic FBX / Mixamo Humanoid Retargeter (`retarget_fbx.py`).

Completes the dual-source motion closed loop alongside `retarget_coupled_ik.py`:
  - AI Video / Monocular Mocap -> custom hero skills (`retarget_coupled_ik.py`)
  - Mixamo / Commercial Optical-Mocap FBX -> base locomotion & routine actions (`retarget_fbx.py`)

Both paths share the exact same `RigProfile`, `StrategyRegistry` (`--plugin`), `ik_core.py`
analytical 2-bone arm/leg/weapon IK solvers, Pure-LBS `0°` elbow-twist contract, and SSOT
`--anims-out` (0-mesh, pure `DEF-*` 60fps glTF 2.0) export contract — with zero runtime
dependency on Auto-Rig Pro (ARP) or any external GUI add-on.

Capabilities:
  1. Declarative source skeleton profiles (`configs/source_profiles/*.json`) supporting
     prefixed (`mixamorig:`, `mixamorig1:`) and unprefixed FBX bone names + auto facing alignment.
  2. Full 30-bone finger retargeting (`--finger-mode retarget`) OR configurable hand grip
     presets (`--finger-mode preset` using `ik_core.HAND_PRESETS`).
  3. Root Motion extraction (`--root-motion in-place | root-xy | root-xyz | hips`), driving
     `CTRL-root` -> `DEF-root` cleanly while keeping `DEF-hips` locally centered.
  4. Selective per-foot 2-bone leg IK grounding & stance-foot XY plant lock
     (`--foot-ik none | ground | plant-lock`) to eliminate foot skating across leg proportions.
  5. Four arm retargeting modes (`--arm-mode fk | ik-hand | weapon-carry | weapon-2hand`):
     - `fk`: Pure FK with 0° forearm twist & declarative clavicle control (`--clavicle-mode rig_auto | ik_elevate | source_2dof`).
     - `ik-hand`: Proportional torso-relative 2-bone arm IK + chest clearance for unarmed actions.
     - `weapon-carry`: Single-hand weapon carry driving `CTRL-weapon` with thigh clearance & wrist clamp.
     - `weapon-2hand`: Two-handed weapon-first coupled IK reusing `ik_core.place_weapon_and_solve_hands()`.

Pure-Python helpers (profile resolution, facing yaw, resampling grid, root-motion split,
stance-foot plant lock, finger local-frame delta math, CLI validation) are importable
without `bpy` for headless CI unit tests.

Usage (single FBX):
    blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \\
        --blend-in hero_rigged.blend \\
        --rig-profile configs/rig_profiles/biped_byorig.json \\
        --fbx walk.fbx --action-name walk_fwd \\
        --arm-mode fk --finger-mode retarget --root-motion root-xy --foot-ik plant-lock \\
        --anims-out outputs/anim_locomotion.glb

Usage (batch JSON recipe):
    blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \\
        --blend-in hero_rigged.blend \\
        --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \\
        --config configs/examples/fbx_locomotion_combat.example.json \\
        --strict-gate4 \\
        --anims-out outputs/anim_pack.glb
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import contract_schemas as cs  # noqa: E402
import motion_contract as mc  # noqa: E402
import retarget_strategies as strat  # noqa: E402

DEFAULT_SOURCE_PROFILE_PATH = REPO_ROOT / "configs" / "source_profiles" / "mixamo_humanoid.json"

# ---------------------------------------------------------------------------
# FBX Retargeting Geometry, IK, Grounding & Carry Constants (Category 3)
# ---------------------------------------------------------------------------

MIN_BLENDER_VERSION: tuple[int, int, int] = (5, 2, 0)
EPS_AXIS = 1e-8
EPS_QUAT = 1e-6
EPS_DIST = 1e-5
EPS_NORM = 1e-4
CARRY_SHIFT_TRIGGER_M = 1e-3
SENTINEL_SOLE_CM = 999.0
VALID_SOLE_SENTINEL_CM = 900.0
SENTINEL_COST = 1e9
METERS_TO_CM = 100.0

HALF_TURN_DEG = 180.0
FULL_TURN_DEG = 360.0
CARDINAL_SNAP_DEG = 90.0
SMOOTHSTEP_COEFF = 3.0
GAUSSIAN_TRUNCATE_SIGMA = 3.0

HEAD_NECK_YAW_SHARE = 0.35
HEAD_SKULL_YAW_SHARE = 0.65

FALLBACK_SOLE_OFFSET_M = 0.08
FALLBACK_CHEST_ABOVE_HIPS_M = 0.09
MIN_SOURCE_LEG_SPAN_M = 0.25
MIN_SOURCE_ARM_LEN_M = 0.20
SOLE_Z_GROUND_PERCENTILE = 10
SAMPLE_BONE_PREVIEW_COUNT = 12

LEG_IK_MAX_REACH_RATIO = 0.985
LEG_IK_MIN_REACH_MARGIN_M = 0.04
LEG_POLE_MIN_LEN_M = 0.03
FOOT_FLATTEN_TOE_ZERO_THRESH = 0.8
FOOT_FALLBACK_FLATTEN_WEIGHT = 0.85

ARM_IK_MAX_REACH_RATIO = 0.985
ARM_IK_MIN_REACH_MARGIN_M = 0.055
ARM_TORSO_CLEARANCE_Z_MIN_M = 0.72
ARM_TORSO_CLEARANCE_Z_MAX_M = 1.48
ARM_WRIST_TORSO_MIN_R_M = 0.22
ARM_FALLBACK_POLE_Y = 0.4
ARM_FALLBACK_POLE_Z = -0.6

PARAM_ARC_SPINE1_SHARE = 0.30
PARAM_ARC_SPINE2_SHARE = 0.35
PARAM_ARC_SPINE3_SHARE = 0.35

GRIP_VOTE_SAMPLE_COUNT = 7
GRIP_VOTE_POLE_Y = 0.3
GRIP_VOTE_POLE_Z = -0.7
GRIP_VOTE_ELBOW_OFFSET_M = 0.15
GRIP_VOTE_UP_REF_Z_THRESH = 0.9
GRIP_VOTE_PALM_SAMPLES = 16
GRIP_VOTE_WRIST_BEND_WEIGHT = 5.0
GRIP_VOTE_TWIST_LINEAR_WEIGHT = 0.15
GRIP_VOTE_TWIST_EXCESS_WEIGHT = 6.0

PELVIS_HEADING_MIN_FRAMES = 5
PELVIS_HEADING_SMOOTH_SIGMA = 4.0

CARRY_POLE_SIDE_WEIGHT = 0.14
CARRY_POLE_BACK_WEIGHT = 0.96
CARRY_POLE_DOWN_WEIGHT = 0.24
CARRY_IK_SWIVEL_ROLL_LOCK_DEG = 70
CARRY_IK_SWIVEL_FREE_DEG = 26
CARRY_IK_PALM_WEIGHT_ROLL_LOCK = 40.0
CARRY_IK_PALM_WEIGHT_FREE = 16.0
CARRY_IK_TW_FREE_DEG = 110.0
CARRY_WRIST_GUARD_MAX_STEP_M = 0.06
CARRY_WRIST_GUARD_CAND_OFFSETS_M: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.04, 0.0),
    (-0.04, 0.0),
    (0.08, 0.0),
    (-0.08, 0.0),
    (0.12, 0.0),
    (-0.12, 0.0),
    (0.16, 0.0),
    (0.20, 0.0),
    (0.26, 0.0),
    (0.0, 0.06),
    (0.0, 0.12),
    (0.0, -0.06),
    (0.0, -0.12),
    (0.0, -0.18),
    (0.08, -0.08),
    (0.16, -0.08),
    (0.08, -0.16),
    (0.16, -0.16),
    (-0.06, -0.10),
    (-0.10, -0.16),
    (0.08, 0.08),
    (-0.08, 0.08),
)

TWO_HAND_FALLBACK_POLE_X = 0.6
TWO_HAND_FALLBACK_POLE_Y = 0.3
TWO_HAND_FALLBACK_POLE_Z = -0.7
TWO_HAND_MAX_SWIVEL_DEG = 56

VALID_ARM_MODES = strat.VALID_ARM_MODES
VALID_FINGER_MODES = strat.VALID_FINGER_MODES
VALID_ROOT_MOTION_MODES = strat.VALID_ROOT_MOTION_MODES
VALID_FOOT_IK_MODES = strat.VALID_FOOT_IK_MODES
VALID_WEAPON_STRATEGIES = strat.BUILTIN_WEAPON_STRATEGIES
VALID_HAND_PRESETS = strat.VALID_HAND_PRESETS
VALID_CLAVICLE_MODES = strat.VALID_CLAVICLE_MODES

CANONICAL_BODY_KEYS: tuple[str, ...] = mc.CANONICAL_JOINT_NAMES

CANONICAL_FINGER_KEYS: tuple[str, ...] = tuple(
    f"{fname}.{seg:02d}.{side}"
    for side in ("L", "R")
    for fname in ("thumb", "index", "middle", "ring", "pinky")
    for seg in (1, 2, 3)
)

REQUIRED_BODY_KEYS: tuple[str, ...] = (
    "hips",
    "spine.001",
    "thigh.L",
    "shin.L",
    "foot.L",
    "thigh.R",
    "shin.R",
    "foot.R",
    "upper_arm.L",
    "forearm.L",
    "hand.L",
    "upper_arm.R",
    "forearm.R",
    "hand.R",
)


# ---------------------------------------------------------------------------
# Pure-Python Helpers (importable without bpy for headless CI unit tests)
# ---------------------------------------------------------------------------


def load_source_profile(path: str | Path | None = None) -> cs.SourceProfile:
    """Load and validate a declarative FBX source skeleton profile JSON into a frozen `SourceProfile`."""
    p = Path(path) if path else DEFAULT_SOURCE_PROFILE_PATH
    if not p.is_absolute() and not p.exists():
        alt = REPO_ROOT / p
        if alt.exists():
            p = alt
    return cs.SourceProfile.from_json_file(p)


def resolve_source_bone_name(
    available_bones: Iterable[str],
    candidates: Sequence[str] | str,
    optional_prefixes: Sequence[str] = ("",),
    prefix_regex: str = "",
) -> str | None:
    """Resolve a canonical source bone against an armature's bone list.

    Checks exact `prefix + candidate` combinations first, then regex-stripped names
    (e.g., `mixamorig12:LeftArm`), then case-insensitive suffix matches.
    """
    cand_list = [candidates] if isinstance(candidates, str) else list(candidates)
    avail = list(available_bones)
    avail_set = set(avail)
    prefixes = list(optional_prefixes) if optional_prefixes else [""]
    if "" not in prefixes:
        prefixes.append("")

    # 1. Exact prefix + candidate match
    for cand in cand_list:
        for pref in prefixes:
            full = f"{pref}{cand}"
            if full in avail_set:
                return full

    # 2. Regex prefix strip match (handles arbitrary numbered Mixamo prefixes like mixamorig12:)
    if prefix_regex:
        pat = re.compile(prefix_regex, flags=re.IGNORECASE)
        stripped = {pat.sub("", bn): bn for bn in avail}
        stripped_low = {k.lower(): v for k, v in stripped.items()}
        for cand in cand_list:
            if cand in stripped:
                return stripped[cand]
            if cand.lower() in stripped_low:
                return stripped_low[cand.lower()]

    # 3. Case-insensitive exact match on bare candidate or colon-suffix
    low_map = {bn.lower(): bn for bn in avail}
    colon_map = {bn.split(":")[-1].lower(): bn for bn in avail}
    for cand in cand_list:
        cl = cand.lower()
        if cl in low_map:
            return low_map[cl]
        if cl in colon_map:
            return colon_map[cl]
    return None


def resolve_source_bones(
    available_bones: Iterable[str],
    source_profile: cs.SourceProfile | Mapping[str, Any],
    include_fingers: bool = True,
) -> dict:
    """Resolve all body, finger, facing, and leg-reference bones for a source armature."""
    sp = cs.coerce_source_profile(source_profile)
    avail = list(available_bones)
    prefixes = sp.optional_prefixes
    pref_re = sp.prefix_regex

    body_resolved: dict[str, str] = {}
    for canon_key in CANONICAL_BODY_KEYS:
        cands = sp.body_map.get(canon_key)
        if not cands:
            continue
        hit = resolve_source_bone_name(avail, cands, prefixes, pref_re)
        if hit:
            body_resolved[canon_key] = hit

    finger_resolved: dict[str, str] = {}
    if include_fingers:
        for fkey in CANONICAL_FINGER_KEYS:
            cands = sp.finger_map.get(fkey)
            if not cands:
                continue
            hit = resolve_source_bone_name(avail, cands, prefixes, pref_re)
            if hit:
                finger_resolved[fkey] = hit

    facing_resolved = {
        k: resolve_source_bone_name(avail, v, prefixes, pref_re)
        for k, v in sp.facing_bones.items()
    }
    leg_resolved = {
        k: resolve_source_bone_name(avail, v, prefixes, pref_re)
        for k, v in sp.leg_reference_bones.items()
    }
    missing_req = [k for k in REQUIRED_BODY_KEYS if k not in body_resolved]
    return {
        "body": body_resolved,
        "fingers": finger_resolved,
        "facing": facing_resolved,
        "leg_ref": leg_resolved,
        "missing_required": missing_req,
    }


def resolve_target_ctrl_bone(
    canon_key: str,
    rig_profile: cs.RigProfile | Mapping[str, Any],
    available_target_bones: Iterable[str],
) -> str | None:
    """Resolve a canonical body/finger/root key to a target rig control bone name."""
    prof = strat.validate_rig_profile_contract(rig_profile)
    avail_set = set(available_target_bones)

    if canon_key == "root":
        rc = prof.root_ctrl.strip()
        if rc and rc in avail_set:
            return rc
        if "CTRL-root" in avail_set:
            return "CTRL-root"
        return None

    if prof.ctrl_bones and canon_key in prof.ctrl_bones:
        cand_ctrl = prof.ctrl_bones[canon_key]
        if cand_ctrl in avail_set:
            return cand_ctrl

    if prof.finger_bones and canon_key in prof.finger_bones:
        cand_finger = prof.finger_bones[canon_key]
        if cand_finger in avail_set:
            return cand_finger

    prefixes = prof.ctrl_prefixes or {}
    is_finger = canon_key in CANONICAL_FINGER_KEYS
    raw_pref = prefixes.get("finger_ctrl") if is_finger else prefixes.get("body_ctrl")
    pref = raw_pref if isinstance(raw_pref, str) else cs.DEFAULT_BODY_CTRL_PREFIX
    cand = f"{pref}{canon_key}"
    if cand in avail_set:
        return cand
    fallback = f"{cs.DEFAULT_BODY_CTRL_PREFIX}{canon_key}"
    if fallback in avail_set:
        return fallback
    return None


def compute_facing_yaw_deg(
    foot_to_toe_xy: tuple[float, float],
    target_forward_xy: tuple[float, float] = (0.0, -1.0),
    snap_cardinal: bool = True,
) -> float:
    """Compute Z-axis rotation (degrees) aligning source foot->toe facing to target forward (-Y)."""
    fx, fy = float(foot_to_toe_xy[0]), float(foot_to_toe_xy[1])
    tx, ty = float(target_forward_xy[0]), float(target_forward_xy[1])
    if math.hypot(fx, fy) < EPS_QUAT or math.hypot(tx, ty) < EPS_QUAT:
        return 0.0
    src_ang = math.atan2(fy, fx)
    tgt_ang = math.atan2(ty, tx)
    raw_deg = (math.degrees(tgt_ang - src_ang) + HALF_TURN_DEG) % FULL_TURN_DEG - HALF_TURN_DEG
    if snap_cardinal:
        snapped = round(raw_deg / CARDINAL_SNAP_DEG) * CARDINAL_SNAP_DEG
        if snapped == -HALF_TURN_DEG:
            snapped = HALF_TURN_DEG
        return float(snapped)
    return float(raw_deg)


def build_fbx_sample_times(
    src_f0: float,
    src_f1: float,
    src_fps: float,
    fps_out: float,
    target_frames: int | None = None,
    timing_knots: list[list[float]] | list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Build continuous source frame timestamps mapping `[src_f0, src_f1]` at `src_fps` to `fps_out`."""
    if src_fps <= 0.0 or fps_out <= 0.0:
        raise ValueError(f"FPS values must be positive: src_fps={src_fps}, fps_out={fps_out}")
    span = max(0.0, float(src_f1) - float(src_f0))
    if target_frames is not None:
        n_out = max(2, int(target_frames))
    elif span <= EPS_QUAT:
        n_out = 2
    else:
        duration_sec = span / float(src_fps)
        n_out = max(2, int(round(duration_sec * float(fps_out))) + 1)
    src_u = strat.build_normalized_timing_grid(n_out, timing_knots)
    return float(src_f0) + src_u * span


def compute_root_motion_split(
    hips_disp_xyz: np.ndarray,
    mode: str,
    xy_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose scaled world-space hips displacement `(T, 3)` into `(root_disp, hips_local_disp)`.

    Invariant:
      - `in-place`: `root_disp == 0`, `hips_local_disp[:, :2] == 0`, vertical Z preserved.
      - `root-xy`:  `root_disp` carries XY travel (starting at 0 on frame 0), `hips_local_disp[:, :2] == 0`.
      - `root-xyz`: `root_disp` carries full XYZ delta from frame 0, `hips_local_disp` stays constant at frame-0 Z.
      - `hips`:     `root_disp == 0`, `hips_local_disp` carries full XY*xy_scale + Z travel.
    """
    if mode not in VALID_ROOT_MOTION_MODES:
        raise ValueError(f"Unsupported root_motion={mode!r}; expected one of {VALID_ROOT_MOTION_MODES}")
    arr = np.asarray(hips_disp_xyz, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        raise ValueError(f"hips_disp_xyz must have shape (T, 3) with T >= 1, got {arr.shape}")

    T = len(arr)
    rel = arr - arr[0:1]
    root_disp = np.zeros((T, 3), dtype=np.float64)
    hips_local = np.zeros((T, 3), dtype=np.float64)

    if mode == "in-place":
        hips_local[:, 2] = arr[:, 2]
    elif mode == "root-xy":
        root_disp[:, 0] = rel[:, 0] * float(xy_scale)
        root_disp[:, 1] = rel[:, 1] * float(xy_scale)
        hips_local[:, 2] = arr[:, 2]
    elif mode == "root-xyz":
        root_disp[:, 0] = rel[:, 0] * float(xy_scale)
        root_disp[:, 1] = rel[:, 1] * float(xy_scale)
        # Keep DEF-root Z >= 0 so grounded crouches/rolls never sink engine root capsules below floor,
        # while airborne jumps lift DEF-root cleanly above Z=0 and hips absorb negative crouch Z locally.
        root_disp[:, 2] = np.maximum(0.0, rel[:, 2])
        hips_local[:, 2] = arr[:, 2] - root_disp[:, 2]
    elif mode == "hips":
        hips_local[:, 0] = rel[:, 0] * float(xy_scale)
        hips_local[:, 1] = rel[:, 1] * float(xy_scale)
        hips_local[:, 2] = arr[:, 2]
    return root_disp, hips_local


def compute_foot_plant_xy_targets(
    ankle_xyz: np.ndarray,
    sole_z: np.ndarray,
    fps: float,
    height_thresh_m: float = cs.DEFAULT_PLANT_HEIGHT_THRESH_M,
    speed_thresh_mps: float = cs.DEFAULT_PLANT_SPEED_THRESH_MPS,
    min_plant_frames: int = cs.DEFAULT_PLANT_MIN_FRAMES,
    blend_frames: int = cs.DEFAULT_PLANT_BLEND_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect stance-foot contact spans and return smooth XY lock targets + weights in `[0, 1]`.

    Eliminates foot skating during stance while leaving swing phases untouched and
    ramping smoothly across heel-strike / toe-off boundaries.
    """
    pos = np.asarray(ankle_xyz, dtype=np.float64)
    sz = np.asarray(sole_z, dtype=np.float64)
    T = len(pos)
    if T == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    if T == 1:
        planted = 1.0 if sz[0] <= height_thresh_m else 0.0
        return pos[:, :2].copy(), np.array([planted], dtype=np.float64)

    dt = 1.0 / max(float(fps), 1.0)
    vel_xy = np.zeros(T, dtype=np.float64)
    diffs = np.linalg.norm(pos[1:, :2] - pos[:-1, :2], axis=1) / dt
    vel_xy[0] = diffs[0]
    vel_xy[-1] = diffs[-1]
    if T > 2:
        vel_xy[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])

    raw_contact = (sz <= float(height_thresh_m)) & (vel_xy <= float(speed_thresh_mps))

    # Extract contiguous contact spans >= min_plant_frames
    spans: list[tuple[int, int]] = []
    i = 0
    while i < T:
        if raw_contact[i]:
            j = i
            while j + 1 < T and raw_contact[j + 1]:
                j += 1
            if (j - i + 1) >= max(1, int(min_plant_frames)):
                spans.append((i, j))
            i = j + 1
        else:
            i += 1

    target_xy = pos[:, :2].copy()
    weights = np.zeros(T, dtype=np.float64)
    bf = max(0, int(blend_frames))

    for s, e in spans:
        anchor_xy = np.median(pos[s : e + 1, :2], axis=0)
        for t in range(s, e + 1):
            target_xy[t] = anchor_xy
            weights[t] = 1.0
        # Smooth C1 ramp-in before stance start
        for k in range(1, bf + 1):
            t_in = s - k
            if t_in < 0 or weights[t_in] >= 1.0:
                break
            u = 1.0 - (k / (bf + 1.0))
            w = u * u * (SMOOTHSTEP_COEFF - 2.0 * u)
            if w > weights[t_in]:
                weights[t_in] = w
                target_xy[t_in] = pos[t_in, :2] * (1.0 - w) + anchor_xy * w
        # Smooth C1 ramp-out after stance end
        for k in range(1, bf + 1):
            t_out = e + k
            if t_out >= T or weights[t_out] >= 1.0:
                break
            u = 1.0 - (k / (bf + 1.0))
            w = u * u * (SMOOTHSTEP_COEFF - 2.0 * u)
            if w > weights[t_out]:
                weights[t_out] = w
                target_xy[t_out] = pos[t_out, :2] * (1.0 - w) + anchor_xy * w

    return target_xy, weights


def compute_parent_relative_local_rot(
    R_src_parent_rest: np.ndarray,
    R_src_bone_rest: np.ndarray,
    R_src_parent_pose: np.ndarray,
    R_src_bone_pose: np.ndarray,
    R_dst_parent_rest: np.ndarray,
    R_dst_bone_rest: np.ndarray,
    R_hand_align: np.ndarray | None = None,
) -> np.ndarray:
    """Map a source child bone's parent-relative delta rotation into the target child bone's local frame.

    Invariant to T-pose vs A-pose rest differences and differing bone rolls between source
    (e.g. Mixamo FBX) and target (e.g. BYORig / ARP) finger skeletons.
    At rest (`R_src_bone_pose == R_src_bone_rest`, `R_src_parent_pose == R_src_parent_rest`),
    returns exact 3x3 identity.
    """
    R_align = np.eye(3, dtype=np.float64) if R_hand_align is None else np.asarray(R_hand_align, dtype=np.float64)
    R_rel_s_rest = R_src_parent_rest.T @ R_src_bone_rest
    R_rel_s_pose = R_src_parent_pose.T @ R_src_bone_pose
    D_in_src_parent = R_rel_s_pose @ R_rel_s_rest.T

    A_p = R_dst_parent_rest.T @ R_align @ R_src_parent_rest
    D_in_dst_parent = A_p @ D_in_src_parent @ A_p.T

    R_rel_d_rest = R_dst_parent_rest.T @ R_dst_bone_rest
    return R_rel_d_rest.T @ D_in_dst_parent @ R_rel_d_rest


def wrap_angle_diff_rad(v0: float, v_end: float) -> float:
    """Return shortest-arc angular delta `(v0 - v_end)` wrapped to `(-pi, pi]` (prevents 360° loop snaps)."""
    d = (float(v0) - float(v_end) + math.pi) % (2.0 * math.pi) - math.pi
    if d == -math.pi:
        return math.pi
    return d


def resolve_config_relative_path(raw_path: str, config_dir: Path | None = None) -> str:
    """Resolve a path in a JSON recipe relative to `config_dir` first, then CWD / repo root."""
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    if config_dir is not None:
        cand = config_dir / p
        if cand.exists():
            return str(cand.resolve())
    if p.exists():
        return str(p.resolve())
    repo_cand = REPO_ROOT / p
    if repo_cand.exists():
        return str(repo_cand.resolve())
    return str((config_dir / p).resolve()) if config_dir is not None else str(p.resolve())


def validate_clip_config(
    cfg: dict,
    registry: strat.StrategyRegistry | None = None,
    *,
    base_policy: cs.HumanoidRetargetPolicy | None = None,
    recipe_dir: Path | None = None,
) -> dict:
    """Validate and normalize a single FBX clip ActionRecipe dictionary via shared `validate_action_recipe`."""
    return strat.validate_action_recipe(
        cfg,
        solver="fbx",
        registry=registry,
        base_policy=base_policy,
        recipe_dir=recipe_dir,
    )


# ---------------------------------------------------------------------------
# Blender 5.2 LTS+ Execution Layer (lazy bpy/mathutils/ik_core imports)
# ---------------------------------------------------------------------------


def _import_blender_deps():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import bpy
    from mathutils import Euler, Matrix, Quaternion, Vector
    import ik_core as base

    return bpy, Vector, Matrix, Euler, Quaternion, base


def _mat3_to_np(m) -> np.ndarray:
    return np.array(
        [
            [m[0][0], m[0][1], m[0][2]],
            [m[1][0], m[1][1], m[1][2]],
            [m[2][0], m[2][1], m[2][2]],
        ],
        dtype=np.float64,
    )


def _np_to_mat3(arr: np.ndarray, Matrix):
    return Matrix(
        (
            (float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2])),
            (float(arr[1, 0]), float(arr[1, 1]), float(arr[1, 2])),
            (float(arr[2, 0]), float(arr[2, 1]), float(arr[2, 2])),
        )
    )


def _apply_head_forward_gaze_fbx(arm, rig_profile: cs.RigProfile, avail_dst: Sequence[str], weight: float, bpy, Vector, Matrix, base) -> None:
    """Align neck/head yaw smoothly toward dead-forward (-Y)."""
    head_def = rig_profile.resolve_def_bone("head")
    if head_def not in arm.pose.bones or head_def not in arm.data.bones:
        return
    mw = arm.matrix_world
    R_cur = (mw @ arm.pose.bones[head_def].matrix).to_3x3()
    R_rst = (mw @ arm.data.bones[head_def].matrix_local).to_3x3()
    f_v = R_cur @ (R_rst.transposed() @ Vector((0.0, -1.0, 0.0)))
    az_hd = math.atan2(f_v.x, -f_v.y)
    dyaw_hd = -az_hd * float(weight)
    for ckey, frac in (("neck", HEAD_NECK_YAW_SHARE), ("head", HEAD_SKULL_YAW_SHARE)):
        bn_ctrl = resolve_target_ctrl_bone(ckey, rig_profile, avail_dst)
        if bn_ctrl and bn_ctrl in arm.pose.bones:
            pb_n = arm.pose.bones[bn_ctrl]
            R_n = (mw @ pb_n.matrix).to_3x3()
            base.set_pose_bone_world_rot(arm, pb_n, Matrix.Rotation(dyaw_hd * frac, 3, "Z") @ R_n)
            bpy.context.view_layer.update()


def _clamp_wrist_world_rot(R_forearm_w, R_hand_w, R_hand_to_forearm_rest, max_bend_deg: float, Quaternion):
    """Clamp swing bend of hand relative to forearm neutral while preserving axial pronation/supination."""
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


def _solve_single_foot_2bone_ik(
    arm,
    side: str,
    ankle_target_w,
    flatten_weight: float,
    rig_profile: cs.RigProfile,
    bpy,
    Vector,
    Matrix,
    base,
) -> float:
    """Solve analytical 2-bone leg IK for ONE leg, preserving swing-phase freedom on the other leg."""
    mw = arm.matrix_world
    thigh_def = rig_profile.resolve_def_bone(f"thigh.{side}")
    shin_def = rig_profile.resolve_def_bone(f"shin.{side}")
    foot_def = rig_profile.resolve_def_bone(f"foot.{side}")

    avail = [b.name for b in arm.pose.bones]
    thigh_ctrl = resolve_target_ctrl_bone(f"thigh.{side}", rig_profile, avail)
    shin_ctrl = resolve_target_ctrl_bone(f"shin.{side}", rig_profile, avail)
    foot_ctrl = resolve_target_ctrl_bone(f"foot.{side}", rig_profile, avail)
    toe_ctrl = resolve_target_ctrl_bone(f"toe.{side}", rig_profile, avail)
    if not (thigh_ctrl and shin_ctrl and foot_ctrl):
        return 0.0

    H = (mw @ arm.pose.bones[thigh_def].head).copy()
    K = (mw @ arm.pose.bones[shin_def].head).copy()
    A = (mw @ arm.pose.bones[foot_def].head).copy()
    f_tail = (mw @ arm.pose.bones[foot_def].tail).copy()
    fwd_xy = Vector((f_tail.x - A.x, f_tail.y - A.y, 0.0))
    fwd_xy = fwd_xy.normalized() if fwd_xy.length > EPS_NORM else Vector((0.0, -1.0, 0.0))

    L1 = (mw @ arm.data.bones[thigh_def].tail_local - mw @ arm.data.bones[thigh_def].head_local).length
    L2 = (mw @ arm.data.bones[shin_def].tail_local - mw @ arm.data.bones[shin_def].head_local).length
    max_r = (L1 + L2) * LEG_IK_MAX_REACH_RATIO

    pole = K - H.lerp(A, 0.5)
    if pole.length < LEG_POLE_MIN_LEN_M:
        pole = fwd_xy
    pole = pole.normalized()

    to_a = ankle_target_w - H
    dist = to_a.length
    d_c = max(abs(L1 - L2) + LEG_IK_MIN_REACH_MARGIN_M, min(max_r, dist))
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

    z_t = p_perp - thigh_dir * p_perp.dot(thigh_dir)
    z_t.normalize()
    x_t = thigh_dir.cross(z_t).normalized()
    z_t = x_t.cross(thigh_dir).normalized()
    R_thigh = Matrix((x_t, thigh_dir, z_t)).transposed()

    z_s = x_t.cross(shin_dir)
    z_s = z_s.normalized() if z_s.length > EPS_NORM else z_t
    if z_s.dot(p_perp) < 0.0:
        z_s = -z_s
    x_s = shin_dir.cross(z_s).normalized()
    z_s = x_s.cross(shin_dir).normalized()
    R_shin = Matrix((x_s, shin_dir, z_s)).transposed()

    R_foot_fk = (mw @ arm.pose.bones[foot_ctrl].matrix).to_3x3()
    base.set_pose_bone_world_rot(arm, arm.pose.bones[thigh_ctrl], R_thigh)
    base.set_pose_bone_world_rot(arm, arm.pose.bones[shin_ctrl], R_shin)

    fw = max(0.0, min(1.0, float(flatten_weight)))
    if fw > EPS_NORM:
        rest_b = arm.data.bones[foot_def]
        rd = rest_b.tail_local - rest_b.head_local
        rest_pitch = math.atan2(rd.z, math.hypot(rd.x, rd.y))
        y_des = (fwd_xy * math.cos(rest_pitch) + Vector((0.0, 0.0, math.sin(rest_pitch)))).normalized()
        z_des = Vector((0.0, 0.0, 1.0))
        x_des = y_des.cross(z_des).normalized()
        z_des = x_des.cross(y_des).normalized()
        R_foot_flat = Matrix((x_des, y_des, z_des)).transposed()
        q_bl = R_foot_fk.to_quaternion().slerp(R_foot_flat.to_quaternion(), fw)
        base.set_pose_bone_world_rot(arm, arm.pose.bones[foot_ctrl], q_bl.to_matrix())
        if toe_ctrl and fw >= FOOT_FLATTEN_TOE_ZERO_THRESH:
            arm.pose.bones[toe_ctrl].rotation_euler = (0.0, 0.0, 0.0)
    else:
        base.set_pose_bone_world_rot(arm, arm.pose.bones[foot_ctrl], R_foot_fk)
    bpy.context.view_layer.update()
    return max(0.0, dist - max_r)


def _solve_unarmed_hand_ik(
    arm,
    side: str,
    wrist_target_w,
    elbow_pole_w,
    desired_hand_rot_w,
    grip_data: dict,
    max_wrist_bend_deg: float,
    rig_profile: cs.RigProfile,
    bpy,
    Vector,
    Quaternion,
    base,
) -> None:
    """Proportional torso-relative 2-bone arm IK with chest clearance & safe wrist bend."""
    mw = arm.matrix_world
    u_def = rig_profile.resolve_def_bone(f"upper_arm.{side}")
    f_def = rig_profile.resolve_def_bone(f"forearm.{side}")
    c_def = rig_profile.resolve_def_bone("chest")

    avail = [b.name for b in arm.pose.bones]
    pb_u = arm.pose.bones[resolve_target_ctrl_bone(f"upper_arm.{side}", rig_profile, avail)]
    pb_f = arm.pose.bones[resolve_target_ctrl_bone(f"forearm.{side}", rig_profile, avail)]
    pb_h = arm.pose.bones[resolve_target_ctrl_bone(f"hand.{side}", rig_profile, avail)]

    L1 = (mw @ arm.data.bones[u_def].tail_local - mw @ arm.data.bones[u_def].head_local).length
    L2 = (mw @ arm.data.bones[f_def].tail_local - mw @ arm.data.bones[f_def].head_local).length
    max_reach = (L1 + L2) * ARM_IK_MAX_REACH_RATIO
    min_reach = abs(L1 - L2) + ARM_IK_MIN_REACH_MARGIN_M

    for _ in range(3):
        bpy.context.view_layer.update()
        S = (mw @ arm.pose.bones[u_def].head).copy()
        C_chest = (mw @ arm.pose.bones[c_def].head).copy()

        # Gentle torso cylinder clearance on wrist target
        wt = wrist_target_w.copy()
        if ARM_TORSO_CLEARANCE_Z_MIN_M <= wt.z <= ARM_TORSO_CLEARANCE_Z_MAX_M:
            dx = wt.x - C_chest.x
            dy = wt.y - C_chest.y
            r_xy = math.hypot(dx, dy)
            min_r = ARM_WRIST_TORSO_MIN_R_M
            if EPS_NORM < r_xy < min_r:
                scale = min_r / r_xy
                wt.x = C_chest.x + dx * scale
                wt.y = C_chest.y + dy * scale

        to_w = wt - S
        dist = to_w.length
        d_c = max(min_reach, min(max_reach, dist))
        dir_sw = to_w.normalized() if dist > EPS_DIST else Vector((0.0, -1.0, 0.0))
        W_c = S + dir_sw * d_c

        cos_a = max(-1.0, min(1.0, (L1 * L1 + d_c * d_c - L2 * L2) / (2.0 * L1 * d_c)))
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
        bp = elbow_pole_w - dir_sw * elbow_pole_w.dot(dir_sw)
        if bp.length < EPS_NORM:
            bp = Vector((+1.0 if side == "L" else -1.0, ARM_FALLBACK_POLE_Y, ARM_FALLBACK_POLE_Z))
            bp = bp - dir_sw * bp.dot(dir_sw)
        bp.normalize()

        E = S + dir_sw * (L1 * cos_a) + bp * (L1 * sin_a)
        R_u_w, R_f_w = base.build_v2_arm_frames(S, E, W_c, bp)
        R_h_w = _clamp_wrist_world_rot(
            R_f_w, desired_hand_rot_w, grip_data["R_hand_to_forearm_rest"], max_wrist_bend_deg, Quaternion
        )
        base.set_pose_bone_world_rot(arm, pb_u, R_u_w)
        base.set_pose_bone_world_rot(arm, pb_f, R_f_w)
        base.set_pose_bone_world_rot(arm, pb_h, R_h_w)
    bpy.context.view_layer.update()


def _compute_hand_to_forearm_rest(arm, side: str, rig_profile: cs.RigProfile):
    """Compute `R_hand_to_forearm_rest` directly from `def_bones` (no finger bones required)."""
    f_def = rig_profile.resolve_def_bone(f"forearm.{side}")
    h_def = rig_profile.resolve_def_bone(f"hand.{side}")
    if f_def not in arm.data.bones or h_def not in arm.data.bones:
        return None
    mw = arm.matrix_world
    R_fa_rest = (mw @ arm.data.bones[f_def].matrix_local).to_3x3()
    R_h_rest = (mw @ arm.data.bones[h_def].matrix_local).to_3x3()
    return R_fa_rest.transposed() @ R_h_rest


def _apply_seamless_loop_blend(
    act,
    blend_frames: int,
    root_motion: str = "in-place",
    root_ctrl: str | None = None,
    hips_ctrl: str | None = None,
) -> None:
    """Blend tail `blend_frames` smoothly to match frame 0 while preserving Root Motion & wrapping Euler deltas."""
    bf = max(1, int(blend_frames))
    fcurves = []
    for lay in getattr(act, "layers", []):
        for st in getattr(lay, "strips", []):
            for cb in getattr(st, "channelbags", []):
                fcurves.extend(cb.fcurves)
    if not fcurves and hasattr(act, "fcurves"):
        fcurves = list(act.fcurves)

    root_loc_dp = f'pose.bones["{root_ctrl}"].location' if root_ctrl else ""
    hips_loc_dp = f'pose.bones["{hips_ctrl}"].location' if hips_ctrl else ""

    for fc in fcurves:
        dp = getattr(fc, "data_path", "")
        arr_idx = getattr(fc, "array_index", -1)
        # Never yank Root Motion translation back to origin on loop tail!
        if root_motion in ("root-xy", "root-xyz") and dp == root_loc_dp:
            if root_motion == "root-xyz" or arr_idx in (0, 1):
                continue
        if root_motion == "hips" and dp == hips_loc_dp and arr_idx in (0, 1):
            continue

        kps = fc.keyframe_points
        n = len(kps)
        if n <= bf + 2:
            continue
        v0 = kps[0].co.y
        v_end = kps[-1].co.y
        if dp.endswith(".rotation_euler"):
            diff = wrap_angle_diff_rad(v0, v_end)
        else:
            diff = v0 - v_end
        if abs(diff) < EPS_QUAT:
            continue
        for k in range(bf + 1):
            idx = n - 1 - (bf - k)
            u = k / float(bf)
            w = u * u * (SMOOTHSTEP_COEFF - 2.0 * u)
            kps[idx].co.y = kps[idx].co.y + diff * w
        fc.update()


def _set_action_linear_interpolation(act) -> None:
    fcurves = []
    for lay in getattr(act, "layers", []):
        for st in getattr(lay, "strips", []):
            for cb in getattr(st, "channelbags", []):
                fcurves.extend(cb.fcurves)
    if not fcurves and hasattr(act, "fcurves"):
        fcurves = list(act.fcurves)
    for fc in fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        fc.update()


def evaluate_fbx_action(
    arm,
    action_name: str,
    cfg: cs.FbxActionRecipe | Mapping[str, Any],
    rig_profile: cs.RigProfile,
    sole_offsets: dict,
    grip_r: dict | None,
    grip_l: dict | None,
) -> dict:
    """Compute generic biomechanical, root-motion, finger, and weapon-grip telemetry for any FBX clip."""
    bpy, Vector, Matrix, Euler, Quaternion, base = _import_blender_deps()
    act = bpy.data.actions.get(action_name)
    if act is None:
        raise ValueError(f"Action {action_name!r} not found in bpy.data.actions")
    if isinstance(cfg, cs.FbxActionRecipe):
        arm_mode_v = cfg.arm_mode
        carry_hand_v = cfg.carry_hand
        finger_mode_v = cfg.finger_mode
        root_motion_v = cfg.root_motion
        foot_ik_v = cfg.foot_ik
    else:
        arm_mode_v = cfg["arm_mode"]
        carry_hand_v = cfg["carry_hand"]
        finger_mode_v = cfg["finger_mode"]
        root_motion_v = cfg["root_motion"]
        foot_ik_v = cfg["foot_ik"]

    mw = arm.matrix_world
    root_def = rig_profile.resolve_def_bone("root")
    hips_def = rig_profile.resolve_def_bone("hips")
    foot_l_def = rig_profile.resolve_def_bone("foot.L")
    foot_r_def = rig_profile.resolve_def_bone("foot.R")
    weapon_def = rig_profile.weapon_spec.weapon_socket

    arm.animation_data.use_nla = False
    arm.animation_data.action = act
    f0 = int(round(act.frame_range[0]))
    f1 = int(round(act.frame_range[1]))
    frames = list(range(f0, f1 + 1))

    min_sole_cm = SENTINEL_SOLE_CM
    max_wb = {"R": None, "L": None}
    max_tw = {"R": None, "L": None}
    max_ge = {"R": None, "L": None}
    root_xyz = []
    hips_local_xy = []
    finger_euls: dict[str, list[tuple[float, float, float]]] = {}
    avail_pose = [b.name for b in arm.pose.bones]
    finger_ctrls = [
        bn for k in CANONICAL_FINGER_KEYS
        if (bn := resolve_target_ctrl_bone(k, rig_profile, avail_pose)) is not None
    ]
    hand_rest = {
        "R": (grip_r["R_hand_to_forearm_rest"] if grip_r else _compute_hand_to_forearm_rest(arm, "R", rig_profile)),
        "L": (grip_l["R_hand_to_forearm_rest"] if grip_l else _compute_hand_to_forearm_rest(arm, "L", rig_profile)),
    }

    has_weapon = weapon_def in arm.pose.bones and arm_mode_v in ("weapon-carry", "weapon-2hand")
    distinct_root_hips = (root_def in arm.pose.bones) and (hips_def in arm.pose.bones) and (root_def != hips_def)

    for fr in frames:
        bpy.context.scene.frame_set(fr)
        bpy.context.view_layer.update()

        if foot_l_def in arm.pose.bones and foot_r_def in arm.pose.bones:
            zl = ((mw @ arm.pose.bones[foot_l_def].head).z - sole_offsets.get("L", FALLBACK_SOLE_OFFSET_M)) * METERS_TO_CM
            zr = ((mw @ arm.pose.bones[foot_r_def].head).z - sole_offsets.get("R", FALLBACK_SOLE_OFFSET_M)) * METERS_TO_CM
            min_sole_cm = min(min_sole_cm, zl, zr)

        if root_def in arm.pose.bones:
            rp = mw @ arm.pose.bones[root_def].head
            root_xyz.append((rp.x, rp.y, rp.z))
        if hips_def in arm.pose.bones:
            hp = mw @ arm.pose.bones[hips_def].head
            if distinct_root_hips:
                rp = mw @ arm.pose.bones[root_def].head
                hips_local_xy.append((hp.x - rp.x, hp.y - rp.y))
            elif root_def != hips_def:
                hips_local_xy.append((hp.x, hp.y))

        for side, gd in (("R", grip_r), ("L", grip_l)):
            f_def = rig_profile.resolve_def_bone(f"forearm.{side}")
            h_def = rig_profile.resolve_def_bone(f"hand.{side}")
            r_h2f = hand_rest[side]
            if r_h2f is not None and f_def in arm.pose.bones and h_def in arm.pose.bones:
                Rf = (mw @ arm.pose.bones[f_def].matrix).to_3x3()
                Rh = (mw @ arm.pose.bones[h_def].matrix).to_3x3()
                wb, tw = base.decompose_forearm_hand_angles(Rf, Rh, r_h2f)
                max_wb[side] = wb if max_wb[side] is None else max(max_wb[side], wb)
                max_tw[side] = tw if max_tw[side] is None else max(max_tw[side], tw)
                measure_side_weapon = has_weapon and gd is not None and (
                    arm_mode_v == "weapon-2hand" or carry_hand_v == side
                )
                if measure_side_weapon:
                    wm = mw @ arm.pose.bones[weapon_def].matrix
                    w0 = wm.translation
                    s_ax = (wm.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
                    g_w = (mw @ arm.pose.bones[h_def].matrix) @ gd["grip_ctr_loc"]
                    ge = ((g_w - w0) - s_ax * (g_w - w0).dot(s_ax)).length * METERS_TO_CM
                    max_ge[side] = ge if max_ge[side] is None else max(max_ge[side], ge)

        for fbn in finger_ctrls:
            e = arm.pose.bones[fbn].rotation_euler
            finger_euls.setdefault(fbn, []).append((e.x, e.y, e.z))

    root_travel_xy = 0.0
    root_travel_z = 0.0
    if len(root_xyz) >= 2:
        r_arr = np.asarray(root_xyz, dtype=np.float64)
        root_travel_xy = float(np.max(np.linalg.norm(r_arr[:, :2] - r_arr[0:1, :2], axis=1)))
        root_travel_z = float(np.max(np.abs(r_arr[:, 2] - r_arr[0, 2])))

    hips_local_drift_xy = None
    if len(hips_local_xy) >= 2:
        h_arr = np.asarray(hips_local_xy, dtype=np.float64)
        hips_local_drift_xy = round(float(np.max(np.linalg.norm(h_arr - h_arr[0:1], axis=1))), 4)

    finger_peak_deg = 0.0
    for seq in finger_euls.values():
        arr = np.asarray(seq, dtype=np.float64)
        span = float(np.max(np.abs(arr)))
        finger_peak_deg = max(finger_peak_deg, math.degrees(span))

    report = {
        "action": action_name,
        "frames": [f0, f1],
        "fps": bpy.context.scene.render.fps / bpy.context.scene.render.fps_base,
        "arm_mode": arm_mode_v,
        "finger_mode": finger_mode_v,
        "root_motion": root_motion_v,
        "foot_ik": foot_ik_v,
        "metrics": {
            "min_sole_cm": round(min_sole_cm, 2) if min_sole_cm < VALID_SOLE_SENTINEL_CM else None,
            "max_wb_R_deg": round(max_wb["R"], 1) if max_wb["R"] is not None else None,
            "max_wb_L_deg": round(max_wb["L"], 1) if max_wb["L"] is not None else None,
            "max_tw_R_deg": round(max_tw["R"], 1) if max_tw["R"] is not None else None,
            "max_tw_L_deg": round(max_tw["L"], 1) if max_tw["L"] is not None else None,
            "root_travel_xy_m": round(root_travel_xy, 4),
            "root_travel_z_m": round(root_travel_z, 4),
            "hips_local_drift_xy_m": hips_local_drift_xy,
            "finger_peak_rot_deg": round(finger_peak_deg, 1),
            "max_ge_R_cm": round(max_ge["R"], 2) if max_ge["R"] is not None else None,
            "max_ge_L_cm": round(max_ge["L"], 2) if max_ge["L"] is not None else None,
        },
    }
    return report


def retarget_fbx_action(
    arm,
    cfg: cs.FbxActionRecipe | Mapping[str, Any],
    rig_profile: cs.RigProfile | Mapping[str, Any],
    source_profile: cs.SourceProfile | Mapping[str, Any],
    sole_offsets: dict,
    grip_r: dict | None,
    grip_l: dict | None,
    *,
    registry: strat.StrategyRegistry | None = None,
    base_policy: cs.HumanoidRetargetPolicy | None = None,
    config_dir: Path | None = None,
) -> tuple[object, dict]:
    """Import an FBX clip and retarget it onto `arm` according to typed `FbxActionRecipe`, profiles, and `StrategyRegistry`."""
    bpy, Vector, Matrix, Euler, Quaternion, base = _import_blender_deps()
    reg = registry if registry is not None else strat.create_default_registry()
    pol = base_policy if base_policy is not None else cs.DEFAULT_HUMANOID_POLICY
    recipe = strat.parse_action_recipe(
        cfg,
        solver="fbx",
        registry=reg,
        base_policy=pol,
        recipe_dir=config_dir,
    )
    assert isinstance(recipe, cs.FbxActionRecipe)
    cfg_dict = recipe.to_dict()
    rig_profile = strat.validate_rig_profile_contract(rig_profile)
    src_profile = cs.coerce_source_profile(source_profile)
    weapon_spec = rig_profile.weapon_spec
    fbx_path = os.path.abspath(recipe.fbx)
    if not os.path.isfile(fbx_path):
        raise FileNotFoundError(f"FBX file not found: {fbx_path}")

    action_name = recipe.action
    fps_out = recipe.fps_out
    arm_mode = recipe.arm_mode
    finger_mode = recipe.finger_mode
    root_motion = recipe.root_motion
    foot_ik = recipe.foot_ik

    avail_dst = [b.name for b in arm.pose.bones]
    root_ctrl = resolve_target_ctrl_bone("root", rig_profile, avail_dst)
    if root_motion in ("root-xy", "root-xyz") and root_ctrl is None:
        raise ValueError(
            f"--root-motion={root_motion!r} requires a root control bone (e.g. 'CTRL-root') in target armature "
            f"{arm.name!r}. Add 'root_ctrl' to rig_profile or use --root-motion in-place / hips."
        )

    ctrl_weapon_bn = weapon_spec.ctrl_weapon_bone
    mch_grip_r_bn = weapon_spec.mch_grip_r_bone
    mch_grip_l_bn = weapon_spec.mch_grip_l_bone
    grip_l_rest_y = weapon_spec.grip_l_rest_offset_y
    if arm_mode in ("weapon-carry", "weapon-2hand"):
        if not weapon_spec.enabled:
            raise ValueError(
                f"arm_mode={arm_mode!r} is disabled by rig_profile.weapon_spec.enabled=False "
                f"on profile {(rig_profile.name or '<unnamed>')!r}."
            )
        if ctrl_weapon_bn not in arm.pose.bones:
            raise ValueError(
                f"arm_mode={arm_mode!r} requires weapon control bone {ctrl_weapon_bn!r} on target rig {arm.name!r}."
            )
        if arm_mode == "weapon-2hand" and (mch_grip_r_bn not in arm.pose.bones or mch_grip_l_bn not in arm.pose.bones):
            raise ValueError(
                f"arm_mode='weapon-2hand' requires {mch_grip_r_bn!r} and {mch_grip_l_bn!r} on target rig {arm.name!r}."
            )

    # Snapshot Blender data-blocks & scene FPS before FBX import for spotless cleanup
    before_objs = set(bpy.data.objects)
    before_acts = set(bpy.data.actions)
    before_arms = set(bpy.data.armatures)
    before_meshes = set(bpy.data.meshes)
    before_mats = set(bpy.data.materials)
    before_imgs = set(bpy.data.images)
    before_cams = set(bpy.data.cameras)
    before_lights = set(bpy.data.lights)

    scene = bpy.context.scene
    prev_fps = scene.render.fps
    prev_fps_base = scene.render.fps_base
    succeeded = False

    try:
        bpy.ops.import_scene.fbx(
            filepath=fbx_path,
            automatic_bone_orientation=False,
            ignore_leaf_bones=True,
        )
        src_fps = float(scene.render.fps) / max(float(scene.render.fps_base), EPS_QUAT)
        scene.render.fps = int(round(fps_out))
        scene.render.fps_base = 1.0

        new_objs = [o for o in bpy.data.objects if o not in before_objs]
        src_arm = next((o for o in new_objs if o.type == "ARMATURE"), None)
        if src_arm is None:
            raise RuntimeError(f"No ARMATURE found inside imported FBX: {fbx_path}")
        src_act = src_arm.animation_data.action if src_arm.animation_data else None
        if src_act is None:
            new_acts = [a for a in bpy.data.actions if a not in before_acts]
            if new_acts:
                src_act = new_acts[0]
                if src_arm.animation_data is None:
                    src_arm.animation_data_create()
                src_arm.animation_data.action = src_act
        if src_act is None:
            raise RuntimeError(f"Imported FBX contains no animation action: {fbx_path}")

        src_f0_raw, src_f1_raw = float(src_act.frame_range[0]), float(src_act.frame_range[1])
        src_f0 = float(recipe.f_start) if recipe.f_start is not None else src_f0_raw
        src_f1 = float(recipe.f_end) if recipe.f_end is not None else src_f1_raw
        if recipe.t_start is not None:
            src_f0 = src_f0_raw + recipe.t_start * src_fps
        if recipe.t_end is not None:
            src_f1 = src_f0_raw + recipe.t_end * src_fps
        src_f0 = max(src_f0_raw, min(src_f1_raw, src_f0))
        src_f1 = max(src_f0, min(src_f1_raw, src_f1))

        sample_times = build_fbx_sample_times(
            src_f0,
            src_f1,
            src_fps=src_fps,
            fps_out=fps_out,
            target_frames=recipe.target_frames,
            timing_knots=recipe.timing_knots,
        )
        T = len(sample_times)

        # Resolve source & target bones via declarative profiles
        src_bone_names = [b.name for b in src_arm.data.bones]
        resolved = resolve_source_bones(
            src_bone_names,
            src_profile,
            include_fingers=(finger_mode == "retarget"),
        )
        if resolved["missing_required"]:
            raise RuntimeError(
                f"FBX {fbx_path} missing required bones for profile {src_profile.name!r}: "
                f"{resolved['missing_required']} (available sample: {src_bone_names[:SAMPLE_BONE_PREVIEW_COUNT]})"
            )

        clavicle_mode = recipe.clavicle.mode
        clavicle_gain = recipe.clavicle.gain
        clavicle_elev_limits = recipe.clavicle.elev_limits_deg
        clavicle_protract_limits = recipe.clavicle.protract_limits_deg
        clav_ctrl = strat.resolve_clavicle_ctrl_bones(rig_profile)
        clav_auto = strat.resolve_clavicle_auto_bones(rig_profile)
        clavicle_canonical_joints = frozenset({"clavicle.L", "clavicle.R"})
        if clavicle_mode != "rig_auto":
            base.validate_clavicle_target_bones(arm, rig_profile)
        if clavicle_mode == "source_2dof":
            missing_clav = [j for j in ("spine.003", "clavicle.L", "clavicle.R") if j not in resolved["body"]]
            if missing_clav:
                raise ValueError(
                    f"Action {action_name!r} requested clavicle_mode='source_2dof', "
                    f"but FBX {fbx_path} is missing required source bones {missing_clav}."
                )

        body_pairs: list[tuple[str, str, str]] = []
        for ckey in CANONICAL_BODY_KEYS:
            s_bn = resolved["body"].get(ckey)
            d_bn = resolve_target_ctrl_bone(ckey, rig_profile, avail_dst)
            if s_bn and d_bn:
                body_pairs.append((ckey, s_bn, d_bn))

        finger_pairs: list[tuple[str, str, str, str, str]] = []
        if finger_mode == "retarget":
            for fkey in CANONICAL_FINGER_KEYS:
                s_bn = resolved["fingers"].get(fkey)
                d_bn = resolve_target_ctrl_bone(fkey, rig_profile, avail_dst)
                if not (s_bn and d_bn):
                    continue
                side = fkey.rsplit(".", 1)[-1]
                seg = fkey.split(".")[1]
                fname = fkey.split(".")[0]
                parent_key = f"hand.{side}" if seg == "01" else f"{fname}.{int(seg) - 1:02d}.{side}"
                s_par = resolved["body"].get(parent_key) if seg == "01" else resolved["fingers"].get(parent_key)
                d_par = resolve_target_ctrl_bone(parent_key, rig_profile, avail_dst)
                if s_par and d_par:
                    finger_pairs.append((fkey, s_bn, s_par, d_bn, d_par))

        # Auto-detect source facing yaw to Blender -Y
        smw = src_arm.matrix_world
        dmw = arm.matrix_world
        R_smw = smw.to_3x3()
        R_dmw = dmw.to_3x3()

        if recipe.yaw_deg is not None:
            yaw_deg = recipe.yaw_deg
        else:
            f_foot = resolved["facing"].get("foot")
            f_toe = resolved["facing"].get("toe")
            if f_foot and f_toe and f_foot in src_arm.data.bones and f_toe in src_arm.data.bones:
                p_ft = smw @ src_arm.data.bones[f_foot].head_local
                p_to = smw @ src_arm.data.bones[f_toe].head_local
                yaw_deg = compute_facing_yaw_deg((p_to.x - p_ft.x, p_to.y - p_ft.y), (0.0, -1.0), snap_cardinal=True)
            else:
                yaw_deg = 0.0
        R_yaw = Matrix.Rotation(math.radians(yaw_deg), 3, "Z")

        # Pure SO(3) source-rest canonicalization decoupled from output `R_yaw` and armature scale (e.g., cm 0.01 Mixamo FBX)
        R_smw_so3 = smw.to_3x3().normalized().to_quaternion().to_matrix()
        R_src_canon = Matrix.Identity(3)
        src_clav_rest: dict[str, object] = {}
        if clavicle_mode == "source_2dof":
            p_sl_rest = smw @ src_arm.data.bones[resolved["body"]["upper_arm.L"]].head_local
            p_sr_rest = smw @ src_arm.data.bones[resolved["body"]["upper_arm.R"]].head_local
            v_lr_xy = (p_sl_rest.x - p_sr_rest.x, p_sl_rest.y - p_sr_rest.y)
            if math.hypot(v_lr_xy[0], v_lr_xy[1]) > EPS_DIST:
                src_canon_yaw_deg = compute_facing_yaw_deg(v_lr_xy, (1.0, 0.0), snap_cardinal=False)
            else:
                f_foot = resolved["facing"].get("foot")
                f_toe = resolved["facing"].get("toe")
                if f_foot and f_toe and f_foot in src_arm.data.bones and f_toe in src_arm.data.bones:
                    p_ft = smw @ src_arm.data.bones[f_foot].head_local
                    p_to = smw @ src_arm.data.bones[f_toe].head_local
                    src_canon_yaw_deg = compute_facing_yaw_deg(
                        (p_to.x - p_ft.x, p_to.y - p_ft.y), (0.0, -1.0), snap_cardinal=False
                    )
                else:
                    src_canon_yaw_deg = 0.0
            R_src_canon = Matrix.Rotation(math.radians(src_canon_yaw_deg), 3, "Z")
            for ck in ("spine.003", "clavicle.L", "clavicle.R"):
                s_bn = resolved["body"][ck]
                src_clav_rest[ck] = (
                    R_src_canon
                    @ R_smw_so3
                    @ src_arm.data.bones[s_bn].matrix_local.to_3x3().normalized().to_quaternion().to_matrix()
                )

        # Measure leg ratio & arm lengths for proportional scaling
        src_hips_bn = resolved["leg_ref"].get("hips") or resolved["body"]["hips"]
        src_ank_l_bn = resolved["leg_ref"].get("ankle_l") or resolved["body"]["foot.L"]
        src_ank_r_bn = resolved["leg_ref"].get("ankle_r") or resolved["body"]["foot.R"]
        src_hips_z = (smw @ src_arm.data.bones[src_hips_bn].head_local).z
        src_ank_z = 0.5 * (
            (smw @ src_arm.data.bones[src_ank_l_bn].head_local).z
            + (smw @ src_arm.data.bones[src_ank_r_bn].head_local).z
        )
        dst_hips_def = rig_profile.resolve_def_bone("hips")
        dst_foot_l_def = rig_profile.resolve_def_bone("foot.L")
        dst_hips_z = (dmw @ arm.data.bones[dst_hips_def].head_local).z
        dst_ank_z = (dmw @ arm.data.bones[dst_foot_l_def].head_local).z
        leg_ratio = (dst_hips_z - dst_ank_z) / max(src_hips_z - src_ank_z, MIN_SOURCE_LEG_SPAN_M)

        src_arm_len = {}
        dst_arm_len = {}
        for side in ("L", "R"):
            su = resolved["body"][f"upper_arm.{side}"]
            sf = resolved["body"][f"forearm.{side}"]
            sh = resolved["body"][f"hand.{side}"]
            p_s = smw @ src_arm.data.bones[su].head_local
            p_e = smw @ src_arm.data.bones[sf].head_local
            p_w = smw @ src_arm.data.bones[sh].head_local
            src_arm_len[side] = max((p_e - p_s).length + (p_w - p_e).length, MIN_SOURCE_ARM_LEN_M)
            du = rig_profile.resolve_def_bone(f"upper_arm.{side}")
            df = rig_profile.resolve_def_bone(f"forearm.{side}")
            dst_arm_len[side] = (
                (dmw @ arm.data.bones[du].tail_local - dmw @ arm.data.bones[du].head_local).length
                + (dmw @ arm.data.bones[df].tail_local - dmw @ arm.data.bones[df].head_local).length
            )

        # Compute exact rest-pose alignment matrices M_align[ckey] = R_sr.T @ R_ax.T @ R_dr
        axial_keys = set(src_profile.axial_align_keys)
        M_align: dict[str, object] = {}
        R_hand_align_np: dict[str, np.ndarray] = {}
        for ckey, s_bn, d_bn in body_pairs:
            sb = src_arm.data.bones[s_bn]
            db = arm.data.bones[d_bn]
            R_sr = R_yaw @ (smw @ sb.matrix_local).to_3x3()
            R_dr = (dmw @ db.matrix_local).to_3x3()
            if ckey in axial_keys:
                s_dir = (R_yaw @ R_smw @ (sb.tail_local - sb.head_local)).normalized()
                d_dir = (R_dmw @ (db.tail_local - db.head_local)).normalized()
                R_ax = s_dir.rotation_difference(d_dir).to_matrix()
                M_align[ckey] = R_sr.transposed() @ R_ax.transposed() @ R_dr
                if ckey in ("hand.L", "hand.R"):
                    side = ckey.rsplit(".", 1)[-1]
                    R_hand_align_np[side] = _mat3_to_np(R_ax)
            else:
                M_align[ckey] = R_sr.transposed() @ R_dr

        # Precompute rest matrices for 30-bone parent-relative finger retargeting
        finger_rest_cache = []
        for fkey, s_bn, s_par, d_bn, d_par in finger_pairs:
            side = fkey.rsplit(".", 1)[-1]
            R_sp_r = _mat3_to_np(R_yaw @ (smw @ src_arm.data.bones[s_par].matrix_local).to_3x3())
            R_sb_r = _mat3_to_np(R_yaw @ (smw @ src_arm.data.bones[s_bn].matrix_local).to_3x3())
            R_dp_r = _mat3_to_np((dmw @ arm.data.bones[d_par].matrix_local).to_3x3())
            R_db_r = _mat3_to_np((dmw @ arm.data.bones[d_bn].matrix_local).to_3x3())
            finger_rest_cache.append(
                (fkey, s_bn, s_par, d_bn, R_sp_r, R_sb_r, R_dp_r, R_db_r, R_hand_align_np.get(side))
            )

        # Sample source armature across all target timestamps (using sub-frame evaluation!)
        src_hips_rest_w = R_yaw @ (smw @ src_arm.data.bones[src_hips_bn].head_local)
        sampled_frames = []
        for t in range(T):
            ft = float(sample_times[t])
            fi = int(math.floor(ft))
            sub = ft - fi
            scene.frame_set(fi, subframe=sub)
            bpy.context.view_layer.update()

            hips_p = R_yaw @ (smw @ src_arm.pose.bones[src_hips_bn].head)
            body_rots = {
                ckey: (R_yaw @ (smw @ src_arm.pose.bones[s_bn].matrix).to_3x3())
                for ckey, s_bn, _ in body_pairs
            }
            clav_src_rots: dict[str, object] = {}
            if clavicle_mode == "source_2dof":
                for ck in ("spine.003", "clavicle.L", "clavicle.R"):
                    s_bn = resolved["body"][ck]
                    clav_src_rots[ck] = (
                        R_src_canon
                        @ R_smw_so3
                        @ src_arm.pose.bones[s_bn].matrix.to_3x3().normalized().to_quaternion().to_matrix()
                    )
            arm_pts = {}
            for side in ("L", "R"):
                su = resolved["body"][f"upper_arm.{side}"]
                sf = resolved["body"][f"forearm.{side}"]
                sh = resolved["body"][f"hand.{side}"]
                arm_pts[side] = (
                    (R_yaw @ (smw @ src_arm.pose.bones[su].head)).copy(),
                    (R_yaw @ (smw @ src_arm.pose.bones[sf].head)).copy(),
                    (R_yaw @ (smw @ src_arm.pose.bones[sh].head)).copy(),
                )
            finger_locals = {}
            for fkey, s_bn, s_par, d_bn, R_sp_r, R_sb_r, R_dp_r, R_db_r, R_ha in finger_rest_cache:
                R_sp_p = _mat3_to_np(R_yaw @ (smw @ src_arm.pose.bones[s_par].matrix).to_3x3())
                R_sb_p = _mat3_to_np(R_yaw @ (smw @ src_arm.pose.bones[s_bn].matrix).to_3x3())
                R_loc_np = compute_parent_relative_local_rot(
                    R_sp_r, R_sb_r, R_sp_p, R_sb_p, R_dp_r, R_db_r, R_hand_align=R_ha
                )
                finger_locals[d_bn] = _np_to_mat3(R_loc_np, Matrix)

            sampled_frames.append(
                {
                    "hips_delta_raw": (hips_p - src_hips_rest_w) * leg_ratio,
                    "body_rots": body_rots,
                    "clav_src_rots": clav_src_rots,
                    "arm_pts": arm_pts,
                    "finger_locals": finger_locals,
                }
            )

        # Compute Root Motion split on hips trajectory
        raw_hips_disp = np.array(
            [[sf["hips_delta_raw"].x, sf["hips_delta_raw"].y, sf["hips_delta_raw"].z] for sf in sampled_frames],
            dtype=np.float64,
        )
        root_disp_arr, hips_local_arr = compute_root_motion_split(
            raw_hips_disp,
            mode=root_motion,
            xy_scale=recipe.root_xy_scale,
        )

        # Pass 1: Apply FK body poses on target rig to measure floor offset, foot contacts, and weapon-2hand wrists
        if arm.animation_data is None:
            arm.animation_data_create()
        base.reset_all_ctrl_bones(arm)
        arm.animation_data.action = None

        hips_ctrl = resolve_target_ctrl_bone("hips", rig_profile, avail_dst)
        hips_rest_w = dmw @ arm.data.bones[hips_ctrl].head_local
        root_rest_w = (dmw @ arm.data.bones[root_ctrl].head_local) if root_ctrl else Vector((0.0, 0.0, 0.0))
        root_rest_rot = (dmw @ arm.data.bones[root_ctrl].matrix_local).to_3x3() if root_ctrl else Matrix.Identity(3)
        foot_l_def = rig_profile.resolve_def_bone("foot.L")
        foot_r_def = rig_profile.resolve_def_bone("foot.R")
        floor_z = recipe.floor_z

        ankle_l_p1 = np.zeros((T, 3), dtype=np.float64)
        ankle_r_p1 = np.zeros((T, 3), dtype=np.float64)
        sole_l_p1 = np.zeros(T, dtype=np.float64)
        sole_r_p1 = np.zeros(T, dtype=np.float64)
        p1_arms = []

        for t in range(T):
            sf = sampled_frames[t]
            r_off = Vector((float(root_disp_arr[t, 0]), float(root_disp_arr[t, 1]), float(root_disp_arr[t, 2])))
            h_off = Vector((float(hips_local_arr[t, 0]), float(hips_local_arr[t, 1]), float(hips_local_arr[t, 2])))
            if root_ctrl:
                base.set_pose_bone_world_transform(arm, arm.pose.bones[root_ctrl], root_rest_w + r_off, root_rest_rot)
            h_world = hips_rest_w + r_off + h_off
            base.set_pose_bone_world_transform(
                arm, arm.pose.bones[hips_ctrl], h_world, sf["body_rots"]["hips"] @ M_align["hips"]
            )
            for side in ("L", "R"):
                if clav_ctrl[side] in arm.pose.bones:
                    arm.pose.bones[clav_ctrl[side]].rotation_euler = (0.0, 0.0, 0.0)
            for ckey, _, d_bn in body_pairs:
                if ckey == "hips" or ckey in clavicle_canonical_joints:
                    continue
                base.set_pose_bone_world_rot(arm, arm.pose.bones[d_bn], sf["body_rots"][ckey] @ M_align[ckey])
            for side in ("L", "R"):
                fa_bn = resolve_target_ctrl_bone(f"forearm.{side}", rig_profile, avail_dst)
                if fa_bn:
                    arm.pose.bones[fa_bn].rotation_euler.y = 0.0
            bpy.context.view_layer.update()

            al = (dmw @ arm.pose.bones[foot_l_def].head).copy()
            ar = (dmw @ arm.pose.bones[foot_r_def].head).copy()
            ankle_l_p1[t] = (al.x, al.y, al.z)
            ankle_r_p1[t] = (ar.x, ar.y, ar.z)
            sole_l_p1[t] = al.z - sole_offsets.get("L", FALLBACK_SOLE_OFFSET_M)
            sole_r_p1[t] = ar.z - sole_offsets.get("R", FALLBACK_SOLE_OFFSET_M)
            p1_arms.append(
                {
                    "C_ch": (dmw @ arm.pose.bones[rig_profile.resolve_def_bone("chest")].head).copy(),
                    "S_l": (dmw @ arm.pose.bones[rig_profile.resolve_def_bone("upper_arm.L")].head).copy(),
                    "E_l": (dmw @ arm.pose.bones[rig_profile.resolve_def_bone("forearm.L")].head).copy(),
                    "W_l": (dmw @ arm.pose.bones[rig_profile.resolve_def_bone("hand.L")].head).copy(),
                    "S_r": (dmw @ arm.pose.bones[rig_profile.resolve_def_bone("upper_arm.R")].head).copy(),
                    "E_r": (dmw @ arm.pose.bones[rig_profile.resolve_def_bone("forearm.R")].head).copy(),
                    "W_r": (dmw @ arm.pose.bones[rig_profile.resolve_def_bone("hand.R")].head).copy(),
                }
            )

        # Ground baseline offset so stance soles sit cleanly at floor_z
        min_soles = np.minimum(sole_l_p1, sole_r_p1)
        dz_gnd = floor_z - float(np.percentile(min_soles, SOLE_Z_GROUND_PERCENTILE))
        sole_l_gnd = sole_l_p1 + dz_gnd
        sole_r_gnd = sole_r_p1 + dz_gnd
        ankle_l_gnd = ankle_l_p1.copy()
        ankle_r_gnd = ankle_r_p1.copy()
        ankle_l_gnd[:, 2] += dz_gnd
        ankle_r_gnd[:, 2] += dz_gnd

        # Precompute stance-foot XY plant lock targets if requested
        plant_xy = {}
        plant_w = {}
        if foot_ik == "plant-lock":
            plant_xy["L"], plant_w["L"] = compute_foot_plant_xy_targets(
                ankle_l_gnd,
                sole_l_gnd,
                fps=fps_out,
                height_thresh_m=recipe.plant_height_thresh_m,
                speed_thresh_mps=recipe.plant_speed_thresh_mps,
                min_plant_frames=recipe.plant_min_frames,
                blend_frames=recipe.plant_blend_frames,
            )
            plant_xy["R"], plant_w["R"] = compute_foot_plant_xy_targets(
                ankle_r_gnd,
                sole_r_gnd,
                fps=fps_out,
                height_thresh_m=recipe.plant_height_thresh_m,
                speed_thresh_mps=recipe.plant_speed_thresh_mps,
                min_plant_frames=recipe.plant_min_frames,
                blend_frames=recipe.plant_blend_frames,
            )

        # Precompute WeaponTrajectoryPlan via shared StrategyRegistry for weapon-2hand mode
        front_hand = recipe.front_hand
        plan: strat.WeaponTrajectoryPlan | None = None
        r_gs = recipe.resolve_r_grip_sign()
        l_gs = recipe.resolve_l_grip_sign()
        if arm_mode == "weapon-2hand":
            kin_in = strat.BodyKinematicsInput(
                C_ch=np.array([tuple(pa["C_ch"]) for pa in p1_arms], dtype=np.float64),
                S_l=np.array([tuple(pa["S_l"]) for pa in p1_arms], dtype=np.float64),
                E_l=np.array([tuple(pa["E_l"]) for pa in p1_arms], dtype=np.float64),
                W_l=np.array([tuple(pa["W_l"]) for pa in p1_arms], dtype=np.float64),
                S_r=np.array([tuple(pa["S_r"]) for pa in p1_arms], dtype=np.float64),
                E_r=np.array([tuple(pa["E_r"]) for pa in p1_arms], dtype=np.float64),
                W_r=np.array([tuple(pa["W_r"]) for pa in p1_arms], dtype=np.float64),
            )
            strategy_fn = reg.get_weapon_strategy(recipe.weapon_strategy)
            plan = strategy_fn(kin_in, cfg_dict, weapon_spec)
            strat.validate_weapon_trajectory_plan(plan, T, strategy_name=recipe.weapon_strategy)
            strat.apply_recipe_plan_overrides(plan, cfg_dict)

            # Optional parametric body-yaw override (e.g. parametric_arc strategy)
            if plan.body_yaws_rad is not None:
                pelvis_share = float(plan.defaults.get("pelvis_share", recipe.resolve_pelvis_share()))
                for t in range(T):
                    by = float(plan.body_yaws_rad[t])
                    Rp = Matrix.Rotation(by * pelvis_share, 3, "Z")
                    sp = by * (1.0 - pelvis_share)
                    Rs1 = Matrix.Rotation(sp * PARAM_ARC_SPINE1_SHARE, 3, "Z")
                    Rs2 = Matrix.Rotation(sp * PARAM_ARC_SPINE2_SHARE, 3, "Z")
                    Rs3 = Matrix.Rotation(sp * PARAM_ARC_SPINE3_SHARE, 3, "Z")
                    brots = dict(sampled_frames[t]["body_rots"])
                    if "hips" in brots:
                        brots["hips"] = Rp @ brots["hips"]
                    if "spine.001" in brots:
                        brots["spine.001"] = Rs1 @ Rp @ brots["spine.001"]
                    if "spine.002" in brots:
                        brots["spine.002"] = Rs2 @ Rs1 @ Rp @ brots["spine.002"]
                    R_upper = Rs3 @ Rs2 @ Rs1 @ Rp
                    for uk in ("spine.003", "clavicle.L", "clavicle.R", "neck", "head"):
                        if uk in brots:
                            brots[uk] = R_upper @ brots[uk]
                    sampled_frames[t]["body_rots"] = brots

            # Auto-vote optimal Yin-Yang grip signs using Pass-2 target geometry if not explicitly set
            if recipe.r_grip_sign is None or recipe.l_grip_sign is None:
                sample_ts = np.linspace(0, T - 1, min(GRIP_VOTE_SAMPLE_COUNT, T), dtype=int)
                for side, gd, explicit_gs in (("R", grip_r, recipe.r_grip_sign), ("L", grip_l, recipe.l_grip_sign)):
                    if explicit_gs is not None or gd is None:
                        continue
                    scores = {}
                    for gs in (+1.0, -1.0):
                        tot = 0.0
                        for t_idx in sample_ts:
                            ti = int(t_idx)
                            pa = p1_arms[ti]
                            sdir = Vector(plan.dirs[ti]).normalized()
                            pole = Vector(plan.poles_r[ti] if side == "R" else plan.poles_l[ti])
                            pole = (
                                pole.normalized()
                                if pole.length > EPS_NORM
                                else Vector((-1.0 if side == "R" else 1.0, GRIP_VOTE_POLE_Y, GRIP_VOTE_POLE_Z)).normalized()
                            )
                            c_ch = pa["C_ch"]
                            S = pa[f"S_{side.lower()}"]
                            if plan.body_yaws_rad is not None:
                                R_by = Matrix.Rotation(float(plan.body_yaws_rad[ti]), 3, "Z")
                                S = c_ch + R_by @ (S - c_ch)
                            if plan.anchor_mode in ("chest_arc", "chest_guard"):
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
                                E = pa[f"E_{side.lower()}"]
                                W = pa[f"W_{side.lower()}"]
                                if plan.body_yaws_rad is not None:
                                    E = c_ch + R_by @ (E - c_ch)
                                    W = c_ch + R_by @ (W - c_ch)
                            _, R_f_w = base.build_v2_arm_frames(S, E, W, pole)
                            ref = Vector((0, 0, 1)) if abs(sdir.z) < GRIP_VOTE_UP_REF_Z_THRESH else Vector((1, 0, 0))
                            u = (ref - sdir * ref.dot(sdir)).normalized()
                            v = sdir.cross(u).normalized()
                            best_c = SENTINEL_COST
                            for k in range(GRIP_VOTE_PALM_SAMPLES):
                                phi = k * (2.0 * math.pi / float(GRIP_VOTE_PALM_SAMPLES))
                                pc = (u * math.cos(phi) + v * math.sin(phi)).normalized()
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

        # Pass 2: Bake clean 60fps Action onto target rig CTRL-* bones with explicit FrameSolverState
        old_act = bpy.data.actions.get(action_name)
        if old_act:
            bpy.data.actions.remove(old_act)
        dst_act = bpy.data.actions.new(name=action_name)
        dst_act.use_fake_user = True
        base.reset_all_ctrl_bones(arm)
        arm.animation_data.action = dst_act

        # Collect all control bones to keyframe
        ctrl_names: list[str] = []
        if root_ctrl:
            ctrl_names.append(root_ctrl)
        for _, _, d_bn in body_pairs:
            if d_bn not in ctrl_names:
                ctrl_names.append(d_bn)
        for side in ("L", "R"):
            if clav_ctrl[side] in arm.pose.bones and clav_ctrl[side] not in ctrl_names:
                ctrl_names.append(clav_ctrl[side])
        if weapon_spec.enabled:
            for wb_bn in (ctrl_weapon_bn, mch_grip_r_bn, mch_grip_l_bn):
                if wb_bn in arm.pose.bones and wb_bn not in ctrl_names:
                    ctrl_names.append(wb_bn)
        for fkey in CANONICAL_FINGER_KEYS:
            f_bn = resolve_target_ctrl_bone(fkey, rig_profile, avail_dst)
            if f_bn and f_bn not in ctrl_names:
                ctrl_names.append(f_bn)

        solver_state = strat.FrameSolverState()
        posture_mods = list(recipe.posture_modifiers)
        posture_set = set(posture_mods)
        custom_posture_mods = [
            (m_name, reg.get_posture_modifier(m_name))
            for m_name in posture_mods
            if m_name not in strat.BUILTIN_POSTURE_MODIFIERS
        ]
        carry_hand = recipe.carry_hand
        carry_rail_pos = recipe.resolve_carry_rail_pos(weapon_spec) if arm_mode == "weapon-carry" else 0.0
        carry_abduction_rad = math.radians(recipe.carry_abduction_deg)
        carry_yaw_deg = recipe.carry_yaw_deg
        carry_pitch_deg = recipe.carry_pitch_deg
        carry_roll_deg = recipe.carry_roll_deg
        carry_min_lateral_m = recipe.carry_min_lateral_m
        prev_carry_palms: dict = {}

        # Precompute smoothed horizontal pelvis heading across clip (invariant to bone rest roll;
        # averages out fast stride pelvic wobble while faithfully following real turns such as 90/180 deg turns!)
        hips_rest_mat = (dmw @ arm.data.bones[hips_ctrl].matrix_local).to_3x3()
        hips_rest_inv = hips_rest_mat.transposed()
        raw_hdg = np.zeros((T, 2), dtype=np.float64)
        for ti in range(T):
            R_h_w = sampled_frames[ti]["body_rots"]["hips"] @ M_align["hips"]
            fwd_v = (R_h_w @ hips_rest_inv) @ Vector((0.0, -1.0, 0.0))
            n_xy = math.hypot(float(fwd_v.x), float(fwd_v.y))
            if n_xy > EPS_NORM:
                raw_hdg[ti] = (float(fwd_v.x) / n_xy, float(fwd_v.y) / n_xy)
            else:
                raw_hdg[ti] = (0.0, -1.0)
        if T >= PELVIS_HEADING_MIN_FRAMES:
            sig_h = PELVIS_HEADING_SMOOTH_SIGMA
            rad_h = int(math.ceil(GAUSSIAN_TRUNCATE_SIGMA * sig_h))
            ks_h = np.arange(-rad_h, rad_h + 1, dtype=np.float64)
            ws_h = np.exp(-0.5 * (ks_h / sig_h) ** 2)
            ws_h /= ws_h.sum()
            sm_hdg = np.zeros_like(raw_hdg)
            loop_h = recipe.loop_seamless
            per_h = max(1, T - 1)
            for ti in range(T):
                acc = np.zeros(2, dtype=np.float64)
                for k_i, w_i in zip(ks_h, ws_h):
                    idx_i = (ti + int(k_i)) % per_h if loop_h else max(0, min(T - 1, ti + int(k_i)))
                    acc += w_i * raw_hdg[idx_i]
                n_a = float(np.linalg.norm(acc))
                sm_hdg[ti] = (acc / n_a) if n_a > EPS_NORM else raw_hdg[ti]
            if loop_h:
                sm_hdg[-1] = sm_hdg[0]
            pelvis_headings = sm_hdg
        else:
            pelvis_headings = raw_hdg
        max_wb_deg = recipe.max_wrist_bend_deg
        s_r_rail = recipe.resolve_s_r_rail(weapon_spec) if arm_mode == "weapon-2hand" else 0.0
        half_w_len = weapon_spec.half_length_m if weapon_spec.enabled else 0.0
        chest_def_bn = rig_profile.resolve_def_bone("chest")
        default_chest_z = (
            (dmw @ arm.data.bones[chest_def_bn].head_local).z
            if chest_def_bn in arm.data.bones
            else hips_rest_w.z + FALLBACK_CHEST_ABOVE_HIPS_M
        )
        w_mid_z_ref = float(np.mean([0.5 * (pa["W_r"].z + pa["W_l"].z) + dz_gnd for pa in p1_arms])) if p1_arms else default_chest_z
        upper_arm_ctrls = {
            side: resolve_target_ctrl_bone(f"upper_arm.{side}", rig_profile, avail_dst) or f"CTRL-upper_arm.{side}"
            for side in ("L", "R")
        }

        for t in range(T):
            sf = sampled_frames[t]
            r_off = Vector((float(root_disp_arr[t, 0]), float(root_disp_arr[t, 1]), float(root_disp_arr[t, 2])))
            h_off = Vector((float(hips_local_arr[t, 0]), float(hips_local_arr[t, 1]), float(hips_local_arr[t, 2])))
            if root_ctrl:
                base.set_pose_bone_world_transform(arm, arm.pose.bones[root_ctrl], root_rest_w + r_off, root_rest_rot)

            h_world = hips_rest_w + r_off + h_off + Vector((0.0, 0.0, dz_gnd))
            base.set_pose_bone_world_transform(
                arm, arm.pose.bones[hips_ctrl], h_world, sf["body_rots"]["hips"] @ M_align["hips"]
            )

            for side in ("L", "R"):
                if clav_ctrl[side] in arm.pose.bones:
                    arm.pose.bones[clav_ctrl[side]].rotation_euler = (0.0, 0.0, 0.0)

            skip_arm_fk = arm_mode in ("ik-hand", "weapon-2hand")
            for ckey, _, d_bn in body_pairs:
                if ckey == "hips" or ckey in clavicle_canonical_joints:
                    continue
                if skip_arm_fk and (ckey.startswith("upper_arm.") or ckey.startswith("forearm.") or ckey.startswith("hand.")):
                    continue
                base.set_pose_bone_world_rot(arm, arm.pose.bones[d_bn], sf["body_rots"][ckey] @ M_align[ckey])

            if not skip_arm_fk:
                for side in ("L", "R"):
                    fa_bn = resolve_target_ctrl_bone(f"forearm.{side}", rig_profile, avail_dst)
                    if fa_bn:
                        arm.pose.bones[fa_bn].rotation_euler.y = 0.0
            bpy.context.view_layer.update()

            # Foot IK: none / ground / plant-lock
            hip_drop = 0.0
            if foot_ik == "ground":
                if recipe.plant_both_feet:
                    for side, fdef in (("L", foot_l_def), ("R", foot_r_def)):
                        cur_a = (dmw @ arm.pose.bones[fdef].head).copy()
                        tgt_a = Vector((cur_a.x, cur_a.y, sole_offsets.get(side, FALLBACK_SOLE_OFFSET_M) + floor_z))
                        _solve_single_foot_2bone_ik(arm, side, tgt_a, 1.0, rig_profile, bpy, Vector, Matrix, base)
                else:
                    for side, fdef in (("L", foot_l_def), ("R", foot_r_def)):
                        cur_a = (dmw @ arm.pose.bones[fdef].head).copy()
                        min_a_z = sole_offsets.get(side, FALLBACK_SOLE_OFFSET_M) + floor_z
                        if cur_a.z < min_a_z:
                            tgt_a = Vector((cur_a.x, cur_a.y, min_a_z))
                            _solve_single_foot_2bone_ik(arm, side, tgt_a, 1.0, rig_profile, bpy, Vector, Matrix, base)
            elif foot_ik == "plant-lock":
                for side, fdef in (("L", foot_l_def), ("R", foot_r_def)):
                    w_p = float(plant_w[side][t])
                    cur_a = (dmw @ arm.pose.bones[fdef].head).copy()
                    min_a_z = sole_offsets.get(side, FALLBACK_SOLE_OFFSET_M) + floor_z
                    if w_p > EPS_NORM:
                        px, py = float(plant_xy[side][t, 0]), float(plant_xy[side][t, 1])
                        tgt_x = cur_a.x * (1.0 - w_p) + px * w_p
                        tgt_y = cur_a.y * (1.0 - w_p) + py * w_p
                        tgt_z = cur_a.z * (1.0 - w_p) + min_a_z * w_p
                        tgt_z = max(tgt_z, min_a_z)
                        _solve_single_foot_2bone_ik(
                            arm, side, Vector((tgt_x, tgt_y, tgt_z)), w_p, rig_profile, bpy, Vector, Matrix, base
                        )
                    elif cur_a.z < min_a_z:
                        _solve_single_foot_2bone_ik(
                            arm,
                            side,
                            Vector((cur_a.x, cur_a.y, min_a_z)),
                            FOOT_FALLBACK_FLATTEN_WEIGHT,
                            rig_profile,
                            bpy,
                            Vector,
                            Matrix,
                            base,
                        )

            # Posture modifiers (pre-arm)
            if "head_forward_gaze" in posture_set:
                _apply_head_forward_gaze_fbx(
                    arm, rig_profile, avail_dst, recipe.head_forward_weight, bpy, Vector, Matrix, base
                )
            for _m_name, m_fn in custom_posture_mods:
                m_fn(
                    arm,
                    {
                        "frame": t,
                        "total_frames": T,
                        "cfg": cfg_dict,
                        "w_air": 0.0,
                        "phase": "pre_arm",
                        "video_weapon_pitch_deg": None,
                        "profile": rig_profile,
                    },
                )

            # Arm Mode Solver (with shared clavicle_mode + auto-clavicle protection)
            saved_auto_cons = base.mute_clavicle_auto_bones(arm, clav_auto) if clavicle_mode != "rig_auto" else []
            clav_rots: dict[str, object] = {}
            arm_solve_ok = False
            if clavicle_mode == "source_2dof":
                r_sp3_src = sf["clav_src_rots"]["spine.003"] @ src_clav_rest["spine.003"].transposed()
                r_clav_src = {
                    side: sf["clav_src_rots"][f"clavicle.{side}"] @ src_clav_rest[f"clavicle.{side}"].transposed()
                    for side in ("L", "R")
                }
            else:
                r_sp3_src = None
                r_clav_src = None
            try:
                if arm_mode == "fk":
                    if clavicle_mode != "rig_auto":
                        clav_rots = base.compute_clavicle_world_targets(
                            arm,
                            clavicle_mode,
                            profile=rig_profile,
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
                    if clavicle_mode != "rig_auto":
                        pre_hand_tgts = {}
                        for side in ("L", "R"):
                            s_sh, _, s_wr = sf["arm_pts"][side]
                            scale = dst_arm_len[side] / src_arm_len[side]
                            u_def = rig_profile.resolve_def_bone(f"upper_arm.{side}")
                            dst_sh_pre = (dmw @ arm.pose.bones[u_def].head).copy()
                            pre_hand_tgts[side] = dst_sh_pre + (s_wr - s_sh) * scale
                        clav_rots = base.compute_clavicle_world_targets(
                            arm,
                            clavicle_mode,
                            profile=rig_profile,
                            R_sp3_bl=r_sp3_src,
                            R_clav_bl_map=r_clav_src,
                            hand_targets_w=pre_hand_tgts,
                            gain=clavicle_gain,
                            elev_limits_deg=clavicle_elev_limits,
                            protract_limits_deg=clavicle_protract_limits,
                        )
                        base.apply_clavicle_world_targets(arm, clav_rots, clav_ctrl)
                    for side, gd in (("L", grip_l), ("R", grip_r)):
                        r_h2f = gd["R_hand_to_forearm_rest"] if gd is not None else _compute_hand_to_forearm_rest(arm, side, rig_profile)
                        if r_h2f is None:
                            raise RuntimeError(
                                f"arm_mode='ik-hand' requires forearm/hand bones for side={side!r} in RigProfile.def_bones."
                            )
                        s_sh, s_el, s_wr = sf["arm_pts"][side]
                        scale = dst_arm_len[side] / src_arm_len[side]
                        u_def = rig_profile.resolve_def_bone(f"upper_arm.{side}")
                        dst_sh = (dmw @ arm.pose.bones[u_def].head).copy()
                        wrist_tgt = dst_sh + (s_wr - s_sh) * scale
                        pole = (s_el - s_sh.lerp(s_wr, 0.5))
                        pole = (
                            pole.normalized()
                            if pole.length > EPS_NORM
                            else Vector((+1.0 if side == "L" else -1.0, GRIP_VOTE_POLE_Y, GRIP_VOTE_POLE_Z)).normalized()
                        )
                        R_hand_des = sf["body_rots"][f"hand.{side}"] @ M_align[f"hand.{side}"]
                        _solve_unarmed_hand_ik(
                            arm,
                            side,
                            wrist_tgt,
                            pole,
                            R_hand_des,
                            {"R_hand_to_forearm_rest": r_h2f},
                            max_wb_deg,
                            rig_profile,
                            bpy,
                            Vector,
                            Quaternion,
                            base,
                        )

                elif arm_mode == "weapon-carry":
                    if clavicle_mode != "rig_auto":
                        clav_rots = base.compute_clavicle_world_targets(
                            arm,
                            clavicle_mode,
                            profile=rig_profile,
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
                    if gd_c is None:
                        raise RuntimeError(f"Could not measure curled grip data for carry_hand={carry_hand!r}")
                    u_bn = resolve_target_ctrl_bone(f"upper_arm.{carry_hand}", rig_profile, avail_dst)
                    f_bn = resolve_target_ctrl_bone(f"forearm.{carry_hand}", rig_profile, avail_dst)
                    h_bn = resolve_target_ctrl_bone(f"hand.{carry_hand}", rig_profile, avail_dst)
                    u_def = rig_profile.resolve_def_bone(f"upper_arm.{carry_hand}")
                    f_def = rig_profile.resolve_def_bone(f"forearm.{carry_hand}")
                    h_def = rig_profile.resolve_def_bone(f"hand.{carry_hand}")

                    s_l_live = dmw @ arm.pose.bones[rig_profile.resolve_def_bone("upper_arm.L")].head
                    s_r_live = dmw @ arm.pose.bones[rig_profile.resolve_def_bone("upper_arm.R")].head
                    v_lr_live = s_l_live - s_r_live
                    cf_live = Vector((v_lr_live.x, v_lr_live.y, 0.0)).cross(Vector((0.0, 0.0, 1.0)))
                    cf_live = cf_live.normalized() if cf_live.length > EPS_NORM else Vector((0.0, -1.0, 0.0))

                    # Gentle outward abduction on carry shoulder around live torso forward so weapon clears thigh/hip
                    if abs(carry_abduction_rad) > EPS_DIST:
                        sgn_ab = +1.0 if carry_hand == "L" else -1.0
                        R_abd = Matrix.Rotation(carry_abduction_rad * sgn_ab, 3, cf_live)
                        R_u_cur = (dmw @ arm.pose.bones[u_def].matrix).to_3x3()
                        base.set_pose_bone_world_rot(arm, arm.pose.bones[u_bn], R_abd @ R_u_cur)
                        bpy.context.view_layer.update()

                    guided_axis = (carry_yaw_deg is not None) or (carry_pitch_deg is not None)
                    explicit_roll = carry_roll_deg is not None
                    use_ik_carry = guided_axis or explicit_roll or (carry_min_lateral_m is not None)
                    roll_val = float(carry_roll_deg) if explicit_roll else 0.0

                    if use_ik_carry:
                        hm_live = dmw @ arm.pose.bones[h_def].matrix
                        grip_tgt_w = (hm_live @ gd_c["grip_ctr_loc"]).copy()

                        # Anchor carry orientation & lateral clearance to smoothed pelvis heading
                        # (tracks 90/180 deg character turns while filtering high-frequency sprint shoulder/pelvis wobble)
                        up_v = Vector((0.0, 0.0, 1.0))
                        heading_fwd = Vector((float(pelvis_headings[t, 0]), float(pelvis_headings[t, 1]), 0.0)).normalized()
                        heading_fwd_np = np.array([heading_fwd.x, heading_fwd.y, 0.0], dtype=np.float64)

                        side_out = heading_fwd.cross(up_v).normalized() if carry_hand == "R" else up_v.cross(heading_fwd).normalized()
                        if carry_min_lateral_m is not None:
                            th_l = dmw @ arm.pose.bones[rig_profile.resolve_def_bone("thigh.L")].head
                            th_r = dmw @ arm.pose.bones[rig_profile.resolve_def_bone("thigh.R")].head
                            pelv_ctr = 0.5 * (th_l + th_r)
                            lat_cur = (grip_tgt_w - pelv_ctr).dot(side_out)
                            if lat_cur < float(carry_min_lateral_m):
                                grip_tgt_w = grip_tgt_w + side_out * (float(carry_min_lateral_m) - lat_cur)

                        def _palm_from_basis(x_b: np.ndarray, _z_b: np.ndarray) -> np.ndarray:
                            p_v = -x_b if carry_hand == "R" else +x_b
                            return p_v / max(float(np.linalg.norm(p_v)), EPS_AXIS)

                        if guided_axis:
                            yaw_val = float(carry_yaw_deg or 0.0)
                            pitch_val = float(carry_pitch_deg or 0.0)
                            y_rad_c = math.radians(yaw_val)
                            left_h_np = np.cross(np.array([0.0, 0.0, 1.0]), heading_fwd_np)
                            carry_horiz_np = math.cos(y_rad_c) * heading_fwd_np + math.sin(y_rad_c) * left_h_np
                            s_ax_np, x_st_np, z_st_np, pref_palm_np = strat.compute_carry_weapon_frame(
                                heading_fwd_np,
                                yaw_deg=yaw_val,
                                pitch_deg=pitch_val,
                                roll_deg=roll_val,
                                carry_hand=carry_hand,
                            )
                        else:
                            carry_horiz_np = heading_fwd_np.copy()
                            s_raw = (hm_live.to_3x3() @ gd_c["staff_ax_loc"]).normalized()
                            s_ax_np = np.array([s_raw.x, s_raw.y, s_raw.z], dtype=np.float64)
                            x_st_np, s_ax_np, z_st_np = strat.build_weapon_basis_with_roll(
                                s_ax_np, roll_deg=roll_val, fallback_fwd=carry_horiz_np
                            )
                            pref_palm_np = _palm_from_basis(x_st_np, z_st_np)

                        carry_gs = (
                            (recipe.r_grip_sign if recipe.r_grip_sign is not None else 1.0)
                            if carry_hand == "R"
                            else (recipe.l_grip_sign if recipe.l_grip_sign is not None else 1.0)
                        )
                        if recipe.carry_flip_axis:
                            s_ax_np = -s_ax_np
                            carry_horiz_np = -carry_horiz_np
                            carry_gs = -carry_gs
                            x_st_np, s_ax_np, z_st_np = strat.build_weapon_basis_with_roll(
                                s_ax_np, roll_deg=roll_val, fallback_fwd=carry_horiz_np
                            )
                            pref_palm_np = _palm_from_basis(x_st_np, z_st_np)

                        def _apply_floor_clamp_if_needed(
                            anchor_w: Vector,
                            s_cur: np.ndarray,
                            x_cur: np.ndarray,
                            z_cur: np.ndarray,
                            p_cur: np.ndarray,
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
                            if "weapon_floor_clamp" not in posture_set:
                                return s_cur, x_cur, z_cur, p_cur, False
                            s_cl = strat.clamp_weapon_axis_floor_np(
                                np.array([anchor_w.x, anchor_w.y, anchor_w.z]),
                                s_cur,
                                carry_rail_pos,
                                half_w_len,
                                recipe.weapon_floor_z,
                            )
                            if float(np.linalg.norm(s_cl - s_cur)) <= EPS_QUAT:
                                return s_cur, x_cur, z_cur, p_cur, False
                            x_cl, s_cl_u, z_cl = strat.build_weapon_basis_with_roll(
                                s_cl, roll_deg=roll_val, fallback_fwd=carry_horiz_np
                            )
                            return s_cl_u, x_cl, z_cl, _palm_from_basis(x_cl, z_cl), True

                        s_ax_np, x_st_np, z_st_np, pref_palm_np, _ = _apply_floor_clamp_if_needed(
                            grip_tgt_w, s_ax_np, x_st_np, z_st_np, pref_palm_np
                        )

                        s_ax = Vector((float(s_ax_np[0]), float(s_ax_np[1]), float(s_ax_np[2]))).normalized()
                        x_st = Vector((float(x_st_np[0]), float(x_st_np[1]), float(x_st_np[2]))).normalized()
                        z_st = Vector((float(z_st_np[0]), float(z_st_np[1]), float(z_st_np[2]))).normalized()
                        pref_palm_w = Vector((float(pref_palm_np[0]), float(pref_palm_np[1]), float(pref_palm_np[2]))).normalized()
                        pole_c = (
                            side_out * CARRY_POLE_SIDE_WEIGHT
                            - heading_fwd * CARRY_POLE_BACK_WEIGHT
                            - up_v * CARRY_POLE_DOWN_WEIGHT
                        ).normalized()

                        if f_bn:
                            arm.pose.bones[f_bn].rotation_euler.y = 0.0

                        # Lock palm orientation to pref_palm_w when carry_roll_deg is explicitly specified so the
                        # gripping hand and weapon roll rigidly together (0 deg weapon-in-fist slip); widen elbow
                        # swivel so forearm/elbow naturally accommodate blade-edge / palm roll.
                        ik_swivel = CARRY_IK_SWIVEL_ROLL_LOCK_DEG if explicit_roll else CARRY_IK_SWIVEL_FREE_DEG
                        ik_palm_w = CARRY_IK_PALM_WEIGHT_ROLL_LOCK if explicit_roll else CARRY_IK_PALM_WEIGHT_FREE

                        def _solve_carry(tgt_w: Vector, sax_v: Vector, pref_p: Vector):
                            return base.solve_arm_on_staff_closed_loop(
                                arm,
                                carry_hand,
                                tgt_w,
                                sax_v,
                                gd_c,
                                pole_c,
                                grip_sign=carry_gs,
                                pref_palm_w=pref_p,
                                prev_palm_w=prev_carry_palms.get("palm"),
                                prev_pole_w=prev_carry_palms.get("pole"),
                                lock_palm=explicit_roll,
                                max_swivel_deg=ik_swivel,
                                palm_weight=ik_palm_w,
                                tw_free_deg=CARRY_IK_TW_FREE_DEG,
                            )

                        # Smooth biomechanical wrist-guard in the sagittal (heading_fwd, up) plane — strictly
                        # orthogonal to side_out so carry_min_lateral_m is preserved for ANY carry_yaw_deg.
                        has_prev = "shift_h" in prev_carry_palms
                        prev_shift_h = float(prev_carry_palms.get("shift_h", 0.0))
                        prev_shift_z = float(prev_carry_palms.get("shift_z", 0.0))
                        cand_tgt = grip_tgt_w + heading_fwd * prev_shift_h + up_v * prev_shift_z
                        palm_out, pole_out, wb_out, _ = _solve_carry(cand_tgt, s_ax, pref_palm_w)
                        best_sh, best_sz = prev_shift_h, prev_shift_z
                        if (
                            wb_out > max_wb_deg
                            or abs(prev_shift_h) > CARRY_SHIFT_TRIGGER_M
                            or abs(prev_shift_z) > CARRY_SHIFT_TRIGGER_M
                        ):
                            best_cand = (wb_out, math.hypot(prev_shift_h, prev_shift_z), prev_shift_h, prev_shift_z, palm_out, pole_out)
                            for dh, dz in CARRY_WRIST_GUARD_CAND_OFFSETS_M:
                                if abs(dh - prev_shift_h) < EPS_NORM and abs(dz - prev_shift_z) < EPS_NORM:
                                    continue
                                p_t, pl_t, wb_t, _ = _solve_carry(
                                    grip_tgt_w + heading_fwd * dh + up_v * dz, s_ax, pref_palm_w
                                )
                                mag = math.hypot(dh, dz)
                                cand = (wb_t, mag, dh, dz, p_t, pl_t)
                                cur_ok = best_cand[0] <= max_wb_deg
                                new_ok = wb_t <= max_wb_deg
                                if (new_ok and not cur_ok) or (new_ok and cur_ok and mag < best_cand[1]):
                                    best_cand = cand
                                elif (not cur_ok) and (not new_ok) and wb_t < best_cand[0]:
                                    best_cand = cand
                            if has_prev:
                                best_sh = prev_shift_h + max(
                                    -CARRY_WRIST_GUARD_MAX_STEP_M,
                                    min(CARRY_WRIST_GUARD_MAX_STEP_M, best_cand[2] - prev_shift_h),
                                )
                                best_sz = prev_shift_z + max(
                                    -CARRY_WRIST_GUARD_MAX_STEP_M,
                                    min(CARRY_WRIST_GUARD_MAX_STEP_M, best_cand[3] - prev_shift_z),
                                )
                            else:
                                best_sh, best_sz = best_cand[2], best_cand[3]
                            final_tgt = grip_tgt_w + heading_fwd * best_sh + up_v * best_sz
                            palm_out, pole_out, _, _ = _solve_carry(final_tgt, s_ax, pref_palm_w)

                        # Re-check weapon_floor_clamp at final solved grip position (e.g. if wrist-guard lowered hand)
                        grip_ctr_w = (dmw @ arm.pose.bones[h_def].matrix) @ gd_c["grip_ctr_loc"]
                        s_ax_np, x_st_np, z_st_np, pref_palm_np, clamped_post = _apply_floor_clamp_if_needed(
                            grip_ctr_w, s_ax_np, x_st_np, z_st_np, pref_palm_np
                        )
                        if clamped_post:
                            s_ax = Vector((float(s_ax_np[0]), float(s_ax_np[1]), float(s_ax_np[2]))).normalized()
                            x_st = Vector((float(x_st_np[0]), float(x_st_np[1]), float(x_st_np[2]))).normalized()
                            z_st = Vector((float(z_st_np[0]), float(z_st_np[1]), float(z_st_np[2]))).normalized()
                            pref_palm_w = Vector((float(pref_palm_np[0]), float(pref_palm_np[1]), float(pref_palm_np[2]))).normalized()
                            palm_out, pole_out, _, _ = _solve_carry(grip_ctr_w, s_ax, pref_palm_w)
                            grip_ctr_w = (dmw @ arm.pose.bones[h_def].matrix) @ gd_c["grip_ctr_loc"]

                        prev_carry_palms["shift_h"] = best_sh
                        prev_carry_palms["shift_z"] = best_sz
                        prev_carry_palms["palm"] = palm_out
                        prev_carry_palms["pole"] = pole_out

                        # Keep weapon roll rigidly coupled to live gripping hand (zero weapon-in-fist slip):
                        # when carry_roll_deg is explicit, lock_palm=True aligns live_palm_w with pref_palm_w
                        # and R_staff_w matches exact roll_val; when roll is free, derive roll from live palm.
                        if not explicit_roll:
                            live_palm_w = (dmw @ arm.pose.bones[h_def].matrix).to_3x3() @ gd_c.get(
                                "true_palm_n_loc", gd_c["palm_n_loc"]
                            )
                            p_perp = live_palm_w - s_ax * live_palm_w.dot(s_ax)
                            if p_perp.length > EPS_NORM:
                                p_perp.normalize()
                                x_st = (-p_perp if carry_hand == "R" else p_perp).normalized()
                                z_st = x_st.cross(s_ax).normalized()
                        R_staff_w = Matrix((x_st, s_ax, z_st)).transposed()
                    else:
                        # Default hand-follow carry: clamp carry wrist bend cleanly relative to forearm
                        R_f_cur = (dmw @ arm.pose.bones[f_def].matrix).to_3x3()
                        R_h_cur = (dmw @ arm.pose.bones[h_def].matrix).to_3x3()
                        R_h_safe = _clamp_wrist_world_rot(
                            R_f_cur, R_h_cur, gd_c["R_hand_to_forearm_rest"], max_wb_deg, Quaternion
                        )
                        base.set_pose_bone_world_rot(arm, arm.pose.bones[h_bn], R_h_safe)
                        if f_bn:
                            arm.pose.bones[f_bn].rotation_euler.y = 0.0
                        bpy.context.view_layer.update()

                        # Drive CTRL-weapon directly from live hand grip cavity (0.00mm grip error!)
                        hm_live = dmw @ arm.pose.bones[h_def].matrix
                        grip_ctr_w = hm_live @ gd_c["grip_ctr_loc"]
                        s_ax = (hm_live.to_3x3() @ gd_c["staff_ax_loc"]).normalized()
                        if recipe.carry_flip_axis:
                            s_ax = -s_ax
                        s_ax_np = np.array([s_ax.x, s_ax.y, s_ax.z], dtype=np.float64)
                        if "weapon_floor_clamp" in posture_set:
                            s_ax_np = strat.clamp_weapon_axis_floor_np(
                                np.array([grip_ctr_w.x, grip_ctr_w.y, grip_ctr_w.z]),
                                s_ax_np,
                                carry_rail_pos,
                                half_w_len,
                                recipe.weapon_floor_z,
                            )
                        cf_np = np.array([cf_live.x, cf_live.y, 0.0], dtype=np.float64)
                        x_st_np, s_ax_np, z_st_np = strat.build_weapon_basis_with_roll(
                            s_ax_np, roll_deg=0.0, fallback_fwd=cf_np
                        )
                        s_ax = Vector((float(s_ax_np[0]), float(s_ax_np[1]), float(s_ax_np[2]))).normalized()
                        x_st = Vector((float(x_st_np[0]), float(x_st_np[1]), float(x_st_np[2]))).normalized()
                        z_st = Vector((float(z_st_np[0]), float(z_st_np[1]), float(z_st_np[2]))).normalized()
                        R_staff_w = Matrix((x_st, s_ax, z_st)).transposed()

                    C_staff = grip_ctr_w - s_ax * carry_rail_pos
                    base.set_pose_bone_world_transform(arm, arm.pose.bones[ctrl_weapon_bn], C_staff, R_staff_w)
                    if carry_hand == "R":
                        if mch_grip_r_bn in arm.pose.bones:
                            arm.pose.bones[mch_grip_r_bn].location = Vector((0.0, carry_rail_pos, 0.0))
                        if mch_grip_l_bn in arm.pose.bones:
                            # Park unused MCH-grip.L at rail offset (carry_rail_pos + grip_l_rest_y) -> local Y = carry_rail_pos
                            arm.pose.bones[mch_grip_l_bn].location = Vector((0.0, carry_rail_pos, 0.0))
                    else:
                        if mch_grip_l_bn in arm.pose.bones:
                            arm.pose.bones[mch_grip_l_bn].location = Vector((0.0, carry_rail_pos - grip_l_rest_y, 0.0))
                        if mch_grip_r_bn in arm.pose.bones:
                            # Park unused MCH-grip.R at rail offset (carry_rail_pos - grip_l_rest_y)
                            arm.pose.bones[mch_grip_r_bn].location = Vector((0.0, carry_rail_pos - grip_l_rest_y, 0.0))
                    bpy.context.view_layer.update()

                elif arm_mode == "weapon-2hand" and plan is not None:
                    if grip_r is None or grip_l is None:
                        raise RuntimeError("arm_mode='weapon-2hand' requires curled grip measurements for both hands.")
                    pa = p1_arms[t]
                    sdir = Vector(plan.dirs[t]).normalized()
                    sep = float(plan.seps[t])
                    pole_r = Vector(plan.poles_r[t])
                    pole_r = (
                        pole_r.normalized()
                        if pole_r.length > EPS_NORM
                        else Vector((-TWO_HAND_FALLBACK_POLE_X, TWO_HAND_FALLBACK_POLE_Y, TWO_HAND_FALLBACK_POLE_Z)).normalized()
                    )
                    pole_l = Vector(plan.poles_l[t])
                    pole_l = (
                        pole_l.normalized()
                        if pole_l.length > EPS_NORM
                        else Vector((+TWO_HAND_FALLBACK_POLE_X, TWO_HAND_FALLBACK_POLE_Y, TWO_HAND_FALLBACK_POLE_Z)).normalized()
                    )

                    z_shift = Vector((0.0, 0.0, dz_gnd - hip_drop))
                    if plan.anchor_mode == "custom" and plan.custom_anchors is not None:
                        r_tgt = Vector(plan.custom_anchors[t]) + z_shift
                    elif plan.anchor_mode == "chest_arc":
                        c_ch = (dmw @ arm.pose.bones[chest_def_bn].head).copy()
                        cf = Vector(plan.chest_fwds[t]).normalized()
                        arc_r = recipe.resolve_arc_radius(plan.defaults)
                        w_mid_z = 0.5 * (pa["W_r"].z + pa["W_l"].z) + dz_gnd - hip_drop
                        arc_z = recipe.resolve_arc_z(default_chest_z) + r_off.z
                        z_blend = recipe.resolve_plane_z_blend(plan.defaults, anchor_mode="chest_arc")
                        grip_mid = Vector((c_ch.x + cf.x * arc_r, c_ch.y + cf.y * arc_r, w_mid_z * (1.0 - z_blend) + arc_z * z_blend))
                        r_tgt = (grip_mid - sdir * (sep * 0.5)) if front_hand == "L" else (grip_mid + sdir * (sep * 0.5))
                    elif plan.anchor_mode == "chest_guard":
                        c_ch = (dmw @ arm.pose.bones[chest_def_bn].head).copy()
                        cf = Vector(plan.chest_fwds[t]).normalized()
                        guard_dist = recipe.resolve_guard_dist_m(plan.defaults)
                        guard_z = recipe.resolve_guard_z_m(default_chest_z) + r_off.z
                        breath_dz = (0.5 * (pa["W_r"].z + pa["W_l"].z) + dz_gnd) - w_mid_z_ref
                        guard_x_off = recipe.resolve_guard_x_offset_m()
                        grip_mid = Vector((c_ch.x + cf.x * guard_dist + guard_x_off, c_ch.y + cf.y * guard_dist, guard_z + breath_dz))
                        r_tgt = (grip_mid - sdir * (sep * 0.5)) if front_hand == "L" else (grip_mid + sdir * (sep * 0.5))
                    else:
                        is_midpoint = plan.anchor_mode != "wrist_r"
                        anchor = (pa["W_r"].lerp(pa["W_l"], 0.5) if is_midpoint else pa["W_r"]) + z_shift
                        if recipe.plane_z is not None:
                            pz_blend = recipe.resolve_plane_z_blend(plan.defaults, anchor_mode=plan.anchor_mode)
                            anchor.z = anchor.z * (1.0 - pz_blend) + (recipe.plane_z + r_off.z) * pz_blend
                        if is_midpoint:
                            r_tgt = (anchor - sdir * (sep * 0.5)) if front_hand == "L" else (anchor + sdir * (sep * 0.5))
                        else:
                            r_tgt = anchor

                    if recipe.s_l_rail_fixed is not None:
                        s_l_t = recipe.s_l_rail_fixed
                        s_r_t = (s_l_t - sep) if front_hand == "L" else (s_l_t + sep)
                    else:
                        s_r_t = s_r_rail
                        s_l_t = (s_r_rail + sep) if front_hand == "L" else (s_r_rail - sep)

                    l_reach = recipe.resolve_l_reach_ratio(plan.defaults)

                    if clavicle_mode != "rig_auto":
                        l_tgt_approx = r_tgt - sdir * sep if front_hand == "R" else r_tgt + sdir * sep
                        clav_rots = base.compute_clavicle_world_targets(
                            arm,
                            clavicle_mode,
                            profile=rig_profile,
                            R_sp3_bl=r_sp3_src,
                            R_clav_bl_map=r_clav_src,
                            hand_targets_w={"R": r_tgt, "L": l_tgt_approx},
                            gain=clavicle_gain,
                            elev_limits_deg=clavicle_elev_limits,
                            protract_limits_deg=clavicle_protract_limits,
                        )
                        base.apply_clavicle_world_targets(arm, clav_rots, clav_ctrl)

                    pref_r_p = None
                    pref_l_p = None
                    if custom_posture_mods:
                        solve_inputs = {
                            "r_tgt": r_tgt.copy(),
                            "sep": sep,
                            "sdir": sdir.copy(),
                            "front_hand": front_hand,
                            "pole_r": pole_r.copy(),
                            "pole_l": pole_l.copy(),
                            "pref_r_p": None,
                            "pref_l_p": None,
                            "s_r_rail": s_r_t,
                            "s_l_rail": s_l_t,
                        }
                        prev_sep, prev_sr, prev_sl = sep, s_r_t, s_l_t
                        for m_name, m_fn in custom_posture_mods:
                            m_fn(
                                arm,
                                {
                                    "frame": t,
                                    "total_frames": T,
                                    "cfg": cfg_dict,
                                    "w_air": 0.0,
                                    "phase": "pre_weapon_solve",
                                    "video_weapon_pitch_deg": None,
                                    "profile": rig_profile,
                                    "solve": solve_inputs,
                                },
                            )
                            validated = strat.validate_pre_weapon_solve_inputs(solve_inputs, modifier_name=m_name)
                            solve_inputs["r_tgt"] = Vector(validated["r_tgt"])
                            solve_inputs["sep"] = validated["sep"]
                            solve_inputs["sdir"] = Vector(validated["sdir"])
                            solve_inputs["pole_r"] = Vector(validated["pole_r"])
                            solve_inputs["pole_l"] = Vector(validated["pole_l"])
                            solve_inputs["pref_r_p"] = (
                                Vector(validated["pref_r_p"]) if validated["pref_r_p"] is not None else None
                            )
                            solve_inputs["pref_l_p"] = (
                                Vector(validated["pref_l_p"]) if validated["pref_l_p"] is not None else None
                            )
                            solve_inputs["s_r_rail"] = validated["s_r_rail"]
                            solve_inputs["s_l_rail"] = validated["s_l_rail"]
                        r_tgt = solve_inputs["r_tgt"]
                        sep = solve_inputs["sep"]
                        sdir = solve_inputs["sdir"]
                        pole_r = solve_inputs["pole_r"]
                        pole_l = solve_inputs["pole_l"]
                        pref_r_p = solve_inputs["pref_r_p"]
                        pref_l_p = solve_inputs["pref_l_p"]
                        if (
                            sep != prev_sep
                            and solve_inputs["s_r_rail"] == prev_sr
                            and solve_inputs["s_l_rail"] == prev_sl
                        ):
                            if recipe.s_l_rail_fixed is not None:
                                s_l_t = recipe.s_l_rail_fixed
                                s_r_t = (s_l_t - sep) if front_hand == "L" else (s_l_t + sep)
                            else:
                                s_r_t = s_r_rail
                                s_l_t = (s_r_rail + sep) if front_hand == "L" else (s_r_rail - sep)
                        else:
                            s_r_t = solve_inputs["s_r_rail"]
                            s_l_t = solve_inputs["s_l_rail"]

                    if "weapon_floor_clamp" in posture_set:
                        sdir_np = strat.clamp_weapon_axis_floor_np(
                            np.array([r_tgt.x, r_tgt.y, r_tgt.z]),
                            np.array([sdir.x, sdir.y, sdir.z]),
                            s_r_t,
                            half_w_len,
                            recipe.weapon_floor_z,
                        )
                        sdir = Vector((float(sdir_np[0]), float(sdir_np[1]), float(sdir_np[2]))).normalized()

                    base.place_weapon_and_solve_hands(
                        arm,
                        r_tgt,
                        sdir,
                        s_r_t,
                        s_l_t,
                        grip_r,
                        grip_l,
                        pole_r,
                        pole_l,
                        two_handed=True,
                        r_grip_sign=r_gs,
                        l_grip_sign=l_gs,
                        prev_palms=solver_state.prev_palms,
                        pref_r_palm=pref_r_p,
                        pref_l_palm=pref_l_p,
                        palm_weight=pol.solver.palm_weight_no_obs,
                        tw_free_deg=pol.solver.tw_free_deg_no_obs,
                        max_swivel_deg=TWO_HAND_MAX_SWIVEL_DEG,
                        l_reach_ratio=l_reach,
                        ctrl_weapon_bone=ctrl_weapon_bn,
                        mch_grip_r_bone=mch_grip_r_bn,
                        mch_grip_l_bone=mch_grip_l_bn,
                        grip_l_rest_offset_y=grip_l_rest_y,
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

            # Fingers: 30-bone retarget OR configurable presets
            if finger_mode == "retarget":
                for d_bn, R_loc in sf["finger_locals"].items():
                    pb_f = arm.pose.bones.get(d_bn)
                    if pb_f is not None:
                        pb_f.rotation_mode = "XYZ"
                        pb_f.rotation_euler = R_loc.to_euler("XYZ", pb_f.rotation_euler)
            else:
                base.set_hand_pose_preset(arm, "R", recipe.r_preset)
                base.set_hand_pose_preset(arm, "L", recipe.l_preset)

            # Custom downstream --plugin posture modifiers (post-arm)
            for _m_name, m_fn in custom_posture_mods:
                m_fn(
                    arm,
                    {
                        "frame": t,
                        "total_frames": T,
                        "cfg": cfg_dict,
                        "w_air": 0.0,
                        "phase": "post_arm",
                        "video_weapon_pitch_deg": None,
                        "profile": rig_profile,
                    },
                )

            bpy.context.view_layer.update()
            base.keyframe_ctrl_bones(arm, ctrl_names, t + 1, solver_state.prev_eul)

        if recipe.loop_seamless:
            _apply_seamless_loop_blend(
                dst_act,
                recipe.loop_blend_frames,
                root_motion=root_motion,
                root_ctrl=root_ctrl,
                hips_ctrl=hips_ctrl,
            )
        _set_action_linear_interpolation(dst_act)
        arm.animation_data.action = None

        report = evaluate_fbx_action(arm, action_name, recipe, rig_profile, sole_offsets, grip_r, grip_l)
        print(
            f"[FBX->RIG] Built `{action_name}` ({T}f @ {fps_out:.0f}fps, src={src_fps:.0f}fps, "
            f"yaw={yaw_deg:+.0f}°, arm={arm_mode}, clavicle={clavicle_mode}, fingers={finger_mode}, "
            f"root={root_motion}, foot_ik={foot_ik})",
            flush=True,
        )
        succeeded = True
        return dst_act, report
    finally:
        # Remove all temporary imported FBX datablocks so target .blend remains spotless
        for obj in [o for o in bpy.data.objects if o not in before_objs]:
            bpy.data.objects.remove(obj, do_unlink=True)
        for m in [m for m in bpy.data.meshes if m not in before_meshes]:
            bpy.data.meshes.remove(m, do_unlink=True)
        for a in [a for a in bpy.data.armatures if a not in before_arms]:
            bpy.data.armatures.remove(a, do_unlink=True)
        for mat in [m for m in bpy.data.materials if m not in before_mats]:
            bpy.data.materials.remove(mat, do_unlink=True)
        for img in [i for i in bpy.data.images if i not in before_imgs]:
            bpy.data.images.remove(img, do_unlink=True)
        for cam in [c for c in bpy.data.cameras if c not in before_cams]:
            bpy.data.cameras.remove(cam, do_unlink=True)
        for lgt in [l for l in bpy.data.lights if l not in before_lights]:
            bpy.data.lights.remove(lgt, do_unlink=True)
        for act_tmp in [a for a in bpy.data.actions if a not in before_acts and (not succeeded or a.name != action_name)]:
            bpy.data.actions.remove(act_tmp, do_unlink=True)
        if not succeeded:
            scene.render.fps = prev_fps
            scene.render.fps_base = prev_fps_base


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="BYOMocap Generic FBX / Mixamo Humanoid Retargeter")
    ap.add_argument("--blend-in", required=True, help="Input rigged character .blend file")
    ap.add_argument("--rig-profile", required=True, help="Required target RigProfile JSON (configs/rig_profiles/*.json or configs/examples/rig_profiles/*.example.json)")
    ap.add_argument("--source-profile", default="", help="Optional SourceProfile JSON (default: mixamo_humanoid.json)")
    ap.add_argument("--policy", action="append", default=[], help="Optional HumanoidRetargetPolicy JSON override(s) layered on SSOT before ActionRecipe/CLI flags")
    ap.add_argument("--contract-pack", action="append", default=[], help="Optional Gate-4 contract JSON file(s) (single contract or named pack) registered before recipe parsing")
    ap.add_argument("--plugin", action="append", default=[], help="Optional StrategyPlugin .py path registering custom strategies/contracts")
    ap.add_argument("--config", default="", help="Batch ActionRecipe JSON (single dict or list of dicts); mutually exclusive with --fbx")
    ap.add_argument("--action-filter", default="", help="Optional comma-separated action names or tags to process from --config")

    # Single-FBX CLI mode options
    ap.add_argument("--fbx", default="", help="Single input .fbx clip path; mutually exclusive with --config")
    ap.add_argument("--action-name", default="", help="Action name for single --fbx mode (defaults to FBX stem)")
    ap.add_argument("--arm-mode", default="fk", choices=VALID_ARM_MODES, help="Arm retargeting mode")
    ap.add_argument("--finger-mode", default="retarget", choices=VALID_FINGER_MODES, help="Finger retargeting mode (30-bone retarget or preset)")
    ap.add_argument("--root-motion", default="in-place", choices=VALID_ROOT_MOTION_MODES, help="Root motion projection mode")
    ap.add_argument("--foot-ik", default="ground", choices=VALID_FOOT_IK_MODES, help="Foot IK grounding / stance plant lock mode")
    ap.add_argument("--fps-out", type=float, default=None, help="Target output frame rate (defaults to policy solver.default_fps_out, 60)")
    ap.add_argument("--yaw-deg", type=float, default=None, help="Optional manual Z-yaw override (degrees); auto-detected if omitted")
    ap.add_argument("--carry-hand", default=cs.DEFAULT_CARRY_HAND, choices=("L", "R"), help="Hand carrying weapon in --arm-mode weapon-carry")
    ap.add_argument(
        "--carry-yaw-deg",
        type=float,
        default=None,
        help="Optional target weapon carry yaw (deg relative to smoothed pelvis heading) for IK-guided weapon-carry",
    )
    ap.add_argument(
        "--carry-pitch-deg",
        type=float,
        default=None,
        help="Optional target weapon carry pitch (deg above horizontal) for IK-guided weapon-carry",
    )
    ap.add_argument(
        "--carry-roll-deg",
        type=float,
        default=None,
        help="Optional axial roll (deg around weapon +Y shaft) for blade-edge / palm orientation in weapon-carry",
    )
    ap.add_argument(
        "--carry-min-lateral-m",
        type=float,
        default=None,
        help="Optional minimum outward lateral clearance (meters) of carry grip from pelvis centerline",
    )
    ap.add_argument("--front-hand", default=cs.DEFAULT_FRONT_HAND, choices=("L", "R"), help="Front hand along weapon axis in --arm-mode weapon-2hand")
    ap.add_argument(
        "--weapon-strategy",
        default="wrist_diff",
        help="Registered weapon_strategy for --arm-mode weapon-2hand (built-ins: wrist_diff, planar_fit, hand_faithful, linear_thrust, torso_whip, body_radial_sweep, diagonal_guard, sagittal_cleave, parametric_arc; or custom --plugin strategy)",
    )
    ap.add_argument(
        "--r-preset",
        default="",
        help=f"Right hand preset when --finger-mode preset ({', '.join(VALID_HAND_PRESETS)}; mode-aware default if omitted)",
    )
    ap.add_argument(
        "--l-preset",
        default="",
        help=f"Left hand preset when --finger-mode preset ({', '.join(VALID_HAND_PRESETS)}; mode-aware default if omitted)",
    )
    ap.add_argument("--loop-seamless", action="store_true", help="Blend tail frames to match frame 0 for seamless looping")
    ap.add_argument(
        "--clavicle-mode",
        default=None,
        choices=VALID_CLAVICLE_MODES,
        help="Declarative clavicle control strategy (rig_auto | ik_elevate | source_2dof; defaults to policy clavicle.mode)",
    )
    ap.add_argument("--plant-both-feet", action="store_true", help="Pin both feet to floor on every frame when --foot-ik ground")

    # Save / Export / Telemetry options (matches retarget_coupled_ik.py contract)
    ap.add_argument("--blend-out", default="", help="Optional output .blend path (defaults to in-place if --save)")
    ap.add_argument("--save", action="store_true", help="Save .blend with baked actions")
    ap.add_argument("--anims-out", default="", help="Recommended animation-only .glb output path (0 meshes, pure DEF-* 60fps clips)")
    ap.add_argument("--export-glb-dir", default="", help="Optional output dir exporting both model and animation .glb files")
    ap.add_argument("--eval-dir", default="", help="Optional directory to write per-action JSON telemetry reports")
    ap.add_argument("--run-gate4", action="store_true", help="Also run validate_motion.evaluate_action with the recipe's Gate4Contract (or mode-aware default)")
    ap.add_argument(
        "--strict-gate4",
        action="store_true",
        help="Implies --run-gate4; abort with exit code 1 before writing .glb/.blend outputs if any clip fails Gate-4 OVERALL_HARD_PASS",
    )
    ap.add_argument("--tag", default="fbx", help="Telemetry file prefix tag")
    return ap


def _load_clip_configs_from_args(
    args: argparse.Namespace,
    ap: argparse.ArgumentParser,
    registry: strat.StrategyRegistry | None = None,
    base_policy: cs.HumanoidRetargetPolicy | None = None,
) -> list[cs.FbxActionRecipe]:
    has_cfg = bool(args.config.strip())
    has_fbx = bool(args.fbx.strip())
    if has_cfg == has_fbx:
        ap.error("Provide exactly one of --config or --fbx.")
    if args.anims_out.strip() and args.export_glb_dir.strip():
        ap.error("--anims-out and --export-glb-dir are mutually exclusive; choose one export mode.")

    if has_cfg:
        cfg_path = Path(args.config).resolve()
        cfg_dir = cfg_path.parent
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfgs = [raw] if isinstance(raw, dict) else list(raw)
        if args.action_filter.strip():
            allow = {s.strip() for s in args.action_filter.split(",") if s.strip()}
            cfgs = [c for c in cfgs if c.get("action") in allow or c.get("tag") in allow]
            if not cfgs:
                ap.error(f"No clip config matched --action-filter={args.action_filter!r}")
        normalized: list[cs.FbxActionRecipe] = []
        for c in cfgs:
            item_raw = dict(c)
            if isinstance(item_raw.get("fbx"), str) and item_raw["fbx"].strip():
                item_raw["fbx"] = resolve_config_relative_path(item_raw["fbx"], cfg_dir)
            if isinstance(item_raw.get("source_profile"), str) and item_raw["source_profile"].strip():
                item_raw["source_profile"] = resolve_config_relative_path(item_raw["source_profile"], cfg_dir)
            if args.fps_out is not None:
                item_raw["fps_out"] = args.fps_out
            if args.clavicle_mode is not None:
                item_raw["clavicle_mode"] = args.clavicle_mode
                if args.clavicle_mode != "source_2dof":
                    for k_clav in cs.CLAVICLE_SOURCE_2DOF_PARAM_KEYS:
                        item_raw.pop(k_clav, None)
            recipe = strat.parse_action_recipe(
                item_raw,
                solver="fbx",
                registry=registry,
                base_policy=base_policy,
                recipe_dir=cfg_dir,
            )
            assert isinstance(recipe, cs.FbxActionRecipe)
            normalized.append(recipe)
        if (args.anims_out.strip() or args.export_glb_dir.strip()) and len({int(round(r.fps_out)) for r in normalized}) > 1:
            ap.error("All clips in a single batch GLB export must share the same fps_out.")
        return normalized

    single: dict[str, Any] = {
        "fbx": args.fbx.strip(),
        "action": args.action_name.strip() or Path(args.fbx.strip()).stem,
        "arm_mode": args.arm_mode,
        "finger_mode": args.finger_mode,
        "root_motion": args.root_motion,
        "foot_ik": args.foot_ik,
        "carry_hand": args.carry_hand,
        "front_hand": args.front_hand,
        "weapon_strategy": args.weapon_strategy,
        "loop_seamless": bool(args.loop_seamless),
        "plant_both_feet": bool(args.plant_both_feet),
    }
    if args.fps_out is not None:
        single["fps_out"] = args.fps_out
    if args.clavicle_mode is not None:
        single["clavicle_mode"] = args.clavicle_mode
    if args.r_preset.strip():
        single["r_preset"] = args.r_preset.strip()
    if args.l_preset.strip():
        single["l_preset"] = args.l_preset.strip()
    if args.yaw_deg is not None:
        single["yaw_deg"] = args.yaw_deg
    if args.carry_yaw_deg is not None:
        single["carry_yaw_deg"] = args.carry_yaw_deg
    if args.carry_pitch_deg is not None:
        single["carry_pitch_deg"] = args.carry_pitch_deg
    if args.carry_roll_deg is not None:
        single["carry_roll_deg"] = args.carry_roll_deg
    if args.carry_min_lateral_m is not None:
        single["carry_min_lateral_m"] = args.carry_min_lateral_m
    if args.source_profile.strip():
        single["source_profile"] = args.source_profile.strip()
    recipe = strat.parse_action_recipe(single, solver="fbx", registry=registry, base_policy=base_policy)
    assert isinstance(recipe, cs.FbxActionRecipe)
    return [recipe]


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    cfg_dir = Path(args.config).resolve().parent if args.config.strip() else None
    base_policy = cs.load_humanoid_policy_json(args.policy)
    registry = strat.create_default_registry(
        plugins=args.plugin,
        contract_packs=args.contract_pack,
    )
    recipes = _load_clip_configs_from_args(args, ap, registry=registry, base_policy=base_policy)

    bpy, _, _, _, _, base = _import_blender_deps()
    if bpy.app.version < MIN_BLENDER_VERSION:
        raise RuntimeError(
            f"BYOMocap requires Blender 5.2 LTS+ (verified on 5.2.1 LTS), got {bpy.app.version_string}."
        )

    rig_profile = base.load_rig_profile(args.rig_profile)
    weapon_spec = rig_profile.weapon_spec
    default_src_profile = load_source_profile(args.source_profile or None)

    bpy.ops.wm.open_mainfile(filepath=args.blend_in)
    scene = bpy.context.scene
    scene.render.fps = max(1, int(round(recipes[0].fps_out)))
    scene.render.fps_base = 1.0

    arm = base.resolve_armature(rig_profile)
    sole_offsets = base.measure_rest_sole_offsets(
        arm,
        rig_profile.footwear_meshes,
        def_bones=rig_profile.def_bones,
    )
    grip_r = grip_l = None
    if weapon_spec.enabled:
        assert weapon_spec.grip_radius_m is not None
        try:
            grip_r = base.measure_curled_grip_data(arm, "R", grip_radius_m=weapon_spec.grip_radius_m)
            grip_l = base.measure_curled_grip_data(arm, "L", grip_radius_m=weapon_spec.grip_radius_m)
        except KeyError:
            # Target rig without standard DEF-index..pinky finger bones still supports FK/ik-hand/root-motion/foot-IK
            pass

    built_actions: list[str] = []
    failed_gate4: list[str] = []
    run_gate4 = bool(args.run_gate4 or args.strict_gate4)
    for recipe in recipes:
        sp = load_source_profile(recipe.source_profile) if recipe.source_profile else default_src_profile
        _, rep = retarget_fbx_action(
            arm,
            recipe,
            rig_profile,
            sp,
            sole_offsets,
            grip_r,
            grip_l,
            registry=registry,
            base_policy=base_policy,
            config_dir=cfg_dir,
        )
        built_actions.append(recipe.action)

        if run_gate4:
            import validate_motion as g4

            default_contract = cs.default_gate4_contract_for_arm_mode(recipe.arm_mode, carry_hand=recipe.carry_hand)
            contract_spec = recipe.gate4_contract if recipe.gate4_contract is not None else default_contract
            rep["gate4"] = g4.evaluate_action(
                arm,
                recipe.action,
                contract=contract_spec,
                default_contract=default_contract,
                profile=rig_profile,
                registry=registry,
                base_dir=cfg_dir,
            )
            if not rep["gate4"].get("OVERALL_HARD_PASS", False):
                failed_gate4.append(recipe.action)

        if args.eval_dir.strip():
            os.makedirs(args.eval_dir, exist_ok=True)
            rp = os.path.join(args.eval_dir, f"{args.tag}_{recipe.action}_report.json")
            with open(rp, "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=2)
        print(f"\n=== FBX TELEMETRY [{args.tag} / {recipe.action}] ===", flush=True)
        print(json.dumps(rep, indent=2), flush=True)

    strat.enforce_gate4_strict(failed_gate4, strict=bool(args.strict_gate4))

    anims_out = args.anims_out.strip()
    export_glb_dir = args.export_glb_dir.strip()
    if args.save or args.blend_out.strip() or export_glb_dir or anims_out:
        all_acts = [a.name for a in bpy.data.actions]
        base.push_all_actions_to_nla(arm, all_acts)
        if anims_out:
            out_anim = base.export_anims_only_glb(arm, anims_out)
            print(f"EXPORTED_ANIMS_GLB={out_anim}", flush=True)
        elif export_glb_dir:
            base.export_decoupled_gltf_files(arm, export_glb_dir, profile=rig_profile)
            print("EXPORTED_DECOUPLED_GLBS=OK", flush=True)
        if built_actions and built_actions[-1] in bpy.data.actions:
            arm.animation_data.action = bpy.data.actions[built_actions[-1]]
        if args.save or args.blend_out.strip():
            out_p = args.blend_out.strip() or args.blend_in
            os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=out_p)
            print(f"SAVED_BLEND={out_p}", flush=True)
    print("FBX_RETARGET_DONE=OK", flush=True)


if __name__ == "__main__":
    main()
