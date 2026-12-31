#!/usr/bin/env python3
"""BYOMocap — Pure-Python Strategy Registry, Plugin Loader & Ubiquitous Language Contracts.

Zero `bpy` / `mathutils` dependencies so every strategy, schema, contract merger, and
plugin loader runs identically inside headless Blender 5.2 LTS+ and pure-Python CI tests.

DDD Ubiquitous Language (shared across AI-video & FBX retargeters):
  - `RigProfile`             Target character skeleton + `weapon_spec` + export contract.
  - `SourceProfile`          External FBX/mocap source skeleton mapping & facing reference.
  - `HumanoidRetargetPolicy` Generic humanoid retargeting & biomechanics baseline layered via `--policy`.
  - `ActionRecipe`           Declarative per-clip config (`MotionActionRecipe` / `FbxActionRecipe`).
  - `WeaponSpec`             Resolved weapon dimensions and control/deform bone names from
                             `RigProfile.weapon_spec` (zero hardcoded staff constants).
  - `StrategyRegistry`       Stateless-per-run registry of `weapon_strategy`,
                             `denoise_strategy`, `posture_modifiers`, and `quality_gate`
                             entries, extensible via `--contract-pack <pack.json>` and
                             downstream `--plugin <module.py>` exporting `register(registry)`.
  - `FrameSolverState`       Explicit per-action transient continuity state (`prev_palms`,
                             `prev_eul`), scoped strictly to a single action solve.
"""
from __future__ import annotations

from collections.abc import Mapping
import importlib.util
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

_STRAT_DIR = os.path.dirname(os.path.abspath(__file__))
if _STRAT_DIR not in sys.path:
    sys.path.insert(0, _STRAT_DIR)

import contract_schemas as cs
from contract_schemas import (
    BUILTIN_DENOISE_STRATEGIES as BUILTIN_DENOISE_STRATEGIES,
    BUILTIN_QUALITY_GATE_CONTRACTS as BUILTIN_QUALITY_GATE_CONTRACTS,
    BUILTIN_POSTURE_MODIFIERS as BUILTIN_POSTURE_MODIFIERS,
    BUILTIN_WEAPON_STRATEGIES as BUILTIN_WEAPON_STRATEGIES,
    CORE_QUALITY_GATE_CONTRACTS as CORE_QUALITY_GATE_CONTRACTS,
    MOTION_RECIPE_KEYS as MOTION_RECIPE_KEYS,
    DEFAULT_CLAVICLE_ELEV_LIMITS_DEG as DEFAULT_CLAVICLE_ELEV_LIMITS_DEG,
    DEFAULT_CLAVICLE_GAIN as DEFAULT_CLAVICLE_GAIN,
    DEFAULT_CLAVICLE_MODE as DEFAULT_CLAVICLE_MODE,
    DEFAULT_CLAVICLE_PROTRACT_LIMITS_DEG as DEFAULT_CLAVICLE_PROTRACT_LIMITS_DEG,
    DEFAULT_HUMANOID_POLICY as DEFAULT_HUMANOID_POLICY,
    DEFAULT_PURE_LBS_MAX_WEIGHTS as DEFAULT_PURE_LBS_MAX_WEIGHTS,
    DEFAULT_WEAPON_COUPLING as DEFAULT_WEAPON_COUPLING,
    DEFAULT_WEAPON_RAIL_SLIDE_RATIO as DEFAULT_WEAPON_RAIL_SLIDE_RATIO,
    DEFAULT_WEAPON_STRATEGY_POLICY as DEFAULT_WEAPON_STRATEGY_POLICY,
    FBX_RECIPE_KEYS as FBX_RECIPE_KEYS,
    LEGACY_ACTION_RECIPE_KEYS as LEGACY_ACTION_RECIPE_KEYS,
    MAX_WEAPON_RAIL_SLIDE_RATIO as MAX_WEAPON_RAIL_SLIDE_RATIO,
    METADATA_ACTION_RECIPE_KEYS as METADATA_ACTION_RECIPE_KEYS,
    SOLVER_SUPPORTED_BUILTIN_MODIFIERS as SOLVER_SUPPORTED_BUILTIN_MODIFIERS,
    VALID_ARM_MODES as VALID_ARM_MODES,
    VALID_CLAVICLE_MODES as VALID_CLAVICLE_MODES,
    VALID_FINGER_MODES as VALID_FINGER_MODES,
    VALID_FOOT_IK_MODES as VALID_FOOT_IK_MODES,
    VALID_HAND_PRESETS as VALID_HAND_PRESETS,
    VALID_PLAN_ANCHOR_MODES as VALID_PLAN_ANCHOR_MODES,
    VALID_POSTURE_MODIFIER_PHASES as VALID_POSTURE_MODIFIER_PHASES,
    VALID_RECIPE_ANCHOR_MODES as VALID_RECIPE_ANCHOR_MODES,
    VALID_ROOT_MOTION_MODES as VALID_ROOT_MOTION_MODES,
    VALID_SOLVERS as VALID_SOLVERS,
    MotionActionRecipe as MotionActionRecipe,
    EngineContract as EngineContract,
    FbxActionRecipe as FbxActionRecipe,
    QualityGateContract as QualityGateContract,
    HumanoidRetargetPolicy as HumanoidRetargetPolicy,
    RigProfile as RigProfile,
    SourceProfile as SourceProfile,
    WeaponSpec as WeaponSpec,
    compute_grip_local_y_bounds as compute_grip_local_y_bounds,
    default_quality_gate_contract_for_arm_mode as default_quality_gate_contract_for_arm_mode,
    default_posture_modifiers_for_arm_mode as default_posture_modifiers_for_arm_mode,
    load_quality_gate_contracts_json as load_quality_gate_contracts_json,
    load_humanoid_policy_json as load_humanoid_policy_json,
)
import motion_contract as mc
import motion_filters as mf

_REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Biomechanical, Geometric & Smoothing Constants (Category 3)
# ---------------------------------------------------------------------------

_WS_POL = DEFAULT_WEAPON_STRATEGY_POLICY

VEC_NORM_EPS = 1e-6  # General 3D unit-vector floor
SMALL_NORM_EPS = 1e-8  # Strict vector-norm floor for orthonormal basis construction
UNIT_NORM_EPS = 1e-12  # Numerical floor for SO(3) swing & degenerate axis checks
HORIZ_PROJ_EPS = 1e-4  # Minimum XY projection length before falling back in azimuth/pitch math
CLAV_LAT_MIN = 1e-4  # Lower clamp on outward clavicle lateral projection to avoid atan2 flip
SWING_DOT_MIN = -0.999999  # Lower bound on dot(u0, u_tgt) in Rodrigues swing denominator
STEEP_AXIS_Z_THRESH = 0.92  # |s_z| above which weapon basis switches reference up-vector
FLOOR_CLAMP_LEVER_EPS_M = 1e-3  # Minimum lever arm (m) for weapon tip floor-tilt clamp
FLOOR_CLAMP_MAX_SZ = 0.98  # Maximum vertical unit-Z component after floor-tilt clamping

PLANAR_EL_SIGMA_MIN = 2.5  # Minimum Gaussian sigma for pitch smoothing in planar weapon stabilization
PLANAR_EL_TANH_SCALE = 1.4  # Soft-tanh denominator scale multiplier on max elevation

POLE_MIN_NORM_M = 0.025  # Minimum elbow-offset vector length before falling back to canonical pole
FALLBACK_POLE_R: tuple[float, float, float] = (-0.6, 0.3, -0.7)
FALLBACK_POLE_L: tuple[float, float, float] = (0.6, 0.3, -0.7)

WRIST_MIN_SEP_VALID_M = 0.12  # Minimum wrist-to-wrist distance (m) treated as valid measured separation
DIR_MIN_NORM_M = 0.05  # Minimum vector length (m) for wrist/hand directional estimation

SMOOTH_SIGMA_SEP_STD = 1.8  # Standard Gaussian sigma for wrist-separation smoothing
SMOOTH_SIGMA_SEP_HIGH = 2.2  # Stronger Gaussian sigma for wrist-separation smoothing
SMOOTH_SIGMA_POLE_STD = 2.0  # Standard Gaussian sigma for elbow-pole smoothing
SMOOTH_SIGMA_POLE_HIGH = 2.4  # Stronger Gaussian sigma for elbow-pole smoothing
SMOOTH_SIGMA_CHEST_FWD = 1.8  # Gaussian sigma for chest-forward smoothing

TIMING_KNOT_MIN_SMOOTH_FRAMES = 12  # Minimum output frames to smooth piecewise-linear timing knots
TIMING_KNOT_SMOOTH_SIGMA = 1.4  # Gaussian smoothing sigma for normalized timing-knot curves


# ---------------------------------------------------------------------------
# Pure-Python Domain Value Objects & Scoped Solver State
# ---------------------------------------------------------------------------


@dataclass
class FrameSolverState:
    """Explicit transient per-action frame-continuity state (discarded after each action solve)."""

    prev_palms: dict[str, Any] = field(default_factory=dict)
    prev_eul: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BodyKinematicsInput:
    """Source-agnostic Pass-1 body kinematics arrays `(T, 3)` shared by AI-video and FBX strategies."""

    C_ch: np.ndarray
    S_l: np.ndarray
    E_l: np.ndarray
    W_l: np.ndarray
    S_r: np.ndarray
    E_r: np.ndarray
    W_r: np.ndarray
    j3_wrist_l: np.ndarray | None = None
    j3_wrist_r: np.ndarray | None = None
    video_weapon_pitch_deg: np.ndarray | None = None
    hips: np.ndarray | None = None
    knee_l: np.ndarray | None = None
    knee_r: np.ndarray | None = None
    head_base: np.ndarray | None = None
    head_top: np.ndarray | None = None

    @property
    def num_frames(self) -> int:
        return int(len(self.C_ch))


@dataclass(frozen=True)
class _WorldAxisSolverAux:
    """Private internal solver payload for `world_axis` consumed strictly by `retarget_motion.py`."""

    root_offset_xyz: np.ndarray | None = None
    body_tilt_rots: np.ndarray | None = None
    s_r_rails: np.ndarray | None = None
    pin_in_world: bool = True


@dataclass
class WeaponTrajectoryPlan:
    """Pure-NumPy weapon trajectory plan produced by a `WeaponTrajectoryStrategy`."""

    dirs: np.ndarray
    seps: np.ndarray
    poles_r: np.ndarray
    poles_l: np.ndarray
    chest_fwds: np.ndarray
    anchor_mode: str = "wrist_r"
    custom_anchors: np.ndarray | None = None
    body_yaws_rad: np.ndarray | None = None
    defaults: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure-Python Math & Profile Resolution Helpers
# ---------------------------------------------------------------------------


def resolve_weapon_spec(rig_profile: RigProfile | Mapping[str, Any] | None) -> WeaponSpec:
    """Extract canonical `WeaponSpec` from a `RigProfile` (or raw dict) without hardcoded staff fallbacks."""
    if isinstance(rig_profile, RigProfile):
        return rig_profile.weapon_spec
    if rig_profile is None:
        return WeaponSpec(enabled=False)
    if not isinstance(rig_profile, Mapping):
        raise ValueError(f"RigProfile must be a RigProfile or dict, got {type(rig_profile).__name__}.")
    if "weapon_spec" not in rig_profile:
        return WeaponSpec(enabled=False)
    return WeaponSpec.from_dict(rig_profile["weapon_spec"], default_enabled=False)


def resolve_clavicle_auto_bones(
    rig_profile: RigProfile | Mapping[str, Any] | None, *, source: str = ""
) -> dict[str, str]:
    """Validate and return optional bilateral `clavicle_auto_bones` (`{'L': ..., 'R': ...}`) or `{}`."""
    if isinstance(rig_profile, RigProfile):
        return rig_profile.resolve_clavicle_auto_bones()
    if rig_profile is None:
        return {}
    if not isinstance(rig_profile, Mapping):
        ctx = f" in {source}" if source else ""
        raise ValueError(f"RigProfile{ctx} must be a RigProfile or dict, got {type(rig_profile).__name__}.")
    if "clavicle_auto_bones" not in rig_profile:
        return {}
    return RigProfile.from_dict(
        {"clavicle_auto_bones": rig_profile["clavicle_auto_bones"]}, source=source
    ).resolve_clavicle_auto_bones()


def resolve_clavicle_ctrl_bones(rig_profile: RigProfile | Mapping[str, Any] | None) -> dict[str, str]:
    """Resolve bilateral clavicle control bone names from `RigProfile.ctrl_bones` or `RigProfile.ctrl_prefixes`."""
    if isinstance(rig_profile, RigProfile):
        return rig_profile.resolve_clavicle_ctrl_bones()
    if rig_profile is None:
        return RigProfile().resolve_clavicle_ctrl_bones()
    return RigProfile.from_dict(rig_profile).resolve_clavicle_ctrl_bones()


def resolve_clavicle_def_bones(rig_profile: RigProfile | Mapping[str, Any] | None) -> dict[str, str]:
    """Resolve bilateral clavicle deform bone names from `RigProfile.def_bones` or `RigProfile.engine_contract`."""
    if isinstance(rig_profile, RigProfile):
        return rig_profile.resolve_clavicle_def_bones()
    if rig_profile is None:
        return RigProfile().resolve_clavicle_def_bones()
    return RigProfile.from_dict(rig_profile).resolve_clavicle_def_bones()


def validate_rig_profile_contract(rig_profile: RigProfile | Mapping[str, Any], *, source: str = "") -> RigProfile:
    """Validate a `RigProfile` fail-closed and return a frozen `RigProfile` dataclass."""
    if isinstance(rig_profile, RigProfile):
        return rig_profile
    return RigProfile.from_dict(rig_profile, source=source)


def compute_clamped_clavicle_2dof_swing_np(
    R_sp3_bl: np.ndarray,
    R_clav_bl: np.ndarray,
    side: str,
    *,
    gain: float = DEFAULT_CLAVICLE_GAIN,
    elev_limits_deg: tuple[float, float] = DEFAULT_CLAVICLE_ELEV_LIMITS_DEG,
    protract_limits_deg: tuple[float, float] = DEFAULT_CLAVICLE_PROTRACT_LIMITS_DEG,
) -> np.ndarray:
    """Compute a strictly twist-free (`0°` axial twist), anatomically clamped 2-DOF clavicle swing `(3, 3)`."""
    if side not in ("L", "R"):
        raise ValueError(f"Invalid clavicle side={side!r}; expected 'L' or 'R'.")
    r_sp = np.asarray(R_sp3_bl, dtype=np.float64)
    r_cl = np.asarray(R_clav_bl, dtype=np.float64)
    if r_sp.shape != (3, 3) or r_cl.shape != (3, 3) or not (np.all(np.isfinite(r_sp)) and np.all(np.isfinite(r_cl))):
        raise ValueError("R_sp3_bl and R_clav_bl must be finite (3, 3) matrices.")
    pol = cs.ClaviclePolicy(
        mode="source_2dof",
        gain=gain,
        elev_limits_deg=elev_limits_deg,
        protract_limits_deg=protract_limits_deg,
    )
    g = pol.gain
    e_lo, e_hi = pol.elev_limits_deg
    p_lo, p_hi = pol.protract_limits_deg

    sgn = +1.0 if side == "L" else -1.0
    u0 = np.array([sgn, 0.0, 0.0], dtype=np.float64)
    R_rel = r_sp.T @ r_cl
    u = R_rel @ u0
    u_norm = float(np.linalg.norm(u))
    if u_norm < UNIT_NORM_EPS:
        raise ValueError("Degenerate clavicle rotation produced zero-length direction vector.")
    u = u / u_norm
    u_lat = max(float(sgn * u[0]), CLAV_LAT_MIN)
    u_fwd = float(-u[1])  # -Y is character forward in Blender Z-up
    u_up = float(u[2])
    elev_deg = math.degrees(math.atan2(u_up, math.hypot(u_lat, u_fwd)))
    prot_deg = math.degrees(math.atan2(u_fwd, u_lat))

    elev_c = math.radians(max(e_lo, min(e_hi, elev_deg * g)))
    prot_c = math.radians(max(p_lo, min(p_hi, prot_deg * g)))

    u_tgt = np.array(
        [
            sgn * math.cos(elev_c) * math.cos(prot_c),
            -math.cos(elev_c) * math.sin(prot_c),
            math.sin(elev_c),
        ],
        dtype=np.float64,
    )
    u_tgt /= max(float(np.linalg.norm(u_tgt)), UNIT_NORM_EPS)
    c = np.cross(u0, u_tgt)
    d = float(np.dot(u0, u_tgt))
    if float(np.linalg.norm(c)) < UNIT_NORM_EPS or d >= 1.0 - UNIT_NORM_EPS:
        return np.eye(3, dtype=np.float64)
    K = np.array(
        [
            [0.0, -c[2], c[1]],
            [c[2], 0.0, -c[0]],
            [-c[1], c[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) / (1.0 + max(d, SWING_DOT_MIN))


def resolve_default_hand_presets(arm_mode: str, carry_hand: str = cs.DEFAULT_CARRY_HAND) -> tuple[str, str]:
    """Return canonical `(r_preset, l_preset)` defaults for a given `arm_mode` and `carry_hand`."""
    if arm_mode == "weapon-2hand":
        return "Grip_Tight", "Grip_ThumbSupport"
    if arm_mode == "weapon-carry":
        if str(carry_hand).upper() == "L":
            return "Grip_Open", "Grip_Tight"
        return "Grip_Tight", "Grip_Open"
    return "Grip_Open", "Grip_Open"


def validate_hand_presets(r_preset: str, l_preset: str) -> tuple[str, str]:
    """Fail-fast validation of right/left hand preset names against `VALID_HAND_PRESETS`."""
    rp = str(r_preset).strip()
    lp = str(l_preset).strip()
    if rp not in VALID_HAND_PRESETS:
        raise ValueError(f"Invalid r_preset={rp!r}; expected one of {VALID_HAND_PRESETS}")
    if lp not in VALID_HAND_PRESETS:
        raise ValueError(f"Invalid l_preset={lp!r}; expected one of {VALID_HAND_PRESETS}")
    return rp, lp


def gaussian_smooth_1d(arr: np.ndarray, sigma: float = cs.DEFAULT_SMOOTH_SIGMA) -> np.ndarray:
    """Edge-padded 1D Gaussian smoothing along axis 0 (pure NumPy)."""
    arr_f = np.asarray(arr, dtype=np.float64)
    if sigma <= mc.MIN_SMOOTH_SIGMA or len(arr_f) < mc.MIN_SMOOTH_FRAMES:
        return arr_f.copy()
    rad = max(2, int(math.ceil(mc.GAUSSIAN_RADIUS_SIGMAS * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    pad_spec = [(rad, rad)] + [(0, 0)] * (arr_f.ndim - 1)
    padded = np.pad(arr_f, pad_spec, mode="edge")
    out = np.zeros_like(arr_f, dtype=np.float64)
    for i, w in enumerate(k):
        out += w * padded[i : i + len(arr_f)]
    return out


def stabilize_weapon_axis_planar(
    raw_dirs: np.ndarray,
    max_pitch_deg: float = _WS_POL.max_pitch_deg,
    smooth_sigma: float = _WS_POL.dir_smooth_planar_fit,
) -> np.ndarray:
    """Unwrap horizontal azimuth, Gaussian-smooth, and soft-tanh clamp pitch within `±max_pitch_deg`."""
    n = len(raw_dirs)
    az = np.zeros(n, dtype=np.float64)
    el = np.zeros(n, dtype=np.float64)
    for t in range(n):
        v = raw_dirs[t]
        h = math.hypot(float(v[0]), float(v[1]))
        az[t] = math.atan2(float(v[0]), -float(v[1])) if h > HORIZ_PROJ_EPS else (az[t - 1] if t > 0 else 0.0)
        el[t] = math.atan2(float(v[2]), max(h, HORIZ_PROJ_EPS))
    az_unw = np.unwrap(az)
    az_sm = gaussian_smooth_1d(az_unw, sigma=smooth_sigma)
    el_sm = gaussian_smooth_1d(el, sigma=max(smooth_sigma, PLANAR_EL_SIGMA_MIN))
    max_el = math.radians(max(1.0, float(max_pitch_deg)))
    el_clamped = max_el * np.tanh(el_sm / max(max_el * PLANAR_EL_TANH_SCALE, HORIZ_PROJ_EPS))

    out = np.zeros((n, 3), dtype=np.float64)
    for t in range(n):
        ce = math.cos(el_clamped[t])
        out[t, 0] = ce * math.sin(az_sm[t])
        out[t, 1] = -ce * math.cos(az_sm[t])
        out[t, 2] = math.sin(el_clamped[t])
    return out


def build_weapon_basis_with_roll(
    s_ax: np.ndarray,
    roll_deg: float = 0.0,
    fallback_fwd: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build an orthonormal right-handed weapon basis `(x_st, s_ax_unit, z_st)` with axial roll around `+Y` (`s_ax`)."""
    s_vec = np.asarray(s_ax, dtype=np.float64)
    n_s = float(np.linalg.norm(s_vec))
    s_unit = (s_vec / n_s) if n_s > SMALL_NORM_EPS else np.array([0.0, -1.0, 0.0], dtype=np.float64)

    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(s_unit[2])) < STEEP_AXIS_Z_THRESH:
        up_ref = up
    elif fallback_fwd is not None and float(np.linalg.norm(fallback_fwd)) > VEC_NORM_EPS:
        fb = np.asarray(fallback_fwd, dtype=np.float64)
        # Keep x_0 = s_unit x up_ref continuous across BOTH +67 deg (s_z >= +0.92) and -67 deg (s_z <= -0.92)
        up_ref = -fb if float(s_unit[2]) >= 0.0 else +fb
    else:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    x_0 = np.cross(s_unit, up_ref)
    nx = float(np.linalg.norm(x_0))
    if nx < SMALL_NORM_EPS:
        x_0 = np.cross(s_unit, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        nx = float(np.linalg.norm(x_0))
    x_0 = x_0 / max(nx, SMALL_NORM_EPS)
    z_0 = np.cross(x_0, s_unit)
    z_0 = z_0 / max(float(np.linalg.norm(z_0)), SMALL_NORM_EPS)

    r_rad = math.radians(float(roll_deg))
    cr = math.cos(r_rad)
    sr = math.sin(r_rad)
    x_st = x_0 * cr - z_0 * sr
    z_st = z_0 * cr + x_0 * sr
    return x_st, s_unit, z_st


def compute_carry_weapon_frame(
    heading_fwd_xy: np.ndarray,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    carry_hand: str = cs.DEFAULT_CARRY_HAND,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute weapon carry axis, orthonormal basis `(x_st, s_ax, z_st)`, and rolled preferred palm normal."""
    fwd = np.array([float(heading_fwd_xy[0]), float(heading_fwd_xy[1]), 0.0], dtype=np.float64)
    nf = float(np.linalg.norm(fwd))
    fwd = (fwd / nf) if nf > VEC_NORM_EPS else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    left = np.cross(up, fwd)

    y_rad = math.radians(float(yaw_deg))
    p_rad = math.radians(float(pitch_deg))
    horiz_dir = math.cos(y_rad) * fwd + math.sin(y_rad) * left
    s_ax = math.cos(p_rad) * horiz_dir + math.sin(p_rad) * up

    x_st, s_unit, z_st = build_weapon_basis_with_roll(s_ax, roll_deg=roll_deg, fallback_fwd=horiz_dir)
    pref_palm = (-x_st if str(carry_hand).upper() == "R" else +x_st).copy()
    pref_palm = pref_palm / max(float(np.linalg.norm(pref_palm)), SMALL_NORM_EPS)
    return s_unit, x_st, z_st, pref_palm


def clamp_weapon_axis_floor_np(
    anchor_xyz: np.ndarray,
    sdir: np.ndarray,
    rail_pos: float,
    half_weapon_len: float,
    z_tip_min: float = cs.DEFAULT_WEAPON_FLOOR_Z_M,
) -> np.ndarray:
    """Minimally tilt unit axis `sdir` upward so neither weapon tip (`±half_weapon_len`) drops below `z_tip_min`."""
    d = np.asarray(sdir, dtype=np.float64)
    nrm = float(np.linalg.norm(d))
    d = d / nrm if nrm > VEC_NORM_EPS else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    az = float(anchor_xyz[2])
    l_fwd = float(half_weapon_len) - float(rail_pos)
    l_bck = -float(half_weapon_len) - float(rail_pos)
    z_fwd = az + l_fwd * float(d[2])
    z_bck = az + l_bck * float(d[2])
    new_sz = None
    if z_fwd < z_tip_min and l_fwd > FLOOR_CLAMP_LEVER_EPS_M:
        new_sz = max(-FLOOR_CLAMP_MAX_SZ, min(FLOOR_CLAMP_MAX_SZ, (z_tip_min - az) / l_fwd))
    elif z_bck < z_tip_min and l_bck < -FLOOR_CLAMP_LEVER_EPS_M:
        new_sz = max(-FLOOR_CLAMP_MAX_SZ, min(FLOOR_CLAMP_MAX_SZ, (z_tip_min - az) / l_bck))
    if new_sz is None:
        return d
    h_xy = math.hypot(float(d[0]), float(d[1]))
    new_h = math.sqrt(max(VEC_NORM_EPS, 1.0 - new_sz * new_sz))
    if h_xy > HORIZ_PROJ_EPS:
        out = np.array([d[0] * (new_h / h_xy), d[1] * (new_h / h_xy), new_sz], dtype=np.float64)
    else:
        out = np.array([0.0, -new_h, new_sz], dtype=np.float64)
    return out / max(float(np.linalg.norm(out)), SMALL_NORM_EPS)


def normalize_rows(arr: np.ndarray, fallback: Sequence[float] = (0.0, -1.0, 0.0)) -> np.ndarray:
    """Row-normalize a `(T, 3)` vector array, substituting `fallback` where norm <= `VEC_NORM_EPS`."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.empty_like(arr, dtype=np.float64)
    fb = np.asarray(fallback, dtype=np.float64)
    for t in range(len(arr)):
        if norms[t, 0] > VEC_NORM_EPS:
            out[t] = arr[t] / norms[t, 0]
        else:
            out[t] = fb
    return out


def compute_chest_fwds_and_poles(kin: BodyKinematicsInput) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute horizontal chest-forward vectors and bilateral elbow pole vectors from body kinematics."""
    T = kin.num_frames
    ch_fwds = np.zeros((T, 3), dtype=np.float64)
    poles_r = np.zeros((T, 3), dtype=np.float64)
    poles_l = np.zeros((T, 3), dtype=np.float64)
    fb_r = np.array(FALLBACK_POLE_R, dtype=np.float64)
    fb_l = np.array(FALLBACK_POLE_L, dtype=np.float64)
    for t in range(T):
        v_lr = kin.S_l[t] - kin.S_r[t]
        cf = np.array([v_lr[1], -v_lr[0], 0.0], dtype=np.float64)
        cf_n = float(np.linalg.norm(cf))
        ch_fwds[t] = (cf / cf_n) if cf_n > HORIZ_PROJ_EPS else np.array([0.0, -1.0, 0.0], dtype=np.float64)

        pr = kin.E_r[t] - 0.5 * (kin.S_r[t] + kin.W_r[t])
        pl = kin.E_l[t] - 0.5 * (kin.S_l[t] + kin.W_l[t])
        poles_r[t] = pr if np.linalg.norm(pr) > POLE_MIN_NORM_M else (poles_r[t - 1] if t > 0 else fb_r)
        poles_l[t] = pl if np.linalg.norm(pl) > POLE_MIN_NORM_M else (poles_l[t - 1] if t > 0 else fb_l)
    return ch_fwds, poles_r, poles_l


def _cfg_float(cfg: Mapping[str, Any], key: str, default: float) -> float:
    val = cfg.get(key)
    return default if val is None else float(val)


def compute_raw_wrist_diff_and_seps(kin: BodyKinematicsInput, cfg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame unit wrist-to-wrist direction vectors and clamped hand separations."""
    T = kin.num_frames
    front_hand = str(cfg.get("front_hand") or cs.DEFAULT_FRONT_HAND).upper()
    min_sep = _cfg_float(cfg, "min_sep", _WS_POL.min_sep)
    max_sep = _cfg_float(cfg, "max_sep", _WS_POL.max_sep)
    default_sep = _cfg_float(cfg, "hand_sep", _WS_POL.hand_sep_standard)
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    raw_seps = np.zeros(T, dtype=np.float64)
    for t in range(T):
        d = (kin.W_l[t] - kin.W_r[t]) if front_hand == "L" else (kin.W_r[t] - kin.W_l[t])
        d_len = float(np.linalg.norm(d))
        raw_seps[t] = max(min_sep, min(max_sep, d_len if d_len > WRIST_MIN_SEP_VALID_M else default_sep))
        raw_dirs[t] = (d / d_len) if d_len > DIR_MIN_NORM_M else (raw_dirs[t - 1] if t > 0 else np.array([0.0, -1.0, 0.0]))
    return raw_dirs, raw_seps


def rotate_z_vec(yaw_rad: float, vec: Sequence[float]) -> np.ndarray:
    """Rotate a 3D vector around world `+Z` by `yaw_rad` radians."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array([c * x - s * y, s * x + c * y, z], dtype=np.float64)


# ---------------------------------------------------------------------------
# Built-in Generic Geometric WeaponTrajectoryStrategy Primitives (Pure NumPy)
# ---------------------------------------------------------------------------


def _validate_empty_strategy_params(strategy_name: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(params, Mapping):
        raise ValueError(f"strategy_params for {strategy_name!r} must be a mapping, got {type(params).__name__}")
    if params:
        unknown = sorted(str(k) for k in params)
        raise ValueError(
            f"Unknown strategy_params key(s) for built-in {strategy_name!r}: {unknown} "
            "(built-in geometric primitives use generic top-level recipe fields; pass custom moves via --plugin)."
        )
    return params


def _strategy_wrist_diff(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    _validate_empty_strategy_params("wrist_diff", cfg["strategy_params"] if "strategy_params" in cfg else {})
    ch_fwds, raw_pr, raw_pl = compute_chest_fwds_and_poles(kin)
    raw_dirs, raw_seps = compute_raw_wrist_diff_and_seps(kin, cfg)
    sm_dirs = normalize_rows(
        gaussian_smooth_1d(raw_dirs, sigma=_cfg_float(cfg, "dir_smooth_sigma", _WS_POL.dir_smooth_wrist_diff))
    )
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=SMOOTH_SIGMA_SEP_STD),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=SMOOTH_SIGMA_POLE_STD),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=SMOOTH_SIGMA_POLE_STD),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=SMOOTH_SIGMA_CHEST_FWD),
        anchor_mode="wrist_midpoint",
        defaults={"l_reach_ratio": _WS_POL.l_reach_ratio},
    )


VALID_WORLD_AXIS_ANCHOR_XY_MODES: tuple[str, ...] = ("start_midpoint", "mean_midpoint")
VALID_WORLD_AXIS_ANCHOR_Z_MODES: tuple[str, ...] = ("floor_contact", "mean_midpoint")
DEFAULT_WORLD_AXIS_VEC: tuple[float, float, float] = (0.0, 0.0, 1.0)
WORLD_AXIS_VERTICAL_DOT_MIN = 0.9
DEFAULT_WORLD_AXIS_MIN_BODY_CLEARANCE_M = 0.22
DEFAULT_WORLD_AXIS_ROOT_SMOOTH_SIGMA = 1.5
DEFAULT_WORLD_AXIS_MIN_ARM_REACH_M = 0.35
DEFAULT_WORLD_AXIS_MIN_SPAN_M = 0.05
WORLD_AXIS_SMOOTH_REACH_SAFETY = 0.97
WORLD_AXIS_BALL_FEASIBLE_EPS = 1e-9
WORLD_AXIS_SEG_LEN_EPS = 1e-12
WORLD_AXIS_CONE_ANGLE_STEPS = 10
WORLD_AXIS_CLEARANCE_RAD_STEPS = 8
WORLD_AXIS_CLEARANCE_MAX_RAD_SCALE = 2.0
WORLD_AXIS_CLEARANCE_BISECT_ITERS = 6
WORLD_AXIS_ORBIT_ALIGN_SPINE_LO = 0.45
WORLD_AXIS_ORBIT_ALIGN_SPINE_HI = 0.72
WORLD_AXIS_ORBIT_ALIGN_SMOOTH_SIGMA = 2.0
WORLD_AXIS_ORBIT_ACTIVE_WEIGHT_MIN = 0.5
WORLD_AXIS_ORBIT_UPRIGHT_ABORT_SIN = 0.88
WORLD_AXIS_ORBIT_MAX_INTERIOR_GAP = 18
WORLD_AXIS_ORBIT_ALIGN_MIN_FRAMES = 8
WORLD_AXIS_ORBIT_ALIGN_MIN_SWEEP_DEG = 180.0
WORLD_AXIS_ORBIT_ALIGN_MAX_TILT_DEG = 52.0
WORLD_AXIS_ORBIT_ALIGN_SMOOTHSTEP_COEFF = 3.0
WORLD_AXIS_REF_AXIS_THRESH = 0.9
AUTO_YAW_MID_WINDOW_DIV = 5
AUTO_YAW_SPIN_SPAN_DEG = 120.0
AUTO_YAW_START_FRAMES = 3
_WORLD_AXIS_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "axis_world",
        "anchor_xy_mode",
        "anchor_z_mode",
        "min_body_clearance_m",
    }
)
_TOP_LEVEL_RECIPE_KEYS_FORBIDDEN_IN_PARAMS: frozenset[str] = frozenset(
    {
        "weapon_strategy",
        "hand_sep",
        "front_hand",
        "anchor_mode",
    }
)


def compute_auto_facing_yaw_deg(
    fwd_xy: np.ndarray,
    *,
    mode: str = cs.DEFAULT_YAW_ALIGN_MODE,
    spin_span_deg: float = AUTO_YAW_SPIN_SPAN_DEG,
    start_frames: int = AUTO_YAW_START_FRAMES,
) -> float:
    """Compute Z-rotation (deg) aligning horizontal character facing `(T, 2)` to canonical `-Y` forward.

    Modes:
      - ``"mid_clip"``: Legacy circular mean across `[20%..80%]` of the clip.
      - ``"start_pose"``: Circular mean across the opening `min(start_frames, T)` frames (frames `0..2`).
      - ``"auto"``: Computes the total unwrapped heading span across valid horizontal frames; uses
        ``"mid_clip"`` when span `< spin_span_deg` (`120.0 deg`) and falls back to ``"start_pose"``
        when span `>= spin_span_deg`.
    """
    if not isinstance(mode, str) or mode.strip() not in cs.VALID_YAW_ALIGN_MODES:
        raise ValueError(f"Invalid yaw_align_mode={mode!r}; expected one of {cs.VALID_YAW_ALIGN_MODES}")
    m = mode.strip()
    arr = np.asarray(fwd_xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
        raise ValueError(f"fwd_xy must have shape (T, 2) with T >= 1, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("fwd_xy contains non-finite values.")
    T = arr.shape[0]

    def _window_sum(i0: int, i1: int) -> tuple[np.ndarray, int]:
        acc = np.zeros(2, dtype=np.float64)
        cnt = 0
        for t in range(i0, i1):
            nrm = math.hypot(float(arr[t, 0]), float(arr[t, 1]))
            if nrm > HORIZ_PROJ_EPS:
                acc[0] += float(arr[t, 0]) / nrm
                acc[1] += float(arr[t, 1]) / nrm
                cnt += 1
        return acc, cnt

    start_end = max(1, min(int(start_frames), T))
    mid_start = T // AUTO_YAW_MID_WINDOW_DIV
    mid_end = max(mid_start + 1, ((AUTO_YAW_MID_WINDOW_DIV - 1) * T) // AUTO_YAW_MID_WINDOW_DIV)

    if m == "start_pose":
        chosen, _ = _window_sum(0, start_end)
    elif m == "mid_clip":
        chosen, _ = _window_sum(mid_start, mid_end)
    else:
        valid_angles = [
            math.atan2(float(arr[t, 1]), float(arr[t, 0]))
            for t in range(T)
            if math.hypot(float(arr[t, 0]), float(arr[t, 1])) > HORIZ_PROJ_EPS
        ]
        if len(valid_angles) >= 2:
            unwrapped = np.unwrap(np.asarray(valid_angles, dtype=np.float64))
            heading_span_deg = math.degrees(float(np.max(unwrapped) - np.min(unwrapped)))
        else:
            heading_span_deg = 0.0
        if heading_span_deg >= float(spin_span_deg):
            start_acc, start_cnt = _window_sum(0, start_end)
            if start_cnt > 0 and math.hypot(float(start_acc[0]), float(start_acc[1])) > HORIZ_PROJ_EPS:
                chosen = start_acc
            else:
                chosen, _ = _window_sum(mid_start, mid_end)
        else:
            chosen, _ = _window_sum(mid_start, mid_end)

    if math.hypot(float(chosen[0]), float(chosen[1])) <= HORIZ_PROJ_EPS:
        return 0.0
    return -math.degrees(math.atan2(float(chosen[0]), -float(chosen[1])))


def _validate_world_axis_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed validator for built-in geometric `world_axis` `strategy_params`."""
    if not isinstance(params, Mapping):
        raise ValueError(f"strategy_params for 'world_axis' must be a mapping, got {type(params).__name__}")
    dup_top = sorted(str(k) for k in params if str(k) in _TOP_LEVEL_RECIPE_KEYS_FORBIDDEN_IN_PARAMS)
    if dup_top:
        raise ValueError(
            f"Top-level recipe key(s) {dup_top} must not be repeated inside strategy_params for 'world_axis'."
        )
    unknown = sorted(str(k) for k in params if k not in _WORLD_AXIS_PARAM_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown strategy_params key(s) for built-in 'world_axis': {unknown}; "
            f"allowed: {sorted(_WORLD_AXIS_PARAM_KEYS)}"
        )
    out: dict[str, Any] = {}
    if "axis_world" in params:
        ax = cs.validate_vec3_finite(params["axis_world"], "world_axis.strategy_params.axis_world")
        nrm = math.sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
        if nrm <= VEC_NORM_EPS:
            raise ValueError(f"world_axis.strategy_params.axis_world must be non-zero, got norm={nrm:.3e}")
        u_axis = (ax[0] / nrm, ax[1] / nrm, ax[2] / nrm)
    else:
        u_axis = DEFAULT_WORLD_AXIS_VEC
    out["axis_world"] = u_axis
    is_vertical = abs(u_axis[2]) >= WORLD_AXIS_VERTICAL_DOT_MIN

    xy_mode = params.get("anchor_xy_mode", "start_midpoint")
    if not isinstance(xy_mode, str) or xy_mode.strip() not in VALID_WORLD_AXIS_ANCHOR_XY_MODES:
        raise ValueError(
            f"Invalid world_axis.strategy_params.anchor_xy_mode={xy_mode!r}; "
            f"expected one of {VALID_WORLD_AXIS_ANCHOR_XY_MODES}"
        )
    out["anchor_xy_mode"] = xy_mode.strip()

    default_z_mode = "floor_contact" if is_vertical else "mean_midpoint"
    z_mode = params.get("anchor_z_mode", default_z_mode)
    if not isinstance(z_mode, str) or z_mode.strip() not in VALID_WORLD_AXIS_ANCHOR_Z_MODES:
        raise ValueError(
            f"Invalid world_axis.strategy_params.anchor_z_mode={z_mode!r}; "
            f"expected one of {VALID_WORLD_AXIS_ANCHOR_Z_MODES}"
        )
    z_mode = z_mode.strip()
    if z_mode == "floor_contact" and not is_vertical:
        raise ValueError(
            f"world_axis.strategy_params.anchor_z_mode='floor_contact' requires a vertical axis_world "
            f"(|u_axis . (0,0,1)| >= {WORLD_AXIS_VERTICAL_DOT_MIN}, got {abs(u_axis[2]):.3f}); "
            "use 'mean_midpoint' for non-vertical axes."
        )
    out["anchor_z_mode"] = z_mode

    out["min_body_clearance_m"] = cs.validate_non_negative_float(
        params.get("min_body_clearance_m", DEFAULT_WORLD_AXIS_MIN_BODY_CLEARANCE_M),
        "world_axis.strategy_params.min_body_clearance_m",
    )
    return out


def _project_point_onto_two_balls(
    point: np.ndarray,
    center_a: np.ndarray,
    center_b: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Exact closed-form Euclidean projection of a 3D point onto ``B(center_a, radius) ∩ B(center_b, radius)``."""
    va = point - center_a
    na = float(np.linalg.norm(va))
    vb = point - center_b
    nb = float(np.linalg.norm(vb))
    if na <= radius and nb <= radius:
        return point.copy()

    proj_a = (center_a + va * (radius / na)) if na > radius else point.copy()
    if float(np.linalg.norm(proj_a - center_b)) <= radius + WORLD_AXIS_BALL_FEASIBLE_EPS:
        return proj_a

    proj_b = (center_b + vb * (radius / nb)) if nb > radius else point.copy()
    if float(np.linalg.norm(proj_b - center_a)) <= radius + WORLD_AXIS_BALL_FEASIBLE_EPS:
        return proj_b

    diff = center_a - center_b
    dist = float(np.linalg.norm(diff))
    if dist <= WORLD_AXIS_SEG_LEN_EPS:
        return proj_a
    midpoint = 0.5 * (center_a + center_b)
    half_dist = 0.5 * dist
    if half_dist >= radius:
        return midpoint
    axis_hat = diff / dist
    circle_r = math.sqrt(max(0.0, radius * radius - half_dist * half_dist))
    rel_m = point - midpoint
    v_perp = rel_m - float(np.dot(rel_m, axis_hat)) * axis_hat
    v_perp_n = float(np.linalg.norm(v_perp))
    if v_perp_n <= HORIZ_PROJ_EPS:
        return midpoint
    return midpoint + v_perp * (circle_r / v_perp_n)


def _segment_axis_perp_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    axis_origin: np.ndarray,
    u_axis: np.ndarray,
    max_abs_s: float | None = None,
) -> float:
    """Exact minimum perpendicular distance from 3D segment ``[p0, p1]`` to line ``axis_origin + s * u_axis``."""
    r0 = p0 - axis_origin
    r1 = p1 - axis_origin
    s0 = float(np.dot(r0, u_axis))
    s1 = float(np.dot(r1, u_axis))
    u_lo = 0.0
    u_hi = 1.0
    if max_abs_s is not None:
        ds = s1 - s0
        if abs(ds) <= WORLD_AXIS_SEG_LEN_EPS:
            if abs(s0) > max_abs_s:
                return float("inf")
        else:
            ua = (-max_abs_s - s0) / ds
            ub = (max_abs_s - s0) / ds
            u_lo = max(0.0, min(ua, ub))
            u_hi = min(1.0, max(ua, ub))
            if u_lo > u_hi:
                return float("inf")

    q0 = r0 - s0 * u_axis
    q1 = r1 - s1 * u_axis
    dq = q1 - q0
    len_sq = float(np.dot(dq, dq))
    if len_sq <= WORLD_AXIS_SEG_LEN_EPS:
        u_best = u_lo
    else:
        u_best = max(u_lo, min(u_hi, -float(np.dot(q0, dq)) / len_sq))
    return float(np.linalg.norm(q0 + u_best * dq))


def _compute_anatomical_posterior_perp(
    s_l: np.ndarray,
    s_r: np.ndarray,
    chest: np.ndarray,
    hips: np.ndarray | None,
    u_axis: np.ndarray,
) -> np.ndarray | None:
    """Compute orientation-invariant 3D anatomical posterior unit vector perpendicular to ``u_axis``."""
    if hips is None:
        return None
    chest_fwd = np.cross(s_l - s_r, chest - hips)
    cf_perp = chest_fwd - float(np.dot(chest_fwd, u_axis)) * u_axis
    cf_n = float(np.linalg.norm(cf_perp))
    if cf_n <= HORIZ_PROJ_EPS:
        return None
    return -(cf_perp / cf_n)


def _resolve_world_axis_body_clearance(
    base_off: np.ndarray,
    c_r: np.ndarray,
    c_l: np.ndarray,
    arm_reach: float,
    body_segments: Sequence[tuple[np.ndarray, np.ndarray]],
    axis_origin: np.ndarray,
    u_axis: np.ndarray,
    min_clearance: float,
    max_abs_s: float | None,
    e_out: np.ndarray | None,
    e_back: np.ndarray | None,
) -> np.ndarray:
    """Find minimum-norm root offset inside ``B(c_r, arm_reach) ∩ B(c_l, arm_reach)`` clearing ``body_segments``."""
    def _min_dist_at(off_v: np.ndarray) -> float:
        best_d = float("inf")
        for seg_a, seg_b in body_segments:
            d_val = _segment_axis_perp_distance(seg_a + off_v, seg_b + off_v, axis_origin, u_axis, max_abs_s)
            if d_val < best_d:
                best_d = d_val
        return best_d

    clr_base = _min_dist_at(base_off)
    if clr_base >= min_clearance:
        return base_off

    cand_dirs: list[np.ndarray] = []
    if e_out is not None and e_back is not None:
        half_pi = 0.5 * math.pi
        for idx in range(WORLD_AXIS_CONE_ANGLE_STEPS + 1):
            ang = half_pi * (float(idx) / float(WORLD_AXIS_CONE_ANGLE_STEPS))
            v_dir = math.cos(ang) * e_out + math.sin(ang) * e_back
            vn = float(np.linalg.norm(v_dir))
            if vn > HORIZ_PROJ_EPS:
                cand_dirs.append(v_dir / vn)
    elif e_out is not None:
        cand_dirs.append(e_out)
    elif e_back is not None:
        cand_dirs.append(e_back)
    else:
        return base_off

    max_rad = min_clearance * WORLD_AXIS_CLEARANCE_MAX_RAD_SCALE
    rad_step = max_rad / float(WORLD_AXIS_CLEARANCE_RAD_STEPS)
    best_feasible_cost = float("inf")
    best_feasible_off: np.ndarray | None = None
    best_any_clr = clr_base
    best_any_off = base_off

    for v_dir in cand_dirs:
        for step_i in range(1, WORLD_AXIS_CLEARANCE_RAD_STEPS + 1):
            rad = rad_step * float(step_i)
            cand = _project_point_onto_two_balls(base_off + rad * v_dir, c_r, c_l, arm_reach)
            c_val = _min_dist_at(cand)
            if c_val > best_any_clr:
                best_any_clr = c_val
                best_any_off = cand
            if c_val >= min_clearance:
                lo_r = max(0.0, rad - rad_step)
                hi_r = rad
                hi_off = cand
                for _ in range(WORLD_AXIS_CLEARANCE_BISECT_ITERS):
                    mid_r = 0.5 * (lo_r + hi_r)
                    mid_off = _project_point_onto_two_balls(base_off + mid_r * v_dir, c_r, c_l, arm_reach)
                    if _min_dist_at(mid_off) >= min_clearance:
                        hi_r = mid_r
                        hi_off = mid_off
                    else:
                        lo_r = mid_r
                cost = float(np.linalg.norm(hi_off - base_off))
                if cost < best_feasible_cost:
                    best_feasible_cost = cost
                    best_feasible_off = hi_off
                break

    return best_feasible_off if best_feasible_off is not None else best_any_off


def _rodrigues_rot_mat(axis_unit: np.ndarray, angle_rad: float) -> np.ndarray:
    """Build a 3x3 right-handed rotation matrix for rotation by ``angle_rad`` around unit ``axis_unit``."""
    if abs(angle_rad) <= WORLD_AXIS_SEG_LEN_EPS:
        return np.eye(3, dtype=np.float64)
    ax = np.asarray(axis_unit, dtype=np.float64)
    kx, ky, kz = float(ax[0]), float(ax[1]), float(ax[2])
    k_mat = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.eye(3, dtype=np.float64) + s * k_mat + (1.0 - c) * (k_mat @ k_mat)


def _compute_orbit_plane_align_rots(
    chest: np.ndarray,
    hips: np.ndarray | None,
    u_axis: np.ndarray,
) -> np.ndarray | None:
    """Estimate gravity-pitch calibration aligning a horizontal multi-azimuth orbit plane to ``u_axis``."""
    if hips is None:
        return None
    T = int(len(chest))
    if T < WORLD_AXIS_ORBIT_ALIGN_MIN_FRAMES:
        return None

    v_raw = chest - hips
    norms = np.linalg.norm(v_raw, axis=1)
    valid = norms > HORIZ_PROJ_EPS
    if int(np.sum(valid)) < WORLD_AXIS_ORBIT_ALIGN_MIN_FRAMES:
        return None
    v_sp = np.zeros_like(v_raw)
    v_sp[valid] = v_raw[valid] / norms[valid, None]

    abs_ax = np.abs(np.sum(v_sp * u_axis[None, :], axis=1))
    span_ax = max(HORIZ_PROJ_EPS, WORLD_AXIS_ORBIT_ALIGN_SPINE_HI - WORLD_AXIS_ORBIT_ALIGN_SPINE_LO)
    u_lin = np.clip((WORLD_AXIS_ORBIT_ALIGN_SPINE_HI - abs_ax) / span_ax, 0.0, 1.0)
    w_raw = u_lin * u_lin * (WORLD_AXIS_ORBIT_ALIGN_SMOOTHSTEP_COEFF - 2.0 * u_lin)
    w_raw = np.where(valid, w_raw, 0.0)

    seed_idx = np.flatnonzero(w_raw > WORLD_AXIS_ORBIT_ACTIVE_WEIGHT_MIN)
    if len(seed_idx) < WORLD_AXIS_ORBIT_ALIGN_MIN_FRAMES:
        return None

    ref_v = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(u_axis[0])) < WORLD_AXIS_REF_AXIS_THRESH
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    b1 = ref_v - float(np.dot(ref_v, u_axis)) * u_axis
    b1 = b1 / float(np.linalg.norm(b1))
    b2 = np.cross(u_axis, b1)
    b2 = b2 / float(np.linalg.norm(b2))

    seed_vecs = v_sp[seed_idx]
    az_seed = np.arctan2(seed_vecs @ b2, seed_vecs @ b1)
    sweep_deg = math.degrees(float(np.max(np.unwrap(az_seed)) - np.min(np.unwrap(az_seed))))
    if sweep_deg < WORLD_AXIS_ORBIT_ALIGN_MIN_SWEEP_DEG:
        return None

    w_filled = w_raw.copy()
    for k in range(len(seed_idx) - 1):
        g0 = int(seed_idx[k])
        g1 = int(seed_idx[k + 1])
        gap = g1 - g0 - 1
        if 0 < gap <= WORLD_AXIS_ORBIT_MAX_INTERIOR_GAP:
            seg_ax = abs_ax[g0 + 1 : g1]
            if bool(np.all(valid[g0 + 1 : g1])) and float(np.max(seg_ax)) < WORLD_AXIS_ORBIT_UPRIGHT_ABORT_SIN:
                w_filled[g0 : g1 + 1] = np.maximum(w_filled[g0 : g1 + 1], 1.0)

    w_orb = gaussian_smooth_1d(w_filled[:, None], sigma=WORLD_AXIS_ORBIT_ALIGN_SMOOTH_SIGMA)[:, 0]
    w_orb = np.clip(w_orb, 0.0, 1.0)
    orbit_idx = np.flatnonzero(w_orb > WORLD_AXIS_ORBIT_ACTIVE_WEIGHT_MIN)
    if len(orbit_idx) < WORLD_AXIS_ORBIT_ALIGN_MIN_FRAMES:
        return None
    orb_vecs = v_sp[seed_idx]

    max_rad = math.radians(WORLD_AXIS_ORBIT_ALIGN_MAX_TILT_DEG)
    centered = orb_vecs - np.mean(orb_vecs, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    n_plane = vt[-1]
    if float(np.dot(n_plane, u_axis)) < 0.0:
        n_plane = -n_plane
    n_norm = float(np.linalg.norm(n_plane))
    cal_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    cal_angle = 0.0
    if n_norm > HORIZ_PROJ_EPS:
        n_plane = n_plane / n_norm
        raw_ax = np.cross(n_plane, u_axis)
        sin_a = float(np.linalg.norm(raw_ax))
        if sin_a > HORIZ_PROJ_EPS:
            cal_axis = raw_ax / sin_a
            cos_a = max(-1.0, min(1.0, float(np.dot(n_plane, u_axis))))
            cal_angle = min(max_rad, math.atan2(sin_a, cos_a))

    r_pca_full = _rodrigues_rot_mat(cal_axis, cal_angle)
    v_after_pca = (r_pca_full @ v_sp.T).T
    max_res_sin = float(np.max(np.abs(v_after_pca[orbit_idx] @ u_axis)))
    if cal_angle <= HORIZ_PROJ_EPS and max_res_sin <= HORIZ_PROJ_EPS:
        return None

    rots = np.zeros((T, 3, 3), dtype=np.float64)
    for t in range(T):
        w_t = float(w_orb[t])
        if not valid[t] or w_t <= HORIZ_PROJ_EPS:
            rots[t] = np.eye(3, dtype=np.float64)
            continue
        r1 = _rodrigues_rot_mat(cal_axis, cal_angle * w_t)
        v1 = r1 @ v_sp[t]
        v_perp = v1 - float(np.dot(v1, u_axis)) * u_axis
        p_nrm = float(np.linalg.norm(v_perp))
        raw_res_ang = math.asin(max(-1.0, min(1.0, float(np.dot(v1, u_axis)))))
        res_ang = max(-max_rad, min(max_rad, raw_res_ang)) * w_t
        if p_nrm <= HORIZ_PROJ_EPS or abs(res_ang) <= HORIZ_PROJ_EPS:
            rots[t] = r1
            continue
        v_perp = v_perp / p_nrm
        hinge = np.cross(u_axis, v_perp)
        h_nrm = float(np.linalg.norm(hinge))
        if h_nrm <= HORIZ_PROJ_EPS:
            rots[t] = r1
            continue
        r2 = _rodrigues_rot_mat(hinge / h_nrm, res_ang)
        rots[t] = r2 @ r1
    return rots


def _build_world_axis_body_segments(kin_eff: BodyKinematicsInput, t: int) -> list[tuple[np.ndarray, np.ndarray]]:
    segs: list[tuple[np.ndarray, np.ndarray]] = []
    if kin_eff.head_base is not None and kin_eff.head_top is not None:
        segs.append((kin_eff.head_base[t], kin_eff.head_top[t]))
        segs.append((kin_eff.C_ch[t], kin_eff.head_base[t]))
    elif kin_eff.head_base is not None:
        segs.append((kin_eff.C_ch[t], kin_eff.head_base[t]))
    elif kin_eff.head_top is not None:
        segs.append((kin_eff.C_ch[t], kin_eff.head_top[t]))
    if kin_eff.hips is not None:
        segs.append((kin_eff.hips[t], kin_eff.C_ch[t]))
    else:
        segs.append((kin_eff.C_ch[t], kin_eff.C_ch[t]))
    return segs


def solve_world_axis_with_aux(
    kin: BodyKinematicsInput,
    cfg: dict,
    weapon_spec: WeaponSpec,
) -> tuple[WeaponTrajectoryPlan, _WorldAxisSolverAux]:
    """Solve `world_axis` weapon trajectory and private internal solver data for `retarget_motion.py`."""
    params = _validate_world_axis_params(cfg["strategy_params"] if "strategy_params" in cfg else {})
    if cfg.get("anchor_mode") is not None or ("anchor_mode" in cfg and cfg["anchor_mode"] is not None):
        raise ValueError(
            "weapon_strategy='world_axis' manages its own world anchor and cannot be combined with top-level anchor_mode."
        )
    T = kin.num_frames
    u_axis = np.asarray(params["axis_world"], dtype=np.float64)
    front_hand = str(cfg.get("front_hand") or cs.DEFAULT_FRONT_HAND).upper()
    min_sep = _cfg_float(cfg, "min_sep", _WS_POL.min_sep)
    max_sep = _cfg_float(cfg, "max_sep", _WS_POL.max_sep)
    floor_z = _cfg_float(cfg, "floor_z", cs.DEFAULT_FLOOR_Z_M)

    body_tilt_rots = _compute_orbit_plane_align_rots(kin.C_ch, kin.hips, u_axis)
    if body_tilt_rots is not None:
        piv = 0.5 * (kin.W_r + kin.W_l)

        def _rot_arr(arr: np.ndarray | None) -> np.ndarray | None:
            if arr is None:
                return None
            rel = arr - piv
            return piv + np.einsum("tij,tj->ti", body_tilt_rots, rel)

        kin_eff = BodyKinematicsInput(
            C_ch=_rot_arr(kin.C_ch),
            S_l=_rot_arr(kin.S_l),
            E_l=_rot_arr(kin.E_l),
            W_l=_rot_arr(kin.W_l),
            S_r=_rot_arr(kin.S_r),
            E_r=_rot_arr(kin.E_r),
            W_r=_rot_arr(kin.W_r),
            j3_wrist_l=kin.j3_wrist_l,
            j3_wrist_r=kin.j3_wrist_r,
            video_weapon_pitch_deg=kin.video_weapon_pitch_deg,
            hips=_rot_arr(kin.hips),
            knee_l=_rot_arr(kin.knee_l),
            knee_r=_rot_arr(kin.knee_r),
            head_base=_rot_arr(kin.head_base),
            head_top=_rot_arr(kin.head_top),
        )
    else:
        kin_eff = kin

    ch_fwds, raw_pr, raw_pl = compute_chest_fwds_and_poles(kin_eff)
    g_raw = 0.5 * (kin_eff.W_r + kin_eff.W_l)

    xy_mode = params["anchor_xy_mode"]
    if xy_mode == "mean_midpoint":
        ax_x, ax_y = float(np.mean(g_raw[:, 0])), float(np.mean(g_raw[:, 1]))
    else:
        ax_x, ax_y = float(g_raw[0, 0]), float(g_raw[0, 1])

    z_mode = params["anchor_z_mode"]
    if z_mode == "floor_contact" and weapon_spec.enabled and weapon_spec.length_m is not None and abs(float(u_axis[2])) > HORIZ_PROJ_EPS:
        ax_z = floor_z + weapon_spec.half_length_m * abs(float(u_axis[2]))
    else:
        ax_z = float(np.mean(g_raw[:, 2]))

    c_world = np.array([ax_x, ax_y, ax_z], dtype=np.float64)
    rail_lo, rail_hi = (
        (float(weapon_spec.rail_bounds_y[0]), float(weapon_spec.rail_bounds_y[1]))
        if (weapon_spec.enabled and weapon_spec.rail_bounds_y is not None)
        else (None, None)
    )

    l_reach_eff = _cfg_float(cfg, "l_reach_ratio", _WS_POL.l_reach_ratio)
    len_r = np.linalg.norm(kin_eff.E_r - kin_eff.S_r, axis=1) + np.linalg.norm(kin_eff.W_r - kin_eff.E_r, axis=1)
    len_l = np.linalg.norm(kin_eff.E_l - kin_eff.S_l, axis=1) + np.linalg.norm(kin_eff.W_l - kin_eff.E_l, axis=1)
    arm_reach = max(
        DEFAULT_WORLD_AXIS_MIN_ARM_REACH_M,
        float(np.median(np.minimum(len_r, len_l))) * l_reach_eff * WORLD_AXIS_SMOOTH_REACH_SAFETY,
    )

    min_clearance = float(params["min_body_clearance_m"])
    prop_half_len = (
        weapon_spec.half_length_m
        if (weapon_spec.enabled and weapon_spec.length_m is not None)
        else None
    )
    max_abs_s = (prop_half_len + min_clearance) if prop_half_len is not None else None
    g_axial_ref = np.mean(g_raw, axis=0) if xy_mode == "mean_midpoint" else g_raw[0]
    explicit_hand_sep = float(cfg["hand_sep"]) if cfg.get("hand_sep") is not None else None
    raw_proj_seps = np.abs(np.sum((kin_eff.W_r - kin_eff.W_l) * u_axis[None, :], axis=1))
    sep_ref = (
        max(min_sep, min(max_sep, explicit_hand_sep))
        if explicit_hand_sep is not None
        else max(min_sep, min(max_sep, float(np.median(raw_proj_seps))))
    )
    raw_root_off = np.zeros((T, 3), dtype=np.float64)
    raw_s_r = np.zeros(T, dtype=np.float64)
    raw_seps = np.zeros(T, dtype=np.float64)

    for t in range(T):
        delta = g_raw[t] - c_world
        err_perp = delta - float(np.dot(delta, u_axis)) * u_axis
        err_axial = float(np.dot(g_raw[t] - g_axial_ref, u_axis)) * u_axis
        off_t = -(err_perp + err_axial)

        wr_sh = kin_eff.W_r[t] + off_t
        wl_sh = kin_eff.W_l[t] + off_t
        sr_proj = float(np.dot(wr_sh - c_world, u_axis))
        sl_proj = float(np.dot(wl_sh - c_world, u_axis))
        s_mid = 0.5 * (sr_proj + sl_proj)
        sep_t = sep_ref
        if rail_lo is not None and rail_hi is not None:
            max_span = max(DEFAULT_WORLD_AXIS_MIN_SPAN_M, rail_hi - rail_lo)
            sep_t = min(sep_t, max_span)
            s_mid = max(rail_lo + 0.5 * sep_t, min(rail_hi - 0.5 * sep_t, s_mid))
        s_r_t = (s_mid + 0.5 * sep_t) if front_hand == "R" else (s_mid - 0.5 * sep_t)
        s_l_t = (s_mid - 0.5 * sep_t) if front_hand == "R" else (s_mid + 0.5 * sep_t)

        p_r = c_world + s_r_t * u_axis
        p_l = c_world + s_l_t * u_axis
        c_r = p_r - kin_eff.S_r[t]
        c_l = p_l - kin_eff.S_l[t]
        feasible_off = _project_point_onto_two_balls(off_t, c_r, c_l, arm_reach)

        if min_clearance > 0.0:
            body_segments = _build_world_axis_body_segments(kin_eff, t)
            body_ref = (kin_eff.hips[t] if kin_eff.hips is not None else kin_eff.C_ch[t]) + feasible_off
            out_vec = (body_ref - c_world) - float(np.dot(body_ref - c_world, u_axis)) * u_axis
            out_n = float(np.linalg.norm(out_vec))
            e_out = (out_vec / out_n) if out_n > HORIZ_PROJ_EPS else None
            e_back = _compute_anatomical_posterior_perp(
                kin_eff.S_l[t],
                kin_eff.S_r[t],
                kin_eff.C_ch[t],
                kin_eff.hips[t] if kin_eff.hips is not None else None,
                u_axis,
            )
            feasible_off = _resolve_world_axis_body_clearance(
                feasible_off,
                c_r,
                c_l,
                arm_reach,
                body_segments,
                c_world,
                u_axis,
                min_clearance,
                max_abs_s,
                e_out,
                e_back,
            )

        raw_root_off[t] = feasible_off
        raw_s_r[t] = s_r_t
        raw_seps[t] = sep_t

    sm_root_off = gaussian_smooth_1d(raw_root_off, sigma=DEFAULT_WORLD_AXIS_ROOT_SMOOTH_SIGMA)
    sm_seps = gaussian_smooth_1d(raw_seps, sigma=SMOOTH_SIGMA_SEP_STD)
    sm_s_r = gaussian_smooth_1d(raw_s_r, sigma=SMOOTH_SIGMA_SEP_STD)
    if rail_lo is not None and rail_hi is not None:
        max_span = max(DEFAULT_WORLD_AXIS_MIN_SPAN_M, rail_hi - rail_lo)
        sm_seps = np.clip(sm_seps, min(min_sep, max_span), min(max_sep, max_span))
        if front_hand == "R":
            sm_s_r = np.clip(sm_s_r, rail_lo + sm_seps, rail_hi)
        else:
            sm_s_r = np.clip(sm_s_r, rail_lo, rail_hi - sm_seps)
    else:
        sm_seps = np.clip(sm_seps, min_sep, max_sep)

    for t in range(T):
        s_r_f = float(sm_s_r[t])
        sep_f = float(sm_seps[t])
        s_l_f = (s_r_f - sep_f) if front_hand == "R" else (s_r_f + sep_f)
        c_r_f = (c_world + s_r_f * u_axis) - kin_eff.S_r[t]
        c_l_f = (c_world + s_l_f * u_axis) - kin_eff.S_l[t]
        proj_f = _project_point_onto_two_balls(sm_root_off[t], c_r_f, c_l_f, arm_reach)
        if min_clearance > 0.0:
            body_segments = _build_world_axis_body_segments(kin_eff, t)
            body_ref = (kin_eff.hips[t] if kin_eff.hips is not None else kin_eff.C_ch[t]) + proj_f
            out_vec = (body_ref - c_world) - float(np.dot(body_ref - c_world, u_axis)) * u_axis
            out_n = float(np.linalg.norm(out_vec))
            e_out = (out_vec / out_n) if out_n > HORIZ_PROJ_EPS else None
            e_back = _compute_anatomical_posterior_perp(
                kin_eff.S_l[t],
                kin_eff.S_r[t],
                kin_eff.C_ch[t],
                kin_eff.hips[t] if kin_eff.hips is not None else None,
                u_axis,
            )
            proj_f = _resolve_world_axis_body_clearance(
                proj_f,
                c_r_f,
                c_l_f,
                arm_reach,
                body_segments,
                c_world,
                u_axis,
                min_clearance,
                max_abs_s,
                e_out,
                e_back,
            )
        sm_root_off[t] = proj_f

    dirs = np.tile(u_axis, (T, 1))
    custom_anchors = c_world[None, :] + sm_s_r[:, None] * u_axis[None, :]
    plan = WeaponTrajectoryPlan(
        dirs=dirs,
        seps=sm_seps,
        poles_r=gaussian_smooth_1d(raw_pr, sigma=SMOOTH_SIGMA_POLE_STD),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=SMOOTH_SIGMA_POLE_STD),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=SMOOTH_SIGMA_CHEST_FWD),
        anchor_mode="custom",
        custom_anchors=custom_anchors,
        defaults={"l_reach_ratio": _WS_POL.l_reach_ratio},
    )
    aux = _WorldAxisSolverAux(
        root_offset_xyz=sm_root_off,
        body_tilt_rots=body_tilt_rots,
        s_r_rails=sm_s_r,
        pin_in_world=True,
    )
    return plan, aux


def _strategy_world_axis(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    """Built-in geometric primitive locking the weapon rail to a stationary world-space axis."""
    plan, _ = solve_world_axis_with_aux(kin, cfg, weapon_spec)
    return plan


def _strategy_planar_fit(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    _validate_empty_strategy_params("planar_fit", cfg["strategy_params"] if "strategy_params" in cfg else {})
    ch_fwds, raw_pr, raw_pl = compute_chest_fwds_and_poles(kin)
    raw_dirs, raw_seps = compute_raw_wrist_diff_and_seps(kin, cfg)
    sm_dirs = stabilize_weapon_axis_planar(
        raw_dirs,
        max_pitch_deg=_cfg_float(cfg, "max_pitch_deg", _WS_POL.max_pitch_deg),
        smooth_sigma=_cfg_float(cfg, "dir_smooth_sigma", _WS_POL.dir_smooth_planar_fit),
    )
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=SMOOTH_SIGMA_SEP_HIGH),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=SMOOTH_SIGMA_POLE_HIGH),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=SMOOTH_SIGMA_POLE_HIGH),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=SMOOTH_SIGMA_CHEST_FWD),
        anchor_mode="wrist_r",
        defaults={"l_reach_ratio": _WS_POL.l_reach_ratio, "plane_z_blend": _WS_POL.plane_z_blend_guard},
    )


# ---------------------------------------------------------------------------
# StrategyRegistry & External `--plugin` Loader
# ---------------------------------------------------------------------------


WeaponStrategyFn = Callable[[BodyKinematicsInput, dict, WeaponSpec], WeaponTrajectoryPlan]
StrategyParamsValidatorFn = Callable[[Mapping[str, Any]], Mapping[str, Any]]
PostureModifierFn = Callable[[Any, dict[str, Any]], Any]

PRE_WEAPON_SOLVE_REQUIRED_KEYS: tuple[str, ...] = (
    "r_tgt",
    "sep",
    "sdir",
    "front_hand",
    "pole_r",
    "pole_l",
    "pref_r_p",
    "pref_l_p",
    "s_r_rail",
    "s_l_rail",
)


def _validate_vec3_any(val: Any, field_name: str, *, require_nonzero: bool = False, ctx: str = "") -> tuple[float, float, float]:
    if isinstance(val, (str, bytes, Mapping)):
        raise ValueError(f"pre_weapon_solve{ctx} field {field_name!r} must be a 3-vector, got {type(val).__name__}")
    try:
        items = list(val)
    except TypeError as exc:
        raise ValueError(f"pre_weapon_solve{ctx} field {field_name!r} must be a 3-vector, got {type(val).__name__}") from exc
    if len(items) != 3:
        raise ValueError(f"pre_weapon_solve{ctx} field {field_name!r} must have 3 components, got {len(items)}")
    coords: list[float] = []
    for i, c in enumerate(items):
        if isinstance(c, bool):
            raise ValueError(f"pre_weapon_solve{ctx} field {field_name}[{i}] must be numeric, got bool")
        try:
            f = float(c)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"pre_weapon_solve{ctx} field {field_name}[{i}] must be finite numeric, got {c!r}") from exc
        if not math.isfinite(f):
            raise ValueError(f"pre_weapon_solve{ctx} field {field_name}[{i}] must be finite, got {c!r}")
        coords.append(f)
    if require_nonzero:
        nrm = math.sqrt(coords[0] * coords[0] + coords[1] * coords[1] + coords[2] * coords[2])
        if nrm <= VEC_NORM_EPS:
            raise ValueError(f"pre_weapon_solve{ctx} field {field_name!r} must be non-zero, got norm={nrm:.3e}")
        return (coords[0] / nrm, coords[1] / nrm, coords[2] / nrm)
    return (coords[0], coords[1], coords[2])


def validate_pre_weapon_solve_inputs(
    solve: Mapping[str, Any],
    *,
    modifier_name: str = "",
) -> dict[str, Any]:
    """Fail-closed validation of mutable `ctx['solve']` inputs after a `pre_weapon_solve` posture modifier."""
    ctx = f" after modifier {modifier_name!r}" if modifier_name else ""
    if not isinstance(solve, Mapping):
        raise ValueError(f"pre_weapon_solve{ctx} requires a mapping 'solve' dict, got {type(solve).__name__}")
    missing = [k for k in PRE_WEAPON_SOLVE_REQUIRED_KEYS if k not in solve]
    if missing:
        raise ValueError(f"pre_weapon_solve{ctx} missing required solve key(s): {missing}")
    extra = sorted(set(solve.keys()) - set(PRE_WEAPON_SOLVE_REQUIRED_KEYS))
    if extra:
        raise ValueError(f"pre_weapon_solve{ctx} contains unexpected solve key(s): {extra}")
    front_hand = solve["front_hand"]
    if not isinstance(front_hand, str) or front_hand not in cs.VALID_HAND_SIDES:
        raise ValueError(f"pre_weapon_solve{ctx} invalid front_hand={front_hand!r}; expected 'L' or 'R'")
    sep = cs.validate_finite_float(solve["sep"], f"pre_weapon_solve{ctx}.sep", positive=True)
    s_r_rail = cs.validate_finite_float(solve["s_r_rail"], f"pre_weapon_solve{ctx}.s_r_rail")
    s_l_rail = cs.validate_finite_float(solve["s_l_rail"], f"pre_weapon_solve{ctx}.s_l_rail")
    r_tgt = _validate_vec3_any(solve["r_tgt"], "r_tgt", require_nonzero=False, ctx=ctx)
    sdir = _validate_vec3_any(solve["sdir"], "sdir", require_nonzero=True, ctx=ctx)
    pole_r = _validate_vec3_any(solve["pole_r"], "pole_r", require_nonzero=True, ctx=ctx)
    pole_l = _validate_vec3_any(solve["pole_l"], "pole_l", require_nonzero=True, ctx=ctx)
    pref_r_p = None if solve["pref_r_p"] is None else _validate_vec3_any(solve["pref_r_p"], "pref_r_p", require_nonzero=True, ctx=ctx)
    pref_l_p = None if solve["pref_l_p"] is None else _validate_vec3_any(solve["pref_l_p"], "pref_l_p", require_nonzero=True, ctx=ctx)
    return {
        "r_tgt": r_tgt,
        "sep": sep,
        "sdir": sdir,
        "front_hand": front_hand,
        "pole_r": pole_r,
        "pole_l": pole_l,
        "pref_r_p": pref_r_p,
        "pref_l_p": pref_l_p,
        "s_r_rail": s_r_rail,
        "s_l_rail": s_l_rail,
    }


def run_pre_weapon_solve_modifiers(
    arm: Any,
    modifiers: Sequence[tuple[str, PostureModifierFn]],
    *,
    frame: int,
    total_frames: int,
    cfg: dict[str, Any],
    w_air: float,
    video_weapon_pitch_deg: float | None,
    profile: RigProfile,
    solve_inputs: dict[str, Any],
    s_l_rail_fixed: float | None = None,
    vec_ctor: Callable[[Sequence[float]], Any] = tuple,
) -> dict[str, Any]:
    """Run ordered `pre_weapon_solve` modifiers with per-step fail-closed validation and rail recomputation."""
    for m_name, m_fn in modifiers:
        step_sep = float(solve_inputs["sep"])
        step_front = str(solve_inputs["front_hand"])
        step_sr = float(solve_inputs["s_r_rail"])
        step_sl = float(solve_inputs["s_l_rail"])
        m_fn(
            arm,
            {
                "frame": frame,
                "total_frames": total_frames,
                "cfg": cfg,
                "w_air": w_air,
                "phase": "pre_weapon_solve",
                "video_weapon_pitch_deg": video_weapon_pitch_deg,
                "profile": profile,
                "solve": solve_inputs,
            },
        )
        validated = validate_pre_weapon_solve_inputs(solve_inputs, modifier_name=m_name)
        solve_inputs["r_tgt"] = vec_ctor(validated["r_tgt"])
        solve_inputs["sep"] = validated["sep"]
        solve_inputs["sdir"] = vec_ctor(validated["sdir"])
        solve_inputs["front_hand"] = validated["front_hand"]
        solve_inputs["pole_r"] = vec_ctor(validated["pole_r"])
        solve_inputs["pole_l"] = vec_ctor(validated["pole_l"])
        solve_inputs["pref_r_p"] = vec_ctor(validated["pref_r_p"]) if validated["pref_r_p"] is not None else None
        solve_inputs["pref_l_p"] = vec_ctor(validated["pref_l_p"]) if validated["pref_l_p"] is not None else None
        if (
            (validated["sep"] != step_sep or validated["front_hand"] != step_front)
            and validated["s_r_rail"] == step_sr
            and validated["s_l_rail"] == step_sl
        ):
            fh = validated["front_hand"]
            sep_now = validated["sep"]
            if s_l_rail_fixed is not None:
                solve_inputs["s_l_rail"] = step_sl
                solve_inputs["s_r_rail"] = (step_sl - sep_now) if fh == "L" else (step_sl + sep_now)
            else:
                solve_inputs["s_r_rail"] = step_sr
                solve_inputs["s_l_rail"] = (step_sr + sep_now) if fh == "L" else (step_sr - sep_now)
        else:
            solve_inputs["s_r_rail"] = validated["s_r_rail"]
            solve_inputs["s_l_rail"] = validated["s_l_rail"]
    return solve_inputs


def validate_weapon_trajectory_plan(
    plan: Any,
    expected_frames: int,
    strategy_name: str,
) -> WeaponTrajectoryPlan:
    """Fail-fast shape and type validation for any built-in or `--plugin` `WeaponTrajectoryPlan`."""
    if not isinstance(plan, WeaponTrajectoryPlan):
        raise TypeError(
            f"weapon_strategy {strategy_name!r} must return a WeaponTrajectoryPlan, got {type(plan).__name__}"
        )
    T = int(expected_frames)
    for field_name, exp_shape in (
        ("dirs", (T, 3)),
        ("poles_r", (T, 3)),
        ("poles_l", (T, 3)),
        ("chest_fwds", (T, 3)),
        ("seps", (T,)),
    ):
        arr = np.asarray(getattr(plan, field_name), dtype=np.float64)
        if arr.shape != exp_shape:
            raise ValueError(
                f"weapon_strategy {strategy_name!r} returned {field_name} with shape {arr.shape}, expected {exp_shape}"
            )
    if plan.anchor_mode not in VALID_PLAN_ANCHOR_MODES:
        raise ValueError(
            f"weapon_strategy {strategy_name!r} returned unknown anchor_mode={plan.anchor_mode!r}; "
            f"expected one of {VALID_PLAN_ANCHOR_MODES}"
        )
    if plan.anchor_mode == "custom" and plan.custom_anchors is None:
        raise ValueError(
            f"weapon_strategy {strategy_name!r} uses anchor_mode='custom' but returned custom_anchors=None"
        )
    if plan.custom_anchors is not None:
        ca = np.asarray(plan.custom_anchors, dtype=np.float64)
        if ca.shape != (T, 3):
            raise ValueError(
                f"weapon_strategy {strategy_name!r} returned custom_anchors with shape {ca.shape}, expected {(T, 3)}"
            )
    if plan.body_yaws_rad is not None:
        by = np.asarray(plan.body_yaws_rad, dtype=np.float64)
        if by.shape != (T,):
            raise ValueError(
                f"weapon_strategy {strategy_name!r} returned body_yaws_rad with shape {by.shape}, expected {(T,)}"
            )
    cs.validate_plan_defaults(plan.defaults, strategy_name=strategy_name)
    return plan


def apply_recipe_plan_overrides(plan: WeaponTrajectoryPlan, cfg: dict | MotionActionRecipe | FbxActionRecipe) -> WeaponTrajectoryPlan:
    """Apply declarative `ActionRecipe` overrides (such as `anchor_mode`) onto a validated plan."""
    raw_am = cfg.anchor_mode if isinstance(cfg, (MotionActionRecipe, FbxActionRecipe)) else cfg.get("anchor_mode")
    raw_ws = cfg.weapon_strategy if isinstance(cfg, (MotionActionRecipe, FbxActionRecipe)) else cfg.get("weapon_strategy")
    if raw_am is not None or (isinstance(cfg, Mapping) and "anchor_mode" in cfg):
        if str(raw_ws or "").strip() == "world_axis":
            raise ValueError(
                "weapon_strategy='world_axis' manages its own world anchor and cannot be combined with top-level anchor_mode."
            )
        if not isinstance(raw_am, str) or raw_am.strip() not in VALID_RECIPE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid anchor_mode={raw_am!r}; expected one of {VALID_RECIPE_ANCHOR_MODES}"
            )
        override_am = raw_am.strip()
        if plan.anchor_mode == "custom" and override_am != "custom":
            plan.custom_anchors = None
        plan.anchor_mode = override_am
    return plan


class StrategyRegistry:
    """Stateless-per-run registry of weapon strategies, denoise strategies, posture modifiers, and QualityGateContracts."""

    def __init__(self) -> None:
        self._weapon_strategies: dict[str, WeaponStrategyFn] = {}
        self._weapon_strategy_validators: dict[str, StrategyParamsValidatorFn] = {}
        self._denoise_strategies: dict[str, mf.DenoiseStrategyFn] = {}
        self._posture_modifiers: dict[str, PostureModifierFn] = {}
        self._quality_gate_contracts: dict[str, QualityGateContract] = {}
        self._loaded_plugins: set[Path] = set()

    def register_denoise_strategy(
        self,
        name: str,
        fn: mf.DenoiseStrategyFn,
        *,
        overwrite: bool = False,
    ) -> None:
        key = str(name).strip()
        if not key:
            raise ValueError("denoise_strategy name must be a non-empty string.")
        if not callable(fn):
            raise ValueError(f"denoise_strategy {key!r} must be callable.")
        if key in self._denoise_strategies and not overwrite:
            raise ValueError(f"denoise_strategy {key!r} is already registered (pass overwrite=True to replace).")
        self._denoise_strategies[key] = fn

    def get_denoise_strategy(self, name: str) -> mf.DenoiseStrategyFn:
        key = str(name).strip()
        if key not in self._denoise_strategies:
            avail = ", ".join(sorted(self._denoise_strategies))
            raise ValueError(f"Unknown denoise_mode={key!r}; available: [{avail}]")
        return self._denoise_strategies[key]

    def list_denoise_strategies(self) -> tuple[str, ...]:
        return tuple(self._denoise_strategies.keys())

    def register_weapon_strategy(
        self,
        name: str,
        fn: WeaponStrategyFn,
        *,
        overwrite: bool = False,
        params_validator: StrategyParamsValidatorFn | None = None,
    ) -> None:
        key = str(name).strip()
        if not key:
            raise ValueError("weapon_strategy name must be a non-empty string.")
        if not callable(fn):
            raise ValueError(f"weapon_strategy {key!r} must be callable.")
        if params_validator is not None and not callable(params_validator):
            raise ValueError(f"weapon_strategy {key!r} params_validator must be callable.")
        if key in self._weapon_strategies and not overwrite:
            raise ValueError(f"weapon_strategy {key!r} is already registered (pass overwrite=True to replace).")
        self._weapon_strategies[key] = fn
        if params_validator is not None:
            self._weapon_strategy_validators[key] = params_validator
        elif key in self._weapon_strategy_validators:
            del self._weapon_strategy_validators[key]

    def validate_weapon_strategy_params(self, name: str, strategy_params: Mapping[str, Any]) -> Mapping[str, Any]:
        """Run optional registered `params_validator` for `weapon_strategy` fail-closed at recipe parse time."""
        key = str(name).strip()
        self.get_weapon_strategy(key)
        validator = self._weapon_strategy_validators.get(key)
        if validator is not None:
            return validator(strategy_params)
        return strategy_params

    def get_weapon_strategy(self, name: str) -> WeaponStrategyFn:
        key = str(name).strip()
        if key not in self._weapon_strategies:
            avail = ", ".join(sorted(self._weapon_strategies))
            raise ValueError(f"Unknown weapon_strategy={key!r}; available: [{avail}]")
        return self._weapon_strategies[key]

    def list_weapon_strategies(self) -> tuple[str, ...]:
        return tuple(self._weapon_strategies.keys())

    def register_posture_modifier(self, name: str, fn: PostureModifierFn, *, overwrite: bool = False) -> None:
        key = str(name).strip()
        if not key:
            raise ValueError("posture_modifier name must be a non-empty string.")
        if not callable(fn):
            raise ValueError(f"posture_modifier {key!r} must be callable.")
        if key in self._posture_modifiers and not overwrite:
            raise ValueError(f"posture_modifier {key!r} is already registered (pass overwrite=True to replace).")
        self._posture_modifiers[key] = fn

    def get_posture_modifier(self, name: str) -> PostureModifierFn:
        key = str(name).strip()
        if key not in self._posture_modifiers:
            avail = ", ".join(sorted(self._posture_modifiers))
            raise ValueError(f"Unknown posture_modifier={key!r}; available: [{avail}]")
        return self._posture_modifiers[key]

    def list_posture_modifiers(self) -> tuple[str, ...]:
        return tuple(self._posture_modifiers.keys())

    @staticmethod
    def _extract_quality_gate_preset_spec(spec: Mapping[str, Any]) -> str | None:
        """Validate optional `preset` key in a QualityGateContract mapping (fail closed on non-string/blank)."""
        if "preset" not in spec:
            return None
        raw_preset = spec["preset"]
        if not isinstance(raw_preset, str) or not raw_preset.strip():
            raise ValueError(
                f"quality_gate['preset'] must be a non-empty string when present, got {raw_preset!r}."
            )
        return raw_preset.strip()

    def register_quality_gate_contract(
        self,
        name: str,
        contract: QualityGateContract | Mapping[str, Any],
        *,
        overwrite: bool = False,
    ) -> None:
        key = str(name).strip()
        if not key:
            raise ValueError("quality_gate name must be a non-empty string.")
        if key in self._quality_gate_contracts and not overwrite:
            raise ValueError(f"quality_gate {key!r} is already registered (pass overwrite=True to replace).")
        if isinstance(contract, QualityGateContract):
            resolved = contract if contract.name == key else contract.with_overrides({}, name=key)
        elif isinstance(contract, Mapping):
            preset_base = self._extract_quality_gate_preset_spec(contract)
            if preset_base is not None:
                base_contract = self.resolve_quality_gate_contract(preset_base)
            else:
                base_contract = CORE_QUALITY_GATE_CONTRACTS["weapon_2hand"]
            resolved = base_contract.with_overrides(contract, name=key)
        else:
            raise ValueError(f"quality_gate {key!r} must be a QualityGateContract or dict.")
        self._quality_gate_contracts[key] = resolved

    def load_quality_gate_contracts_json(
        self,
        path: str | Path,
        *,
        overwrite: bool = False,
        base_dir: Path | None = None,
    ) -> list[str]:
        """Load and register a single QualityGateContract JSON or named contract pack."""
        resolved_path = _resolve_external_json_path(path, base_dir=base_dir)
        contracts = load_quality_gate_contracts_json(resolved_path)
        registered: list[str] = []
        for cname, contract in contracts.items():
            self.register_quality_gate_contract(cname, contract, overwrite=overwrite)
            registered.append(cname)
        return registered

    def list_quality_gate_contracts(self) -> tuple[str, ...]:
        return tuple(self._quality_gate_contracts.keys())

    def resolve_quality_gate_contract(
        self,
        spec: str | QualityGateContract | Mapping[str, Any] | None,
        *,
        default_name: str = "weapon_2hand",
        default_contract: str | QualityGateContract | Mapping[str, Any] | None = None,
        base_dir: Path | None = None,
    ) -> QualityGateContract:
        """Resolve a typed `QualityGateContract` from a preset name, external JSON path (`file.json[#name]`), inline dict, or default."""
        if isinstance(spec, QualityGateContract):
            return spec
        if spec is None or (isinstance(spec, str) and not spec.strip()):
            if default_contract is not None:
                return self.resolve_quality_gate_contract(default_contract, default_name=default_name, base_dir=base_dir)
            if default_name not in self._quality_gate_contracts:
                avail = ", ".join(sorted(self._quality_gate_contracts))
                raise ValueError(f"Unknown default quality_gate={default_name!r}; available: [{avail}]")
            return self._quality_gate_contracts[default_name]
        if isinstance(spec, str):
            key = spec.strip()
            if key in self._quality_gate_contracts:
                return self._quality_gate_contracts[key]
            if _looks_like_json_contract_ref(key):
                return _load_quality_gate_contract_from_ref(key, base_dir=base_dir)
            avail = ", ".join(sorted(self._quality_gate_contracts))
            raise ValueError(
                f"Unknown quality_gate={key!r}; available: [{avail}] "
                "(or pass a JSON contract file path / '<pack.json>#<name>' or load via --contract-pack)."
            )
        if isinstance(spec, Mapping):
            preset_spec = self._extract_quality_gate_preset_spec(spec)
            if preset_spec is not None:
                base_contract = self.resolve_quality_gate_contract(
                    preset_spec,
                    default_name=default_name,
                    default_contract=default_contract,
                    base_dir=base_dir,
                )
            elif spec.get("name") and str(spec["name"]).strip() in self._quality_gate_contracts:
                base_contract = self._quality_gate_contracts[str(spec["name"]).strip()]
            else:
                base_contract = self.resolve_quality_gate_contract(
                    None,
                    default_name=default_name,
                    default_contract=default_contract,
                    base_dir=base_dir,
                )
            return base_contract.with_overrides(spec)
        raise ValueError(f"quality_gate must be a preset name, JSON path, QualityGateContract, or dict, got {type(spec).__name__}")

    def load_plugin(self, plugin_path: str | Path) -> Path:
        """Load a downstream StrategyPlugin `.py` module and invoke its `register(registry)` entry point."""
        p = Path(plugin_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"StrategyPlugin file not found: {p}")
        if p in self._loaded_plugins:
            return p
        local_dir = str(Path(__file__).resolve().parent)
        if local_dir not in sys.path:
            sys.path.insert(0, local_dir)
        mod_name = f"byomocap_plugin_{p.stem}_{abs(hash(str(p)))}"
        spec = importlib.util.spec_from_file_location(mod_name, p)
        if spec is None or spec.loader is None:
            raise ValueError(f"Could not create module spec for StrategyPlugin: {p}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
            register_fn = getattr(mod, "register", None)
            if not callable(register_fn):
                raise ValueError(f"StrategyPlugin {p} must define a callable `register(registry)` function.")
            register_fn(self)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
        self._loaded_plugins.add(p)
        return p


def _resolve_external_json_path(raw_path: str | Path, *, base_dir: Path | None = None) -> Path:
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"QualityGateContract JSON not found: {raw_path}")
    if base_dir is not None:
        cand_base = (base_dir / p).resolve()
        if cand_base.is_file():
            return cand_base
    if p.is_file():
        return p.resolve()
    cand_repo = (_REPO_ROOT / p).resolve()
    if cand_repo.is_file():
        return cand_repo
    raise FileNotFoundError(f"QualityGateContract JSON not found: {raw_path}")


def _looks_like_json_contract_ref(spec: str) -> bool:
    file_part = spec.split("#", 1)[0].strip()
    return file_part.lower().endswith(".json") or os.sep in file_part or "/" in file_part


def _load_quality_gate_contract_from_ref(spec: str, *, base_dir: Path | None = None) -> QualityGateContract:
    if "#" in spec:
        file_part, entry_name = spec.split("#", 1)
        file_part = file_part.strip()
        entry_name = entry_name.strip()
        if not file_part or not entry_name:
            raise ValueError(f"Invalid QualityGateContract file reference {spec!r}; expected '<path.json>#<name>'.")
    else:
        file_part = spec.strip()
        entry_name = ""
    resolved = _resolve_external_json_path(file_part, base_dir=base_dir)
    contracts = load_quality_gate_contracts_json(resolved)
    if entry_name:
        if entry_name not in contracts:
            avail = ", ".join(sorted(contracts))
            raise ValueError(
                f"QualityGateContract {entry_name!r} not found in {resolved}; available: [{avail}]"
            )
        return contracts[entry_name]
    if len(contracts) == 1:
        return next(iter(contracts.values()))
    avail = ", ".join(sorted(contracts))
    raise ValueError(
        f"QualityGateContract pack {resolved} contains multiple contracts [{avail}]; "
        "select one via '<path.json>#<name>' or load the pack via --contract-pack."
    )


def _noop_posture_modifier(*args, **kwargs):
    """Sentinel registration for built-in Blender posture modifiers dispatched by name."""
    return None


def create_default_registry(
    plugins: Sequence[str | Path] = (),
    contract_packs: Sequence[str | Path] = (),
    *,
    base_dir: Path | None = None,
) -> StrategyRegistry:
    """Create a fresh `StrategyRegistry` populated with core built-ins, `--contract-pack` JSONs, and `--plugin` modules."""
    reg = StrategyRegistry()
    reg.register_weapon_strategy(
        "wrist_diff",
        _strategy_wrist_diff,
        params_validator=lambda p: _validate_empty_strategy_params("wrist_diff", p),
    )
    reg.register_weapon_strategy(
        "planar_fit",
        _strategy_planar_fit,
        params_validator=lambda p: _validate_empty_strategy_params("planar_fit", p),
    )
    reg.register_weapon_strategy(
        "world_axis",
        _strategy_world_axis,
        params_validator=_validate_world_axis_params,
    )
    reg.register_denoise_strategy("fixed", mf.denoise_motion_fixed)
    reg.register_denoise_strategy("adaptive", mf.denoise_motion_adaptive)
    for mod_name in BUILTIN_POSTURE_MODIFIERS:
        reg.register_posture_modifier(mod_name, _noop_posture_modifier)
    for cname, contract in CORE_QUALITY_GATE_CONTRACTS.items():
        reg.register_quality_gate_contract(cname, contract)
    for pack_path in contract_packs:
        if not str(pack_path).strip():
            raise ValueError("QualityGateContract pack path must be a non-empty file path.")
        reg.load_quality_gate_contracts_json(pack_path, base_dir=base_dir)
    for plugin_path in plugins:
        if not str(plugin_path).strip():
            raise ValueError("StrategyPlugin path must be a non-empty file path.")
        reg.load_plugin(plugin_path)
    return reg


def resolve_posture_modifiers(
    cfg: Mapping[str, Any],
    registry: StrategyRegistry | None = None,
    *,
    default_modifiers: Sequence[str] | None = None,
    solver: str | None = None,
) -> list[str]:
    """Validate and return the ordered list of `posture_modifiers` for an `ActionRecipe`."""
    if "posture_modifiers" not in cfg:
        if default_modifiers is not None:
            mods = list(default_modifiers)
        else:
            default_arm_mode = "fk" if solver == "fbx" else "weapon-2hand"
            arm_mode = str(cfg.get("arm_mode") or default_arm_mode).strip()
            mods = list(default_posture_modifiers_for_arm_mode(arm_mode))
    else:
        raw = cfg["posture_modifiers"]
        if isinstance(raw, (list, tuple)) and all(isinstance(m, str) and m.strip() for m in raw):
            mods = [m.strip() for m in raw]
        else:
            raise ValueError(f"posture_modifiers must be a list of non-empty modifier names, got {raw!r}")
    if "clavicle_shrug" in mods:
        raise ValueError(
            "Legacy posture_modifier 'clavicle_shrug' is no longer supported; "
            'set "clavicle_mode": "ik_elevate" on the ActionRecipe.'
        )
    if registry is not None:
        for m in mods:
            registry.get_posture_modifier(m)
    if solver is not None:
        if solver not in VALID_SOLVERS:
            raise ValueError(f"Invalid solver={solver!r}; expected one of {VALID_SOLVERS}")
        supported_builtins = set(SOLVER_SUPPORTED_BUILTIN_MODIFIERS[solver])
        for m in mods:
            if m in BUILTIN_POSTURE_MODIFIERS and m not in supported_builtins:
                raise ValueError(
                    f"Built-in posture_modifier {m!r} is not supported by solver={solver!r} "
                    f"(supported built-ins: {sorted(supported_builtins)})."
                )
    return mods


def validate_timing_knots(timing_knots: Any) -> list[tuple[float, float]]:
    """Validate piecewise-linear `timing_knots` (`[[u_out, u_src], ...]`) in `[0.0, 1.0]`."""
    if not isinstance(timing_knots, (list, tuple)) or len(timing_knots) < 2:
        raise ValueError("timing_knots must be a list of at least 2 [u_out, u_src] pairs.")
    pairs: list[tuple[float, float]] = []
    for idx, knot in enumerate(timing_knots):
        if not isinstance(knot, (list, tuple)) or len(knot) != 2:
            raise ValueError(f"timing_knots[{idx}] must be a [u_out, u_src] pair, got {knot!r}")
        if isinstance(knot[0], bool) or isinstance(knot[1], bool):
            raise ValueError(f"timing_knots[{idx}] values must be numeric, got {knot!r}")
        try:
            u_out = float(knot[0])
            u_src = float(knot[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"timing_knots[{idx}] values must be numeric, got {knot!r}") from exc
        if not (math.isfinite(u_out) and math.isfinite(u_src)):
            raise ValueError(f"timing_knots[{idx}] must be finite, got {knot!r}")
        if not (0.0 <= u_out <= 1.0 and 0.0 <= u_src <= 1.0):
            raise ValueError(f"timing_knots[{idx}] values must be within [0.0, 1.0], got {knot!r}")
        pairs.append((u_out, u_src))
    if abs(pairs[0][0] - 0.0) > VEC_NORM_EPS or abs(pairs[-1][0] - 1.0) > VEC_NORM_EPS:
        raise ValueError(
            f"timing_knots u_out must start at 0.0 and end at 1.0, got {pairs[0][0]}..{pairs[-1][0]}"
        )
    for i in range(1, len(pairs)):
        if pairs[i][0] <= pairs[i - 1][0]:
            raise ValueError(
                f"timing_knots u_out must be strictly increasing at index {i}: "
                f"{pairs[i - 1][0]} -> {pairs[i][0]}"
            )
        if pairs[i][1] < pairs[i - 1][1]:
            raise ValueError(
                f"timing_knots u_src must be monotonically non-decreasing at index {i}: "
                f"{pairs[i - 1][1]} -> {pairs[i][1]}"
            )
    return pairs


def build_normalized_timing_grid(n_out: int, timing_knots: Any = None) -> np.ndarray:
    """Build monotonic normalized source-time samples `u_src` in `[0.0, 1.0]` of length `n_out`."""
    n = max(2, int(n_out))
    dst_u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    if timing_knots is None:
        return dst_u
    pairs = validate_timing_knots(timing_knots)
    kd = np.array([k[0] for k in pairs], dtype=np.float64)
    ks = np.array([k[1] for k in pairs], dtype=np.float64)
    src_u = np.interp(dst_u, kd, ks)
    if n >= TIMING_KNOT_MIN_SMOOTH_FRAMES:
        s_sm = gaussian_smooth_1d(src_u[:, None], sigma=TIMING_KNOT_SMOOTH_SIGMA)[:, 0]
        s_sm[0] = src_u[0]
        s_sm[-1] = src_u[-1]
        src_u = np.maximum.accumulate(np.clip(s_sm, 0.0, 1.0))
    return src_u


def parse_action_recipe(
    cfg: Mapping[str, Any] | MotionActionRecipe | FbxActionRecipe,
    *,
    solver: str = "motion",
    registry: StrategyRegistry | None = None,
    base_policy: HumanoidRetargetPolicy | None = None,
    allow_unknown_keys: bool = False,
    recipe_dir: Path | None = None,
) -> MotionActionRecipe | FbxActionRecipe:
    """Validate and return a typed frozen `MotionActionRecipe` or `FbxActionRecipe`."""
    if solver not in VALID_SOLVERS:
        raise ValueError(f"Invalid solver={solver!r}; expected one of {VALID_SOLVERS}")
    reg = registry if registry is not None else create_default_registry()

    if isinstance(cfg, MotionActionRecipe):
        if solver != "motion":
            raise ValueError(f"Expected FbxActionRecipe for solver={solver!r}, got MotionActionRecipe.")
        recipe: MotionActionRecipe | FbxActionRecipe = cfg
    elif isinstance(cfg, FbxActionRecipe):
        if solver != "fbx":
            raise ValueError(f"Expected MotionActionRecipe for solver={solver!r}, got FbxActionRecipe.")
        recipe = cfg
    else:
        if not isinstance(cfg, Mapping):
            raise ValueError(f"ActionRecipe must be a mapping, got {type(cfg).__name__}")
        if solver == "fbx":
            recipe = FbxActionRecipe.from_dict(cfg, base_policy=base_policy, allow_unknown_keys=allow_unknown_keys)
        else:
            recipe = MotionActionRecipe.from_dict(cfg, base_policy=base_policy, allow_unknown_keys=allow_unknown_keys)

    reg.get_weapon_strategy(recipe.weapon_strategy)
    if recipe.arm_mode == "weapon-2hand":
        reg.validate_weapon_strategy_params(recipe.weapon_strategy, recipe.strategy_params)
    resolve_posture_modifiers({"posture_modifiers": list(recipe.posture_modifiers)}, reg, solver=solver)
    if recipe.timing_knots is not None:
        validate_timing_knots(recipe.timing_knots)
    if recipe.quality_gate is not None:
        mode_default = default_quality_gate_contract_for_arm_mode(recipe.arm_mode, carry_hand=recipe.carry_hand)
        reg.resolve_quality_gate_contract(recipe.quality_gate, default_contract=mode_default, base_dir=recipe_dir)
    if isinstance(recipe, MotionActionRecipe):
        reg.get_denoise_strategy(recipe.denoise.mode)
    return recipe


def validate_action_recipe(
    cfg: dict,
    *,
    solver: str = "motion",
    registry: StrategyRegistry | None = None,
    base_policy: HumanoidRetargetPolicy | None = None,
    allow_unknown_keys: bool = False,
    recipe_dir: Path | None = None,
) -> dict:
    """Pure-Python fail-closed validator returning a normalized dict view (preserving Tier-2 `--plugin` ABI)."""
    recipe = parse_action_recipe(
        cfg,
        solver=solver,
        registry=registry,
        base_policy=base_policy,
        allow_unknown_keys=allow_unknown_keys,
        recipe_dir=recipe_dir,
    )
    return recipe.to_dict()


def enforce_quality_gate_strict(failed_actions: Sequence[str], *, strict: bool) -> None:
    """Fail closed with exit code 1 when `strict=True` and one or more clips failed Motion Quality Gate."""
    failed = [str(a) for a in failed_actions if str(a).strip()]
    if strict and failed:
        print(f"QUALITY_GATE_STRICT_FAILED={','.join(failed)}", flush=True)
        raise SystemExit(1)
