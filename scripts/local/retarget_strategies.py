#!/usr/bin/env python3
"""BYOMocap — Pure-Python Strategy Registry, Plugin Loader & Ubiquitous Language Contracts.

Zero `bpy` / `mathutils` dependencies so every strategy, schema, contract merger, and
plugin loader runs identically inside headless Blender 5.2 LTS+ and pure-Python CI tests.

DDD Ubiquitous Language (shared across AI-video & FBX retargeters):
  - `RigProfile`             Target character skeleton + `weapon_spec` + export contract.
  - `SourceProfile`          External FBX/mocap source skeleton mapping & facing reference.
  - `HumanoidRetargetPolicy` Generic humanoid retargeting & biomechanics baseline layered via `--policy`.
  - `ActionRecipe`           Declarative per-clip config (`CoupledIKRecipe` / `FbxActionRecipe`).
  - `WeaponSpec`             Resolved weapon dimensions and control/deform bone names from
                             `RigProfile.weapon_spec` (zero hardcoded staff constants).
  - `StrategyRegistry`       Stateless-per-run registry of `weapon_strategy`,
                             `denoise_strategy`, `posture_modifiers`, and `gate4_contract`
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
    BUILTIN_GATE4_CONTRACTS as BUILTIN_GATE4_CONTRACTS,
    BUILTIN_POSTURE_MODIFIERS as BUILTIN_POSTURE_MODIFIERS,
    CORE_GATE4_CONTRACTS as CORE_GATE4_CONTRACTS,
    COUPLED_IK_RECIPE_KEYS as COUPLED_IK_RECIPE_KEYS,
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
    CoupledIKRecipe as CoupledIKRecipe,
    EngineContract as EngineContract,
    FbxActionRecipe as FbxActionRecipe,
    Gate4Contract as Gate4Contract,
    HumanoidRetargetPolicy as HumanoidRetargetPolicy,
    RigProfile as RigProfile,
    SourceProfile as SourceProfile,
    WeaponSpec as WeaponSpec,
    compute_grip_local_y_bounds as compute_grip_local_y_bounds,
    default_gate4_contract_for_arm_mode as default_gate4_contract_for_arm_mode,
    default_posture_modifiers_for_arm_mode as default_posture_modifiers_for_arm_mode,
    load_gate4_contracts_json as load_gate4_contracts_json,
    load_humanoid_policy_json as load_humanoid_policy_json,
)
import motion_contract as mc
import motion_filters as mf

_REPO_ROOT = Path(__file__).resolve().parents[2]

BUILTIN_WEAPON_STRATEGIES: tuple[str, ...] = (
    "wrist_diff",
    "planar_fit",
    "hand_faithful",
    "linear_thrust",
    "torso_whip",
    "body_radial_sweep",
    "diagonal_guard",
    "sagittal_cleave",
    "parametric_arc",
)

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
WHIP_POLE_R: tuple[float, float, float] = (-0.65, 0.40, -0.65)
WHIP_POLE_L: tuple[float, float, float] = (0.65, 0.40, -0.65)
DIAGONAL_GUARD_FALLBACK_DIR: tuple[float, float, float] = (0.85, 0.0, 0.52)

WRIST_MIN_SEP_VALID_M = 0.12  # Minimum wrist-to-wrist distance (m) treated as valid measured separation
DIR_MIN_NORM_M = 0.05  # Minimum vector length (m) for wrist/hand directional estimation
RADIAL_SWEEP_Z_WEIGHT = 0.25  # Vertical-axis attenuation factor in body_radial_sweep

SMOOTH_SIGMA_SEP_STD = 1.8  # Standard Gaussian sigma for wrist-separation smoothing
SMOOTH_SIGMA_SEP_HIGH = 2.2  # Stronger Gaussian sigma for wrist-separation smoothing
SMOOTH_SIGMA_POLE_STD = 2.0  # Standard Gaussian sigma for elbow-pole smoothing
SMOOTH_SIGMA_POLE_MED = 2.2  # Medium Gaussian sigma for whip elbow-pole smoothing
SMOOTH_SIGMA_POLE_HIGH = 2.4  # Stronger Gaussian sigma for elbow-pole smoothing
SMOOTH_SIGMA_CHEST_FWD = 1.8  # Gaussian sigma for chest-forward smoothing

# Parametric arc windup/sweep timing & body-yaw shaping constants
ARC_PHASE_START_U = 0.14
ARC_PHASE_SPAN_U = 0.64
ARC_WINDUP_AMP = 0.06
ARC_WINDUP_END_U = 0.25
ARC_MAX_BODY_YAW_DEG = 105.0
SMOOTHSTEP_CUBIC_COEFF = 3.0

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

    @property
    def num_frames(self) -> int:
        return int(len(self.C_ch))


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


def _normalize_rows(arr: np.ndarray, fallback: Sequence[float] = (0.0, -1.0, 0.0)) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.empty_like(arr, dtype=np.float64)
    fb = np.asarray(fallback, dtype=np.float64)
    for t in range(len(arr)):
        if norms[t, 0] > VEC_NORM_EPS:
            out[t] = arr[t] / norms[t, 0]
        else:
            out[t] = fb
    return out


def _compute_chest_fwds_and_poles(kin: BodyKinematicsInput) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def _raw_wrist_diff_and_seps(kin: BodyKinematicsInput, cfg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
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


def _rot_z_vec(yaw_rad: float, vec: Sequence[float]) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array([c * x - s * y, s * x + c * y, z], dtype=np.float64)


# ---------------------------------------------------------------------------
# Built-in WeaponTrajectoryStrategy Implementations (Pure NumPy, Project-Agnostic)
# ---------------------------------------------------------------------------


def _strategy_wrist_diff(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    raw_dirs, raw_seps = _raw_wrist_diff_and_seps(kin, cfg)
    sm_dirs = _normalize_rows(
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


def _strategy_planar_fit(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    raw_dirs, raw_seps = _raw_wrist_diff_and_seps(kin, cfg)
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


def _strategy_hand_faithful(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    raw_dirs, raw_seps = _raw_wrist_diff_and_seps(kin, cfg)
    sm_dirs = stabilize_weapon_axis_planar(
        raw_dirs,
        max_pitch_deg=_cfg_float(cfg, "max_pitch_deg", _WS_POL.max_pitch_deg),
        smooth_sigma=_cfg_float(cfg, "dir_smooth_sigma", _WS_POL.dir_smooth_hand_faithful),
    )
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=SMOOTH_SIGMA_SEP_STD),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=SMOOTH_SIGMA_POLE_STD),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=SMOOTH_SIGMA_POLE_STD),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=SMOOTH_SIGMA_CHEST_FWD),
        anchor_mode="wrist_r",
        defaults={
            "l_reach_ratio": _WS_POL.l_reach_ratio_hand_faithful,
            "plane_z_blend": _WS_POL.plane_z_blend_guard,
        },
    )


def _strategy_linear_thrust(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    _, raw_seps = _raw_wrist_diff_and_seps(kin, cfg)
    p_rad = math.radians(_cfg_float(cfg, "thrust_pitch_deg", _WS_POL.thrust_pitch_deg))
    sm_dirs = np.tile(np.array([0.0, -math.cos(p_rad), math.sin(p_rad)], dtype=np.float64), (T, 1))
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=SMOOTH_SIGMA_SEP_HIGH),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=SMOOTH_SIGMA_POLE_HIGH),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=SMOOTH_SIGMA_POLE_HIGH),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=SMOOTH_SIGMA_CHEST_FWD),
        anchor_mode="wrist_r",
        defaults={"l_reach_ratio": _WS_POL.l_reach_ratio, "plane_z_blend": _WS_POL.plane_z_blend_guard},
    )


def _strategy_torso_whip(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    front_hand = str(cfg.get("front_hand") or cs.DEFAULT_FRONT_HAND).upper()
    ch_fwds, _, _ = _compute_chest_fwds_and_poles(kin)
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    raw_pr = np.zeros((T, 3), dtype=np.float64)
    raw_pl = np.zeros((T, 3), dtype=np.float64)
    hand_sep = _cfg_float(cfg, "hand_sep", _WS_POL.hand_sep_whip)
    whip_gain = _cfg_float(cfg, "whip_gain", _WS_POL.whip_gain)
    whip_max = math.radians(_cfg_float(cfg, "whip_max_deg", _WS_POL.whip_max_deg))
    base_ang = math.radians(
        _cfg_float(cfg, "weapon_chest_angle_deg", _WS_POL.default_weapon_chest_angle_deg(front_hand))
    )
    elev_rad = math.radians(_cfg_float(cfg, "weapon_elev_deg", _WS_POL.weapon_elev_deg))
    ce = math.cos(elev_rad)

    for t in range(T):
        cf = ch_fwds[t]
        az_ch = math.atan2(float(cf[0]), -float(cf[1]))
        h_mid = 0.5 * (kin.W_r[t] + kin.W_l[t])
        rad_xy = np.array([h_mid[0] - kin.C_ch[t, 0], h_mid[1] - kin.C_ch[t, 1]], dtype=np.float64)
        az_hand = math.atan2(float(rad_xy[0]), -float(rad_xy[1])) if np.linalg.norm(rad_xy) > DIR_MIN_NORM_M else az_ch
        whip_raw = (az_hand - az_ch + math.pi) % (2.0 * math.pi) - math.pi
        whip = max(-whip_max, min(whip_max, whip_raw * whip_gain))
        az_w = az_ch + base_ang + whip
        raw_dirs[t] = [ce * math.sin(az_w), -ce * math.cos(az_w), math.sin(elev_rad)]
        raw_pr[t] = _rot_z_vec(az_ch, WHIP_POLE_R)
        raw_pl[t] = _rot_z_vec(az_ch, WHIP_POLE_L)

    sm_dirs = _normalize_rows(
        gaussian_smooth_1d(raw_dirs, sigma=_cfg_float(cfg, "dir_smooth_sigma", _WS_POL.dir_smooth_torso_whip))
    )
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=np.full(T, hand_sep, dtype=np.float64),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=SMOOTH_SIGMA_POLE_MED),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=SMOOTH_SIGMA_POLE_MED),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=SMOOTH_SIGMA_CHEST_FWD),
        anchor_mode="chest_arc",
        defaults={
            "arc_radius": _WS_POL.arc_radius,
            "plane_z_blend": _WS_POL.plane_z_blend_arc,
            "l_reach_ratio": _WS_POL.l_reach_ratio,
        },
    )


def _strategy_body_radial_sweep(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    _, raw_seps = _raw_wrist_diff_and_seps(kin, cfg)
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        s_mid = 0.5 * (kin.S_r[t] + kin.S_l[t])
        h_mid = 0.5 * (kin.W_r[t] + kin.W_l[t])
        rad = np.array(
            [h_mid[0] - s_mid[0], h_mid[1] - s_mid[1], (h_mid[2] - s_mid[2]) * RADIAL_SWEEP_Z_WEIGHT],
            dtype=np.float64,
        )
        nrm = float(np.linalg.norm(rad))
        raw_dirs[t] = (rad / nrm) if nrm > DIR_MIN_NORM_M else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    sm_dirs = _normalize_rows(
        gaussian_smooth_1d(raw_dirs, sigma=_cfg_float(cfg, "dir_smooth_sigma", _WS_POL.dir_smooth_body_radial_sweep))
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


def _strategy_diagonal_guard(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    front_hand = str(cfg.get("front_hand") or cs.DEFAULT_FRONT_HAND).upper()
    min_sep = _cfg_float(cfg, "min_sep", _WS_POL.min_sep)
    max_sep = _cfg_float(cfg, "max_sep", _WS_POL.max_sep)
    sep_scale = _cfg_float(cfg, "sep_scale", _WS_POL.sep_scale)
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    raw_seps = np.zeros(T, dtype=np.float64)
    fb_dir = np.array(DIAGONAL_GUARD_FALLBACK_DIR, dtype=np.float64)

    wl_src = kin.j3_wrist_l if kin.j3_wrist_l is not None else kin.W_l
    wr_src = kin.j3_wrist_r if kin.j3_wrist_r is not None else kin.W_r
    for t in range(T):
        d = (wl_src[t] - wr_src[t]) if front_hand == "L" else (wr_src[t] - wl_src[t])
        d_len = float(np.linalg.norm(d))
        raw_dirs[t] = (d / d_len) if d_len > DIR_MIN_NORM_M else fb_dir
        raw_seps[t] = max(min_sep, min(max_sep, d_len * sep_scale))

    sm_dirs = _normalize_rows(
        gaussian_smooth_1d(raw_dirs, sigma=_cfg_float(cfg, "dir_smooth_sigma", _WS_POL.dir_smooth_diagonal_guard))
    )
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=SMOOTH_SIGMA_SEP_HIGH),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=SMOOTH_SIGMA_POLE_HIGH),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=SMOOTH_SIGMA_POLE_HIGH),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=SMOOTH_SIGMA_CHEST_FWD),
        anchor_mode="chest_guard",
        defaults={"guard_dist_m": _WS_POL.guard_dist_m, "l_reach_ratio": _WS_POL.l_reach_ratio},
    )


def _strategy_sagittal_cleave(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    raw_dirs, raw_seps = _raw_wrist_diff_and_seps(kin, cfg)
    if kin.video_weapon_pitch_deg is not None:
        sm_dirs = np.zeros((T, 3), dtype=np.float64)
        for t in range(T):
            p_rad = math.radians(float(kin.video_weapon_pitch_deg[t]))
            sm_dirs[t] = [0.0, -math.cos(p_rad), math.sin(p_rad)]
    else:
        sm_dirs = _normalize_rows(
            gaussian_smooth_1d(raw_dirs, sigma=_cfg_float(cfg, "dir_smooth_sigma", _WS_POL.dir_smooth_sagittal_cleave))
        )
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=SMOOTH_SIGMA_SEP_HIGH),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=SMOOTH_SIGMA_POLE_HIGH),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=SMOOTH_SIGMA_POLE_HIGH),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=SMOOTH_SIGMA_CHEST_FWD),
        anchor_mode="wrist_midpoint",
        defaults={"l_reach_ratio": _WS_POL.l_reach_ratio_sagittal_cleave},
    )


def _strategy_parametric_arc(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    arc_cfg = cfg.get("weapon_arc") or {}
    az0 = math.radians(_cfg_float(arc_cfg, "az_start_deg", _WS_POL.az_start_deg))
    az1 = math.radians(_cfg_float(arc_cfg, "az_end_deg", _WS_POL.az_end_deg))
    el0 = math.radians(_cfg_float(arc_cfg, "elev_start_deg", _WS_POL.elev_start_deg))
    el1 = math.radians(_cfg_float(arc_cfg, "elev_end_deg", _WS_POL.elev_end_deg))
    u_arr = np.linspace(0.0, 1.0, T, dtype=np.float64)
    s_phase = np.clip((u_arr - ARC_PHASE_START_U) / ARC_PHASE_SPAN_U, 0.0, 1.0)
    s_phase = s_phase * s_phase * (SMOOTHSTEP_CUBIC_COEFF - 2.0 * s_phase)
    s_phase = s_phase - ARC_WINDUP_AMP * np.sin(np.clip(u_arr / ARC_WINDUP_END_U, 0.0, 1.0) * math.pi)

    sm_dirs = np.zeros((T, 3), dtype=np.float64)
    body_yaws = np.zeros(T, dtype=np.float64)
    ch_fwds = np.zeros((T, 3), dtype=np.float64)
    poles_r = np.zeros((T, 3), dtype=np.float64)
    poles_l = np.zeros((T, 3), dtype=np.float64)
    body_lag_rad = math.radians(_cfg_float(arc_cfg, "body_lag_deg", _WS_POL.body_lag_deg))
    max_body_yaw_rad = math.radians(ARC_MAX_BODY_YAW_DEG)

    for t in range(T):
        az_t = az0 + (az1 - az0) * float(s_phase[t])
        el_t = el0 + (el1 - el0) * float(s_phase[t])
        ce = math.cos(el_t)
        sm_dirs[t] = [ce * math.sin(az_t), -ce * math.cos(az_t), math.sin(el_t)]
        by = max(-max_body_yaw_rad, min(max_body_yaw_rad, az_t - body_lag_rad))
        body_yaws[t] = by
        ch_fwds[t] = _rot_z_vec(by, (0.0, -1.0, 0.0))
        poles_r[t] = _rot_z_vec(by, WHIP_POLE_R)
        poles_l[t] = _rot_z_vec(by, WHIP_POLE_L)

    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=np.full(T, _cfg_float(arc_cfg, "hand_sep", _WS_POL.hand_sep_arc), dtype=np.float64),
        poles_r=poles_r,
        poles_l=poles_l,
        chest_fwds=ch_fwds,
        anchor_mode="chest_arc",
        body_yaws_rad=body_yaws,
        defaults={
            "arc_radius": _cfg_float(arc_cfg, "arc_radius", _WS_POL.arc_radius),
            "pelvis_share": _cfg_float(arc_cfg, "pelvis_share", _WS_POL.pelvis_share),
            "plane_z_blend": _WS_POL.plane_z_blend_parametric_arc,
            "l_reach_ratio": _WS_POL.l_reach_ratio,
        },
    )


# ---------------------------------------------------------------------------
# StrategyRegistry & External `--plugin` Loader
# ---------------------------------------------------------------------------


WeaponStrategyFn = Callable[[BodyKinematicsInput, dict, WeaponSpec], WeaponTrajectoryPlan]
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
    return plan


def apply_recipe_plan_overrides(plan: WeaponTrajectoryPlan, cfg: dict | CoupledIKRecipe | FbxActionRecipe) -> WeaponTrajectoryPlan:
    """Apply declarative `ActionRecipe` overrides (such as `anchor_mode`) onto a validated plan."""
    raw_am = cfg.anchor_mode if isinstance(cfg, (CoupledIKRecipe, FbxActionRecipe)) else cfg.get("anchor_mode")
    if raw_am is not None or (isinstance(cfg, Mapping) and "anchor_mode" in cfg):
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
    """Stateless-per-run registry of weapon strategies, denoise strategies, posture modifiers, and Gate-4 contracts."""

    def __init__(self) -> None:
        self._weapon_strategies: dict[str, WeaponStrategyFn] = {}
        self._denoise_strategies: dict[str, mf.DenoiseStrategyFn] = {}
        self._posture_modifiers: dict[str, PostureModifierFn] = {}
        self._gate4_contracts: dict[str, Gate4Contract] = {}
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

    def register_weapon_strategy(self, name: str, fn: WeaponStrategyFn, *, overwrite: bool = False) -> None:
        key = str(name).strip()
        if not key:
            raise ValueError("weapon_strategy name must be a non-empty string.")
        if not callable(fn):
            raise ValueError(f"weapon_strategy {key!r} must be callable.")
        if key in self._weapon_strategies and not overwrite:
            raise ValueError(f"weapon_strategy {key!r} is already registered (pass overwrite=True to replace).")
        self._weapon_strategies[key] = fn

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

    def register_gate4_contract(
        self,
        name: str,
        contract: Gate4Contract | Mapping[str, Any],
        *,
        overwrite: bool = False,
    ) -> None:
        key = str(name).strip()
        if not key:
            raise ValueError("gate4_contract name must be a non-empty string.")
        if key in self._gate4_contracts and not overwrite:
            raise ValueError(f"gate4_contract {key!r} is already registered (pass overwrite=True to replace).")
        if isinstance(contract, Gate4Contract):
            resolved = contract if contract.name == key else contract.with_overrides({}, name=key)
        elif isinstance(contract, Mapping):
            preset_base = str(contract.get("preset") or "").strip()
            if preset_base:
                base_contract = self.resolve_gate4_contract(preset_base)
            else:
                base_contract = CORE_GATE4_CONTRACTS["weapon_2hand"]
            resolved = base_contract.with_overrides(contract, name=key)
        else:
            raise ValueError(f"gate4_contract {key!r} must be a Gate4Contract or dict.")
        self._gate4_contracts[key] = resolved

    def load_gate4_contracts_json(
        self,
        path: str | Path,
        *,
        overwrite: bool = False,
        base_dir: Path | None = None,
    ) -> list[str]:
        """Load and register a single Gate-4 contract JSON or named contract pack."""
        resolved_path = _resolve_external_json_path(path, base_dir=base_dir)
        contracts = load_gate4_contracts_json(resolved_path)
        registered: list[str] = []
        for cname, contract in contracts.items():
            self.register_gate4_contract(cname, contract, overwrite=overwrite)
            registered.append(cname)
        return registered

    def list_gate4_contracts(self) -> tuple[str, ...]:
        return tuple(self._gate4_contracts.keys())

    def resolve_gate4_contract(
        self,
        spec: str | Gate4Contract | Mapping[str, Any] | None,
        *,
        default_name: str = "weapon_2hand",
        default_contract: str | Gate4Contract | Mapping[str, Any] | None = None,
        base_dir: Path | None = None,
    ) -> Gate4Contract:
        """Resolve a typed `Gate4Contract` from a preset name, external JSON path (`file.json[#name]`), inline dict, or default."""
        if isinstance(spec, Gate4Contract):
            return spec
        if spec is None or (isinstance(spec, str) and not spec.strip()):
            if default_contract is not None:
                return self.resolve_gate4_contract(default_contract, default_name=default_name, base_dir=base_dir)
            if default_name not in self._gate4_contracts:
                avail = ", ".join(sorted(self._gate4_contracts))
                raise ValueError(f"Unknown default gate4_contract={default_name!r}; available: [{avail}]")
            return self._gate4_contracts[default_name]
        if isinstance(spec, str):
            key = spec.strip()
            if key in self._gate4_contracts:
                return self._gate4_contracts[key]
            if _looks_like_json_contract_ref(key):
                return _load_gate4_contract_from_ref(key, base_dir=base_dir)
            avail = ", ".join(sorted(self._gate4_contracts))
            raise ValueError(
                f"Unknown gate4_contract={key!r}; available: [{avail}] "
                "(or pass a JSON contract file path / '<pack.json>#<name>' or load via --contract-pack)."
            )
        if isinstance(spec, Mapping):
            if spec.get("preset"):
                preset_spec = str(spec["preset"]).strip()
                base_contract = self.resolve_gate4_contract(
                    preset_spec,
                    default_name=default_name,
                    default_contract=default_contract,
                    base_dir=base_dir,
                )
            elif spec.get("name") and str(spec["name"]).strip() in self._gate4_contracts:
                base_contract = self._gate4_contracts[str(spec["name"]).strip()]
            else:
                base_contract = self.resolve_gate4_contract(
                    None,
                    default_name=default_name,
                    default_contract=default_contract,
                    base_dir=base_dir,
                )
            return base_contract.with_overrides(spec)
        raise ValueError(f"gate4_contract must be a preset name, JSON path, Gate4Contract, or dict, got {type(spec).__name__}")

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
        raise FileNotFoundError(f"Gate-4 contract JSON not found: {raw_path}")
    if base_dir is not None:
        cand_base = (base_dir / p).resolve()
        if cand_base.is_file():
            return cand_base
    if p.is_file():
        return p.resolve()
    cand_repo = (_REPO_ROOT / p).resolve()
    if cand_repo.is_file():
        return cand_repo
    raise FileNotFoundError(f"Gate-4 contract JSON not found: {raw_path}")


def _looks_like_json_contract_ref(spec: str) -> bool:
    file_part = spec.split("#", 1)[0].strip()
    return file_part.lower().endswith(".json") or os.sep in file_part or "/" in file_part


def _load_gate4_contract_from_ref(spec: str, *, base_dir: Path | None = None) -> Gate4Contract:
    if "#" in spec:
        file_part, entry_name = spec.split("#", 1)
        file_part = file_part.strip()
        entry_name = entry_name.strip()
        if not file_part or not entry_name:
            raise ValueError(f"Invalid Gate-4 contract file reference {spec!r}; expected '<path.json>#<name>'.")
    else:
        file_part = spec.strip()
        entry_name = ""
    resolved = _resolve_external_json_path(file_part, base_dir=base_dir)
    contracts = load_gate4_contracts_json(resolved)
    if entry_name:
        if entry_name not in contracts:
            avail = ", ".join(sorted(contracts))
            raise ValueError(
                f"Gate-4 contract {entry_name!r} not found in {resolved}; available: [{avail}]"
            )
        return contracts[entry_name]
    if len(contracts) == 1:
        return next(iter(contracts.values()))
    avail = ", ".join(sorted(contracts))
    raise ValueError(
        f"Gate-4 contract pack {resolved} contains multiple contracts [{avail}]; "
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
    builtin_strategies: dict[str, WeaponStrategyFn] = {
        "wrist_diff": _strategy_wrist_diff,
        "planar_fit": _strategy_planar_fit,
        "hand_faithful": _strategy_hand_faithful,
        "linear_thrust": _strategy_linear_thrust,
        "torso_whip": _strategy_torso_whip,
        "body_radial_sweep": _strategy_body_radial_sweep,
        "diagonal_guard": _strategy_diagonal_guard,
        "sagittal_cleave": _strategy_sagittal_cleave,
        "parametric_arc": _strategy_parametric_arc,
    }
    for name, fn in builtin_strategies.items():
        reg.register_weapon_strategy(name, fn)
    reg.register_denoise_strategy("fixed", mf.denoise_motion_fixed)
    reg.register_denoise_strategy("adaptive", mf.denoise_motion_adaptive)
    for mod_name in BUILTIN_POSTURE_MODIFIERS:
        reg.register_posture_modifier(mod_name, _noop_posture_modifier)
    for cname, contract in CORE_GATE4_CONTRACTS.items():
        reg.register_gate4_contract(cname, contract)
    for pack_path in contract_packs:
        if not str(pack_path).strip():
            raise ValueError("Gate-4 contract pack path must be a non-empty file path.")
        reg.load_gate4_contracts_json(pack_path, base_dir=base_dir)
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
    cfg: Mapping[str, Any] | CoupledIKRecipe | FbxActionRecipe,
    *,
    solver: str = "coupled_ik",
    registry: StrategyRegistry | None = None,
    base_policy: HumanoidRetargetPolicy | None = None,
    allow_unknown_keys: bool = False,
    recipe_dir: Path | None = None,
) -> CoupledIKRecipe | FbxActionRecipe:
    """Validate and return a typed frozen `CoupledIKRecipe` or `FbxActionRecipe`."""
    if solver not in VALID_SOLVERS:
        raise ValueError(f"Invalid solver={solver!r}; expected one of {VALID_SOLVERS}")
    reg = registry if registry is not None else create_default_registry()

    if isinstance(cfg, CoupledIKRecipe):
        if solver != "coupled_ik":
            raise ValueError(f"Expected FbxActionRecipe for solver={solver!r}, got CoupledIKRecipe.")
        recipe: CoupledIKRecipe | FbxActionRecipe = cfg
    elif isinstance(cfg, FbxActionRecipe):
        if solver != "fbx":
            raise ValueError(f"Expected CoupledIKRecipe for solver={solver!r}, got FbxActionRecipe.")
        recipe = cfg
    else:
        if not isinstance(cfg, Mapping):
            raise ValueError(f"ActionRecipe must be a mapping, got {type(cfg).__name__}")
        if solver == "fbx":
            recipe = FbxActionRecipe.from_dict(cfg, base_policy=base_policy, allow_unknown_keys=allow_unknown_keys)
        else:
            recipe = CoupledIKRecipe.from_dict(cfg, base_policy=base_policy, allow_unknown_keys=allow_unknown_keys)

    reg.get_weapon_strategy(recipe.weapon_strategy)
    resolve_posture_modifiers({"posture_modifiers": list(recipe.posture_modifiers)}, reg, solver=solver)
    if recipe.timing_knots is not None:
        validate_timing_knots(recipe.timing_knots)
    if recipe.gate4_contract is not None:
        mode_default = default_gate4_contract_for_arm_mode(recipe.arm_mode, carry_hand=recipe.carry_hand)
        reg.resolve_gate4_contract(recipe.gate4_contract, default_contract=mode_default, base_dir=recipe_dir)
    if isinstance(recipe, CoupledIKRecipe):
        reg.get_denoise_strategy(recipe.denoise.mode)
    return recipe


def validate_action_recipe(
    cfg: dict,
    *,
    solver: str = "coupled_ik",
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


def enforce_gate4_strict(failed_actions: Sequence[str], *, strict: bool) -> None:
    """Fail closed with exit code 1 when `strict=True` and one or more clips failed Gate-4."""
    failed = [str(a) for a in failed_actions if str(a).strip()]
    if strict and failed:
        print(f"GATE4_STRICT_FAILED={','.join(failed)}", flush=True)
        raise SystemExit(1)
