#!/usr/bin/env python3
"""BYOMocap — Pure-Python Strategy Registry, Plugin Loader & Ubiquitous Language Contracts.

Zero `bpy` / `mathutils` dependencies so every strategy, schema, contract merger, and
plugin loader runs identically inside headless Blender 5.2 LTS+ and pure-Python CI tests.

DDD Ubiquitous Language (shared across AI-video & FBX retargeters):
  - `RigProfile`        Target character skeleton + `weapon_spec` + export contract.
  - `SourceProfile`     External FBX/mocap source skeleton mapping & facing reference.
  - `ActionRecipe`      Declarative per-clip config (`arm_mode`, `weapon_strategy`,
                        `anchor_mode`, `denoise_mode`, `finger_mode`, `root_motion`,
                        `foot_ik`, `posture_modifiers`, `gate4_contract`).
  - `WeaponSpec`        Resolved weapon dimensions and control/deform bone names from
                        `RigProfile["weapon_spec"]` (zero hardcoded staff constants).
  - `StrategyRegistry`  Stateless-per-run registry of `weapon_strategy`,
                        `denoise_strategy`, `posture_modifiers`, and `gate4_contract`
                        entries, extensible via downstream `--plugin <module.py>`
                        exporting `register(registry)`.
  - `FrameSolverState`  Explicit per-action transient continuity state (`prev_palms`,
                        `prev_eul`), scoped strictly to a single action solve.
"""
from __future__ import annotations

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

import motion_filters as mf

# ---------------------------------------------------------------------------
# Canonical DDD Ubiquitous Language Enums (Single Source of Truth)
# ---------------------------------------------------------------------------

VALID_ARM_MODES: tuple[str, ...] = ("fk", "ik-hand", "weapon-carry", "weapon-2hand")
VALID_FINGER_MODES: tuple[str, ...] = ("retarget", "preset")
VALID_HAND_PRESETS: tuple[str, ...] = ("Grip_Tight", "Grip_Slide", "Grip_ThumbSupport", "Grip_Open")
VALID_ROOT_MOTION_MODES: tuple[str, ...] = ("in-place", "root-xy", "root-xyz", "hips")
VALID_FOOT_IK_MODES: tuple[str, ...] = ("none", "ground", "plant-lock")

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

VALID_SOLVERS: tuple[str, ...] = ("coupled_ik", "fbx")

VALID_RECIPE_ANCHOR_MODES: tuple[str, ...] = (
    "wrist_r",
    "wrist_midpoint",
    "chest_arc",
    "chest_guard",
)

VALID_PLAN_ANCHOR_MODES: tuple[str, ...] = (*VALID_RECIPE_ANCHOR_MODES, "custom")

VALID_CLAVICLE_MODES: tuple[str, ...] = ("rig_auto", "ik_elevate", "source_2dof")
DEFAULT_CLAVICLE_MODE = "rig_auto"
DEFAULT_CLAVICLE_GAIN = 0.5
DEFAULT_CLAVICLE_ELEV_LIMITS_DEG: tuple[float, float] = (-6.0, 22.0)
DEFAULT_CLAVICLE_PROTRACT_LIMITS_DEG: tuple[float, float] = (-15.0, 20.0)
_CLAVICLE_SOURCE_2DOF_PARAM_KEYS: tuple[str, ...] = (
    "clavicle_gain",
    "clavicle_elev_limits_deg",
    "clavicle_protract_limits_deg",
)

BUILTIN_DENOISE_STRATEGIES: tuple[str, ...] = ("fixed", "adaptive")

BUILTIN_POSTURE_MODIFIERS: tuple[str, ...] = (
    "head_forward_gaze",
    "overhead_torso_align",
    "weapon_floor_clamp",
)

SOLVER_SUPPORTED_BUILTIN_MODIFIERS: dict[str, tuple[str, ...]] = {
    "coupled_ik": BUILTIN_POSTURE_MODIFIERS,
    "fbx": ("head_forward_gaze", "weapon_floor_clamp"),
}

LEGACY_ACTION_RECIPE_KEYS: dict[str, str] = {
    "weapon_mode": "weapon_strategy",
    "axis_source": "weapon_strategy",
    "staff_chest_angle_deg": "weapon_chest_angle_deg",
    "staff_elev_deg": "weapon_elev_deg",
    "stabilize_clavicles": "clavicle_mode ('ik_elevate')",
    "retarget_clavicles": "clavicle_mode ('source_2dof')",
    "overhead_cleave_align": "posture_modifiers (['overhead_torso_align'])",
    "head_forward_align": "posture_modifiers (['head_forward_gaze'])",
}

METADATA_ACTION_RECIPE_KEYS = frozenset({"tag", "notes", "status", "tuning_notes", "description", "_meta", "plugin_params"})

_SHARED_STRATEGY_KEYS = frozenset(
    {
        "anchor_mode",
        "clavicle_elev_limits_deg",
        "clavicle_gain",
        "clavicle_mode",
        "clavicle_protract_limits_deg",
        "dir_smooth_sigma",
        "front_hand",
        "hand_sep",
        "max_pitch_deg",
        "max_sep",
        "min_sep",
        "posture_modifiers",
        "sep_scale",
        "thrust_pitch_deg",
        "weapon_arc",
        "weapon_chest_angle_deg",
        "weapon_elev_deg",
        "whip_gain",
        "whip_max_deg",
    }
)

COUPLED_IK_RECIPE_KEYS = frozenset(
    {
        *_SHARED_STRATEGY_KEYS,
        *METADATA_ACTION_RECIPE_KEYS,
        "action",
        "airborne_thresh_m",
        "arc_radius",
        "arc_z",
        "arm_mode",
        "carry_abduction_deg",
        "carry_hand",
        "carry_rail_pos",
        "conf_gate_palm",
        "denoise_mode",
        "denoise_tau_fast_s",
        "denoise_tau_still_s",
        "denoise_v_ref_mps",
        "f_end",
        "f_start",
        "foot_contact_high",
        "foot_contact_low",
        "gate4_contract",
        "guard_dist_m",
        "guard_x_offset_m",
        "guard_z_m",
        "head_forward_weight",
        "jump_scale",
        "l_grip_sign",
        "l_preset",
        "l_reach_ratio",
        "max_wrist_bend_deg",
        "npz",
        "palm_weight",
        "ping_pong_loop",
        "plane_z",
        "plane_z_blend",
        "plant_both_feet",
        "r_grip_sign",
        "r_preset",
        "s_l_rail_fixed",
        "s_r_rail",
        "smooth_sigma",
        "t_end",
        "t_start",
        "target_frames",
        "timing_knots",
        "tw_free_deg",
        "use_finger_curl",
        "use_foot_contact_grounding",
        "use_hand_obs",
        "use_video_jump",
        "use_video_pitch",
        "weapon_floor_z",
        "weapon_strategy",
        "xy_motion_scale",
        "yaw_deg",
    }
)

FBX_RECIPE_KEYS = frozenset(
    {
        *_SHARED_STRATEGY_KEYS,
        *METADATA_ACTION_RECIPE_KEYS,
        "action",
        "arc_radius",
        "arc_z",
        "arm_mode",
        "carry_abduction_deg",
        "carry_flip_axis",
        "carry_hand",
        "carry_min_lateral_m",
        "carry_pitch_deg",
        "carry_rail_pos",
        "carry_roll_deg",
        "carry_yaw_deg",
        "f_end",
        "f_start",
        "fbx",
        "finger_mode",
        "floor_z",
        "foot_ik",
        "fps_out",
        "gate4_contract",
        "guard_dist_m",
        "guard_x_offset_m",
        "guard_z_m",
        "head_forward_weight",
        "l_grip_sign",
        "l_preset",
        "l_reach_ratio",
        "loop_blend_frames",
        "loop_seamless",
        "max_wrist_bend_deg",
        "plane_z",
        "plane_z_blend",
        "plant_blend_frames",
        "plant_both_feet",
        "plant_height_thresh_m",
        "plant_min_frames",
        "plant_speed_thresh_mps",
        "r_grip_sign",
        "r_preset",
        "root_motion",
        "root_xy_scale",
        "s_l_rail_fixed",
        "s_r_rail",
        "source_profile",
        "t_end",
        "t_start",
        "target_frames",
        "timing_knots",
        "weapon_floor_z",
        "weapon_strategy",
        "yaw_deg",
    }
)

DEFAULT_GATE4_CONTRACTS: dict[str, dict[str, Any]] = {
    "horizontal_sweep": {
        "name": "horizontal_sweep",
        "require_weapon": True,
        "min_sweep_az_deg": 140.0,
        "max_active_elev_deg": 20.0,
        "min_peak_angvel_dps": 220.0,
        "max_wb_deg": 32.0,
        "max_ge_cm": 1.2,
        "min_chest_cm": 22.0,
        "min_sole_cm": -2.0,
    },
    "linear_thrust": {
        "name": "linear_thrust",
        "require_weapon": True,
        "min_sweep_az_deg": 0.0,
        "max_active_elev_deg": 25.0,
        "min_peak_angvel_dps": 0.0,
        "max_wb_deg": 32.0,
        "max_ge_cm": 1.2,
        "min_chest_cm": 22.0,
        "min_sole_cm": -2.0,
    },
    "vertical_cleave": {
        "name": "vertical_cleave",
        "require_weapon": True,
        "min_sweep_az_deg": 0.0,
        "max_active_elev_deg": 90.0,
        "min_peak_angvel_dps": 0.0,
        "max_wb_deg": 36.0,
        "max_ge_cm": 1.5,
        "min_chest_cm": 18.0,
        "min_sole_cm": -2.0,
    },
    "guard_stance": {
        "name": "guard_stance",
        "require_weapon": True,
        "weapon_hands": "both",
        "min_sweep_az_deg": 0.0,
        "max_active_elev_deg": 60.0,
        "min_peak_angvel_dps": 0.0,
        "max_wb_deg": 32.0,
        "max_ge_cm": 1.2,
        "min_chest_cm": 20.0,
        "min_sole_cm": -2.0,
    },
    "single_hand_carry": {
        "name": "single_hand_carry",
        "require_weapon": True,
        "weapon_hands": "R",
        "min_sweep_az_deg": 0.0,
        "max_active_elev_deg": 90.0,
        "min_peak_angvel_dps": 0.0,
        "max_wb_deg": 35.0,
        "max_ge_cm": 1.2,
        "min_chest_cm": 18.0,
        "min_sole_cm": -2.0,
    },
    "unarmed": {
        "name": "unarmed",
        "require_weapon": False,
        "weapon_hands": "none",
        "min_sweep_az_deg": 0.0,
        "max_active_elev_deg": 90.0,
        "min_peak_angvel_dps": 0.0,
        "max_wb_deg": 35.0,
        "max_ge_cm": 999.0,
        "min_chest_cm": 18.0,
        "min_sole_cm": -2.0,
    },
}

BUILTIN_GATE4_CONTRACTS: tuple[str, ...] = tuple(DEFAULT_GATE4_CONTRACTS.keys())


# ---------------------------------------------------------------------------
# Pure-Python Domain Value Objects & Scoped Solver State
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeaponSpec:
    """Resolved weapon dimensions & rig bone names sourced strictly from `RigProfile["weapon_spec"]`."""

    enabled: bool = True
    length_m: float = 2.14
    grip_radius_m: float = 0.019
    grip_l_rest_offset_y: float = 0.28
    weapon_socket: str = "DEF-weapon_root"
    ctrl_weapon_bone: str = "CTRL-weapon"
    mch_grip_r_bone: str = "MCH-grip.R"
    mch_grip_l_bone: str = "MCH-grip.L"

    @property
    def half_length_m(self) -> float:
        return self.length_m * 0.5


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


def resolve_weapon_spec(rig_profile: dict | None) -> WeaponSpec:
    """Extract canonical `WeaponSpec` from a `RigProfile` dict without hardcoded magic literals."""
    ws_raw = (rig_profile or {}).get("weapon_spec")
    if ws_raw is not None and not isinstance(ws_raw, dict):
        raise ValueError(f"weapon_spec must be a dict, got {type(ws_raw).__name__}")
    ws = ws_raw or {}
    if "weapon_bone" in ws:
        raise ValueError(
            "Legacy key 'weapon_spec.weapon_bone' is no longer supported; use 'weapon_spec.weapon_socket'."
        )
    enabled = bool(ws.get("enabled", True))
    raw_len = ws.get("length_m", 2.14)
    raw_rad = ws.get("grip_radius_m", 0.019)
    if isinstance(raw_len, bool) or not isinstance(raw_len, (int, float)):
        raise ValueError(f"weapon_spec.length_m must be positive finite number, got {raw_len!r}")
    if isinstance(raw_rad, bool) or not isinstance(raw_rad, (int, float)):
        raise ValueError(f"weapon_spec.grip_radius_m must be positive finite number, got {raw_rad!r}")
    length_m = float(raw_len)
    grip_radius_m = float(raw_rad)
    if not math.isfinite(length_m) or length_m <= 0.0:
        raise ValueError(f"weapon_spec.length_m must be positive, got {length_m}")
    if not math.isfinite(grip_radius_m) or grip_radius_m <= 0.0:
        raise ValueError(f"weapon_spec.grip_radius_m must be positive, got {grip_radius_m}")
    weapon_socket = str(ws.get("weapon_socket") or "").strip() or "DEF-weapon_root"
    return WeaponSpec(
        enabled=enabled,
        length_m=length_m,
        grip_radius_m=grip_radius_m,
        grip_l_rest_offset_y=float(ws.get("grip_l_rest_offset_y", 0.28)),
        weapon_socket=weapon_socket,
        ctrl_weapon_bone=str(ws.get("ctrl_weapon_bone") or "").strip() or "CTRL-weapon",
        mch_grip_r_bone=str(ws.get("mch_grip_r_bone") or "").strip() or "MCH-grip.R",
        mch_grip_l_bone=str(ws.get("mch_grip_l_bone") or "").strip() or "MCH-grip.L",
    )


def resolve_clavicle_auto_bones(rig_profile: dict | None, *, source: str = "") -> dict[str, str]:
    """Validate and return optional bilateral `clavicle_auto_bones` (`{'L': ..., 'R': ...}`) or `{}`."""
    ctx = f" in {source}" if source else ""
    raw = (rig_profile or {}).get("clavicle_auto_bones")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"clavicle_auto_bones{ctx} must be a dict, got {type(raw).__name__}.")
    clean: dict[str, str] = {}
    for side_k, bone_v in raw.items():
        if side_k not in ("L", "R"):
            raise ValueError(f"clavicle_auto_bones{ctx} keys must be 'L' or 'R', got {side_k!r}.")
        if not isinstance(bone_v, str) or not bone_v.strip():
            raise ValueError(
                f"clavicle_auto_bones[{side_k!r}]{ctx} must be a non-empty bone name, got {bone_v!r}."
            )
        clean[side_k] = bone_v.strip()
    if clean and set(clean) != {"L", "R"}:
        raise ValueError(
            f"clavicle_auto_bones{ctx} must specify both 'L' and 'R' when non-empty, got {sorted(clean)}."
        )
    return clean


def resolve_clavicle_ctrl_bones(rig_profile: dict | None) -> dict[str, str]:
    """Resolve bilateral clavicle control bone names from `RigProfile['ctrl_bones']` or `ctrl_prefixes`."""
    prof = rig_profile or {}
    ctrl_bones = prof.get("ctrl_bones") if isinstance(prof.get("ctrl_bones"), dict) else {}
    prefixes = prof.get("ctrl_prefixes") if isinstance(prof.get("ctrl_prefixes"), dict) else {}
    raw_pref = prefixes.get("body_ctrl")
    body_pref = raw_pref if isinstance(raw_pref, str) else "CTRL-"
    out: dict[str, str] = {}
    for side in ("L", "R"):
        val = ctrl_bones.get(f"clavicle.{side}")
        out[side] = val.strip() if isinstance(val, str) and val.strip() else f"{body_pref}clavicle.{side}"
    return out


def resolve_clavicle_def_bones(rig_profile: dict | None) -> dict[str, str]:
    """Resolve bilateral clavicle deform bone names from `RigProfile['def_bones']` or `engine_contract`."""
    prof = rig_profile or {}
    def_bones = prof.get("def_bones") if isinstance(prof.get("def_bones"), dict) else {}
    ec = prof.get("engine_contract") if isinstance(prof.get("engine_contract"), dict) else {}
    raw_pref = ec.get("def_prefix")
    def_pref = raw_pref if isinstance(raw_pref, str) else "DEF-"
    out: dict[str, str] = {}
    for side in ("L", "R"):
        val = def_bones.get(f"clavicle.{side}")
        out[side] = val.strip() if isinstance(val, str) and val.strip() else f"{def_pref}clavicle.{side}"
    return out


def validate_rig_profile_contract(rig_profile: dict | None, *, source: str = "") -> dict[str, Any]:
    """Validate `RigProfile` schema keys and value types fail-closed.

    Checks performed:
      - Rejects non-dict profiles and legacy `smpl_to_ctrl` / `weapon_spec.weapon_bone` keys.
      - Requires `ctrl_bones` / `def_bones` (when present) to map non-empty strings to non-empty bone names.
      - Requires `ctrl_prefixes` / `engine_contract` (when present) to be dicts with string prefix values
        (explicit empty `""` allowed for prefix-less rigs), and `root_ctrl` (when non-null) to be a string.
      - Validates `weapon_spec` (when present) and bilateral `clavicle_auto_bones` (`{'L': ..., 'R': ...}`).
    """
    ctx = f" in {source}" if source else ""
    if rig_profile is None:
        return {}
    if not isinstance(rig_profile, dict):
        raise ValueError(f"RigProfile{ctx} must be a JSON object, got {type(rig_profile).__name__}.")
    if "smpl_to_ctrl" in rig_profile:
        raise ValueError(
            f"Legacy key 'smpl_to_ctrl'{ctx} is no longer supported; use 22-key canonical 'ctrl_bones'."
        )
    root_ctrl = rig_profile.get("root_ctrl")
    if root_ctrl is not None and not isinstance(root_ctrl, str):
        raise ValueError(f"root_ctrl{ctx} must be a string, got {type(root_ctrl).__name__}.")
    for bone_map_field in ("ctrl_bones", "def_bones"):
        val = rig_profile.get(bone_map_field)
        if val is not None:
            if not isinstance(val, dict):
                raise ValueError(f"{bone_map_field}{ctx} must be a dict, got {type(val).__name__}.")
            for k, v in val.items():
                if not isinstance(k, str) or not k.strip():
                    raise ValueError(f"{bone_map_field}{ctx} keys must be non-empty strings, got {k!r}.")
                if not isinstance(v, str) or not v.strip():
                    raise ValueError(
                        f"{bone_map_field}[{k!r}]{ctx} must be a non-empty bone name, got {v!r}."
                    )
    prefixes = rig_profile.get("ctrl_prefixes")
    if prefixes is not None:
        if not isinstance(prefixes, dict):
            raise ValueError(f"ctrl_prefixes{ctx} must be a dict, got {type(prefixes).__name__}.")
        for k, v in prefixes.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"ctrl_prefixes{ctx} keys must be non-empty strings, got {k!r}.")
            if not isinstance(v, str):
                raise ValueError(f"ctrl_prefixes[{k!r}]{ctx} must be a string, got {type(v).__name__}.")
    ec = rig_profile.get("engine_contract")
    if ec is not None:
        if not isinstance(ec, dict):
            raise ValueError(f"engine_contract{ctx} must be a dict, got {type(ec).__name__}.")
        if "def_prefix" in ec and ec["def_prefix"] is not None and not isinstance(ec["def_prefix"], str):
            raise ValueError(
                f"engine_contract.def_prefix{ctx} must be a string, got {type(ec['def_prefix']).__name__}."
            )
    if "weapon_spec" in rig_profile:
        resolve_weapon_spec(rig_profile)
    resolve_clavicle_auto_bones(rig_profile, source=source)
    return rig_profile


def compute_clamped_clavicle_2dof_swing_np(
    R_sp3_bl: np.ndarray,
    R_clav_bl: np.ndarray,
    side: str,
    *,
    gain: float = DEFAULT_CLAVICLE_GAIN,
    elev_limits_deg: tuple[float, float] = DEFAULT_CLAVICLE_ELEV_LIMITS_DEG,
    protract_limits_deg: tuple[float, float] = DEFAULT_CLAVICLE_PROTRACT_LIMITS_DEG,
) -> np.ndarray:
    """Compute a strictly twist-free (`0°` axial twist), anatomically clamped 2-DOF clavicle swing `(3, 3)`.

    Operates in `spine.003` T-pose-canonical Blender Z-up coordinates (`+X` left, `-Y` forward, `+Z` up):
      - `R_sp3_bl`, `R_clav_bl`: `(3, 3)` world delta rotation matrices (neutral T-pose == `I_3`).
      - Extracts elevation (+Z upward) and protraction (-Y forward) purely from the normalized rotated
        clavicle axis `u = normalize((R_sp3_bl.T @ R_clav_bl) @ u0)`, annihilating any spurious axial
        collar twist by construction.
      - Scales by `gain`, clamps to `(elev_limits_deg, protract_limits_deg)` within `[-90°, +90°]`,
        and reconstructs the unique minimum-angle (zero-twist) SO(3) swing matrix `R_swing` mapping
        `u0 -> u_clamped`.
    """
    if side not in ("L", "R"):
        raise ValueError(f"Invalid clavicle side={side!r}; expected 'L' or 'R'.")
    r_sp = np.asarray(R_sp3_bl, dtype=np.float64)
    r_cl = np.asarray(R_clav_bl, dtype=np.float64)
    if r_sp.shape != (3, 3) or r_cl.shape != (3, 3) or not (np.all(np.isfinite(r_sp)) and np.all(np.isfinite(r_cl))):
        raise ValueError("R_sp3_bl and R_clav_bl must be finite (3, 3) matrices.")
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(float(gain)) or not (0.0 < float(gain) <= 1.5):
        raise ValueError(f"clavicle_gain must be a finite number in (0.0, 1.5], got {gain!r}")
    g = float(gain)

    parsed_lims: list[tuple[float, float]] = []
    for lim_name, lim_val in (("elev_limits_deg", elev_limits_deg), ("protract_limits_deg", protract_limits_deg)):
        if not isinstance(lim_val, (list, tuple)) or len(lim_val) != 2:
            raise ValueError(f"{lim_name} must be a 2-element (min_deg, max_deg) pair, got {lim_val!r}")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in lim_val):
            raise ValueError(f"{lim_name} values must be finite numbers, got {lim_val!r}")
        lo, hi = float(lim_val[0]), float(lim_val[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo < -90.0 or hi > 90.0 or lo > hi:
            raise ValueError(f"{lim_name} must satisfy -90.0 <= min_deg <= max_deg <= 90.0, got [{lo}, {hi}]")
        parsed_lims.append((lo, hi))
    (e_lo, e_hi), (p_lo, p_hi) = parsed_lims

    sgn = +1.0 if side == "L" else -1.0
    u0 = np.array([sgn, 0.0, 0.0], dtype=np.float64)
    R_rel = r_sp.T @ r_cl
    u = R_rel @ u0
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-12:
        raise ValueError("Degenerate clavicle rotation produced zero-length direction vector.")
    u = u / u_norm
    u_lat = max(float(sgn * u[0]), 1e-4)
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
    u_tgt /= max(float(np.linalg.norm(u_tgt)), 1e-12)
    c = np.cross(u0, u_tgt)
    d = float(np.dot(u0, u_tgt))
    if float(np.linalg.norm(c)) < 1e-12 or d >= 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    K = np.array(
        [
            [0.0, -c[2], c[1]],
            [c[2], 0.0, -c[0]],
            [-c[1], c[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) / (1.0 + max(d, -0.999999))


def resolve_default_hand_presets(arm_mode: str, carry_hand: str = "R") -> tuple[str, str]:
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


def gaussian_smooth_1d(arr: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    """Edge-padded 1D Gaussian smoothing along axis 0 (pure NumPy)."""
    arr_f = np.asarray(arr, dtype=np.float64)
    if sigma <= 0.05 or len(arr_f) < 5:
        return arr_f.copy()
    rad = max(2, int(math.ceil(3.0 * sigma)))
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
    max_pitch_deg: float = 14.0,
    smooth_sigma: float = 2.2,
) -> np.ndarray:
    """Unwrap horizontal azimuth, Gaussian-smooth, and soft-tanh clamp pitch within `±max_pitch_deg`."""
    n = len(raw_dirs)
    az = np.zeros(n, dtype=np.float64)
    el = np.zeros(n, dtype=np.float64)
    for t in range(n):
        v = raw_dirs[t]
        h = math.hypot(float(v[0]), float(v[1]))
        az[t] = math.atan2(float(v[0]), -float(v[1])) if h > 1e-4 else (az[t - 1] if t > 0 else 0.0)
        el[t] = math.atan2(float(v[2]), max(h, 1e-4))
    az_unw = np.unwrap(az)
    az_sm = gaussian_smooth_1d(az_unw, sigma=smooth_sigma)
    el_sm = gaussian_smooth_1d(el, sigma=max(smooth_sigma, 2.5))
    max_el = math.radians(max(1.0, float(max_pitch_deg)))
    el_clamped = max_el * np.tanh(el_sm / max(max_el * 1.4, 1e-4))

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
    s_unit = (s_vec / n_s) if n_s > 1e-8 else np.array([0.0, -1.0, 0.0], dtype=np.float64)

    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(s_unit[2])) < 0.92:
        up_ref = up
    elif fallback_fwd is not None and float(np.linalg.norm(fallback_fwd)) > 1e-6:
        fb = np.asarray(fallback_fwd, dtype=np.float64)
        # Keep x_0 = s_unit x up_ref continuous across BOTH +67 deg (s_z >= +0.92) and -67 deg (s_z <= -0.92)
        up_ref = -fb if float(s_unit[2]) >= 0.0 else +fb
    else:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    x_0 = np.cross(s_unit, up_ref)
    nx = float(np.linalg.norm(x_0))
    if nx < 1e-8:
        x_0 = np.cross(s_unit, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        nx = float(np.linalg.norm(x_0))
    x_0 = x_0 / max(nx, 1e-8)
    z_0 = np.cross(x_0, s_unit)
    z_0 = z_0 / max(float(np.linalg.norm(z_0)), 1e-8)

    r_rad = math.radians(float(roll_deg))
    cr = math.cos(r_rad)
    sr = math.sin(r_rad)
    # Right-handed rotation by +roll around +s_unit (s_unit x x_0 = -z_0, s_unit x z_0 = +x_0)
    x_st = x_0 * cr - z_0 * sr
    z_st = z_0 * cr + x_0 * sr
    return x_st, s_unit, z_st


def compute_carry_weapon_frame(
    heading_fwd_xy: np.ndarray,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    carry_hand: str = "R",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute weapon carry axis, orthonormal basis `(x_st, s_ax, z_st)`, and rolled preferred palm normal.

    All angles are expressed relative to the character's smoothed horizontal pelvis heading:
      - `yaw_deg`: azimuth around world +Z (0 = dead forward, + = left/CCW, - = right/CW)
      - `pitch_deg`: elevation above horizontal (0 = level, + = forward-up, - = forward-down)
      - `roll_deg`: right-handed axial roll around weapon +Y shaft (controls blade edge / palm roll)
    """
    fwd = np.array([float(heading_fwd_xy[0]), float(heading_fwd_xy[1]), 0.0], dtype=np.float64)
    nf = float(np.linalg.norm(fwd))
    fwd = (fwd / nf) if nf > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    left = np.cross(up, fwd)  # (+1, 0, 0) when fwd == (0, -1, 0)

    y_rad = math.radians(float(yaw_deg))
    p_rad = math.radians(float(pitch_deg))
    horiz_dir = math.cos(y_rad) * fwd + math.sin(y_rad) * left
    s_ax = math.cos(p_rad) * horiz_dir + math.sin(p_rad) * up

    x_st, s_unit, z_st = build_weapon_basis_with_roll(s_ax, roll_deg=roll_deg, fallback_fwd=horiz_dir)
    pref_palm = (-x_st if str(carry_hand).upper() == "R" else +x_st).copy()
    pref_palm = pref_palm / max(float(np.linalg.norm(pref_palm)), 1e-8)
    return s_unit, x_st, z_st, pref_palm


def clamp_weapon_axis_floor_np(
    anchor_xyz: np.ndarray,
    sdir: np.ndarray,
    rail_pos: float,
    half_weapon_len: float,
    z_tip_min: float = 0.028,
) -> np.ndarray:
    """Minimally tilt unit axis `sdir` upward so neither weapon tip (`±half_weapon_len`) drops below `z_tip_min`."""
    d = np.asarray(sdir, dtype=np.float64)
    nrm = float(np.linalg.norm(d))
    d = d / nrm if nrm > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    az = float(anchor_xyz[2])
    l_fwd = float(half_weapon_len) - float(rail_pos)
    l_bck = -float(half_weapon_len) - float(rail_pos)
    z_fwd = az + l_fwd * float(d[2])
    z_bck = az + l_bck * float(d[2])
    new_sz = None
    if z_fwd < z_tip_min and l_fwd > 1e-3:
        new_sz = max(-0.98, min(0.98, (z_tip_min - az) / l_fwd))
    elif z_bck < z_tip_min and l_bck < -1e-3:
        new_sz = max(-0.98, min(0.98, (z_tip_min - az) / l_bck))
    if new_sz is None:
        return d
    h_xy = math.hypot(float(d[0]), float(d[1]))
    new_h = math.sqrt(max(1e-6, 1.0 - new_sz * new_sz))
    if h_xy > 1e-4:
        out = np.array([d[0] * (new_h / h_xy), d[1] * (new_h / h_xy), new_sz], dtype=np.float64)
    else:
        out = np.array([0.0, -new_h, new_sz], dtype=np.float64)
    return out / max(float(np.linalg.norm(out)), 1e-8)


def _normalize_rows(arr: np.ndarray, fallback: Sequence[float] = (0.0, -1.0, 0.0)) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.empty_like(arr, dtype=np.float64)
    fb = np.asarray(fallback, dtype=np.float64)
    for t in range(len(arr)):
        if norms[t, 0] > 1e-6:
            out[t] = arr[t] / norms[t, 0]
        else:
            out[t] = fb
    return out


def _compute_chest_fwds_and_poles(kin: BodyKinematicsInput) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T = kin.num_frames
    ch_fwds = np.zeros((T, 3), dtype=np.float64)
    poles_r = np.zeros((T, 3), dtype=np.float64)
    poles_l = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        v_lr = kin.S_l[t] - kin.S_r[t]
        cf = np.array([v_lr[1], -v_lr[0], 0.0], dtype=np.float64)
        cf_n = float(np.linalg.norm(cf))
        ch_fwds[t] = (cf / cf_n) if cf_n > 1e-4 else np.array([0.0, -1.0, 0.0], dtype=np.float64)

        pr = kin.E_r[t] - 0.5 * (kin.S_r[t] + kin.W_r[t])
        pl = kin.E_l[t] - 0.5 * (kin.S_l[t] + kin.W_l[t])
        poles_r[t] = pr if np.linalg.norm(pr) > 0.025 else (poles_r[t - 1] if t > 0 else np.array([-0.6, 0.3, -0.7]))
        poles_l[t] = pl if np.linalg.norm(pl) > 0.025 else (poles_l[t - 1] if t > 0 else np.array([+0.6, 0.3, -0.7]))
    return ch_fwds, poles_r, poles_l


def _raw_wrist_diff_and_seps(kin: BodyKinematicsInput, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    T = kin.num_frames
    front_hand = str(cfg.get("front_hand", "L")).upper()
    min_sep = float(cfg.get("min_sep", 0.28))
    max_sep = float(cfg.get("max_sep", 0.56))
    default_sep = float(cfg.get("hand_sep", 0.34))
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    raw_seps = np.zeros(T, dtype=np.float64)
    for t in range(T):
        d = (kin.W_l[t] - kin.W_r[t]) if front_hand == "L" else (kin.W_r[t] - kin.W_l[t])
        d_len = float(np.linalg.norm(d))
        raw_seps[t] = max(min_sep, min(max_sep, d_len if d_len > 0.12 else default_sep))
        raw_dirs[t] = (d / d_len) if d_len > 0.05 else (raw_dirs[t - 1] if t > 0 else np.array([0.0, -1.0, 0.0]))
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
    sm_dirs = _normalize_rows(gaussian_smooth_1d(raw_dirs, sigma=float(cfg.get("dir_smooth_sigma", 1.8))))
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=1.8),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=2.0),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=2.0),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=1.8),
        anchor_mode="wrist_midpoint",
        defaults={"l_reach_ratio": 0.89},
    )


def _strategy_planar_fit(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    raw_dirs, raw_seps = _raw_wrist_diff_and_seps(kin, cfg)
    sm_dirs = stabilize_weapon_axis_planar(
        raw_dirs,
        max_pitch_deg=float(cfg.get("max_pitch_deg", 14.0)),
        smooth_sigma=float(cfg.get("dir_smooth_sigma", 2.2)),
    )
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=2.2),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=2.4),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=2.4),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=1.8),
        anchor_mode="wrist_r",
        defaults={"l_reach_ratio": 0.89, "plane_z_blend": 0.35},
    )


def _strategy_hand_faithful(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    raw_dirs, raw_seps = _raw_wrist_diff_and_seps(kin, cfg)
    sm_dirs = stabilize_weapon_axis_planar(
        raw_dirs,
        max_pitch_deg=float(cfg.get("max_pitch_deg", 14.0)),
        smooth_sigma=float(cfg.get("dir_smooth_sigma", 1.6)),
    )
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=1.8),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=2.0),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=2.0),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=1.8),
        anchor_mode="wrist_r",
        defaults={"l_reach_ratio": 0.96, "plane_z_blend": 0.35},
    )


def _strategy_linear_thrust(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    _, raw_seps = _raw_wrist_diff_and_seps(kin, cfg)
    p_rad = math.radians(float(cfg.get("thrust_pitch_deg", -1.5)))
    sm_dirs = np.tile(np.array([0.0, -math.cos(p_rad), math.sin(p_rad)], dtype=np.float64), (T, 1))
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=2.2),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=2.4),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=2.4),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=1.8),
        anchor_mode="wrist_r",
        defaults={"l_reach_ratio": 0.89, "plane_z_blend": 0.35},
    )


def _strategy_torso_whip(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    front_hand = str(cfg.get("front_hand", "L")).upper()
    ch_fwds, _, _ = _compute_chest_fwds_and_poles(kin)
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    raw_pr = np.zeros((T, 3), dtype=np.float64)
    raw_pl = np.zeros((T, 3), dtype=np.float64)
    hand_sep = float(cfg.get("hand_sep", 0.38))
    whip_gain = float(cfg.get("whip_gain", 0.50))
    whip_max = math.radians(float(cfg.get("whip_max_deg", 22.0)))
    base_ang = math.radians(float(cfg.get("weapon_chest_angle_deg", +65.0 if front_hand == "L" else -65.0)))
    elev_rad = math.radians(float(cfg.get("weapon_elev_deg", -2.5)))
    ce = math.cos(elev_rad)

    for t in range(T):
        cf = ch_fwds[t]
        az_ch = math.atan2(float(cf[0]), -float(cf[1]))
        h_mid = 0.5 * (kin.W_r[t] + kin.W_l[t])
        rad_xy = np.array([h_mid[0] - kin.C_ch[t, 0], h_mid[1] - kin.C_ch[t, 1]], dtype=np.float64)
        az_hand = math.atan2(float(rad_xy[0]), -float(rad_xy[1])) if np.linalg.norm(rad_xy) > 0.05 else az_ch
        whip_raw = (az_hand - az_ch + math.pi) % (2.0 * math.pi) - math.pi
        whip = max(-whip_max, min(whip_max, whip_raw * whip_gain))
        az_w = az_ch + base_ang + whip
        raw_dirs[t] = [ce * math.sin(az_w), -ce * math.cos(az_w), math.sin(elev_rad)]
        raw_pr[t] = _rot_z_vec(az_ch, (-0.65, 0.40, -0.65))
        raw_pl[t] = _rot_z_vec(az_ch, (+0.65, 0.40, -0.65))

    sm_dirs = _normalize_rows(gaussian_smooth_1d(raw_dirs, sigma=float(cfg.get("dir_smooth_sigma", 2.0))))
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=np.full(T, hand_sep, dtype=np.float64),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=2.2),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=2.2),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=1.8),
        anchor_mode="chest_arc",
        defaults={"arc_radius": 0.41, "plane_z_blend": 0.60, "l_reach_ratio": 0.89},
    )


def _strategy_body_radial_sweep(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    _, raw_seps = _raw_wrist_diff_and_seps(kin, cfg)
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        s_mid = 0.5 * (kin.S_r[t] + kin.S_l[t])
        h_mid = 0.5 * (kin.W_r[t] + kin.W_l[t])
        rad = np.array([h_mid[0] - s_mid[0], h_mid[1] - s_mid[1], (h_mid[2] - s_mid[2]) * 0.25], dtype=np.float64)
        nrm = float(np.linalg.norm(rad))
        raw_dirs[t] = (rad / nrm) if nrm > 0.05 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    sm_dirs = _normalize_rows(gaussian_smooth_1d(raw_dirs, sigma=float(cfg.get("dir_smooth_sigma", 1.8))))
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=1.8),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=2.0),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=2.0),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=1.8),
        anchor_mode="wrist_midpoint",
        defaults={"l_reach_ratio": 0.89},
    )


def _strategy_diagonal_guard(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    front_hand = str(cfg.get("front_hand", "L")).upper()
    min_sep = float(cfg.get("min_sep", 0.28))
    max_sep = float(cfg.get("max_sep", 0.56))
    sep_scale = float(cfg.get("sep_scale", 0.84))
    ch_fwds, raw_pr, raw_pl = _compute_chest_fwds_and_poles(kin)
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    raw_seps = np.zeros(T, dtype=np.float64)

    wl_src = kin.j3_wrist_l if kin.j3_wrist_l is not None else kin.W_l
    wr_src = kin.j3_wrist_r if kin.j3_wrist_r is not None else kin.W_r
    for t in range(T):
        d = (wl_src[t] - wr_src[t]) if front_hand == "L" else (wr_src[t] - wl_src[t])
        d_len = float(np.linalg.norm(d))
        raw_dirs[t] = (d / d_len) if d_len > 0.05 else np.array([0.85, 0.0, 0.52], dtype=np.float64)
        raw_seps[t] = max(min_sep, min(max_sep, d_len * sep_scale))

    sm_dirs = _normalize_rows(gaussian_smooth_1d(raw_dirs, sigma=float(cfg.get("dir_smooth_sigma", 2.0))))
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=2.2),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=2.4),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=2.4),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=1.8),
        anchor_mode="chest_guard",
        defaults={"guard_dist_m": 0.33, "l_reach_ratio": 0.89},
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
        sm_dirs = _normalize_rows(gaussian_smooth_1d(raw_dirs, sigma=float(cfg.get("dir_smooth_sigma", 1.8))))
    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=gaussian_smooth_1d(raw_seps, sigma=2.2),
        poles_r=gaussian_smooth_1d(raw_pr, sigma=2.4),
        poles_l=gaussian_smooth_1d(raw_pl, sigma=2.4),
        chest_fwds=gaussian_smooth_1d(ch_fwds, sigma=1.8),
        anchor_mode="wrist_midpoint",
        defaults={"l_reach_ratio": 0.95},
    )


def _strategy_parametric_arc(kin: BodyKinematicsInput, cfg: dict, weapon_spec: WeaponSpec) -> WeaponTrajectoryPlan:
    T = kin.num_frames
    arc_cfg = cfg.get("weapon_arc") or {}
    az0 = math.radians(float(arc_cfg.get("az_start_deg", -100.0)))
    az1 = math.radians(float(arc_cfg.get("az_end_deg", +80.0)))
    el0 = math.radians(float(arc_cfg.get("elev_start_deg", -4.0)))
    el1 = math.radians(float(arc_cfg.get("elev_end_deg", +4.0)))
    u_arr = np.linspace(0.0, 1.0, T, dtype=np.float64)
    s_phase = np.clip((u_arr - 0.14) / 0.64, 0.0, 1.0)
    s_phase = s_phase * s_phase * (3.0 - 2.0 * s_phase)
    s_phase = s_phase - 0.06 * np.sin(np.clip(u_arr / 0.25, 0.0, 1.0) * math.pi)

    sm_dirs = np.zeros((T, 3), dtype=np.float64)
    body_yaws = np.zeros(T, dtype=np.float64)
    ch_fwds = np.zeros((T, 3), dtype=np.float64)
    poles_r = np.zeros((T, 3), dtype=np.float64)
    poles_l = np.zeros((T, 3), dtype=np.float64)
    body_lag_rad = math.radians(float(arc_cfg.get("body_lag_deg", 60.0)))

    for t in range(T):
        az_t = az0 + (az1 - az0) * float(s_phase[t])
        el_t = el0 + (el1 - el0) * float(s_phase[t])
        ce = math.cos(el_t)
        sm_dirs[t] = [ce * math.sin(az_t), -ce * math.cos(az_t), math.sin(el_t)]
        by = max(math.radians(-105.0), min(math.radians(105.0), az_t - body_lag_rad))
        body_yaws[t] = by
        ch_fwds[t] = _rot_z_vec(by, (0.0, -1.0, 0.0))
        poles_r[t] = _rot_z_vec(by, (-0.65, 0.40, -0.65))
        poles_l[t] = _rot_z_vec(by, (+0.65, 0.40, -0.65))

    return WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=np.full(T, float(arc_cfg.get("hand_sep", 0.36)), dtype=np.float64),
        poles_r=poles_r,
        poles_l=poles_l,
        chest_fwds=ch_fwds,
        anchor_mode="chest_arc",
        body_yaws_rad=body_yaws,
        defaults={
            "arc_radius": float(arc_cfg.get("arc_radius", 0.42)),
            "pelvis_share": float(arc_cfg.get("pelvis_share", 0.45)),
            "plane_z_blend": 1.0,
            "l_reach_ratio": 0.89,
        },
    )


# ---------------------------------------------------------------------------
# StrategyRegistry & External `--plugin` Loader
# ---------------------------------------------------------------------------


WeaponStrategyFn = Callable[[BodyKinematicsInput, dict, WeaponSpec], WeaponTrajectoryPlan]
PostureModifierFn = Callable[[Any, dict[str, Any]], Any]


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


def apply_recipe_plan_overrides(plan: WeaponTrajectoryPlan, cfg: dict) -> WeaponTrajectoryPlan:
    """Apply declarative `ActionRecipe` overrides (such as `anchor_mode`) onto a validated plan."""
    if "anchor_mode" in cfg:
        raw_am = cfg["anchor_mode"]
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
        self._gate4_contracts: dict[str, dict[str, Any]] = {}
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

    def register_gate4_contract(self, name: str, contract: dict[str, Any], *, overwrite: bool = False) -> None:
        key = str(name).strip()
        if not key:
            raise ValueError("gate4_contract name must be a non-empty string.")
        if not isinstance(contract, dict):
            raise ValueError(f"gate4_contract {key!r} must be a dict.")
        if key in self._gate4_contracts and not overwrite:
            raise ValueError(f"gate4_contract {key!r} is already registered (pass overwrite=True to replace).")
        merged = dict(DEFAULT_GATE4_CONTRACTS["linear_thrust"])
        merged.update(contract)
        merged["name"] = key
        self._gate4_contracts[key] = merged

    def list_gate4_contracts(self) -> tuple[str, ...]:
        return tuple(self._gate4_contracts.keys())

    def resolve_gate4_contract(
        self,
        spec: str | dict[str, Any] | None,
        *,
        default_name: str = "linear_thrust",
    ) -> dict[str, Any]:
        """Resolve a Gate-4 contract from a preset name, inline override dict, or default preset."""
        if spec is None or (isinstance(spec, str) and not spec.strip()):
            if default_name not in self._gate4_contracts:
                avail = ", ".join(sorted(self._gate4_contracts))
                raise ValueError(f"Unknown default gate4_contract={default_name!r}; available: [{avail}]")
            return dict(self._gate4_contracts[default_name])
        if isinstance(spec, str):
            key = spec.strip()
            if key not in self._gate4_contracts:
                avail = ", ".join(sorted(self._gate4_contracts))
                raise ValueError(f"Unknown gate4_contract={key!r}; available: [{avail}]")
            return dict(self._gate4_contracts[key])
        if isinstance(spec, dict):
            if spec.get("preset"):
                base_name = str(spec["preset"]).strip()
            elif spec.get("name") and str(spec["name"]).strip() in self._gate4_contracts:
                base_name = str(spec["name"]).strip()
            else:
                base_name = default_name
            if base_name not in self._gate4_contracts:
                avail = ", ".join(sorted(self._gate4_contracts))
                raise ValueError(f"Unknown base gate4_contract={base_name!r}; available: [{avail}]")
            merged = dict(self._gate4_contracts[base_name])
            for k, v in spec.items():
                if k != "preset":
                    merged[k] = v
            return merged
        raise ValueError(f"gate4_contract must be a preset name or dict, got {type(spec).__name__}")

    def load_plugin(self, plugin_path: str | Path) -> Path:
        """Load a downstream StrategyPlugin `.py` module and invoke its `register(registry)` entry point."""
        import sys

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
        # Register module before exec_module so @dataclass + `from __future__ import annotations` works cleanly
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


def _noop_posture_modifier(*args, **kwargs):
    """Sentinel registration for built-in Blender posture modifiers dispatched by name."""
    return None


def create_default_registry(plugins: Sequence[str | Path] = ()) -> StrategyRegistry:
    """Create a fresh `StrategyRegistry` populated with all built-ins and optional `--plugin` modules."""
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
    for cname, cdict in DEFAULT_GATE4_CONTRACTS.items():
        reg.register_gate4_contract(cname, cdict)
    for plugin_path in plugins:
        if str(plugin_path).strip():
            reg.load_plugin(plugin_path)
    return reg


def resolve_posture_modifiers(
    cfg: dict,
    registry: StrategyRegistry | None = None,
    *,
    default_modifiers: Sequence[str] = ("weapon_floor_clamp",),
    solver: str | None = None,
) -> list[str]:
    """Validate and return the ordered list of `posture_modifiers` for an `ActionRecipe`."""
    raw = cfg.get("posture_modifiers")
    if raw is None:
        mods = list(default_modifiers)
    elif isinstance(raw, list):
        mods = [str(m).strip() for m in raw if str(m).strip()]
    else:
        raise ValueError(f"posture_modifiers must be a list of modifier names, got {type(raw).__name__}")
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
    if abs(pairs[0][0] - 0.0) > 1e-6 or abs(pairs[-1][0] - 1.0) > 1e-6:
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
    if n >= 12:
        s_sm = gaussian_smooth_1d(src_u[:, None], sigma=1.4)[:, 0]
        s_sm[0] = src_u[0]
        s_sm[-1] = src_u[-1]
        src_u = np.maximum.accumulate(np.clip(s_sm, 0.0, 1.0))
    return src_u


def validate_action_recipe(
    cfg: dict,
    *,
    solver: str = "coupled_ik",
    registry: StrategyRegistry | None = None,
    allow_unknown_keys: bool = False,
) -> dict:
    """Pure-Python fail-closed validator for a single `ActionRecipe` shared by `coupled_ik` and `fbx` solvers."""
    if not isinstance(cfg, dict):
        raise ValueError(f"ActionRecipe must be a dict, got {type(cfg).__name__}")
    if solver not in VALID_SOLVERS:
        raise ValueError(f"Invalid solver={solver!r}; expected one of {VALID_SOLVERS}")

    legacy_found = [k for k in sorted(cfg) if k in LEGACY_ACTION_RECIPE_KEYS]
    if legacy_found:
        hints = "; ".join(f"{k!r} -> {LEGACY_ACTION_RECIPE_KEYS[k]}" for k in legacy_found)
        raise ValueError(f"Deprecated legacy ActionRecipe key(s) are not supported: {hints}")

    allowed_keys = COUPLED_IK_RECIPE_KEYS if solver == "coupled_ik" else FBX_RECIPE_KEYS
    if not allow_unknown_keys:
        unknown = sorted(k for k in cfg if k not in allowed_keys)
        if unknown:
            raise ValueError(f"Unknown or unsupported ActionRecipe key(s) for solver={solver!r}: {unknown}")

    out = dict(cfg)
    reg = registry if registry is not None else create_default_registry()

    if solver == "fbx":
        if not str(out.get("fbx") or "").strip():
            raise ValueError("Clip config requires a non-empty 'fbx' path.")
        if not str(out.get("action") or "").strip():
            out["action"] = Path(str(out["fbx"])).stem
    else:
        if not str(out.get("npz") or "").strip():
            raise ValueError("ActionRecipe for solver='coupled_ik' requires a non-empty 'npz' path.")
        if not str(out.get("action") or "").strip():
            raise ValueError("ActionRecipe for solver='coupled_ik' requires a non-empty 'action' name.")

    default_arm = "weapon-2hand" if solver == "coupled_ik" else "fk"
    arm_mode = str(out.get("arm_mode", default_arm)).strip()
    if arm_mode not in VALID_ARM_MODES:
        raise ValueError(f"Invalid arm_mode={arm_mode!r}; expected one of {VALID_ARM_MODES}")
    out["arm_mode"] = arm_mode

    default_ws = "planar_fit" if solver == "coupled_ik" else "wrist_diff"
    weapon_strategy = str(out.get("weapon_strategy", default_ws)).strip()
    reg.get_weapon_strategy(weapon_strategy)
    out["weapon_strategy"] = weapon_strategy

    if "anchor_mode" in out:
        if arm_mode != "weapon-2hand":
            raise ValueError(
                f"anchor_mode is only supported when arm_mode='weapon-2hand', got arm_mode={arm_mode!r}."
            )
        raw_am = out["anchor_mode"]
        if not isinstance(raw_am, str) or raw_am.strip() not in VALID_RECIPE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid anchor_mode={raw_am!r}; expected one of {VALID_RECIPE_ANCHOR_MODES}"
            )
        out["anchor_mode"] = raw_am.strip()

    carry_hand = str(out.get("carry_hand", "R")).upper()
    if carry_hand not in ("L", "R"):
        raise ValueError(f"Invalid carry_hand={carry_hand!r}; expected 'L' or 'R'")
    out["carry_hand"] = carry_hand

    front_hand = str(out.get("front_hand", "L")).upper()
    if front_hand not in ("L", "R"):
        raise ValueError(f"Invalid front_hand={front_hand!r}; expected 'L' or 'R'")
    out["front_hand"] = front_hand

    if out.get("target_frames") is not None:
        tf = out["target_frames"]
        if isinstance(tf, bool) or not isinstance(tf, int) or tf < 2:
            raise ValueError(f"target_frames must be an integer >= 2, got {tf!r}")
        out["target_frames"] = tf

    if out.get("timing_knots") is not None:
        validate_timing_knots(out["timing_knots"])

    default_r_preset, default_l_preset = resolve_default_hand_presets(arm_mode, carry_hand)
    r_preset, l_preset = validate_hand_presets(
        out.get("r_preset") or default_r_preset,
        out.get("l_preset") or default_l_preset,
    )
    out["r_preset"] = r_preset
    out["l_preset"] = l_preset

    out["posture_modifiers"] = resolve_posture_modifiers(
        out, reg, default_modifiers=("weapon_floor_clamp",), solver=solver
    )

    raw_cm = out.get("clavicle_mode", DEFAULT_CLAVICLE_MODE)
    if not isinstance(raw_cm, str) or raw_cm.strip() not in VALID_CLAVICLE_MODES:
        raise ValueError(f"Invalid clavicle_mode={raw_cm!r}; expected one of {VALID_CLAVICLE_MODES}")
    clavicle_mode = raw_cm.strip()
    out["clavicle_mode"] = clavicle_mode
    if clavicle_mode != "source_2dof":
        bad_clav_params = [k for k in _CLAVICLE_SOURCE_2DOF_PARAM_KEYS if k in out]
        if bad_clav_params:
            raise ValueError(
                f"Clavicle tuning parameter(s) {bad_clav_params} are only valid under "
                f'clavicle_mode="source_2dof", got clavicle_mode={clavicle_mode!r}.'
            )
    else:
        raw_gain = out.get("clavicle_gain", DEFAULT_CLAVICLE_GAIN)
        if isinstance(raw_gain, bool) or not isinstance(raw_gain, (int, float)):
            raise ValueError(f"clavicle_gain must be a finite number in (0.0, 1.5], got {raw_gain!r}")
        gain_f = float(raw_gain)
        if not math.isfinite(gain_f) or gain_f <= 0.0 or gain_f > 1.5:
            raise ValueError(f"clavicle_gain must lie in (0.0, 1.5], got {raw_gain!r}")
        out["clavicle_gain"] = gain_f

        for lim_key, default_lim in (
            ("clavicle_elev_limits_deg", DEFAULT_CLAVICLE_ELEV_LIMITS_DEG),
            ("clavicle_protract_limits_deg", DEFAULT_CLAVICLE_PROTRACT_LIMITS_DEG),
        ):
            raw_lim = out.get(lim_key, list(default_lim))
            if not isinstance(raw_lim, (list, tuple)) or len(raw_lim) != 2:
                raise ValueError(f"{lim_key} must be a 2-element [min_deg, max_deg] pair, got {raw_lim!r}")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_lim):
                raise ValueError(f"{lim_key} values must be finite numbers, got {raw_lim!r}")
            lo, hi = float(raw_lim[0]), float(raw_lim[1])
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"{lim_key} values must be finite, got {raw_lim!r}")
            if lo < -90.0 or hi > 90.0 or lo > hi:
                raise ValueError(
                    f"{lim_key} must satisfy -90.0 <= min_deg <= max_deg <= 90.0, got [{lo}, {hi}]"
                )
            out[lim_key] = [lo, hi]

    if out.get("gate4_contract") is not None:
        reg.resolve_gate4_contract(out["gate4_contract"])

    if solver == "fbx":
        finger_mode = str(out.get("finger_mode", "retarget")).strip()
        if finger_mode not in VALID_FINGER_MODES:
            raise ValueError(f"Invalid finger_mode={finger_mode!r}; expected one of {VALID_FINGER_MODES}")
        out["finger_mode"] = finger_mode

        root_motion = str(out.get("root_motion", "in-place")).strip()
        if root_motion not in VALID_ROOT_MOTION_MODES:
            raise ValueError(f"Invalid root_motion={root_motion!r}; expected one of {VALID_ROOT_MOTION_MODES}")
        out["root_motion"] = root_motion

        foot_ik = str(out.get("foot_ik", "ground")).strip()
        if foot_ik not in VALID_FOOT_IK_MODES:
            raise ValueError(f"Invalid foot_ik={foot_ik!r}; expected one of {VALID_FOOT_IK_MODES}")
        out["foot_ik"] = foot_ik

        raw_fps = out.get("fps_out", 60.0)
        if isinstance(raw_fps, bool) or not isinstance(raw_fps, (int, float)):
            raise ValueError(f"fps_out must be a finite positive number, got {raw_fps!r}")
        fps_out = float(raw_fps)
        if not math.isfinite(fps_out) or fps_out <= 0.0:
            raise ValueError(f"fps_out must be positive, got {fps_out}")
        out["fps_out"] = fps_out

        out.setdefault("root_xy_scale", 1.0)
        out.setdefault("floor_z", 0.002)
        out.setdefault("loop_seamless", False)
        out.setdefault("loop_blend_frames", 4)
        out.setdefault("plant_both_feet", False)
        out.setdefault("max_wrist_bend_deg", 30.0)
        out.setdefault("carry_rail_pos", -0.35)
        out.setdefault("carry_abduction_deg", 14.0)
        for angle_key in ("carry_yaw_deg", "carry_pitch_deg", "carry_roll_deg"):
            if out.get(angle_key) is not None:
                raw_ang = out[angle_key]
                if isinstance(raw_ang, bool) or not isinstance(raw_ang, (int, float)):
                    raise ValueError(f"{angle_key} must be a finite number, got {raw_ang!r}")
                val_ang = float(raw_ang)
                if not math.isfinite(val_ang):
                    raise ValueError(f"{angle_key} must be finite, got {raw_ang!r}")
                out[angle_key] = val_ang
        if out.get("carry_min_lateral_m") is not None:
            raw_lat = out["carry_min_lateral_m"]
            if isinstance(raw_lat, bool) or not isinstance(raw_lat, (int, float)):
                raise ValueError(f"carry_min_lateral_m must be a finite number >= 0, got {raw_lat!r}")
            val_lat = float(raw_lat)
            if not math.isfinite(val_lat) or val_lat < 0.0:
                raise ValueError(f"carry_min_lateral_m must be >= 0, got {raw_lat!r}")
            out["carry_min_lateral_m"] = val_lat
        out.setdefault("s_r_rail", -0.52 if front_hand == "L" else +0.14)
        out.setdefault("min_sep", 0.26)
        out.setdefault("max_sep", 0.56)
        out.setdefault("plant_height_thresh_m", 0.045)
        out.setdefault("plant_speed_thresh_mps", 0.28)
        out.setdefault("plant_min_frames", 3)
        out.setdefault("plant_blend_frames", 2)
    else:
        raw_denoise = out.get("denoise_mode", mf.DEFAULT_DENOISE_MODE)
        if not isinstance(raw_denoise, str) or not raw_denoise.strip():
            raise ValueError(f"denoise_mode must be a non-empty string, got {raw_denoise!r}")
        denoise_mode = raw_denoise.strip()
        reg.get_denoise_strategy(denoise_mode)
        out["denoise_mode"] = denoise_mode
        if denoise_mode == "adaptive" and "smooth_sigma" in out:
            raise ValueError(
                'smooth_sigma is ignored under denoise_mode="adaptive" (default). '
                'Set "denoise_mode": "fixed" to use smooth_sigma, or omit smooth_sigma '
                "and tune denoise_tau_still_s / denoise_tau_fast_s / denoise_v_ref_mps."
            )
        if denoise_mode == "fixed":
            bad_adp = [k for k in ("denoise_tau_still_s", "denoise_tau_fast_s", "denoise_v_ref_mps") if k in out]
            if bad_adp:
                raise ValueError(
                    f"Adaptive denoise keys {bad_adp} are ignored under denoise_mode='fixed'. "
                    'Use "denoise_mode": "adaptive" or remove those keys.'
                )
        # Validate smooth_sigma and optional adaptive denoise parameters (fail-closed)
        mf.DenoiseConfig.from_recipe(out)

        raw_fc_use = out.get("use_foot_contact_grounding", False)
        if not isinstance(raw_fc_use, bool):
            raise ValueError(f"use_foot_contact_grounding must be a bool, got {raw_fc_use!r}")
        out["use_foot_contact_grounding"] = raw_fc_use

        raw_fc_lo = out.get("foot_contact_low", 0.25)
        raw_fc_hi = out.get("foot_contact_high", 0.65)
        for k_name, raw_v in (("foot_contact_low", raw_fc_lo), ("foot_contact_high", raw_fc_hi)):
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                raise ValueError(f"{k_name} must be a finite number in [0.0, 1.0], got {raw_v!r}")
            fv = float(raw_v)
            if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
                raise ValueError(f"{k_name} must lie in [0.0, 1.0], got {raw_v!r}")
        fc_lo, fc_hi = float(raw_fc_lo), float(raw_fc_hi)
        if fc_lo >= fc_hi:
            raise ValueError(f"foot_contact_low ({fc_lo}) must be strictly less than foot_contact_high ({fc_hi}).")
        out["foot_contact_low"] = fc_lo
        out["foot_contact_high"] = fc_hi

    return out


def enforce_gate4_strict(failed_actions: Sequence[str], *, strict: bool) -> None:
    """Fail closed with exit code 1 when `strict=True` and one or more clips failed Gate-4."""
    failed = [str(a) for a in failed_actions if str(a).strip()]
    if strict and failed:
        print(f"GATE4_STRICT_FAILED={','.join(failed)}", flush=True)
        raise SystemExit(1)
