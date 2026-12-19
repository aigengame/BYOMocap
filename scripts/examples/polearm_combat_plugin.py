#!/usr/bin/env python3
"""BYOMocap — Reference Polearm Combat StrategyPlugin (`scripts/examples/polearm_combat_plugin.py`).

Gold-reference Tier-2 `--plugin` module demonstrating how concrete game/weapon specializations
extend BYOMocap strictly through the public `register(registry: StrategyRegistry)` entry point
without modifying generic core solver code.

Zero top-level `bpy` / `mathutils` imports so `StrategyRegistry.load_plugin()` and
`scripts/local/validate_config.py` work identically in pure-Python CI and headless Blender 5.2+ LTS.

Registered capabilities:
  - 7 Polearm combat `weapon_strategy` plugins backed at runtime by
    `configs/examples/action_presets/polearm_weapon_strategies.example.json`:
      `polearm:hand_faithful`, `polearm:linear_thrust`, `polearm:torso_whip`,
      `polearm:body_radial_sweep`, `polearm:diagonal_guard`, `polearm:sagittal_cleave`,
      `polearm:parametric_arc`.
  - Posture modifier `polearm:overhead_torso_align`:
      Squares torso/gaze toward the sagittal plane (`pre_arm`) and blends overhead mid-hand anchor,
      grip separation, palm normals, and elbow poles (`pre_weapon_solve`) driven by optional
      `ctx["video_weapon_pitch_deg"]` (a clean no-op when `video_weapon_pitch_deg` is `None`).
  - Motion Quality Gate combat gameplay contracts loaded dynamically at runtime from
    `configs/examples/action_presets/combat_quality_gates.example.json` (non-clobbering).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

import contract_schemas as cs
import retarget_strategies as strat

_REPO_ROOT = Path(__file__).resolve().parents[2]
COMBAT_QUALITY_GATES_PACK_PATH = (
    _REPO_ROOT / "configs" / "examples" / "action_presets" / "combat_quality_gates.example.json"
)
POLEARM_WEAPON_STRATEGIES_PATH = (
    _REPO_ROOT / "configs" / "examples" / "action_presets" / "polearm_weapon_strategies.example.json"
)

POLEARM_WEAPON_STRATEGY_NAMES: tuple[str, ...] = (
    "polearm:hand_faithful",
    "polearm:linear_thrust",
    "polearm:torso_whip",
    "polearm:body_radial_sweep",
    "polearm:diagonal_guard",
    "polearm:sagittal_cleave",
    "polearm:parametric_arc",
)

# ---------------------------------------------------------------------------
# Overhead Polearm Cleave Alignment Constants (Category 3 — Plugin-Local)
# ---------------------------------------------------------------------------

EPS_WEIGHT = 1e-4
SMOOTHSTEP_COEFF = 3.0
DIR_MIN_NORM_M = strat.DIR_MIN_NORM_M
VEC_NORM_EPS = strat.VEC_NORM_EPS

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

# ---------------------------------------------------------------------------
# Typed Domain Validators, Runtime Preset Loader & Fail-Closed `strategy_params`
# ---------------------------------------------------------------------------

_FieldValidator = Callable[[Any, str], Any]


def _v_finite(val: Any, label: str) -> float:
    return cs.validate_finite_float(val, label)


def _v_pos(val: Any, label: str) -> float:
    return cs.validate_finite_float(val, label, positive=True)


def _v_nonneg(val: Any, label: str) -> float:
    return cs.validate_non_negative_float(val, label)


def _v_unit(val: Any, label: str) -> float:
    return cs.validate_unit_interval(val, label)


def _v_vec3_nonzero(val: Any, label: str) -> tuple[float, float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-element numeric vector, got {val!r}")
    coords = tuple(cs.validate_finite_float(c, f"{label}[{i}]") for i, c in enumerate(val))
    nrm = math.sqrt(coords[0] * coords[0] + coords[1] * coords[1] + coords[2] * coords[2])
    if nrm <= VEC_NORM_EPS:
        raise ValueError(f"{label} must be a non-zero 3-vector, got norm={nrm:.3e}")
    return coords


# Strictly strategy-private `strategy_params` schemas (zero overlap with generic top-level ActionRecipe keys).
_STRATEGY_PARAM_SPECS: Mapping[str, Mapping[str, _FieldValidator]] = MappingProxyType(
    {
        "polearm:hand_faithful": MappingProxyType({}),
        "polearm:linear_thrust": MappingProxyType(
            {
                "thrust_pitch_deg": _v_finite,
            }
        ),
        "polearm:torso_whip": MappingProxyType(
            {
                "whip_gain": _v_nonneg,
                "whip_max_deg": _v_pos,
                "weapon_chest_angle_deg": _v_finite,
                "weapon_elev_deg": _v_finite,
                "arc_radius": _v_pos,
                "arc_z": _v_finite,
            }
        ),
        "polearm:body_radial_sweep": MappingProxyType(
            {
                "radial_sweep_z_weight": _v_nonneg,
            }
        ),
        "polearm:diagonal_guard": MappingProxyType(
            {
                "sep_scale": _v_pos,
                "guard_dist_m": _v_pos,
                "guard_x_offset_m": _v_finite,
                "guard_z_m": _v_finite,
            }
        ),
        "polearm:sagittal_cleave": MappingProxyType({}),
        "polearm:parametric_arc": MappingProxyType(
            {
                "az_start_deg": _v_finite,
                "az_end_deg": _v_finite,
                "elev_start_deg": _v_finite,
                "elev_end_deg": _v_finite,
                "body_lag_deg": _v_finite,
                "pelvis_share": _v_unit,
                "arc_radius": _v_pos,
                "arc_z": _v_finite,
            }
        ),
    }
)

_PRESET_SCHEMAS: Mapping[str, Mapping[str, _FieldValidator]] = MappingProxyType(
    {
        "polearm:hand_faithful": MappingProxyType(
            {
                "dir_smooth_sigma": _v_nonneg,
                "max_pitch_deg": _v_pos,
                "sep_smooth_sigma": _v_nonneg,
                "pole_smooth_sigma": _v_nonneg,
                "chest_fwd_smooth_sigma": _v_nonneg,
                "l_reach_ratio": _v_pos,
                "plane_z_blend": _v_unit,
            }
        ),
        "polearm:linear_thrust": MappingProxyType(
            {
                "thrust_pitch_deg": _v_finite,
                "sep_smooth_sigma": _v_nonneg,
                "pole_smooth_sigma": _v_nonneg,
                "chest_fwd_smooth_sigma": _v_nonneg,
                "l_reach_ratio": _v_pos,
                "plane_z_blend": _v_unit,
            }
        ),
        "polearm:torso_whip": MappingProxyType(
            {
                "hand_sep": _v_pos,
                "whip_gain": _v_nonneg,
                "whip_max_deg": _v_pos,
                "weapon_chest_angle_abs_deg": _v_pos,
                "weapon_elev_deg": _v_finite,
                "dir_smooth_sigma": _v_nonneg,
                "pole_smooth_sigma": _v_nonneg,
                "chest_fwd_smooth_sigma": _v_nonneg,
                "whip_pole_r": _v_vec3_nonzero,
                "whip_pole_l": _v_vec3_nonzero,
                "arc_radius": _v_pos,
                "plane_z_blend": _v_unit,
                "l_reach_ratio": _v_pos,
            }
        ),
        "polearm:body_radial_sweep": MappingProxyType(
            {
                "radial_sweep_z_weight": _v_nonneg,
                "dir_smooth_sigma": _v_nonneg,
                "sep_smooth_sigma": _v_nonneg,
                "pole_smooth_sigma": _v_nonneg,
                "chest_fwd_smooth_sigma": _v_nonneg,
                "l_reach_ratio": _v_pos,
            }
        ),
        "polearm:diagonal_guard": MappingProxyType(
            {
                "sep_scale": _v_pos,
                "dir_smooth_sigma": _v_nonneg,
                "sep_smooth_sigma": _v_nonneg,
                "pole_smooth_sigma": _v_nonneg,
                "chest_fwd_smooth_sigma": _v_nonneg,
                "fallback_dir": _v_vec3_nonzero,
                "guard_dist_m": _v_pos,
                "guard_x_offset_m": _v_finite,
                "l_reach_ratio": _v_pos,
            }
        ),
        "polearm:sagittal_cleave": MappingProxyType(
            {
                "dir_smooth_sigma": _v_nonneg,
                "sep_smooth_sigma": _v_nonneg,
                "pole_smooth_sigma": _v_nonneg,
                "chest_fwd_smooth_sigma": _v_nonneg,
                "l_reach_ratio": _v_pos,
            }
        ),
        "polearm:parametric_arc": MappingProxyType(
            {
                "az_start_deg": _v_finite,
                "az_end_deg": _v_finite,
                "elev_start_deg": _v_finite,
                "elev_end_deg": _v_finite,
                "body_lag_deg": _v_finite,
                "pelvis_share": _v_unit,
                "arc_radius": _v_pos,
                "hand_sep": _v_pos,
                "phase_start_u": _v_unit,
                "phase_span_u": _v_pos,
                "windup_amp": _v_nonneg,
                "windup_end_u": _v_pos,
                "max_body_yaw_deg": _v_pos,
                "whip_pole_r": _v_vec3_nonzero,
                "whip_pole_l": _v_vec3_nonzero,
                "plane_z_blend": _v_unit,
                "l_reach_ratio": _v_pos,
            }
        ),
    }
)

_PRESET_CACHE: dict[Path, Mapping[str, Mapping[str, Any]]] = {}


def load_polearm_strategy_presets(
    path: Path = POLEARM_WEAPON_STRATEGIES_PATH,
) -> Mapping[str, Mapping[str, Any]]:
    """Load, fail-closed validate, and freeze runtime defaults for all 7 polearm combat strategies."""
    resolved = Path(path).expanduser().resolve()
    cached = _PRESET_CACHE.get(resolved)
    if cached is not None:
        return cached
    if not resolved.is_file():
        raise FileNotFoundError(f"Polearm weapon strategy presets JSON not found: {resolved}")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Polearm strategy presets must be a JSON object in {resolved}")
    missing = [name for name in POLEARM_WEAPON_STRATEGY_NAMES if name not in raw]
    if missing:
        raise ValueError(f"Missing polearm strategy preset(s) in {resolved}: {missing}")
    unknown_top = sorted(set(raw.keys()) - set(POLEARM_WEAPON_STRATEGY_NAMES))
    if unknown_top:
        raise ValueError(f"Unknown polearm strategy preset(s) in {resolved}: {unknown_top}")
    parsed: dict[str, Mapping[str, Any]] = {}
    for name in POLEARM_WEAPON_STRATEGY_NAMES:
        entry = raw[name]
        if not isinstance(entry, Mapping):
            raise ValueError(f"Preset {name!r} in {resolved} must be a JSON object.")
        schema = _PRESET_SCHEMAS[name]
        missing_keys = sorted(set(schema.keys()) - set(entry.keys()))
        if missing_keys:
            raise ValueError(f"Preset {name!r} in {resolved} missing required key(s): {missing_keys}")
        unknown_keys = sorted(set(entry.keys()) - set(schema.keys()))
        if unknown_keys:
            raise ValueError(f"Preset {name!r} in {resolved} contains unknown key(s): {unknown_keys}")
        validated_entry = {
            k: validator(entry[k], f"{name}.{k}")
            for k, validator in schema.items()
        }
        parsed[name] = MappingProxyType(validated_entry)
    frozen = MappingProxyType(parsed)
    _PRESET_CACHE[resolved] = frozen
    return frozen


def validate_polearm_strategy_params(strategy_name: str, params: Any) -> dict[str, float]:
    """Fail-closed validation of `ActionRecipe.strategy_params` for a `polearm:*` weapon strategy."""
    if not isinstance(params, Mapping):
        raise ValueError(
            f"strategy_params for {strategy_name!r} must be a mapping, got {type(params).__name__}"
        )
    spec = _STRATEGY_PARAM_SPECS[strategy_name]
    unknown = sorted(set(params.keys()) - set(spec.keys()))
    if unknown:
        raise ValueError(
            f"Unknown strategy_params key(s) for {strategy_name!r}: {unknown}; "
            f"allowed: {sorted(spec.keys())}"
        )
    return {
        k: spec[k](v, f"{strategy_name}.strategy_params.{k}")
        for k, v in params.items()
    }


def _extract_strategy_params(strategy_name: str, cfg: Mapping[str, Any]) -> dict[str, float]:
    raw_params = cfg["strategy_params"] if "strategy_params" in cfg else {}
    return validate_polearm_strategy_params(strategy_name, raw_params)


def _cfg_float(cfg: Mapping[str, Any], key: str, default: float) -> float:
    val = cfg.get(key)
    return default if val is None else float(val)


def _build_smoothed_plan(
    *,
    dirs: np.ndarray,
    seps: np.ndarray,
    poles_r: np.ndarray,
    poles_l: np.ndarray,
    chest_fwds: np.ndarray,
    presets: Mapping[str, Any],
    anchor_mode: str,
    defaults: dict[str, Any],
    smooth_seps: bool = True,
) -> strat.WeaponTrajectoryPlan:
    return strat.WeaponTrajectoryPlan(
        dirs=dirs,
        seps=strat.gaussian_smooth_1d(seps, sigma=presets["sep_smooth_sigma"]) if smooth_seps else seps,
        poles_r=strat.gaussian_smooth_1d(poles_r, sigma=presets["pole_smooth_sigma"]),
        poles_l=strat.gaussian_smooth_1d(poles_l, sigma=presets["pole_smooth_sigma"]),
        chest_fwds=strat.gaussian_smooth_1d(chest_fwds, sigma=presets["chest_fwd_smooth_sigma"]),
        anchor_mode=anchor_mode,
        defaults=defaults,
    )


# ---------------------------------------------------------------------------
# 7 Extracted Polearm Combat WeaponTrajectoryStrategy Implementations
# ---------------------------------------------------------------------------


def _strategy_hand_faithful(
    kin: strat.BodyKinematicsInput,
    cfg: dict,
    weapon_spec: strat.WeaponSpec,
) -> strat.WeaponTrajectoryPlan:
    presets = load_polearm_strategy_presets()["polearm:hand_faithful"]
    _extract_strategy_params("polearm:hand_faithful", cfg)
    ch_fwds, raw_pr, raw_pl = strat.compute_chest_fwds_and_poles(kin)
    raw_dirs, raw_seps = strat.compute_raw_wrist_diff_and_seps(kin, cfg)
    sm_dirs = strat.stabilize_weapon_axis_planar(
        raw_dirs,
        max_pitch_deg=_cfg_float(cfg, "max_pitch_deg", presets["max_pitch_deg"]),
        smooth_sigma=_cfg_float(cfg, "dir_smooth_sigma", presets["dir_smooth_sigma"]),
    )
    return _build_smoothed_plan(
        dirs=sm_dirs,
        seps=raw_seps,
        poles_r=raw_pr,
        poles_l=raw_pl,
        chest_fwds=ch_fwds,
        presets=presets,
        anchor_mode="wrist_r",
        defaults={
            "l_reach_ratio": presets["l_reach_ratio"],
            "plane_z_blend": presets["plane_z_blend"],
        },
    )


def _strategy_linear_thrust(
    kin: strat.BodyKinematicsInput,
    cfg: dict,
    weapon_spec: strat.WeaponSpec,
) -> strat.WeaponTrajectoryPlan:
    presets = load_polearm_strategy_presets()["polearm:linear_thrust"]
    params = _extract_strategy_params("polearm:linear_thrust", cfg)
    T = kin.num_frames
    ch_fwds, raw_pr, raw_pl = strat.compute_chest_fwds_and_poles(kin)
    _, raw_seps = strat.compute_raw_wrist_diff_and_seps(kin, cfg)
    p_rad = math.radians(params.get("thrust_pitch_deg", presets["thrust_pitch_deg"]))
    sm_dirs = np.tile(np.array([0.0, -math.cos(p_rad), math.sin(p_rad)], dtype=np.float64), (T, 1))
    return _build_smoothed_plan(
        dirs=sm_dirs,
        seps=raw_seps,
        poles_r=raw_pr,
        poles_l=raw_pl,
        chest_fwds=ch_fwds,
        presets=presets,
        anchor_mode="wrist_r",
        defaults={
            "l_reach_ratio": presets["l_reach_ratio"],
            "plane_z_blend": presets["plane_z_blend"],
        },
    )


def _strategy_torso_whip(
    kin: strat.BodyKinematicsInput,
    cfg: dict,
    weapon_spec: strat.WeaponSpec,
) -> strat.WeaponTrajectoryPlan:
    presets = load_polearm_strategy_presets()["polearm:torso_whip"]
    params = _extract_strategy_params("polearm:torso_whip", cfg)
    T = kin.num_frames
    front_hand = str(cfg.get("front_hand") or cs.DEFAULT_FRONT_HAND).upper()
    ch_fwds, _, _ = strat.compute_chest_fwds_and_poles(kin)
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    raw_pr = np.zeros((T, 3), dtype=np.float64)
    raw_pl = np.zeros((T, 3), dtype=np.float64)

    hand_sep = _cfg_float(cfg, "hand_sep", presets["hand_sep"])
    whip_gain = params.get("whip_gain", presets["whip_gain"])
    whip_max = math.radians(params.get("whip_max_deg", presets["whip_max_deg"]))
    default_chest_ang = (
        presets["weapon_chest_angle_abs_deg"]
        if front_hand == "L"
        else -presets["weapon_chest_angle_abs_deg"]
    )
    base_ang = math.radians(params.get("weapon_chest_angle_deg", default_chest_ang))
    elev_rad = math.radians(params.get("weapon_elev_deg", presets["weapon_elev_deg"]))
    ce = math.cos(elev_rad)
    whip_pole_r = presets["whip_pole_r"]
    whip_pole_l = presets["whip_pole_l"]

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
        raw_pr[t] = strat.rotate_z_vec(az_ch, whip_pole_r)
        raw_pl[t] = strat.rotate_z_vec(az_ch, whip_pole_l)

    sm_dirs = strat.normalize_rows(
        strat.gaussian_smooth_1d(raw_dirs, sigma=_cfg_float(cfg, "dir_smooth_sigma", presets["dir_smooth_sigma"]))
    )
    plan_defaults: dict[str, Any] = {
        "arc_radius": params.get("arc_radius", presets["arc_radius"]),
        "plane_z_blend": presets["plane_z_blend"],
        "l_reach_ratio": presets["l_reach_ratio"],
    }
    if "arc_z" in params:
        plan_defaults["arc_z"] = params["arc_z"]
    return _build_smoothed_plan(
        dirs=sm_dirs,
        seps=np.full(T, hand_sep, dtype=np.float64),
        poles_r=raw_pr,
        poles_l=raw_pl,
        chest_fwds=ch_fwds,
        presets=presets,
        anchor_mode="chest_arc",
        defaults=plan_defaults,
        smooth_seps=False,
    )


def _strategy_body_radial_sweep(
    kin: strat.BodyKinematicsInput,
    cfg: dict,
    weapon_spec: strat.WeaponSpec,
) -> strat.WeaponTrajectoryPlan:
    presets = load_polearm_strategy_presets()["polearm:body_radial_sweep"]
    params = _extract_strategy_params("polearm:body_radial_sweep", cfg)
    T = kin.num_frames
    ch_fwds, raw_pr, raw_pl = strat.compute_chest_fwds_and_poles(kin)
    _, raw_seps = strat.compute_raw_wrist_diff_and_seps(kin, cfg)
    z_weight = params.get("radial_sweep_z_weight", presets["radial_sweep_z_weight"])
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        s_mid = 0.5 * (kin.S_r[t] + kin.S_l[t])
        h_mid = 0.5 * (kin.W_r[t] + kin.W_l[t])
        rad = np.array(
            [h_mid[0] - s_mid[0], h_mid[1] - s_mid[1], (h_mid[2] - s_mid[2]) * z_weight],
            dtype=np.float64,
        )
        nrm = float(np.linalg.norm(rad))
        raw_dirs[t] = (rad / nrm) if nrm > DIR_MIN_NORM_M else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    sm_dirs = strat.normalize_rows(
        strat.gaussian_smooth_1d(raw_dirs, sigma=_cfg_float(cfg, "dir_smooth_sigma", presets["dir_smooth_sigma"]))
    )
    return _build_smoothed_plan(
        dirs=sm_dirs,
        seps=raw_seps,
        poles_r=raw_pr,
        poles_l=raw_pl,
        chest_fwds=ch_fwds,
        presets=presets,
        anchor_mode="wrist_midpoint",
        defaults={"l_reach_ratio": presets["l_reach_ratio"]},
    )


def _strategy_diagonal_guard(
    kin: strat.BodyKinematicsInput,
    cfg: dict,
    weapon_spec: strat.WeaponSpec,
) -> strat.WeaponTrajectoryPlan:
    presets = load_polearm_strategy_presets()["polearm:diagonal_guard"]
    params = _extract_strategy_params("polearm:diagonal_guard", cfg)
    T = kin.num_frames
    front_hand = str(cfg.get("front_hand") or cs.DEFAULT_FRONT_HAND).upper()
    ws_pol = strat.DEFAULT_WEAPON_STRATEGY_POLICY
    min_sep = _cfg_float(cfg, "min_sep", ws_pol.min_sep)
    max_sep = _cfg_float(cfg, "max_sep", ws_pol.max_sep)
    sep_scale = params.get("sep_scale", presets["sep_scale"])
    ch_fwds, raw_pr, raw_pl = strat.compute_chest_fwds_and_poles(kin)
    raw_dirs = np.zeros((T, 3), dtype=np.float64)
    raw_seps = np.zeros(T, dtype=np.float64)
    fb_dir = np.array(presets["fallback_dir"], dtype=np.float64)

    wl_src = kin.j3_wrist_l if kin.j3_wrist_l is not None else kin.W_l
    wr_src = kin.j3_wrist_r if kin.j3_wrist_r is not None else kin.W_r
    for t in range(T):
        d = (wl_src[t] - wr_src[t]) if front_hand == "L" else (wr_src[t] - wl_src[t])
        d_len = float(np.linalg.norm(d))
        raw_dirs[t] = (d / d_len) if d_len > DIR_MIN_NORM_M else fb_dir
        raw_seps[t] = max(min_sep, min(max_sep, d_len * sep_scale))

    sm_dirs = strat.normalize_rows(
        strat.gaussian_smooth_1d(raw_dirs, sigma=_cfg_float(cfg, "dir_smooth_sigma", presets["dir_smooth_sigma"]))
    )
    plan_defaults: dict[str, Any] = {
        "guard_dist_m": params.get("guard_dist_m", presets["guard_dist_m"]),
        "guard_x_offset_m": params.get("guard_x_offset_m", presets["guard_x_offset_m"]),
        "l_reach_ratio": presets["l_reach_ratio"],
    }
    if "guard_z_m" in params:
        plan_defaults["guard_z_m"] = params["guard_z_m"]
    return _build_smoothed_plan(
        dirs=sm_dirs,
        seps=raw_seps,
        poles_r=raw_pr,
        poles_l=raw_pl,
        chest_fwds=ch_fwds,
        presets=presets,
        anchor_mode="chest_guard",
        defaults=plan_defaults,
    )


def _strategy_sagittal_cleave(
    kin: strat.BodyKinematicsInput,
    cfg: dict,
    weapon_spec: strat.WeaponSpec,
) -> strat.WeaponTrajectoryPlan:
    presets = load_polearm_strategy_presets()["polearm:sagittal_cleave"]
    _extract_strategy_params("polearm:sagittal_cleave", cfg)
    T = kin.num_frames
    ch_fwds, raw_pr, raw_pl = strat.compute_chest_fwds_and_poles(kin)
    raw_dirs, raw_seps = strat.compute_raw_wrist_diff_and_seps(kin, cfg)
    if kin.video_weapon_pitch_deg is not None:
        sm_dirs = np.zeros((T, 3), dtype=np.float64)
        for t in range(T):
            p_rad = math.radians(float(kin.video_weapon_pitch_deg[t]))
            sm_dirs[t] = [0.0, -math.cos(p_rad), math.sin(p_rad)]
    else:
        sm_dirs = strat.normalize_rows(
            strat.gaussian_smooth_1d(raw_dirs, sigma=_cfg_float(cfg, "dir_smooth_sigma", presets["dir_smooth_sigma"]))
        )
    return _build_smoothed_plan(
        dirs=sm_dirs,
        seps=raw_seps,
        poles_r=raw_pr,
        poles_l=raw_pl,
        chest_fwds=ch_fwds,
        presets=presets,
        anchor_mode="wrist_midpoint",
        defaults={"l_reach_ratio": presets["l_reach_ratio"]},
    )


def _strategy_parametric_arc(
    kin: strat.BodyKinematicsInput,
    cfg: dict,
    weapon_spec: strat.WeaponSpec,
) -> strat.WeaponTrajectoryPlan:
    presets = load_polearm_strategy_presets()["polearm:parametric_arc"]
    params = _extract_strategy_params("polearm:parametric_arc", cfg)
    T = kin.num_frames
    az0 = math.radians(params.get("az_start_deg", presets["az_start_deg"]))
    az1 = math.radians(params.get("az_end_deg", presets["az_end_deg"]))
    el0 = math.radians(params.get("elev_start_deg", presets["elev_start_deg"]))
    el1 = math.radians(params.get("elev_end_deg", presets["elev_end_deg"]))
    u_arr = np.linspace(0.0, 1.0, T, dtype=np.float64)
    s_phase = np.clip((u_arr - presets["phase_start_u"]) / presets["phase_span_u"], 0.0, 1.0)
    s_phase = s_phase * s_phase * (SMOOTHSTEP_COEFF - 2.0 * s_phase)
    s_phase = s_phase - presets["windup_amp"] * np.sin(
        np.clip(u_arr / presets["windup_end_u"], 0.0, 1.0) * math.pi
    )

    sm_dirs = np.zeros((T, 3), dtype=np.float64)
    body_yaws = np.zeros(T, dtype=np.float64)
    ch_fwds = np.zeros((T, 3), dtype=np.float64)
    poles_r = np.zeros((T, 3), dtype=np.float64)
    poles_l = np.zeros((T, 3), dtype=np.float64)
    body_lag_rad = math.radians(params.get("body_lag_deg", presets["body_lag_deg"]))
    max_body_yaw_rad = math.radians(presets["max_body_yaw_deg"])
    whip_pole_r = presets["whip_pole_r"]
    whip_pole_l = presets["whip_pole_l"]

    for t in range(T):
        az_t = az0 + (az1 - az0) * float(s_phase[t])
        el_t = el0 + (el1 - el0) * float(s_phase[t])
        ce = math.cos(el_t)
        sm_dirs[t] = [ce * math.sin(az_t), -ce * math.cos(az_t), math.sin(el_t)]
        by = max(-max_body_yaw_rad, min(max_body_yaw_rad, az_t - body_lag_rad))
        body_yaws[t] = by
        ch_fwds[t] = strat.rotate_z_vec(by, (0.0, -1.0, 0.0))
        poles_r[t] = strat.rotate_z_vec(by, whip_pole_r)
        poles_l[t] = strat.rotate_z_vec(by, whip_pole_l)

    plan_defaults: dict[str, Any] = {
        "arc_radius": params.get("arc_radius", presets["arc_radius"]),
        "pelvis_share": params.get("pelvis_share", presets["pelvis_share"]),
        "plane_z_blend": presets["plane_z_blend"],
        "l_reach_ratio": presets["l_reach_ratio"],
    }
    if "arc_z" in params:
        plan_defaults["arc_z"] = params["arc_z"]
    hand_sep = _cfg_float(cfg, "hand_sep", presets["hand_sep"])
    return strat.WeaponTrajectoryPlan(
        dirs=sm_dirs,
        seps=np.full(T, hand_sep, dtype=np.float64),
        poles_r=poles_r,
        poles_l=poles_l,
        chest_fwds=ch_fwds,
        anchor_mode="chest_arc",
        body_yaws_rad=body_yaws,
        defaults=plan_defaults,
    )


# ---------------------------------------------------------------------------
# Overhead Polearm Cleave Alignment Modifier (`pre_arm` + `pre_weapon_solve`)
# ---------------------------------------------------------------------------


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
    """Register all 7 polearm combat strategies, posture modifier, and non-clobbering QualityGateContract entries."""
    load_polearm_strategy_presets()
    strategy_map: tuple[tuple[str, strat.WeaponStrategyFn], ...] = (
        ("polearm:hand_faithful", _strategy_hand_faithful),
        ("polearm:linear_thrust", _strategy_linear_thrust),
        ("polearm:torso_whip", _strategy_torso_whip),
        ("polearm:body_radial_sweep", _strategy_body_radial_sweep),
        ("polearm:diagonal_guard", _strategy_diagonal_guard),
        ("polearm:sagittal_cleave", _strategy_sagittal_cleave),
        ("polearm:parametric_arc", _strategy_parametric_arc),
    )
    for name, fn in strategy_map:
        registry.register_weapon_strategy(
            name,
            fn,
            params_validator=lambda p, _n=name: validate_polearm_strategy_params(_n, p),
        )
    registry.register_posture_modifier("polearm:overhead_torso_align", overhead_torso_align_modifier)
    existing = set(registry.list_quality_gate_contracts())
    for cname, contract in strat.load_quality_gate_contracts_json(COMBAT_QUALITY_GATES_PACK_PATH).items():
        if cname not in existing:
            registry.register_quality_gate_contract(cname, contract)
