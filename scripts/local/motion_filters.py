#!/usr/bin/env python3
"""BYOMocap — Pure-Python Zero-Phase Temporal Denoise Filters (SO(3) & Positions).

Zero `bpy` / `mathutils` dependencies so every denoise policy runs identically in
headless Blender 5.2 LTS+ and pure-Python CI tests.

Architecture:
  - Parameterized in physical time constants (`DenoiseConfig.tau_still_s`,
    `tau_fast_s`, `v_ref_mps`, configured in JSON `ActionRecipe` via
    `denoise_mode`, `denoise_tau_still_s`, `denoise_tau_fast_s`, `denoise_v_ref_mps`)
    and scaled by clip `fps` for FPS-invariance across 24 fps (`flowhmr_wilor`)
    and 30 fps (`gem_soma`) clips.
  - Zero-phase symmetric Gaussian accumulation (`O(T * J * C)` memory) preserves
    strike peak timing with zero phase lag while suppressing stationary hold jitter.
  - Built-in strategies (`fixed`, `adaptive`) plug into `StrategyRegistry`
    alongside custom downstream `--plugin` denoise strategies.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import sys
from typing import Any, Callable

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import contract_schemas as cs
import motion_contract as mc

DEFAULT_DENOISE_MODE = cs.DEFAULT_DENOISE_MODE
DEFAULT_SMOOTH_SIGMA = mc.DEFAULT_SMOOTH_SIGMA  # Default fixed-sigma Gaussian width (frames)
DEFAULT_TAU_STILL_S = cs.DEFAULT_DENOISE_TAU_STILL_S
DEFAULT_TAU_FAST_S = cs.DEFAULT_DENOISE_TAU_FAST_S
DEFAULT_V_REF_MPS = cs.DEFAULT_DENOISE_V_REF_MPS
DEFAULT_VEL_SMOOTH_S = cs.DEFAULT_DENOISE_VEL_SMOOTH_S
MAX_TAU_S = cs.MAX_SMOOTH_TAU_S
_ROT_LEVER_ARM_M = 0.4

MIN_SMOOTH_SIGMA = mc.MIN_SMOOTH_SIGMA  # Below this sigma, fixed Gaussian smoothing is a no-op
MIN_SMOOTH_FRAMES = mc.MIN_SMOOTH_FRAMES  # Minimum clip length required for fixed Gaussian smoothing
GAUSSIAN_RADIUS_SIGMAS = mc.GAUSSIAN_RADIUS_SIGMAS  # Gaussian kernel truncation radius in sigma units
TAU_ORDER_TOL = cs.DENOISE_TAU_ORDER_TOL  # Floating-point tolerance when comparing tau_fast_s <= tau_still_s
QUAT_NORM_EPS = 1e-8  # Antipodal cancellation fallback threshold for smoothed quaternions
DENOM_EPS = 1e-12  # Numerical floor for division denominators
ACTIVE_SIGMA_EPS = 1e-4  # Minimum per-frame adaptive sigma considered active
SO3_VALIDATION_TOL = mc.SO3_ORTH_TOL  # Maximum allowed SO(3) / unit-quaternion consistency error


@dataclass(frozen=True)
class DenoiseConfig:
    """Declarative temporal denoise configuration parsed from an `ActionRecipe`."""

    mode: str = DEFAULT_DENOISE_MODE
    smooth_sigma: float = DEFAULT_SMOOTH_SIGMA
    tau_still_s: float = DEFAULT_TAU_STILL_S
    tau_fast_s: float = DEFAULT_TAU_FAST_S
    v_ref_mps: float = DEFAULT_V_REF_MPS
    vel_smooth_s: float = DEFAULT_VEL_SMOOTH_S

    @classmethod
    def from_recipe(cls, cfg: dict[str, Any] | None) -> DenoiseConfig:
        raw = cfg or {}
        mode = str(raw.get("denoise_mode", DEFAULT_DENOISE_MODE)).strip() or DEFAULT_DENOISE_MODE
        smooth_sigma = _parse_nonneg_float(raw.get("smooth_sigma", DEFAULT_SMOOTH_SIGMA), "smooth_sigma")
        tau_still_s = _parse_nonneg_float(raw.get("denoise_tau_still_s", DEFAULT_TAU_STILL_S), "denoise_tau_still_s")
        tau_fast_s = _parse_nonneg_float(raw.get("denoise_tau_fast_s", DEFAULT_TAU_FAST_S), "denoise_tau_fast_s")
        v_ref_mps = _parse_pos_float(raw.get("denoise_v_ref_mps", DEFAULT_V_REF_MPS), "denoise_v_ref_mps")
        if tau_still_s > MAX_TAU_S:
            raise ValueError(f"denoise_tau_still_s ({tau_still_s}) must be <= {MAX_TAU_S} s.")
        if tau_fast_s > tau_still_s + TAU_ORDER_TOL:
            raise ValueError(
                f"denoise_tau_fast_s ({tau_fast_s}) must be <= denoise_tau_still_s ({tau_still_s})."
            )
        return cls(
            mode=mode,
            smooth_sigma=smooth_sigma,
            tau_still_s=tau_still_s,
            tau_fast_s=tau_fast_s,
            v_ref_mps=v_ref_mps,
            vel_smooth_s=DEFAULT_VEL_SMOOTH_S,
        )


@dataclass
class DenoisedMotion:
    """Temporally filtered source-rate canonical motion streams."""

    joint_pos_world: np.ndarray  # (T, J, 3)
    joint_rot_world: np.ndarray  # (T, J, 3, 3) proper SO(3)
    root_transl: np.ndarray  # (T, 3)
    # Optional hemisphere-continuous unit quaternions `(T, J, 4)` (w, x, y, z) to avoid
    # redundant mat3->quat->mat3 conversion when resampling onto timing-knot grids.
    joint_quat_world: np.ndarray | None = None


DenoiseStrategyFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, float, dict[str, Any]],
    DenoisedMotion,
]


def _parse_nonneg_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite number >= 0, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{key} must be a finite number >= 0, got {value!r}")
    return out


def _parse_pos_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite positive number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{key} must be a finite positive number, got {value!r}")
    return out


def _normalize_quats_with_fallback(q_sm: np.ndarray, q_fallback: np.ndarray) -> np.ndarray:
    """Normalize smoothed quaternions, falling back to `q_fallback` on antipodal cancellation."""
    norms = np.linalg.norm(q_sm, axis=-1, keepdims=True)
    return np.where(norms > QUAT_NORM_EPS, q_sm / np.maximum(norms, DENOM_EPS), q_fallback)


def fixed_gaussian_smooth_1d(arr: np.ndarray, sigma: float = DEFAULT_SMOOTH_SIGMA) -> np.ndarray:
    """Zero-phase fixed-sigma 1D Gaussian smoothing along axis 0 (edge-padded)."""
    arr_f = np.asarray(arr, dtype=np.float64)
    if sigma <= MIN_SMOOTH_SIGMA or len(arr_f) < MIN_SMOOTH_FRAMES:
        return arr_f.copy()
    rad = max(2, int(math.ceil(GAUSSIAN_RADIUS_SIGMAS * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(arr_f, [(rad, rad)] + [(0, 0)] * (arr_f.ndim - 1), mode="edge")
    out = np.zeros_like(arr_f, dtype=np.float64)
    for i, w in enumerate(k):
        out += w * padded[i : i + len(arr_f)]
    return out


def compute_speed_envelope(
    pos: np.ndarray,
    fps: float,
    *,
    vel_smooth_s: float = DEFAULT_VEL_SMOOTH_S,
    acc_tau_s: float = DEFAULT_TAU_STILL_S,
) -> np.ndarray:
    """Compute a zero-phase speed envelope (m/s) that stays responsive across reversal apexes.

    Combines smoothed velocity magnitude `|v_sm|` with `acc_tau_s * |dv_sm/dt|` in quadrature
    so stationary jitter cancels out while sharp direction reversals (where `v` crosses zero
    at peak extension or airborne apex) keep a low smoothing sigma without peak blunting.
    Supports `(T, 3)` (returns `(T,)`) or `(T, J, 3)` (returns `(T, J)`).
    """
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be finite and positive, got {fps!r}")
    pos_f = np.asarray(pos, dtype=np.float64)
    if pos_f.ndim < 2 or pos_f.shape[-1] != 3:
        raise ValueError(f"Expected position array with last dim 3, got shape {pos_f.shape}.")
    if pos_f.shape[0] <= 1:
        return np.zeros(pos_f.shape[:-1], dtype=np.float64)
    dt = 1.0 / float(fps)
    vel = np.gradient(pos_f, dt, axis=0)
    sigma_v = max(0.0, float(vel_smooth_s) * float(fps))
    vel_sm = (
        fixed_gaussian_smooth_1d(vel, sigma=sigma_v)
        if (sigma_v > MIN_SMOOTH_SIGMA and vel.shape[0] >= MIN_SMOOTH_FRAMES)
        else vel
    )
    speed = np.linalg.norm(vel_sm, axis=-1)
    if acc_tau_s > 0.0 and vel_sm.shape[0] >= 3:
        acc_sm = np.gradient(vel_sm, dt, axis=0)
        acc_mag = np.linalg.norm(acc_sm, axis=-1)
        speed = np.hypot(speed, float(acc_tau_s) * acc_mag)
    return np.maximum(speed, 0.0)


def compute_angular_speed_envelope(
    q_cont: np.ndarray,
    fps: float,
    *,
    vel_smooth_s: float = DEFAULT_VEL_SMOOTH_S,
) -> np.ndarray:
    """Compute lightly smoothed angular speed magnitude in rad/s from continuous unit quats `(T, J, 4)`."""
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be finite and positive, got {fps!r}")
    q = np.asarray(q_cont, dtype=np.float64)
    if q.ndim != 3 or q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion array shape (T, J, 4), got {q.shape}.")
    T, J, _ = q.shape
    if T <= 1:
        return np.zeros((T, J), dtype=np.float64)
    dots = np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=-1)), 0.0, 1.0)  # (T-1, J)
    step_ang = 2.0 * np.arccos(dots) * float(fps)  # rad/s
    omega = np.empty((T, J), dtype=np.float64)
    omega[0] = step_ang[0]
    omega[-1] = step_ang[-1]
    if T > 2:
        omega[1:-1] = 0.5 * (step_ang[:-1] + step_ang[1:])
    sigma_v = max(0.0, float(vel_smooth_s) * float(fps))
    if sigma_v > MIN_SMOOTH_SIGMA and T >= MIN_SMOOTH_FRAMES:
        omega = fixed_gaussian_smooth_1d(omega, sigma=sigma_v)
    return np.maximum(omega, 0.0)


def compute_adaptive_sigma_frames(
    speed_mps: np.ndarray,
    fps: float,
    *,
    tau_still_s: float = DEFAULT_TAU_STILL_S,
    tau_fast_s: float = DEFAULT_TAU_FAST_S,
    v_ref_mps: float = DEFAULT_V_REF_MPS,
) -> np.ndarray:
    """Map physical speed (m/s) to FPS-invariant per-frame Gaussian sigma (in frames)."""
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be finite and positive, got {fps!r}")
    tau_still = _parse_nonneg_float(tau_still_s, "tau_still_s")
    tau_fast = _parse_nonneg_float(tau_fast_s, "tau_fast_s")
    v_ref = _parse_pos_float(v_ref_mps, "v_ref_mps")
    if tau_fast > tau_still + TAU_ORDER_TOL:
        raise ValueError(f"tau_fast_s ({tau_fast}) must be <= tau_still_s ({tau_still}).")
    spd = np.asarray(speed_mps, dtype=np.float64)
    if not np.all(np.isfinite(spd)):
        raise ValueError("speed_mps contains non-finite values.")
    spd = np.maximum(spd, 0.0)
    alpha = 1.0 / (1.0 + (spd / v_ref) ** 2)
    tau_s = tau_fast + (tau_still - tau_fast) * alpha
    return np.maximum(tau_s * float(fps), 0.0)


def adaptive_gaussian_smooth_1d(
    arr: np.ndarray,
    sigma_frames: np.ndarray,
) -> np.ndarray:
    """Zero-phase spatially-varying Gaussian filter along axis 0 (`O(T * J * C)` memory).

    Args:
        arr: Array of shape `(T, ...)` (e.g. `(T, 3)`, `(T, J, 3)`, `(T, J, 4)`).
        sigma_frames: Non-negative finite per-frame (and optionally per-joint) sigma in frames,
            shape `(T,)` or `(T, J)` matching `arr.shape[:sigma_frames.ndim]`.
    """
    arr_f = np.asarray(arr, dtype=np.float64)
    sig = np.asarray(sigma_frames, dtype=np.float64)
    T = arr_f.shape[0]
    if sig.shape != arr_f.shape[: sig.ndim]:
        raise ValueError(
            f"sigma_frames shape {sig.shape} does not match leading dimensions of arr {arr_f.shape}."
        )
    if T == 0:
        return arr_f.copy()
    if not np.all(np.isfinite(sig)):
        raise ValueError("sigma_frames contains non-finite values.")
    if float(np.min(sig)) < 0.0:
        raise ValueError("sigma_frames must be non-negative.")
    if T < 3:
        return arr_f.copy()
    max_sig = float(np.max(sig))
    if max_sig <= ACTIVE_SIGMA_EPS:
        return arr_f.copy()

    rad = max(2, int(math.ceil(GAUSSIAN_RADIUS_SIGMAS * max_sig)))
    padded = np.pad(arr_f, [(rad, rad)] + [(0, 0)] * (arr_f.ndim - 1), mode="edge")

    active = sig > ACTIVE_SIGMA_EPS
    safe_sig = np.where(active, sig, 1.0)
    inv_2sig2 = -0.5 / (safe_sig * safe_sig)
    extra_dims = arr_f.ndim - sig.ndim
    w_shape = sig.shape + (1,) * extra_dims

    num = np.zeros_like(arr_f, dtype=np.float64)
    den = np.zeros(w_shape, dtype=np.float64)
    for k_idx, d in enumerate(range(-rad, rad + 1)):
        if d == 0:
            w = np.ones(sig.shape, dtype=np.float64)
        else:
            w = np.where(active, np.exp((d * d) * inv_2sig2), 0.0)
        w_exp = w.reshape(w_shape)
        num += w_exp * padded[k_idx : k_idx + T]
        den += w_exp
    return num / np.maximum(den, DENOM_EPS)


def smooth_rotations_so3(
    rot_mats: np.ndarray,
    *,
    sigma: float = DEFAULT_SMOOTH_SIGMA,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-sigma zero-phase SO(3) smoothing returning `(rot_mats_sm, quats_sm)`."""
    q_cont = mc.enforce_quat_continuity(mc.mat3_to_quat_wxyz(rot_mats))
    if sigma > MIN_SMOOTH_SIGMA and len(q_cont) >= MIN_SMOOTH_FRAMES:
        q_sm = _normalize_quats_with_fallback(fixed_gaussian_smooth_1d(q_cont, sigma=sigma), q_cont)
    else:
        q_sm = q_cont
    return mc.quat_wxyz_to_mat3(q_sm), q_sm


def adaptive_gaussian_smooth_so3(
    rot_mats: np.ndarray,
    sigma_frames: np.ndarray,
    *,
    q_cont: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Speed-adaptive zero-phase SO(3) smoothing returning `(rot_mats_sm, quats_sm)`."""
    q = mc.enforce_quat_continuity(mc.mat3_to_quat_wxyz(rot_mats)) if q_cont is None else q_cont
    q_sm = _normalize_quats_with_fallback(adaptive_gaussian_smooth_1d(q, sigma_frames), q)
    return mc.quat_wxyz_to_mat3(q_sm), q_sm


def _adaptive_smooth_xyz(
    pos: np.ndarray,
    fps: float,
    dcfg: DenoiseConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute speed envelope and apply adaptive zero-phase Gaussian smoothing to XYZ positions."""
    speed = compute_speed_envelope(
        pos,
        fps,
        vel_smooth_s=dcfg.vel_smooth_s,
        acc_tau_s=dcfg.tau_still_s,
    )
    sigma = compute_adaptive_sigma_frames(
        speed,
        fps,
        tau_still_s=dcfg.tau_still_s,
        tau_fast_s=dcfg.tau_fast_s,
        v_ref_mps=dcfg.v_ref_mps,
    )
    return adaptive_gaussian_smooth_1d(pos, sigma), speed


def denoise_motion_fixed(
    joint_pos_world: np.ndarray,
    joint_rot_world: np.ndarray,
    root_transl: np.ndarray,
    fps: float,
    cfg: dict[str, Any] | None = None,
) -> DenoisedMotion:
    """Built-in `fixed` denoise strategy — preserves bit-for-bit legacy `smooth_sigma` behavior."""
    del fps  # legacy fixed mode is frame-indexed via smooth_sigma
    dcfg = DenoiseConfig.from_recipe(cfg)
    sigma = dcfg.smooth_sigma
    tr_sm = fixed_gaussian_smooth_1d(root_transl, sigma=sigma)
    pos_sm = fixed_gaussian_smooth_1d(joint_pos_world, sigma=sigma)
    rot_sm, q_sm = smooth_rotations_so3(joint_rot_world, sigma=sigma)
    return DenoisedMotion(
        joint_pos_world=pos_sm,
        joint_rot_world=rot_sm,
        root_transl=tr_sm,
        joint_quat_world=q_sm,
    )


def denoise_motion_adaptive(
    joint_pos_world: np.ndarray,
    joint_rot_world: np.ndarray,
    root_transl: np.ndarray,
    fps: float,
    cfg: dict[str, Any] | None = None,
) -> DenoisedMotion:
    """Built-in `adaptive` denoise strategy — FPS-invariant speed-adaptive zero-phase filter."""
    dcfg = DenoiseConfig.from_recipe(cfg)
    pos_sm, pos_speed = _adaptive_smooth_xyz(joint_pos_world, fps, dcfg)
    tr_sm, _ = _adaptive_smooth_xyz(root_transl, fps, dcfg)

    # Combine linear speed and lever-arm-scaled angular speed so rotating joints
    # (e.g. shoulder/hips during fast strikes) preserve rotational snap too.
    q_cont = mc.enforce_quat_continuity(mc.mat3_to_quat_wxyz(joint_rot_world))
    ang_speed = compute_angular_speed_envelope(q_cont, fps, vel_smooth_s=dcfg.vel_smooth_s)
    rot_eff_speed = np.maximum(pos_speed, ang_speed * _ROT_LEVER_ARM_M)
    rot_sigma = compute_adaptive_sigma_frames(
        rot_eff_speed,
        fps,
        tau_still_s=dcfg.tau_still_s,
        tau_fast_s=dcfg.tau_fast_s,
        v_ref_mps=dcfg.v_ref_mps,
    )
    rot_sm, q_sm = adaptive_gaussian_smooth_so3(joint_rot_world, rot_sigma, q_cont=q_cont)

    return DenoisedMotion(
        joint_pos_world=pos_sm,
        joint_rot_world=rot_sm,
        root_transl=tr_sm,
        joint_quat_world=q_sm,
    )


def validate_denoised_motion(
    res: Any,
    *,
    expected_pos_shape: tuple[int, ...],
    expected_rot_shape: tuple[int, ...],
    expected_transl_shape: tuple[int, ...],
    strategy_name: str,
) -> DenoisedMotion:
    """Validate and coerce output returned by a built-in or `--plugin` denoise strategy."""
    if not isinstance(res, DenoisedMotion):
        raise TypeError(
            f"denoise_strategy {strategy_name!r} must return DenoisedMotion, got {type(res).__name__}."
        )
    if len(expected_pos_shape) != 3 or expected_pos_shape[0] < 1:
        raise ValueError(
            f"denoise_strategy {strategy_name!r} requires at least 1 frame, expected_pos_shape={expected_pos_shape}."
        )
    pos = np.asarray(res.joint_pos_world, dtype=np.float64)
    rot = np.asarray(res.joint_rot_world, dtype=np.float64)
    tr = np.asarray(res.root_transl, dtype=np.float64)
    if pos.shape != expected_pos_shape:
        raise ValueError(
            f"denoise_strategy {strategy_name!r} returned joint_pos_world shape {pos.shape}, expected {expected_pos_shape}."
        )
    if rot.shape != expected_rot_shape:
        raise ValueError(
            f"denoise_strategy {strategy_name!r} returned joint_rot_world shape {rot.shape}, expected {expected_rot_shape}."
        )
    if tr.shape != expected_transl_shape:
        raise ValueError(
            f"denoise_strategy {strategy_name!r} returned root_transl shape {tr.shape}, expected {expected_transl_shape}."
        )
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(rot)) and np.all(np.isfinite(tr))):
        raise ValueError(f"denoise_strategy {strategy_name!r} returned NaN/Inf values.")
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), rot.shape)
    orth_err = float(np.max(np.abs(np.matmul(np.swapaxes(rot, -1, -2), rot) - eye)))
    if orth_err > SO3_VALIDATION_TOL or float(np.min(np.linalg.det(rot))) < 0.5:
        raise ValueError(
            f"denoise_strategy {strategy_name!r} returned non-SO(3) joint_rot_world (orth_err={orth_err:.4f})."
        )

    q_norm: np.ndarray | None = None
    if res.joint_quat_world is not None:
        q_arr = np.asarray(res.joint_quat_world, dtype=np.float64)
        exp_q = expected_rot_shape[:-2] + (4,)
        if q_arr.shape != exp_q:
            raise ValueError(
                f"denoise_strategy {strategy_name!r} returned joint_quat_world shape {q_arr.shape}, expected {exp_q}."
            )
        if not np.all(np.isfinite(q_arr)):
            raise ValueError(
                f"denoise_strategy {strategy_name!r} returned NaN/Inf values in joint_quat_world."
            )
        q_norms = np.linalg.norm(q_arr, axis=-1)
        norm_err = float(np.max(np.abs(q_norms - 1.0)))
        if norm_err > SO3_VALIDATION_TOL:
            raise ValueError(
                f"denoise_strategy {strategy_name!r} returned non-unit joint_quat_world (max |norm-1|={norm_err:.4f})."
            )
        q_norm = mc.enforce_quat_continuity(q_arr / q_norms[..., None])
        rot_from_q = mc.quat_wxyz_to_mat3(q_norm)
        cons_err = float(np.max(np.abs(rot_from_q - rot)))
        if cons_err > SO3_VALIDATION_TOL:
            raise ValueError(
                f"denoise_strategy {strategy_name!r} returned joint_quat_world inconsistent with joint_rot_world "
                f"(max |R_q - R|={cons_err:.4f})."
            )

    return DenoisedMotion(
        joint_pos_world=pos,
        joint_rot_world=rot,
        root_transl=tr,
        joint_quat_world=q_norm,
    )
