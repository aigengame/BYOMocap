#!/usr/bin/env python3
"""BYOMocap — Pure-Python Zero-Phase Temporal Denoise Filters (SO(3) & Positions).

Zero `bpy` / `mathutils` dependencies so every denoise policy runs identically in
headless Blender 5.2 LTS+ and pure-Python CI tests.

Architecture:
  - Parameterized in physical time constants (`tau_still_s`, `tau_fast_s`,
    `v_ref_mps`, `vel_smooth_s`) so temporal filtering is FPS-invariant across
    24 fps (`flowhmr_wilor`) and 30 fps (`gem_soma`) canonical motion clips.
  - Zero-phase symmetric banded Gaussian kernels preserve strike peak timing
    with zero phase lag while suppressing stationary hold jitter.
  - Built-in strategies (`fixed`, `adaptive`) plug into `StrategyRegistry`
    alongside custom downstream `--plugin` denoise filters.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np

import motion_contract as mc

DEFAULT_DENOISE_MODE = "fixed"
DEFAULT_TAU_STILL_S = 0.08
DEFAULT_TAU_FAST_S = 0.015
DEFAULT_V_REF_MPS = 1.2
DEFAULT_VEL_SMOOTH_S = 0.05
_ROT_LEVER_ARM_M = 0.4


@dataclass(frozen=True)
class DenoiseConfig:
    """Declarative temporal denoise configuration parsed from an `ActionRecipe`."""

    mode: str = DEFAULT_DENOISE_MODE
    smooth_sigma: float = 1.2
    tau_still_s: float = DEFAULT_TAU_STILL_S
    tau_fast_s: float = DEFAULT_TAU_FAST_S
    v_ref_mps: float = DEFAULT_V_REF_MPS
    vel_smooth_s: float = DEFAULT_VEL_SMOOTH_S

    @classmethod
    def from_recipe(cls, cfg: dict[str, Any] | None) -> DenoiseConfig:
        raw = cfg or {}
        mode = str(raw.get("denoise_mode", DEFAULT_DENOISE_MODE)).strip() or DEFAULT_DENOISE_MODE
        smooth_sigma = _parse_nonneg_float(raw.get("smooth_sigma", 1.2), "smooth_sigma")
        tau_still_s = _parse_nonneg_float(raw.get("denoise_tau_still_s", DEFAULT_TAU_STILL_S), "denoise_tau_still_s")
        tau_fast_s = _parse_nonneg_float(raw.get("denoise_tau_fast_s", DEFAULT_TAU_FAST_S), "denoise_tau_fast_s")
        v_ref_mps = _parse_pos_float(raw.get("denoise_v_ref_mps", DEFAULT_V_REF_MPS), "denoise_v_ref_mps")
        vel_smooth_s = _parse_nonneg_float(
            raw.get("denoise_vel_smooth_s", DEFAULT_VEL_SMOOTH_S),
            "denoise_vel_smooth_s",
        )
        if tau_fast_s > tau_still_s + 1e-12:
            raise ValueError(
                f"denoise_tau_fast_s ({tau_fast_s}) must be <= denoise_tau_still_s ({tau_still_s})."
            )
        return cls(
            mode=mode,
            smooth_sigma=smooth_sigma,
            tau_still_s=tau_still_s,
            tau_fast_s=tau_fast_s,
            v_ref_mps=v_ref_mps,
            vel_smooth_s=vel_smooth_s,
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


def fixed_gaussian_smooth_1d(arr: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    """Zero-phase fixed-sigma 1D Gaussian smoothing along axis 0 (edge-padded)."""
    arr_f = np.asarray(arr, dtype=np.float64)
    if sigma <= 0.05 or len(arr_f) < 5:
        return arr_f.copy()
    rad = max(2, int(math.ceil(3.0 * sigma)))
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
    vel_sm = fixed_gaussian_smooth_1d(vel, sigma=sigma_v) if (sigma_v > 0.05 and vel.shape[0] >= 5) else vel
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
    if sigma_v > 0.05 and T >= 5:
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
    if v_ref_mps <= 0.0 or not math.isfinite(v_ref_mps):
        raise ValueError(f"v_ref_mps must be finite and positive, got {v_ref_mps!r}")
    if tau_fast_s > tau_still_s + 1e-12:
        raise ValueError(f"tau_fast_s ({tau_fast_s}) must be <= tau_still_s ({tau_still_s}).")
    spd = np.maximum(np.asarray(speed_mps, dtype=np.float64), 0.0)
    alpha = 1.0 / (1.0 + (spd / float(v_ref_mps)) ** 2)
    tau_s = float(tau_fast_s) + (float(tau_still_s) - float(tau_fast_s)) * alpha
    return np.maximum(tau_s * float(fps), 0.0)


def adaptive_gaussian_smooth_1d(
    arr: np.ndarray,
    sigma_frames: np.ndarray,
) -> np.ndarray:
    """Zero-phase spatially-varying Gaussian filter along axis 0 with edge padding.

    Args:
        arr: Array of shape `(T, ...)` (e.g. `(T, 3)`, `(T, J, 3)`, `(T, J, 4)`).
        sigma_frames: Per-frame (and optionally per-joint) sigma in frames,
            shape `(T,)` or `(T, J)` matching `arr.shape[:sigma_frames.ndim]`.
    """
    arr_f = np.asarray(arr, dtype=np.float64)
    sig = np.asarray(sigma_frames, dtype=np.float64)
    T = arr_f.shape[0]
    if sig.shape != arr_f.shape[: sig.ndim]:
        raise ValueError(
            f"sigma_frames shape {sig.shape} does not match leading dimensions of arr {arr_f.shape}."
        )
    if T < 3:
        return arr_f.copy()
    max_sig = float(np.max(sig))
    if not math.isfinite(max_sig):
        raise ValueError("sigma_frames contains non-finite values.")
    if max_sig <= 1e-4:
        return arr_f.copy()

    rad = max(2, int(math.ceil(3.0 * max_sig)))
    K = 2 * rad + 1
    offsets = np.arange(-rad, rad + 1, dtype=np.float64)  # (K,)

    padded = np.pad(arr_f, [(rad, rad)] + [(0, 0)] * (arr_f.ndim - 1), mode="edge")
    gather_idx = np.arange(T)[:, None] + np.arange(K)[None, :]  # (T, K)
    win = padded[gather_idx]  # (T, K, ...)

    # Align sigma & offsets to broadcast over `(T, K, *trailing_sig_dims)`
    # Insert K axis at position 1: sig_exp has shape `(T, 1, *sig.shape[1:])`
    sig_exp = np.expand_dims(sig, axis=1)
    off_shape = (1, K) + (1,) * (sig.ndim - 1)
    off_exp = offsets.reshape(off_shape)

    active = sig_exp > 1e-4
    safe_sig = np.where(active, sig_exp, 1.0)
    weights = np.exp(-0.5 * (off_exp / safe_sig) ** 2)
    delta = (offsets == 0.0).astype(np.float64).reshape(off_shape)
    weights = np.where(active, weights, delta)
    weights /= np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-12)

    # Expand remaining feature dimensions (e.g. XYZ or WXYZ)
    extra_dims = arr_f.ndim - sig.ndim
    if extra_dims > 0:
        weights = weights.reshape(weights.shape + (1,) * extra_dims)
    return np.sum(weights * win, axis=1)


def _smooth_quats_fixed(q_cont: np.ndarray, sigma: float) -> np.ndarray:
    """Match legacy `motion_contract.smooth_and_resample_rotations` quaternion smoothing bit-for-bit."""
    q = np.asarray(q_cont, dtype=np.float64)
    if sigma > 0.05 and len(q) >= 5:
        rad = max(2, int(math.ceil(3.0 * sigma)))
        x = np.arange(-rad, rad + 1, dtype=np.float64)
        k = np.exp(-0.5 * (x / sigma) ** 2)
        k /= k.sum()
        padded = np.pad(q, [(rad, rad), (0, 0), (0, 0)], mode="edge")
        sm = np.zeros_like(q, dtype=np.float64)
        for i, w in enumerate(k):
            sm += w * padded[i : i + len(q)]
        q = sm / np.maximum(np.linalg.norm(sm, axis=-1, keepdims=True), 1e-12)
    return q


def smooth_rotations_so3(
    rot_mats: np.ndarray,
    *,
    sigma: float = 1.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-sigma zero-phase SO(3) smoothing returning `(rot_mats_sm, quats_sm)`."""
    q_cont = mc._enforce_quat_continuity(mc.mat3_to_quat_wxyz(rot_mats))
    q_sm = _smooth_quats_fixed(q_cont, sigma=sigma)
    return mc.quat_wxyz_to_mat3(q_sm), q_sm


def adaptive_gaussian_smooth_so3(
    rot_mats: np.ndarray,
    sigma_frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Speed-adaptive zero-phase SO(3) smoothing returning `(rot_mats_sm, quats_sm)`."""
    q_cont = mc._enforce_quat_continuity(mc.mat3_to_quat_wxyz(rot_mats))
    q_sm = adaptive_gaussian_smooth_1d(q_cont, sigma_frames)
    q_sm /= np.maximum(np.linalg.norm(q_sm, axis=-1, keepdims=True), 1e-12)
    return mc.quat_wxyz_to_mat3(q_sm), q_sm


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

    pos_speed = compute_speed_envelope(
        joint_pos_world,
        fps,
        vel_smooth_s=dcfg.vel_smooth_s,
        acc_tau_s=dcfg.tau_still_s,
    )
    pos_sigma = compute_adaptive_sigma_frames(
        pos_speed,
        fps,
        tau_still_s=dcfg.tau_still_s,
        tau_fast_s=dcfg.tau_fast_s,
        v_ref_mps=dcfg.v_ref_mps,
    )
    pos_sm = adaptive_gaussian_smooth_1d(joint_pos_world, pos_sigma)

    root_speed = compute_speed_envelope(
        root_transl,
        fps,
        vel_smooth_s=dcfg.vel_smooth_s,
        acc_tau_s=dcfg.tau_still_s,
    )
    root_sigma = compute_adaptive_sigma_frames(
        root_speed,
        fps,
        tau_still_s=dcfg.tau_still_s,
        tau_fast_s=dcfg.tau_fast_s,
        v_ref_mps=dcfg.v_ref_mps,
    )
    tr_sm = adaptive_gaussian_smooth_1d(root_transl, root_sigma)

    # Combine linear speed and lever-arm-scaled angular speed so rotating joints
    # (e.g. shoulder/hips during fast strikes) preserve rotational snap too.
    q_cont = mc._enforce_quat_continuity(mc.mat3_to_quat_wxyz(joint_rot_world))
    ang_speed = compute_angular_speed_envelope(q_cont, fps, vel_smooth_s=dcfg.vel_smooth_s)
    rot_eff_speed = np.maximum(pos_speed, ang_speed * _ROT_LEVER_ARM_M)
    rot_sigma = compute_adaptive_sigma_frames(
        rot_eff_speed,
        fps,
        tau_still_s=dcfg.tau_still_s,
        tau_fast_s=dcfg.tau_fast_s,
        v_ref_mps=dcfg.v_ref_mps,
    )
    q_sm = adaptive_gaussian_smooth_1d(q_cont, rot_sigma)
    q_sm /= np.maximum(np.linalg.norm(q_sm, axis=-1, keepdims=True), 1e-12)
    rot_sm = mc.quat_wxyz_to_mat3(q_sm)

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
    """Validate output returned by a built-in or `--plugin` denoise strategy."""
    if not isinstance(res, DenoisedMotion):
        raise TypeError(
            f"denoise_strategy {strategy_name!r} must return DenoisedMotion, got {type(res).__name__}."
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
    if orth_err > 1e-2 or float(np.min(np.linalg.det(rot))) < 0.5:
        raise ValueError(
            f"denoise_strategy {strategy_name!r} returned non-SO(3) joint_rot_world (orth_err={orth_err:.4f})."
        )
    q_opt = res.joint_quat_world
    if q_opt is not None:
        q_arr = np.asarray(q_opt, dtype=np.float64)
        exp_q = expected_rot_shape[:-2] + (4,)
        if q_arr.shape != exp_q or not np.all(np.isfinite(q_arr)):
            raise ValueError(
                f"denoise_strategy {strategy_name!r} returned invalid joint_quat_world shape {q_arr.shape}, expected {exp_q}."
            )
    return res
