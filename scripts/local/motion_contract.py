"""Skeleton-agnostic CanonicalMotion v3 contract & adapters for BYOMocap.

Decouples the Motion Recovery Domain (3D Motion Extraction: FlowHMR+WiLoR, GEM-SOMA, MHR, custom plugins)
from the Retargeting Domain (Headless Blender IK Retargeting & Weapon IK + Motion Quality Gate + glTF 2.0 export).

Coordinate Convention (Canonical Y-up World Frame):
  - Right-handed Y-up: +Y up, +Z forward (facing), +X character-left (viewer-right).
  - Units: meters for positions & root translation; 3x3 proper rotation matrices (det=+1)
    representing each canonical joint's world orientation relative to a neutral T-pose.

Clean-Cut v3 Contract:
  - `load_canonical_motion()` strictly reads native `CanonicalMotion v3` `.npz` files
    with `allow_pickle=False` and fails closed on legacy or unrecognized schemas.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

_MOTION_CONTRACT_DIR = os.path.dirname(os.path.abspath(__file__))
if _MOTION_CONTRACT_DIR not in sys.path:
    sys.path.insert(0, _MOTION_CONTRACT_DIR)

from contract_schemas import (
    CANONICAL_JOINT_NAMES as CANONICAL_JOINT_NAMES,
    CANONICAL_MOTION_SCHEMA_VERSION as SCHEMA_VERSION,
    DEFAULT_FLOOR_Z_M as DEFAULT_FLOOR_Z_M,
    DEFAULT_FOOT_CONTACT_HEIGHT_HIGH_M as DEFAULT_FOOT_CONTACT_HEIGHT_HIGH_M,
    DEFAULT_FOOT_CONTACT_HEIGHT_LOW_M as DEFAULT_FOOT_CONTACT_HEIGHT_LOW_M,
    DEFAULT_FOOT_CONTACT_HIGH as DEFAULT_FOOT_CONTACT_HIGH,
    DEFAULT_FOOT_CONTACT_LOW as DEFAULT_FOOT_CONTACT_LOW,
    DEFAULT_FOOT_PENETRATION_RAMP_M as DEFAULT_FOOT_PENETRATION_RAMP_M,
    DEFAULT_SMOOTH_SIGMA as DEFAULT_SMOOTH_SIGMA,
    FINGER_CURL_OFFSET_DEG as FINGER_CURL_OFFSET_DEG,
    FINGER_CURL_SPAN_DEG as FINGER_CURL_SPAN_DEG,
    NUM_FINGERS as NUM_FINGERS,
    VALID_LICENSE_TIERS as VALID_LICENSE_TIERS,
)

# ---------------------------------------------------------------------------
# Numeric Constants & Policy Defaults (Category 3)
# ---------------------------------------------------------------------------

RODRIGUES_NORM_EPS = 1e-8  # Axis-angle norm floor to avoid 0/0 near identity
QUAT_NORM_EPS = 1e-12  # Quaternion norm / sqrt floor for numerical stability
QUAT_TRACE_SCALE = 0.25  # Shepperd's method 1/4 factor from 4*q_major
VEC_NORM_EPS = 1e-6  # Unit-vector normalization floor

MIN_SMOOTH_SIGMA = 0.05  # Minimum active sigma below which smoothing is a no-op
MIN_SMOOTH_FRAMES = 5  # Minimum sequence length required to apply Gaussian smoothing
GAUSSIAN_RADIUS_SIGMAS = 3.0  # Gaussian kernel truncation half-width in sigma units
SMOOTHSTEP_CUBIC_COEFF = 3.0  # C1 Hermite smoothstep coefficient in u^2 * (3 - 2u)

SO3_ORTH_TOL = 1e-2  # Maximum allowed |R^T R - I| error for stored float32 SO(3) matrices
CAM_INTRINSICS_TOL = 1e-3  # Tolerance for zero-skew & homogeneous bottom row of pinhole cam_K

MAX_MISSING_JOINTS_PREVIEW = 8  # Maximum missing SOMA hand joint names shown in error message
HAND_SEGMENT_MIN_M = 1e-3  # Minimum 3D palm/metacarpal segment length (m) for valid hand frame
DEFAULT_SOMA_FPS = 30.0  # Default frame rate for SOMA-77 sequences

DEFAULT_MIN_LEG_SPAN_M = 0.35  # Guard lower bound on bilateral 3D thigh+shin leg length (m)
DEFAULT_CAMERA_SENSOR_WIDTH_MM = 36.0  # Full-frame 35 mm Blender camera sensor width (mm)

REQUIRED_CORE_JOINTS: frozenset[str] = frozenset(CANONICAL_JOINT_NAMES)

CANONICAL_JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(CANONICAL_JOINT_NAMES)}


def _soma_hand_names(side: str) -> tuple[str, ...]:
    return tuple(
        f"{side}Hand{finger}{suffix}"
        for finger, suffixes in (
            ("Thumb", (1, 2, 3, "End")),
            ("Index", (1, 2, 3, 4, "End")),
            ("Middle", (1, 2, 3, 4, "End")),
            ("Ring", (1, 2, 3, 4, "End")),
            ("Pinky", (1, 2, 3, 4, "End")),
        )
        for suffix in suffixes
    )


# Canonical SOMA-77 joint layout verbatim from NVlabs/GEM-X (`soma77_native_v1`).
SOMA77_JOINT_NAMES: tuple[str, ...] = (
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "HeadEnd",
    "Jaw",
    "LeftEye",
    "RightEye",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    *_soma_hand_names("Left"),
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    *_soma_hand_names("Right"),
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "LeftToeEnd",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
    "RightToeEnd",
)

SOMA77_JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(SOMA77_JOINT_NAMES)}

CANONICAL_TO_SOMA77_NAME: dict[str, str] = {
    "hips": "Hips",
    "spine.001": "Spine1",
    "spine.002": "Spine2",
    "spine.003": "Chest",
    "neck": "Neck1",
    "head": "Head",
    "clavicle.L": "LeftShoulder",
    "upper_arm.L": "LeftArm",
    "forearm.L": "LeftForeArm",
    "hand.L": "LeftHand",
    "clavicle.R": "RightShoulder",
    "upper_arm.R": "RightArm",
    "forearm.R": "RightForeArm",
    "hand.R": "RightHand",
    "thigh.L": "LeftLeg",
    "shin.L": "LeftShin",
    "foot.L": "LeftFoot",
    "toe.L": "LeftToeBase",
    "thigh.R": "RightLeg",
    "shin.R": "RightShin",
    "foot.R": "RightFoot",
    "toe.R": "RightToeBase",
}

_SOMA_FINGER_CHAINS: tuple[tuple[str, tuple[str, str, str, str]], ...] = (
    ("Thumb", ("1", "2", "3", "End")),
    ("Index", ("2", "3", "4", "End")),
    ("Middle", ("2", "3", "4", "End")),
    ("Ring", ("2", "3", "4", "End")),
    ("Pinky", ("2", "3", "4", "End")),
)

REQUIRED_SOMA_HAND_JOINTS: frozenset[str] = frozenset(
    name
    for side in ("Left", "Right")
    for name in (
        f"{side}Hand",
        f"{side}HandIndex2",
        f"{side}HandMiddle2",
        f"{side}HandPinky2",
        *(f"{side}Hand{fname}{seg}" for fname, segs in _SOMA_FINGER_CHAINS for seg in segs),
    )
)


@dataclass
class CanonicalMotion:
    """Skeleton-agnostic 3D humanoid motion sequence in canonical Y-up world space."""

    joint_names: tuple[str, ...]
    joint_rot_world: np.ndarray  # (T, J, 3, 3) T-pose world rotation matrices
    joint_pos_world: np.ndarray  # (T, J, 3) world positions in meters
    root_transl: np.ndarray  # (T, 3) root translation in meters
    fps: float
    schema_version: str = SCHEMA_VERSION
    backend: str = "unknown"
    source_skeleton: str = "canonical22"
    license_tier: str = "unknown"
    # Optional hand observations in canonical Y-up world coordinates: [L, R]
    palm_normal_world: np.ndarray | None = None  # (T, 2, 3)
    thumb_axis_world: np.ndarray | None = None  # (T, 2, 3) transverse metacarpal axis unit(index_MCP - pinky_MCP)
    hand_fwd_world: np.ndarray | None = None  # (T, 2, 3) wrist -> middle_MCP
    hand_conf: np.ndarray | None = None  # (T, 2)
    finger_curl: np.ndarray | None = None  # (T, 2, 5)
    # Optional external video priors (e.g., jump height, weapon pitch)
    jump_z_m: np.ndarray | None = None  # (T,)
    weapon_pitch_deg: np.ndarray | None = None  # (T,)
    # Optional per-frame foot-ground contact probability [L, R] in [0.0, 1.0]
    foot_contact_prob: np.ndarray | None = None  # (T, 2)
    # Optional static virtual-camera metadata (canonical Y-up world -> OpenCV pinhole camera)
    cam_K: np.ndarray | None = None  # (3, 3) intrinsics [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    cam_R_w2c: np.ndarray | None = None  # (3, 3) proper SO(3) world-to-camera rotation
    cam_t_w2c: np.ndarray | None = None  # (3,) world-to-camera translation in meters
    cam_wh: tuple[int, int] | None = None  # (width, height) source image size in pixels
    # Optional provenance metadata (e.g. native lossless sidecar path for SOMA)
    native_sidecar_path: str = ""

    @property
    def has_camera(self) -> bool:
        return (
            self.cam_K is not None
            and self.cam_R_w2c is not None
            and self.cam_t_w2c is not None
            and self.cam_wh is not None
        )

    @property
    def has_foot_contact(self) -> bool:
        return self.foot_contact_prob is not None

    @property
    def num_frames(self) -> int:
        return int(self.joint_rot_world.shape[0])

    @property
    def num_joints(self) -> int:
        return int(self.joint_rot_world.shape[1])

    def joint_index(self, name: str) -> int:
        try:
            return self.joint_names.index(name)
        except ValueError as exc:
            raise KeyError(f"Canonical joint {name!r} not present in motion ({self.joint_names})") from exc


def rodrigues_batch(aa: np.ndarray) -> np.ndarray:
    """Convert axis-angle vectors `(..., 3)` to proper rotation matrices `(..., 3, 3)`."""
    aa_f = np.asarray(aa, dtype=np.float64)
    ang = np.linalg.norm(aa_f, axis=-1, keepdims=True)
    axis = np.divide(aa_f, np.maximum(ang, RODRIGUES_NORM_EPS))
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c = np.cos(ang[..., 0])
    s = np.sin(ang[..., 0])
    one_m_c = 1.0 - c
    R = np.empty(aa_f.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = c + x * x * one_m_c
    R[..., 0, 1] = x * y * one_m_c - z * s
    R[..., 0, 2] = x * z * one_m_c + y * s
    R[..., 1, 0] = y * x * one_m_c + z * s
    R[..., 1, 1] = c + y * y * one_m_c
    R[..., 1, 2] = y * z * one_m_c - x * s
    R[..., 2, 0] = z * x * one_m_c - y * s
    R[..., 2, 1] = z * y * one_m_c + x * s
    R[..., 2, 2] = c + z * z * one_m_c
    return R


def mat3_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrices `(..., 3, 3)` to unit quaternions `(..., 4)` `(w, x, y, z)`."""
    R_f = np.asarray(R, dtype=np.float64)
    flat = R_f.reshape(-1, 3, 3)
    out = np.empty((flat.shape[0], 4), dtype=np.float64)
    for i in range(flat.shape[0]):
        m = flat[i]
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            w = QUAT_TRACE_SCALE * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(max(QUAT_NORM_EPS, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
            w = (m[2, 1] - m[1, 2]) / s
            x = QUAT_TRACE_SCALE * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(max(QUAT_NORM_EPS, 1.0 + m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = QUAT_TRACE_SCALE * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(max(QUAT_NORM_EPS, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = QUAT_TRACE_SCALE * s
        q = np.array([w, x, y, z], dtype=np.float64)
        n = np.linalg.norm(q)
        out[i] = q / n if n > QUAT_NORM_EPS else np.array([1.0, 0.0, 0.0, 0.0])
    return out.reshape(R_f.shape[:-2] + (4,))


def quat_wxyz_to_mat3(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternions `(..., 4)` `(w, x, y, z)` to rotation matrices `(..., 3, 3)`."""
    q_f = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q_f, axis=-1, keepdims=True)
    q_u = np.divide(q_f, np.maximum(n, QUAT_NORM_EPS))
    w, x, y, z = q_u[..., 0], q_u[..., 1], q_u[..., 2], q_u[..., 3]
    R = np.empty(q_f.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[..., 0, 1] = 2.0 * (x * y - z * w)
    R[..., 0, 2] = 2.0 * (x * z + y * w)
    R[..., 1, 0] = 2.0 * (x * y + z * w)
    R[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[..., 1, 2] = 2.0 * (y * z - x * w)
    R[..., 2, 0] = 2.0 * (x * z - y * w)
    R[..., 2, 1] = 2.0 * (y * z + x * w)
    R[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def enforce_quat_continuity(q_seq: np.ndarray) -> np.ndarray:
    """Flip quaternion signs along axis 0 so consecutive frames stay in the same hemisphere."""
    out = np.asarray(q_seq, dtype=np.float64).copy()
    if out.shape[0] <= 1:
        return out
    for t in range(1, out.shape[0]):
        dots = np.sum(out[t] * out[t - 1], axis=-1, keepdims=True)
        out[t] = np.where(dots < 0.0, -out[t], out[t])
    return out


_enforce_quat_continuity = enforce_quat_continuity


def resample_quats_to_mat3(q_cont: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Resample hemisphere-continuous unit quaternions `(T, J, 4)` onto `grid` and convert to SO(3)."""
    q = np.asarray(q_cont, dtype=np.float64)
    src_idx = np.arange(len(q), dtype=np.float64)
    flat = q.reshape(len(q), -1)
    q_rs = np.empty((len(grid), flat.shape[1]), dtype=np.float64)
    for c in range(flat.shape[1]):
        q_rs[:, c] = np.interp(grid, src_idx, flat[:, c])
    q_rs = q_rs.reshape((len(grid),) + q.shape[1:])
    q_rs /= np.maximum(np.linalg.norm(q_rs, axis=-1, keepdims=True), QUAT_NORM_EPS)
    return quat_wxyz_to_mat3(q_rs)


def resample_rotations_at_grid(rot_mats: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Resample SO(3) rotation matrices `(T, J, 3, 3)` onto `grid` in hemisphere-continuous quaternion space."""
    q = enforce_quat_continuity(mat3_to_quat_wxyz(rot_mats))
    return resample_quats_to_mat3(q, grid)


def smooth_and_resample_rotations(
    rot_mats: np.ndarray,
    grid: np.ndarray,
    *,
    sigma: float = DEFAULT_SMOOTH_SIGMA,
) -> np.ndarray:
    """Gaussian-smooth and resample rotation matrix sequences `(T, J, 3, 3)` on SO(3)."""
    q = enforce_quat_continuity(mat3_to_quat_wxyz(rot_mats))  # (T, J, 4)
    if sigma > MIN_SMOOTH_SIGMA and len(q) >= MIN_SMOOTH_FRAMES:
        rad = max(2, int(math.ceil(GAUSSIAN_RADIUS_SIGMAS * sigma)))
        x = np.arange(-rad, rad + 1, dtype=np.float64)
        k = np.exp(-0.5 * (x / sigma) ** 2)
        k /= k.sum()
        padded = np.pad(q, [(rad, rad), (0, 0), (0, 0)], mode="edge")
        sm = np.zeros_like(q, dtype=np.float64)
        for i, w in enumerate(k):
            sm += w * padded[i : i + len(q)]
        q = sm / np.maximum(np.linalg.norm(sm, axis=-1, keepdims=True), QUAT_NORM_EPS)

    return resample_quats_to_mat3(q, grid)


def _normalize_vec(v: np.ndarray, fallback: tuple[float, float, float]) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    fb = np.broadcast_to(np.asarray(fallback, dtype=np.float64), v.shape)
    return np.where(n > VEC_NORM_EPS, v / np.maximum(n, VEC_NORM_EPS), fb)


BUILTIN_CANONICAL_SKELETONS: tuple[str, ...] = ("canonical22", "smplh", "somaskel77")


def parse_motion_fps(raw_fps: Any, *, context: str = "") -> float:
    """Read a single source rate before any coercion can hide an invalid type or shape."""
    ctx = f" in {context}" if context else ""
    if isinstance(raw_fps, (bool, np.bool_)):
        raise ValueError(f"CanonicalMotion `fps`{ctx} must be numeric (non-boolean), got {raw_fps!r}.")
    if isinstance(raw_fps, (str, bytes)):
        raise ValueError(f"CanonicalMotion `fps`{ctx} must be numeric (not string), got {raw_fps!r}.")
    arr = np.asarray(raw_fps)
    if arr.ndim > 1 or arr.size != 1 or arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(
            f"CanonicalMotion `fps`{ctx} must be a single numeric scalar/length-1 array (non-boolean), "
            f"got dtype={arr.dtype}, shape={arr.shape}."
        )
    fps_val = float(arr.reshape(()))
    if not math.isfinite(fps_val) or fps_val <= 0.0:
        raise ValueError(f"CanonicalMotion `fps`{ctx} must be finite and positive, got {fps_val!r}.")
    return fps_val


def validate_canonical_motion(motion: CanonicalMotion) -> None:
    """Validate shapes, required joints, schema version, finiteness, and full-sequence SO(3) orthonormality."""
    if not isinstance(motion.schema_version, str) or motion.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"CanonicalMotion requires schema_version={SCHEMA_VERSION!r}, got {motion.schema_version!r}."
        )
    T = motion.num_frames
    J = motion.num_joints
    if T < 1:
        raise ValueError("CanonicalMotion must contain at least 1 frame.")
    if len(motion.joint_names) != J:
        raise ValueError(f"joint_names length ({len(motion.joint_names)}) != J ({J}).")
    if len(set(motion.joint_names)) != len(motion.joint_names):
        raise ValueError(f"CanonicalMotion contains duplicate joint_names: {motion.joint_names}.")
    missing_core = REQUIRED_CORE_JOINTS - set(motion.joint_names)
    if missing_core:
        raise ValueError(f"CanonicalMotion is missing required core joint(s): {sorted(missing_core)}.")
    if motion.source_skeleton in BUILTIN_CANONICAL_SKELETONS and tuple(motion.joint_names) != CANONICAL_JOINT_NAMES:
        raise ValueError(
            f"CanonicalMotion with built-in source_skeleton={motion.source_skeleton!r} must use exact canonical "
            f"parent-before-child joint ordering {CANONICAL_JOINT_NAMES}, got {tuple(motion.joint_names)}."
        )
    if motion.joint_rot_world.shape != (T, J, 3, 3):
        raise ValueError(f"Expected joint_rot_world shape {(T, J, 3, 3)}, got {motion.joint_rot_world.shape}.")
    if motion.joint_pos_world.shape != (T, J, 3):
        raise ValueError(f"Expected joint_pos_world shape {(T, J, 3)}, got {motion.joint_pos_world.shape}.")
    if motion.root_transl.shape != (T, 3):
        raise ValueError(f"Expected root_transl shape {(T, 3)}, got {motion.root_transl.shape}.")
    parse_motion_fps(motion.fps)
    if motion.license_tier != "unknown" and motion.license_tier not in VALID_LICENSE_TIERS:
        raise ValueError(
            f"CanonicalMotion license_tier={motion.license_tier!r} must be 'unknown' or one of "
            f"{sorted(VALID_LICENSE_TIERS)}."
        )
    if not (
        np.all(np.isfinite(motion.joint_rot_world))
        and np.all(np.isfinite(motion.joint_pos_world))
        and np.all(np.isfinite(motion.root_transl))
    ):
        raise ValueError("CanonicalMotion contains NaN or Inf values in required arrays.")

    optional_shapes: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("palm_normal_world", (T, 2, 3)),
        ("thumb_axis_world", (T, 2, 3)),
        ("hand_fwd_world", (T, 2, 3)),
        ("hand_conf", (T, 2)),
        ("finger_curl", (T, 2, NUM_FINGERS)),
        ("jump_z_m", (T,)),
        ("weapon_pitch_deg", (T,)),
        ("foot_contact_prob", (T, 2)),
    )
    for attr, expected_shape in optional_shapes:
        arr = getattr(motion, attr)
        if arr is None:
            continue
        arr_np = np.asarray(arr, dtype=np.float64)
        if arr_np.shape != expected_shape:
            raise ValueError(f"Expected optional `{attr}` shape {expected_shape}, got {arr_np.shape}.")
        if not np.all(np.isfinite(arr_np)):
            raise ValueError(f"Optional `{attr}` contains NaN or Inf values.")
    if motion.foot_contact_prob is not None:
        raw_fc = np.asarray(motion.foot_contact_prob)
        if raw_fc.dtype == np.bool_ or not (
            np.issubdtype(raw_fc.dtype, np.floating) or np.issubdtype(raw_fc.dtype, np.integer)
        ):
            raise ValueError(
                f"Optional `foot_contact_prob` must have a numeric (non-boolean) dtype, got {raw_fc.dtype}."
            )
        fc_arr = raw_fc.astype(np.float64)
        if float(np.min(fc_arr)) < 0.0 or float(np.max(fc_arr)) > 1.0:
            raise ValueError(
                f"Optional `foot_contact_prob` values must lie in [0.0, 1.0], "
                f"got range [{float(np.min(fc_arr)):.4f}, {float(np.max(fc_arr)):.4f}]."
            )

    # Vectorized SO(3) check across ALL T frames (not a subset)
    R_all = np.asarray(motion.joint_rot_world, dtype=np.float64)
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), R_all.shape)
    orth_err = float(np.max(np.abs(np.matmul(np.swapaxes(R_all, -1, -2), R_all) - eye)))
    if orth_err > SO3_ORTH_TOL:
        raise ValueError(f"joint_rot_world is not orthonormal (max |R^T R - I| = {orth_err:.4f}).")
    dets = np.linalg.det(R_all)
    if float(np.min(dets)) < 0.5:
        raise ValueError(f"joint_rot_world contains improper reflection matrix (min det = {float(np.min(dets)):.4f}).")

    # Optional virtual camera metadata (all-or-none)
    cam_fields = (motion.cam_K, motion.cam_R_w2c, motion.cam_t_w2c, motion.cam_wh)
    if any(f is not None for f in cam_fields):
        if not all(f is not None for f in cam_fields):
            raise ValueError(
                "CanonicalMotion virtual camera metadata must specify all four fields "
                "(cam_K, cam_R_w2c, cam_t_w2c, cam_wh) or none."
            )
        K = np.asarray(motion.cam_K, dtype=np.float64)
        R_cam = np.asarray(motion.cam_R_w2c, dtype=np.float64)
        t_cam = np.asarray(motion.cam_t_w2c, dtype=np.float64)
        if K.shape != (3, 3) or not np.all(np.isfinite(K)):
            raise ValueError(f"Expected finite cam_K shape (3, 3), got {K.shape}.")
        if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
            raise ValueError(f"cam_K focal lengths must be positive, got fx={K[0, 0]}, fy={K[1, 1]}.")
        if abs(float(K[0, 1])) > CAM_INTRINSICS_TOL or abs(float(K[1, 0])) > CAM_INTRINSICS_TOL:
            raise ValueError(
                f"Expected zero-skew pinhole cam_K (K[0,1]=K[1,0]=0), got K[0,1]={K[0, 1]}, K[1,0]={K[1, 0]}."
            )
        if float(np.max(np.abs(K[2] - np.array([0.0, 0.0, 1.0])))) > CAM_INTRINSICS_TOL:
            raise ValueError(f"Expected pinhole cam_K bottom row [0, 0, 1], got {K[2].tolist()}.")
        if R_cam.shape != (3, 3) or not np.all(np.isfinite(R_cam)):
            raise ValueError(f"Expected finite cam_R_w2c shape (3, 3), got {R_cam.shape}.")
        cam_orth = float(np.max(np.abs(R_cam.T @ R_cam - np.eye(3))))
        if cam_orth > SO3_ORTH_TOL or float(np.linalg.det(R_cam)) < 0.5:
            raise ValueError(f"cam_R_w2c is not a proper SO(3) rotation (orth_err={cam_orth:.4f}).")
        if t_cam.shape != (3,) or not np.all(np.isfinite(t_cam)):
            raise ValueError(f"Expected finite cam_t_w2c shape (3,), got {t_cam.shape}.")
        wh = motion.cam_wh
        if (
            not isinstance(wh, (tuple, list))
            or len(wh) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 1 for v in wh)
        ):
            raise ValueError(f"Expected cam_wh=(width, height) positive integers, got {wh!r}.")


def save_canonical_motion_v3(motion: CanonicalMotion, out_npz: str | Path) -> Path:
    """Serialize a validated `CanonicalMotion` to a compressed `v3` `.npz` file."""
    validate_canonical_motion(motion)
    # Check the actual v3 wire value before opening the destination. A positive
    # source rate may become zero or infinity when narrowed to float32.
    with np.errstate(over="ignore", under="ignore"):
        fps = np.asarray(motion.fps, dtype=np.float32).reshape(1)
    parse_motion_fps(fps, context="float32 output")
    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": np.asarray(SCHEMA_VERSION),
        "backend": np.asarray(motion.backend),
        "source_skeleton": np.asarray(motion.source_skeleton),
        "license_tier": np.asarray(motion.license_tier),
        "joint_names": np.asarray(motion.joint_names),
        "joint_rot_world": np.asarray(motion.joint_rot_world, dtype=np.float32),
        "joint_pos_world": np.asarray(motion.joint_pos_world, dtype=np.float32),
        "root_transl": np.asarray(motion.root_transl, dtype=np.float32),
        "fps": fps,
        "native_sidecar_path": np.asarray(motion.native_sidecar_path),
    }
    for key in (
        "palm_normal_world",
        "thumb_axis_world",
        "hand_fwd_world",
        "hand_conf",
        "finger_curl",
        "jump_z_m",
        "weapon_pitch_deg",
        "foot_contact_prob",
        "cam_K",
        "cam_R_w2c",
        "cam_t_w2c",
    ):
        val = getattr(motion, key)
        if val is not None:
            payload[key] = np.asarray(val, dtype=np.float32)
    if motion.cam_wh is not None:
        payload["cam_wh"] = np.array([int(motion.cam_wh[0]), int(motion.cam_wh[1])], dtype=np.int32)

    np.savez_compressed(out_p, **payload)
    return out_p


def load_canonical_motion(npz_path: str | Path) -> CanonicalMotion:
    """Load a validated `CanonicalMotion v3` `.npz` strictly with `allow_pickle=False`."""
    p = Path(npz_path)
    if not p.is_file():
        raise FileNotFoundError(f"Motion NPZ not found: {p}")

    with np.load(p, allow_pickle=False) as raw_npz:
        data = {k: raw_npz[k] for k in raw_npz.files}

    required_keys = ("schema_version", "joint_rot_world", "joint_pos_world", "joint_names", "root_transl", "fps")
    missing_keys = [k for k in required_keys if k not in data]
    if missing_keys:
        raise ValueError(
            f"Unsupported or incomplete motion NPZ in {p}: missing required CanonicalMotion v3 key(s) "
            f"{missing_keys} (got keys={sorted(data.keys())}). Only native CanonicalMotion v3 is supported."
        )

    raw_sv = np.asarray(data["schema_version"])
    if raw_sv.dtype.kind not in ("U", "S") or raw_sv.size != 1:
        raise ValueError(
            f"CanonicalMotion `schema_version` in {p} must be a scalar string equal to {SCHEMA_VERSION!r}, "
            f"got dtype={raw_sv.dtype}, shape={raw_sv.shape}."
        )
    sv_item = raw_sv.item()
    schema_version = sv_item.decode("utf-8") if isinstance(sv_item, bytes) else str(sv_item)

    joint_names = tuple(str(x) for x in np.asarray(data["joint_names"]).tolist())

    def _opt_str(key: str, default: str) -> str:
        return str(np.asarray(data[key]).item()) if key in data else default

    def _opt_arr(key: str) -> np.ndarray | None:
        return np.asarray(data[key], dtype=np.float64) if key in data else None

    cam_wh_val = parse_cam_wh(data["cam_wh"], context=str(p)) if "cam_wh" in data else None
    raw_fc = np.asarray(data["foot_contact_prob"]) if "foot_contact_prob" in data else None

    fps_val = parse_motion_fps(data["fps"], context=str(p))

    motion = CanonicalMotion(
        joint_names=joint_names,
        joint_rot_world=np.asarray(data["joint_rot_world"], dtype=np.float64),
        joint_pos_world=np.asarray(data["joint_pos_world"], dtype=np.float64),
        root_transl=np.asarray(data["root_transl"], dtype=np.float64),
        fps=fps_val,
        schema_version=schema_version,
        backend=_opt_str("backend", "unknown"),
        source_skeleton=_opt_str("source_skeleton", "canonical22"),
        license_tier=_opt_str("license_tier", "unknown"),
        palm_normal_world=_opt_arr("palm_normal_world"),
        thumb_axis_world=_opt_arr("thumb_axis_world"),
        hand_fwd_world=_opt_arr("hand_fwd_world"),
        hand_conf=_opt_arr("hand_conf"),
        finger_curl=_opt_arr("finger_curl"),
        jump_z_m=_opt_arr("jump_z_m"),
        weapon_pitch_deg=_opt_arr("weapon_pitch_deg"),
        foot_contact_prob=raw_fc,
        cam_K=_opt_arr("cam_K"),
        cam_R_w2c=_opt_arr("cam_R_w2c"),
        cam_t_w2c=_opt_arr("cam_t_w2c"),
        cam_wh=cam_wh_val,
        native_sidecar_path=_opt_str("native_sidecar_path", ""),
    )
    validate_canonical_motion(motion)
    if motion.foot_contact_prob is not None:
        motion.foot_contact_prob = np.asarray(motion.foot_contact_prob, dtype=np.float64)
    return motion


def derive_soma77_hand_observations(
    soma_joint_pos: np.ndarray,
    *,
    joint_names: tuple[str, ...] = SOMA77_JOINT_NAMES,
    hand_conf_override: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Derive canonical `[L, R]` hand orientation vectors & finger curls from SOMA-77 3D joints.

    Matches the exact anatomical contract consumed by `retarget_motion.py` and
    `extract_wilor_hands.py:compute_hand_frame_cam()` in canonical Y-up world space
    (`+Y` up, `+Z` forward, `+X` character-left):
      - `hand_fwd_world`: unit(`*HandMiddle2 - *Hand`), wrist toward middle MCP.
      - `thumb_axis_world`: unit(`*HandIndex2 - *HandPinky2`), transverse metacarpal grip axis
        across the palm from pinky-side toward thumb/index-side (orthogonal to `palm_normal_world`).
      - `palm_normal_world`: outward palm normal (`cross(thumb_axis, hand_fwd)` for Right,
        `cross(hand_fwd, thumb_axis)` for Left — points `-Y` down in T-pose).
      - `finger_curl`: `(T, 2, 5)` normalized `[0..1]` flexion for `[thumb, index, middle, ring, pinky]`
        using the WiLoR-aligned two-joint sum `clip((ang1_deg + ang2_deg - 15) / 145, 0, 1)`.
    """
    pos = np.asarray(soma_joint_pos, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[2] != 3:
        raise ValueError(f"Expected soma_joint_pos shape (T, J, 3), got {pos.shape}.")
    if len(joint_names) != pos.shape[1]:
        raise ValueError(f"joint_names length ({len(joint_names)}) != soma_joint_pos J ({pos.shape[1]}).")
    T = pos.shape[0]
    name_to_idx = {n: i for i, n in enumerate(joint_names)}
    missing_h = REQUIRED_SOMA_HAND_JOINTS - set(name_to_idx)
    if missing_h:
        raise ValueError(
            f"Missing required SOMA hand joint(s) for hand derivation: "
            f"{sorted(missing_h)[:MAX_MISSING_JOINTS_PREVIEW]}"
        )

    palm_n = np.zeros((T, 2, 3), dtype=np.float64)
    thumb_ax = np.zeros((T, 2, 3), dtype=np.float64)
    hand_fwd = np.zeros((T, 2, 3), dtype=np.float64)
    curl = np.zeros((T, 2, NUM_FINGERS), dtype=np.float64)
    conf = np.ones((T, 2), dtype=np.float64)

    for s_i, side in enumerate(("Left", "Right")):
        w_p = pos[:, name_to_idx[f"{side}Hand"]]
        mid_mcp = pos[:, name_to_idx[f"{side}HandMiddle2"]]
        idx_mcp = pos[:, name_to_idx[f"{side}HandIndex2"]]
        pnk_mcp = pos[:, name_to_idx[f"{side}HandPinky2"]]

        v_fwd = mid_mcp - w_p
        v_thb = idx_mcp - pnk_mcp

        u_fwd = _normalize_vec(v_fwd, (1.0 if side == "Left" else -1.0, 0.0, 0.0))
        u_thb = _normalize_vec(v_thb, (0.0, 0.0, 1.0))

        # Canonical Y-up T-pose (palms down -Y, thumbs/index +Z):
        #   Left (+X):  cross((+1,0,0), (0,0,+1)) = (0,-1,0)
        #   Right (-X): cross((0,0,+1), (-1,0,0)) = (0,-1,0)
        raw_cross = np.cross(u_fwd, u_thb) if side == "Left" else np.cross(u_thb, u_fwd)
        u_palm = _normalize_vec(raw_cross, (0.0, -1.0, 0.0))

        hand_fwd[:, s_i] = u_fwd
        thumb_ax[:, s_i] = u_thb
        palm_n[:, s_i] = u_palm

        valid_frame = (
            (np.linalg.norm(v_fwd, axis=-1) > HAND_SEGMENT_MIN_M)
            & (np.linalg.norm(v_thb, axis=-1) > HAND_SEGMENT_MIN_M)
            & (np.linalg.norm(raw_cross, axis=-1) > HAND_SEGMENT_MIN_M)
        )
        conf[:, s_i] = np.where(valid_frame, 1.0, 0.0)

        for f_i, (fname, segs) in enumerate(_SOMA_FINGER_CHAINS):
            p0 = pos[:, name_to_idx[f"{side}Hand{fname}{segs[0]}"]]
            p1 = pos[:, name_to_idx[f"{side}Hand{fname}{segs[1]}"]]
            p2 = pos[:, name_to_idx[f"{side}Hand{fname}{segs[2]}"]]
            p3 = pos[:, name_to_idx[f"{side}Hand{fname}{segs[3]}"]]
            s1 = _normalize_vec(p1 - p0, (1.0 if side == "Left" else -1.0, 0.0, 0.0))
            s2 = _normalize_vec(p2 - p1, (1.0 if side == "Left" else -1.0, 0.0, 0.0))
            s3 = _normalize_vec(p3 - p2, (1.0 if side == "Left" else -1.0, 0.0, 0.0))
            ang1 = np.degrees(np.arccos(np.clip(np.sum(s1 * s2, axis=-1), -1.0, 1.0)))
            ang2 = np.degrees(np.arccos(np.clip(np.sum(s2 * s3, axis=-1), -1.0, 1.0)))
            curl[:, s_i, f_i] = np.clip((ang1 + ang2 - FINGER_CURL_OFFSET_DEG) / FINGER_CURL_SPAN_DEG, 0.0, 1.0)

    if hand_conf_override is not None:
        hco = np.asarray(hand_conf_override, dtype=np.float64)
        if hco.shape != (T, 2):
            raise ValueError(f"Expected hand_conf_override shape {(T, 2)}, got {hco.shape}.")
        conf = np.clip(hco, 0.0, 1.0)

    return {
        "palm_normal_world": palm_n,
        "thumb_axis_world": thumb_ax,
        "hand_fwd_world": hand_fwd,
        "hand_conf": conf,
        "finger_curl": curl,
    }


def soma77_to_canonical_v3(
    soma_rot_world: np.ndarray,
    soma_pos_world: np.ndarray,
    *,
    fps: float = DEFAULT_SOMA_FPS,
    soma_rest_rot_world: np.ndarray | None = None,
    joint_names: tuple[str, ...] = SOMA77_JOINT_NAMES,
    backend: str = "gem_soma",
    license_tier: str = "commercial_clean",
    native_sidecar_path: str = "",
    derive_hands: bool = True,
    foot_contact_prob: np.ndarray | None = None,
    cam_K: np.ndarray | None = None,
    cam_R_w2c: np.ndarray | None = None,
    cam_t_w2c: np.ndarray | None = None,
    cam_wh: tuple[int, int] | None = None,
) -> CanonicalMotion:
    """Convert SOMA-77 world rotations `(T, J, 3, 3)` and positions `(T, J, 3)` to `CanonicalMotion v3`.

    If `soma_rest_rot_world` `(J, 3, 3)` is provided (the SOMA T-pose global joint orientation
    matrices), each joint's world rotation is converted to a canonical T-pose-relative delta
    `R_delta = R_world @ R_rest^T`, matching the exact convention expected by `ik_core.compute_rest_alignment()`.
    """
    R_in = np.asarray(soma_rot_world, dtype=np.float64)
    P_in = np.asarray(soma_pos_world, dtype=np.float64)
    if R_in.ndim != 4 or R_in.shape[-2:] != (3, 3):
        raise ValueError(f"Expected soma_rot_world shape (T, J, 3, 3), got {R_in.shape}.")
    if P_in.ndim != 3 or P_in.shape[-1] != 3 or P_in.shape[:2] != R_in.shape[:2]:
        raise ValueError(f"Expected soma_pos_world shape {(R_in.shape[0], R_in.shape[1], 3)}, got {P_in.shape}.")
    if len(joint_names) != R_in.shape[1]:
        raise ValueError(f"joint_names length ({len(joint_names)}) != soma_rot_world J ({R_in.shape[1]}).")

    name_to_idx = {n: i for i, n in enumerate(joint_names)}
    missing_body = [
        CANONICAL_TO_SOMA77_NAME[c]
        for c in CANONICAL_JOINT_NAMES
        if CANONICAL_TO_SOMA77_NAME[c] not in name_to_idx
    ]
    if missing_body:
        raise ValueError(f"Missing required SOMA body joint(s): {missing_body}.")
    sel_idx = [name_to_idx[CANONICAL_TO_SOMA77_NAME[c_name]] for c_name in CANONICAL_JOINT_NAMES]

    R_sel = R_in[:, sel_idx, :, :].copy()
    if soma_rest_rot_world is not None:
        R_rest_full = np.asarray(soma_rest_rot_world, dtype=np.float64)
        if R_rest_full.shape != (R_in.shape[1], 3, 3):
            raise ValueError(
                f"Expected soma_rest_rot_world shape {(R_in.shape[1], 3, 3)}, got {R_rest_full.shape}."
            )
        R_rest = R_rest_full[sel_idx]  # (22, 3, 3)
        R_sel = np.matmul(R_sel, np.swapaxes(R_rest, -1, -2)[None, :, :, :])

    P_sel = P_in[:, sel_idx, :].copy()
    root_transl = P_sel[:, 0, :].copy()

    hand_obs: dict[str, np.ndarray] = {}
    if derive_hands and REQUIRED_SOMA_HAND_JOINTS.issubset(name_to_idx.keys()):
        hand_obs = derive_soma77_hand_observations(P_in, joint_names=joint_names)

    motion = CanonicalMotion(
        joint_names=CANONICAL_JOINT_NAMES,
        joint_rot_world=R_sel,
        joint_pos_world=P_sel,
        root_transl=root_transl,
        fps=parse_motion_fps(fps, context="SOMA"),
        schema_version=SCHEMA_VERSION,
        backend=backend,
        source_skeleton="somaskel77",
        license_tier=license_tier,
        palm_normal_world=hand_obs.get("palm_normal_world"),
        thumb_axis_world=hand_obs.get("thumb_axis_world"),
        hand_fwd_world=hand_obs.get("hand_fwd_world"),
        hand_conf=hand_obs.get("hand_conf"),
        finger_curl=hand_obs.get("finger_curl"),
        foot_contact_prob=np.asarray(foot_contact_prob, dtype=np.float64) if foot_contact_prob is not None else None,
        cam_K=np.asarray(cam_K, dtype=np.float64) if cam_K is not None else None,
        cam_R_w2c=np.asarray(cam_R_w2c, dtype=np.float64) if cam_R_w2c is not None else None,
        cam_t_w2c=np.asarray(cam_t_w2c, dtype=np.float64) if cam_t_w2c is not None else None,
        cam_wh=(int(cam_wh[0]), int(cam_wh[1])) if cam_wh is not None else None,
        native_sidecar_path=native_sidecar_path,
    )
    validate_canonical_motion(motion)
    return motion


# ---------------------------------------------------------------------------
# Virtual Camera Conversion: Canonical Y-up OpenCV -> Blender Z-up Camera
# ---------------------------------------------------------------------------

_R_YUP_TO_BL = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
_D_BLCAM_TO_CV = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class BlenderCameraPose:
    """Blender Z-up pinhole camera parameters equivalent to an OpenCV virtual camera."""

    location: np.ndarray  # (3,) Blender world position
    rotation_matrix: np.ndarray  # (3, 3) proper SO(3) camera-to-world rotation (looks down -Z, +Y up)
    lens_mm: float
    sensor_width_mm: float
    shift_x: float
    shift_y: float
    pixel_aspect_y: float
    width: int
    height: int


def parse_cam_wh(raw: Any, *, context: str = "") -> tuple[int, int]:
    """Validate and parse `cam_wh` as a `(width, height)` pair of positive integers (rejecting bools/floats)."""
    arr = np.asarray(raw)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        ctx = f" in {context}" if context else ""
        raise ValueError(f"Expected integer cam_wh=(width, height){ctx}, got dtype={arr.dtype}.")
    flat = arr.ravel()
    if flat.size != 2:
        ctx = f" in {context}" if context else ""
        raise ValueError(f"Expected cam_wh length 2{ctx}, got shape {arr.shape}.")
    w, h = int(flat[0]), int(flat[1])
    if w < 1 or h < 1:
        ctx = f" in {context}" if context else ""
        raise ValueError(f"Expected positive cam_wh=(width, height){ctx}, got {(w, h)}.")
    return (w, h)


def compute_foot_contact_weights(
    foot_contact_prob: np.ndarray,
    *,
    low: float = DEFAULT_FOOT_CONTACT_LOW,
    high: float = DEFAULT_FOOT_CONTACT_HIGH,
) -> np.ndarray:
    """Map `[L, R]` foot-contact probabilities `(T, 2)` in `[0.0, 1.0]` to C1 Hermite smoothstep weights `(T, 2)`."""
    raw_p = np.asarray(foot_contact_prob)
    if raw_p.dtype == np.bool_ or not (
        np.issubdtype(raw_p.dtype, np.floating) or np.issubdtype(raw_p.dtype, np.integer)
    ):
        raise ValueError(f"foot_contact_prob must have a numeric (non-boolean) dtype, got {raw_p.dtype}.")
    p = raw_p.astype(np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 1:
        raise ValueError(f"Expected foot_contact_prob shape (T, 2) with T >= 1, got {p.shape}.")
    if not np.all(np.isfinite(p)):
        raise ValueError("foot_contact_prob contains NaN or Inf values.")
    if float(np.min(p)) < 0.0 or float(np.max(p)) > 1.0:
        raise ValueError(
            f"foot_contact_prob values must lie in [0.0, 1.0], got [{float(np.min(p)):.4f}, {float(np.max(p)):.4f}]."
        )
    if isinstance(low, bool) or not isinstance(low, (int, float)):
        raise ValueError(f"low must be a finite number in [0.0, 1.0], got {low!r}.")
    if isinstance(high, bool) or not isinstance(high, (int, float)):
        raise ValueError(f"high must be a finite number in [0.0, 1.0], got {high!r}.")
    lo = float(low)
    hi = float(high)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi > 1.0 or lo >= hi:
        raise ValueError(f"Expected 0.0 <= low < high <= 1.0, got low={low!r}, high={high!r}.")
    u = np.clip((p - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (SMOOTHSTEP_CUBIC_COEFF - 2.0 * u)


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r}.")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return fv


def gate_foot_contact_by_height(
    w_left: float,
    w_right: float,
    sole_z_left: float,
    sole_z_right: float,
    *,
    floor_z: float = DEFAULT_FLOOR_Z_M,
    height_low_m: float = DEFAULT_FOOT_CONTACT_HEIGHT_LOW_M,
    height_high_m: float = DEFAULT_FOOT_CONTACT_HEIGHT_HIGH_M,
    penetration_ramp_m: float = DEFAULT_FOOT_PENETRATION_RAMP_M,
) -> tuple[float, float]:
    """Combine velocity-based foot-contact weights with unilateral floor-proximity physics.

    - **Below `floor_z` (penetration)**: solid ground cannot be penetrated even during fast
      takeoff push-off where velocity-static confidence drops; C1-ramps weight to `1.0` over
      `penetration_ramp_m` so penetrating soles lift back to `floor_z`.
    - **Near floor (`0 <= h_above <= height_low_m`)**: preserves the velocity-based weight.
    - **Airborne (`h_above >= height_high_m`)**: attenuates weight to `0.0` via C1 smoothstep
      so slow-motion jump apexes (`dz/dt ~= 0` at `>= 11 cm`) stay unpinned.
    """
    wl = _require_finite_float(w_left, "w_left")
    wr = _require_finite_float(w_right, "w_right")
    sz_l = _require_finite_float(sole_z_left, "sole_z_left")
    sz_r = _require_finite_float(sole_z_right, "sole_z_right")
    fz = _require_finite_float(floor_z, "floor_z")
    h_lo = _require_finite_float(height_low_m, "height_low_m")
    h_hi = _require_finite_float(height_high_m, "height_high_m")
    pen_ramp = _require_finite_float(penetration_ramp_m, "penetration_ramp_m")
    if h_lo < 0.0 or h_hi <= h_lo:
        raise ValueError(
            f"Expected 0.0 <= height_low_m < height_high_m, got ({height_low_m!r}, {height_high_m!r})."
        )
    if pen_ramp <= 0.0:
        raise ValueError(f"Expected penetration_ramp_m > 0.0, got {penetration_ramp_m!r}.")
    span = h_hi - h_lo
    gated: list[float] = []
    for w_val, sole_z in ((wl, sz_l), (wr, sz_r)):
        h_above = sole_z - fz
        u = max(0.0, min(1.0, (h_above - h_lo) / span))
        prox = 1.0 - u * u * (SMOOTHSTEP_CUBIC_COEFF - 2.0 * u)
        w_eff = max(0.0, min(1.0, w_val)) * prox
        if h_above < 0.0:
            u_pen = max(0.0, min(1.0, (-h_above) / pen_ramp))
            w_pen = u_pen * u_pen * (SMOOTHSTEP_CUBIC_COEFF - 2.0 * u_pen)
            w_eff = max(w_eff, w_pen)
        gated.append(w_eff)
    return (gated[0], gated[1])


def compute_motion_leg_span_m(motion: CanonicalMotion, *, min_span_m: float = DEFAULT_MIN_LEG_SPAN_M) -> float:
    """Compute pose-invariant bilateral 3D thigh+shin bone length (meters) shared by retargeting and SourceCam QA."""
    idx_tl = motion.joint_index("thigh.L")
    idx_sl = motion.joint_index("shin.L")
    idx_fl = motion.joint_index("foot.L")
    idx_tr = motion.joint_index("thigh.R")
    idx_sr = motion.joint_index("shin.R")
    idx_fr = motion.joint_index("foot.R")
    pos = np.asarray(motion.joint_pos_world, dtype=np.float64)
    left_len = np.linalg.norm(pos[:, idx_tl] - pos[:, idx_sl], axis=-1) + np.linalg.norm(
        pos[:, idx_sl] - pos[:, idx_fl], axis=-1
    )
    right_len = np.linalg.norm(pos[:, idx_tr] - pos[:, idx_sr], axis=-1) + np.linalg.norm(
        pos[:, idx_sr] - pos[:, idx_fr], axis=-1
    )
    return max(float(np.median(0.5 * (left_len + right_len))), float(min_span_m))


def canonical_camera_to_blender_pose(
    cam_K: np.ndarray,
    cam_R_w2c: np.ndarray,
    cam_t_w2c: np.ndarray,
    cam_wh: tuple[int, int],
    *,
    yaw_deg: float = 0.0,
    anchor_yup: np.ndarray | None = None,
    anchor_bl: np.ndarray | None = None,
    scale: float = 1.0,
    sensor_width_mm: float = DEFAULT_CAMERA_SENSOR_WIDTH_MM,
) -> BlenderCameraPose:
    """Convert canonical Y-up OpenCV camera `(K, R_w2c, t_w2c, wh)` to a Blender Z-up camera.

    Matches `retarget_motion.py`'s similarity world transform
    `p_bl = anchor_bl + scale * R_z(yaw_deg) @ R_GV2BL @ (p_yup - anchor_yup)` so the retargeted
    character aligns in screen space with the source video at the anchor frame. Note that when
    `ActionRecipe.xy_motion_scale < 1.0`, large horizontal root travel compresses character XY
    displacement relative to a static camera, and `dz_gnd` floor grounding may introduce a small
    vertical offset on airborne frames.
    """
    K = np.asarray(cam_K, dtype=np.float64)
    R_w2c = np.asarray(cam_R_w2c, dtype=np.float64)
    t_arr = np.asarray(cam_t_w2c, dtype=np.float64)
    if (
        not isinstance(cam_wh, (tuple, list, np.ndarray))
        or len(cam_wh) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in cam_wh)
    ):
        raise ValueError(f"Expected cam_wh=(width, height) positive integers, got {cam_wh!r}.")
    W, H = int(cam_wh[0]), int(cam_wh[1])
    if W < 1 or H < 1:
        raise ValueError(f"cam_wh dimensions must be positive, got {(W, H)}.")
    if K.shape != (3, 3) or not np.all(np.isfinite(K)) or K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise ValueError(f"Invalid finite cam_K for Blender camera conversion: shape={K.shape}.")
    if abs(float(K[0, 1])) > CAM_INTRINSICS_TOL or abs(float(K[1, 0])) > CAM_INTRINSICS_TOL:
        raise ValueError(f"Expected zero-skew cam_K, got K[0,1]={K[0, 1]}, K[1,0]={K[1, 0]}.")
    if R_w2c.shape != (3, 3) or not np.all(np.isfinite(R_w2c)):
        raise ValueError(f"Invalid finite cam_R_w2c for Blender camera conversion: shape={R_w2c.shape}.")
    cam_orth = float(np.max(np.abs(R_w2c.T @ R_w2c - np.eye(3))))
    if cam_orth > SO3_ORTH_TOL or float(np.linalg.det(R_w2c)) < 0.5:
        raise ValueError(f"cam_R_w2c is not a proper SO(3) rotation (orth_err={cam_orth:.4f}).")
    if t_arr.shape != (3,) or not np.all(np.isfinite(t_arr)):
        raise ValueError(f"Invalid finite cam_t_w2c shape {t_arr.shape}; expected (3,).")
    t_w2c = t_arr
    if not math.isfinite(float(yaw_deg)):
        raise ValueError(f"yaw_deg must be finite, got {yaw_deg!r}.")
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale!r}.")
    if not math.isfinite(float(sensor_width_mm)) or float(sensor_width_mm) <= 0.0:
        raise ValueError(f"sensor_width_mm must be finite and positive, got {sensor_width_mm!r}.")
    if (anchor_yup is None) != (anchor_bl is None):
        raise ValueError("anchor_yup and anchor_bl must either both be provided or both be None.")

    yaw_rad = math.radians(float(yaw_deg))
    c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
    R_yaw = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_yup2bl = R_yaw @ _R_YUP_TO_BL

    # Camera optical center in canonical Y-up world: R_w2c @ C_yup + t_w2c = 0
    C_yup = -(R_w2c.T @ t_w2c)
    if anchor_yup is not None and anchor_bl is not None:
        a_yup = np.asarray(anchor_yup, dtype=np.float64)
        a_bl = np.asarray(anchor_bl, dtype=np.float64)
        if a_yup.shape != (3,) or not np.all(np.isfinite(a_yup)):
            raise ValueError(f"anchor_yup must be finite shape (3,), got {a_yup.shape}.")
        if a_bl.shape != (3,) or not np.all(np.isfinite(a_bl)):
            raise ValueError(f"anchor_bl must be finite shape (3,), got {a_bl.shape}.")
        cam_loc_bl = a_bl + float(scale) * (R_yup2bl @ (C_yup - a_yup))
    else:
        cam_loc_bl = float(scale) * (R_yup2bl @ C_yup)

    R_cam2bl = R_yup2bl @ R_w2c.T @ _D_BLCAM_TO_CV

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    pixel_aspect_y = fx / fy
    lens_mm = fx * float(sensor_width_mm) / float(W)
    shift_x = (0.5 * float(W) - cx) / float(W)
    # Blender applies shift_y in sensor-width units prior to pixel_aspect_y scaling
    shift_y = (cy - 0.5 * float(H)) * pixel_aspect_y / float(W)

    return BlenderCameraPose(
        location=cam_loc_bl,
        rotation_matrix=R_cam2bl,
        lens_mm=lens_mm,
        sensor_width_mm=float(sensor_width_mm),
        shift_x=shift_x,
        shift_y=shift_y,
        pixel_aspect_y=pixel_aspect_y,
        width=W,
        height=H,
    )
