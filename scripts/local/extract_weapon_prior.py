#!/usr/bin/env python3
"""BYOMocap — Standalone 2D Weapon-Axis Prior Extractor (`extract_weapon_prior.py`).

Backend-agnostic Domain 2 prior module that tracks the weapon axis directly from
monocular 2D video, unwraps continuous sagittal pitch modulo 180 degrees, resamples
by normalized clip duration (handling 24 fps video -> 30 fps `gem_soma` cleanly),
and injects `weapon_pitch_deg` into a `CanonicalMotion v3` `.npz` clip.

Architecture:
  - Zero `bpy` / `torch` / `cv2` dependencies (pure NumPy + `imageio.v3`).
  - Pluggable `WeaponTrackerRegistry` with built-in zero-DL `color_line` tracker
    tailored to Jet's high-contrast orange-tip wooden prop, extensible via
    `--plugin <module.py>` exporting `register(registry)` and selectable via `--tracker`.
  - Streams frames lazily (`imageio.v3.imiter`) so peak RAM stays `O(H * W)`.
  - Writes updated `CanonicalMotion v3` atomically (temp file + `os.replace`) and
    supports lifting legacy `v2` SMPL-H `.npz` clips seamlessly.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Sequence

import imageio.v3 as iio
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import motion_contract as mc
import motion_filters as mf

DEFAULT_TRACKER = "color_line"
VALID_FACING_MODES: tuple[str, ...] = ("left", "right")
VALID_INIT_SIGNS: tuple[str, ...] = ("forward", "backward")


@dataclass(frozen=True)
class WeaponAxisFrame:
    """Single-frame 2D weapon-axis observation (undirected modulo 180 deg)."""

    angle_mod180_deg: float  # NaN when undetected; otherwise in (-90, +90]
    confidence: float  # [0, 1]
    span_px: float = 0.0


@dataclass
class WeaponPriorResult:
    """Extracted video-rate 2D weapon sagittal pitch sequence & diagnostics."""

    weapon_pitch_deg: np.ndarray  # (T_video,) continuous unwrapped pitch in degrees
    confidence: np.ndarray  # (T_video,) per-frame [0, 1] tracker confidence
    raw_angle_mod180_deg: np.ndarray  # (T_video,) raw detected modulo-180 angle (NaN on miss)
    detected_frames: int
    total_frames: int
    video_fps: float
    tracker_name: str


WeaponTrackerFn = Callable[[np.ndarray, dict[str, Any]], WeaponAxisFrame]


def _validate_tracker_frame(res: Any, tracker_name: str) -> WeaponAxisFrame:
    if not isinstance(res, WeaponAxisFrame):
        raise TypeError(
            f"weapon tracker {tracker_name!r} must return WeaponAxisFrame, got {type(res).__name__}."
        )
    ang = float(res.angle_mod180_deg)
    conf = float(res.confidence)
    span = float(res.span_px)
    if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
        raise ValueError(f"weapon tracker {tracker_name!r} returned invalid confidence={conf!r} (expected [0, 1]).")
    if not math.isfinite(span) or span < 0.0:
        raise ValueError(f"weapon tracker {tracker_name!r} returned invalid span_px={span!r} (expected >= 0).")
    if not math.isnan(ang) and not math.isfinite(ang):
        raise ValueError(f"weapon tracker {tracker_name!r} returned non-finite angle_mod180_deg={ang!r}.")
    return WeaponAxisFrame(angle_mod180_deg=ang, confidence=conf, span_px=span)


def _track_frame_color_line(frame_rgb: np.ndarray, opts: dict[str, Any]) -> WeaponAxisFrame:
    """Zero-DL deterministic RANSAC + PCA line tracker for Jet's orange/wood rigid prop.

    Exploits Jet's studio visual contract: neutral cool-gray background + jet-black/cyan suit
    vs. high-saturation warm-orange/wood elongated linear shaft.
    """
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected RGB frame shape (H, W, >=3), got {arr.shape}.")

    ds = max(1, int(opts.get("downsample", 2)))
    facing = str(opts.get("facing", "left")).strip().lower()
    facing_sign = -1.0 if facing == "left" else +1.0
    rng: np.random.Generator = opts.get("_rng") or np.random.default_rng(int(opts.get("seed", 42)))

    f = arr[::ds, ::ds, :3].astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    sat_rb = (r - b) / np.maximum(r, 1.0)
    mask = (r > 90.0) & ((r - b) > 45.0) & (sat_rb > 0.42) & (r > g) & (g >= b) & (g < r * 0.78)
    ys, xs = np.where(mask)

    min_px = max(15, int(round(40.0 * (2.0 / ds) ** 2)))
    if len(xs) < min_px:
        return WeaponAxisFrame(angle_mod180_deg=float("nan"), confidence=0.0, span_px=0.0)

    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    max_sample = int(opts.get("ransac_sample_pts", 1500))
    if len(pts) > max_sample:
        idx = rng.choice(len(pts), max_sample, replace=False)
        sample_pts = pts[idx]
    else:
        sample_pts = pts

    n_iter = int(opts.get("ransac_iters", 120))
    scale = 2.0 / float(ds)
    min_pair_dist = 25.0 * scale
    inlier_thresh = 7.0 * scale
    refine_thresh = 8.0 * scale
    min_inliers = max(12, int(round(25.0 * scale * scale)))

    i1 = rng.integers(0, len(sample_pts), size=n_iter)
    i2 = rng.integers(0, len(sample_pts), size=n_iter)
    dvec = sample_pts[i2] - sample_pts[i1]
    dlen = np.linalg.norm(dvec, axis=1)
    valid_p = dlen > min_pair_dist
    if not np.any(valid_p):
        return WeaponAxisFrame(angle_mod180_deg=float("nan"), confidence=0.0, span_px=0.0)

    i1, dvec, dlen = i1[valid_p], dvec[valid_p], dlen[valid_p]
    u = dvec / dlen[:, None]
    nrm = np.column_stack([-u[:, 1], u[:, 0]])
    p0 = sample_pts[i1]
    c0 = np.sum(p0 * nrm, axis=1, keepdims=True)
    dists = np.abs(nrm @ sample_pts.T - c0)
    inliers = dists <= inlier_thresh
    proj = u @ sample_pts.T

    best_score = -1.0
    best_m = -1
    for m_i in range(len(i1)):
        inl = inliers[m_i]
        cnt = int(np.sum(inl))
        if cnt < min_inliers:
            continue
        pr = proj[m_i, inl]
        span = float(np.percentile(pr, 98) - np.percentile(pr, 2))
        score = span * math.sqrt(cnt)
        if score > best_score:
            best_score = score
            best_m = m_i
    if best_m < 0:
        return WeaponAxisFrame(angle_mod180_deg=float("nan"), confidence=0.0, span_px=0.0)

    c_best = float(np.sum(p0[best_m] * nrm[best_m]))
    all_inl = np.abs(pts @ nrm[best_m] - c_best) <= refine_thresh
    in_pts = pts[all_inl]
    if len(in_pts) < min_inliers:
        return WeaponAxisFrame(angle_mod180_deg=float("nan"), confidence=0.0, span_px=0.0)

    centered = in_pts - np.mean(in_pts, axis=0)
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    elong = float(svals[0] / max(svals[1], 1e-3))
    if elong < 4.0:
        return WeaponAxisFrame(angle_mod180_deg=float("nan"), confidence=0.0, span_px=0.0)

    proj_all = centered @ axis
    span_full_px = float((np.percentile(proj_all, 98) - np.percentile(proj_all, 2)) * ds)

    # Canonical sagittal coordinates: u_fwd > 0 along actor facing direction, u_up > 0 upward (-y in image)
    u_fwd = float(axis[0]) * facing_sign
    u_up = -float(axis[1])
    if u_fwd < 0.0:
        u_fwd, u_up = -u_fwd, -u_up
    angle_deg = math.degrees(math.atan2(u_up, u_fwd))
    conf = min(1.0, (elong / 15.0) * min(1.0, len(in_pts) / max(30.0, 300.0 * scale * scale)))
    return WeaponAxisFrame(angle_mod180_deg=angle_deg, confidence=conf, span_px=span_full_px)


class WeaponTrackerRegistry:
    """Stateless-per-run registry of 2D weapon-axis trackers, extensible via `--plugin`."""

    def __init__(self) -> None:
        self._trackers: dict[str, WeaponTrackerFn] = {}
        self._loaded_plugins: set[Path] = set()

    def register_tracker(self, name: str, fn: WeaponTrackerFn, *, overwrite: bool = False) -> None:
        key = str(name).strip()
        if not key:
            raise ValueError("weapon tracker name must be a non-empty string.")
        if not callable(fn):
            raise ValueError(f"weapon tracker {key!r} must be callable.")
        if key in self._trackers and not overwrite:
            raise ValueError(f"weapon tracker {key!r} is already registered (pass overwrite=True to replace).")
        self._trackers[key] = fn

    def get_tracker(self, name: str) -> WeaponTrackerFn:
        key = str(name).strip()
        if key not in self._trackers:
            avail = ", ".join(sorted(self._trackers))
            raise ValueError(f"Unknown weapon tracker={key!r}; available: [{avail}]")
        return self._trackers[key]

    def list_trackers(self) -> tuple[str, ...]:
        return tuple(self._trackers.keys())

    def load_plugin(self, plugin_path: str | Path) -> Path:
        p = Path(plugin_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"WeaponTracker plugin file not found: {p}")
        if p in self._loaded_plugins:
            return p
        mod_name = f"byomocap_weapon_tracker_{p.stem}_{abs(hash(str(p)))}"
        spec = importlib.util.spec_from_file_location(mod_name, p)
        if spec is None or spec.loader is None:
            raise ValueError(f"Could not create module spec for WeaponTracker plugin: {p}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
            register_fn = getattr(mod, "register", None)
            if not callable(register_fn):
                raise ValueError(f"WeaponTracker plugin {p} must define a callable `register(registry)` function.")
            register_fn(self)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
        self._loaded_plugins.add(p)
        return p


def create_default_tracker_registry(plugins: Sequence[str | Path] = ()) -> WeaponTrackerRegistry:
    """Create a fresh `WeaponTrackerRegistry` populated with built-ins and optional `--plugin` modules."""
    reg = WeaponTrackerRegistry()
    reg.register_tracker(DEFAULT_TRACKER, _track_frame_color_line)
    for plugin_path in plugins:
        if str(plugin_path).strip():
            reg.load_plugin(plugin_path)
    return reg


def unwrap_and_smooth_weapon_pitch(
    angles_mod180_deg: np.ndarray,
    confidences: np.ndarray,
    *,
    fps: float = 24.0,
    init_sign: str = "forward",
    smooth_tau_s: float = 0.04,
    pitch_offset_deg: float = 0.0,
    min_conf: float = 0.15,
    min_detect_ratio: float = 0.25,
) -> np.ndarray:
    """Unwrap modulo-180 angles continuously, interpolate gaps, and zero-phase smooth."""
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be finite and positive, got {fps!r}")
    if init_sign not in VALID_INIT_SIGNS:
        raise ValueError(f"init_sign must be one of {VALID_INIT_SIGNS}, got {init_sign!r}")
    if not math.isfinite(smooth_tau_s) or smooth_tau_s < 0.0:
        raise ValueError(f"smooth_tau_s must be finite and >= 0, got {smooth_tau_s!r}")
    if not math.isfinite(pitch_offset_deg):
        raise ValueError(f"pitch_offset_deg must be finite, got {pitch_offset_deg!r}")
    if not math.isfinite(min_detect_ratio) or not (0.0 < min_detect_ratio <= 1.0):
        raise ValueError(f"min_detect_ratio must be in (0, 1], got {min_detect_ratio!r}")

    ang = np.asarray(angles_mod180_deg, dtype=np.float64)
    conf = np.asarray(confidences, dtype=np.float64)
    if ang.ndim != 1 or conf.shape != ang.shape or len(ang) < 1:
        raise ValueError(f"Expected matching non-empty 1D arrays, got angles={ang.shape}, confidences={conf.shape}.")

    T = len(ang)
    valid = np.isfinite(ang) & np.isfinite(conf) & (conf >= float(min_conf))
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        raise RuntimeError("Weapon tracker detected 0 valid frames; cannot construct weapon_pitch_deg prior.")
    ratio = n_valid / float(T)
    if ratio < float(min_detect_ratio):
        raise RuntimeError(
            f"Weapon tracker detected only {n_valid}/{T} frames ({ratio:.1%}), "
            f"below min_detect_ratio={min_detect_ratio:.1%}."
        )

    idx_v = np.where(valid)[0]
    # Normalize each valid angle into (-90, +90] before 2x-angle unwrapping
    norm_deg = ((ang[idx_v] + 90.0) % 180.0) - 90.0
    rad2 = np.unwrap(2.0 * np.radians(norm_deg)) / 2.0
    unwrapped_valid = np.degrees(rad2)
    if init_sign == "backward":
        unwrapped_valid = unwrapped_valid + 180.0

    dense = np.interp(np.arange(T, dtype=np.float64), idx_v.astype(np.float64), unwrapped_valid)
    dense = dense + float(pitch_offset_deg)

    sigma_frames = float(smooth_tau_s) * float(fps)
    if sigma_frames > 0.05 and T >= 5:
        dense = mf.fixed_gaussian_smooth_1d(dense, sigma=sigma_frames)
    return dense.astype(np.float64)


def resample_prior_by_normalized_duration(values: np.ndarray, target_len: int) -> np.ndarray:
    """Resample a 1D prior `(T_src,)` to `(target_len,)` across normalized duration `[0, 1]`."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 1:
        raise ValueError(f"Expected non-empty 1D prior array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Prior array contains NaN or Inf values.")
    if target_len < 1:
        raise ValueError(f"target_len must be >= 1, got {target_len}.")
    if len(arr) == target_len:
        return arr.copy()
    if len(arr) == 1:
        return np.full(target_len, float(arr[0]), dtype=np.float64)
    src_u = np.linspace(0.0, 1.0, len(arr), dtype=np.float64)
    dst_u = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    return np.interp(dst_u, src_u, arr).astype(np.float64)


def extract_weapon_prior_from_frames(
    frames: Sequence[np.ndarray] | Any,
    *,
    fps: float = 24.0,
    tracker_name: str = DEFAULT_TRACKER,
    registry: WeaponTrackerRegistry | None = None,
    facing: str = "left",
    init_sign: str = "forward",
    smooth_tau_s: float = 0.04,
    pitch_offset_deg: float = 0.0,
    downsample: int = 2,
    min_detect_ratio: float = 0.25,
    seed: int = 42,
    extra_opts: dict[str, Any] | None = None,
) -> WeaponPriorResult:
    """Track weapon pitch across an iterable of RGB frames using a registered tracker."""
    if facing not in VALID_FACING_MODES:
        raise ValueError(f"facing must be one of {VALID_FACING_MODES}, got {facing!r}")
    reg = registry if registry is not None else create_default_tracker_registry()
    tracker_fn = reg.get_tracker(tracker_name)

    opts: dict[str, Any] = {
        "facing": facing,
        "downsample": max(1, int(downsample)),
        "seed": int(seed),
        "_rng": np.random.default_rng(int(seed)),
    }
    if extra_opts:
        opts.update(extra_opts)

    raw_angles: list[float] = []
    confs: list[float] = []
    for frame in frames:
        obs = _validate_tracker_frame(tracker_fn(frame, opts), tracker_name)
        raw_angles.append(obs.angle_mod180_deg)
        confs.append(obs.confidence)

    if not raw_angles:
        raise RuntimeError("Input video/frame stream yielded 0 frames.")

    raw_arr = np.asarray(raw_angles, dtype=np.float64)
    conf_arr = np.asarray(confs, dtype=np.float64)
    pitch_deg = unwrap_and_smooth_weapon_pitch(
        raw_arr,
        conf_arr,
        fps=fps,
        init_sign=init_sign,
        smooth_tau_s=smooth_tau_s,
        pitch_offset_deg=pitch_offset_deg,
        min_detect_ratio=min_detect_ratio,
    )
    detected = int(np.sum(np.isfinite(raw_arr) & (conf_arr >= 0.15)))
    return WeaponPriorResult(
        weapon_pitch_deg=pitch_deg,
        confidence=conf_arr,
        raw_angle_mod180_deg=raw_arr,
        detected_frames=detected,
        total_frames=len(raw_arr),
        video_fps=float(fps),
        tracker_name=tracker_name,
    )


def extract_weapon_prior_from_video(
    video_path: str | Path,
    **kwargs: Any,
) -> WeaponPriorResult:
    """Stream frames from `video_path` via `imageio.v3` and extract 2D weapon pitch prior."""
    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"Input video not found: {vp}")
    meta = iio.immeta(vp)
    fps = float(meta.get("fps") or kwargs.pop("fps", 24.0))
    kwargs.pop("fps", None)
    return extract_weapon_prior_from_frames(iio.imiter(vp), fps=fps, **kwargs)


def inject_weapon_pitch_into_motion(
    motion_npz: str | Path,
    weapon_pitch_deg: np.ndarray,
    out_npz: str | Path,
) -> tuple[Path, int]:
    """Resample `weapon_pitch_deg` to `motion.num_frames` and atomically write `CanonicalMotion v3`."""
    motion = mc.load_canonical_motion(motion_npz)
    resampled = resample_prior_by_normalized_duration(weapon_pitch_deg, motion.num_frames)
    motion.weapon_pitch_deg = resampled

    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.stem}_", suffix=".npz", dir=str(out_p.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        mc.save_canonical_motion_v3(motion, tmp_p)
        os.replace(tmp_p, out_p)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise
    return out_p, motion.num_frames


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Extract 2D weapon sagittal pitch prior from video and inject into CanonicalMotion v3."
    )
    ap.add_argument("--video", help="Input video path (e.g. 1080p Jet clip)")
    ap.add_argument("--motion-npz", help="Optional input CanonicalMotion v3 or legacy v2 .npz to inject prior into")
    ap.add_argument("--out-npz", help="Output CanonicalMotion v3 .npz path (required with --motion-npz)")
    ap.add_argument("--tracker", default=DEFAULT_TRACKER, help=f"Registered 2D weapon tracker (default: {DEFAULT_TRACKER})")
    ap.add_argument("--plugin", action="append", default=[], help="External tracker plugin .py defining register(registry)")
    ap.add_argument("--facing", default="left", choices=VALID_FACING_MODES, help="Actor facing direction in video (default: left)")
    ap.add_argument("--init-sign", default="forward", choices=VALID_INIT_SIGNS, help="Initial weapon tip sign on frame 0 (default: forward)")
    ap.add_argument("--pitch-offset-deg", type=float, default=0.0, help="Optional constant pitch calibration offset in degrees")
    ap.add_argument("--smooth-tau-s", type=float, default=0.04, help="Zero-phase smoothing time constant in seconds (default: 0.04)")
    ap.add_argument("--downsample", type=int, default=2, help="Spatial downsample factor for color_line (default: 2)")
    ap.add_argument("--min-detect-ratio", type=float, default=0.25, help="Minimum fraction of detected frames (default: 0.25)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    ap.add_argument("--json-out", help="Optional diagnostic JSON report output path")
    ap.add_argument("--list-trackers", action="store_true", help="List available 2D weapon trackers and exit")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    reg = create_default_tracker_registry(args.plugin)
    if args.list_trackers:
        print(json.dumps({"trackers": list(reg.list_trackers())}, indent=2))
        return 0

    if not args.video:
        raise SystemExit("--video is required unless --list-trackers is set.")
    if args.motion_npz and not args.out_npz:
        raise SystemExit("--out-npz is required when --motion-npz is provided.")

    res = extract_weapon_prior_from_video(
        args.video,
        tracker_name=args.tracker,
        registry=reg,
        facing=args.facing,
        init_sign=args.init_sign,
        smooth_tau_s=args.smooth_tau_s,
        pitch_offset_deg=args.pitch_offset_deg,
        downsample=args.downsample,
        min_detect_ratio=args.min_detect_ratio,
        seed=args.seed,
    )

    injected_frames: int | None = None
    out_npz_str = ""
    if args.motion_npz:
        out_p, injected_frames = inject_weapon_pitch_into_motion(
            args.motion_npz,
            res.weapon_pitch_deg,
            args.out_npz,
        )
        out_npz_str = str(out_p)

    report = {
        "tracker": res.tracker_name,
        "video": str(Path(args.video)),
        "video_fps": res.video_fps,
        "total_frames": res.total_frames,
        "detected_frames": res.detected_frames,
        "detect_ratio": round(res.detected_frames / max(res.total_frames, 1), 4),
        "mean_confidence": round(float(np.mean(res.confidence)), 4),
        "pitch_min_deg": round(float(np.min(res.weapon_pitch_deg)), 2),
        "pitch_max_deg": round(float(np.max(res.weapon_pitch_deg)), 2),
        "injected_frames": injected_frames,
        "out_npz": out_npz_str,
    }
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
