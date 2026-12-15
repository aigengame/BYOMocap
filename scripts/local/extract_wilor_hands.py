"""Pluggable Body+Hand 3D Motion Fusion Extractor (`extract_wilor_hands.py`).

Implements the two-pass (`1280 + 3D Wrist ROI`) WiLoR-mini hand-pose observation extractor
producing a hands/camera observation `.npz` fused into native `CanonicalMotion v3` by
`fuse_body_hands.py` (so alternative hand backends can drop in with zero Blender changes).

Upgrades (Adaptive High-Res & Wrist-ROI):
  - Zero-hardcode detector resolution: `--det-imgsz` accepts `"auto"` (stride-32 aligned
    to input video resolution within `[--det-imgsz-min, --det-imgsz-max]`) or an explicit
    integer (e.g. `1280`, `1920`), and can be loaded from `--config` (`configs/pipeline.example.yaml`).
  - Resolution-normalized `solvePnPRansac` reprojection gate (`max(12.0, pnp_err_ratio * H)`).
  - Optional Pass-2 GVHMR 3D wrist-projected native-resolution ROI cropping (`--wrist-roi`):
    projects GVHMR 3D wrists + forearm-to-palm offset into the full-res frame and runs
    local native-resolution YOLO (+ optional direct ViT fallback) on missed/low-conf frames,
    unlocking genuine 720p/1080p pixel detail without full-frame downscale loss.

Inputs:
  - `--video`: Studio video (e.g., `minimax_h3_leap_slam_35deg_1080p.mp4`)
  - `--gvhmr-npz`: GVHMR world-grounded 3D body NPZ (`*_gvhmr.npz`)
  - `--out-npz`: Unified full-body + hand NPZ (`*_fullbody.npz`)
  - `--out-qc`: 12-frame visual verification overlay strip PNG

Outputs added to `--out-npz` (in GVHMR gravity-aligned Y-up world coordinates):
  - `hand_conf`          (T, 2)       confidence for [L, R]
  - `hand_det_source`    (T, 2)       0=missed, 1=full_frame_yolo, 2=wrist_roi_yolo, 3=wrist_roi_direct_vit
  - `palm_normal_world`  (T, 2, 3)    unit vector pointing OUT of palm (+Y = PALM UP / 阳手, -Y = PALM DOWN / 阴手)
  - `thumb_axis_world`   (T, 2, 3)    unit vector from pinky-MCP to index-MCP (thumb side across grip)
  - `hand_fwd_world`     (T, 2, 3)    unit vector from wrist to middle-MCP
  - `hand_kp3d_cam`      (T, 2, 21, 3) raw WiLoR 21 keypoints in OpenCV cam space
  - `hand_pose_mano`     (T, 2, 15, 3) raw MANO 15 finger joint axis-angles
  - `finger_curl`        (T, 2, 5)    normalized [0..1] curl per finger [thumb, index, middle, ring, pinky]
  - `R_cam2world`        (3, 3)       solved static camera-to-world rotation matrix
  - `cam_K`              (3, 3)       solved static OpenCV pinhole intrinsics
  - `cam_R_w2c`          (3, 3)       solved static OpenCV world-to-camera rotation (`R_cam2world.T`)
  - `cam_t_w2c`          (3,)         solved static OpenCV world-to-camera translation in meters
  - `cam_wh`             (2,)         source video `[width, height]` in pixels
  - `pnp_median_err_px`  (1,)         median PnP reprojection error in pixels
  - `det_imgsz_used`     (1,)         effective Pass-1 YOLO imgsz used
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import tempfile
import types
from pathlib import Path

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

# 1) Compatibility shims for NumPy 2.x, PyTorch 2.6+ weights_only, and chumpy unpickling
import numpy as np
for _a, _v in (("bool", bool), ("int", int), ("float", float), ("complex", complex),
               ("object", object), ("str", str), ("unicode", str)):
    if not hasattr(np, _a):
        setattr(np, _a, _v)
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

# Lightweight chumpy stub so MANO_RIGHT.pkl loads without C++ chumpy!
if "chumpy" not in sys.modules:
    _ch = types.ModuleType("chumpy")
    _ch_re = types.ModuleType("chumpy.reordering")
    _ch_ch = types.ModuleType("chumpy.ch")

    class _ChStub:
        def __setstate__(self, state):
            if isinstance(state, dict) and "a" in state and "idxs" in state:
                a_arr = np.asarray(state["a"])
                self._arr = a_arr.ravel()[state["idxs"]].reshape(state["preferred_shape"])
            elif isinstance(state, dict) and "x" in state:
                self._arr = np.asarray(state["x"])
            else:
                self._arr = state

        def __array__(self, dtype=None):
            return np.asarray(self._arr, dtype=dtype)

        @property
        def r(self):
            return np.asarray(self._arr)

        def __getattr__(self, name):
            return getattr(np.asarray(self._arr), name)

        def __getitem__(self, idx):
            return np.asarray(self._arr)[idx]

        def __len__(self):
            return len(np.asarray(self._arr))

    _ch.Ch = _ChStub
    _ch_ch.Ch = _ChStub
    _ch_re.Select = _ChStub
    _ch.ch = _ch_ch
    _ch.reordering = _ch_re
    sys.modules["chumpy"] = _ch
    sys.modules["chumpy.ch"] = _ch_ch
    sys.modules["chumpy.reordering"] = _ch_re

import torch
_orig_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

import cv2
from scipy.ndimage import gaussian_filter1d
from PIL import Image, ImageDraw
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline

_WILOR_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _WILOR_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _WILOR_SCRIPT_DIR)

import contract_schemas as cs

# ---------------------------------------------------------------------------
# MANO / SMPL-H Topology & WiLoR Extraction Constants (Tier 1 / Tier 2)
# ---------------------------------------------------------------------------

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]
FINGER_KP_CHAINS: tuple[tuple[int, int, int, int], ...] = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)
MANO_KP_WRIST = 0
MANO_KP_INDEX_MCP = 5
MANO_KP_MIDDLE_MCP = 9
MANO_KP_PINKY_MCP = 17
MANO_NUM_KEYPOINTS = 21
MANO_NUM_HAND_POSE_JOINTS = 15
NUM_FINGERS = 5

SMPL_LEFT_ELBOW_IDX = 18
SMPL_RIGHT_ELBOW_IDX = 19
SMPL_LEFT_WRIST_IDX = 20
SMPL_RIGHT_WRIST_IDX = 21

VEC_NORM_EPS = 1e-6  # Unit-vector normalization floor
AA_NORM_EPS = 1e-8  # Axis-angle norm floor during temporal unwrapping
AA_JUMP_THRESH_RAD = 2.5  # Discontinuity threshold (rad) triggering 2*pi unwrap candidates
YOLO_DET_STRIDE = 32  # YOLO network input stride multiple
FINGER_CURL_OFFSET_DEG = 15.0  # Resting two-joint bend offset (deg) mapped to curl = 0.0
FINGER_CURL_SPAN_DEG = 145.0  # Full-flexion two-joint bend span (deg) mapped to curl = 1.0

PNP_MIN_REPROJ_THRESH_PX = 12.0  # Lower floor (px) on resolution-normalized PnP reprojection gate
PNP_FOCAL_MULT_CANDIDATES: tuple[float, ...] = (0.75, 0.90, 1.05, 1.20, 1.40, 1.70, 2.10)
PNP_RANSAC_ITERS = 400  # RANSAC iterations per focal-length hypothesis
PNP_MIN_INLIERS = 8  # Minimum PnP RANSAC inliers required for iterative refinement
PNP_MIN_UPRIGHT_DOT = 0.70  # Gravity consistency gate: cam -Y projected onto world +Y
PNP_MIN_HIGH_CONF_ANCHORS = 12  # Min high-confidence anchors before falling back to loose set

DEFAULT_DIR_SMOOTH_SIGMA = 1.5  # Default Gaussian smoothing sigma for interpolated hand axes
WORLD_DIR_SMOOTH_SIGMA = 1.6  # World-space hand direction temporal smoothing sigma
CURL_SMOOTH_SIGMA = 1.5  # Per-finger curl temporal smoothing sigma
MIN_SMOOTH_FRAMES = 5  # Minimum clip length required for Gaussian smoothing
FALLBACK_VIDEO_FPS = 24.0  # Fallback FPS if OpenCV container reports 0
ROI_VALID_CONF_MARGIN = 1e-4  # Margin below roi_det_conf so Pass-2 ROI detections count as valid
PROGRESS_LOG_INTERVAL = 20  # Frame logging cadence during Pass-1 full-frame detection

PASS2_MIN_HAND_SPAN_PX = 8.0  # Minimum Pass-1 2D keypoint span (px) counted in median hand size
PASS2_FALLBACK_HAND_HEIGHT_RATIO = 0.08  # Fallback hand size as fraction of frame height
PASS2_MAX_CENTER_ROI_RATIO = 0.36  # Max candidate bbox offset as fraction of ROI window size
PASS2_MAX_CENTER_HAND_MULT = 1.35  # Max candidate bbox offset as multiple of median hand size
PASS2_FOREARM_TO_PALM_RATIO = 0.30  # Forearm-vector extrapolation ratio from wrist to palm center
PASS2_FRAME_MARGIN_MIN = -0.1  # Normalized off-screen margin lower bound for ROI skip
PASS2_FRAME_MARGIN_MAX = 1.1  # Normalized off-screen margin upper bound for ROI skip
PASS2_OVERRIDE_DIST_RATIO = 0.90  # Opposite-hand class override distance margin vs other wrist
PASS2_OVERRIDE_CONF_SCALE = 0.90  # Confidence discount applied to opposite-hand override detections
PASS2_DIRECT_VIT_MIN_HALF_PX = 32.0  # Minimum synthesized half-box size (px) for direct ViT fallback
PASS2_DIRECT_VIT_HAND_HALF_SCALE = 0.72  # Synthesized half-box scale relative to median hand size
PASS2_DIRECT_VIT_CONF_BOOST = 0.05  # Confidence offset above valid_conf for direct ViT fallback
PASS2_DIRECT_VIT_CONF_FLOOR = 0.28  # Minimum confidence assigned to direct ViT fallback predictions

DIAG_CHECK_FRAMES: tuple[int, ...] = (0, 10, 20, 30, 45, 60)  # Sample frame indices for grip diagnostics
PALM_UP_DOWN_Y_THRESH = 0.15  # World-Y palm-normal threshold for Yin/Yang diagnostic label
RATIO_TO_PERCENT = 100.0  # Ratio to percentage conversion factor
BYTES_PER_KB = 1024  # Bytes per kilobyte for log output

# 12-frame visual QC strip layout & drawing constants
QC_STRIP_NUM_FRAMES = 12
QC_STRIP_LAST_INDEX = QC_STRIP_NUM_FRAMES - 1
QC_STRIP_TILE_W = 480
QC_STRIP_HEADER_H = 26
QC_STRIP_REF_HEIGHT = 544.0
QC_STRIP_WRIST_RAD_MIN = 6
QC_STRIP_WRIST_RAD_BASE = 8.0
QC_STRIP_PALM_ARROW_BASE = 55.0
QC_STRIP_THUMB_ARROW_BASE = 45.0
QC_STRIP_ARROW_TIP_RATIO = 0.3
QC_STRIP_TEXT_PAD_X = 6
QC_STRIP_TEXT_PAD_Y = 5
QC_STRIP_BG_RGB: tuple[int, int, int] = (18, 20, 24)
QC_STRIP_TEXT_RGB: tuple[int, int, int] = (235, 245, 255)
QC_COLOR_WRIST_L_BGR: tuple[int, int, int] = (255, 160, 0)
QC_COLOR_WRIST_R_BGR: tuple[int, int, int] = (255, 80, 0)
QC_COLOR_SKEL_L_BGR: tuple[int, int, int] = (220, 80, 255)
QC_COLOR_SKEL_R_BGR: tuple[int, int, int] = (0, 230, 255)
QC_COLOR_PALM_ARROW_BGR: tuple[int, int, int] = (40, 255, 60)
QC_COLOR_THUMB_ARROW_BGR: tuple[int, int, int] = (255, 255, 0)

_DEFAULT_WILOR_CFG = cs.WiLoRHandsConfig()


def unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > VEC_NORM_EPS else fallback.copy()


def ceil_stride(val: int, stride: int = YOLO_DET_STRIDE) -> int:
    return max(stride, int(math.ceil(val / float(stride))) * stride)


def resolve_det_imgsz(
    img_w: int,
    img_h: int,
    spec: str | int,
    min_sz: int = _DEFAULT_WILOR_CFG.det_imgsz_min,
    max_sz: int = _DEFAULT_WILOR_CFG.det_imgsz_max,
    scale: float = _DEFAULT_WILOR_CFG.det_imgsz_scale,
    stride: int = YOLO_DET_STRIDE,
) -> int:
    """Resolve YOLO detector imgsz adaptively from frame dimensions or explicit config value."""
    s = str(spec).strip().lower()
    if s in cs.VALID_DET_IMGSZ_AUTO_SPECS:
        raw = int(round(max(img_w, img_h) * float(scale)))
        clamped = max(int(min_sz), min(int(max_sz), raw))
        return ceil_stride(clamped, stride)
    return ceil_stride(int(float(s)), stride)


def load_wilor_config(config_path: str | None) -> dict:
    """Load and validate `wilor_hands` settings through `contract_schemas.WiLoRHandsConfig`."""
    if not config_path:
        return cs.WiLoRHandsConfig().to_dict()
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        try:
            import yaml
            raw = yaml.safe_load(text) or {}
        except ImportError:
            # Minimal fallback parser for simple key: value YAML under `wilor_hands:`
            raw = {}
            in_sec = False
            sec = {}
            for line in text.splitlines():
                stripped = line.split("#", 1)[0].rstrip()
                if not stripped:
                    continue
                if not line.startswith(" ") and stripped.endswith(":"):
                    in_sec = (stripped[:-1].strip() == "wilor_hands")
                    continue
                if in_sec and ":" in stripped:
                    k, v = [x.strip() for x in stripped.split(":", 1)]
                    v_unq = v.strip('"').strip("'")
                    if v_unq.lower() in ("true", "false"):
                        sec[k] = (v_unq.lower() == "true")
                    else:
                        try:
                            sec[k] = int(v_unq) if v_unq.isdigit() else float(v_unq)
                        except ValueError:
                            sec[k] = v_unq
            raw = {"wilor_hands": sec}
    section = raw.get("wilor_hands", raw) if isinstance(raw, dict) else None
    if section is None:
        return cs.WiLoRHandsConfig().to_dict()
    if not isinstance(section, dict):
        raise ValueError(f"Expected mapping under `wilor_hands` in {p}, got {type(section).__name__}")
    return cs.WiLoRHandsConfig.from_dict(section).to_dict()


def compute_hand_frame_cam(kp3d: np.ndarray, is_right: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact anatomical hand vectors from 21 OpenPose/MANO 3D keypoints in OpenCV cam space."""
    w = kp3d[MANO_KP_WRIST]
    hand_fwd = unit(kp3d[MANO_KP_MIDDLE_MCP] - w, np.array([0.0, -1.0, 0.0]))
    thumb_side = unit(
        kp3d[MANO_KP_INDEX_MCP] - kp3d[MANO_KP_PINKY_MCP],
        np.array([1.0 if is_right else -1.0, 0.0, 0.0]),
    )
    # OpenCV cam (+X right, +Y down, +Z into scene):
    # Right hand fingers UP (0,-1,0), palm facing cam (0,0,-1) => thumb_side=(+1,0,0) => cross(thumb_side, hand_fwd) = (0,0,-1)!
    # Left  hand fingers UP (0,-1,0), palm facing cam (0,0,-1) => thumb_side=(-1,0,0) => cross(hand_fwd, thumb_side) = (0,0,-1)!
    if is_right:
        palm_n = unit(np.cross(thumb_side, hand_fwd), np.array([0.0, 0.0, -1.0]))
    else:
        palm_n = unit(np.cross(hand_fwd, thumb_side), np.array([0.0, 0.0, -1.0]))

    # Measure normalized finger curl [0=straight, 1=tight fist] from 3D bone bend angles
    curls = np.zeros(NUM_FINGERS, dtype=np.float32)
    for fi, (a, b, c, d) in enumerate(FINGER_KP_CHAINS):
        v1 = unit(kp3d[b] - kp3d[a], hand_fwd)
        v2 = unit(kp3d[c] - kp3d[b], hand_fwd)
        v3 = unit(kp3d[d] - kp3d[c], hand_fwd)
        ang1 = np.degrees(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0)))
        ang2 = np.degrees(np.arccos(np.clip(np.dot(v2, v3), -1.0, 1.0)))
        # Straight ~ 10 deg total bend, tight staff grip ~ 150 deg total bend
        curls[fi] = float(np.clip((ang1 + ang2 - FINGER_CURL_OFFSET_DEG) / FINGER_CURL_SPAN_DEG, 0.0, 1.0))
    return palm_n, thumb_side, hand_fwd, curls


def solve_static_cam2world(
    pts_3d_world: np.ndarray,
    pts_2d_img: np.ndarray,
    img_w: int,
    img_h: int,
    pnp_err_ratio: float = _DEFAULT_WILOR_CFG.pnp_err_ratio,
):
    """Solve static tripod camera extrinsics R_cam2world via multi-focal solvePnPRansac."""
    reproj_thresh = max(PNP_MIN_REPROJ_THRESH_PX, float(pnp_err_ratio) * float(img_h))
    best = None
    for f_mult in PNP_FOCAL_MULT_CANDIDATES:
        f = max(img_w, img_h) * f_mult
        K = np.array([[f, 0.0, img_w * 0.5], [0.0, f, img_h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts_3d_world.astype(np.float64), pts_2d_img.astype(np.float64), K, None,
            iterationsCount=PNP_RANSAC_ITERS, reprojectionError=reproj_thresh, flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < PNP_MIN_INLIERS:
            continue
        ok2, rvec, tvec = cv2.solvePnP(
            pts_3d_world[inliers[:, 0]].astype(np.float64),
            pts_2d_img[inliers[:, 0]].astype(np.float64),
            K, None, rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        proj, _ = cv2.projectPoints(pts_3d_world.astype(np.float64), rvec, tvec, K, None)
        err = float(np.median(np.linalg.norm(proj.reshape(-1, 2) - pts_2d_img, axis=1)))
        R_w2c, _ = cv2.Rodrigues(rvec)
        R_c2w = R_w2c.T
        up_world = R_c2w @ np.array([0.0, -1.0, 0.0])
        # Enforce gravity-consistent upright camera (cam -Y must map to world +Y!)
        if up_world[1] < PNP_MIN_UPRIGHT_DOT:
            continue
        if best is None or err < best[0]:
            best = (err, R_c2w, R_w2c, rvec, tvec, K, len(inliers))
    assert best is not None, "solvePnP failed to find upright static camera!"
    err, R_c2w, R_w2c, rvec, tvec, K, n_in = best
    up_w = R_c2w @ np.array([0.0, -1.0, 0.0])
    fwd_w = R_c2w @ np.array([0.0, 0.0, 1.0])
    print(
        f"[CAM-SOLVE] PnP median_err={err:.2f}px ({err / img_h * RATIO_TO_PERCENT:.2f}%H, thresh={reproj_thresh:.1f}px, "
        f"{n_in}/{len(pts_3d_world)} inliers), cam_up->world={np.round(up_w, 3)}, cam_fwd->world={np.round(fwd_w, 3)}",
        flush=True,
    )
    return R_c2w, rvec, tvec, K, err


def interpolate_and_smooth_dirs(
    dirs: np.ndarray,
    conf: np.ndarray,
    valid_thresh: float = _DEFAULT_WILOR_CFG.valid_conf,
    sigma: float = DEFAULT_DIR_SMOOTH_SIGMA,
) -> np.ndarray:
    """Fill low-confidence/occluded frames cleanly via linear interpolation + Gaussian smooth."""
    T = len(dirs)
    out = dirs.copy()
    valid = np.where(conf > valid_thresh)[0]
    if len(valid) == 0:
        return out
    for t in range(T):
        if conf[t] <= valid_thresh:
            idx = np.searchsorted(valid, t)
            if idx == 0:
                out[t] = dirs[valid[0]]
            elif idx >= len(valid):
                out[t] = dirs[valid[-1]]
            else:
                t0, t1 = valid[idx - 1], valid[idx]
                a = (t - t0) / max(1, t1 - t0)
                out[t] = unit((1.0 - a) * dirs[t0] + a * dirs[t1], dirs[t0])
    if sigma > 0.0 and T >= MIN_SMOOTH_FRAMES:
        out = gaussian_filter1d(out, sigma=sigma, axis=0, mode="nearest")
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        out = np.divide(out, np.maximum(norms, VEC_NORM_EPS))
    return out


def project_point_2d(pt3d: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray) -> np.ndarray:
    pj, _ = cv2.projectPoints(pt3d.reshape(1, 1, 3).astype(np.float64), rvec, tvec, K, None)
    return pj.reshape(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--gvhmr-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-qc", required=True)
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "wilor_cache"))
    ap.add_argument("--config", default=None, help="Optional YAML/JSON config (reads `wilor_hands` section)")
    ap.add_argument("--det-imgsz", default=None, help="'auto' (adaptive to video res) or explicit integer (e.g. 1280, 1920)")
    ap.add_argument("--det-imgsz-min", type=int, default=None)
    ap.add_argument("--det-imgsz-max", type=int, default=None)
    ap.add_argument("--det-imgsz-scale", type=float, default=None)
    ap.add_argument("--det-conf", type=float, default=None)
    ap.add_argument("--valid-conf", type=float, default=None)
    ap.add_argument("--pnp-conf-min", type=float, default=None)
    ap.add_argument("--pnp-err-ratio", type=float, default=None)
    ap.add_argument("--wrist-roi", choices=tuple(sorted(cs.VALID_WRIST_ROI_MODES)), default=None)
    ap.add_argument("--roi-trigger-conf", type=float, default=None)
    ap.add_argument("--roi-size-ratio", type=float, default=None)
    ap.add_argument("--roi-min-px", type=int, default=None)
    ap.add_argument("--roi-max-px", type=int, default=None)
    ap.add_argument("--roi-det-conf", type=float, default=None)
    ap.add_argument("--roi-allow-handedness-override", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--roi-direct-vit-fallback", action=argparse.BooleanOptionalAction, default=None)
    args = ap.parse_args()

    cfg = load_wilor_config(args.config)
    for k in (
        "det_imgsz", "det_imgsz_min", "det_imgsz_max", "det_imgsz_scale",
        "det_conf", "valid_conf", "pnp_conf_min", "pnp_err_ratio",
        "wrist_roi", "roi_trigger_conf", "roi_size_ratio", "roi_min_px", "roi_max_px",
        "roi_det_conf", "roi_allow_handedness_override", "roi_direct_vit_fallback",
    ):
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v
    wilor_cfg = cs.WiLoRHandsConfig.from_dict(cfg)
    cfg = wilor_cfg.to_dict()

    gv = dict(np.load(args.gvhmr_npz))
    joints_3d = np.asarray(gv["joints_3d"], dtype=np.float32)  # (T_gv, 24+, 3)

    cap = cv2.VideoCapture(args.video)
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or FALLBACK_VIDEO_FPS)
    frames_bgr = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_bgr.append(fr)
    cap.release()
    T = len(frames_bgr)
    assert T > 0, f"No frames decoded from {args.video}"
    H, W = frames_bgr[0].shape[:2]

    # Resample body prior arrays to exact video frame count T if FlowHMR/GVHMR fps differed
    if len(joints_3d) == 0:
        raise ValueError(f"Empty joints_3d in {args.gvhmr_npz}")
    if len(joints_3d) != T:
        t_src = len(joints_3d)
        xs = np.linspace(0.0, max(t_src - 1.0, 0.0), T)
        x0 = np.floor(xs).astype(np.int64)
        x1 = np.minimum(x0 + 1, t_src - 1)
        alpha = (xs - x0).astype(np.float32)

        def _unwrap_aa(aa: np.ndarray) -> np.ndarray:
            out = aa.astype(np.float64).copy()
            for ti in range(1, len(out)):
                v0, v1 = out[ti - 1], out[ti]
                n1 = float(np.linalg.norm(v1))
                if n1 < AA_NORM_EPS:
                    continue
                if np.linalg.norm(v1 - v0) > AA_JUMP_THRESH_RAD:
                    axis = v1 / n1
                    cands = [v1, (n1 - 2.0 * np.pi) * axis, (n1 + 2.0 * np.pi) * axis]
                    out[ti] = min(cands, key=lambda c: float(np.linalg.norm(c - v0)))
            return out.astype(np.float32)

        def _lin_resamp(arr: np.ndarray, is_axis_angle: bool = False) -> np.ndarray:
            a = arr.astype(np.float32)
            if is_axis_angle and t_src > 1 and a.shape[-1] % 3 == 0:
                orig_shape = a.shape
                aa = a.reshape(t_src, -1, 3)
                for ji in range(aa.shape[1]):
                    aa[:, ji] = _unwrap_aa(aa[:, ji])
                a = aa.reshape(orig_shape)
            flat = a.reshape(t_src, -1)
            out = flat[x0] * (1.0 - alpha[:, None]) + flat[x1] * alpha[:, None]
            return out.reshape((T,) + arr.shape[1:])

        print(f"[RESAMPLE] Aligning body prior {t_src}f -> video {T}f ({vid_fps:.2f}fps)", flush=True)
        joints_3d = _lin_resamp(joints_3d)
        gv["joints_3d"] = joints_3d
        aa_keys = {"global_orient", "body_pose", "poses", "hand_pose_l", "hand_pose_r"}
        for key in ("global_orient", "body_pose", "transl", "trans", "poses", "betas", "hand_pose_l", "hand_pose_r"):
            if key in gv and np.asarray(gv[key]).ndim >= 1 and len(gv[key]) == t_src:
                gv[key] = _lin_resamp(np.asarray(gv[key]), is_axis_angle=(key in aa_keys))
    gv["fps"] = np.array([vid_fps], dtype=np.float32)

    det_imgsz = resolve_det_imgsz(
        W, H,
        spec=wilor_cfg.det_imgsz,
        min_sz=wilor_cfg.det_imgsz_min,
        max_sz=wilor_cfg.det_imgsz_max,
        scale=wilor_cfg.det_imgsz_scale,
    )
    det_conf = wilor_cfg.det_conf
    roi_det_conf = wilor_cfg.roi_det_conf
    wrist_roi_mode = wilor_cfg.wrist_roi
    valid_conf = wilor_cfg.valid_conf
    if wrist_roi_mode != "off":
        valid_conf = min(valid_conf, roi_det_conf - ROI_VALID_CONF_MARGIN)

    print(
        f"[VIDEO] Loaded {T} frames ({W}x{H}) matching GVHMR T={len(joints_3d)} | "
        f"det_imgsz={det_imgsz} (spec={wilor_cfg.det_imgsz}), det_conf={det_conf:.2f}, "
        f"wrist_roi={wrist_roi_mode}, roi_det_conf={roi_det_conf:.2f}, direct_vit={wilor_cfg.roi_direct_vit_fallback}",
        flush=True,
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[WILOR] Initializing WiLoR-mini on device={device} (cache={args.cache_dir})...", flush=True)
    pipe = WiLorHandPose3dEstimationPipeline(
        device=device, dtype=torch.float32, verbose=False, wilor_pretrained_dir=args.cache_dir,
    )

    # Buffers: index 0 = Left hand, index 1 = Right hand
    hand_conf = np.zeros((T, 2), dtype=np.float32)
    hand_det_source = np.zeros((T, 2), dtype=np.int32)  # 0=miss, 1=full_yolo, 2=roi_yolo, 3=roi_direct_vit
    palm_cam = np.zeros((T, 2, 3), dtype=np.float32)
    thumb_cam = np.zeros((T, 2, 3), dtype=np.float32)
    fwd_cam = np.zeros((T, 2, 3), dtype=np.float32)
    kp3d_cam = np.zeros((T, 2, MANO_NUM_KEYPOINTS, 3), dtype=np.float32)
    kp2d_img = np.zeros((T, 2, MANO_NUM_KEYPOINTS, 2), dtype=np.float32)
    hand_pose_mano = np.zeros((T, 2, MANO_NUM_HAND_POSE_JOINTS, 3), dtype=np.float32)
    finger_curl = np.zeros((T, 2, NUM_FINGERS), dtype=np.float32)

    pts_3d_pnp = []
    pts_2d_pnp = []
    pts_3d_pnp_loose = []
    pts_2d_pnp_loose = []

    frames_rgb = [cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) for fr in frames_bgr[:T]]

    # ---------------- PASS 1: Adaptive-imgsz Full-Frame Detection ----------------
    for t in range(T):
        img_rgb = frames_rgb[t]
        dets = pipe.hand_detector(img_rgb, conf=det_conf, imgsz=det_imgsz, verbose=False)[0]
        if len(dets) == 0:
            continue
        best_by_side = {}
        for det in dets:
            b = det.boxes.data.cpu().detach().squeeze().numpy()
            if b.ndim == 0:
                continue
            cls_r = int(round(float(det.boxes.cls.cpu().detach().squeeze().item())))
            cf = float(det.boxes.conf.cpu().detach().squeeze().item())
            if cls_r not in best_by_side or cf > best_by_side[cls_r][0]:
                best_by_side[cls_r] = (cf, b[:4].tolist())
        if not best_by_side:
            continue
        bboxes = np.array([v[1] for v in best_by_side.values()], dtype=np.float32)
        is_rights = [k for k in best_by_side.keys()]
        confs = [v[0] for v in best_by_side.values()]
        preds = pipe.predict_with_bboxes(img_rgb, bboxes, is_rights)
        for pred, cf in zip(preds, confs):
            side_i = int(round(pred["is_right"]))  # 0=L, 1=R
            wp = pred["wilor_preds"]
            k3 = wp["pred_keypoints_3d"][0]   # (21, 3)
            k2 = wp["pred_keypoints_2d"][0]   # (21, 2)
            hp = wp["hand_pose"][0]           # (15, 3)
            pn, ts, hf, fc = compute_hand_frame_cam(k3, is_right=(side_i == 1))
            hand_conf[t, side_i] = cf
            hand_det_source[t, side_i] = 1
            palm_cam[t, side_i] = pn
            thumb_cam[t, side_i] = ts
            fwd_cam[t, side_i] = hf
            kp3d_cam[t, side_i] = k3
            kp2d_img[t, side_i] = k2
            hand_pose_mano[t, side_i] = hp
            finger_curl[t, side_i] = fc

            gv_j = SMPL_LEFT_WRIST_IDX if side_i == 0 else SMPL_RIGHT_WRIST_IDX
            if cf >= wilor_cfg.pnp_conf_min:
                pts_3d_pnp.append(joints_3d[t, gv_j])
                pts_2d_pnp.append(k2[0])
            pts_3d_pnp_loose.append(joints_3d[t, gv_j])
            pts_2d_pnp_loose.append(k2[0])

        if (t + 1) % PROGRESS_LOG_INTERVAL == 0 or t == T - 1:
            print(
                f"  [PASS1 imgsz={det_imgsz}] frame {t + 1}/{T} "
                f"(det L={int((hand_conf[:t + 1, 0] > valid_conf).sum())}, R={int((hand_conf[:t + 1, 1] > valid_conf).sum())})",
                flush=True,
            )

    p1_l = int((hand_conf[:, 0] > valid_conf).sum())
    p1_r = int((hand_conf[:, 1] > valid_conf).sum())
    print(f"[PASS1] Summary: Left={p1_l}/{T}, Right={p1_r}/{T} (PnP anchors={len(pts_3d_pnp)})", flush=True)

    # Solve exact static camera extrinsics R_cam2world
    use_3d = np.array(pts_3d_pnp) if len(pts_3d_pnp) >= PNP_MIN_HIGH_CONF_ANCHORS else np.array(pts_3d_pnp_loose)
    use_2d = np.array(pts_2d_pnp) if len(pts_2d_pnp) >= PNP_MIN_HIGH_CONF_ANCHORS else np.array(pts_2d_pnp_loose)
    R_c2w, rvec, tvec, K, pnp_err_px = solve_static_cam2world(
        use_3d, use_2d, W, H, pnp_err_ratio=wilor_cfg.pnp_err_ratio,
    )

    # ---------------- PASS 2: GVHMR 3D Wrist-Projected Native-Res ROI ----------------
    roi_yolo_added = [0, 0]
    roi_vit_added = [0, 0]
    if wrist_roi_mode != "off":
        roi_px = int(
            round(max(wilor_cfg.roi_min_px, min(wilor_cfg.roi_max_px, H * wilor_cfg.roi_size_ratio)))
        )
        roi_imgsz = ceil_stride(roi_px, YOLO_DET_STRIDE)
        roi_trigger = wilor_cfg.roi_trigger_conf
        allow_override = wilor_cfg.roi_allow_handedness_override
        direct_vit = wilor_cfg.roi_direct_vit_fallback
        print(
            f"[PASS2 WRIST-ROI] mode={wrist_roi_mode}, roi_px={roi_px}, roi_imgsz={roi_imgsz}, "
            f"trigger_conf<{roi_trigger:.2f}, roi_det_conf={roi_det_conf:.2f}, override={allow_override}, direct_vit={direct_vit}",
            flush=True,
        )

        # Estimate typical pixel hand box size from Pass-1 detections for direct-ViT fallback (or spatial gating)
        p1_diag = []
        for t in range(T):
            for s in (0, 1):
                if hand_det_source[t, s] == 1:
                    k2 = kp2d_img[t, s]
                    span = max(float(k2[:, 0].max() - k2[:, 0].min()), float(k2[:, 1].max() - k2[:, 1].min()))
                    if span > PASS2_MIN_HAND_SPAN_PX:
                        p1_diag.append(span)
        med_hand_px = float(np.median(p1_diag)) if p1_diag else float(PASS2_FALLBACK_HAND_HEIGHT_RATIO * H)
        max_center_dist = max(PASS2_MAX_CENTER_ROI_RATIO * roi_px, PASS2_MAX_CENTER_HAND_MULT * med_hand_px)

        for t in range(T):
            img_rgb = frames_rgb[t]
            # Project both wrists and estimated palm centers once per frame
            w_2d = {}
            hc_2d = {}
            for s_i, (j_w, j_e) in (
                (0, (SMPL_LEFT_WRIST_IDX, SMPL_LEFT_ELBOW_IDX)),
                (1, (SMPL_RIGHT_WRIST_IDX, SMPL_RIGHT_ELBOW_IDX)),
            ):
                pw = joints_3d[t, j_w]
                pe = joints_3d[t, j_e]
                ph = pw + PASS2_FOREARM_TO_PALM_RATIO * (pw - pe)
                w_2d[s_i] = project_point_2d(pw, rvec, tvec, K)
                hc_2d[s_i] = project_point_2d(ph, rvec, tvec, K)

            for s_i in (0, 1):
                if wrist_roi_mode == "fallback" and hand_conf[t, s_i] >= roi_trigger:
                    continue
                other_i = 1 - s_i
                cx, cy = float(hc_2d[s_i][0]), float(hc_2d[s_i][1])
                if not (
                    PASS2_FRAME_MARGIN_MIN * W <= cx <= PASS2_FRAME_MARGIN_MAX * W
                    and PASS2_FRAME_MARGIN_MIN * H <= cy <= PASS2_FRAME_MARGIN_MAX * H
                ):
                    continue
                half = roi_px // 2
                x0 = max(0, min(W - roi_px, int(round(cx - half))))
                y0 = max(0, min(H - roi_px, int(round(cy - half))))
                x1 = min(W, x0 + roi_px)
                y1 = min(H, y0 + roi_px)
                crop_rgb = img_rgb[y0:y1, x0:x1]
                if crop_rgb.size == 0:
                    continue

                dets = pipe.hand_detector(crop_rgb, conf=roi_det_conf, imgsz=roi_imgsz, verbose=False)[0]
                chosen_box = None
                chosen_cf = 0.0
                if len(dets) > 0:
                    same_cands = []
                    any_cands = []
                    for det in dets:
                        b = det.boxes.data.cpu().detach().squeeze().numpy()
                        if b.ndim == 0:
                            continue
                        cls_r = int(round(float(det.boxes.cls.cpu().detach().squeeze().item())))
                        cf = float(det.boxes.conf.cpu().detach().squeeze().item())
                        fb = np.array([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], dtype=np.float32)
                        bc = np.array([0.5 * (fb[0] + fb[2]), 0.5 * (fb[1] + fb[3])], dtype=np.float64)
                        d_self = float(np.linalg.norm(bc - hc_2d[s_i]))
                        d_other = float(np.linalg.norm(bc - hc_2d[other_i]))
                        if d_self > max_center_dist:
                            continue
                        if cls_r == s_i:
                            same_cands.append((cf, -d_self, fb))
                        elif allow_override and d_self <= d_other * PASS2_OVERRIDE_DIST_RATIO:
                            # Inverted overhead fists can trigger YOLO's opposite-hand class; accept if clearly closer to target wrist
                            any_cands.append((cf * PASS2_OVERRIDE_CONF_SCALE, -d_self, fb))
                    if same_cands:
                        same_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                        chosen_cf, _, chosen_box = same_cands[0]
                    elif any_cands:
                        any_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                        chosen_cf, _, chosen_box = any_cands[0]

                src_code = 0
                if chosen_box is not None and chosen_cf > hand_conf[t, s_i]:
                    src_code = 2
                elif direct_vit and hand_conf[t, s_i] <= valid_conf:
                    # Synthesize tight bbox directly around projected GVHMR palm center for WiLoR ViT inference
                    box_half = max(PASS2_DIRECT_VIT_MIN_HALF_PX, PASS2_DIRECT_VIT_HAND_HALF_SCALE * med_hand_px)
                    chosen_box = np.array([
                        max(0.0, cx - box_half), max(0.0, cy - box_half),
                        min(float(W - 1), cx + box_half), min(float(H - 1), cy + box_half),
                    ], dtype=np.float32)
                    chosen_cf = max(valid_conf + PASS2_DIRECT_VIT_CONF_BOOST, PASS2_DIRECT_VIT_CONF_FLOOR)
                    src_code = 3

                if src_code > 0 and chosen_box is not None:
                    preds = pipe.predict_with_bboxes(img_rgb, np.array([chosen_box], dtype=np.float32), [s_i])
                    if preds:
                        pred = preds[0]
                        wp = pred["wilor_preds"]
                        k3 = wp["pred_keypoints_3d"][0]
                        k2 = wp["pred_keypoints_2d"][0]
                        hp = wp["hand_pose"][0]
                        pn, ts, hf, fc = compute_hand_frame_cam(k3, is_right=(s_i == 1))
                        hand_conf[t, s_i] = chosen_cf
                        hand_det_source[t, s_i] = src_code
                        palm_cam[t, s_i] = pn
                        thumb_cam[t, s_i] = ts
                        fwd_cam[t, s_i] = hf
                        kp3d_cam[t, s_i] = k3
                        kp2d_img[t, s_i] = k2
                        hand_pose_mano[t, s_i] = hp
                        finger_curl[t, s_i] = fc
                        if src_code == 2:
                            roi_yolo_added[s_i] += 1
                        else:
                            roi_vit_added[s_i] += 1

        print(
            f"[PASS2 WRIST-ROI] Added/upgraded: YOLO_ROI=(L:{roi_yolo_added[0]}, R:{roi_yolo_added[1]}), "
            f"DIRECT_VIT=(L:{roi_vit_added[0]}, R:{roi_vit_added[1]})",
            flush=True,
        )

    tot_l = int((hand_conf[:, 0] > valid_conf).sum())
    tot_r = int((hand_conf[:, 1] > valid_conf).sum())
    print(f"[WILOR] Final detection summary: Left={tot_l}/{T}, Right={tot_r}/{T} (valid_conf>{valid_conf:.2f})", flush=True)

    # Transform to GVHMR gravity-aligned world space & fill/smooth occluded frames
    palm_world = np.zeros_like(palm_cam)
    thumb_world = np.zeros_like(thumb_cam)
    fwd_world = np.zeros_like(fwd_cam)
    for s in (0, 1):
        for t in range(T):
            if hand_conf[t, s] > valid_conf:
                palm_world[t, s] = unit(R_c2w @ palm_cam[t, s], np.array([0.0, 1.0, 0.0]))
                thumb_world[t, s] = unit(R_c2w @ thumb_cam[t, s], np.array([1.0, 0.0, 0.0]))
                fwd_world[t, s] = unit(R_c2w @ fwd_cam[t, s], np.array([0.0, 0.0, 1.0]))
        palm_world[:, s] = interpolate_and_smooth_dirs(
            palm_world[:, s], hand_conf[:, s], valid_thresh=valid_conf, sigma=WORLD_DIR_SMOOTH_SIGMA
        )
        thumb_world[:, s] = interpolate_and_smooth_dirs(
            thumb_world[:, s], hand_conf[:, s], valid_thresh=valid_conf, sigma=WORLD_DIR_SMOOTH_SIGMA
        )
        fwd_world[:, s] = interpolate_and_smooth_dirs(
            fwd_world[:, s], hand_conf[:, s], valid_thresh=valid_conf, sigma=WORLD_DIR_SMOOTH_SIGMA
        )
        for fi in range(NUM_FINGERS):
            finger_curl[:, s, fi] = gaussian_filter1d(finger_curl[:, s, fi], sigma=CURL_SMOOTH_SIGMA, mode="nearest")

    # Diagnostic summary: check Yin-Yang grip on early/mid/late frames!
    chk_frames = sorted(set(min(T - 1, f) for f in (*DIAG_CHECK_FRAMES, T - 1)))
    for f_chk in chk_frames:
        py_l = palm_world[f_chk, 0, 1]
        py_r = palm_world[f_chk, 1, 1]
        tag_r = (
            "阳手(PALM_UP)"
            if py_r > PALM_UP_DOWN_Y_THRESH
            else ("阴手(PALM_DOWN)" if py_r < -PALM_UP_DOWN_Y_THRESH else "侧掌")
        )
        tag_l = (
            "阳手(PALM_UP)"
            if py_l > PALM_UP_DOWN_Y_THRESH
            else ("阴手(PALM_DOWN)" if py_l < -PALM_UP_DOWN_Y_THRESH else "侧掌")
        )
        print(
            f"  [GRIP f{f_chk:02d}] R(conf={hand_conf[f_chk, 1]:.2f},s={hand_det_source[f_chk, 1]}): palm_Y={py_r:+.2f} {tag_r} | "
            f"L(conf={hand_conf[f_chk, 0]:.2f},s={hand_det_source[f_chk, 0]}): palm_Y={py_l:+.2f} {tag_l}",
            flush=True,
        )

    # Save hands + camera observation NPZ
    gv["hand_conf"] = hand_conf
    gv["hand_det_source"] = hand_det_source
    gv["palm_normal_world"] = palm_world
    gv["thumb_axis_world"] = thumb_world
    gv["hand_fwd_world"] = fwd_world
    gv["hand_kp3d_cam"] = kp3d_cam
    gv["hand_pose_mano"] = hand_pose_mano
    gv["finger_curl"] = finger_curl
    gv["R_cam2world"] = R_c2w.astype(np.float32)
    gv["cam_K"] = K.astype(np.float32)
    gv["cam_R_w2c"] = R_c2w.T.astype(np.float32)
    gv["cam_t_w2c"] = np.asarray(tvec, dtype=np.float32).reshape(3)
    gv["cam_wh"] = np.array([int(W), int(H)], dtype=np.int32)
    gv["pnp_median_err_px"] = np.array([pnp_err_px], dtype=np.float32)
    gv["det_imgsz_used"] = np.array([det_imgsz], dtype=np.int32)
    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **gv)
    print(f"[EXPORT] Saved hands observation NPZ: {args.out_npz} ({os.path.getsize(args.out_npz) // BYTES_PER_KB} KB)", flush=True)

    # Render 12-frame visual QC strip (resolution-scaled strokes!)
    idxs = [int(round(i * (T - 1) / QC_STRIP_LAST_INDEX)) for i in range(QC_STRIP_NUM_FRAMES)]
    tw, th = QC_STRIP_TILE_W, int(round(QC_STRIP_TILE_W * H / W))
    scale_vis = H / QC_STRIP_REF_HEIGHT
    lw_sk = max(2, int(round(2.0 * scale_vis)))
    lw_ar = max(2, int(round(3.0 * scale_vis)))
    rad_w = max(QC_STRIP_WRIST_RAD_MIN, int(round(QC_STRIP_WRIST_RAD_BASE * scale_vis)))
    len_p = QC_STRIP_PALM_ARROW_BASE * scale_vis
    len_t = QC_STRIP_THUMB_ARROW_BASE * scale_vis

    canvas = Image.new("RGB", (4 * tw, 3 * (th + QC_STRIP_HEADER_H)), QC_STRIP_BG_RGB)
    dr_c = ImageDraw.Draw(canvas)
    for k, fi in enumerate(idxs):
        vis = frames_bgr[fi].copy()
        for j_i, col in ((SMPL_LEFT_WRIST_IDX, QC_COLOR_WRIST_L_BGR), (SMPL_RIGHT_WRIST_IDX, QC_COLOR_WRIST_R_BGR)):
            pj, _ = cv2.projectPoints(joints_3d[fi, j_i : j_i + 1].astype(np.float64), rvec, tvec, K, None)
            u, v = int(pj[0, 0, 0]), int(pj[0, 0, 1])
            cv2.circle(vis, (u, v), rad_w, col, lw_sk)
        for s_i, sk_col in ((0, QC_COLOR_SKEL_L_BGR), (1, QC_COLOR_SKEL_R_BGR)):
            if hand_conf[fi, s_i] > valid_conf:
                k2 = kp2d_img[fi, s_i]
                for a, b in HAND_EDGES:
                    cv2.line(vis, (int(k2[a, 0]), int(k2[a, 1])), (int(k2[b, 0]), int(k2[b, 1])), sk_col, lw_sk)
                w_pt = (int(k2[0, 0]), int(k2[0, 1]))
                pn = palm_cam[fi, s_i]
                ts = thumb_cam[fi, s_i]
                cv2.arrowedLine(
                    vis,
                    w_pt,
                    (int(w_pt[0] + pn[0] * len_p), int(w_pt[1] + pn[1] * len_p)),
                    QC_COLOR_PALM_ARROW_BGR,
                    lw_ar,
                    tipLength=QC_STRIP_ARROW_TIP_RATIO,
                )
                cv2.arrowedLine(
                    vis,
                    w_pt,
                    (int(w_pt[0] + ts[0] * len_t), int(w_pt[1] + ts[1] * len_t)),
                    QC_COLOR_THUMB_ARROW_BGR,
                    lw_sk,
                    tipLength=QC_STRIP_ARROW_TIP_RATIO,
                )
        im_pil = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.LANCZOS)
        x0, y0 = (k % 4) * tw, (k // 4) * (th + QC_STRIP_HEADER_H)
        canvas.paste(im_pil, (x0, y0 + QC_STRIP_HEADER_H))
        py_r = palm_world[fi, 1, 1]
        py_l = palm_world[fi, 0, 1]
        sr_ch = ["-", "F", "R", "V"][int(hand_det_source[fi, 1])]
        sl_ch = ["-", "F", "R", "V"][int(hand_det_source[fi, 0])]
        lbl = f"f{fi:02d} | R({sr_ch},{hand_conf[fi, 1]:.2f})pY={py_r:+.2f} L({sl_ch},{hand_conf[fi, 0]:.2f})pY={py_l:+.2f}"
        dr_c.text((x0 + QC_STRIP_TEXT_PAD_X, y0 + QC_STRIP_TEXT_PAD_Y), lbl, fill=QC_STRIP_TEXT_RGB)
    Path(args.out_qc).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out_qc, optimize=True)
    print(f"[QC] Saved WiLoR overlay strip: {args.out_qc} ({os.path.getsize(args.out_qc) // BYTES_PER_KB} KB)", flush=True)
    print("WILOR_HANDS_EXTRACT_DONE=OK", flush=True)


if __name__ == "__main__":
    main()
