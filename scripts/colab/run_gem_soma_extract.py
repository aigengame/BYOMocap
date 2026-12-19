#!/usr/bin/env python3
"""GPU Runner (Colab L4/A100 or Local CUDA): NVIDIA GEM-X (`GEM-SOMA`, 77-joint SOMA) extractor.

Part of BYOMocap's commercial-clean SMPL-free Motion Recovery Domain pipeline (Issue #32):
  Jet 1080p Slow-Mo MP4 -> `gem-infer motion-video --task body` (YOLOX HumanArt Apache-2.0
  + Body Pose + ViTPose77 + Body Motion + optional Contact/IK) -> SOMA-X 0.3.3 IEEE FP32 FK
  -> lossless `*_gem_soma_raw.npz` sidecar + `CanonicalMotion v3` (`*_gem_soma_canonical_v3.npz`)
  + standardized `*_gem_soma_meta.json`.

Zero SMPL-H, zero MANO, zero WiLoR-mini, zero Ultralytics AGPL.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import threading
import time
from typing import Any
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
LOCAL_DIR = REPO_ROOT / "scripts" / "local"
if str(LOCAL_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_DIR))

import compare_extractions as ce  # noqa: E402
import motion_contract as mc  # noqa: E402

YOLOX_HUMANART_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "yolox_x_8xb8-300e_humanart-a39d44ed.zip"
)
SOMA_ASSET_FILES = (
    "SOMA_neutral.npz",
    "SOMA_template_rig.usda",
    "SOMA_procedural_transforms.json",
)
GEM_WEIGHT_FILES = (
    "body_s240000.ckpt",
    "vitpose.pth",
    "motion_native77_e774_s292175.ckpt",
    "motion_stats_raw.npz",
    "body_video_native77.yaml",
)
NVIDIA_SMI_TIMEOUT_S = 5
MIB_PER_GIB = 1024.0
BYTES_PER_GIB = 1024.0 ** 3
YOLOX_DOWNLOAD_TIMEOUT_S = 120
SOMA_FK_ALIGN_MAX_TOL_M = 1e-3
KABSCH_MIN_SPREAD_M = 1e-6
CAMERA_SKEW_TOL = 1e-3
SIGMOID_LOGIT_CLIP = 60.0


def default_work_dir() -> Path:
    if os.access("/content", os.W_OK):
        return Path("/content/work_gem_soma")
    return Path("./work/gem_soma")


def _link_or_copy(src: Path, dst: Path) -> None:
    """Link or copy a cached file safely across POSIX/Windows, cleaning broken symlinks first."""
    if dst.is_symlink() and not dst.exists():
        dst.unlink()
    if os.name == "nt":
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _pip_install(packages: list[str], *, cwd: Path | None = None) -> None:
    """Install packages into `sys.executable`, preferring `uv pip` inside uv-managed venvs."""
    uv_bin = shutil.which("uv")
    if uv_bin:
        _run([uv_bin, "pip", "install", "--python", sys.executable, "-q", *packages], cwd=cwd)
    else:
        _run([sys.executable, "-m", "pip", "install", "-q", *packages], cwd=cwd)


def _resolve_gem_infer_cmd() -> list[str]:
    """Resolve `gem-infer` from the active Python environment (preserving venv symlinks) before `$PATH`."""
    names = ("gem-infer.exe", "gem-infer") if os.name == "nt" else ("gem-infer",)
    cand_dirs: list[Path] = [Path(sys.executable).parent]
    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir:
        scripts_path = Path(scripts_dir)
        if scripts_path not in cand_dirs:
            cand_dirs.append(scripts_path)
    for bin_dir in cand_dirs:
        for name in names:
            cand = bin_dir / name
            if cand.is_file():
                return [str(cand)]
    found = shutil.which("gem-infer")
    if found:
        return [found]
    return [sys.executable, "-m", "gem.inference"]


def _query_gpu_used_mib() -> float | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_S,
        )
        vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
        return max(vals) if vals else None
    except Exception:
        return None


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    track_vram: bool = False,
) -> float | None:
    print(f"$ {' '.join(cmd)}", flush=True)
    peak_mib: list[float] = []
    stop_evt = threading.Event()
    sampler: threading.Thread | None = None

    if track_vram:
        def _poll() -> None:
            while not stop_evt.is_set():
                used = _query_gpu_used_mib()
                if used is not None:
                    peak_mib.append(used)
                stop_evt.wait(0.5)

        sampler = threading.Thread(target=_poll, daemon=True)
        sampler.start()

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
    finally:
        if sampler is not None:
            stop_evt.set()
            sampler.join(timeout=2.0)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return round(max(peak_mib) / MIB_PER_GIB, 2) if peak_mib else None


def _ensure_gem_installed(work_dir: Path) -> Path:
    gem_repo = work_dir / "GEM-X"
    if not gem_repo.exists():
        _run(["git", "clone", "--depth", "1", "https://github.com/NVlabs/GEM-X.git", str(gem_repo)])

    if str(gem_repo) not in sys.path:
        sys.path.insert(0, str(gem_repo))
    importlib.invalidate_caches()

    if importlib.util.find_spec("gem") is None or importlib.util.find_spec("soma") is None:
        _pip_install(["-e", ".[video]"], cwd=gem_repo)
        importlib.invalidate_caches()
    if importlib.util.find_spec("huggingface_hub") is None:
        _pip_install(["huggingface_hub"])
        importlib.invalidate_caches()
    return gem_repo


def _ensure_rclone_bin() -> str | None:
    rclone_bin = shutil.which("rclone")
    if rclone_bin:
        return rclone_bin
    if os.name == "nt":
        return None
    try:
        _run(["bash", "-c", "curl -fsSL https://rclone.org/install.sh | bash"])
        return shutil.which("rclone")
    except Exception as exc:
        print(f"[WARN] Failed to auto-install rclone ({exc}); falling back to direct downloads.", flush=True)
        return None


def _rclone_pull(
    rel_path: str,
    dst: Path,
    *,
    remote: str,
    rclone_conf: Path | None,
) -> bool:
    """Pull a cached file from an rclone remote if `rclone_conf` exists."""
    if not rclone_conf or not rclone_conf.is_file():
        return False
    rclone_bin = _ensure_rclone_bin()
    if not rclone_bin:
        print(f"[WARN] `rclone` not available; skipping cache pull for {rel_path}.", flush=True)
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f"{dst.name}.tmp")
    try:
        res = subprocess.run(
            [rclone_bin, "--config", str(rclone_conf), "copyto", f"{remote}/{rel_path}", str(tmp_dst)],
            check=False,
        )
        if res.returncode == 0 and tmp_dst.is_file() and tmp_dst.stat().st_size > 0:
            os.replace(tmp_dst, dst)
            return True
    finally:
        tmp_dst.unlink(missing_ok=True)
    return False


def _ensure_weights_and_soma_assets(
    gem_repo: Path,
    *,
    soma_assets_override: str | None,
    drive_root: Path | None,
    remote: str = "gdrive:byomocap",
    rclone_conf: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Download or reuse cached GEM-X checkpoints, YOLOX HumanArt ONNX, and SOMA v0.3.3 assets.

    Canonical Drive cache layout: `<drive_root>/01_models/gem_soma/{weights,soma_v0.3.3}`
    (or `<remote>/01_models/gem_soma/{weights,soma_v0.3.3}` via `--rclone-conf`).
    """
    from huggingface_hub import hf_hub_download

    weights_dir = gem_repo / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    cache_weights = (drive_root / "01_models" / "gem_soma" / "weights") if drive_root and drive_root.exists() else None
    cache_soma = (drive_root / "01_models" / "gem_soma" / "soma_v0.3.3") if drive_root and drive_root.exists() else None

    for fname in GEM_WEIGHT_FILES:
        dst = weights_dir / fname
        if dst.is_file():
            continue
        if cache_weights and (cache_weights / fname).is_file():
            _link_or_copy(cache_weights / fname, dst)
            print(f"[CACHE-LINK] 01_models/gem_soma/weights/{dst.name}", flush=True)
            continue
        if _rclone_pull(f"01_models/gem_soma/weights/{fname}", dst, remote=remote, rclone_conf=rclone_conf):
            print(f"[RCLONE-PULL] 01_models/gem_soma/weights/{dst.name}", flush=True)
            continue
        print(f"[HF-DOWNLOAD] nvidia/GEM-X :: {fname}", flush=True)
        hf_hub_download(repo_id="nvidia/GEM-X", filename=fname, local_dir=str(weights_dir))
        if cache_weights:
            cache_weights.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, cache_weights / fname)

    yolox_dst = weights_dir / "yolox_humanart.onnx"
    if not yolox_dst.is_file():
        if cache_weights and (cache_weights / "yolox_humanart.onnx").is_file():
            _link_or_copy(cache_weights / "yolox_humanart.onnx", yolox_dst)
            print("[CACHE-LINK] 01_models/gem_soma/weights/yolox_humanart.onnx", flush=True)
        elif _rclone_pull("01_models/gem_soma/weights/yolox_humanart.onnx", yolox_dst, remote=remote, rclone_conf=rclone_conf):
            print("[RCLONE-PULL] 01_models/gem_soma/weights/yolox_humanart.onnx", flush=True)
        else:
            zip_tmp = weights_dir / "yolox_humanart.zip.tmp"
            onnx_tmp = weights_dir / "yolox_humanart.onnx.tmp"
            print(f"[DOWNLOAD] {YOLOX_HUMANART_URL}", flush=True)
            try:
                with urlopen(YOLOX_HUMANART_URL, timeout=YOLOX_DOWNLOAD_TIMEOUT_S) as resp, zip_tmp.open("wb") as z_out:
                    shutil.copyfileobj(resp, z_out)
                with ZipFile(zip_tmp) as zf:
                    member = next(n for n in zf.namelist() if n.endswith("/end2end.onnx") or n == "end2end.onnx")
                    with zf.open(member) as src, onnx_tmp.open("wb") as out_f:
                        shutil.copyfileobj(src, out_f)
                os.replace(onnx_tmp, yolox_dst)
            finally:
                zip_tmp.unlink(missing_ok=True)
                onnx_tmp.unlink(missing_ok=True)
            if cache_weights:
                cache_weights.mkdir(parents=True, exist_ok=True)
                shutil.copy2(yolox_dst, cache_weights / "yolox_humanart.onnx")

    if soma_assets_override:
        soma_dir = Path(soma_assets_override).resolve()
        missing = [fname for fname in SOMA_ASSET_FILES if not (soma_dir / fname).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Explicit --soma-assets directory {soma_dir} is missing required SOMA v0.3.3 file(s): {missing}"
            )
    else:
        soma_dir = gem_repo / "assets" / "soma"
        soma_dir.mkdir(parents=True, exist_ok=True)
        for fname in SOMA_ASSET_FILES:
            dst = soma_dir / fname
            if dst.is_file():
                continue
            if cache_soma and (cache_soma / fname).is_file():
                _link_or_copy(cache_soma / fname, dst)
                print(f"[CACHE-LINK] 01_models/gem_soma/soma_v0.3.3/{fname}", flush=True)
                continue
            if _rclone_pull(f"01_models/gem_soma/soma_v0.3.3/{fname}", dst, remote=remote, rclone_conf=rclone_conf):
                print(f"[RCLONE-PULL] 01_models/gem_soma/soma_v0.3.3/{fname}", flush=True)
                continue
            print(f"[HF-DOWNLOAD] nvidia/SOMA-X@v0.3.3 :: {fname}", flush=True)
            hf_hub_download(repo_id="nvidia/SOMA-X", filename=fname, revision="v0.3.3", local_dir=str(soma_dir))
            if cache_soma:
                cache_soma.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, cache_soma / fname)

    cfg_yaml = weights_dir / "body_video_native77.yaml"
    if not cfg_yaml.is_file():
        cfg_yaml = gem_repo / "docs" / "configs" / "body_video_native77.yaml"
    return weights_dir, soma_dir, cfg_yaml


def align_soma_fk_transforms(
    tf_np: np.ndarray,
    rest_tf_np: np.ndarray,
    joints_w: np.ndarray,
    *,
    rest_pos_w: np.ndarray | None = None,
    max_tol_m: float = SOMA_FK_ALIGN_MAX_TOL_M,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Align SOMA-X `transforms` `(T, 77|78, 4, 4)` with public 77-joint `joints` `(T, 77, 3)`.

    SOMA-X 0.3.3 prepends an internal scene-root entry at index 0 of `transforms` (78 entries total)
    while `joints` exposes the 77 public SOMA joints (indices 1..77). Slices index 0 when present
    and enforces strict shape and numerical translation agreement against `joints_w` (and `rest_pos_w`).
    """
    tf_aligned = np.asarray(tf_np, dtype=np.float64)
    rest_aligned = np.asarray(rest_tf_np, dtype=np.float64)
    j_ref = np.asarray(joints_w, dtype=np.float64)
    if j_ref.ndim != 3 or j_ref.shape[2] != 3:
        raise ValueError(f"Expected joints_w shape (T, J, 3), got {j_ref.shape}")
    if tf_aligned.ndim != 4 or tf_aligned.shape[-2:] != (4, 4):
        raise ValueError(f"Expected transforms shape (T, J, 4, 4), got {tf_aligned.shape}")
    if tf_aligned.shape[0] != j_ref.shape[0]:
        raise ValueError(f"Frame count mismatch: transforms T={tf_aligned.shape[0]} vs joints T={j_ref.shape[0]}")
    if rest_aligned.ndim != 3 or rest_aligned.shape[-2:] != (4, 4):
        raise ValueError(f"Expected rest_transforms shape (J, 4, 4), got {rest_aligned.shape}")
    if tf_aligned.shape[1] == j_ref.shape[1] + 1:
        tf_aligned = tf_aligned[:, 1:, :, :]
        if rest_aligned.shape[0] == j_ref.shape[1] + 1:
            rest_aligned = rest_aligned[1:, :, :]
    if tf_aligned.shape[1] != j_ref.shape[1] or rest_aligned.shape[0] != j_ref.shape[1]:
        raise RuntimeError(
            f"SOMA-X transforms joint count mismatch: tf={tf_aligned.shape}, rest={rest_aligned.shape}, "
            f"joints={j_ref.shape}"
        )
    pos_align_err = float(np.max(np.abs(tf_aligned[:, :, :3, 3] - j_ref)))
    if not np.isfinite(pos_align_err) or pos_align_err > max_tol_m:
        raise RuntimeError(
            f"SOMA-X `transforms` translation does not match `joints` (max_err={pos_align_err:.6f} m, "
            f"tf_shape={tf_aligned.shape}, joints_shape={j_ref.shape})."
        )
    if rest_pos_w is not None:
        rp = np.asarray(rest_pos_w, dtype=np.float64)
        if rp.shape != (j_ref.shape[1], 3):
            raise ValueError(f"Expected rest_pos_w shape ({j_ref.shape[1]}, 3), got {rp.shape}")
        rest_err = float(np.max(np.abs(rest_aligned[:, :3, 3] - rp)))
        if not np.isfinite(rest_err) or rest_err > max_tol_m:
            raise RuntimeError(
                f"SOMA-X `rest_transforms` translation does not match `rest_pos_w` (max_err={rest_err:.6f} m)."
            )
        pos_align_err = max(pos_align_err, rest_err)
    return tf_aligned, rest_aligned, pos_align_err


def _fit_rigid_w2c(
    pts_world: np.ndarray,
    pts_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit proper SO(3) rigid `(R_w2c, t_w2c)` mapping `pts_world -> pts_cam` via Kabsch SVD."""
    X = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    Y = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 3)
    n = min(len(X), len(Y))
    if n < 3:
        return None
    X, Y = X[:n], Y[:n]
    valid = np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(Y), axis=1)
    X, Y = X[valid], Y[valid]
    if len(X) < 3:
        return None
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    if float(np.max(np.linalg.norm(Xc, axis=1))) < KABSCH_MIN_SPREAD_M:
        return None
    H = Yc.T @ Xc
    if not np.all(np.isfinite(H)):
        return None
    try:
        u_r, _, vt_r = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return None
    R = u_r @ vt_r
    if float(np.linalg.det(R)) < 0.0:
        u_r[:, -1] *= -1.0
        R = u_r @ vt_r
    t = mu_y - R @ mu_x
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        return None
    return R, t


def extract_camera_from_gem_saved(
    saved: dict[str, Any],
    *,
    joints_global: np.ndarray | None = None,
    joints_incam: np.ndarray | None = None,
    video_wh: tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """Extract static virtual camera `(cam_K, cam_R_w2c, cam_t_w2c, cam_wh)` from GEM-X `motion.pt`.

    Reads `K_fullimg` from `saved["conditions"]["K_fullimg"]` (upstream `NVlabs/GEM-X` layout,
    with top-level / `camera` fallbacks). Derives the OpenCV world-to-camera transform `(R_w2c, t_w2c)`
    via Kabsch rigid alignment from SOMA FK `joints_global` (Y-up gravity-aligned world) to
    `joints_incam` (OpenCV camera space), which accounts for GEM-X's global 180° Z-flip, SOMA rest
    pelvis offset `J0_rest`, and `--postprocess` refinements. Falls back to explicit `(R_w2c, t_w2c)`
    only when both are explicitly present. Returns `None` cleanly if camera fields are absent or invalid.
    """
    def _to_np(val: Any) -> np.ndarray | None:
        if val is None:
            return None
        if hasattr(val, "detach"):
            return val.detach().cpu().numpy().astype(np.float64)
        return np.asarray(val, dtype=np.float64)

    def _peel_3x3(val: Any) -> np.ndarray | None:
        arr = _to_np(val)
        if arr is None or arr.size == 0:
            return None
        while arr.ndim > 2:
            if arr.shape[0] == 0:
                return None
            arr = arr[0]
        if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
            return None
        return arr

    cond_dict = saved.get("conditions") if isinstance(saved.get("conditions"), dict) else {}
    cam_dict = saved.get("camera") if isinstance(saved.get("camera"), dict) else {}
    raw_K = cond_dict.get("K_fullimg")
    if raw_K is None:
        raw_K = saved.get("K_fullimg")
    if raw_K is None:
        raw_K = cam_dict.get("K_fullimg", cam_dict.get("K"))
    K_arr = _peel_3x3(raw_K)
    if K_arr is None or K_arr[0, 0] <= 0.0 or K_arr[1, 1] <= 0.0:
        return None
    if abs(float(K_arr[0, 1])) > CAMERA_SKEW_TOL or abs(float(K_arr[1, 0])) > CAMERA_SKEW_TOL:
        return None

    R_w2c: np.ndarray | None = None
    t_w2c: np.ndarray | None = None

    # Primary path: exact rigid Kabsch fit between SOMA global Y-up joints and OpenCV incam joints
    if joints_global is not None and joints_incam is not None:
        jg = _to_np(joints_global)
        ji = _to_np(joints_incam)
        if jg is not None and ji is not None and jg.ndim == 3 and ji.ndim == 3 and jg.shape[1:] == ji.shape[1:]:
            t_min = min(jg.shape[0], ji.shape[0])
            if t_min >= 1:
                fit = _fit_rigid_w2c(jg[:t_min], ji[:t_min])
                if fit is not None:
                    R_w2c, t_w2c = fit

    # Fallback path: explicit (R_w2c, t_w2c) pair only (never infer from relative camera["R_w2c"] = I_3)
    if R_w2c is None or t_w2c is None:
        raw_t = saved.get("t_w2c")
        if raw_t is None:
            raw_t = cam_dict.get("t_w2c", saved.get("cam_t_w2c"))
        raw_R = saved.get("R_w2c")
        if raw_R is None:
            raw_R = cam_dict.get("R_w2c", saved.get("cam_R_w2c"))
        R_arr = _peel_3x3(raw_R)
        t_arr = _to_np(raw_t)
        if R_arr is not None and t_arr is not None and t_arr.size > 0:
            t_cand: np.ndarray | None = None
            if t_arr.ndim == 1 and t_arr.shape == (3,):
                t_cand = t_arr
            elif t_arr.ndim >= 2 and t_arr.shape[-1] == 3:
                t_cand = np.median(t_arr.reshape(-1, 3), axis=0)
            if t_cand is not None and np.all(np.isfinite(t_cand)):
                try:
                    u_r, _, vt_r = np.linalg.svd(R_arr)
                except np.linalg.LinAlgError:
                    return None
                R_proj = u_r @ vt_r
                if float(np.linalg.det(R_proj)) < 0.0:
                    u_r[:, -1] *= -1.0
                    R_proj = u_r @ vt_r
                if np.all(np.isfinite(R_proj)):
                    R_w2c, t_w2c = R_proj, t_cand

    if R_w2c is None or t_w2c is None or not (np.all(np.isfinite(R_w2c)) and np.all(np.isfinite(t_w2c))):
        return None

    wh: tuple[int, int] | None = None
    if video_wh is not None and video_wh[0] > 0 and video_wh[1] > 0:
        wh = (int(video_wh[0]), int(video_wh[1]))
    else:
        for src_wh in (cond_dict.get("img_wh"), saved.get("img_wh")):
            if src_wh is not None:
                wh_a = np.asarray(src_wh).ravel()
                if wh_a.size == 2 and np.all(np.isfinite(wh_a)) and int(wh_a[0]) >= 1 and int(wh_a[1]) >= 1:
                    wh = (int(wh_a[0]), int(wh_a[1]))
                    break
    if wh is None:
        wh = (max(1, int(round(2.0 * float(K_arr[0, 2])))), max(1, int(round(2.0 * float(K_arr[1, 2])))))

    return {
        "cam_K": K_arr,
        "cam_R_w2c": R_w2c,
        "cam_t_w2c": t_w2c,
        "cam_wh": wh,
    }


def extract_foot_contact_from_gem_saved(
    saved: dict[str, Any],
    *,
    expected_frames: int | None = None,
) -> np.ndarray | None:
    """Extract per-frame `[L, R]` foot-contact probability `(T, 2)` in `[0.0, 1.0]` from GEM-X `motion.pt`.

    Reads upstream `NVlabs/GEM-X` static-joint confidence logits (`saved["static_conf_logits"]`,
    with `model_output` fallback), whose channel order (`gem/motion/postprocess/api.py:111-118`) is:
        `[0: left_ankle, 1: left_foot, 2: right_ankle, 3: right_foot, 4: left_wrist, 5: right_wrist]`.
    Applies a numerically stable sigmoid and takes `max(ankle, foot)` per side as a velocity-static
    ground-contact proxy covering heel-strike, flat-foot, and toe-off phases. Returns `None` cleanly
    if absent or malformed.
    """
    raw = saved.get("static_conf_logits")
    if raw is None and isinstance(saved.get("model_output"), dict):
        raw = saved["model_output"].get("static_conf_logits")
    if raw is None:
        return None
    try:
        arr = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        return None
    if arr.ndim == 3:
        if arr.shape[0] < 1:
            return None
        arr = arr[0]
    elif arr.ndim != 2:
        return None
    if arr.shape[0] < 1 or arr.shape[1] < 4:
        return None
    if expected_frames is not None and arr.shape[0] != int(expected_frames):
        return None
    feet_logits = arr[:, :4].astype(np.float64)
    if not np.all(np.isfinite(feet_logits)):
        return None
    clipped = np.clip(feet_logits, -SIGMOID_LOGIT_CLIP, SIGMOID_LOGIT_CLIP)
    probs = 1.0 / (1.0 + np.exp(-clipped))
    p_left = np.maximum(probs[:, 0], probs[:, 1])
    p_right = np.maximum(probs[:, 2], probs[:, 3])
    return np.clip(np.stack([p_left, p_right], axis=-1), 0.0, 1.0)


def export_gem_motion_pt_to_canonical_v3(
    motion_pt: Path,
    *,
    soma_assets: Path,
    out_canonical_npz: Path,
    out_raw_npz: Path,
    device: str = "cuda",
    video_wh: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Run SOMA-X 0.3.3 IEEE FP32 FK on GEM-X `motion.pt` and emit lossless SOMA + CanonicalMotion v3."""
    import torch
    from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
    from gem.inference.timing import prediction_fps

    saved = torch.load(motion_pt, map_location="cpu", weights_only=False)
    fps_val = mc.parse_motion_fps(prediction_fps(saved), context="GEM prediction")
    params_g = saved["pred_soma_params_global"]

    def _ensure_bt(x: Any, *, expected_ndim_with_batch: int) -> torch.Tensor:
        t = torch.as_tensor(x, dtype=torch.float32)
        if t.ndim == expected_ndim_with_batch - 1:
            return t.unsqueeze(0)
        if t.ndim != expected_ndim_with_batch:
            raise ValueError(f"Expected {expected_ndim_with_batch}D (or unbatched) tensor, got shape {tuple(t.shape)}")
        return t

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    bp_raw = torch.as_tensor(params_g["body_pose"], dtype=torch.float32)
    bp_target_ndim = 4 if (bp_raw.ndim >= 2 and bp_raw.shape[-1] == 3) else 3
    go = _ensure_bt(params_g["global_orient"], expected_ndim_with_batch=3).to(dev)
    bp = _ensure_bt(bp_raw, expected_ndim_with_batch=bp_target_ndim).to(dev)
    ident = _ensure_bt(params_g["identity_coeffs"], expected_ndim_with_batch=3).to(dev)
    scales = _ensure_bt(params_g["scale_params"], expected_ndim_with_batch=3).to(dev)
    transl = _ensure_bt(params_g["transl"], expected_ndim_with_batch=3).to(dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    adapter = SomaFixedGs1BodyAdapter(
        SomaRuntimeConfig(
            data_root=soma_assets,
            device=dev,
            lod="xlo",
            mode="warp",
            apply_correctives=False,
            enable_procedural_transforms=True,
            procedural_reference="runtime",
        )
    )

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    joints_incam: np.ndarray | None = None
    try:
        with torch.inference_mode(), torch.autocast(dev.type, enabled=False):
            fk_out = adapter(
                global_orient=go,
                body_pose=bp,
                identity_coeffs=ident,
                scale_params=scales,
                transl=transl,
                return_joints_only=True,
            )
            # Zero-pose rest reference with exact same identity & local scales -> T-pose global joint frames
            rest_out = adapter(
                global_orient=torch.zeros_like(go[:, :1]),
                body_pose=torch.zeros_like(bp[:, :1]),
                identity_coeffs=ident[:, :1],
                scale_params=scales[:, :1],
                transl=torch.zeros_like(transl[:, :1]),
                return_joints_only=True,
            )
            params_in = saved.get("pred_soma_params_incam")
            if isinstance(params_in, dict) and "global_orient" in params_in and "transl" in params_in:
                try:
                    bp_in_raw = torch.as_tensor(params_in.get("body_pose", params_g["body_pose"]), dtype=torch.float32)
                    bp_in_ndim = 4 if (bp_in_raw.ndim >= 2 and bp_in_raw.shape[-1] == 3) else 3
                    go_in = _ensure_bt(params_in["global_orient"], expected_ndim_with_batch=3).to(dev)
                    bp_in = _ensure_bt(bp_in_raw, expected_ndim_with_batch=bp_in_ndim).to(dev)
                    ident_in = _ensure_bt(
                        params_in.get("identity_coeffs", params_g["identity_coeffs"]),
                        expected_ndim_with_batch=3,
                    ).to(dev)
                    scales_in = _ensure_bt(
                        params_in.get("scale_params", params_g["scale_params"]),
                        expected_ndim_with_batch=3,
                    ).to(dev)
                    tr_in = _ensure_bt(params_in["transl"], expected_ndim_with_batch=3).to(dev)
                    fk_in = adapter(
                        global_orient=go_in,
                        body_pose=bp_in,
                        identity_coeffs=ident_in,
                        scale_params=scales_in,
                        transl=tr_in,
                        return_joints_only=True,
                    )
                    joints_incam = fk_in["joints"][0].detach().cpu().numpy().astype(np.float64)
                except Exception as exc:
                    print(f"[SOMA-CAM] Skipping incam FK camera solve: {exc}", flush=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    fk_peak_vram_gb = (
        round(float(torch.cuda.max_memory_allocated(dev)) / BYTES_PER_GIB, 2)
        if dev.type == "cuda"
        else None
    )

    joints_w = fk_out["joints"][0].detach().cpu().numpy().astype(np.float64)  # (T, 77, 3)
    rest_pos_w = rest_out["joints"][0, 0].detach().cpu().numpy().astype(np.float64)  # (77, 3)
    tf_w = fk_out["transforms"]
    rest_tf = rest_out["transforms"]
    if tf_w is None or rest_tf is None:
        raise RuntimeError(
            "SOMA-X runtime did not return `transforms` (4x4 joint matrices) from FK. "
            f"Available keys: {sorted(fk_out.keys())}"
        )
    tf_np = tf_w[0].detach().cpu().numpy().astype(np.float64)  # (T, 77|78, 4, 4)
    rest_tf_np = rest_tf[0, 0].detach().cpu().numpy().astype(np.float64)  # (77|78, 4, 4)
    tf_np, rest_tf_np, pos_align_err = align_soma_fk_transforms(
        tf_np, rest_tf_np, joints_w, rest_pos_w=rest_pos_w
    )
    rot_w = tf_np[:, :, :3, :3]  # (T, 77, 3, 3)
    rest_rot_w = rest_tf_np[:, :3, :3]  # (77, 3, 3)
    print(f"[SOMA-FK-ALIGN] transforms[1:] vs joints max_err={pos_align_err:.6f} m", flush=True)

    # Empirical coordinate sanity check on SOMA zero-pose
    idx = mc.SOMA77_JOINT_INDEX
    coord_check = {
        "head_xyz": [round(float(v), 4) for v in rest_pos_w[idx["Head"]]],
        "hips_xyz": [round(float(v), 4) for v in rest_pos_w[idx["Hips"]]],
        "left_foot_xyz": [round(float(v), 4) for v in rest_pos_w[idx["LeftFoot"]]],
        "left_toe_xyz": [round(float(v), 4) for v in rest_pos_w[idx["LeftToeBase"]]],
        "left_hand_xyz": [round(float(v), 4) for v in rest_pos_w[idx["LeftHand"]]],
        "right_hand_xyz": [round(float(v), 4) for v in rest_pos_w[idx["RightHand"]]],
    }
    print(f"[SOMA-COORD-CHECK] {json.dumps(coord_check)}", flush=True)

    # Save lossless SOMA-77 raw sidecar (preserves full 77 joints for future MotionBricks / Kimodo integration)
    out_raw_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_raw_npz,
        joint_names=np.asarray(mc.SOMA77_JOINT_NAMES),
        soma_rot_world=rot_w.astype(np.float32),
        soma_pos_world=joints_w.astype(np.float32),
        soma_rest_rot_world=rest_rot_w.astype(np.float32),
        soma_rest_pos_world=rest_pos_w.astype(np.float32),
        fps=np.array([fps_val], dtype=np.float32),
    )

    cam_meta = extract_camera_from_gem_saved(
        saved,
        joints_global=joints_w,
        joints_incam=joints_incam,
        video_wh=video_wh,
    )
    foot_contact_prob = extract_foot_contact_from_gem_saved(
        saved,
        expected_frames=int(joints_w.shape[0]),
    )
    motion_v3 = mc.soma77_to_canonical_v3(
        rot_w,
        joints_w,
        fps=fps_val,
        soma_rest_rot_world=rest_rot_w,
        backend="gem_soma",
        license_tier="commercial_clean",
        native_sidecar_path=out_raw_npz.name,
        derive_hands=True,
        foot_contact_prob=foot_contact_prob,
        **(cam_meta or {}),
    )
    mc.save_canonical_motion_v3(motion_v3, out_canonical_npz)

    # Standardized Motion Recovery telemetry via shared SSOT helper (`compare_extractions`)
    meta = ce.compute_recovery_metrics_from_motion(motion_v3, label="gem_soma")
    meta["postprocessed"] = bool(saved.get("postprocessing"))
    meta["has_camera"] = motion_v3.has_camera
    meta["has_foot_contact"] = motion_v3.has_foot_contact
    meta["coordinate_check"] = coord_check
    if fk_peak_vram_gb is not None:
        meta["fk_peak_vram_gb"] = fk_peak_vram_gb
    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    d_work = default_work_dir()
    d_drive = "/content/drive/MyDrive/byomocap" if os.access("/content", os.W_OK) else ""
    ap = argparse.ArgumentParser(description="BYOMocap GPU Runner: NVIDIA GEM-X (GEM-SOMA) -> CanonicalMotion v3")
    ap.add_argument("--video", required=True, help="Input 1080p slow-motion video (.mp4)")
    ap.add_argument("--tag", default="clip", help="Output filename prefix")
    ap.add_argument(
        "--camera-mode",
        default="static",
        choices=("static",),
        help="Camera mode forwarded to upstream `gem-infer` (currently supports 'static' only; upstream moving-camera SLAM requires 'vipe')",
    )
    ap.add_argument("--postprocess", dest="postprocess", action="store_true", default=True, help="Enable GEM Contact/IK")
    ap.add_argument("--no-postprocess", dest="postprocess", action="store_false", help="Export raw GEM-SOMA prediction")
    ap.add_argument("--soma-assets", default=None, help="Optional path to SOMA v0.3.3 assets directory")
    ap.add_argument("--gem-config", default=None, help="Optional path to body_video_native77.yaml")
    ap.add_argument("--work-dir", default=str(d_work), help="Working directory for GEM-X checkout & caches")
    ap.add_argument("--drive-root", default=os.environ.get("BYOMOCAP_DRIVE_ROOT", d_drive), help="Optional mounted Drive root (uses 01_models/gem_soma/)")
    ap.add_argument("--remote", default=os.environ.get("BYOMOCAP_RCLONE_REMOTE", "gdrive:byomocap"), help="Optional rclone remote root")
    ap.add_argument("--rclone-conf", default=None, help="Optional ephemeral rclone.conf path for headless Colab cache pull")
    ap.add_argument("--out-dir", default="outputs/gem_soma", help="Output directory")
    ap.add_argument("--device", default="cuda", help="Inference device ('cuda' or 'cpu')")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t0 = time.time()

    video = Path(args.video).resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Input video not found: {video}")

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    drive_root = Path(args.drive_root) if args.drive_root else None
    if args.rclone_conf:
        rclone_conf = Path(args.rclone_conf)
    elif (work_dir / ".rclone.conf").is_file():
        rclone_conf = work_dir / ".rclone.conf"
    elif Path("/content/.rclone.conf").is_file():
        rclone_conf = Path("/content/.rclone.conf")
    else:
        rclone_conf = work_dir / ".rclone.conf"
    gem_repo = _ensure_gem_installed(work_dir)
    try:
        _, soma_dir, default_cfg = _ensure_weights_and_soma_assets(
            gem_repo,
            soma_assets_override=args.soma_assets,
            drive_root=drive_root,
            remote=args.remote,
            rclone_conf=rclone_conf,
        )
    finally:
        if rclone_conf.is_file() and rclone_conf.resolve().parent == work_dir:
            rclone_conf.unlink(missing_ok=True)
    cfg_yaml = Path(args.gem_config).resolve() if args.gem_config else default_cfg

    motion_pt = out_dir / f"{args.tag}_gem_motion.pt"
    out_raw_npz = out_dir / f"{args.tag}_gem_soma_raw.npz"
    out_canonical_npz = out_dir / f"{args.tag}_gem_soma_canonical_v3.npz"
    out_meta = out_dir / f"{args.tag}_gem_soma_meta.json"

    env = os.environ.copy()
    env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

    infer_cmd = _resolve_gem_infer_cmd() + [
        "motion-video",
        "--task", "body",
        "--input", str(video),
        "--config", str(cfg_yaml),
        "--device", args.device,
        "--camera-mode", args.camera_mode,
        "--output", str(motion_pt),
    ]
    if args.postprocess:
        infer_cmd.extend(["--postprocess", "--soma-assets", str(soma_dir)])

    t_infer0 = time.time()
    infer_peak_vram_gb = _run(infer_cmd, cwd=gem_repo, env=env, track_vram=(args.device != "cpu"))
    infer_s = time.time() - t_infer0

    video_wh: tuple[int, int] | None = None
    try:
        import imageio.v3 as iio

        vmeta = iio.immeta(video)
        sz = vmeta.get("size")
        if sz and len(sz) == 2:
            video_wh = (int(sz[0]), int(sz[1]))
    except Exception:
        video_wh = None

    meta = export_gem_motion_pt_to_canonical_v3(
        motion_pt,
        soma_assets=soma_dir,
        out_canonical_npz=out_canonical_npz,
        out_raw_npz=out_raw_npz,
        device=args.device,
        video_wh=video_wh,
    )
    meta["infer_runtime_s"] = round(infer_s, 2)
    meta["total_runtime_s"] = round(time.time() - t0, 2)
    meta["camera_mode"] = args.camera_mode
    vram_candidates = [v for v in (infer_peak_vram_gb, meta.pop("fk_peak_vram_gb", None)) if v is not None]
    if vram_candidates:
        meta["peak_vram_gb"] = max(vram_candidates)

    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[GEM-SOMA-OK] {out_canonical_npz.name} | {json.dumps(meta)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
