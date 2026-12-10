#!/usr/bin/env python3
"""GPU Runner (Colab L4/A100 or Local CUDA): NVIDIA GEM-X (`GEM-SOMA`, 77-joint SOMA) extractor.

Part of BYOMocap's commercial-clean SMPL-free Domain 2 pipeline (Issue #32):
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
import time
from typing import Any
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
LOCAL_DIR = REPO_ROOT / "scripts" / "local"
if str(LOCAL_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_DIR))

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


def default_work_dir() -> Path:
    if os.access("/content", os.W_OK):
        return Path("/content/work_gem_soma")
    return Path("./work_gem_soma")


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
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
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _ensure_gem_installed(work_dir: Path) -> Path:
    gem_repo = work_dir / "GEM-X"
    if not gem_repo.exists():
        _run(["git", "clone", "--depth", "1", "https://github.com/NVlabs/GEM-X.git", str(gem_repo)])

    if str(gem_repo) not in sys.path:
        sys.path.insert(0, str(gem_repo))
    importlib.invalidate_caches()

    if importlib.util.find_spec("gem") is None or importlib.util.find_spec("soma") is None:
        _run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[video]"], cwd=gem_repo)
        importlib.invalidate_caches()
    if importlib.util.find_spec("huggingface_hub") is None:
        _run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
        importlib.invalidate_caches()
    return gem_repo


def _ensure_weights_and_soma_assets(
    gem_repo: Path,
    *,
    soma_assets_override: str | None,
    drive_root: Path | None,
) -> tuple[Path, Path, Path]:
    """Download or reuse cached GEM-X checkpoints, YOLOX HumanArt ONNX, and SOMA v0.3.3 assets."""
    from huggingface_hub import hf_hub_download

    weights_dir = gem_repo / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    soma_dir = Path(soma_assets_override).resolve() if soma_assets_override else (gem_repo / "assets" / "soma")
    soma_dir.mkdir(parents=True, exist_ok=True)

    cache_weights = (drive_root / "gem_soma" / "weights") if drive_root and drive_root.exists() else None
    cache_soma = (drive_root / "gem_soma" / "soma_v0.3.3") if drive_root and drive_root.exists() else None

    for fname in GEM_WEIGHT_FILES:
        dst = weights_dir / fname
        if dst.is_file():
            continue
        if cache_weights and (cache_weights / fname).is_file():
            dst.symlink_to((cache_weights / fname).resolve())
            print(f"[CACHE-LINK] {dst.name}", flush=True)
            continue
        print(f"[HF-DOWNLOAD] nvidia/GEM-X :: {fname}", flush=True)
        hf_hub_download(repo_id="nvidia/GEM-X", filename=fname, local_dir=str(weights_dir))
        if cache_weights:
            cache_weights.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, cache_weights / fname)

    yolox_dst = weights_dir / "yolox_humanart.onnx"
    if not yolox_dst.is_file():
        if cache_weights and (cache_weights / "yolox_humanart.onnx").is_file():
            yolox_dst.symlink_to((cache_weights / "yolox_humanart.onnx").resolve())
            print("[CACHE-LINK] yolox_humanart.onnx", flush=True)
        else:
            zip_tmp = weights_dir / "yolox_humanart.zip"
            print(f"[DOWNLOAD] {YOLOX_HUMANART_URL}", flush=True)
            urlretrieve(YOLOX_HUMANART_URL, zip_tmp)
            with ZipFile(zip_tmp) as zf:
                member = next(n for n in zf.namelist() if n.endswith("/end2end.onnx") or n == "end2end.onnx")
                with zf.open(member) as src, yolox_dst.open("wb") as out_f:
                    shutil.copyfileobj(src, out_f)
            zip_tmp.unlink(missing_ok=True)
            if cache_weights:
                cache_weights.mkdir(parents=True, exist_ok=True)
                shutil.copy2(yolox_dst, cache_weights / "yolox_humanart.onnx")

    for fname in SOMA_ASSET_FILES:
        dst = soma_dir / fname
        if dst.is_file():
            continue
        if cache_soma and (cache_soma / fname).is_file():
            dst.symlink_to((cache_soma / fname).resolve())
            print(f"[CACHE-LINK] soma/{fname}", flush=True)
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
    max_tol_m: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Align SOMA-X `transforms` `(T, 77|78, 4, 4)` with public 77-joint `joints` `(T, 77, 3)`.

    SOMA-X 0.3.3 prepends an internal scene-root entry at index 0 of `transforms` (78 entries total)
    while `joints` exposes the 77 public SOMA joints (indices 1..77). Slices index 0 when present
    and enforces strict numerical translation agreement against `joints_w`.
    """
    tf_aligned = np.asarray(tf_np, dtype=np.float64)
    rest_aligned = np.asarray(rest_tf_np, dtype=np.float64)
    j_ref = np.asarray(joints_w, dtype=np.float64)
    if tf_aligned.ndim != 4 or tf_aligned.shape[-2:] != (4, 4):
        raise ValueError(f"Expected transforms shape (T, J, 4, 4), got {tf_aligned.shape}")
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
    return tf_aligned, rest_aligned, pos_align_err


def export_gem_motion_pt_to_canonical_v3(
    motion_pt: Path,
    *,
    soma_assets: Path,
    out_canonical_npz: Path,
    out_raw_npz: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run SOMA-X 0.3.3 IEEE FP32 FK on GEM-X `motion.pt` and emit lossless SOMA + CanonicalMotion v3."""
    import torch
    from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
    from gem.inference.timing import prediction_fps

    saved = torch.load(motion_pt, map_location="cpu", weights_only=False)
    fps_val = float(prediction_fps(saved))
    params_g = saved["pred_soma_params_global"]

    # Ensure batch dim [1, T, ...]
    def _ensure_bt(x: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(x, dtype=torch.float32)
        if t.ndim == 2 and t.shape[-1] in (3, 57, 128, 228):
            return t.unsqueeze(0)
        if t.ndim == 3 and t.shape[-2:] == (76, 3):
            return t.unsqueeze(0)
        return t

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    go = _ensure_bt(params_g["global_orient"]).to(dev)
    bp = _ensure_bt(params_g["body_pose"]).to(dev)
    ident = _ensure_bt(params_g["identity_coeffs"]).to(dev)
    scales = _ensure_bt(params_g["scale_params"]).to(dev)
    transl = _ensure_bt(params_g["transl"]).to(dev)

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
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    joints_w = fk_out["joints"][0].detach().cpu().numpy().astype(np.float64)  # (T, 77, 3)
    tf_w = fk_out["transforms"]
    rest_tf = rest_out["transforms"]
    if tf_w is None or rest_tf is None:
        raise RuntimeError(
            "SOMA-X runtime did not return `transforms` (4x4 joint matrices) from FK. "
            f"Available keys: {sorted(fk_out.keys())}"
        )
    tf_np = tf_w[0].detach().cpu().numpy().astype(np.float64)  # (T, 77|78, 4, 4)
    rest_tf_np = rest_tf[0, 0].detach().cpu().numpy().astype(np.float64)  # (77|78, 4, 4)
    tf_np, rest_tf_np, pos_align_err = align_soma_fk_transforms(tf_np, rest_tf_np, joints_w)
    rot_w = tf_np[:, :, :3, :3]  # (T, 77, 3, 3)
    rest_rot_w = rest_tf_np[:, :3, :3]  # (77, 3, 3)
    rest_pos_w = rest_out["joints"][0, 0].detach().cpu().numpy().astype(np.float64)  # (77, 3)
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

    motion_v3 = mc.soma77_to_canonical_v3(
        rot_w,
        joints_w,
        fps=fps_val,
        soma_rest_rot_world=rest_rot_w,
        backend="gem_soma",
        license_tier="commercial_clean",
        native_sidecar_path=out_raw_npz.name,
        derive_hands=True,
    )
    mc.save_canonical_motion_v3(motion_v3, out_canonical_npz)

    # Standardized Domain 2 telemetry matching FlowHMR metrics
    pos = motion_v3.joint_pos_world
    i_hips = motion_v3.joint_index("hips")
    i_fl = motion_v3.joint_index("foot.L")
    i_fr = motion_v3.joint_index("foot.R")
    ank_y = np.minimum(pos[:, i_fl, 1], pos[:, i_fr, 1])
    k_edge = min(8, max(1, len(ank_y) // 4))
    pel_xz = pos[:, i_hips, [0, 2]]
    lunge_m = float(np.linalg.norm(pel_xz - pel_xz[0], axis=-1).max())
    acc_body = np.diff(pos, n=2, axis=0) if len(pos) >= 3 else np.zeros((1, 1, 3))
    body_jitter_mm = float(np.sqrt(np.mean(np.sum(acc_body ** 2, axis=-1))) * 1000.0)
    h_conf = motion_v3.hand_conf if motion_v3.hand_conf is not None else np.zeros((len(pos), 2))

    return {
        "backend": "gem_soma",
        "license_tier": "commercial_clean",
        "T": int(motion_v3.num_frames),
        "fps": round(float(fps_val), 3),
        "floor_drift_cm": round(abs(float(np.median(ank_y[-k_edge:]) - np.median(ank_y[:k_edge]))) * 100.0, 2),
        "floor_span_cm": round(float(ank_y.max() - ank_y.min()) * 100.0, 2),
        "pelvis_lunge_span_m": round(lunge_m, 4),
        "body_jitter_mm": round(body_jitter_mm, 2),
        "hand_valid_ratio_L": round(float(np.mean(h_conf[:, 0] > 0.5)), 4),
        "hand_valid_ratio_R": round(float(np.mean(h_conf[:, 1] > 0.5)), 4),
        "postprocessed": bool(saved.get("postprocessing")),
        "coordinate_check": coord_check,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    d_work = default_work_dir()
    d_drive = "/content/drive/MyDrive/byomocap" if os.access("/content", os.W_OK) else ""
    ap = argparse.ArgumentParser(description="BYOMocap GPU Runner: NVIDIA GEM-X (GEM-SOMA) -> CanonicalMotion v3")
    ap.add_argument("--video", required=True, help="Input 1080p slow-motion video (.mp4)")
    ap.add_argument("--tag", default="clip", help="Output filename prefix")
    ap.add_argument("--camera-mode", default="static", choices=("static", "dynamic"), help="Camera mode")
    ap.add_argument("--postprocess", dest="postprocess", action="store_true", default=True, help="Enable GEM Contact/IK")
    ap.add_argument("--no-postprocess", dest="postprocess", action="store_false", help="Export raw GEM-SOMA prediction")
    ap.add_argument("--soma-assets", default=None, help="Optional path to SOMA v0.3.3 assets directory")
    ap.add_argument("--gem-config", default=None, help="Optional path to body_video_native77.yaml")
    ap.add_argument("--work-dir", default=str(d_work), help="Working directory for GEM-X checkout & caches")
    ap.add_argument("--drive-root", default=os.environ.get("BYOMOCAP_DRIVE_ROOT", d_drive), help="Optional cache root")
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
    gem_repo = _ensure_gem_installed(work_dir)
    _, soma_dir, default_cfg = _ensure_weights_and_soma_assets(
        gem_repo,
        soma_assets_override=args.soma_assets,
        drive_root=drive_root,
    )
    cfg_yaml = Path(args.gem_config).resolve() if args.gem_config else default_cfg

    motion_pt = out_dir / f"{args.tag}_gem_motion.pt"
    out_raw_npz = out_dir / f"{args.tag}_gem_soma_raw.npz"
    out_canonical_npz = out_dir / f"{args.tag}_gem_soma_canonical_v3.npz"
    out_meta = out_dir / f"{args.tag}_gem_soma_meta.json"

    env = os.environ.copy()
    env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

    gem_infer_bin = shutil.which("gem-infer")
    infer_cmd = (
        [gem_infer_bin] if gem_infer_bin else [sys.executable, "-m", "gem.inference"]
    ) + [
        "motion-video",
        "--task", "body",
        "--input", str(video),
        "--config", str(cfg_yaml),
        "--device", args.device,
        "--output", str(motion_pt),
    ]
    if args.camera_mode == "static":
        infer_cmd.extend(["--camera-mode", "static"])
    if args.postprocess:
        infer_cmd.extend(["--postprocess", "--soma-assets", str(soma_dir)])

    t_infer0 = time.time()
    _run(infer_cmd, cwd=gem_repo, env=env)
    infer_s = time.time() - t_infer0

    meta = export_gem_motion_pt_to_canonical_v3(
        motion_pt,
        soma_assets=soma_dir,
        out_canonical_npz=out_canonical_npz,
        out_raw_npz=out_raw_npz,
        device=args.device,
    )
    meta["infer_runtime_s"] = round(infer_s, 2)
    meta["total_runtime_s"] = round(time.time() - t0, 2)
    meta["camera_mode"] = args.camera_mode

    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[GEM-SOMA-OK] {out_canonical_npz.name} | {json.dumps(meta)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
