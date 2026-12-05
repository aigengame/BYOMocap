#!/usr/bin/env python3
"""Zero-CU Colab CPU Model Cacher for BYOMocap.

Caches all FlowHMR + 1080p SPAN SR models, body-model regressors, and configs into
Google Drive so future Colab GPU runs can mount/pull directly from Drive without
re-downloading from HuggingFace or uploading HF_TOKEN on every run.

Supports two automatic transfer modes:
  1. Native mounted Drive (`/content/drive/MyDrive/<root>`) — fastest, zero API rate limits.
  2. `rclone` remote (`<remote>`) with a personal Google Cloud OAuth `client_id` in rclone.conf.

Prerequisites:
  - Pre-upload AMASS Extended SMPL-H (`neutral/model.npz`) from https://mano.is.tue.mpg.de/
    to `<drive_root>/01_models/body_models/smplh/neutral/model.npz`.
  - Have HuggingFace access approved for `facebook/sam-3d-body-dinov3` and set `HF_TOKEN`
    (or pass `--hf-token-file`).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def ensure_huggingface_hub() -> None:
    if importlib.util.find_spec("huggingface_hub") is not None:
        return
    pkg = "huggingface_hub>=1.31.0,<3.0"
    uv_bin = shutil.which("uv")
    if uv_bin:
        run([uv_bin, "pip", "install", "--python", sys.executable, "-q", pkg])
    else:
        run([sys.executable, "-m", "pip", "install", "-q", "-U", pkg])


def main() -> None:
    ap = argparse.ArgumentParser(description="Cache BYOMocap FlowHMR + SPAN SR models to Google Drive")
    ap.add_argument("--drive-root", default=os.environ.get("BYOMOCAP_DRIVE_ROOT", "/content/drive/MyDrive/byomocap"))
    ap.add_argument("--remote", default=os.environ.get("BYOMOCAP_RCLONE_REMOTE", "gdrive:byomocap"))
    ap.add_argument("--rclone-conf", default="/content/.rclone.conf")
    ap.add_argument("--hf-token-file", default="/content/.hf_token")
    ap.add_argument("--stage-dir", default="/content/byomocap_dl_stage")
    ap.add_argument("--skip-latest", action="store_true", help="Skip caching optional flowhmr_latest checkpoint")
    args = ap.parse_args()

    drive_mount = Path(args.drive_root)
    conf = Path(args.rclone_conf)
    token_file = Path(args.hf_token_file)
    stage = Path(args.stage_dir)
    stage.mkdir(parents=True, exist_ok=True)
    use_mount = drive_mount.exists()

    def ensure_tools() -> None:
        if not use_mount:
            if not shutil.which("rclone"):
                run(["bash", "-c", "curl -fsSL https://rclone.org/install.sh | bash"])
            assert conf.exists(), f"Missing {conf}; mount Drive at {drive_mount} or provide --rclone-conf"
        ensure_huggingface_hub()

    def drive_file_size(rel_path: str) -> int:
        if use_mount:
            p = drive_mount / rel_path
            return p.stat().st_size if p.exists() else 0
        res = subprocess.run(
            ["rclone", "--config", str(conf), "lsjson", f"{args.remote}/{rel_path}"],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return 0
        try:
            items = json.loads(res.stdout)
            return int(items[0].get("Size", 0)) if items else 0
        except Exception:
            return 0

    def push_file(local_path: Path, rel_path: str) -> None:
        if use_mount:
            dst = drive_mount / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_path, dst)
            print(f"[MOUNT-COPY] {local_path.name} -> {dst} ({local_path.stat().st_size/1e6:.2f} MB)", flush=True)
            return
        run([
            "rclone", "--config", str(conf), "copyto", str(local_path), f"{args.remote}/{rel_path}",
            "--drive-chunk-size=256M", "--tpslimit=2", "--drive-pacer-min-sleep=200ms",
            "--timeout=15m", "--contimeout=60s", "--low-level-retries=15", "--retries=3",
            "--stats=15s", "--stats-one-line", "-v",
        ])

    def push_dir(local_dir: Path, rel_dir: str) -> None:
        for p in sorted(local_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(local_dir).as_posix()
            if rel.startswith(".cache/"):
                continue
            target_rel = f"{rel_dir}/{rel}"
            expected_sz = p.stat().st_size
            if drive_file_size(target_rel) == expected_sz and expected_sz > 0:
                print(f"[SKIP-FILE] {target_rel} ({expected_sz/1e6:.2f} MB)", flush=True)
                continue
            push_file(p, target_rel)

    def clear_hf_cache() -> None:
        hf_cache = Path.home() / ".cache/huggingface/hub"
        if hf_cache.exists():
            shutil.rmtree(hf_cache, ignore_errors=True)

    t_all = time.time()
    ensure_tools()
    hf_token = token_file.read_text().strip() if token_file.exists() else os.environ.get("HF_TOKEN", "")
    from huggingface_hub import hf_hub_download, snapshot_download

    manifest: list[dict] = []
    try:
        # 1. Verify pre-uploaded AMASS Extended SMPL-H neutral model (canonical under 01_models/, with legacy fallback)
        smplh_rel = "01_models/body_models/smplh/neutral/model.npz"
        smplh_sz = drive_file_size(smplh_rel)
        if smplh_sz <= 80_000_000:
            legacy_sz = drive_file_size("body_models/smplh/neutral/model.npz")
            if legacy_sz > 80_000_000:
                smplh_rel = "body_models/smplh/neutral/model.npz"
                smplh_sz = legacy_sz
        if smplh_sz > 80_000_000:
            print(f"[OK-EXISTING] {smplh_rel} ({smplh_sz/1e6:.2f} MB)", flush=True)
            manifest.append({"path": smplh_rel, "size_mb": round(smplh_sz / 1e6, 2), "status": "cached"})
        else:
            print(f"[WARN] {smplh_rel} not yet uploaded; download from https://mano.is.tue.mpg.de/ and place there.", flush=True)
            manifest.append({"path": smplh_rel, "status": "missing_user_upload"})

        # 2. Direct URL assets (SMPL J_regressor, DINOv3 hub archive, 2xNomosUni SPAN SR)
        url_items = [
            (
                "https://raw.githubusercontent.com/zju3dv/GVHMR/main/hmr4d/utils/body_model/smpl_neutral_J_regressor.pt",
                "01_models/flowhmr/assets/body_models/smpl_neutral_J_regressor.pt",
                100_000,
            ),
            (
                "https://github.com/facebookresearch/dinov3/zipball/main",
                "01_models/flowhmr/torch_hub/facebookresearch_dinov3_main.zip",
                100_000,
            ),
            (
                "https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl/resolve/main/2xNomosUni_span_multijpg_ldl.safetensors",
                "01_models/upscale_models/2xNomosUni_span_multijpg_ldl.safetensors",
                1_000_000,
            ),
        ]
        for url, rel, min_b in url_items:
            sz = drive_file_size(rel)
            if sz >= min_b:
                print(f"[SKIP] Already cached: {rel} ({sz/1e6:.2f} MB)", flush=True)
                manifest.append({"path": rel, "size_mb": round(sz / 1e6, 2), "status": "cached"})
                continue
            dst = stage / Path(rel).name
            run(["curl", "-fsSL", url, "-o", str(dst)])
            sz = dst.stat().st_size
            assert sz >= min_b, f"Downloaded {rel} too small ({sz} bytes)"
            push_file(dst, rel)
            dst.unlink(missing_ok=True)
            manifest.append({"path": rel, "size_mb": round(sz / 1e6, 2), "status": "uploaded"})

        # 3. YOLO26m detector
        yolo_rel = "01_models/flowhmr/ckpts/yolo26m/yolo26m.pt"
        sz = drive_file_size(yolo_rel)
        if sz >= 20_000_000:
            print(f"[SKIP] Already cached: {yolo_rel} ({sz/1e6:.2f} MB)", flush=True)
            manifest.append({"path": yolo_rel, "size_mb": round(sz / 1e6, 2), "status": "cached"})
        else:
            p = Path(hf_hub_download("Ultralytics/YOLO26", "yolo26m.pt", local_dir=str(stage / "yolo26m"), token=hf_token))
            sz = p.stat().st_size
            push_file(p, yolo_rel)
            shutil.rmtree(stage / "yolo26m", ignore_errors=True)
            clear_hf_cache()
            manifest.append({"path": yolo_rel, "size_mb": round(sz / 1e6, 2), "status": "uploaded"})

        # 4. Gated SAM 3D Body DINOv3 snapshot
        sam_sentinel = "01_models/flowhmr/ckpts/sam-3d-body-dinov3/model.ckpt"
        sz = drive_file_size(sam_sentinel)
        if sz >= 500_000_000:
            print(f"[SKIP] Already cached: {sam_sentinel} ({sz/1e6:.1f} MB)", flush=True)
            manifest.append({"path": "01_models/flowhmr/ckpts/sam-3d-body-dinov3/", "sentinel_mb": round(sz / 1e6, 1), "status": "cached"})
        else:
            sam_dir = stage / "sam-3d-body-dinov3"
            if not (sam_dir / "model.ckpt").exists():
                snapshot_download("facebook/sam-3d-body-dinov3", local_dir=str(sam_dir), token=hf_token)
            push_dir(sam_dir, "01_models/flowhmr/ckpts/sam-3d-body-dinov3")
            sz = (sam_dir / "model.ckpt").stat().st_size
            shutil.rmtree(sam_dir, ignore_errors=True)
            clear_hf_cache()
            manifest.append({"path": "01_models/flowhmr/ckpts/sam-3d-body-dinov3/", "sentinel_mb": round(sz / 1e6, 1), "status": "uploaded"})

        # 5. FlowHMR base (+ optional latest) checkpoints
        variants = ["flowhmr_base"] if args.skip_latest else ["flowhmr_base", "flowhmr_latest"]
        for variant in variants:
            rel_ckpt = f"01_models/flowhmr/checkpoints/{variant}/{variant}.ckpt"
            sz = drive_file_size(rel_ckpt)
            if sz >= 500_000_000:
                print(f"[SKIP] Already cached: {rel_ckpt} ({sz/1e6:.1f} MB)", flush=True)
                manifest.append({"path": rel_ckpt, "size_mb": round(sz / 1e6, 1), "status": "cached"})
            else:
                ck_dir = stage / f"fh_{variant}"
                snapshot_download(
                    "fafsaf1/flowhmr-0.46B",
                    allow_patterns=[f"{variant}/*", "config.json"],
                    local_dir=str(ck_dir),
                    token=hf_token,
                )
                push_dir(ck_dir, "01_models/flowhmr/checkpoints")
                sz = (ck_dir / variant / f"{variant}.ckpt").stat().st_size
                shutil.rmtree(ck_dir, ignore_errors=True)
                clear_hf_cache()
                manifest.append({"path": rel_ckpt, "size_mb": round(sz / 1e6, 1), "status": "uploaded"})

        # 6. Write manifest
        mpath = stage / "flowhmr_drive_manifest.json"
        payload = {
            "mode": "mount" if use_mount else "rclone",
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "items": manifest,
        }
        mpath.write_text(json.dumps(payload, indent=2) + "\n")
        push_file(mpath, "01_models/flowhmr/flowhmr_drive_manifest.json")
        print(f"FLOWHMR_DRIVE_CACHE_COMPLETE=OK in {time.time() - t_all:.1f}s", flush=True)
    finally:
        token_file.unlink(missing_ok=True)
        conf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
