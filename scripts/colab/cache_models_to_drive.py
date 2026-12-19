#!/usr/bin/env python3
"""Zero-CU Colab CPU Model Cacher for BYOMocap.

Caches BYOMocap extraction models (FlowHMR + 1080p SPAN SR and/or commercial-clean GEM-SOMA
weights & SOMA-X v0.3.3 assets) into Google Drive (`01_models/`) so future Colab GPU runs can
mount/pull directly from Drive without re-downloading from HuggingFace/OpenMMLab on every run.

Supports two automatic transfer modes:
  1. Native mounted Drive (`/content/drive/MyDrive/<root>`) — fastest, zero API rate limits.
  2. `rclone` remote (`<remote>`) with a personal Google Cloud OAuth `client_id` in rclone.conf.

Prerequisites:
  - For `--backend flowhmr` (or `all`):
    * Pre-upload AMASS Extended SMPL-H (`neutral/model.npz`) from https://mano.is.tue.mpg.de/
      to `<drive_root>/01_models/body_models/smplh/neutral/model.npz`.
    * Have HuggingFace access approved for `facebook/sam-3d-body-dinov3` and set `HF_TOKEN`
      (or pass `--hf-token-file`).
  - For `--backend gem_soma`:
    * Zero gated tokens and zero SMPL-H required (all weights & SOMA-X v0.3.3 assets are public).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

_SCRIPTS_COLAB_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_COLAB_DIR))

from run_flowhmr_extract import DINOV3_ARCHIVE_REL_PATH, validate_dinov3_archive  # noqa: E402

# Minimum byte-size guards prevent skipping truncated or partial uploads on Drive.
GEM_WEIGHT_SPECS: tuple[tuple[str, int], ...] = (
    ("body_s240000.ckpt", 1_000_000_000),
    ("vitpose.pth", 1_000_000_000),
    ("motion_native77_e774_s292175.ckpt", 100_000_000),
    ("motion_stats_raw.npz", 1_000),
    ("body_video_native77.yaml", 200),
)
SOMA_ASSET_SPECS: tuple[tuple[str, int], ...] = (
    ("SOMA_neutral.npz", 10_000_000),
    ("SOMA_template_rig.usda", 10_000_000),
    ("SOMA_procedural_transforms.json", 1_000),
)
SPAN_SR_SPEC = (
    "https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl/resolve/main/2xNomosUni_span_multijpg_ldl.safetensors",
    "01_models/upscale_models/2xNomosUni_span_multijpg_ldl.safetensors",
    1_000_000,
)
YOLOX_HUMANART_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "yolox_x_8xb8-300e_humanart-a39d44ed.zip"
)
YOLOX_DOWNLOAD_TIMEOUT_S = 180
BYTES_PER_MB = 1e6
SMPLH_MIN_BYTES = 80_000_000
FLOWHMR_URL_ITEMS: tuple[tuple[str, str, int], ...] = (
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
    SPAN_SR_SPEC,
)
YOLO26M_MIN_BYTES = 20_000_000
SAM3D_MIN_BYTES = 500_000_000
FLOWHMR_CKPT_MIN_BYTES = 500_000_000
SHA256_DISPLAY_PREFIX_LEN = 12
YOLOX_MIN_BYTES = 50_000_000


def _download_yolox_humanart_onnx(stage_dir: Path) -> Path:
    """Download OpenMMLab YOLOX-X HumanArt zip and atomically extract `yolox_humanart.onnx`."""
    zip_tmp = stage_dir / "yolox_humanart.zip.tmp"
    onnx_tmp = stage_dir / "yolox_humanart.onnx.tmp"
    onnx_final = stage_dir / "yolox_humanart.onnx"
    try:
        with urlopen(YOLOX_HUMANART_URL, timeout=YOLOX_DOWNLOAD_TIMEOUT_S) as resp, zip_tmp.open("wb") as z_out:
            shutil.copyfileobj(resp, z_out)
        with ZipFile(zip_tmp) as zf:
            member = next(n for n in zf.namelist() if n.endswith("/end2end.onnx") or n == "end2end.onnx")
            with zf.open(member) as src, onnx_tmp.open("wb") as out_f:
                shutil.copyfileobj(src, out_f)
        os.replace(onnx_tmp, onnx_final)
        return onnx_final
    finally:
        zip_tmp.unlink(missing_ok=True)
        onnx_tmp.unlink(missing_ok=True)


def _is_ephemeral_secret_path(p: Path, stage: Path) -> bool:
    """Only credentials directly in /content or the caller's staging root are ephemeral."""
    try:
        resolved = p.resolve()
        return resolved.parent == Path("/content").resolve() or resolved.parent == stage.resolve()
    except OSError:
        return False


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


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Cache BYOMocap FlowHMR and/or GEM-SOMA models to Google Drive (01_models/)")
    ap.add_argument(
        "--backend",
        default="flowhmr",
        choices=("flowhmr", "gem_soma", "all"),
        help="Which model family to cache into 01_models/ (default: flowhmr)",
    )
    ap.add_argument("--drive-root", default=os.environ.get("BYOMOCAP_DRIVE_ROOT", "/content/drive/MyDrive/byomocap"))
    ap.add_argument("--remote", default=os.environ.get("BYOMOCAP_RCLONE_REMOTE", "gdrive:byomocap"))
    ap.add_argument("--rclone-conf", default="/content/.rclone.conf")
    ap.add_argument("--hf-token-file", default="/content/.hf_token")
    ap.add_argument("--stage-dir", default="/content/byomocap_dl_stage")
    ap.add_argument(
        "--skip-rl-smooth",
        action="store_true",
        help="Skip caching optional RL-smoothed FlowHMR checkpoint (upstream flowhmr_latest.ckpt)",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    root = Path(args.stage_dir)
    root.mkdir(parents=True, exist_ok=True)
    # The caller owns root. Every disposable file, including HF local_dir and
    # manifests before upload, belongs to this invocation alone.
    with tempfile.TemporaryDirectory(prefix="byomocap_", dir=root) as run_dir:
        _cache_models(args, Path(run_dir))


def _cache_models(args: argparse.Namespace, stage: Path) -> None:
    drive_mount = Path(args.drive_root)
    conf = Path(args.rclone_conf)
    token_file = Path(args.hf_token_file)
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
            with tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".tmp", delete=False) as tmp:
                tmp_dst = Path(tmp.name)
            try:
                shutil.copy2(local_path, tmp_dst)
                os.replace(tmp_dst, dst)
            finally:
                tmp_dst.unlink(missing_ok=True)
            print(f"[MOUNT-COPY] {local_path.name} -> {dst} ({local_path.stat().st_size / BYTES_PER_MB:.2f} MB)", flush=True)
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
                print(f"[SKIP-FILE] {target_rel} ({expected_sz / BYTES_PER_MB:.2f} MB)", flush=True)
                continue
            push_file(p, target_rel)

    hf_cache_dir = stage / "hf_cache"

    def clear_hf_cache() -> None:
        if hf_cache_dir.exists():
            shutil.rmtree(hf_cache_dir, ignore_errors=True)

    t_all = time.time()
    ensure_tools()
    hf_token = token_file.read_text().strip() if token_file.exists() else os.environ.get("HF_TOKEN", "")
    from huggingface_hub import hf_hub_download, snapshot_download

    def cache_url_item(url: str, rel: str, min_b: int, target_manifest: list[dict]) -> None:
        sz = drive_file_size(rel)
        if sz >= min_b:
            if use_mount and rel == DINOV3_ARCHIVE_REL_PATH:
                try:
                    root_name, archive_sha = validate_dinov3_archive(drive_mount / rel)
                except Exception as exc:
                    print(
                        f"[REPAIR] Cached {rel} failed integrity check ({exc}); re-downloading.",
                        flush=True,
                    )
                else:
                    print(
                        f"[SKIP] Already cached & verified: {rel} ({sz / BYTES_PER_MB:.2f} MB, "
                        f"root={root_name}, sha256={archive_sha[:SHA256_DISPLAY_PREFIX_LEN]})",
                        flush=True,
                    )
                    target_manifest.append({
                        "path": rel,
                        "size_mb": round(sz / BYTES_PER_MB, 2),
                        "sha256": archive_sha,
                        "root": root_name,
                        "status": "cached",
                    })
                    return
            else:
                print(f"[SKIP] Already cached: {rel} ({sz / BYTES_PER_MB:.2f} MB)", flush=True)
                target_manifest.append({"path": rel, "size_mb": round(sz / BYTES_PER_MB, 2), "status": "cached"})
                return
        dst = stage / Path(rel).name
        try:
            run(["curl", "-fsSL", url, "-o", str(dst)])
            sz = dst.stat().st_size
            assert sz >= min_b, f"Downloaded {rel} too small ({sz} bytes)"
            extra: dict[str, object] = {}
            if rel == DINOV3_ARCHIVE_REL_PATH:
                root_name, archive_sha = validate_dinov3_archive(dst)
                extra = {"sha256": archive_sha, "root": root_name}
                print(
                    f"[VERIFY-OK] {rel}: root={root_name}, sha256={archive_sha[:SHA256_DISPLAY_PREFIX_LEN]}",
                    flush=True,
                )
            push_file(dst, rel)
            target_manifest.append({"path": rel, "size_mb": round(sz / BYTES_PER_MB, 2), **extra, "status": "uploaded"})
        finally:
            dst.unlink(missing_ok=True)

    manifest: list[dict] = []
    gem_manifest: list[dict] = []
    do_flowhmr = args.backend in ("flowhmr", "all")
    do_gem = args.backend in ("gem_soma", "all")
    try:
        if do_flowhmr:
            # 1. Verify pre-uploaded AMASS Extended SMPL-H neutral model under 01_models/
            smplh_rel = "01_models/body_models/smplh/neutral/model.npz"
            smplh_sz = drive_file_size(smplh_rel)
            if smplh_sz > SMPLH_MIN_BYTES:
                print(f"[OK-EXISTING] {smplh_rel} ({smplh_sz / BYTES_PER_MB:.2f} MB)", flush=True)
                manifest.append({"path": smplh_rel, "size_mb": round(smplh_sz / BYTES_PER_MB, 2), "status": "cached"})
            else:
                print(f"[WARN] {smplh_rel} not yet uploaded; download from https://mano.is.tue.mpg.de/ and place there.", flush=True)
                manifest.append({"path": smplh_rel, "status": "missing_user_upload"})

            # 2. Direct URL assets (SMPL J_regressor, DINOv3 hub archive, 2xNomosUni SPAN SR)
            for url, rel, min_b in FLOWHMR_URL_ITEMS:
                cache_url_item(url, rel, min_b, manifest)

            # 3. YOLO26m detector
            yolo_rel = "01_models/flowhmr/ckpts/yolo26m/yolo26m.pt"
            sz = drive_file_size(yolo_rel)
            if sz >= YOLO26M_MIN_BYTES:
                print(f"[SKIP] Already cached: {yolo_rel} ({sz / BYTES_PER_MB:.2f} MB)", flush=True)
                manifest.append({"path": yolo_rel, "size_mb": round(sz / BYTES_PER_MB, 2), "status": "cached"})
            else:
                p = Path(
                    hf_hub_download(
                        "Ultralytics/YOLO26",
                        "yolo26m.pt",
                        local_dir=str(stage / "yolo26m"),
                        cache_dir=str(hf_cache_dir),
                        token=hf_token,
                    )
                )
                sz = p.stat().st_size
                push_file(p, yolo_rel)
                shutil.rmtree(stage / "yolo26m", ignore_errors=True)
                clear_hf_cache()
                manifest.append({"path": yolo_rel, "size_mb": round(sz / BYTES_PER_MB, 2), "status": "uploaded"})

            # 4. Gated SAM 3D Body DINOv3 snapshot
            sam_sentinel = "01_models/flowhmr/ckpts/sam-3d-body-dinov3/model.ckpt"
            sz = drive_file_size(sam_sentinel)
            if sz >= SAM3D_MIN_BYTES:
                print(f"[SKIP] Already cached: {sam_sentinel} ({sz / BYTES_PER_MB:.1f} MB)", flush=True)
                manifest.append({"path": "01_models/flowhmr/ckpts/sam-3d-body-dinov3/", "sentinel_mb": round(sz / BYTES_PER_MB, 1), "status": "cached"})
            else:
                sam_dir = stage / "sam-3d-body-dinov3"
                snapshot_download(
                    "facebook/sam-3d-body-dinov3",
                    local_dir=str(sam_dir),
                    cache_dir=str(hf_cache_dir),
                    token=hf_token,
                )
                push_dir(sam_dir, "01_models/flowhmr/ckpts/sam-3d-body-dinov3")
                sz = (sam_dir / "model.ckpt").stat().st_size
                shutil.rmtree(sam_dir, ignore_errors=True)
                clear_hf_cache()
                manifest.append({"path": "01_models/flowhmr/ckpts/sam-3d-body-dinov3/", "sentinel_mb": round(sz / BYTES_PER_MB, 1), "status": "uploaded"})

            # 5. FlowHMR base (+ optional RL-smoothed `flowhmr_latest`) checkpoints
            variants = ["flowhmr_base"] if args.skip_rl_smooth else ["flowhmr_base", "flowhmr_latest"]
            for variant in variants:
                rel_ckpt = f"01_models/flowhmr/checkpoints/{variant}/{variant}.ckpt"
                sz = drive_file_size(rel_ckpt)
                if sz >= FLOWHMR_CKPT_MIN_BYTES:
                    print(f"[SKIP] Already cached: {rel_ckpt} ({sz / BYTES_PER_MB:.1f} MB)", flush=True)
                    manifest.append({"path": rel_ckpt, "size_mb": round(sz / BYTES_PER_MB, 1), "status": "cached"})
                else:
                    ck_dir = stage / f"fh_{variant}"
                    snapshot_download(
                        "fafsaf1/flowhmr-0.46B",
                        allow_patterns=[f"{variant}/*", "config.json"],
                        local_dir=str(ck_dir),
                        cache_dir=str(hf_cache_dir),
                        token=hf_token,
                    )
                    push_dir(ck_dir, "01_models/flowhmr/checkpoints")
                    sz = (ck_dir / variant / f"{variant}.ckpt").stat().st_size
                    shutil.rmtree(ck_dir, ignore_errors=True)
                    clear_hf_cache()
                    manifest.append({"path": rel_ckpt, "size_mb": round(sz / BYTES_PER_MB, 1), "status": "uploaded"})

            # 6. Write FlowHMR manifest
            mpath = stage / "flowhmr_drive_manifest.json"
            payload = {
                "mode": "mount" if use_mount else "rclone",
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "items": manifest,
            }
            mpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            push_file(mpath, "01_models/flowhmr/flowhmr_drive_manifest.json")
            print(f"FLOWHMR_DRIVE_CACHE_COMPLETE=OK in {time.time() - t_all:.1f}s", flush=True)

        if do_gem:
            # 0. Shared CC BY 4.0 2xNomosUni SPAN SR model (Step 3)
            cache_url_item(*SPAN_SR_SPEC, gem_manifest)

            # 1. Public nvidia/GEM-X weights & config -> 01_models/gem_soma/weights/
            gem_stage = stage / "gem_soma_weights"
            gem_stage.mkdir(parents=True, exist_ok=True)
            for fname, min_b in GEM_WEIGHT_SPECS:
                rel = f"01_models/gem_soma/weights/{fname}"
                sz = drive_file_size(rel)
                if sz >= min_b:
                    print(f"[SKIP] Already cached: {rel} ({sz / BYTES_PER_MB:.2f} MB)", flush=True)
                    gem_manifest.append({"path": rel, "size_mb": round(sz / BYTES_PER_MB, 2), "status": "cached"})
                    continue
                p = Path(
                    hf_hub_download(
                        "nvidia/GEM-X",
                        fname,
                        local_dir=str(gem_stage),
                        cache_dir=str(hf_cache_dir),
                    )
                )
                sz = p.stat().st_size
                assert sz >= min_b, f"Downloaded {rel} too small ({sz} bytes < {min_b})"
                push_file(p, rel)
                p.unlink(missing_ok=True)
                clear_hf_cache()
                gem_manifest.append({"path": rel, "size_mb": round(sz / BYTES_PER_MB, 2), "status": "uploaded"})

            # 2. YOLOX-X HumanArt ONNX (OpenMMLab Apache-2.0) -> 01_models/gem_soma/weights/yolox_humanart.onnx
            yolox_rel = "01_models/gem_soma/weights/yolox_humanart.onnx"
            sz = drive_file_size(yolox_rel)
            if sz >= YOLOX_MIN_BYTES:
                print(f"[SKIP] Already cached: {yolox_rel} ({sz / BYTES_PER_MB:.2f} MB)", flush=True)
                gem_manifest.append({"path": yolox_rel, "size_mb": round(sz / BYTES_PER_MB, 2), "status": "cached"})
            else:
                onnx_final = _download_yolox_humanart_onnx(gem_stage)
                try:
                    sz = onnx_final.stat().st_size
                    assert sz >= YOLOX_MIN_BYTES, f"Extracted {yolox_rel} too small ({sz} bytes)"
                    push_file(onnx_final, yolox_rel)
                    gem_manifest.append({"path": yolox_rel, "size_mb": round(sz / BYTES_PER_MB, 2), "status": "uploaded"})
                finally:
                    onnx_final.unlink(missing_ok=True)
            shutil.rmtree(gem_stage, ignore_errors=True)

            # 3. Public nvidia/SOMA-X@v0.3.3 assets -> 01_models/gem_soma/soma_v0.3.3/
            soma_stage = stage / "gem_soma_assets"
            soma_stage.mkdir(parents=True, exist_ok=True)
            for fname, min_b in SOMA_ASSET_SPECS:
                rel = f"01_models/gem_soma/soma_v0.3.3/{fname}"
                sz = drive_file_size(rel)
                if sz >= min_b:
                    print(f"[SKIP] Already cached: {rel} ({sz / BYTES_PER_MB:.2f} MB)", flush=True)
                    gem_manifest.append({"path": rel, "size_mb": round(sz / BYTES_PER_MB, 2), "status": "cached"})
                    continue
                p = Path(
                    hf_hub_download(
                        "nvidia/SOMA-X",
                        fname,
                        revision="v0.3.3",
                        local_dir=str(soma_stage),
                        cache_dir=str(hf_cache_dir),
                    )
                )
                sz = p.stat().st_size
                assert sz >= min_b, f"Downloaded {rel} too small ({sz} bytes < {min_b})"
                push_file(p, rel)
                p.unlink(missing_ok=True)
                clear_hf_cache()
                gem_manifest.append({"path": rel, "size_mb": round(sz / BYTES_PER_MB, 2), "status": "uploaded"})
            shutil.rmtree(soma_stage, ignore_errors=True)

            # 4. Write GEM-SOMA manifest
            gmpath = stage / "gem_soma_drive_manifest.json"
            gpayload = {
                "backend": "gem_soma",
                "mode": "mount" if use_mount else "rclone",
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "items": gem_manifest,
            }
            gmpath.write_text(json.dumps(gpayload, indent=2) + "\n", encoding="utf-8")
            push_file(gmpath, "01_models/gem_soma/gem_soma_drive_manifest.json")
            print(f"GEM_SOMA_DRIVE_CACHE_COMPLETE=OK in {time.time() - t_all:.1f}s", flush=True)
    finally:
        root = Path(args.stage_dir)
        if _is_ephemeral_secret_path(token_file, root):
            token_file.unlink(missing_ok=True)
        if _is_ephemeral_secret_path(conf, root):
            conf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
