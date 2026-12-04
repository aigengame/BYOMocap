#!/usr/bin/env python3
"""End-to-End Full ComfyUI Pipeline Runner & Verifier (Colab L4/A100/H100 or Local CUDA).

Executes the complete BYOMocap pipeline inside ONE unified ComfyUI prompt graph:
  LoadImage (Proxy Actor v2)
    -> Open-Source Full 33B MiniMax-H3 (`MiniMaxH3ImageToVideo`, INT8_CONVROT / BF16)
    -> `VAEDecode` -> `BYOMocapSaveVideo` (720p @ 24fps CRF 15 MP4 + flush ComfyUI RAM/VRAM)
    -> `BYOMocapSpanSR` (streaming FP16 1920x1080 2xNomosUni SPAN SR)
    -> `BYOMocapFlowHMR` (auto-releases ComfyUI VRAM -> `flowhmr_base` + `--static_camera`)
    -> `BYOMocapWiLoRHands` (1280 + 3D Wrist ROI -> NPZ + ComfyUI QC `IMAGE`)
    -> `BYOMocapFuseBodyHands` (circular-mean world-yaw fusion -> `motion_fullbody_v2.npz`)
    -> `BYOMocapBlenderCoupledIK` (Headless Blender -> Gate-4 QA + decoupled `.glb`)

Usage (Colab L4 with Drive or rclone cache):
    python3 scripts/colab/run_comfyui_e2e_verify.py \
        --repo-dir /content/BYOMocap \
        --drive-root /content/drive/MyDrive/byomocap \
        --tag e2e_thrust
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

SPAN_URL = (
    "https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl/resolve/main/"
    "2xNomosUni_span_multijpg_ldl.safetensors"
)
BLENDER_VERSION = "5.2.1"
BLENDER_TARBALL = f"blender-{BLENDER_VERSION}-linux-x64.tar.xz"
BLENDER_URL = f"https://download.blender.org/release/Blender5.2/{BLENDER_TARBALL}"

DEFAULT_THRUST_PROMPT = (
    "Realistic motion-capture studio footage, static locked-off tripod camera at true 35-degree oblique angle, "
    "wide full-body shot, flat even shadowless studio lighting, seamless light-gray cyclorama background, "
    "crisp diagonal light-gray perspective grid floor, filmed in crisp 0.5x slow motion, razor-sharp focus, "
    "zero motion blur, zero camera movement, no zoom, no pan, no cuts.\n\n"
    "Subject: The exact athletic martial artist in the skin-tight matte dark charcoal compression "
    "long-sleeve shirt and leggings with 10 thin bright cyan tracking bands (shoulders, elbows, wrists, knees, ankles), "
    "bare hands, holding the completely straight, rigid, unbent 2.1-meter terracotta-brown wooden bo staff with bright orange tape wraps at both ends.\n\n"
    "Timeline (Two-Handed Straight Bo-Staff Spear Thrust):\n"
    "[0s-0.5s] Rooted firmly in a back-weighted coiled thrust stance on the diagonal floor grid, right hand (front) palm-up cradling the shaft and left hand (rear) palm-down gripping near the rear orange tail.\n"
    "[0.5s-1.5s] Explosively driving off the rear left foot, lunging powerfully forward-left into a deep front bow stance while the rear left hand pistons straight forward-left like a spear, sliding the completely rigid straight horizontal wooden staff smoothly through the front palm-up right hand to extend the front orange striking tip far forward-left at chest height. Both bare hands remain clear and unobstructed; the staff stays 100% straight, horizontal, and rigid.\n"
    "[1.5s-2.2s] Crisp full-extension spear-thrust hold at peak reach forward-left with both feet planted flat and solid on the floor grid.\n"
    "[2.2s-3.0s] Smoothly retracts hips and pulls the rigid horizontal staff straight back along the same line into guard stance.\n"
    "Camera: 100% locked static tripod, zero camera shake or zoom, keeping head, both feet, both bare hands, and both bright orange staff tips strictly inside frame at all times."
)


def run(cmd: list[str], *, cwd: Path | None = None, check: bool = True) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0 and check:
        raise subprocess.CalledProcessError(rc, cmd)


def http_json(url: str, payload: dict | None = None, timeout: int = 60):
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode())
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode().strip()
            return json.loads(txt) if txt else {}
    except urllib.error.HTTPError as e:
        print(f"[HTTP {e.code}] {url} -> {e.read().decode(errors='replace')[:2000]}", flush=True)
        raise


def rclone_pull(rclone_conf: Path, remote_path: str, dst: Path) -> bool:
    if not rclone_conf.exists():
        return False
    if not shutil.which("rclone"):
        run(["bash", "-c", "curl -fsSL https://rclone.org/install.sh | bash"], check=False)
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["rclone", "--config", str(rclone_conf), "copyto", remote_path, str(dst)],
        check=False,
    )
    return res.returncode == 0 and dst.exists()


def ensure_blender(blender_dir: Path, drive_root: Path, rclone_conf: Path, drive_blender_remote: str) -> Path:
    exe = blender_dir / "blender"
    if exe.exists():
        return exe
    run([
        "apt-get", "-qq", "update",
    ], check=False)
    run([
        "apt-get", "-qq", "install", "-y",
        "aria2", "ffmpeg", "libxi6", "libxxf86vm1", "libxfixes3",
        "libxrender1", "libgl1", "libxkbcommon0", "libsm6", "libegl1",
    ], check=False)

    tar_p = Path("/tmp") / BLENDER_TARBALL
    if not tar_p.exists():
        drive_cand = drive_root / "00_infra/blender" / BLENDER_TARBALL
        if drive_cand.exists():
            shutil.copy2(drive_cand, tar_p)
        elif drive_blender_remote and rclone_pull(rclone_conf, drive_blender_remote, tar_p):
            pass
        else:
            run(["aria2c", "-x", "16", "-s", "16", "-d", "/tmp", "-o", BLENDER_TARBALL, BLENDER_URL])

    blender_dir.mkdir(parents=True, exist_ok=True)
    run(["tar", "-xf", str(tar_p), "--strip-components=1", "-C", str(blender_dir)])
    tar_p.unlink(missing_ok=True)
    assert exe.exists(), f"Blender binary missing after extract: {exe}"
    run([str(exe), "--version"])
    return exe


def ensure_comfy_and_deps(comfy_dir: Path, repo_dir: Path, wilor_dir: Path) -> None:
    if not comfy_dir.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(comfy_dir)])
        req_lines = []
        for ln in (comfy_dir / "requirements.txt").read_text().splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            pkg = s.split("=")[0].split(">")[0].split("<")[0].split("!")[0].split("[")[0].strip().lower()
            if pkg in ("torch", "torchvision", "torchaudio"):
                continue
            req_lines.append(s)
        Path("/tmp/comfy_req.txt").write_text("\n".join(req_lines) + "\n")
        run([sys.executable, "-m", "pip", "install", "-q", "-r", "/tmp/comfy_req.txt"])

    # Link BYOMocap repository directly into ComfyUI/custom_nodes/BYOMocap
    cn_dst = comfy_dir / "custom_nodes" / "BYOMocap"
    if cn_dst.resolve() == repo_dir.resolve():
        print(f"[CUSTOM_NODE] Repo already installed in-place at {cn_dst}", flush=True)
    else:
        if cn_dst.is_symlink() or cn_dst.exists():
            if cn_dst.is_symlink():
                cn_dst.unlink()
            else:
                shutil.rmtree(cn_dst)
        cn_dst.symlink_to(repo_dir.resolve(), target_is_directory=True)
        print(f"[CUSTOM_NODE] Linked {cn_dst} -> {repo_dir.resolve()}", flush=True)

    # Install WiLoR-mini + FlowHMR shared lightweight deps
    if not wilor_dir.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/warmshao/WiLoR-mini.git", str(wilor_dir)])
    run([
        sys.executable, "-m", "pip", "install", "-q",
        "torchsde", "smplx==0.1.28", "timm", "einops", "scikit-image", "roma",
        "opencv-python-headless", "pyyaml", "spandrel", "ultralytics==8.4.216",
    ])
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(wilor_dir)])


def ensure_span_model(comfy_dir: Path, drive_root: Path, rclone_conf: Path, remote_root: str) -> str:
    fname = "2xNomosUni_span_multijpg_ldl.safetensors"
    dst = comfy_dir / "models/upscale_models" / fname
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return fname
    cand = drive_root / "01_models/upscale_models" / fname
    if cand.exists():
        shutil.copy2(cand, dst)
        return fname
    if rclone_pull(rclone_conf, f"{remote_root}/01_models/upscale_models/{fname}", dst):
        return fname
    run(["curl", "-fsSL", SPAN_URL, "-o", str(dst)])
    return fname


def build_full_e2e_graph(
    base_url: str,
    *,
    models: dict[str, str] | None,
    comfy_dir: Path,
    span_model_name: str,
    start_img_name: str,
    prompt_text: str,
    width: int,
    height: int,
    length: int,
    steps: int,
    seed: int,
    tag: str,
    out_root: Path,
    work_dir: Path,
    drive_root: Path,
    remote_root: str,
    smplh_npz: str,
    blender_exe: Path,
    blend_in: str,
    action_filter: str,
    skip_h3_video: str,
) -> dict:
    info_all = http_json(f"{base_url}/object_info")
    required_byo = [
        "BYOMocapSaveVideo",
        "BYOMocapSpanSR",
        "BYOMocapFlowHMR",
        "BYOMocapWiLoRHands",
        "BYOMocapFuseBodyHands",
        "BYOMocapBlenderCoupledIK",
    ]
    missing = [n for n in required_byo if n not in info_all]
    assert not missing, f"BYOMocap custom nodes failed to register in ComfyUI: {missing}"
    print(f"[COMFY] Verified all 6 BYOMocap custom nodes registered!", flush=True)

    wf: dict = {}
    if skip_h3_video:
        # Downstream-only ComfyUI E2E (Steps 3-7) from existing video
        wf["100"] = {
            "class_type": "BYOMocapSpanSR",
            "inputs": {
                "video_path": skip_h3_video,
                "out_dir": str((out_root / "video").resolve()),
                "tag": tag,
                "target_width": 1920,
                "target_height": 1080,
                "crf": 15,
                "model_path": str((comfy_dir / "models/upscale_models" / span_model_name).resolve()),
                "python_exe": "",
                "free_comfy_vram": True,
            },
        }
        video_1080p_ref = ["100", 0]
    else:
        assert models is not None
        clip_info = info_all["CLIPLoader"]
        clip_types = clip_info["input"]["required"]["type"][0]
        clip_type = next((t for t in clip_types if "minimax" in t.lower()), "minimax")
        h3_nodes = sorted(k for k in info_all.keys() if "minimax" in k.lower() or "h3" in k.lower())
        local_h3 = [k for k in h3_nodes if "cloud" not in k.lower() and "hailuo" not in k.lower()]
        h3_cls = "MiniMaxH3ImageToVideo" if "MiniMaxH3ImageToVideo" in info_all else next(
            k for k in local_h3 if "image" in k.lower() or "i2v" in k.lower() or "video" in k.lower()
        )
        spec = info_all[h3_cls]
        all_keys = set(spec["input"].get("required", {}).keys()) | set(spec["input"].get("optional", {}).keys())
        print(f"[COMFY] Using open-source {h3_cls} (keys={sorted(all_keys)})", flush=True)

        h3_inputs: dict = {}
        if "prompt" in all_keys:
            h3_inputs["prompt"] = prompt_text
        elif "positive" in all_keys:
            h3_inputs["positive"] = ["2b", 0]
        for k, v in (("width", width), ("height", height), ("length", length), ("batch_size", 1)):
            if k in all_keys:
                h3_inputs[k] = v
        if "clip" in all_keys:
            h3_inputs["clip"] = ["2", 0]
        if "vae" in all_keys:
            h3_inputs["vae"] = ["3", 0]
        for cand in ("start_image", "first_frame", "first_image", "image", "ref_image"):
            if cand in all_keys:
                h3_inputs[cand] = ["4", 0]
                break

        outs = [str(o).upper() for o in spec.get("output", [])]
        cond_idx = outs.index("CONDITIONING") if "CONDITIONING" in outs else 0
        lat_idx = outs.index("LATENT") if "LATENT" in outs else 1

        wf.update({
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": models["diff"], "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": models["te"], "type": clip_type, "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": models["vae"]}},
            "4": {"class_type": "LoadImage", "inputs": {"image": start_img_name}},
            "5": {"class_type": h3_cls, "inputs": h3_inputs},
            "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
            "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
            "8": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
            "9": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5", cond_idx]}},
            "10": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["6", 0],
                    "guider": ["9", 0],
                    "sampler": ["7", 0],
                    "sigmas": ["8", 0],
                    "latent_image": ["5", lat_idx],
                },
            },
            "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
            # Stream 720p MP4 straight to disk and flush 33B H3 RAM/VRAM before 1080p SPAN SR
            "12": {
                "class_type": "BYOMocapSaveVideo",
                "inputs": {
                    "images": ["11", 0],
                    "output_dir": str((out_root / "video").resolve()),
                    "filename_prefix": f"{tag}_720p",
                    "fps": 24.0,
                    "crf": 15,
                    "free_comfy_vram": True,
                },
            },
            # Streaming FP16 1080p SPAN SR in isolated subprocess (<200 MB RAM, ~12s on L4)
            "13": {
                "class_type": "BYOMocapSpanSR",
                "inputs": {
                    "video_path": ["12", 0],
                    "out_dir": str((out_root / "video").resolve()),
                    "tag": tag,
                    "target_width": 1920,
                    "target_height": 1080,
                    "crf": 15,
                    "model_path": str((comfy_dir / "models/upscale_models" / span_model_name).resolve()),
                    "python_exe": "",
                    "free_comfy_vram": True,
                },
            },
        })
        if "positive" in h3_inputs:
            wf["2b"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["2", 0]}}
        video_1080p_ref = ["13", 0]

    # Domain 2 & 3 (Steps 4-7): FlowHMR -> WiLoR-mini -> Fuse -> Headless Blender Coupled IK -> glTF 2.0
    wf.update({
        "20": {
            "class_type": "BYOMocapFlowHMR",
            "inputs": {
                "video_path": video_1080p_ref,
                "tag": tag,
                "also_latest": False,
                "out_dir": str((out_root / "flowhmr").resolve()),
                "work_dir": str(work_dir.resolve()),
                "smplh_npz": smplh_npz,
                "drive_root": str(drive_root),
                "rclone_remote": remote_root,
                "python_exe": "",
                "free_comfy_vram": True,
            },
        },
        "21": {
            "class_type": "BYOMocapWiLoRHands",
            "inputs": {
                "video_path": video_1080p_ref,
                "body_fk_npz": ["20", 0],
                "tag": tag,
                "out_dir": str((out_root / "wilor").resolve()),
                "det_imgsz_max": 1280,
                "wrist_roi": "fallback",
                "config_path": "configs/pipeline.example.yaml",
                "python_exe": "",
                "free_comfy_vram": True,
            },
        },
        "22": {
            "class_type": "SaveImage",
            "inputs": {"images": ["21", 1], "filename_prefix": f"{tag}_wilor_qc"},
        },
        "23": {
            "class_type": "BYOMocapFuseBodyHands",
            "inputs": {
                "flowhmr_fk_npz": ["20", 0],
                "wilor_npz": ["21", 0],
                "tag": tag,
                "out_dir": str((out_root / "fused").resolve()),
                "python_exe": "",
            },
        },
        "24": {
            "class_type": "BYOMocapBlenderCoupledIK",
            "inputs": {
                "fullbody_npz": ["23", 0],
                "rig_profile": "configs/rig_profiles/biped_arp_staff.json",
                "action_config": "configs/examples/thrust_leap_slam.json",
                "action_filter": action_filter,
                "tag": tag,
                "out_dir": str((out_root / "export").resolve()),
                "blend_in": blend_in,
                "blender_exe": str(blender_exe),
                "render_qc": False,
            },
        },
    })
    return wf


def main() -> None:
    ap = argparse.ArgumentParser(description="Run and verify BYOMocap Full ComfyUI E2E Pipeline")
    ap.add_argument("--repo-dir", default="/content/BYOMocap")
    ap.add_argument("--comfy-dir", default="/content/ComfyUI")
    ap.add_argument("--blender-dir", default="/content/blender")
    ap.add_argument("--wilor-dir", default="/content/WiLoR-mini")
    ap.add_argument("--work-dir", default="/content")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/byomocap")
    ap.add_argument("--remote-root", default="gdrive:byomocap")
    ap.add_argument("--blender-remote", default="")
    ap.add_argument("--rclone-conf", default="/content/.rclone.conf")
    ap.add_argument("--smplh-npz", default="")
    ap.add_argument("--blend-in", default="AUTO_TEST_RIG")
    ap.add_argument("--action-filter", default="staff_light_thrust")
    ap.add_argument("--start-image", default="")
    ap.add_argument("--prompt", default=DEFAULT_THRUST_PROMPT)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--length", type=int, default=73)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="e2e_thrust")
    ap.add_argument("--out-root", default="/content/byomocap_e2e_out")
    ap.add_argument("--bundle-tar", default="/content/byomocap_e2e_bundle.tar")
    ap.add_argument("--skip-h3-video", default="", help="Optional existing MP4 to skip H3 generation and test Steps 3-7")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    t0 = time.time()
    repo_dir = Path(args.repo_dir).resolve()
    comfy_dir = Path(args.comfy_dir).resolve()
    blender_dir = Path(args.blender_dir).resolve()
    wilor_dir = Path(args.wilor_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    drive_root = Path(args.drive_root)
    rclone_conf = Path(args.rclone_conf)
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(repo_dir / "scripts/colab"))
    import run_minimax_h3_video as h3_mod

    blender_exe = ensure_blender(blender_dir, drive_root, rclone_conf, args.blender_remote)
    ensure_comfy_and_deps(comfy_dir, repo_dir, wilor_dir)
    span_name = ensure_span_model(comfy_dir, drive_root, rclone_conf, args.remote_root)

    start_img = Path(args.start_image).resolve() if args.start_image else (repo_dir / "showcase/actor_ref/proxy_actor_v2_35deg_master.png")
    assert start_img.exists(), f"Missing start image: {start_img}"
    in_dir = comfy_dir / "input"
    in_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(start_img, in_dir / start_img.name)

    models = None
    vram_mb = 24000
    if not args.skip_h3_video:
        models, vram_mb = h3_mod.select_h3_models(comfy_dir, drive_root if drive_root.exists() else None)

    proc = h3_mod.ensure_comfy_server(comfy_dir, args.port, vram_mb)
    base_url = f"http://127.0.0.1:{args.port}"
    try:
        wf = build_full_e2e_graph(
            base_url,
            models=models,
            comfy_dir=comfy_dir,
            span_model_name=span_name,
            start_img_name=start_img.name,
            prompt_text=args.prompt,
            width=args.width,
            height=args.height,
            length=args.length,
            steps=args.steps,
            seed=args.seed,
            tag=args.tag,
            out_root=out_root,
            work_dir=work_dir,
            drive_root=drive_root,
            remote_root=args.remote_root,
            smplh_npz=args.smplh_npz,
            blender_exe=blender_exe,
            blend_in=args.blend_in,
            action_filter=args.action_filter,
            skip_h3_video=args.skip_h3_video,
        )
        (out_root / f"{args.tag}_verified_api_prompt.json").write_text(json.dumps(wf, indent=2) + "\n")

        t_run = time.time()
        pid = http_json(f"{base_url}/prompt", {"prompt": wf})["prompt_id"]
        print(f"[E2E] Queued Full ComfyUI Pipeline prompt_id={pid}", flush=True)
        last_log = 0.0
        while True:
            hist = http_json(f"{base_url}/history/{pid}")
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    print(json.dumps(st, indent=2), flush=True)
                    log_p = Path(f"/tmp/comfy_h3_{args.port}.log")
                    if log_p.exists():
                        print(log_p.read_text()[-4000:], flush=True)
                    raise RuntimeError("Full ComfyUI E2E Pipeline failed")
                print(f"[E2E] ComfyUI graph completed in {time.time() - t_run:.1f}s!", flush=True)
                break
            if time.time() - last_log > 25.0:
                log_p = Path(f"/tmp/comfy_h3_{args.port}.log")
                hint = ""
                if log_p.exists():
                    lines = [ln.strip() for ln in log_p.read_text().splitlines() if ln.strip()][-3:]
                    hint = " | ".join(lines)[-180:]
                print(f"  [E2E] {time.time() - t_run:.0f}s elapsed :: {hint}", flush=True)
                last_log = time.time()
            if time.time() - t_run > args.timeout:
                raise TimeoutError(f"E2E timed out after {args.timeout}s")
            time.sleep(5.0)

        # Verify all expected outputs
        expected_files = [
            out_root / "flowhmr" / f"{args.tag}_flowhmr_base_static_fk.npz",
            out_root / "wilor" / f"{args.tag}_wilor.npz",
            out_root / "wilor" / f"{args.tag}_wilor_qc.png",
            out_root / "fused" / f"{args.tag}_fullbody.npz",
            out_root / "export" / "glbs" / "character_model.glb",
            out_root / "export" / "glbs" / "character_anims.glb",
            out_root / "export" / f"{args.tag}_animated.blend",
        ]
        summary = {"elapsed_total_s": round(time.time() - t0, 1), "elapsed_graph_s": round(time.time() - t_run, 1), "files": {}}
        for p in expected_files:
            assert p.exists() and p.stat().st_size > 0, f"Missing or empty E2E artifact: {p}"
            summary["files"][str(p.relative_to(out_root))] = p.stat().st_size
        scorecards = sorted((out_root / "export" / "eval").glob(f"{args.tag}_*_scorecard.json"))
        assert scorecards, f"Missing Gate-4 scorecard under {out_root / 'export' / 'eval'}"
        sc = json.loads(scorecards[0].read_text())
        summary["scorecard"] = sc
        print(
            f"[GATE-4] action={sc.get('action')} G1={sc.get('G1_gameplay_contract', {}).get('pass')} "
            f"G2={sc.get('G2_biomechanics', {}).get('pass')} G3={sc.get('G3_weapon_lock', {}).get('pass')} "
            f"OVERALL={sc.get('OVERALL_HARD_PASS')} (blend_in={args.blend_in})",
            flush=True,
        )
        (out_root / f"{args.tag}_e2e_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("[E2E SUMMARY]", json.dumps(summary, indent=2), flush=True)

        bundle_p = Path(args.bundle_tar).resolve()
        with tarfile.open(bundle_p, "w") as tf:
            for p in sorted(out_root.rglob("*")):
                if p.is_file() and not p.name.endswith(".tar"):
                    tf.add(p, arcname=str(p.relative_to(out_root)))
        print(f"[BUNDLE] {bundle_p} ({bundle_p.stat().st_size / 1e6:.2f} MB)", flush=True)
        print("BYOMOCAP_COMFYUI_E2E_DONE=OK", flush=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
