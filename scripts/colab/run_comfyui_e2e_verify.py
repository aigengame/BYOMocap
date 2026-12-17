#!/usr/bin/env python3
"""End-to-End Full ComfyUI Pipeline Runner & Verifier (Colab L4/A100/H100 or Local CUDA).

Executes the complete BYOMocap pipeline inside ONE unified ComfyUI prompt graph in either:
  - Pattern A (``--mode single_i2v``):
      LoadImage (Start Anchor) -> 33B MiniMax-H3 I2V -> VAEDecode -> BYOMocapSaveVideo
  - Pattern B (``--mode flf2v_2stage``):
      Key-A + Key-B -> S1 MiniMax-H3 FLF2V -> BYOMocapSaveVideo (flush)
      Key-B + Key-C -> S2 MiniMax-H3 FLF2V -> BYOMocapSaveVideo (flush)
      -> BYOMocapSpliceVideos (frame-accurate ``--drop-seam-frames 1``)
Followed by shared downstream 3D nodes:
  -> ``BYOMocapSpanSR`` (streaming FP16 1920x1080 2xNomosUni SPAN SR)
  -> ``BYOMocapFlowHMR`` (auto-releases ComfyUI VRAM -> ``flowhmr_base`` + ``--static_camera``)
  -> ``BYOMocapWiLoRHands`` (1280 + 3D Wrist ROI -> NPZ + ComfyUI QC ``IMAGE``)
  -> ``BYOMocapFuseBodyHands`` (circular-mean world-yaw fusion -> ``motion_fullbody_v2.npz``)
  -> ``BYOMocapBlenderCoupledIK`` (Headless Blender -> Motion Quality Gate + decoupled ``.glb``)

Usage (Colab L4 with Drive or rclone cache):
    python3 scripts/colab/run_comfyui_e2e_verify.py \
        --mode flf2v_2stage \
        --repo-dir /content/BYOMocap \
        --drive-root /content/drive/MyDrive/byomocap
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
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
DEFAULT_HTTP_TIMEOUT_S = 60
HTTP_ERR_PREVIEW_CHARS = 2000
SPAN_MODEL_MIN_BYTES = 1_000_000
DEFAULT_TARGET_WIDTH = 1920
DEFAULT_TARGET_HEIGHT = 1080
DEFAULT_VIDEO_FPS = 24.0
DEFAULT_H264_CRF = 15
DEFAULT_WILOR_DET_IMGSZ_MAX = 1280
DEFAULT_H3_WIDTH = 1280
DEFAULT_H3_HEIGHT = 704
DEFAULT_SINGLE_I2V_LENGTH = 73
DEFAULT_FLF2V_S1_LENGTH = 57
DEFAULT_FLF2V_S2_LENGTH = 41
DEFAULT_H3_STEPS = 20
DEFAULT_H3_SEED = 42
DEFAULT_H3_SEED_S2 = 43
DEFAULT_COMFY_PORT = 8188
DEFAULT_E2E_TIMEOUT_S = 3600
DEFAULT_SKIP_H3_VRAM_MIB = 24000
ERROR_LOG_TAIL_CHARS = 4000
PROGRESS_LOG_INTERVAL_S = 25.0
PROGRESS_HINT_TAIL_LINES = 3
PROGRESS_HINT_MAX_CHARS = 180
HISTORY_POLL_INTERVAL_S = 5.0
BYTES_PER_MB = 1e6
PROC_TERMINATE_TIMEOUT_S = 10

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

DEFAULT_LEAP_S1_PROMPT = (
    "Realistic motion-capture studio footage, static locked-off tripod camera at true 35-degree oblique angle, "
    "wide full-body shot, flat even shadowless studio lighting, seamless light-gray cyclorama background, "
    "crisp diagonal light-gray perspective grid floor, filmed in crisp 0.4x slow motion, razor-sharp focus, "
    "zero motion blur, zero camera movement, no zoom, no pan, no cuts.\n\n"
    "Subject: The exact athletic martial artist in the skin-tight matte dark charcoal compression shirt and leggings "
    "with cyan joint tracking bands, bare hands, gripping the completely straight rigid 2.1-meter terracotta-brown "
    "wooden bo staff with bright orange tape wraps at both ends.\n\n"
    "Stage 1 (Launch to Airborne Apex): From the crouched ready stance, the martial artist explodes powerfully "
    "upward off both feet into an athletic mid-air scissor-tuck leap while raising the completely straight rigid "
    "wooden staff high overhead with both bare hands firmly locked on the shaft, reaching the exact peak airborne "
    "tuck pose in the end frame. Keep full body and both orange staff tips strictly inside frame."
)

DEFAULT_LEAP_S2_PROMPT = (
    "Realistic motion-capture studio footage, static locked-off tripod camera at true 35-degree oblique angle, "
    "wide full-body shot, flat even shadowless studio lighting, seamless light-gray cyclorama background, "
    "crisp diagonal light-gray perspective grid floor, filmed in crisp 0.4x slow motion, razor-sharp focus, "
    "zero motion blur, zero camera movement, no zoom, no pan, no cuts.\n\n"
    "Subject: The exact athletic martial artist in the skin-tight matte dark charcoal compression shirt and leggings "
    "with cyan joint tracking bands, bare hands, gripping the completely straight rigid 2.1-meter terracotta-brown "
    "wooden bo staff with bright orange tape wraps at both ends.\n\n"
    "Stage 2 (Airborne Apex to Grounded Cleave Impact): From the peak airborne scissor-tuck pose with the rigid "
    "wooden staff raised high overhead, the martial artist drives explosively downward, landing solidly into a deep "
    "grounded forward lunge while slamming the completely straight rigid staff down onto the floor grid into the "
    "exact impact pose in the end frame. Both bare hands remain firmly locked on the shaft; full body and both "
    "orange staff tips stay strictly inside frame."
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


def http_json(url: str, payload: dict | None = None, timeout: int = DEFAULT_HTTP_TIMEOUT_S):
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
        print(f"[HTTP {e.code}] {url} -> {e.read().decode(errors='replace')[:HTTP_ERR_PREVIEW_CHARS]}", flush=True)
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
        "torchsde", "dill", "smplx==0.1.28", "timm", "einops", "scikit-image", "roma",
        "opencv-python-headless", "pyyaml", "spandrel", "ultralytics==8.4.216",
    ])
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(wilor_dir)])


def ensure_span_model(comfy_dir: Path, drive_root: Path, rclone_conf: Path, remote_root: str) -> str:
    fname = "2xNomosUni_span_multijpg_ldl.safetensors"
    dst = comfy_dir / "models/upscale_models" / fname
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > SPAN_MODEL_MIN_BYTES:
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
    mode: str,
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
    key_b_name: str = "",
    key_c_name: str = "",
    prompt_s2: str = "",
    length_s2: int = DEFAULT_FLF2V_S2_LENGTH,
    seed_s2: int = DEFAULT_H3_SEED_S2,
) -> dict:
    info_all = http_json(f"{base_url}/object_info")
    required_byo = [
        "BYOMocapSaveVideo",
        "BYOMocapSpliceVideos",
        "BYOMocapSpanSR",
        "BYOMocapFlowHMR",
        "BYOMocapWiLoRHands",
        "BYOMocapFuseBodyHands",
        "BYOMocapBlenderCoupledIK",
    ]
    missing = [n for n in required_byo if n not in info_all]
    assert not missing, f"BYOMocap custom nodes failed to register in ComfyUI: {missing}"
    print(f"[COMFY] Verified all {len(required_byo)} BYOMocap custom nodes registered!", flush=True)

    wf: dict = {}
    if skip_h3_video:
        # Downstream-only ComfyUI E2E (Steps 3-7) from existing video
        wf["100"] = {
            "class_type": "BYOMocapSpanSR",
            "inputs": {
                "video_path": skip_h3_video,
                "out_dir": str((out_root / "video").resolve()),
                "tag": tag,
                "target_width": DEFAULT_TARGET_WIDTH,
                "target_height": DEFAULT_TARGET_HEIGHT,
                "crf": DEFAULT_H264_CRF,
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

        outs = [str(o).upper() for o in spec.get("output", [])]
        cond_idx = outs.index("CONDITIONING") if "CONDITIONING" in outs else 0
        lat_idx = outs.index("LATENT") if "LATENT" in outs else 1

        def _make_h3_inputs(p_txt: str, pos_node_id: str, seg_len: int, first_node_id: str, last_node_id: str | None) -> dict:
            inp: dict = {}
            if "prompt" in all_keys:
                inp["prompt"] = p_txt
            elif "positive" in all_keys:
                inp["positive"] = [pos_node_id, 0]
            for k, v in (("width", width), ("height", height), ("length", seg_len), ("batch_size", 1)):
                if k in all_keys:
                    inp[k] = v
            if "clip" in all_keys:
                inp["clip"] = ["2", 0]
            if "vae" in all_keys:
                inp["vae"] = ["3", 0]
            for cand in ("start_image", "first_frame", "first_image", "image", "ref_image"):
                if cand in all_keys:
                    inp[cand] = [first_node_id, 0]
                    break
            if last_node_id is not None:
                bound = False
                for cand in ("end_image", "last_frame", "last_image", "end_frame"):
                    if cand in all_keys:
                        inp[cand] = [last_node_id, 0]
                        bound = True
                        break
                if not bound:
                    raise RuntimeError(f"Mode flf2v_2stage requires last_frame input on {h3_cls} (keys={sorted(all_keys)})")
            return inp

        wf.update({
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": models["diff"], "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": models["te"], "type": clip_type, "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": models["vae"]}},
        })

        if mode == "flf2v_2stage":
            assert key_b_name and key_c_name, "flf2v_2stage requires key_b_name and key_c_name"
            h3_in_a = _make_h3_inputs(prompt_text, "2ba", length, "4a", "4b")
            h3_in_b = _make_h3_inputs(prompt_s2 or DEFAULT_LEAP_S2_PROMPT, "2bb", length_s2, "4b", "4c")
            wf.update({
                "4a": {"class_type": "LoadImage", "inputs": {"image": start_img_name}},
                "4b": {"class_type": "LoadImage", "inputs": {"image": key_b_name}},
                "4c": {"class_type": "LoadImage", "inputs": {"image": key_c_name}},
                # Stage 1: Key-A -> Key-B
                "5a": {"class_type": h3_cls, "inputs": h3_in_a},
                "6a": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
                "7a": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
                "8a": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
                "9a": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5a", cond_idx]}},
                "10a": {
                    "class_type": "SamplerCustomAdvanced",
                    "inputs": {
                        "noise": ["6a", 0], "guider": ["9a", 0], "sampler": ["7a", 0],
                        "sigmas": ["8a", 0], "latent_image": ["5a", lat_idx],
                    },
                },
                "11a": {"class_type": "VAEDecode", "inputs": {"samples": ["10a", 0], "vae": ["3", 0]}},
                "12a": {
                    "class_type": "BYOMocapSaveVideo",
                    "inputs": {
                        "images": ["11a", 0],
                        "output_dir": str((out_root / "video").resolve()),
                        "filename_prefix": f"{tag}_s1_720p",
                        "fps": DEFAULT_VIDEO_FPS,
                        "crf": DEFAULT_H264_CRF,
                        "free_comfy_vram": True,
                    },
                },
                # Stage 2: Key-B -> Key-C
                "5b": {"class_type": h3_cls, "inputs": h3_in_b},
                "6b": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed_s2}},
                "7b": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
                "8b": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
                "9b": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5b", cond_idx]}},
                "10b": {
                    "class_type": "SamplerCustomAdvanced",
                    "inputs": {
                        "noise": ["6b", 0], "guider": ["9b", 0], "sampler": ["7b", 0],
                        "sigmas": ["8b", 0], "latent_image": ["5b", lat_idx],
                    },
                },
                "11b": {"class_type": "VAEDecode", "inputs": {"samples": ["10b", 0], "vae": ["3", 0]}},
                "12b": {
                    "class_type": "BYOMocapSaveVideo",
                    "inputs": {
                        "images": ["11b", 0],
                        "output_dir": str((out_root / "video").resolve()),
                        "filename_prefix": f"{tag}_s2_720p",
                        "fps": DEFAULT_VIDEO_FPS,
                        "crf": DEFAULT_H264_CRF,
                        "free_comfy_vram": True,
                    },
                },
                # Frame-accurate seam-deduplicated splice (drop 1st frame of S2)
                "12s": {
                    "class_type": "BYOMocapSpliceVideos",
                    "inputs": {
                        "video_1": ["12a", 0],
                        "video_2": ["12b", 0],
                        "out_dir": str((out_root / "video").resolve()),
                        "tag": tag,
                        "drop_seam_frames": 1,
                        "crf": DEFAULT_H264_CRF,
                        "video_3": "",
                        "video_4": "",
                        "python_exe": "",
                        "free_comfy_vram": True,
                    },
                },
                "13": {
                    "class_type": "BYOMocapSpanSR",
                    "inputs": {
                        "video_path": ["12s", 0],
                        "out_dir": str((out_root / "video").resolve()),
                        "tag": tag,
                        "target_width": DEFAULT_TARGET_WIDTH,
                        "target_height": DEFAULT_TARGET_HEIGHT,
                        "crf": DEFAULT_H264_CRF,
                        "model_path": str((comfy_dir / "models/upscale_models" / span_model_name).resolve()),
                        "python_exe": "",
                        "free_comfy_vram": True,
                    },
                },
            })
            if "positive" in h3_in_a:
                wf["2ba"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["2", 0]}}
            if "positive" in h3_in_b:
                wf["2bb"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_s2 or DEFAULT_LEAP_S2_PROMPT, "clip": ["2", 0]}}
        else:
            h3_inputs = _make_h3_inputs(prompt_text, "2b", length, "4", None)
            wf.update({
                "4": {"class_type": "LoadImage", "inputs": {"image": start_img_name}},
                "5": {"class_type": h3_cls, "inputs": h3_inputs},
                "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
                "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
                "8": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
                "9": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5", cond_idx]}},
                "10": {
                    "class_type": "SamplerCustomAdvanced",
                    "inputs": {
                        "noise": ["6", 0], "guider": ["9", 0], "sampler": ["7", 0],
                        "sigmas": ["8", 0], "latent_image": ["5", lat_idx],
                    },
                },
                "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
                "12": {
                    "class_type": "BYOMocapSaveVideo",
                    "inputs": {
                        "images": ["11", 0],
                        "output_dir": str((out_root / "video").resolve()),
                        "filename_prefix": f"{tag}_720p",
                        "fps": DEFAULT_VIDEO_FPS,
                        "crf": DEFAULT_H264_CRF,
                        "free_comfy_vram": True,
                    },
                },
                "13": {
                    "class_type": "BYOMocapSpanSR",
                    "inputs": {
                        "video_path": ["12", 0],
                        "out_dir": str((out_root / "video").resolve()),
                        "tag": tag,
                        "target_width": DEFAULT_TARGET_WIDTH,
                        "target_height": DEFAULT_TARGET_HEIGHT,
                        "crf": DEFAULT_H264_CRF,
                        "model_path": str((comfy_dir / "models/upscale_models" / span_model_name).resolve()),
                        "python_exe": "",
                        "free_comfy_vram": True,
                    },
                },
            })
            if "positive" in h3_inputs:
                wf["2b"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["2", 0]}}
        video_1080p_ref = ["13", 0]

    # Motion Recovery & Retargeting Domains (Steps 4-7): FlowHMR -> WiLoR-mini -> Fuse -> Headless Blender Coupled IK -> glTF 2.0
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
                "det_imgsz_max": DEFAULT_WILOR_DET_IMGSZ_MAX,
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
                "rig_profile": "configs/examples/rig_profiles/testrig54_staff.example.json",
                "action_config": "configs/examples/thrust_leap_slam.json",
                "action_filter": action_filter,
                "tag": tag,
                "out_dir": str((out_root / "export").resolve()),
                "blend_in": blend_in,
                "blender_exe": str(blender_exe),
                "render_qc": False,
                "plugin_path": "scripts/examples/polearm_combat_plugin.py",
            },
        },
    })
    return wf


def resolve_mode_defaults(mode: str, action_filter: str | None, length: int | None, tag: str | None) -> tuple[str, int, str]:
    """Resolve mode-aware defaults for Pattern A (single_i2v) vs Pattern B (flf2v_2stage)."""
    if mode == "flf2v_2stage":
        return (
            action_filter if action_filter is not None else "staff_skill_leap_slam",
            length if length is not None else DEFAULT_FLF2V_S1_LENGTH,
            tag if tag is not None else "e2e_leap_slam",
        )
    return (
        action_filter if action_filter is not None else "staff_light_thrust",
        length if length is not None else DEFAULT_SINGLE_I2V_LENGTH,
        tag if tag is not None else "e2e_thrust",
    )


SCORECARD_PILLAR_KEYS = ("gameplay_contract", "biomechanics", "weapon_lock")


def _load_validated_scorecard(sc_path: Path) -> dict:
    try:
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed Motion Quality Gate scorecard JSON ({sc_path}): {exc}") from exc
    if not isinstance(sc, dict):
        raise ValueError(
            f"Malformed Motion Quality Gate scorecard ({sc_path}): expected top-level JSON object, got {type(sc).__name__}."
        )
    overall = sc.get("overall_pass")
    if "overall_pass" not in sc or not isinstance(overall, bool):
        raise ValueError(
            f"Malformed Motion Quality Gate scorecard ({sc_path}): field 'overall_pass' must be a JSON boolean, got {overall!r}."
        )
    for section in SCORECARD_PILLAR_KEYS:
        sec_obj = sc.get(section)
        if not isinstance(sec_obj, dict):
            raise ValueError(
                f"Malformed Motion Quality Gate scorecard ({sc_path}): missing or non-object section '{section}'."
            )
        sec_pass = sec_obj.get("pass")
        if "pass" not in sec_obj or not isinstance(sec_pass, bool):
            raise ValueError(
                f"Malformed Motion Quality Gate scorecard ({sc_path}): field '{section}.pass' must be a JSON boolean, got {sec_pass!r}."
            )
    return sc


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
    ap.add_argument("--mode", choices=("single_i2v", "flf2v_2stage"), default="single_i2v", help="Pattern A (single_i2v) or Pattern B (flf2v_2stage + splice)")
    ap.add_argument("--action-filter", default=None, help="Action config filter (default: staff_light_thrust for single_i2v, staff_skill_leap_slam for flf2v_2stage)")
    ap.add_argument("--start-image", default="", help="Start anchor PNG (Key-A in flf2v_2stage)")
    ap.add_argument("--key-b", default="", help="Shared midpoint anchor PNG for flf2v_2stage (S1 end / S2 start)")
    ap.add_argument("--key-c", default="", help="End anchor PNG for flf2v_2stage (S2 end)")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--prompt-s2", default="")
    ap.add_argument("--width", type=int, default=DEFAULT_H3_WIDTH)
    ap.add_argument("--height", type=int, default=DEFAULT_H3_HEIGHT)
    ap.add_argument("--length", type=int, default=None, help="Stage-1 length arg (default: 73 for single_i2v, 57 for flf2v_2stage)")
    ap.add_argument("--length-s2", type=int, default=DEFAULT_FLF2V_S2_LENGTH, help="Stage-2 length arg for flf2v_2stage (default: 41)")
    ap.add_argument("--steps", type=int, default=DEFAULT_H3_STEPS)
    ap.add_argument("--seed", type=int, default=DEFAULT_H3_SEED)
    ap.add_argument("--seed-s2", type=int, default=DEFAULT_H3_SEED_S2)
    ap.add_argument("--tag", default=None, help="Output artifact tag (default: e2e_thrust for single_i2v, e2e_leap_slam for flf2v_2stage)")
    ap.add_argument("--out-root", default="/content/byomocap_e2e_out")
    ap.add_argument("--bundle-tar", default="/content/byomocap_e2e_bundle.tar")
    ap.add_argument("--skip-h3-video", default="", help="Optional existing MP4 to skip H3 generation and test Steps 3-7")
    ap.add_argument("--port", type=int, default=DEFAULT_COMFY_PORT)
    ap.add_argument("--timeout", type=int, default=DEFAULT_E2E_TIMEOUT_S)
    args = ap.parse_args()
    args.action_filter, args.length, args.tag = resolve_mode_defaults(
        args.mode, args.action_filter, args.length, args.tag
    )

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

    in_dir = comfy_dir / "input"
    in_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "flf2v_2stage":
        start_img = Path(args.start_image).resolve() if args.start_image else (repo_dir / "showcase/keyframes/leap_slam_key_a_launch.png")
        key_b_img = Path(args.key_b).resolve() if args.key_b else (repo_dir / "showcase/keyframes/leap_slam_key_b_apex.png")
        key_c_img = Path(args.key_c).resolve() if args.key_c else (repo_dir / "showcase/keyframes/leap_slam_key_c_impact.png")
        for p in (start_img, key_b_img, key_c_img):
            assert p.exists(), f"Missing flf2v_2stage keyframe: {p}"
            shutil.copy2(p, in_dir / p.name)
        prompt_s1 = args.prompt or DEFAULT_LEAP_S1_PROMPT
        prompt_s2 = args.prompt_s2 or DEFAULT_LEAP_S2_PROMPT
        key_b_name, key_c_name = key_b_img.name, key_c_img.name
    else:
        start_img = Path(args.start_image).resolve() if args.start_image else (repo_dir / "showcase/actor_ref/proxy_actor_v2_35deg_master.png")
        assert start_img.exists(), f"Missing start image: {start_img}"
        shutil.copy2(start_img, in_dir / start_img.name)
        prompt_s1 = args.prompt or DEFAULT_THRUST_PROMPT
        prompt_s2 = ""
        key_b_name, key_c_name = "", ""

    models = None
    vram_mb = DEFAULT_SKIP_H3_VRAM_MIB
    if not args.skip_h3_video:
        models, vram_mb = h3_mod.select_h3_models(comfy_dir, drive_root if drive_root.exists() else None)

    proc = h3_mod.ensure_comfy_server(comfy_dir, args.port, vram_mb)
    base_url = f"http://127.0.0.1:{args.port}"
    try:
        wf = build_full_e2e_graph(
            base_url,
            mode=args.mode,
            models=models,
            comfy_dir=comfy_dir,
            span_model_name=span_name,
            start_img_name=start_img.name,
            prompt_text=prompt_s1,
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
            key_b_name=key_b_name,
            key_c_name=key_c_name,
            prompt_s2=prompt_s2,
            length_s2=args.length_s2,
            seed_s2=args.seed_s2,
        )
        (out_root / f"{args.tag}_verified_api_prompt.json").write_text(
            json.dumps(wf, indent=2) + "\n", encoding="utf-8"
        )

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
                    log_p = Path(tempfile.gettempdir()) / f"comfy_h3_{args.port}.log"
                    if log_p.exists():
                        print(log_p.read_text(encoding="utf-8", errors="replace")[-ERROR_LOG_TAIL_CHARS:], flush=True)
                    raise RuntimeError("Full ComfyUI E2E Pipeline failed")
                print(f"[E2E] ComfyUI graph completed in {time.time() - t_run:.1f}s!", flush=True)
                break
            if time.time() - last_log > PROGRESS_LOG_INTERVAL_S:
                log_p = Path(tempfile.gettempdir()) / f"comfy_h3_{args.port}.log"
                hint = ""
                if log_p.exists():
                    lines = [
                        ln.strip()
                        for ln in log_p.read_text(encoding="utf-8", errors="replace").splitlines()
                        if ln.strip()
                    ][-PROGRESS_HINT_TAIL_LINES:]
                    hint = " | ".join(lines)[-PROGRESS_HINT_MAX_CHARS:]
                print(f"  [E2E] {time.time() - t_run:.0f}s elapsed :: {hint}", flush=True)
                last_log = time.time()
            if time.time() - t_run > args.timeout:
                raise TimeoutError(f"E2E timed out after {args.timeout}s")
            time.sleep(HISTORY_POLL_INTERVAL_S)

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
        if args.mode == "flf2v_2stage" and not args.skip_h3_video:
            expected_files.insert(0, out_root / "video" / f"{args.tag}_720p_spliced.mp4")
            expected_files.insert(1, out_root / "video" / f"{args.tag}_splice_meta.json")
        summary = {"mode": args.mode, "elapsed_total_s": round(time.time() - t0, 1), "elapsed_graph_s": round(time.time() - t_run, 1), "files": {}}
        if args.mode == "flf2v_2stage" and not args.skip_h3_video and (out_root / "video" / f"{args.tag}_splice_meta.json").exists():
            summary["splice"] = json.loads((out_root / "video" / f"{args.tag}_splice_meta.json").read_text())
        for p in expected_files:
            assert p.exists() and p.stat().st_size > 0, f"Missing or empty E2E artifact: {p}"
            summary["files"][str(p.relative_to(out_root))] = p.stat().st_size
        sc_pattern = f"{args.tag}_{args.action_filter}_scorecard.json" if args.action_filter else f"{args.tag}_*_scorecard.json"
        scorecards = sorted((out_root / "export" / "eval").glob(sc_pattern))
        assert scorecards, f"Missing Motion Quality Gate scorecard under {out_root / 'export' / 'eval'}"
        sc = _load_validated_scorecard(scorecards[0])
        summary["scorecard"] = sc
        print(
            f"[QUALITY-GATE] action={sc.get('action')} gameplay={sc['gameplay_contract']['pass']} "
            f"biomechanics={sc['biomechanics']['pass']} weapon_lock={sc['weapon_lock']['pass']} "
            f"overall={sc['overall_pass']} (blend_in={args.blend_in})",
            flush=True,
        )
        (out_root / f"{args.tag}_e2e_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("[E2E SUMMARY]", json.dumps(summary, indent=2), flush=True)

        bundle_p = Path(args.bundle_tar).resolve()
        with tarfile.open(bundle_p, "w") as tf:
            for p in sorted(out_root.rglob("*")):
                if p.is_file() and not p.name.endswith(".tar"):
                    tf.add(p, arcname=str(p.relative_to(out_root)))
        print(f"[BUNDLE] {bundle_p} ({bundle_p.stat().st_size / BYTES_PER_MB:.2f} MB)", flush=True)
        print("BYOMOCAP_COMFYUI_E2E_DONE=OK", flush=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=PROC_TERMINATE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
