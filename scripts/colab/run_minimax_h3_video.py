#!/usr/bin/env python3
"""Standalone Step 2 CLI: Open-Source Full 33B MiniMax-H3 (Comfy-Org/MiniMax-H3) I2V / FLF2V Runner.

Runs full unpruned 33B MiniMax-H3 natively via headless ComfyUI (`MiniMaxH3ImageToVideo`):
  - >= 75 GB VRAM & >= 120 GB RAM (H100 / G4): FULL 33B BF16
  - >= 20 GB VRAM (L4 24GB / A100 40GB):       FULL UNPRUNED 33B INT8_CONVROT
  - < 20 GB VRAM:                               Fail-closed with actionable message

Supports both single-frame I2V (`--start-image`) and native first-last-frame FLF2V
(`--start-image` + `--end-image`). Works on Colab or local CUDA workstations.

Usage:
    python3 scripts/colab/run_minimax_h3_video.py \
        --start-image showcase/actor_ref/proxy_actor_v2_35deg_master.png \
        --prompt "Locked static 35-degree studio camera, 0.5x slow-motion..." \
        --out-mp4 input_720p_slow.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HF_REPO = "Comfy-Org/MiniMax-H3"
DEFAULT_HTTP_TIMEOUT_S = 60
HTTP_ERR_PREVIEW_CHARS = 2000
MIN_MODEL_FILE_BYTES = 100_000_000
KIB_PER_MIB = 1024
BYTES_PER_MIB = 1024 * 1024
BYTES_PER_GIB = 1024 ** 3
FALLBACK_HOST_RAM_MIB = 32768
MIN_VRAM_MIB = 20000
BF16_MIN_VRAM_MIB = 75000
BF16_MIN_RAM_MIB = 120000
BF16_MIN_DISK_GIB = 140
INT8_TE_MIN_RAM_MIB = 48000
COMFY_STARTUP_POLL_MAX_S = 90
COMFY_STARTUP_PROBE_TIMEOUT_S = 5
COMFY_STARTUP_LOG_TAIL_CHARS = 3000
DEFAULT_VIDEO_FPS = 24.0
DEFAULT_H264_CRF = 15
DEFAULT_H3_WIDTH = 1280
DEFAULT_H3_HEIGHT = 704
DEFAULT_H3_LENGTH = 73
DEFAULT_H3_STEPS = 20
DEFAULT_H3_SEED = 42
DEFAULT_COMFY_PORT = 8188
DEFAULT_H3_TIMEOUT_S = 1800
HISTORY_POLL_INTERVAL_S = 4.0
PROC_TERMINATE_TIMEOUT_S = 10


def default_comfy_dir() -> str:
    if os.access("/content", os.W_OK):
        return "/content/ComfyUI"
    return "./ComfyUI"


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


def fetch_model(rel_path: str, dst_dir: Path, cache_root: Path | None = None) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    fname = os.path.basename(rel_path)
    out = dst_dir / fname
    if out.exists() and out.stat().st_size > MIN_MODEL_FILE_BYTES:
        print(f"[CACHE] {out.name} ({out.stat().st_size / BYTES_PER_GIB:.2f} GiB)", flush=True)
        return out
    if out.is_symlink() or out.exists():
        out.unlink()
    if cache_root is not None:
        for cand in (cache_root / rel_path, cache_root / "01_models" / rel_path, cache_root / fname):
            if cand.exists() and cand.stat().st_size > MIN_MODEL_FILE_BYTES:
                print(f"[CACHE-LINK] {out} -> {cand}", flush=True)
                out.symlink_to(cand)
                return out

    url = f"https://huggingface.co/{HF_REPO}/resolve/main/{rel_path}"
    if shutil.which("aria2c"):
        run([
            "aria2c", "-x", "16", "-s", "16", "-k", "8M",
            "--allow-overwrite=true", "--auto-file-renaming=false",
            "--file-allocation=none", "--console-log-level=warn", "--summary-interval=15",
            "-d", str(dst_dir), "-o", fname, url,
        ])
    else:
        run(["curl", "-fL", "--retry", "3", "-o", str(out), url])
    assert out.exists() and out.stat().st_size > MIN_MODEL_FILE_BYTES, f"Download failed: {out}"
    print(f"[DL OK] {out.name} ({out.stat().st_size / BYTES_PER_GIB:.2f} GiB)", flush=True)
    return out


def _detect_host_ram_mb() -> int:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // KIB_PER_MIB
    try:
        import psutil  # type: ignore
        return int(psutil.virtual_memory().total // BYTES_PER_MIB)
    except Exception:
        pass
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // BYTES_PER_MIB)
    except Exception:
        return FALLBACK_HOST_RAM_MIB


def select_h3_models(comfy_dir: Path, cache_root: Path | None = None) -> tuple[dict[str, str], int]:
    vram_mb = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0].strip()
    )
    ram_mb = _detect_host_ram_mb()
    disk_gb = int(shutil.disk_usage(comfy_dir.parent).free // BYTES_PER_GIB)
    print(f"[HW] VRAM={vram_mb} MiB, RAM={ram_mb} MiB, DiskFree={disk_gb} GiB", flush=True)
    if vram_mb < MIN_VRAM_MIB:
        raise RuntimeError(
            f"Full 33B MiniMax-H3 requires >= 24 GB VRAM (L4/A100/H100/G4); detected {vram_mb} MiB."
        )

    if vram_mb >= BF16_MIN_VRAM_MIB and ram_mb >= BF16_MIN_RAM_MIB and disk_gb >= BF16_MIN_DISK_GIB:
        diff_rel = "diffusion_models/minimax_h3_fl2va_bf16.safetensors"
        te_rel = "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"
        vae_rel = "vae/minimax_h3_video_vae_fp16.safetensors"
        tier = "FULL_33B_BF16"
    else:
        diff_rel = "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors"
        te_rel = (
            "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
            if ram_mb >= INT8_TE_MIN_RAM_MIB
            else "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
        )
        vae_rel = "vae/minimax_h3_video_vae_fp16.safetensors"
        tier = "FULL_33B_INT8_CONVROT"

    print(f"[TIER] {tier}: diff={diff_rel}, te={te_rel}, vae={vae_rel}", flush=True)
    diff_p = fetch_model(diff_rel, comfy_dir / "models/diffusion_models", cache_root)
    te_p = fetch_model(te_rel, comfy_dir / "models/text_encoders", cache_root)
    vae_p = fetch_model(vae_rel, comfy_dir / "models/vae", cache_root)
    return {"diff": diff_p.name, "te": te_p.name, "vae": vae_p.name, "tier": tier}, vram_mb


def ensure_comfy_server(
    comfy_dir: Path, port: int, vram_mb: int, comfy_python: str = ""
) -> subprocess.Popen | None:
    base_url = f"http://127.0.0.1:{port}"
    try:
        http_json(f"{base_url}/system_stats", timeout=3)
        print(f"[COMFY] Reusing running ComfyUI on :{port}", flush=True)
        return None
    except Exception:
        pass
    raw_py = comfy_python.strip()
    if raw_py:
        if raw_py.startswith("~") or "/" in raw_py or "\\" in raw_py:
            py_exe = str(Path(raw_py).expanduser().resolve())
        else:
            py_exe = raw_py
    else:
        py_exe = sys.executable
    cmd = [py_exe, "main.py", "--listen", "127.0.0.1", "--port", str(port)]
    if vram_mb >= BF16_MIN_VRAM_MIB:
        cmd.append("--highvram")
    else:
        # On 24 GB VRAM / 52 GB RAM nodes (e.g. Colab L4), keep 33B MiniMax-H3 +
        # 32B Qwen3VL disk-backed (--fast-disk) and drop intermediate caches (--cache-none)
        # so host anon-rss never exceeds 52 GiB during VAEDecode / downstream mocap nodes.
        cmd.extend(["--fast-disk", "--cache-none"])
    print(f"[COMFY] Starting: {' '.join(cmd)}", flush=True)
    log_path = Path(tempfile.gettempdir()) / f"comfy_h3_{port}.log"
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(cmd, cwd=str(comfy_dir), stdout=log_f, stderr=subprocess.STDOUT)
    for i in range(COMFY_STARTUP_POLL_MAX_S):
        if proc.poll() is not None:
            break
        try:
            http_json(f"{base_url}/system_stats", timeout=COMFY_STARTUP_PROBE_TIMEOUT_S)
            print(f"[COMFY] Ready after {i + 1}s", flush=True)
            return proc
        except Exception:
            time.sleep(1.0)
    print(log_path.read_text(encoding="utf-8", errors="replace")[-COMFY_STARTUP_LOG_TAIL_CHARS:], flush=True)
    raise RuntimeError("ComfyUI failed to start")


def build_h3_prompt_graph(
    base_url: str,
    models: dict[str, str],
    prompt_text: str,
    start_img_name: str,
    end_img_name: str | None,
    *,
    width: int,
    height: int,
    length: int,
    steps: int,
    seed: int,
    out_dir: Path,
    filename_prefix: str,
) -> dict:
    clip_info = http_json(f"{base_url}/object_info/CLIPLoader")
    clip_types = clip_info["CLIPLoader"]["input"]["required"]["type"][0]
    clip_type = next((t for t in clip_types if "minimax" in t.lower()), "minimax")

    info_all = http_json(f"{base_url}/object_info")
    h3_nodes = sorted(k for k in info_all.keys() if "minimax" in k.lower() or "h3" in k.lower())
    local_h3 = [k for k in h3_nodes if "cloud" not in k.lower() and "hailuo" not in k.lower()]
    h3_cls = "MiniMaxH3ImageToVideo" if "MiniMaxH3ImageToVideo" in info_all else next(
        k for k in local_h3 if "image" in k.lower() or "i2v" in k.lower() or "video" in k.lower()
    )
    spec = info_all[h3_cls]
    all_keys = set(spec["input"].get("required", {}).keys()) | set(spec["input"].get("optional", {}).keys())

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

    bound_end = False
    if end_img_name:
        for cand in ("end_image", "last_frame", "last_image", "end_frame"):
            if cand in all_keys:
                h3_inputs[cand] = ["4b", 0]
                bound_end = True
                break
        if not bound_end:
            raise RuntimeError(
                f"--end-image was specified, but ComfyUI node {h3_cls} does not expose a last-frame input "
                f"(available keys: {sorted(all_keys)})"
            )

    use_byo_save = "BYOMocapSaveVideo" in info_all
    wf: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": models["diff"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": models["te"], "type": clip_type, "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": models["vae"]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": start_img_name}},
        "5": {"class_type": h3_cls, "inputs": h3_inputs},
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "8": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "9": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5", 0]}},
        "10": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["6", 0],
                "guider": ["9", 0],
                "sampler": ["7", 0],
                "sigmas": ["8", 0],
                "latent_image": ["5", 1],
            },
        },
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
    }
    if use_byo_save:
        wf["12"] = {
            "class_type": "BYOMocapSaveVideo",
            "inputs": {
                "images": ["11", 0],
                "output_dir": str(out_dir.resolve()),
                "filename_prefix": filename_prefix,
                "fps": DEFAULT_VIDEO_FPS,
                "crf": DEFAULT_H264_CRF,
            },
        }
    else:
        wf["12"] = {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": filename_prefix}}
    if bound_end:
        wf["4b"] = {"class_type": "LoadImage", "inputs": {"image": end_img_name}}
    if "positive" in h3_inputs:
        wf["2b"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["2", 0]}}
    outs = [str(o).upper() for o in spec.get("output", [])]
    if "CONDITIONING" in outs and "LATENT" in outs:
        wf["9"]["inputs"]["conditioning"] = ["5", outs.index("CONDITIONING")]
        wf["10"]["inputs"]["latent_image"] = ["5", outs.index("LATENT")]
    return wf, use_byo_save


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate slow-motion proxy video via open-source 33B MiniMax-H3 in ComfyUI")
    ap.add_argument("--start-image", required=True, help="Start anchor PNG (e.g. proxy_actor_v2_35deg_master.png)")
    ap.add_argument("--end-image", default="", help="Optional end anchor PNG for native FLF2V")
    ap.add_argument("--prompt", required=True, help="Studio slow-motion action prompt")
    ap.add_argument("--out-mp4", required=True, help="Output MP4 path (24 fps H.264)")
    ap.add_argument("--width", type=int, default=DEFAULT_H3_WIDTH)
    ap.add_argument("--height", type=int, default=DEFAULT_H3_HEIGHT)
    ap.add_argument("--length", type=int, default=DEFAULT_H3_LENGTH, help="Frame count (4n+1, e.g. 49 or 73)")
    ap.add_argument("--steps", type=int, default=DEFAULT_H3_STEPS)
    ap.add_argument("--seed", type=int, default=DEFAULT_H3_SEED)
    ap.add_argument("--comfy-dir", default=default_comfy_dir())
    ap.add_argument("--comfy-python", default="", help="Optional Python executable inside ComfyUI's own venv when auto-starting ComfyUI")
    ap.add_argument("--model-cache-dir", default="", help="Optional local or Google Drive directory containing cached MiniMax-H3 weights")
    ap.add_argument("--port", type=int, default=DEFAULT_COMFY_PORT)
    ap.add_argument("--timeout", type=int, default=DEFAULT_H3_TIMEOUT_S)
    args = ap.parse_args()

    comfy_dir = Path(args.comfy_dir).resolve()
    assert comfy_dir.exists(), f"Missing ComfyUI directory: {comfy_dir}"
    start_p = Path(args.start_image).resolve()
    assert start_p.exists(), f"Missing --start-image: {start_p}"
    end_p = Path(args.end_image).resolve() if args.end_image else None
    if end_p is not None:
        assert end_p.exists(), f"Missing --end-image: {end_p}"

    in_dir = comfy_dir / "input"
    in_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(start_p, in_dir / start_p.name)
    if end_p is not None:
        shutil.copy2(end_p, in_dir / end_p.name)

    cache_root = Path(args.model_cache_dir).resolve() if args.model_cache_dir else None
    models, vram_mb = select_h3_models(comfy_dir, cache_root)
    proc = ensure_comfy_server(comfy_dir, args.port, vram_mb, args.comfy_python)
    base_url = f"http://127.0.0.1:{args.port}"
    out_mp4 = Path(args.out_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    try:
        wf, use_byo_save = build_h3_prompt_graph(
            base_url,
            models,
            args.prompt,
            start_p.name,
            end_p.name if end_p else None,
            width=args.width,
            height=args.height,
            length=args.length,
            steps=args.steps,
            seed=args.seed,
            out_dir=out_mp4.parent,
            filename_prefix=out_mp4.stem,
        )
        t0 = time.time()
        pid = http_json(f"{base_url}/prompt", {"prompt": wf})["prompt_id"]
        print(f"[H3] Queued prompt_id={pid}", flush=True)
        while True:
            hist = http_json(f"{base_url}/history/{pid}")
            if pid in hist:
                st = hist[pid].get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI MiniMax-H3 error: {json.dumps(st, indent=2)}")
                if not use_byo_save:
                    # Fallback if SaveImage was used instead of BYOMocapSaveVideo
                    imgs = []
                    for out in hist[pid].get("outputs", {}).values():
                        for im in out.get("images", []):
                            imgs.append(comfy_dir / "output" / im.get("subfolder", "") / im["filename"])
                    imgs = sorted(imgs)
                    assert imgs, "No output video or frames produced by MiniMax-H3"
                    lst = out_mp4.parent / f".{out_mp4.stem}_frames.txt"
                    lst.write_text("\n".join(f"file '{p}'" for p in imgs) + "\n")
                    run([
                        "ffmpeg", "-y", "-r", "24", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "15", "-movflags", "+faststart", str(out_mp4),
                    ])
                    lst.unlink(missing_ok=True)
                print(f"[H3] Done in {time.time() - t0:.1f}s -> {out_mp4}", flush=True)
                break
            if time.time() - t0 > args.timeout:
                raise TimeoutError(f"MiniMax-H3 timed out after {args.timeout}s")
            time.sleep(HISTORY_POLL_INTERVAL_S)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=PROC_TERMINATE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
