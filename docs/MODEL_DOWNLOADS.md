# Environment Setup & Model Downloads Guide (Step 1)

`BYOMocap` distributes **code, ComfyUI workflow templates, configs, and showcase outputs only** — no upstream weights or body models are bundled in Git. Complete this one-time **Step 1** checklist to configure your runtime environments and models.

---

## 1. Runtime & Orchestration Environments (Compute-Agnostic)

Downstream GPU stages (`SPAN SR`, `FlowHMR`, `WiLoR-mini`) run interchangeably on a **Local CUDA GPU (`16 GB+ VRAM`)** or on **Google Colab T4/L4** (`~3.5 min/clip`). Video generation hardware requirements depend on the generator you choose.

| Capability | Software / Framework | Where It Runs | Key Packages / Extensions |
|---|---|---|---|
| **Full ComfyUI E2E Pipeline (Steps 2–7)** | **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** + built-in **BYOMocap Custom Nodes** | Local CUDA GPU or Colab L4/A100 | `git clone` BYOMocap directly into `ComfyUI/custom_nodes/BYOMocap` (zero external ComfyUI extensions required; on 24 GB VRAM / 52 GB RAM GPUs such as Colab L4, launch ComfyUI with `--fast-disk --cache-none`) |
| **Standalone Modular CLI (Steps 2–6)** | **[uv](https://docs.astral.sh/uv/) + Python 3.12 (`.python-version`) / PyTorch** | Local CUDA GPU or Colab T4/L4 (identical setup) | Core declared in `pyproject.toml` and locked in `uv.lock` (`numpy`, `scipy`, `pillow`, `pyyaml`, `imageio`, `imageio-ffmpeg`); on-demand `--extra gpu` + `--torch-backend=auto` + `wilor-mini` covers Steps 3 (SPAN), 4 (FlowHMR), and 5 (WiLoR) |
| **IK Retargeting & glTF Export (Retargeting Domain)** | **Blender 5.2 LTS** *(verified on `5.2.1 LTS`)* | Any OS (macOS / Linux / Windows) | System binary (not managed by `uv`): Step 7 runs inside Blender's bundled Python (`bpy`, `mathutils`, `numpy`) via `blender -b --python ...` |

### Python Environment Setup with `uv` (Identical on Local GPU & Colab)

BYOMocap uses **`pyproject.toml` + `uv.lock` (`[tool.uv] package = false`)** so Local GPU and Colab run the exact same setup and commands (the only difference on Colab is mounting Google Drive for optional model caching):

```bash
# 0. Install uv (if not already installed) and clone BYOMocap
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/aigengame/BYOMocap.git && cd BYOMocap

# 1. Core cross-platform environment (splicing, fusion, CLI orchestration, tests & lint)
uv sync

# 2a. Commercial-clean GEM-SOMA GPU stack (zero SMPL-H / MANO / WiLoR / Ultralytics AGPL;
#     upstream NVlabs/GEM-X requires PyTorch 2.10+ within 2.x;
#     `run_gem_soma_extract.py` auto-installs `NVlabs/GEM-X` + `soma` into this venv on first run):
uv pip install --python .venv --torch-backend=auto "torch>=2.10,<3.0" "torchvision>=0.25,<1.0" "huggingface_hub>=1.31.0,<3.0"

# 2b. Optional research-default GPU stack for FlowHMR + WiLoR-mini (pulls AGPL ultralytics & CC-BY-NC-ND wilor-mini;
#     upstream SAM 3D Body requires torch.jit.load, which PyTorch 2.16+ removed):
uv sync --extra gpu --no-install-package torch --no-install-package torchvision
uv pip install --python .venv --torch-backend=auto "torch>=2.5,<2.16" "torchvision>=0.20,<0.30"
uv pip install --python .venv --no-deps "wilor-mini @ git+https://github.com/warmshao/WiLoR-mini.git"

# After adding torch/wilor-mini into .venv, invoke CLI scripts with --no-sync
# (or re-sync with --extra gpu --no-install-package torch --no-install-package torchvision --inexact)
uv run --no-sync python scripts/local/splice_video_segments.py --help
```

- **Option B Runtime Preflight & Optional Dependency Audit (`flowhmr_wilor`)**:
  - **Automatic runtime preflight**: Upstream `facebookresearch/sam-3d-body` (`mhr_head.py`) deserializes `assets/mhr_model.pt` via `torch.jit.load`, which PyTorch `2.16+` removed. On every `run_flowhmr_extract.py` run, `verify_flowhmr_torch_runtime(require_cuda=True)` runs before cloning repositories or downloading checkpoints (and re-runs in a fresh subprocess if fallback package installation executes). Option A (`gem_soma`) does **not** use `torch.jit.load` and remains independently unconstrained (`torch>=2.10,<3.0`).
  - **Optional metadata audit (not run automatically during normal extraction)**: On the verified Option B package set (`--extra gpu` + `torch>=2.5,<2.16` + `torchvision>=0.20,<0.30` + `wilor-mini --no-deps`), `uv pip check` surfaces five intentional upstream declaration overrides. Each exception is safe **only** when Option B's required packages and the exact upstream declaration match, and can be audited from the repository root via `uv run --no-sync python -c "import sys; sys.path.insert(0, 'scripts/colab'); import run_flowhmr_extract as rf; r = rf.audit_option_b_dependencies(); print(r); assert not r['unexpected'] and len(r['known']) == 5"` (passing requires `unexpected == []` and all 5 known overrides present; also exercised by `tests/test_extraction_backends.py`):
    1. `wilor-mini` -> `torch` (`version_mismatch` only): safe when installed `torch` satisfies `>=2.5,<2.16` with callable `torch.jit.load` (paired with the `weights_only=False` `torch.load` shim in `scripts/local/extract_wilor_hands.py`).
    2. `wilor-mini` -> `ultralytics` (`version_mismatch` only): safe when `ultralytics==8.4.216` is installed (required independently by FlowHMR's YOLO26m detector and compatible with WiLoR-mini's YOLOv8 hand detector; missing or any other version, including `8.1.34`, fails audit).
    3. `wilor-mini` -> `opencv-python` (`missing` only): safe when `opencv-python-headless>=4.10.0` is installed in place of excluded GUI `opencv-python`.
    4. `wilor-mini` -> `chumpy` (`missing` only): upstream `chumpy` fails to build/import on Python 3.12 / NumPy 2.x; `scripts/local/extract_wilor_hands.py` installs a pure-Python `chumpy` unpickling stub for `MANO_RIGHT.pkl`.
    5. `ultralytics` -> `opencv-python` (`missing` only): safe when `opencv-python-headless>=4.10.0` is installed in place of excluded GUI `opencv-python`.

- **Mode A (`ComfyUI` Host)** runs inside ComfyUI's own Python venv (`/path/to/comfyui-venv/bin/python`); `BYOMocap` custom nodes default to `sys.executable` unless `python_exe` is explicitly set (and Step 2 `run_minimax_h3_video.py` accepts `--comfy-python` to auto-start ComfyUI inside that venv).

---

## 2. AI Video Generation Models (Step 2 — Default Open-Source MiniMax-H3 & Swappable Alternatives)

BYOMocap ships with a live-verified default configuration using the **open-source 33B [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3)** weights via ComfyUI's native `MiniMaxH3ImageToVideo` node (supporting both I2V and native FLF2V, zero API key required), while remaining fully generator-agnostic for any `720p+` I2V / FLF2V model (`Wan 2.1 / Wan 2.2`, `Kling`, `Seedance`, `Veo`, `HunyuanVideo`, `LTX-Video`, etc.):

| File (`Comfy-Org/MiniMax-H3`) | ComfyUI Folder | Size | Target Hardware |
|---|---|---|---|
| `minimax_h3_fl2va_int8_convrot.safetensors` | `ComfyUI/models/diffusion_models/` | `31.7 GiB` | 24 GB+ VRAM (`L4`, `RTX 3090/4090`, `A100`) — auto-selected by `run_minimax_h3_video.py` |
| `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | `ComfyUI/models/text_encoders/` | `25.3 GiB` | 24 GB+ VRAM (`CLIPLoader(type="minimax")`) |
| `minimax_h3_video_vae_fp16.safetensors` | `ComfyUI/models/vae/` | `4.85 GiB` | Shared across INT8 & BF16 tiers |

> **24 GB VRAM / 52 GiB RAM Note (e.g., Colab L4)**: Because the three weights total `~61.8 GiB`, launch ComfyUI with **`--fast-disk --cache-none`** (handled automatically by `scripts/colab/run_minimax_h3_video.py` and `scripts/colab/run_comfyui_e2e_verify.py`). This keeps DynamicVRAM weights disk-backed in reclaimable OS page cache (`~26 GiB` used RAM during 33B sampling with zero speed penalty) and avoids host-RAM OOM during `VAEDecode` and downstream mocap nodes. See [VIDEO_GEN_GUIDE.md](VIDEO_GEN_GUIDE.md) for prompt contracts and alternative models.

---

## 3. Required Downstream 3D Vision & Body Models

Choose your **Motion Recovery Domain extraction backend** based on your licensing requirements (see [EXTRACTION_BACKENDS.md](EXTRACTION_BACKENDS.md) for the full upstream license audit and FPS-normalized A/B benchmark):

### Option A — Commercial-Clean SMPL-Free Stack (`--backend gem_soma --commercial-only`)

Zero SMPL-H, zero MANO, zero WiLoR-mini, zero Ultralytics AGPL, and **zero gated HuggingFace tokens required** (all checkpoints are public; commercial use permitted subject to NVIDIA Open Model License, Apache-2.0, and Meta SAM / DINOv3 terms):

| # | Model / Asset | Source | Size | Access / Notes |
|---|---|---|---|---|
| 1 | **GEM-X Checkpoints & Config** (`body_s240000.ckpt`, `vitpose.pth`, `motion_native77_e774_s292175.ckpt`, `motion_stats_raw.npz`, `body_video_native77.yaml`) | HuggingFace [`nvidia/GEM-X`](https://huggingface.co/nvidia/GEM-X) | `~7.11 GB` (`3.54 GB` + `3.39 GB` + `187 MB`) | Public download (NVIDIA Open Model License); auto-downloaded by `run_gem_soma_extract.py` or cached to `01_models/gem_soma/weights/` |
| 2 | **YOLOX-X HumanArt ONNX** (`yolox_humanart.onnx`) | OpenMMLab (`rtmposev1/onnx_sdk`) | `396 MB` | Public Apache-2.0 detector; auto-extracted atomically into `01_models/gem_soma/weights/` |
| 3 | **SOMA-X v0.3.3 Assets** (`SOMA_neutral.npz`, `SOMA_template_rig.usda`, `SOMA_procedural_transforms.json`) | HuggingFace [`nvidia/SOMA-X@v0.3.3`](https://huggingface.co/nvidia/SOMA-X) | `55 MB` | Public Apache-2.0; auto-downloaded or cached to `01_models/gem_soma/soma_v0.3.3/` |
| 4 | **2xNomosUni SPAN SR** | HuggingFace [`Phips/2xNomosUni_span_multijpg_ldl`](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl) | `8.9 MB` | CC BY 4.0 (shared with Option B) |

### Option B — Research Default Stack (`--backend flowhmr_wilor`, Non-Commercial Upstream Models)

| # | Model / Asset | Source | Size | Access / Notes |
|---|---|---|---|---|
| 1 | **AMASS Extended SMPL-H (16-beta)** (`neutral/model.npz`) | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/) | `87.3 MB` | Free academic registration required; download **Extended SMPL+H (used in AMASS)** (`smplh.tar.xz`), unpack `neutral/model.npz` |
| 2 | **SAM 3D Body (DINOv3)** | HuggingFace [`facebook/sam-3d-body-dinov3`](https://huggingface.co/facebook/sam-3d-body-dinov3) | `~2.81 GB` | Gated Meta repo — click "Request Access" on HuggingFace and wait for approval |
| 3 | **FlowHMR Checkpoints** (`base` / `flowhmr_base.ckpt`, `rl_smooth` / `flowhmr_latest.ckpt`) | HuggingFace [`fafsaf1/flowhmr-0.46B`](https://huggingface.co/fafsaf1/flowhmr-0.46B) | `1.84 GB` each | Public HF download. **Extraction** (`run_flowhmr_extract.py`) fetches only the selected `--checkpoint` (`base`, `rl_smooth`, or `both`, so standalone `rl_smooth` skips `flowhmr_base.ckpt`). **Drive prefetch** (`cache_models_to_drive.py`) always caches `flowhmr_base.ckpt` and also caches `flowhmr_latest.ckpt` unless `--skip-rl-smooth` is passed. |
| 4 | **YOLO26m Detector** (`yolo26m.pt`) | HuggingFace [`Ultralytics/YOLO26`](https://huggingface.co/Ultralytics/YOLO26) | `44.3 MB` | Auto-downloaded by cacher/runner |
| 5 | **SMPL Neutral J_regressor** | GitHub (`zju3dv/GVHMR`) | `662 KB` | Auto-downloaded by cacher/runner |
| 6 | **DINOv3 Torch Hub Zip** | GitHub (`facebookresearch/dinov3`) | `13.5 MB` | Auto-cached to avoid cold GitHub fetch on Colab |
| 7 | **2xNomosUni SPAN SR** | HuggingFace [`Phips/2xNomosUni_span_multijpg_ldl`](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl) | `8.9 MB` | CC BY 4.0; used in both ComfyUI (`models/upscale_models/`) and `run_span_sr_1080p.py` |
| 8 | **WiLoR-mini** | GitHub [`warmshao/WiLoR-mini`](https://github.com/warmshao/WiLoR-mini) | `~250 MB` | Auto-downloaded when installing `wilor-mini` |

### Local GPU Workstation Quick Path
On a local CUDA machine, you do **not** need Google Drive or `rclone`:
- `run_span_sr_1080p.py` automatically defaults `--model` to `models/upscale_models/2xNomosUni_span_multijpg_ldl.safetensors` (auto-downloading if absent).
- **Commercial-clean (`gem_soma`)**: `run_gem_soma_extract.py` automatically defaults `--work-dir` to `./work/gem_soma` when `/content` is not writable — all `nvidia/GEM-X`, `nvidia/SOMA-X@v0.3.3`, and `YOLOX-X HumanArt` files download automatically with zero `HF_TOKEN` or SMPL-H setup.
- **Research default (`flowhmr_wilor`)**: `run_flowhmr_extract.py` automatically defaults `--work-dir` to `./work_flowhmr` when `/content` is not writable. Export `HF_TOKEN` (for gated `facebook/sam-3d-body-dinov3`) and pass `--smplh-npz /path/to/smplh/neutral/model.npz --out-dir .` — all other FlowHMR checkpoints download automatically into `./work_flowhmr/FlowHMR/`.

---

## 4. If Running on Colab — Optional Google Drive Model Cache (Zero GPU Quota)

> **Local GPU users**: Skip this section and use the Local GPU Workstation Quick Path above.  
> **Colab users**: Caching weights once in Google Drive lets future Colab GPU sessions start in seconds without re-downloading multi-GB checkpoints.

*(Only required for `--backend flowhmr` or `--backend all` — skip for commercial-clean `--backend gem_soma`)*: Upload `smplh/neutral/model.npz` once to your Google Drive at:
```text
<MyDrive>/byomocap/01_models/body_models/smplh/neutral/model.npz
```

Then run `scripts/colab/cache_models_to_drive.py` on a **free Colab CPU runtime** (zero GPU quota!) with `--backend gem_soma` (commercial-clean, zero `HF_TOKEN`), `--backend flowhmr` (research default), or `--backend all` to populate:
```text
<MyDrive>/byomocap/
├── 00_infra/
│   └── blender/
│       └── blender-5.2.1-linux-x64.tar.xz   # optional cached headless Blender
└── 01_models/
    ├── body_models/
    │   └── smplh/neutral/model.npz          # flowhmr_wilor only (research NC)
    ├── upscale_models/
    │   └── 2xNomosUni_span_multijpg_ldl.safetensors
    ├── gem_soma/                            # commercial-clean SMPL-free stack
    │   ├── gem_soma_drive_manifest.json
    │   ├── weights/
    │   │   ├── body_s240000.ckpt
    │   │   ├── vitpose.pth
    │   │   ├── motion_native77_e774_s292175.ckpt
    │   │   ├── motion_stats_raw.npz
    │   │   ├── body_video_native77.yaml
    │   │   └── yolox_humanart.onnx
    │   └── soma_v0.3.3/
    │       ├── SOMA_neutral.npz
    │       ├── SOMA_template_rig.usda
    │       └── SOMA_procedural_transforms.json
    └── flowhmr/
        ├── flowhmr_drive_manifest.json
        ├── assets/body_models/smpl_neutral_J_regressor.pt
        ├── torch_hub/facebookresearch_dinov3_main.zip
        ├── ckpts/yolo26m/yolo26m.pt
        ├── ckpts/sam-3d-body-dinov3/
        └── checkpoints/
            ├── config.json
            ├── flowhmr_base/flowhmr_base.ckpt
            └── flowhmr_latest/flowhmr_latest.ckpt
```

### Option A — Inside a Colab CPU Notebook (Mounted Drive, Zero Rate Limits)
```python
from google.colab import drive
drive.mount('/content/drive')

# Commercial-clean GEM-SOMA weights only (zero HF_TOKEN, zero SMPL-H required):
!uv run --no-sync python scripts/colab/cache_models_to_drive.py --backend gem_soma --drive-root /content/drive/MyDrive/byomocap

# Or cache FlowHMR + SPAN SR (requires HF_TOKEN & pre-uploaded SMPL-H) or --backend all:
# !uv run --no-sync python scripts/colab/cache_models_to_drive.py --backend all --drive-root /content/drive/MyDrive/byomocap
drive.flush_and_unmount()
```

### Option B — Headless CLI via `rclone` (Personal Google Cloud OAuth `client_id` Strongly Recommended!)
> **Tip**: `rclone`'s default shared Google Drive `client_id` frequently hits global `403 RATE_LIMIT_EXCEEDED` on multi-GB checkpoints and is scheduled for retirement. Create your own free Desktop App OAuth `client_id` in [Google Cloud Console](https://console.cloud.google.com/) (enable **Google Drive API**, add your Gmail to OAuth **Test users**), then update your local `rclone.conf`:
> ```bash
> rclone config update gdrive client_id "<YOUR_CLIENT_ID>" client_secret "<YOUR_CLIENT_SECRET>"
> ```
> With a personal `client_id`, `cache_models_to_drive.py` uploads all 3 large checkpoints (`~5.8 GB`) at `60+ MiB/s` with zero retries.

---

## 5. Security Hygiene
- **Never** commit `.hf_token`, `rclone.conf`, `client_secret_*.json`, API keys, or SMPL-H/MANO files to Git (`.gitignore` already excludes all of them).
- Check where you put the credentials before you run these scripts. If setup fails before cleanup begins, remove temporary credentials manually.
  - `cache_models_to_drive.py` removes the selected token and rclone files only if each file’s resolved **immediate parent** equals `--stage-dir` or `/content`. Files in nested folders remain. Tool installation, token reading and dependency imports happen before credential cleanup starts. Downloads and temporary manifests use a private subdirectory of `--stage-dir` for each run. The script removes that subdirectory on normal return or exception. Uploaded manifests remain on Drive.
  - `run_flowhmr_extract.py`: deletes `.hf_token` and `.rclone.conf` only when the resolved immediate parent directory equals `--work-dir` (a temporary file placed directly in `/content/` while using a different `--work-dir` is **not** auto-deleted and must be removed manually).
  - `run_gem_soma_extract.py`: does **not** read or delete `.hf_token`, and deletes `rclone.conf` only inside its weight-setup `finally:` block when the resolved immediate parent directory equals `--work-dir`—if setup fails earlier (e.g., during `GEM-X` installation) or if you place `/content/.rclone.conf` outside `--work-dir`, remove it manually.
