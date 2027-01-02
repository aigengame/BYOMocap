# Environment Setup & Model Downloads Guide (Step 1)

`BYOMocap` distributes **code, ComfyUI workflow templates, configs, and showcase outputs only** — no upstream weights or body models are bundled in Git. Complete this one-time **Step 1** checklist to configure your runtime environments and models.

---

## 1. Runtime & Orchestration Environments (Compute-Agnostic)

Hardware requirements scale cleanly with your chosen Stage 1 video backend and Stage 3 extraction backend — **not** with whether you run locally or on cloud GPUs:
- **`8 GB+` Local CUDA**: Mode B declarative CLI with **`tela_minimax_h3`** (`INT8` block-streaming, `~7.38–8.00 GiB` peak VRAM) + **`2xNomosUni SPAN`** (`~2.4–2.5 GiB`) + **`gem_soma`** (`~4.21–4.85 GiB` peak VRAM) runs 4-stage single-clip E2E pipelines locally in `4m36s`–`9m00s` (`4m36s` 73f I2V Staff Thrust, `~5m04s` 73f Ref2VA Basketball Drill, `9m00s` 107f Pattern D Pole-Spin Kick; 2-stage FLF2V Leap Slam Stages 1–3 in `8m20s`) with zero OOM (see [CLI_PIPELINE.md](CLI_PIPELINE.md)). Running `tela` on Colab is not yet live-tested (and T4 `sm_75` requires building `tela` from source per upstream docs).
- **`16 GB+` CUDA / Colab T4/L4**: Downstream research-default **`flowhmr_wilor`** (`SPAN SR + FlowHMR + WiLoR-mini`, `~2 min L4 / ~3.5 min T4`).
- **`24 GB+` CUDA / Colab L4**: Mode A **Full ComfyUI E2E** with 33B `Comfy-Org/MiniMax-H3` (`--fast-disk --cache-none` on 24 GB VRAM / 52 GB RAM hosts).

| Capability | Software / Framework | Where It Runs | Key Packages / Extensions |
|---|---|---|---|
| **Mode B — Standalone Modular CLI (`8 GB+` E2E)** | **[`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)** + **[uv](https://docs.astral.sh/uv/) + Python 3.12 (`.python-version`) / PyTorch** | Local CUDA (`8 GB+` for `tela` + `gem_soma`; `16 GB+` for `flowhmr_wilor`) or cloud GPU (`tela` on Colab not yet live-tested; T4 `sm_75` needs source build) | Declarative `scripts/local/run_pipeline.py` + `RuntimeConfig` (`--tela-bin`, `--tela-models`, `--gpu-python`, `--blender-bin`, `--model-cache-root`); zero ComfyUI dependency ([CLI_PIPELINE.md](CLI_PIPELINE.md)) |
| **Mode A — Full ComfyUI E2E Pipeline (Steps 2–7)** | **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** + built-in **BYOMocap Custom Nodes** | Local CUDA (`24 GB+` for ComfyUI `MiniMax-H3`) or Colab L4/A100 | `git clone` BYOMocap directly into `ComfyUI/custom_nodes/BYOMocap` (zero external ComfyUI extensions required; on 24 GB VRAM / 52 GB RAM GPUs such as Colab L4, launch ComfyUI with `--fast-disk --cache-none`) |
| **IK Retargeting & glTF Export (Retargeting Domain)** | **Blender 5.2 LTS** *(verified on `5.2.1 LTS`)* | Any OS (macOS / Linux / Windows) | System binary (not managed by `uv`): Step 7 runs inside Blender's bundled Python (`bpy`, `mathutils`, `numpy`) via `blender -b --python ...` |

### Python Environment Setup with `uv` (Identical on Local GPU & Colab)

> **Colab credential-isolation ordering:** On a fresh Colab runtime using [Option C](#option-c--headless-colab-cli-without-repeated-browser-consent-personal-self-managed-keyless-impersonation), complete cache preparation **before** installing third-party model dependencies or starting a model runner. After the preparation process exits successfully, pass the returned `effective_drive_root` to the runner through `--drive-root`.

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

- **Option B Runtime Preflight & Documented `uv pip check` Exceptions (`flowhmr_wilor`)**:
  - **Automatic runtime preflight**: Upstream `facebookresearch/sam-3d-body` (`mhr_head.py`) deserializes `assets/mhr_model.pt` via `torch.jit.load`, which PyTorch `2.16+` removed. On every `run_flowhmr_extract.py` run, `verify_flowhmr_torch_runtime()` checks `torch`, `torch.jit.load`, `torchvision`, and CUDA availability before cloning repositories or downloading checkpoints (and re-runs in a fresh subprocess if fallback package installation executes). Option A (`gem_soma`) does **not** use `torch.jit.load` and remains independently unconstrained (`torch>=2.10,<3.0`).
  - **Expected `uv pip check` exceptions**: On the verified Option B package set (`--extra gpu` + `torch>=2.5,<2.16` + `torchvision>=0.20,<0.30` + `wilor-mini --no-deps`), running `uv pip check --python .venv/bin/python` surfaces five intentional upstream declaration overrides (verified by focused tests in `tests/test_extraction_backends.py`):
    1. `wilor-mini` -> `torch` (`>=2.0,<=2.5` vs installed `torch>=2.5,<2.16` with callable `torch.jit.load`, paired with the `weights_only=False` `torch.load` shim in `scripts/local/extract_wilor_hands.py`).
    2. `wilor-mini` -> `ultralytics` (`==8.1.34` vs installed `ultralytics==8.4.216`, required by FlowHMR's YOLO26m detector and compatible with WiLoR-mini's YOLOv8 hand detector).
    3. `wilor-mini` -> `opencv-python` (excluded in `pyproject.toml` `[tool.uv].exclude-dependencies` and replaced by `opencv-python-headless>=4.10.0`).
    4. `wilor-mini` -> `chumpy` (fails to build/import on Python 3.12 / NumPy 2.x; `scripts/local/extract_wilor_hands.py` installs a pure-Python `chumpy` unpickling stub for `MANO_RIGHT.pkl`).
    5. `ultralytics` -> `opencv-python` (`>=4.7.0,!=4.13.0.90`, excluded in `pyproject.toml` and replaced by `opencv-python-headless>=4.10.0`).

- **Mode A (`ComfyUI` Host)** runs inside ComfyUI's own Python venv (`/path/to/comfyui-venv/bin/python`); `BYOMocap` custom nodes default to `sys.executable` unless `python_exe` is explicitly set (and Step 2 `run_minimax_h3_video.py` accepts `--comfy-python` to auto-start ComfyUI inside that venv).

---

## 2. AI Video Generation Models (Step 2 — Default Open-Source MiniMax-H3 & Swappable Alternatives)

BYOMocap ships with a live-verified default configuration using the **open-source 33B [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3)** weights via ComfyUI's native `MiniMaxH3ImageToVideo` node (supporting both I2V and native FLF2V, zero API key required), while remaining fully generator-agnostic for any `720p+` I2V / FLF2V model (`Wan 2.1 / Wan 2.2`, `Kling`, `Seedance`, `Veo`, `HunyuanVideo`, `LTX-Video`, etc.):

| File (`Comfy-Org/MiniMax-H3`) | ComfyUI Folder | Size | Target Hardware |
|---|---|---|---|
| `minimax_h3_fl2va_int8_convrot.safetensors` | `ComfyUI/models/diffusion_models/` | `31.7 GiB` | 24 GB+ VRAM (`L4`, `RTX 3090/4090`, `A100`) — auto-selected by `run_minimax_h3_video.py` |
| `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | `ComfyUI/models/text_encoders/` | `25.3 GiB` | 24 GB+ VRAM (`CLIPLoader(type="minimax")`) |
| `minimax_h3_video_vae_fp16.safetensors` | `ComfyUI/models/vae/` | `4.85 GiB` | Shared across INT8 & BF16 tiers |

> **24 GB VRAM / 52 GiB RAM Note (e.g., Colab L4 ComfyUI)**: Because the three ComfyUI weights total `~61.8 GiB`, launch ComfyUI with **`--fast-disk --cache-none`** (handled automatically by `scripts/colab/run_minimax_h3_video.py` and `scripts/colab/run_comfyui_e2e_verify.py`). This keeps DynamicVRAM weights disk-backed in reclaimable OS page cache (`~26 GiB` used RAM during 33B sampling with zero speed penalty) and avoids host-RAM OOM during `VAEDecode` and downstream mocap nodes.

### Mode B `8 GB+` Local / Cloud Video Weights (`tela_minimax_h3`)

When running Mode B via [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) on **`8 GB+` CUDA GPUs**, place the pruned INT8 weights in your `tela_models_dir` (`diffusion_models/`, `loras/`, `text_encoders/`, `vae/`):
- **Core `i2v` / `flf2v` stack**: `minimax_h3_fl2va_pruned_int8_convrot.safetensors`, `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` (LightX2V 8-step turbo LoRA), `qwen3vl_32b_minimax_h3_int4.safetensors`, and `minimax_h3_video_vae_fp16.safetensors` (optional: `minimax_h3_video_vae_int8_convrot.safetensors` or `minimax_h3_audio_vae_fp32.safetensors`).
- **Optional mode-specific weights**: `minimax_h3_ref2va_pruned_int8_convrot.safetensors` + `pika_h3_flex_ref2va_v1_bf16.safetensors` (`ref2va`), and `viggle_remake_swap_pruned_int8_convrot.safetensors` (`viggle_swap`).

See [CLI_PIPELINE.md](CLI_PIPELINE.md#3-required-weights-checklist-exact-filenames-by-mode) for the full exact-filename checklist and [VIDEO_GEN_GUIDE.md](VIDEO_GEN_GUIDE.md) for prompt contracts and alternative models.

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
| 6 | **DINOv3 Torch Hub Archive** | GitHub (`facebookresearch/dinov3`) | `~13.5 MB` | With other FlowHMR prerequisites in place, Torch Hub loads DINOv3 from a valid cache without GitHub requests on cold and warm starts. The runner uses `$TORCH_HOME/hub` when `TORCH_HOME` is set, or `${XDG_CACHE_HOME:-~/.cache}/torch/hub` otherwise, under `facebookresearch_dinov3_main/` |
| 7 | **2xNomosUni SPAN SR** | HuggingFace [`Phips/2xNomosUni_span_multijpg_ldl`](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl) | `8.9 MB` | CC BY 4.0; used in both ComfyUI (`models/upscale_models/`) and `run_span_sr_1080p.py` |
| 8 | **WiLoR-mini** | GitHub [`warmshao/WiLoR-mini`](https://github.com/warmshao/WiLoR-mini) | `~250 MB` | Auto-downloaded when installing `wilor-mini` |

### Local GPU Workstation Quick Path
On a local CUDA machine, you do **not** need Google Drive:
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
        ├── torch_hub/facebookresearch_dinov3_main.zip   # validated and extracted into Torch Hub dir on cold start
        ├── ckpts/yolo26m/yolo26m.pt
        ├── ckpts/sam-3d-body-dinov3/
        └── checkpoints/
            ├── config.json
            ├── flowhmr_base/flowhmr_base.ckpt
            └── flowhmr_latest/flowhmr_latest.ckpt
```

### Option A — Inside a Colab CPU Notebook (Mounted Drive)
```python
import os
from google.colab import drive
drive.mount('/content/drive')
# Create the project cache root once after mounting (required on first run if you skip uploading SMPL-H):
os.makedirs('/content/drive/MyDrive/byomocap', exist_ok=True)

# Commercial-clean GEM-SOMA weights only (zero HF_TOKEN, zero SMPL-H required):
!uv run --no-sync python scripts/colab/cache_models_to_drive.py --backend gem_soma --drive-root /content/drive/MyDrive/byomocap

# Or cache FlowHMR + SPAN SR (requires HF_TOKEN & pre-uploaded SMPL-H) or --backend all:
# !uv run --no-sync python scripts/colab/cache_models_to_drive.py --backend all --drive-root /content/drive/MyDrive/byomocap
drive.flush_and_unmount()
```

### Option B — Headless Colab CLI (Native Drive Mount)

Mount Google Drive onto your active Colab VM from your workstation, then run `cache_models_to_drive.py` **inside that same mounted Colab VM** (not on your local workstation):

1. **Local workstation** — mount Drive onto your named Colab session `<session>`:
   ```bash
   colab drivemount -s <session>
   ```
2. **Remote Colab VM** — in that same `<session>` (via `colab ssh -s <session>` or a script run through `colab exec -s <session> -f <script.py>`), from your prepared BYOMocap repository directory on the VM, create the cache root once after confirming `/content/drive/MyDrive` is mounted (required on first run if you skip uploading SMPL-H) and run the prefetcher:
   ```bash
   mkdir -p /content/drive/MyDrive/byomocap
   python3 scripts/colab/cache_models_to_drive.py \
     --backend gem_soma \
     --drive-root /content/drive/MyDrive/byomocap
   ```

> **Retired `rclone` path (do not use `rclone` on Colab):** BYOMocap previously documented an `rclone` cache path (`--rclone-conf` / `--remote`). Controlled Colab runs and [googlecolab/google-colab-cli#364](https://github.com/googlecolab/google-colab-cli/issues/364) correlate `rclone` transfers with rapid runtime assignment loss on Colab. The `rclone` prefetch and pull options have been removed without compatibility shims; use native Drive mount (`drive.mount('/content/drive')` or `colab drivemount` → `--drive-root`), Option C below, or direct upstream downloads instead, and do not rename or wrap `rclone` to circumvent Colab controls.

### Option C — Headless Colab CLI Without Repeated Browser Consent (Personal Self-Managed Keyless Impersonation)

For **personal, self-managed** Colab CLI runs where you want fresh runtimes to reuse your private `01_models/` Google Drive cache without repeating browser Drive consent on every allocation, use [`scripts/colab/stage_colab_drive_cache.py`](../scripts/colab/stage_colab_drive_cache.py) **before** installing third-party model dependencies or launching any model runner (see the ordering note in [Section 1](#python-environment-setup-with-uv-identical-on-local-gpu--colab)):

- **Scope & policy boundary:** Intended strictly for personal, self-managed use with explicitly shared cache resources, subject to the [Google Drive API Terms](https://developers.google.com/workspace/drive/api/terms) and applicable verification rules (multi-user distribution is out of scope). Google Drive sharing permissions determine what the service account can read (`drive.readonly` covers all files shared with that identity; `--models-folder-id` sets the lookup root). Keep secrets outside the shared `01_models/` tree and leave Domain-Wide Delegation disabled.
- **One-time setup (zero static JSON service-account keys):**
  1. In your personal GCP project (with `drive.googleapis.com` and `iamcredentials.googleapis.com` enabled), create a dedicated Service Account (e.g., `byomocap-drive-ro@<your-gcp-project>.iam.gserviceaccount.com`) with **zero project IAM roles** and **Domain-Wide Delegation disabled**.
  2. On that Service Account's **Permissions** tab only, grant your personal Google account **`Service Account Token Creator`** (`roles/iam.serviceAccountTokenCreator`).
  3. In Google Drive, share **only** `<MyDrive>/byomocap/01_models` as **Viewer (read-only)** with that Service Account and note its Folder ID.
  4. On your workstation (once): run `gcloud auth application-default login` and `gcloud auth application-default set-quota-project <your-gcp-project>`.
- **Run from your local workstation (default `--auth-mode sa_impersonation`):**
  ```bash
  uv run --with google-auth --with requests python3 scripts/colab/stage_colab_drive_cache.py \
    --session <session> \
    --backend flowhmr --checkpoint base \
    --service-account byomocap-drive-ro@<your-gcp-project>.iam.gserviceaccount.com \
    --models-folder-id <YOUR_01_MODELS_FOLDER_ID> \
    --remote-drive-root /content/byomocap_drive_cache
  ```
  - The script mints a 1-hour read-only token locally via `google-auth` impersonation, verifies `scope == drive.readonly` via `tokeninfo`, passes the token solely through `colab ssh` stdin (never `colab exec --env`, argv, env, or disk), stages only the selected backend's allowlisted files into a fresh `/content/byomocap_drive_cache/01_models/...` directory (refusing to overwrite pre-existing target files; downstream runners reuse the prepared directory within the runtime), and exits before any model runner starts. Pass `--drive-root /content/byomocap_drive_cache` to `run_flowhmr_extract.py` / `run_gem_soma_extract.py`.
  - Pass `--verify-unshared-file-id <UNSHARED_PRIVATE_FILE_ID>` during initial setup to confirm an unshared file outside `01_models/` returns HTTP `404` (missing or inaccessible).
  - If local keyless authentication fails before transfer starts, the script exits immediately with recovery steps; you can manually switch to interactive browser mount at any time with `--auth-mode hitl_drivemount`.

---

## 5. Security Hygiene
- **Never** commit `.hf_token`, `rclone.conf`, `client_secret_*.json`, API keys, or SMPL-H/MANO files to Git (`.gitignore` excludes them).
- Check where you put temporary credentials before you run these scripts. If setup fails before cleanup begins, remove temporary files manually.
  - `cache_models_to_drive.py` removes the selected `.hf_token` file only if its resolved **immediate parent** equals `--stage-dir` or `/content`. Files in nested folders remain. Tool installation, token reading and dependency imports happen before credential cleanup starts. Downloads and temporary manifests use a private subdirectory of `--stage-dir` for each run. The script removes that subdirectory on normal return or exception. Uploaded manifests remain on Drive.
  - `run_flowhmr_extract.py`: deletes `.hf_token` only when the resolved immediate parent directory equals `--work-dir` (a temporary file placed directly in `/content/` while using a different `--work-dir` is **not** auto-deleted and must be removed manually).
  - `run_gem_soma_extract.py`: does **not** read or delete `.hf_token` (all `gem_soma` weights are public).
