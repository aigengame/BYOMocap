# Environment Setup & Model Downloads Guide (Step 1)

`BYOMocap` distributes **code, ComfyUI workflow templates, configs, and showcase outputs only** — no upstream weights or body models are bundled in Git. Complete this one-time **Step 1** checklist to configure your runtime environments and models.

---

## 1. Runtime & Orchestration Environments (Compute-Agnostic)

Downstream GPU stages (`SPAN SR`, `FlowHMR`, `WiLoR-mini`) run interchangeably on a **Local CUDA GPU (`16 GB+ VRAM`)** or on **Google Colab T4/L4** (`~3.5 min/clip`). Video generation hardware requirements depend on the generator you choose.

| Capability | Software / Framework | Where It Runs | Key Packages / Extensions |
|---|---|---|---|
| **Visual Workflow Orchestration (Domain 1; extensible via Custom Nodes)** | **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** | Local CUDA GPU or Colab GPU | [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) (`VHS_LoadVideo`, `VHS_VideoCombine`); place `2xNomosUni_span_multijpg_ldl.safetensors` in `ComfyUI/models/upscale_models/` |
| **3D Motion Recovery & Fusion (Domain 2)** | **Python 3.10+ / PyTorch (Headless CLI)** | Local CUDA GPU or Colab T4/L4 | `torch`, `numpy`, `scipy`, `opencv-python-headless`, `Pillow`, `ffmpeg`, `spandrel`, `wilor-mini` (plus `rclone` if using Colab Drive caching) |
| **IK Retargeting & glTF Export (Domain 3)** | **Blender 4.x / 5.x (Headless CLI)** | Any OS (macOS / Linux / Windows) | Blender bundled Python (`numpy`) for `retarget_coupled_ik.py` and `validate_motion.py` |

---

## 2. Candidate AI Video Generation Models (Step 2)

BYOMocap is generator-agnostic: pick any `720p+` I2V / FLF2V model (such as **MiniMax-H3 / Hailuo**, **Wan 2.1 / Wan 2.2**, **Kling**, **Seedance**, **Veo**, **HunyuanVideo**, or **LTX-Video**). See [VIDEO_GEN_GUIDE.md](VIDEO_GEN_GUIDE.md) for the authoritative candidate model table, prompt contracts, and single-stage I2V vs. two-stage FLF2V recipes.

---

## 3. Required Downstream 3D Vision & Body Models

| # | Model / Asset | Source | Size | Access / Notes |
|---|---|---|---|---|
| 1 | **AMASS Extended SMPL-H (16-beta)** (`neutral/model.npz`) | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/) | `87.3 MB` | Free academic registration required; download **Extended SMPL+H (used in AMASS)** (`smplh.tar.xz`), unpack `neutral/model.npz` |
| 2 | **SAM 3D Body (DINOv3)** | HuggingFace [`facebook/sam-3d-body-dinov3`](https://huggingface.co/facebook/sam-3d-body-dinov3) | `~2.81 GB` | Gated Meta repo — click "Request Access" on HuggingFace and wait for approval |
| 3 | **FlowHMR Checkpoints** (`flowhmr_base` + optional `flowhmr_latest`) | HuggingFace [`fafsaf1/flowhmr-0.46B`](https://huggingface.co/fafsaf1/flowhmr-0.46B) | `1.84 GB` each | Public HF download (`flowhmr_base` required; `flowhmr_latest` optional for smooth flat-ground moves) |
| 4 | **YOLO26m Detector** (`yolo26m.pt`) | HuggingFace [`Ultralytics/YOLO26`](https://huggingface.co/Ultralytics/YOLO26) | `44.3 MB` | Auto-downloaded by cacher/runner |
| 5 | **SMPL Neutral J_regressor** | GitHub (`zju3dv/GVHMR`) | `662 KB` | Auto-downloaded by cacher/runner |
| 6 | **DINOv3 Torch Hub Zip** | GitHub (`facebookresearch/dinov3`) | `13.5 MB` | Auto-cached to avoid cold GitHub fetch on Colab |
| 7 | **2xNomosUni SPAN SR** | HuggingFace [`Phips/2xNomosUni_span_multijpg_ldl`](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl) | `8.9 MB` | CC BY 4.0; used in both ComfyUI (`models/upscale_models/`) and `run_span_sr_1080p.py` |
| 8 | **WiLoR-mini** | GitHub [`WarmTail/WiLoR-mini`](https://github.com/WarmTail/WiLoR-mini) | `~250 MB` | Auto-downloaded when installing `wilor-mini` |

### Local GPU Workstation Quick Path
On a local CUDA machine, you do **not** need Google Drive or `rclone`:
- `run_span_sr_1080p.py` automatically defaults `--model` to `models/upscale_models/2xNomosUni_span_multijpg_ldl.safetensors` (auto-downloading if absent).
- `run_flowhmr_extract.py` automatically defaults `--work-dir` to `./work_flowhmr` when `/content` is not writable. Export `HF_TOKEN` (for gated `facebook/sam-3d-body-dinov3`) and pass `--smplh-npz /path/to/smplh/neutral/model.npz --out-dir .` — all other FlowHMR checkpoints download automatically into `./work_flowhmr/FlowHMR/`.

---

## 4. If Running on Colab — Optional Google Drive Model Cache (Zero GPU Quota)

> **Local GPU users**: Skip this section and use the Local GPU Workstation Quick Path above.  
> **Colab users**: Caching weights once in Google Drive lets future Colab GPU sessions start in seconds without re-downloading multi-GB checkpoints.

Upload `smplh/neutral/model.npz` once to your Google Drive at:
```text
<MyDrive>/byomocap/body_models/smplh/neutral/model.npz
```

Then run `scripts/colab/cache_models_to_drive.py` on a **free Colab CPU runtime** (zero GPU quota!) to populate:
```text
<MyDrive>/byomocap/
├── body_models/smplh/neutral/model.npz
└── 01_models/
    ├── upscale_models/
    │   └── 2xNomosUni_span_multijpg_ldl.safetensors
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

# Set HF_TOKEN via Colab Secrets or upload ephemeral /content/.hf_token (deleted automatically after caching)
!python3 scripts/colab/cache_models_to_drive.py --drive-root /content/drive/MyDrive/byomocap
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
- `run_flowhmr_extract.py` automatically deletes ephemeral `.hf_token` and `.rclone.conf` files placed inside `--work-dir` once model loading finishes (and never removes persistent configs outside `--work-dir`).
