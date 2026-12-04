# Environment Setup, Model Downloads & Google Drive Caching Guide (Step 1)

`BYOMocap` distributes **code, ComfyUI workflow templates, configs, and showcase outputs only** — no upstream weights or body models are bundled in Git. Complete this one-time **Step 1** checklist to configure your runtime environments and models.

---

## 1. Runtime & Orchestration Environments (Compute-Agnostic)

All GPU stages (`ComfyUI`, `SPAN SR`, `FlowHMR`, `WiLoR-mini`) run interchangeably on a **Local CUDA GPU (16–24 GB VRAM)** or on **Google Colab T4/L4** — choose whichever compute topology fits your hardware:

| Capability | Software / Framework | Where It Runs | Key Packages / Extensions |
|---|---|---|---|
| **Full-Pipeline Orchestration** | **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** | Local CUDA GPU or Colab GPU | [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) (`VHS_LoadVideo`, `VHS_VideoCombine`); copy `2xNomosUni_span_multijpg_ldl.safetensors` to `ComfyUI/models/upscale_models/` |
| **3D Motion Recovery & Fusion** | **Python 3.10+ / PyTorch** (CLI or ComfyUI runner) | Local CUDA GPU or Colab T4/L4 | `FlowHMR`, `wilor-mini`, `spandrel`, `numpy`, `scipy`; optional `rclone` for Google Drive model caching |
| **IK Retargeting & glTF Export** | **Blender 4.x / 5.x** (Headless CLI) | Any OS (macOS / Linux / Windows) | Blender bundled Python (`numpy`, `scipy`) for `retarget_coupled_ik.py` and `validate_motion.py` |

---

## 2. Candidate AI Video Generation Models (Step 2 — Choose One)

BYOMocap does **not** lock you into a single video generator. Choose any `720p+ @ 24fps` I2V / FLF2V model that runs inside ComfyUI (or exports clean MP4 into `ComfyUI/input/`):

| Model / Backend | Access / Hosting Options | Typical Requirements | Notes & BYOMocap Fit |
|---|---|---|---|
| **MiniMax-H3 / Hailuo** *(Showcase benchmark reference)* | Hosted API / ComfyUI API node | API credits (no GPU needed) | High temporal stability on fast two-handed weapon strikes and acrobatic leaps |
| **Wan 2.1 / Wan 2.2 (I2V / FLF2V 14B FP8)** | Self-hosted in ComfyUI (local or cloud GPU via `proxy_i2v_wan_template.json`) **or** Hosted API | 16–24 GB VRAM when self-hosted (FP8 / GGUF), or API credits | Apache-2.0 open weights; chains directly into SPAN 1080p in one ComfyUI graph |
| **Kling / Seedance / Veo** | Hosted API / ComfyUI API node | API credits | Strong FLF2V support for multi-beat airborne actions (`Key-A -> Key-B -> Key-C`) |
| **HunyuanVideo / LTX-Video** | Self-hosted in ComfyUI (local or cloud GPU) **or** Hosted API | 12–24 GB VRAM when self-hosted | Open-weight alternatives well suited for grounded strikes, blocks, and idles |

See [VIDEO_GEN_GUIDE.md](VIDEO_GEN_GUIDE.md) for ComfyUI wiring, prompt contracts, and single-stage I2V vs. two-stage FLF2V recipes.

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

---

## 4. Recommended Google Drive Cache Layout (Optional, Zero GPU Quota)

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
- Both `cache_models_to_drive.py` and `run_flowhmr_extract.py` automatically delete `/content/.hf_token` and `/content/.rclone.conf` once model loading finishes.
