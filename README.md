# BYOMocap — Bring Your Own Mocap

**Zero-Actor Generative Video to Game-Ready 3D Motion Pipeline**

<p>
  <img src="assets/byomocap-hero.svg" alt="BYOMocap — Zero-Actor Generative Video to Game-Ready 3D Motion Pipeline" width="460" />
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![ComfyUI Workflows](https://img.shields.io/badge/ComfyUI-Workflows-7C3AED.svg)](workflows/comfyui/README.md)
[![Blender 4.x / 5.x](https://img.shields.io/badge/Blender-4.x%20%2F%205.x-orange.svg)](https://www.blender.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Colab T4 / L4 Ready](https://img.shields.io/badge/Colab-T4%20%2F%20L4%20Ready-yellow.svg)](docs/MODEL_DOWNLOADS.md)

**English** | [简体中文](README_zh-CN.md)

---

> **No mocap suit. No studio. No human actor.**  
> **BYOMocap** pairs **ComfyUI** video-capture workflows (vision-engineered Mocap Proxy Actor + pluggable slow-motion AI video + 1080p SPAN SR) with headless CLI 3D recovery (`FlowHMR` → `WiLoR-mini`) and cross-platform Blender IK to produce **foot-grounded, sub-4mm weapon-locked, biomechanically validated 60fps game-ready 3D animations**. Downstream 3D extraction (`SPAN + FlowHMR + WiLoR`) runs in `~3.5 min/clip` on a 16 GB+ **Local CUDA GPU** or **Colab T4/L4**, paired with headless Blender on macOS / Linux / Windows.

## Showcase: Input AI Video → Game-Ready 3D Output

Two high-difficulty two-handed martial-arts staff motions (**Thrust** & **Leap Slam**) extracted end-to-end with **BYOMocap**:

### 1. Staff Thrust (Low Bow-Stance Lunge)
![Thrust Side-by-Side Hero](showcase/videos/hero_thrust.gif)

- Videos: [1080p Input AI Video](showcase/videos/input_thrust_1080p.mp4) · [60fps Blender Render](showcase/videos/blender_thrust_flowhmr.mp4) · [Side-by-Side MP4](showcase/videos/sidebyside_thrust.mp4)
- Keyframe A/B Sheet: [FlowHMR vs. GVHMR (2×6 frames)](showcase/charts/ab_keyframes_thrust.png) · Sample Data: [`thrust_flowhmr_wilor_fullbody.npz`](showcase/data/thrust_flowhmr_wilor_fullbody.npz)

### 2. Leap Slam (Airborne Scissor-Tuck Overhead Cleave)
![Leap Slam Side-by-Side Hero](showcase/videos/hero_leap_slam.gif)

- Videos: [1080p Input AI Video](showcase/videos/input_leap_slam_1080p.mp4) · [60fps Blender Render](showcase/videos/blender_leap_slam_flowhmr.mp4) · [Side-by-Side MP4](showcase/videos/sidebyside_leap_slam.mp4)
- Keyframe A/B Sheet: [FlowHMR vs. GVHMR (2×6 frames)](showcase/charts/ab_keyframes_leap_slam.png) · Sample Data: [`leap_slam_flowhmr_wilor_fullbody.npz`](showcase/data/leap_slam_flowhmr_wilor_fullbody.npz)

### 3. Canonical Mocap Proxy Actor v2 Reference
Specifically engineered to maximize downstream HMR body estimation and WiLoR hand-detection recall (`35°` oblique fixed camera, diagonal floor perspective grid, 10 high-contrast cyan joint bands, silver pelvis waistband, bare hands, rigid orange-tipped staff):

| 35° Studio Master Anchor | 3-View Turnaround Reference |
| :---: | :---: |
| ![Proxy Actor 35deg](showcase/actor_ref/proxy_actor_v2_35deg_master.png) | ![Proxy Actor Turnaround](showcase/actor_ref/proxy_actor_v2_turnaround_3view.png) |

See [docs/ACTOR_PROXY_SPEC.md](docs/ACTOR_PROXY_SPEC.md) for the complete visual spec and generation prompt guidelines.

---

## BYOMocap Pipeline

<p>
  <img src="assets/byomocap-pipeline.svg" alt="BYOMocap Pipeline — ComfyUI (Domain 1) and Headless CLI (Domains 2–3) across Synthetic Video Capture, 3D Recovery and Fusion, and Retarget/Export" width="100%" />
</p>

- **ComfyUI + Headless CLI Orchestration (Extensible via Custom Nodes)**: Out of the box, **ComfyUI** orchestrates **Domain 1 (Synthetic Video Capture & 1080p SR, Steps 2–3)** via [`workflows/comfyui/`](workflows/comfyui/README.md), while **Domains 2–3 (3D Recovery, Fusion & Blender Export, Steps 4–7)** run as decoupled headless CLI scripts over `.mp4` / `.npz` contracts. Because every downstream stage has clean CLI and file boundaries, you can also wrap the **entire pipeline into ComfyUI Custom Nodes** for end-to-end visual orchestration whenever needed.
- **Default 3D Body Recovery (`flowhmr_base` + `--static_camera`)**: Preserves explosive martial poses (airborne tucks, deep bow-stance lunges) with `0.1–1.9 cm` floor drift; matches `--camera pi4` within `< 0.2 cm` on a fixed 35° studio rig while fitting cleanly in 16 GB VRAM.
- **Smooth flat-ground moves (`--also-latest`)**: For blocks, idles, or grounded transitions, append `--also-latest` to `scripts/colab/run_flowhmr_extract.py` (reusing FlowHMR's cached detection & SAM features in only `~+1.3 s` for `~26%` less full-body jitter) and choose the better fit per move.

---

## Pose Telemetry & Quantitative Benchmarks (FlowHMR + WiLoR vs. GVHMR + WiLoR)

| Metric (Same 1080p Input Video) | GVHMR (`-s`) + WiLoR | **BYOMocap (`FlowHMR base_static` + WiLoR)** | Gain |
|---|---:|---:|---|
| **Thrust** — Raw SMPL Floor Drift (min ankle Y span) | `9.72 cm` | **`1.91 cm`** | **-80% floor drift** |
| **Thrust** — Planted Foot Skating (P95) | `1.04 cm/f` | **`0.52 cm/f`** | **-50% foot skating** |
| **Thrust** — Pelvis Forward Lunge / Staff Tip Reach | `18.5 cm` / `2.04 m` | **`28.7 cm` / `2.21 m`** | **+55% lunge drive, +17 cm reach** |
| **Thrust** — Body / Staff Peak Synchronization | `f26` vs `f18` (8f lag) | **`f19` vs `f20` (in sync)** | **Synced strike impact** |
| **Thrust** — Body / Wrist Acceleration Jitter RMS | `9.44 / 17.11 mm` | **`7.73 / 14.66 mm`** | **-18% / -14% jitter** |
| **Thrust** — Weapon Grip Lock Error (R / L) | `0.00 / 0.83 cm` | **`0.00 / 0.39 cm`** | **< 4 mm two-handed lock** |
| **Leap Slam** — Landing Floor Drift (start vs. end) | `4.39 cm` | **`0.13 cm`** | **-97% landing drift** |
| **Leap Slam** — Peak Overhead Reach Above Head | `+31.0 cm` | **`+38.1 cm`** | **Full overhead airborne reach** |

> **Hand Detection Recall (`544p` baseline vs. `1080p SPAN + det_imgsz<=1280 + 3D Wrist ROI`)**: WiLoR-mini right-hand recall jumps from `52.1% → 100.0%` (`+47.9 pp`) on Thrust and dual-hand recall from `11.8% → 78.5%` (`+66.7 pp`) on Leap Slam with zero finger hallucination.

| Extracted 3D World Pose (FlowHMR + WiLoR, Pre-IK) — Thrust | Extracted 3D World Pose (FlowHMR + WiLoR, Pre-IK) — Leap Slam |
| :---: | :---: |
| ![Thrust 3D World Pose](showcase/charts/pose3d_skeleton_thrust.png) | ![Leap Slam 3D World Pose](showcase/charts/pose3d_skeleton_leap_slam.png) |

| Thrust Pose Telemetry (FlowHMR vs. GVHMR) | Leap Slam Pose Telemetry (FlowHMR vs. GVHMR) |
| :---: | :---: |
| ![Thrust Telemetry](showcase/charts/telemetry_thrust_ab.png) | ![Leap Slam Telemetry](showcase/charts/telemetry_leap_slam_ab.png) |

---

## Why BYOMocap?

BYOMocap builds on the open-source 3D vision ecosystem to deliver an end-to-end **zero-actor, game-production workflow** tailored for indie developers and technical artists:

| Dimension | Traditional Real-Actor Capture | Conventional Video-to-FK Workflows | **BYOMocap Approach** |
|---|---|---|---|
| **Source Footage & Orchestration** | Requires human performers, cameras, and studio space | Assumes pre-recorded real-world video | **ComfyUI-orchestrated virtual stage**: Proxy Actor v2 + pluggable `0.5×` slow-mo AI video (`MiniMax-H3 / Wan / etc.`) + 1080p SPAN SR |
| **Body Recovery** | Optical / IMU hardware or multi-view calibration | Standard monocular estimators (can drift vertically on leaps/lunges) | **`FlowHMR (base_static)`** (`-80%` floor drift, full dynamic range) + optional `--also-latest` (`~+1.3 s`, `~26%` less full-body jitter) |
| **Hand Fidelity** | Dedicated mocap gloves | Often omitted or degraded under arm/prop occlusion | **`WiLoR-mini (<=1280 + 3D Wrist ROI)`** fused via circular-mean world-yaw alignment |
| **Retargeting & QA** | Manual frame-by-frame DCC mocap cleanup | Direct FK bone copy (prone to foot skating / prop detachment) | **Two-Pass Coupled Weapon-Hand IK** (analytical 2-bone arm/leg + weapon rail) + automated **biomechanical & action-contract QA (Gate-4)** |
| **Runtime & Cost** | Specialized studio hardware | Often tied to a fixed local GPU or single-OS app | **Compute-agnostic & low-cost**: downstream 3D extraction runs in `~3.5 min/clip` on any 16 GB+ GPU (local or cloud) + cross-platform headless Blender → decoupled glTF 2.0 |

---

## Quick Start

> **Important — No Model Weights or Character Assets Included**: This repository contains **zero** model weights, body-model `.npz` files, or proprietary character `.blend` meshes. Follow [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) to configure your environments and obtain required upstream assets (`ComfyUI` + your chosen video generator, `AMASS SMPL-H / MANO`, gated Meta `SAM 3D Body`, `FlowHMR`, `YOLO26m`, `2xNomosUni SPAN`, `WiLoR-mini`).

### Step 1 — Configure Runtime Environments & Prepare Models
1. **Orchestration & Video Generation (ComfyUI)**: Install [ComfyUI](https://github.com/comfyanonymous/ComfyUI) + [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite), place `2xNomosUni_span_multijpg_ldl.safetensors` in `ComfyUI/models/upscale_models/`, and prepare any `720p+` I2V / FLF2V video model of your choice (see [docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md) for the candidate model list).
2. **Downstream 3D & Blender Environment**: Install **Blender 4.x / 5.x**, `ffmpeg`, and Python 3.10+ (`torch`, `numpy`, `scipy`, `opencv-python-headless`, `Pillow`, `wilor-mini`), and obtain the required 3D vision models (`AMASS SMPL-H / MANO`, `SAM 3D Body`, `FlowHMR`, `YOLO26m`). See [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) for local GPU and Colab paths.
3. **If Running on Colab — Cache 3D Vision Models to Google Drive (Optional, One-Time, Zero GPU Quota)**:
```bash
# Colab only (skip if running on a local GPU workstation):
# Run on a free Colab CPU runtime with Drive mounted or your own rclone.conf + HF_TOKEN
python3 scripts/colab/cache_models_to_drive.py \
  --drive-root /content/drive/MyDrive/byomocap
```

### Step 2 — Generate Slow-Motion Proxy Actor Video (via ComfyUI)
- **Fast Trial (Zero Video Generation Needed)**: Want to test 3D extraction and Blender IK immediately? Use the pre-upscaled sample [`showcase/videos/input_thrust_1080p.mp4`](showcase/videos/input_thrust_1080p.mp4) and jump straight to **Step 4**.
- **Generate Your Own Action**:
  1. Copy [`showcase/actor_ref/proxy_actor_v2_35deg_master.png`](showcase/actor_ref/proxy_actor_v2_35deg_master.png) (or your own Proxy Actor image) into `ComfyUI/input/`.
  2. In ComfyUI, wire `LoadImage` into your chosen `720p+` I2V / FLF2V generator (the Showcase clips above were generated with **MiniMax-H3**; see [`workflows/comfyui/README.md`](workflows/comfyui/README.md) for the wiring contract).
  3. Keep the locked `35°` camera + `0.5×` slow-motion contract (`720p+`, native generator FPS, zero pan/zoom, full body inside frame, rigid prop) → outputs `input_720p_slow.mp4`. See [docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md) for single-stage I2V & two-stage FLF2V prompt recipes.

### Step 3 — Upscale Generated 720p Slow-Mo Video to 1080p (Zero Finger Hallucination)
- **Option A — ComfyUI**: Drag [`workflows/comfyui/span_1080p_upscale.json`](workflows/comfyui/span_1080p_upscale.json) into ComfyUI (or chain `ImageUpscaleWithModel` directly onto Step 2) to export `1920x1080` (`CRF 15`, native FPS).
- **Option B — Headless CLI (Batch)**:
```bash
python3 scripts/colab/run_span_sr_1080p.py \
  --video input_720p_slow.mp4 \
  --out clip_1080p.mp4
```

### Step 4 — Extract Full-Body 3D Motion via FlowHMR (`base_static` + SMPL-H FK)
```bash
# Default (high-dynamic combat / leaps):
# Local GPU: pass --smplh-npz /path/to/smplh/neutral/model.npz (with HF_TOKEN exported)
# Colab: pass --drive-root /content/drive/MyDrive/byomocap instead
python3 scripts/colab/run_flowhmr_extract.py \
  --video clip_1080p.mp4 \
  --tag my_thrust \
  --out-dir . \
  --smplh-npz /path/to/smplh/neutral/model.npz

# Smooth flat-ground moves (also exports flowhmr_latest in ~+1.3s for comparison):
python3 scripts/colab/run_flowhmr_extract.py \
  --video clip_1080p.mp4 \
  --tag my_block \
  --also-latest \
  --out-dir . \
  --smplh-npz /path/to/smplh/neutral/model.npz
```

### Step 5 — High-Recall Hand Pose Extraction via WiLoR-mini (`1280 + 3D Wrist ROI`)
```bash
python3 scripts/local/extract_wilor_hands.py \
  --video clip_1080p.mp4 \
  --gvhmr-npz my_thrust_flowhmr_base_static_fk.npz \
  --out-npz my_thrust_wilor.npz \
  --out-qc my_thrust_wilor_qc.png \
  --det-imgsz auto --det-imgsz-max 1280 --wrist-roi fallback
```

### Step 6 — Fuse FlowHMR Body + WiLoR Hands (Circular-Mean World-Yaw Alignment)
```bash
python3 scripts/local/fuse_body_hands.py \
  --flowhmr-fk my_thrust_flowhmr_base_static_fk.npz \
  --wilor-fullbody my_thrust_wilor.npz \
  --out-npz my_thrust_fullbody.npz
```

### Step 7 — Headless Blender Retargeting with Coupled Weapon-Hand IK, QA & Decoupled glTF 2.0 Export
```bash
# Uses the built-in showcase config (`configs/examples/thrust_leap_slam.json`).
# To retarget your own `my_thrust_fullbody.npz` from Step 6, copy that JSON and update its `"npz"` path.
blender -b --python-exit-code 1 --python scripts/local/retarget_coupled_ik.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/rig_profiles/biped_arp_staff.json \
  --config configs/examples/thrust_leap_slam.json \
  --blend-out output_animated.blend \
  --export-glb-dir ./exported_glbs
```

---

## Roadmap
- [x] **ComfyUI Domain 1 Workflows (Steps 2–3)**: Generator-agnostic video wiring contract + deterministic `2xNomosUni SPAN` 1080p super-resolution reference template ([`workflows/comfyui/`](workflows/comfyui/README.md)).
- [ ] **End-to-End ComfyUI Custom Node Wrapper (Steps 4–7)**: Isolated-environment nodes wrapping `FlowHMR` + `WiLoR-mini` + fusion + headless Blender IK → `.glb` without polluting ComfyUI's base Python environment.
- [ ] **Expanded Rig Profiles**: Production-tested profiles for Rigify, Unreal Mannequin (UE5), and Unity Humanoid in addition to Auto-Rig Pro and Mixamo.

---

## Documentation
- [Pipeline Architecture & Empirical A/B Findings](docs/ARCHITECTURE.md)
- [Environment Setup & Model Downloads (Step 1)](docs/MODEL_DOWNLOADS.md)
- [AI Slow-Motion Video Generation Guide (Step 2 — ComfyUI)](docs/VIDEO_GEN_GUIDE.md)
- [ComfyUI Orchestration Workflows](workflows/comfyui/README.md)
- [Mocap Proxy Actor v2 Visual Specification](docs/ACTOR_PROXY_SPEC.md)
- [Two-Pass Coupled Weapon-Hand IK & Rig Profiles](docs/RETARGET_AND_IK.md)
- [Third-Party Licenses & Compliance Notice](THIRD_PARTY_LICENSES.md)

## License
Released under the [MIT License](LICENSE). All upstream models and body models remain subject to their respective licenses — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
