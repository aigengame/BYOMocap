# BYOMocap Architecture & Empirical Design Notes

This document explains *why* each stage of **BYOMocap** exists and records the empirical A/B measurements behind every default choice.

## 1. Orthogonal Architecture: Functional Domains × Orchestration × Compute

To avoid coupling pipeline stages to specific hardware or cloud hosts, **BYOMocap** separates three orthogonal dimensions:

1. **Functional Domains (Data-Contract Partition)**:
   - **Domain 1 — Synthetic Video Capture (Stages 01–03)**: `Proxy Actor v2` → `Pluggable AI Video Gen` → `1080p SPAN SR` → outputs **`clip_1080p.mp4`** (`1920×1080 @ 24fps`).
   - **Domain 2 — 3D Motion Recovery & Fusion (Stages 04a, 04b, 05)**: `FlowHMR (Body)` + `WiLoR-mini (Hands)` → `Circular-Mean World Fusion` → outputs **`motion_fullbody.npz`** (unified Y-up world skeleton + hand vectors).
   - **Domain 3 — Rig Retargeting, QA & Engine Export (Stage 06)**: `Two-Pass Coupled Weapon-Hand IK` + `Gate-4 Biomechanical QA` → outputs **decoupled `glTF 2.0 (.glb)`** for Godot / Unreal / Unity.
2. **Orchestration Plane (Full-Pipeline Framework)**:
   - **ComfyUI** is the overarching visual orchestration framework (alongside headless CLI execution for CI/batch runs). Ready-to-import ComfyUI workflows ship today for Domain 1 (`workflows/comfyui/`), while Domains 2–3 connect cleanly across the `.mp4` / `.npz` contracts and are designed to plug into the same ComfyUI orchestration graph (via CLI runners today and isolated-environment Custom Nodes on the Roadmap).
3. **Compute & Deployment Topology (Compute-Agnostic)**:
   - Every GPU stage (`ComfyUI`, `SPAN SR`, `FlowHMR`, `WiLoR-mini`) can run either on a **Local CUDA Workstation (16–24 GB VRAM)** or on **Cloud Colab T4/L4** — users mix and match freely:

| Topology | GPU Stages (ComfyUI / Video / SPAN / FlowHMR / WiLoR) | Blender IK & glTF Export | Best For |
|---|---|---|---|
| **All-Local Workstation** | Local CUDA GPU (`16–24 GB VRAM`, e.g. Wan + SPAN + FlowHMR + WiLoR) | Same machine (Headless Blender) | Fully offline studios, zero cloud transfer |
| **Cloud / Hybrid** | Google Colab T4/L4 (runs ComfyUI / SPAN / FlowHMR / WiLoR) + optional Cloud Video API (MiniMax-H3 / Kling) | Any local laptop (macOS / Linux / Windows) | Indie devs without a dedicated local CUDA GPU |

---

## 2. Six-Stage Pipeline Detail

1. **Stage 01 — Mocap Proxy Actor v2 (`docs/ACTOR_PROXY_SPEC.md`, Domain 1)**
   - Generates a vision-estimator-friendly studio actor (35° fixed oblique angle, diagonal floor perspective grid, 10 high-contrast cyan limb bands, silver pelvis belt, bare hands, rigid orange-tip prop).
   - Eliminates loose cloth occlusion, camera drift, and low-contrast silhouettes before video generation even begins.
2. **Stage 02 — Pluggable Slow-Motion Generative Video (`720p+ @ 24fps + 0.5x slow`, Domain 1)**
   - Generating combat/athletic strikes at `0.5x` slow-motion doubles effective temporal resolution and suppresses motion blur on fast-moving hands and weapons.
   - Orchestrated in **ComfyUI** (`workflows/comfyui/proxy_i2v_wan_template.json`, see `docs/VIDEO_GEN_GUIDE.md`) so users can plug in any `720p+` I2V / FLF2V generator — via **hosted API nodes** (**MiniMax-H3 / Hailuo** used in Showcase benchmarks, Kling, Seedance, Veo, or hosted Wan APIs) or **self-hosted open-weight models** running on your own local or cloud GPU (**Wan 2.1 / Wan 2.2**, HunyuanVideo, LTX-Video).
3. **Stage 03 — Zero-Hallucination 1080p Super-Resolution (`2xNomosUni SPAN`, Domain 1)**
   - Diffusion upscalers hallucinate distorted fingers when hands occupy `< 40px`.
   - `2xNomosUni_span_multijpg_ldl.safetensors` (CC BY 4.0) runs natively in ComfyUI (`workflows/comfyui/span_1080p_upscale.json`) or via `spandrel` FP16 CLI (`scripts/colab/run_span_sr_1080p.py`, `~30s/clip` on a T4), restoring razor-sharp finger edges with zero hallucination.
4. **Stage 04a — Full-Body 3D Recovery (`FlowHMR base_static [+ optional --also-latest]`, Domain 2)**
   - **Static camera (`--static_camera`) vs `pi4`**: On a fixed 35° studio rig, trajectory delta between `--static_camera` and `--camera pi4` is `< 0.2 cm`. `--static_camera` skips Pi4 SLAM, saving VRAM and fitting cleanly on 16 GB Colab T4 (`--sam_chunk_size 16`), 24 GB L4 (`--sam_chunk_size 32`), or equivalent local CUDA GPUs.
   - **`flowhmr_base` vs `flowhmr_latest` vs `GVHMR`**:
     - `flowhmr_base` preserves full dynamic range (airborne scissor-tuck leaps, deep bow-stance lunges) while reducing raw floor drift by **-80%** (`9.72 cm -> 1.91 cm` on thrust; `4.39 cm -> 0.13 cm` on leap slam).
     - `flowhmr_latest` applies PHC+ RL physics smoothing (`-26%` lower jitter) but slightly damps extreme acrobatic poses. Use `--also-latest` (`+1.3 s`, reusing FlowHMR's cached detection & SAM features) on smooth flat-ground moves (blocks, idles, transitions) and pick the better clip.
5. **Stage 04b + 05 — Occlusion-Resilient Hand Extraction & World Fusion (`WiLoR-mini 1280 + 3D Wrist ROI` + `fuse_body_hands.py`, Domain 2)**
   - FlowHMR's native SMPL-H hands fail on heavily occluded hands (palm-Y correlation `-0.30..+0.04`).
   - **Detector sweet spot**: Default YOLO `imgsz=640` downscales 1080p back to 360p; `imgsz=1920` triggers shoe/foot false positives. Capping adaptive `det_imgsz <= 1280` + two-pass **3D wrist-projected native-resolution ROI** raises hard-frame hand detection from `52.1% -> 100%` (thrust R) and `11.8% -> 78.5%` (leap slam).
   - **Coordinate Alignment**: `fuse_body_hands.py` (pure NumPy, zero Blender dependency) unwraps axis-angles, resamples FlowHMR 30fps to match 24fps video length `T`, and solves the exact world Y-yaw offset via circular mean `atan2(mean(sin), mean(cos))` (immune to `±180°` wrap flips) to rotate WiLoR palm/thumb/hand vectors into FlowHMR world coordinates, producing the standardized `motion_fullbody.npz` contract.
6. **Stage 06 — Two-Pass Coupled Weapon-Hand IK + Automated Biomechanical QA (Gate-4) (`docs/RETARGET_AND_IK.md`, Domain 3)**
   - Breaks the monocular weapon lever-arm amplification (`~2.1m weapon / 0.3m hand spacing`) by stabilizing the weapon rail on the action's gameplay plane while solving closed-loop 2-bone arm IK + 2-bone leg grounding IK + automated `G1/G2/G3` validation and decoupled `glTF 2.0` export in headless Blender.

## 3. Unified Full-Body Motion Contract (`motion_fullbody_v2.npz`)

`scripts/local/fuse_body_hands.py` outputs a standardized `.npz` consumed by Blender retargeting:

| Key | Shape | Coordinate System & Meaning |
|---|---|---|
| `global_orient` | `(T, 3)` | SMPL root axis-angle (Y-up, `+Y` up, `+Z` forward, `+X` left) |
| `body_pose` | `(T, 21, 3)` | SMPL 21 body joint local axis-angles |
| `transl` | `(T, 3)` | Root translation in meters (Y-up) |
| `betas` | `(T, 10)` | SMPL shape parameters |
| `joints_3d` | `(T, 24, 3)` | World 3D joint positions via exact SMPL-H FK |
| `fps` | `(1,)` | Source video framerate (typically `24.0`) |
| `palm_normal_world` | `(T, 2, 3)` | WiLoR `[L, R]` unit palm normals rotated into FlowHMR world |
| `thumb_axis_world` | `(T, 2, 3)` | WiLoR `[L, R]` unit thumb axes rotated into FlowHMR world |
| `hand_fwd_world` | `(T, 2, 3)` | WiLoR `[L, R]` unit wrist-to-MCP vectors rotated into FlowHMR world |
| `hand_conf` | `(T, 2)` | Per-frame `[L, R]` detection confidence `[0..1]` |
| `finger_curl` | `(T, 2, 5)` | Optional per-finger curl observations `[0..1]` |
