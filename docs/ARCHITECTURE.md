# BYOMocap Architecture & Empirical Design Notes

This document explains *why* each component of **BYOMocap** exists and records the empirical A/B measurements behind every default choice.

## 1. Orthogonal Architecture: Functional Domains × Orchestration × Compute

To avoid coupling pipeline responsibilities to specific hardware or cloud hosts, **BYOMocap** separates three orthogonal dimensions:

1. **Functional Domains (Data-Contract Partition)**:
   - **Domain 1 — Synthetic Video Capture (Steps 2–3)**: **Jet** (`Proxy Actor v2`) → `Pluggable AI Video Gen` → `1080p SPAN SR` → outputs **`clip_1080p.mp4`** (`1920×1080`, native generator FPS).
   - **Domain 2 — Pluggable 3D Motion Recovery & Fusion (Steps 4–6)**: Dispatched via `ExtractionBackendRegistry` (`scripts/local/run_extract.py`), supporting both the **Research Default (`flowhmr_wilor`)** (`FlowHMR` + `WiLoR-mini` → `fuse_body_hands.py`) and the **Commercial-Clean SMPL-Free backend (`gem_soma`)** (`NVlabs/GEM-X` + `SOMA-X 0.3.3` 77-joint whole-body via `run_gem_soma_extract.py`) plus custom `--plugin` extractors → outputs **`CanonicalMotion v3`** (`*_canonical_v3.npz`, skeleton-agnostic Y-up world rotations, positions, and hand vectors; legacy `v2` SMPL-H `.npz` clips remain transparently supported via in-memory FK lift). See [EXTRACTION_BACKENDS.md](EXTRACTION_BACKENDS.md).
   - **Domain 3 — Rig Retargeting, QA & Engine Export (Step 7)**: `Two-Pass Coupled Weapon-Hand IK` + `Gate-4 Biomechanical QA` → outputs **animation-only (`--anims-out`) or decoupled (`--export-glb-dir`) `glTF 2.0 (.glb)`** for Godot / Unreal / Unity (see `docs/RETARGET_AND_IK.md`).
2. **Orchestration Plane (Dual-Mode: Standalone Modular CLI + Full ComfyUI E2E Pipeline)**:
   - **Standalone Modular CLI Mode (Single Source of Truth)**: Every step (`run_minimax_h3_video.py`, `splice_video_segments.py`, `run_span_sr_1080p.py`, `run_extract.py`, `run_gem_soma_extract.py`, `run_flowhmr_extract.py`, `extract_wilor_hands.py`, `fuse_body_hands.py`, `retarget_coupled_ik.py`, `generate_test_rig.py`) is an independent, decoupled CLI script communicating strictly through `.mp4` / `.npz` / `.glb` file contracts. Users can invoke or re-run any single stage independently.
   - **Full ComfyUI E2E Pipeline Mode (Thin Subprocess-Isolated Custom Nodes)**: Root `__init__.py` + `comfyui_nodes/` exposes 8 thin ComfyUI Custom Nodes (`BYOMocapSaveVideo`, `BYOMocapSpliceVideos`, `BYOMocapSpanSR`, `BYOMocapExtract3D`, `BYOMocapFlowHMR`, `BYOMocapWiLoRHands`, `BYOMocapFuseBodyHands`, `BYOMocapBlenderCoupledIK`) that delegate directly to the CLI scripts with zero duplicated CV/IK math. Simply `git clone` BYOMocap into `ComfyUI/custom_nodes/BYOMocap` to run Steps 2–7 in a single ComfyUI graph (including commercial-clean `workflows/comfyui/byomocap_gem_soma_extract.json`, Pattern A single-stage I2V, and Pattern B multi-stage FLF2V + seam-deduplicated splice); each node supports optional `python_exe` / `blender_exe` isolation and flushes ComfyUI VRAM/RAM pins (`unload_all_models` + `free_pins` + `cleanup_models_gc` + `malloc_trim(0)`) before handing off to downstream subprocesses.
3. **Compute & Deployment Topology (Compute-Agnostic)**:
   - Downstream 3D extraction runs on a single consumer/cloud GPU: `SPAN SR + FlowHMR + WiLoR-mini` takes `~3.5 min/clip` on a 16 GB GPU (Local CUDA or Colab T4/L4); `GEM-SOMA` runs in `~2.2 min/clip` on Colab L4 (23 GB) and has been externally verified on native Windows RTX 3080 (12 GB) in `~2.5 min/clip`. Video generation resource requirements depend on the user's chosen model.

| Topology | GPU Workloads (ComfyUI / SPAN / GEM-SOMA or FlowHMR+WiLoR) | Blender IK & glTF Export | Best For |
|---|---|---|---|
| **All-Local Workstation** | Local CUDA GPU (`16 GB+` for downstream 3D extraction; video gen VRAM varies by model) | Same machine (Headless Blender) | Offline studios, zero cloud transfer |
| **Colab / Hybrid** | Google Colab T4/L4 | Any local machine (macOS / Linux / Windows) | Developers without a dedicated local CUDA GPU |

---

## 2. Pipeline Component Details

1. **Jet — Virtual Mocap Actor v2 (`docs/JET_SPEC.md`, Domain 1)**
   - **Jet** is a vision-engineered virtual mocap performer (35° fixed oblique angle, diagonal floor perspective grid, jet-black compression suit with 10 high-contrast cyan limb bands, silver pelvis belt, bare hands, rigid orange-tip prop).
   - Eliminates loose cloth occlusion, camera drift, and low-contrast silhouettes before video generation even begins.
2. **Pluggable Slow-Motion Generative Video (`720p+, 0.5x slow`, Domain 1 / Step 2)**
   - Generating combat/athletic strikes at `0.5x` slow-motion doubles effective temporal resolution and suppresses motion blur on fast-moving hands and weapons.
   - Orchestrated in **ComfyUI** (see `workflows/comfyui/README.md` and `docs/VIDEO_GEN_GUIDE.md`) or standalone via `scripts/colab/run_minimax_h3_video.py`. The live-verified E2E reference uses the open-source 33B **`Comfy-Org/MiniMax-H3`** (`INT8_CONVROT`, `1280×704 @ 24 fps`, `73f = 3.0 s` slow-mo via native `MiniMaxH3ImageToVideo`), while remaining pluggable for **Wan 2.1 / Wan 2.2**, **Kling**, **Seedance**, **Veo**, **HunyuanVideo**, or **LTX-Video**.
   - **24 GB VRAM / 52 GiB RAM Engineering Note (Colab L4)**: Because `MiniMax-H3 (31.7 GiB) + Qwen3VL (25.3 GiB) + VideoVAE (4.85 GiB)` (`~61.8 GiB` on disk) exceeds 52 GiB host RAM when staged in anonymous RAM, launching ComfyUI with `--fast-disk --cache-none` keeps weights disk-backed in reclaimable Linux page cache (`~26 GiB` used RAM during sampling, zero slowdown at `21 s/it`). Immediately after `VAEDecode`, `BYOMocapSaveVideo` streams the 720p MP4 to disk and releases ComfyUI's VRAM and host RAM pins before handing off to the isolated `BYOMocapSpanSR` subprocess (`~14 s`, `< 200 MB` RAM).
3. **Zero-Hallucination 1080p Super-Resolution (`2xNomosUni SPAN`, Domain 1 / Step 3)**
   - Diffusion upscalers hallucinate distorted fingers when hands occupy `< 40px`.
   - `2xNomosUni_span_multijpg_ldl.safetensors` (CC BY 4.0) runs via `BYOMocapSpanSR` (ComfyUI streaming FP16 subprocess node, `~14 s/clip` on L4, `< 200 MB` RAM), `workflows/comfyui/span_1080p_upscale.json`, or standalone CLI (`scripts/colab/run_span_sr_1080p.py`, `~30 s/clip` on T4), restoring razor-sharp finger edges with zero hallucination.
4. **Full-Body 3D Recovery (Pluggable Domain 2: `gem_soma` Commercial-Clean or `FlowHMR base_static` Research Default)**
   - **Commercial-Clean SMPL-Free (`--backend gem_soma --commercial-only`)**: Single-pass 77-joint NVIDIA `GEM-X` + `SOMA-X 0.3.3` whole-body recovery (`--camera-mode static --postprocess`) emitting `CanonicalMotion v3` + lossless `*_gem_soma_raw.npz` sidecar with zero SMPL/MANO/AGPL dependencies (see [EXTRACTION_BACKENDS.md](EXTRACTION_BACKENDS.md) §4).
   - **Research Default (`--backend flowhmr_wilor`, `--static_camera` vs `pi4`)**: On a fixed 35° studio rig, trajectory delta between `--static_camera` and `--camera pi4` is `< 0.2 cm`. `--static_camera` skips Pi4 SLAM, saving VRAM and fitting cleanly on 16 GB GPUs (`--sam_chunk_size 16`) and 24 GB GPUs (`--sam_chunk_size 32`).
   - **`flowhmr_base` vs `flowhmr_latest` vs `GVHMR`**:
     - `flowhmr_base` preserves full dynamic range (airborne scissor-tuck leaps, deep bow-stance lunges) while reducing raw floor drift by **-80%** (`9.72 cm -> 1.91 cm` on thrust; `4.39 cm -> 0.13 cm` on leap slam).
     - `flowhmr_latest` applies PHC+ RL physics smoothing (`-26%` lower jitter) but slightly damps extreme acrobatic poses. Use `--also-latest` (`+1.3 s`, reusing FlowHMR's cached detection & SAM features) on smooth flat-ground moves (blocks, idles, transitions) and pick the better clip.
5. **Wrist-Guided Hand Extraction & World Fusion (`WiLoR-mini 1280 + 3D Wrist ROI` → `fuse_body_hands.py`, Domain 2 / Steps 5–6)**
   - FlowHMR's native SMPL-H hands fail on heavily occluded hands (palm-Y correlation `-0.30..+0.04`).
   - **Sequential Dependency**: `extract_wilor_hands.py` requires Step 4's body `.npz` (`--gvhmr-npz`) for 3D wrist positions (`joints_3d[t, 20/21]`) used in camera PnP and Pass-2 native-resolution wrist ROI cropping.
   - **Detector sweet spot**: Default YOLO `imgsz=640` downscales 1080p back to 360p; `imgsz=1920` triggers shoe/foot false positives. Capping adaptive `det_imgsz <= 1280` + two-pass **3D wrist-projected native-resolution ROI** raises hard-frame hand detection from `52.1% -> 100%` (thrust R) and `11.8% -> 78.5%` (leap slam).
   - **Coordinate Alignment**: `fuse_body_hands.py` (pure NumPy, zero Blender dependency) unwraps axis-angles, resamples FlowHMR frames to match the WiLoR clip length `T`, and solves the exact world Y-yaw offset via circular mean `atan2(mean(sin), mean(cos))` (immune to `±180°` wrap flips) to rotate WiLoR palm/thumb/hand vectors into FlowHMR world coordinates, producing the standardized `motion_fullbody_v2.npz` contract.
6. **Two-Pass Coupled Weapon-Hand IK + Automated Biomechanical QA (Gate-4) (`docs/RETARGET_AND_IK.md`, Domain 3 / Step 7)**
   - Breaks monocular weapon lever-arm amplification (`~2.1m weapon / 0.3m hand spacing`) by stabilizing the weapon rail on the action's gameplay plane while solving closed-loop 2-bone arm IK + 2-bone leg grounding IK + automated `G1/G2/G3` validation and animation-only (`--anims-out`) or decoupled (`--export-glb-dir`) `glTF 2.0` export in headless Blender.

## 3. Unified Motion Contracts (`CanonicalMotion v3` & Legacy `motion_fullbody_v2.npz`)

Domain 3 (`scripts/local/retarget_coupled_ik.py`) consumes motions strictly through `scripts/local/motion_contract.py` (`load_canonical_motion()`), which supports:

1. **`CanonicalMotion v3` (`schema_version = "3.0"`, Recommended — Skeleton-Agnostic)**: Emitted by commercial-clean `gem_soma` (`run_gem_soma_extract.py`) and custom `--plugin` extractors. Stores 20 canonical Y-up world joint rotations `joint_rot_world (T, 20, 3, 3)` and positions `joint_pos_world (T, 20, 3)`, `root_transl (T, 3)`, provenance metadata (`backend`, `source_skeleton`, `license_tier`, `native_sidecar_path`), and optional world-space hand vectors (`palm_normal_world`, `thumb_axis_world`, `hand_fwd_world`, `hand_conf`, `finger_curl`). See [EXTRACTION_BACKENDS.md](EXTRACTION_BACKENDS.md) §2 for full schema and §4 for the live Colab L4 `flowhmr_wilor` vs. `gem_soma` A/B benchmark.
2. **Legacy `motion_fullbody_v2.npz` (Backward-Compatible)**: Emitted by `scripts/local/fuse_body_hands.py` and lifted transparently to `CanonicalMotion` in-memory via exact SMPL-22 FK:

| Key | Shape | Coordinate System & Meaning |
|---|---|---|
| `global_orient` | `(T, 3)` | SMPL root axis-angle (Y-up, `+Y` up, `+Z` forward, `+X` left) |
| `body_pose` | `(T, 21, 3)` | SMPL 21 body joint local axis-angles |
| `transl` | `(T, 3)` | Root translation in meters (Y-up) |
| `betas` | `(T, 10)` | SMPL shape parameters |
| `joints_3d` | `(T, 24, 3)` | World 3D joint positions via exact SMPL-H FK |
| `fps` | `(1,)` | Clip framerate propagated from the fused inputs |
| `palm_normal_world` | `(T, 2, 3)` | WiLoR `[L, R]` unit palm normals rotated into FlowHMR world |
| `thumb_axis_world` | `(T, 2, 3)` | WiLoR `[L, R]` unit thumb axes rotated into FlowHMR world |
| `hand_fwd_world` | `(T, 2, 3)` | WiLoR `[L, R]` unit wrist-to-MCP vectors rotated into FlowHMR world |
| `hand_conf` | `(T, 2)` | Per-frame `[L, R]` detection confidence `[0..1]` |
| `finger_curl` | `(T, 2, 5)` | Optional per-finger curl observations `[0..1]` |
