# BYOMocap — Build Your Own Mocap

<p align="center">
  <strong>AI Mocap Pipeline: From Generative Video to Game-Ready 3D Motion</strong>
</p>

<p align="center">
  <img src="assets/byomocap-hero.svg" alt="BYOMocap — Build Your Own Mocap: AI Mocap Pipeline from Generative Video to Game-Ready 3D Motion" width="100%" />
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/aigengame/BYOMocap)](https://github.com/aigengame/BYOMocap/releases)
[![CI](https://github.com/aigengame/BYOMocap/actions/workflows/ci.yml/badge.svg)](https://github.com/aigengame/BYOMocap/actions/workflows/ci.yml)
[![ComfyUI Full E2E Nodes](https://img.shields.io/badge/ComfyUI-Full%20E2E%20Nodes-7C3AED.svg)](workflows/comfyui/README.md)
[![Blender 5.2 LTS](https://img.shields.io/badge/Blender-5.2%20LTS-orange.svg)](https://www.blender.org/)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue.svg)](https://www.python.org/)
[![Colab T4 / L4 Ready](https://img.shields.io/badge/Colab-T4%20%2F%20L4%20Ready-yellow.svg)](docs/MODEL_DOWNLOADS.md)

**English** | [简体中文](README_zh-CN.md)

---

> **No mocap suit. No studio. No human actor — build *Your Own Mocap* with Jet, our vision-engineered virtual actor.**

Stop buying canned animation packs or renting studios: direct **Jet** using **your own** choice of AI video model (`MiniMax-H3`, `Wan`, etc.) and compute (`Local CUDA` or `Colab`), then retarget clean 3D motion straight onto **your own** game character (`glTF 2.0`)—foot-grounded, `< 4 mm` weapon-locked, and 60fps game-ready. And when you need standard locomotion or routine combat clips, the built-in generic FBX/Mixamo retargeter (`scripts/local/retarget_fbx.py`) closes the **dual-source motion loop**: **AI video for signature custom skills + Mixamo / commercial optical-mocap FBX for base locomotion and routine actions**, sharing the exact same `rig_profile.json`, Coupled IK solvers, and `--anims-out` glTF 2.0 export contract.

Built on two orthogonal axes — **Dual-Mode Orchestration** and **Pluggable 3D HMR (Human Motion Recovery)**:
- **Dual-Mode Orchestration**: Run **Steps 2–7 end-to-end inside ComfyUI** via built-in subprocess-isolated Custom Nodes, **or** invoke each stage independently as a **Standalone Modular CLI** over the exact same scripts and `.mp4` / `.npz` / `.glb` contracts (reference open-source 33B `MiniMax-H3` + `FlowHMR + WiLoR` graph live-verified on Colab L4: single-stage I2V in `13m55s`, two-stage FLF2V + splice in `26m01s`).
- **Pluggable 3D HMR**: Swap 3D motion recovery backends by license or accuracy needs — built-in **commercial-friendly (conditional on upstream licenses)** **`GEM-SOMA`** (`NVIDIA GEM-X + SOMA-X` single-pass whole-body + hands; verified in `~2.3 min/clip` on 23 GB Colab L4) or **research-default** **`FlowHMR + WiLoR`** (`SPAN SR + FlowHMR + WiLoR` in `~2 min on L4 / ~3.5 min on T4`, `16 GB+` GPU), plus custom backends via `--plugin`, paired with headless `Blender 5.2` Coupled IK on macOS / Linux / Windows.

## Showcase: `Jet` → Keyframe-Anchored Video → Game-Ready 3D

### 1. `Jet` — BYOMocap's Vision-Engineered Virtual Mocap Actor (`v2` Spec)
*A **software-defined mocap suit** engineered for generative video and monocular 3D vision models—not for final rendering.* Rather than feeding armored or loose-clothed characters directly into AI video generators (which degrades 3D depth, hand visibility, and prop rigidity), **BYOMocap** uses **Jet** as a standardized virtual performer decoupled from your final game character:

| `Jet` · 35° Studio Master Anchor | `Jet` · 3-View Turnaround Reference |
| :---: | :---: |
| ![Jet 35deg Master Anchor](showcase/actor_ref/proxy_actor_v2_35deg_master.png) | ![Jet 3-View Turnaround](showcase/actor_ref/proxy_actor_v2_turnaround_3view.png) |

| Visual Engineering Feature | Downstream CV / Retargeting Impact |
|---|---|
| **35° Fixed Oblique Rig + Diagonal Floor Grid** | Locks static camera geometry & ground plane → **-80% to -97%** `FlowHMR (--static_camera)` floor drift |
| **Jet-Black Compression Suit + 10 Cyan Joint Bands + Silver Pelvis Belt** | Eliminates loose cloth occlusion & anchors shoulder/elbow/wrist/knee/ankle & pelvis yaw |
| **Bare Hands (Zero Gloves or Sleeve Overlap)** | Paired with 1080p SPAN + 3D Wrist ROI → up to **100%** `WiLoR-mini` recall & clean palm polarity |
| **Rigid Orange-Tipped Prop** | Suppresses weapon bending/melting in AI video → enables **`< 4 mm`** two-handed Coupled IK lock |

See [docs/JET_SPEC.md](docs/JET_SPEC.md) for **Jet**'s full visual tracking specification and prompt guidelines.

### 2. Directing `Jet` — Keyframe-Anchored Slow-Motion Video Generation
High-precision downstream 3D extraction depends on clean source video. First, generate **keyframe anchors** of **Jet** via ImageGen on the exact same locked 35° diagonal floor grid. Next, direct a video generator (e.g. open-source 33B **MiniMax-H3**) under locked-camera prompt and timing constraints (**`720p+`, native `24 fps`, `0.5×` slow motion**) before deterministic `1080p` SPAN super-resolution. Grounded strikes run as **Single-Stage I2V**, while extreme multi-beat airborne actions split into **Multi-Stage FLF2V** and splice frame-accurately (`drop_seam_frames=1` on Segment 2):

- **Pattern A — Single-Stage I2V (`Staff Thrust`)**: 1 ImageGen start anchor + structured timeline prompt (`[0–0.5s]` coil → `[0.5–1.5s]` bow-stance lunge → `[1.5–2.2s]` peak hold → `[2.2–3.0s]` recoil) produces natural continuous physics without over-constraining recovery.

| ImageGen Start Anchor (`I2V` Input) | Generated `0.5×` Slow-Mo Key Beats (`720p @ 24 fps → 1080p SPAN`) |
| :---: | :---: |
| ![Thrust Start Anchor](showcase/keyframes/thrust_start_anchor.png) | ![Thrust I2V Key Beats](showcase/keyframes/thrust_i2v_key_beats.png) |

- **Pattern B — Two-Stage FLF2V + Frame-Accurate Splice (`Leap Slam`)**: 3 studio-consistent ImageGen keyframes anchor two independent slow-motion segments (**Stage 1**: `Key-A → Key-B`, **Stage 2**: `Key-B → Key-C`), sharing `Key-B` as the exact boundary frame for zero-jump splicing.

| `Key-A` · Grounded Launch (S1 Start) | `Key-B` · Airborne Apex (S1 End / S2 Start) | `Key-C` · Grounded Impact (S2 End) |
| :---: | :---: | :---: |
| ![Leap Slam Key-A Launch](showcase/keyframes/leap_slam_key_a_launch.png) | ![Leap Slam Key-B Apex](showcase/keyframes/leap_slam_key_b_apex.png) | ![Leap Slam Key-C Impact](showcase/keyframes/leap_slam_key_c_impact.png) |

<details>
<summary><strong>Inspect 16-Frame Seamless Splice Strip (93f Reference Showcase Clip: S1 → f55 S2 SEAM → S2)</strong></summary>

![Leap Slam 16-Frame Spliced Strip](showcase/keyframes/leap_slam_spliced_16f_strip.png)

</details>

See [docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md) for canonical prompt contracts, negative prompts, and two-stage FLF2V splicing recipes.

### 3. In Action — Dual-Source 3D Motion Extraction & Retargeting
**BYOMocap** unifies two complementary motion sources onto the exact same target character rig, `rig_profile.json`, Coupled IK solvers, and `--anims-out` glTF 2.0 export contract:

- **Source A — AI Video via `Jet` (Signature Custom Skills)**: Because **Jet** and keyframe-anchored `0.5×` slow-motion capture eliminate clothing occlusion, camera drift, and prop warping at the source, downstream **pluggable 3D HMR backends** (`GEM-SOMA` commercial-friendly or `FlowHMR + WiLoR` research default) + Coupled IK recover clean 3D motion and retarget it onto **any** target game character.
- **Source B — Mixamo / Optical-Mocap FBX (Base Locomotion & Acrobatic Rolls)**: For standard locomotion and routine actions, `scripts/local/retarget_fbx.py` retargets external Mixamo / optical-mocap FBX clips onto the **same** character rig with weapon-carry lock, ground foot-clamping, seamless loop preservation, and automated Gate-4 QA.

#### 3.1 Staff Thrust (Source A · `Jet` AI Video — Low Bow-Stance Lunge)
![Thrust Side-by-Side Hero](showcase/videos/hero_thrust.gif)

- Videos: [1080p Input AI Video](showcase/videos/input_thrust_1080p.mp4) · [60fps Blender Render](showcase/videos/blender_thrust_flowhmr.mp4) · [Side-by-Side MP4](showcase/videos/sidebyside_thrust.mp4)
- Keyframe A/B Sheets: [FlowHMR vs. GVHMR (2×6 frames)](showcase/charts/ab_keyframes_thrust.png) · [GEM-SOMA vs. FlowHMR (2×5 frames)](showcase/charts/ab_keyframes_thrust_gem_vs_flowhmr.png)
- Sample Data: [`thrust_flowhmr_wilor_fullbody.npz`](showcase/data/thrust_flowhmr_wilor_fullbody.npz) · [`thrust_gem_soma_canonical_v3.npz`](showcase/data/thrust_gem_soma_canonical_v3.npz)

#### 3.2 Leap Slam (Source A · `Jet` AI Video — Airborne Scissor-Tuck Overhead Cleave)
![Leap Slam Side-by-Side Hero](showcase/videos/hero_leap_slam.gif)

- Videos: [1080p Input AI Video](showcase/videos/input_leap_slam_1080p.mp4) · [60fps Blender Render](showcase/videos/blender_leap_slam_flowhmr.mp4) · [Side-by-Side MP4](showcase/videos/sidebyside_leap_slam.mp4)
- Keyframe A/B Sheets: [FlowHMR vs. GVHMR (2×6 frames)](showcase/charts/ab_keyframes_leap_slam.png) · [GEM-SOMA vs. FlowHMR (2×5 frames)](showcase/charts/ab_keyframes_leap_slam_gem_vs_flowhmr.png)
- Sample Data: [`leap_slam_flowhmr_wilor_fullbody.npz`](showcase/data/leap_slam_flowhmr_wilor_fullbody.npz) · [`leap_slam_gem_soma_canonical_v3.npz`](showcase/data/leap_slam_gem_soma_canonical_v3.npz)

#### 3.3 Mixamo Optical-Mocap Locomotion (Source B · FBX — `Walking` · `Running` · `Dodging`)
![Mixamo Optical-Mocap Locomotion Hero](showcase/videos/hero_mixamo_locomotion.gif)

- Videos: [3-Panel Triptych MP4 (30fps)](showcase/videos/triptych_mixamo_locomotion.mp4) · [Walking (60fps)](showcase/videos/blender_mixamo_walking.mp4) · [Running (60fps)](showcase/videos/blender_mixamo_running.mp4) · [Dodging (60fps)](showcase/videos/blender_mixamo_dodging.mp4)
- Config & Profile: [`configs/examples/fbx_locomotion_showcase.json`](configs/examples/fbx_locomotion_showcase.json) · [`configs/source_profiles/mixamo_humanoid.json`](configs/source_profiles/mixamo_humanoid.json)

| Clip (Mixamo In-Place FBX → 60fps Retarget) | Frames / Loop Seam | Mode | Min Sole Z | Weapon Lock (R) | Max Wrist Bend (R / L) | Min Chest Clearance | Gate-4 QA |
|---|---:|---|---:|---:|---:|---:|---|
| **`walking`** | `75f` · `0.00 cm` seam | `weapon-carry` (`0°` yaw / `+16°` pitch IK) + `ground` | `0.2 cm` | **`0.09 cm`** | `30.2° / 25.9°` | `25.0 cm` | **PASS** (`weapon_carry`) |
| **`running`** | `43f` · `0.00 cm` seam | `weapon-carry` (`0°` yaw / `+22°` pitch IK) + `ground` | `0.2 cm` | **`0.47 cm`** | `32.3° / 20.1°` | `24.6 cm` | **PASS** (`weapon_carry`) |
| **`dodging`** (stand-to-roll) | `143f` · one-shot | `weapon-carry` (`hand-follow`) + `ground` | `0.2 cm` | **`0.00 cm`** | `30.0° / 55.3°`* | `32.0 cm` | **PASS** (`max_wb_deg: 60.0`*) |

> \* `walking` and `running` use `retarget_fbx.py`'s universal 3-DOF IK-guided weapon carry (`carry_yaw_deg`, `carry_pitch_deg`, optional `carry_roll_deg` for oriented blades/axes, and `carry_min_lateral_m`) relative to smoothed pelvis heading to keep long weapons steady (`0.0°` horizontal yaw span) without forearm-across-chest crossing; `dodging` keeps default `hand-follow` so the staff tracks the acrobatic roll while its inline `gate4_contract` override (`{"preset": "weapon_carry", "max_wb_deg": 60.0}`) accommodates unarmed left-hand floor-planting dorsiflexion (`55.3°`, armed right wrist `30.0° ≤ 35.0°` default `weapon_carry` bound).
>
> **License Note**: Zero raw Mixamo `.fbx` files are distributed in this repository. Download your own clips from [Mixamo](https://www.mixamo.com/) and point `configs/examples/fbx_locomotion_showcase.json` to your local `.fbx` paths.

<details>
<summary><strong>Reproduce Source B Batch Retarget + Gate-4 QA via <code>scripts/local/retarget_fbx.py</code></strong></summary>

```bash
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --config configs/examples/fbx_locomotion_showcase.json \
  --run-gate4 --strict-gate4 \
  --eval-dir ./mixamo_eval \
  --anims-out ./exported_glbs/anim_hero_locomotion.glb
```

</details>

---

## BYOMocap Pipeline

<p>
  <img src="assets/byomocap-pipeline.svg" alt="BYOMocap Dual-Mode Pipeline — Full ComfyUI E2E Custom Nodes (Steps 2–7) or Standalone Modular CLI across Synthetic Video Capture, Pluggable 3D HMR (GEM-SOMA or FlowHMR + WiLoR), and Retarget/Export" width="100%" />
</p>

- **Dual-Mode Orchestration (Full ComfyUI E2E Pipeline + Standalone Modular CLI)**:
  - **Mode A — Full ComfyUI E2E Pipeline (Steps 2–7)**: `git clone` this repo directly into `ComfyUI/custom_nodes/BYOMocap` to unlock 8 built-in subprocess-isolated Custom Nodes (`BYOMocapSaveVideo`, `BYOMocapSpliceVideos`, `BYOMocapSpanSR`, `BYOMocapExtract3D`, `BYOMocapFlowHMR`, `BYOMocapWiLoRHands`, `BYOMocapFuseBodyHands`, `BYOMocapBlenderCoupledIK`). Pattern A single-stage I2V (`13m55s` graph) and Pattern B two-stage FLF2V + seam-deduplicated splice (`26m01s` graph) are live-verified on Colab L4 (`--fast-disk --cache-none`); `workflows/comfyui/byomocap_gem_soma_extract.json` provides a schema- and CLI-verified commercial-friendly graph over the L4-verified `run_gem_soma_extract.py` + Blender Coupled IK pipeline — zero external ComfyUI extensions required ([`workflows/comfyui/`](workflows/comfyui/README.md)).
  - **Mode B — Standalone Modular CLI (Single Source of Truth)**: Every Custom Node is a thin wrapper over the decoupled atomic CLI scripts (`scripts/colab/*.py`, `scripts/local/*.py`) communicating via `.mp4` / `.npz` / `.glb` contracts, so you can invoke, script, or re-run any individual step without ComfyUI.
- **Pluggable 3D HMR Backends (Commercial-Friendly vs. Research Default)**: Domain 2 dispatches through `scripts/local/run_extract.py` (`ExtractionBackendRegistry` + native `CanonicalMotion v3` contract, extensible via `--plugin`):
  - **Commercial-Friendly (`--backend gem_soma --commercial-only`)** uses NVIDIA GEM-X and SOMA-X 0.3.3 for 77-joint whole-body extraction without SMPL-H, MANO or AGPL dependencies. Commercial use is conditional on NVIDIA Open Model License, Apache-2.0 and Meta SAM/DINOv3 terms. See the [license audit and benchmark](docs/EXTRACTION_BACKENDS.md) for the ankle-speed proxy, hand geometry checks and Gate-4 results on the two Jet clips.
  - **Research Default (`--backend flowhmr_wilor`)**: `flowhmr_base` + `--static_camera` + `WiLoR-mini` (`1.33 cm` end-to-end drift / `1.91 cm` ankle-Y span on Thrust; `0.13 cm` drift on Leap Slam; best untuned airborne stability & wrist biomechanics; upstream uses non-commercial SMPL-H / MANO / WiLoR / Ultralytics AGPL).
- **Smooth flat-ground moves (`--also-latest`)**: For blocks, idles, or grounded transitions, append `--also-latest` to `scripts/colab/run_flowhmr_extract.py` (reusing FlowHMR's cached detection & SAM features in only `~+1.3 s` for `~26%` less full-body jitter) and choose the better fit per move.
- **Dual-Source Motion Loop (AI Video Custom Skills + Mixamo / Commercial Optical-Mocap FBX)**: Use Steps 2–7 (`retarget_coupled_ik.py`) to synthesize signature custom skills from AI video, and use `scripts/local/retarget_fbx.py` + declarative `SourceProfile` configs (`configs/source_profiles/mixamo_humanoid.json`) to batch-retarget Mixamo or commercial optical-mocap FBX clips for base locomotion and routine combat—with 30-bone finger retargeting, `CTRL-root → DEF-root` Root Motion extraction, stance-foot XY plant lock, unarmed 2-bone arm IK, single-hand weapon carry, and two-handed Coupled IK. Both paths share a unified `ActionRecipe` schema, `StrategyRegistry` (extensible via `--plugin`), `RigProfile`, and `--anims-out` export contract with zero Auto-Rig Pro runtime dependency.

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

### Commercial-Friendly vs. Research Default (`gem_soma` vs. `flowhmr_wilor`, Live Colab L4)

This historical Colab L4 comparison used 20-joint extraction and the BYORig64 character for Gate-4. The [current 22-joint fixtures and historical scorecards](docs/EXTRACTION_BACKENDS.md#4-empirical-ab-benchmark-flowhmr_wilor-vs-gem_soma-on-jet-1080p-clips) have different reproduction requirements.

Drift (`floor_drift_cm`) measures the absolute difference between the start and end medians of the lower ankle’s height. The earlier 1.91 cm figure measures the full height range (`floor_span_cm`). The ankle-speed proxy takes the slower ankle’s horizontal speed for each frame interval and reports the 95th percentile across intervals, without classifying foot contact. Hand validity counts frames with valid hand geometry for GEM-SOMA and detection confidence `hand_conf > 0.5` for WiLoR.

| Backend | License Tier | Thrust Drift / Ankle P95 / Accel | Thrust Lock R/L | Leap Slam Drift / Ankle P95 | Leap Slam Hand Valid L/R | Untuned Gate-4 & Trade-offs |
|---|---|---|---|---|---|---|
| **`gem_soma`** (`somaskel77`) | **`commercial_clean`** *(conditional on NVIDIA Open Model + Meta SAM/DINOv3 terms)* | `1.65 cm` / **`10.44 cm/s (-16.8%)`** / `9.22 m/s²` | **`0.00 / 0.26 cm`** | `7.64 cm` / **`26.33 cm/s (-30.7%)`** | **`100.0% / 100.0%`** | Commercial game shipping (`--backend gem_soma --commercial-only`; untuned clips fail Gate-4 G2 on Thrust `min_chest=7.2 cm` & Leap `wb_R=85.3°` / `min_sole=-3.8 cm` and benefit from per-clip tuning) |
| **`flowhmr_wilor`** (`smplh`) | `research_noncommercial` | **`1.33 cm`** / `12.55 cm/s` / **`4.61 m/s²`** | `0.00 / 0.33 cm` | **`0.13 cm`** / `37.98 cm/s` | `58.1% / 65.6%` | Research default: pure-3D Leap Slam Gate-4 **PASS**; Thrust misses wrist bound by `4°` |

> **Empirically Validated Pipeline Optimizations ([Issue #36](https://github.com/aigengame/BYOMocap/issues/36) & [Issue #42](https://github.com/aigengame/BYOMocap/issues/42), [§5](docs/EXTRACTION_BACKENDS.md#5-issue-36-live-22-e2e-optimization-benchmark--promoted-defaults) & [§6](docs/EXTRACTION_BACKENDS.md#6-issue-42--22-bone-topology-testrig54--byorig64-superset-parity--clavicle_mode-22-e2e-benchmark))**:
> - **Speed-Adaptive Zero-Phase Denoise (`denoise_mode: "adaptive"`)**: Promoted as the default denoise mode (`DEFAULT_DENOISE_MODE = "adaptive"` and `configs/examples/thrust_leap_slam*.json`)—cuts low-speed hips jitter by **`23–71%`** across 24 fps `flowhmr_wilor` and 30 fps `gem_soma` while raising peak right-wrist velocity retention by **`+7.1 to +13.7 pp`** (`"fixed"` remains available on opt-in).
> - **Native Foot-Contact Grounding (`use_foot_contact_grounding: true`)**: Promoted in the airborne `gem_soma` Leap Slam example recipe—real Colab L4 `GEM-X` `foot_contact_prob` paired with Domain 3's C1 floor-proximity gate (`[0.05 m, 0.11 m]`) brings pure-3D `min_sole_cm` from `-4.9 cm` (FAIL) to **`+0.2 cm`** (Gate-4 PASS on the pre-#42 procedural test rig) while preserving the **`+22.0 cm`** mid-air apex, whereas grounded lunges (`Thrust`) retain `plant_both_feet: true` (`+0.2 cm`).
> - **Standalone 2D Weapon Prior, `SourceCam` Overlay QA & Declarative `anchor_mode`**: `extract_weapon_prior.py` restores `gem_soma` overhead cleave elevation (`39.5° → 87.2°`); bundled `showcase/data/*_gem_soma_canonical_v3.npz` carry live Colab L4 `cam_*` metadata for out-of-the-box matched-camera `SourceCam` overlay QA when `--source-video` is supplied; and `ActionRecipe["anchor_mode"]` (`wrist_r` / `wrist_midpoint` / `chest_arc` / `chest_guard`, for `weapon-2hand`) allows data-driven per-rig anchor selection (e.g. on the `adaptive`-denoised 64-bone showcase rig, `"wrist_midpoint"` lifts `gem_soma` Thrust chest clearance from `7.1 cm` to **`23.4 cm`** and cuts left-wrist bend `58.2° → 25.2°` with zero backend branching).
> - **22-Bone `CanonicalMotion v3`, `TestRig54 ⊆ BYORig64` Superset Parity & Declarative `clavicle_mode` ([§6 benchmark](docs/EXTRACTION_BACKENDS.md#6-issue-42--22-bone-topology-testrig54--byorig64-superset-parity--clavicle_mode-22-e2e-benchmark))**: Both `flowhmr_wilor` and live Colab L4 `gem_soma` emit a strict 22-joint humanoid topology (`+clavicle.L/R`, matching `BYORig` & FBX), and the bundled MIT procedural rig (`TestRig54`, upgraded in [Issue #63](https://github.com/aigengame/BYOMocap/issues/63) to 45° A-pose with ~8.5° posterior elbow micro-bend) is contract-aligned as a strict subset of production `BYORig64` (`DEF-weapon_root -> DEF-spine.001`, `MCH-grip.L/R` rail limits, `BYORig64` limb roll polarity, Pure-LBS). Declarative `ActionRecipe["clavicle_mode"]` (`rig_auto` | `ik_elevate` | `source_2dof`, shared across `retarget_coupled_ik.py` & `retarget_fbx.py` with automatic `RigProfile["clavicle_auto_bones"]` counter-compensation) selects the optimal shoulder control law per rig/clip with zero backend branching—for example, in the Issue #42 §6 benchmark, twist-free `"source_2dof"` flips aligned `TestRig54` `flowhmr_wilor` Thrust to Gate-4 **PASS** (`22.1°/26.5°`), cuts `BYORig64` `flowhmr_wilor` Thrust grip slip (`0.33 → 0.00 cm`) & right wrist (`37.2° → 31.9°`), and cuts `BYORig64` pure-3D `gem_soma` Leap Slam left wrist (`20.9° → 8.8°`), while `"ik_elevate"` holds overhead `BYORig64` `flowhmr_wilor` Leap Slam lock at `1.06 cm` vs `12.90 cm`.

---

## Why BYOMocap?

BYOMocap builds on the open-source 3D vision ecosystem to deliver an end-to-end **virtual-actor, studio-free game-production workflow** tailored for indie developers and technical artists—**Your Own Mocap** built from three decoupled pillars (**Your Own Virtual Performer `Jet`** × **Your Own Generative Model & Compute** × **Your Own Character Rig**):

| Dimension | Traditional Real-Actor Capture | Conventional Video-to-FK Workflows | **BYOMocap Approach** |
|---|---|---|---|
| **Source Footage & Orchestration** | Requires human performers, cameras, and studio space | Assumes pre-recorded real-world video | **Dual-Mode ComfyUI E2E & Modular CLI**: **Jet** (virtual mocap actor v2) + pluggable `0.5×` slow-mo AI video (default open-source 33B `MiniMax-H3`, swappable for `Wan / etc.`) + streaming 1080p SPAN SR |
| **3D HMR (Motion Recovery)** | Optical / IMU hardware or multi-view calibration | Standard monocular estimators (can drift vertically on leaps/lunges) | **Pluggable 3D HMR**: declared `commercial_clean` **`GEM-SOMA`** (`SOMA-77` whole-body; on tested clips: `-17% to -31%` per-interval slower-ankle P95 speed proxy vs. `FlowHMR`, `100%` geometry-valid hands) or research-default **`FlowHMR (base_static)`** (`-80%` floor drift vs. `GVHMR`, optional `--also-latest` `~+1.3 s` / `~26%` less jitter) |
| **Hand Fidelity** | Dedicated mocap gloves | Often omitted or degraded under arm/prop occlusion | **Dual-path hand recovery**: native `SOMA-77` whole-body hands (`GEM-SOMA`, `100%` binary geometry validity on tested clips, zero MANO) or **`WiLoR-mini (<=1280 + 3D Wrist ROI)`** (`hand_conf > 0.5` detection validity, fused via circular-mean world-yaw alignment with `FlowHMR`) |
| **Retargeting & QA** | Manual frame-by-frame DCC mocap cleanup | Direct FK bone copy (prone to foot skating / prop detachment) | **Two-Pass Coupled Weapon-Hand IK** (analytical 2-bone arm/leg + weapon rail) + automated **biomechanical & action-contract QA (Gate-4)** |
| **Runtime & Cost** | Specialized studio hardware | Often tied to a fixed local GPU or single-OS app | **Compute-agnostic & low-cost**: `16 GB+` CUDA / Colab GPU (`SPAN + FlowHMR + WiLoR` `~2 min L4 / ~3.5 min T4`; `GEM-SOMA` `~2.3 min` on 23 GB L4) + cross-platform headless Blender → decoupled glTF 2.0 |

---

## Quick Start

> **Important — No Model Weights or Character Assets Included**: This repository contains **zero** model weights, body-model `.npz` files, or proprietary character `.blend` meshes. Follow [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) to configure your environments and obtain upstream assets for your chosen 3D HMR backend: **`gem_soma` (commercial-friendly)** downloads public `nvidia/GEM-X` checkpoints (incl. bundled DINOv3 backbone & `ViTPose`), `nvidia/SOMA-X@v0.3.3` assets, and OpenMMLab `YOLOX-X HumanArt ONNX` — **zero SMPL-H / MANO / AGPL / gated HF token** (commercial use conditional on NVIDIA Open Model, Apache-2.0, and Meta SAM / DINOv3 terms); **`flowhmr_wilor` (research default)** uses `AMASS SMPL-H / MANO`, gated Meta `SAM 3D Body`, `FlowHMR`, `YOLO26m`, and `WiLoR-mini` (plus `ComfyUI`, `2xNomosUni SPAN`, and open-source `Comfy-Org/MiniMax-H3` or your chosen video generator).

### Mode A — Full ComfyUI E2E Pipeline (One-Shot Graph, Steps 2–7)

Run the entire pipeline from Proxy Actor image → decoupled `.glb` inside a single ComfyUI graph:

```bash
# 1. Install BYOMocap directly as a ComfyUI Custom Node pack (zero extra extensions needed)
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/aigengame/BYOMocap.git

# 2. Copy Jet's canonical reference anchor into ComfyUI/input/
cp BYOMocap/showcase/actor_ref/proxy_actor_v2_35deg_master.png /path/to/ComfyUI/input/

# 3. Launch ComfyUI using ComfyUI's own Python venv (on 24 GB VRAM / 52 GB RAM GPUs like Colab L4, pass --fast-disk --cache-none)
cd /path/to/ComfyUI && /path/to/comfyui-venv/bin/python main.py --listen 127.0.0.1 --port 8188 --fast-disk --cache-none
```

- **Pattern A — Single-Stage I2V (Steps 2–7, e.g. Staff Thrust)**: Submit [`workflows/comfyui/byomocap_full_e2e_minimax_h3_api.json`](workflows/comfyui/byomocap_full_e2e_minimax_h3_api.json) (live-verified in `13m55s` on Colab L4; defaults to `blend_in="AUTO_TEST_RIG"`—a minimal MIT procedural smoke-test rig; when swapping in your calibrated production character `.blend`, also select its matching `rig_profile` for full `G2` biomechanics validation).
- **Pattern B — Two-Stage FLF2V + Seamless Splice (Steps 2–7, e.g. Leap Slam)**: Copy `showcase/keyframes/leap_slam_key_{a_launch,b_apex,c_impact}.png` into `ComfyUI/input/` and submit [`workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json`](workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json) (live-verified in `26m01s` ComfyUI graph on Colab L4: `MiniMax-H3` `length=57/41` decoded `73f + 56f − 1f/seam = 128f` via `BYOMocapSpliceVideos`, `1.03 cm` floor drift, `G3_weapon_lock PASS` `0.00/0.00 cm` on `blend_in="AUTO_TEST_RIG"`—when swapping in a calibrated production `.blend`, also select its matching `rig_profile` for full `G2` biomechanics; `thrust_leap_slam.json` pairs Leap Slam with the `vertical_cleave` `Gate4Contract`).
- **Steps 3–7 Only (Bring Any Video / Generator)**: Submit [`workflows/comfyui/byomocap_steps3_to_7_api.json`](workflows/comfyui/byomocap_steps3_to_7_api.json) (`flowhmr_wilor`) or [`workflows/comfyui/byomocap_gem_soma_extract.json`](workflows/comfyui/byomocap_gem_soma_extract.json) (`gem_soma`, `--commercial-only`) pointing to any `720p+` slow-motion clip.
- **Automated Colab L4 E2E Runner**: Use `scripts/colab/run_comfyui_e2e_verify.py` (`--mode single_i2v` or `--mode flf2v_2stage`; see `--help`) for unattended Colab setup, ComfyUI execution, Gate-4 scorecard output, and tarball bundling. See [`workflows/comfyui/README.md`](workflows/comfyui/README.md) for all 8 node schemas and per-node `python_exe` / `blender_exe` isolation options.

---

### Mode B — Standalone Modular CLI (Step-by-Step, Steps 1–7)

Every ComfyUI Custom Node delegates to the standalone scripts below — run any stage independently with `uv` (identical on Local GPU and Colab; the only difference on Colab is mounting Google Drive for optional model caching):

#### Step 1 — Configure Runtime Environments & Prepare Models
1. **Video Generation (ComfyUI / MiniMax-H3)**: Install [ComfyUI](https://github.com/comfyanonymous/ComfyUI) in its own venv (`/path/to/comfyui-venv`), place `2xNomosUni_span_multijpg_ldl.safetensors` in `ComfyUI/models/upscale_models/`, and download open-source [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) (`INT8_CONVROT` for 24 GB VRAM) or any other `720p+` I2V / FLF2V model ([docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md)).
2. **Python Environment (`uv`) & Blender**: Install [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`), `ffmpeg`, and **Blender 5.2 LTS** (verified on `5.2.1 LTS`; Step 7 runs inside Blender's bundled Python `bpy`). Sync the locked Python environment:
```bash
git clone https://github.com/aigengame/BYOMocap.git && cd BYOMocap

# Core cross-platform CLI + tests (zero GPU / zero torch; CI verifies Python 3.12 on Linux & Windows while Ruff guards py310 syntax)
uv sync
# Optional local headless Blender 5.2+ dual-source integration smoke test (set BLENDER_BIN if Blender is not on PATH):
# BYOMOCAP_RUN_BLENDER_TESTS=1 uv run --no-sync pytest -v tests/test_blender_integration.py

# Option A — Commercial-friendly GEM-SOMA GPU stack (zero SMPL-H / MANO / WiLoR / Ultralytics AGPL;
# upstream NVlabs/GEM-X requires PyTorch 2.10+ within 2.x):
uv pip install --python .venv --torch-backend=auto "torch>=2.10,<3.0" "torchvision>=0.25,<1.0" "huggingface_hub>=1.31.0,<3.0"

# Option B — Research-default FlowHMR + WiLoR-mini GPU stack (pulls AGPL ultralytics & CC-BY-NC-ND wilor-mini):
# uv sync --extra gpu --no-install-package torch --no-install-package torchvision
# uv pip install --python .venv --torch-backend=auto "torch>=2.5" "torchvision>=0.20"
# uv pip install --python .venv --no-deps "wilor-mini @ git+https://github.com/warmshao/WiLoR-mini.git"
```
   Obtain the 3D HMR models for your chosen backend (`nvidia/GEM-X` + `SOMA-X@v0.3.3` + `YOLOX-X HumanArt ONNX` for commercial-friendly `gem_soma`, or `AMASS SMPL-H / MANO` + `SAM 3D Body` + `FlowHMR` + `YOLO26m` for research-default `flowhmr_wilor`). See [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) for local GPU and Colab Drive paths.
3. **If Running on Colab — Cache 3D HMR & SPAN SR Models to Google Drive (Optional, One-Time, Zero GPU Quota)**:
```bash
# Colab only (after mounting Google Drive; skip on a local GPU workstation):
# Default caches FlowHMR + SPAN SR; pass --backend gem_soma for commercial-friendly GEM-SOMA + SPAN SR only (zero HF_TOKEN / SMPL-H), or --backend all for both
uv run --no-sync python scripts/colab/cache_models_to_drive.py \
  --drive-root /content/drive/MyDrive/byomocap
```

#### Step 2 — Generate Slow-Motion Proxy Actor Video (`MiniMax-H3` CLI or Any Generator)
- **Fast Trial (Zero Video Generation Needed)**: After completing your chosen backend's Step 1 GPU setup (Option A for `gem_soma` or Option B for `flowhmr_wilor`), use the pre-upscaled sample [`showcase/videos/input_thrust_1080p.mp4`](showcase/videos/input_thrust_1080p.mp4) and jump straight to **Step 4**.
- **Pattern A — Single-Stage I2V (`MiniMax-H3` CLI)** (`1280×704 @ 24 fps`, `0.5×` slow-mo; pass `--comfy-python` if ComfyUI is not already listening on `:8188`):
```bash
uv run --no-sync python scripts/colab/run_minimax_h3_video.py \
  --comfy-python /path/to/comfyui-venv/bin/python \
  --start-image showcase/keyframes/thrust_start_anchor.png \
  --prompt "Locked static 35-degree oblique studio camera, 0.5x slow-motion martial arts straight two-handed staff thrust, full body inside frame, zero motion blur." \
  --out-mp4 input_720p_slow.mp4 \
  --width 1280 --height 704 --length 73 --steps 20 --seed 42
```
- **Pattern B — Two-Stage FLF2V + Frame-Accurate Seam-Deduplicated Splice (`Leap Slam`)**:
```bash
# Stage 1 (Key-A -> Key-B) & Stage 2 (Key-B -> Key-C)
uv run --no-sync python scripts/colab/run_minimax_h3_video.py \
  --comfy-python /path/to/comfyui-venv/bin/python \
  --start-image showcase/keyframes/leap_slam_key_a_launch.png \
  --end-image showcase/keyframes/leap_slam_key_b_apex.png \
  --prompt "<Stage 1 launch-to-apex prompt>" --out-mp4 seg1.mp4 --length 57 --seed 42
uv run --no-sync python scripts/colab/run_minimax_h3_video.py \
  --comfy-python /path/to/comfyui-venv/bin/python \
  --start-image showcase/keyframes/leap_slam_key_b_apex.png \
  --end-image showcase/keyframes/leap_slam_key_c_impact.png \
  --prompt "<Stage 2 apex-to-impact prompt>" --out-mp4 seg2.mp4 --length 41 --seed 43

# Frame-accurate splice dropping the duplicated Key-B boundary frame (--drop-seam-frames 1 on S2)
uv run --no-sync python scripts/local/splice_video_segments.py \
  --videos seg1.mp4 seg2.mp4 --out input_720p_slow.mp4 --drop-seam-frames 1
```
  See [docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md) for prompt contracts and alternative generators (`Wan 2.1/2.2`, `Kling`, `Seedance`, `Veo`, `HunyuanVideo`, `LTX-Video`).

#### Step 3 — Upscale Generated 720p Slow-Mo Video to 1080p (Zero Finger Hallucination)
```bash
uv run --no-sync python scripts/colab/run_span_sr_1080p.py \
  --video input_720p_slow.mp4 \
  --out clip_1080p.mp4
```

#### Step 4 — 3D Motion Recovery (HMR, Pluggable CLI: Commercial-Friendly `gem_soma` or Research Default `flowhmr_wilor`)
```bash
# Option A (Commercial-Friendly — single-pass 77-joint SOMA body + hands, zero SMPL/MANO/AGPL, skips Steps 5–6):
uv run --no-sync python scripts/local/run_extract.py \
  --backend gem_soma --commercial-only \
  --video clip_1080p.mp4 --out-dir outputs/gem_soma --tag my_thrust

# Option B (Research Default — FlowHMR body + WiLoR hands, high-dynamic combat / leaps):
# Local GPU: pass --smplh-npz /path/to/smplh/neutral/model.npz (with HF_TOKEN exported)
# Colab: pass --drive-root /content/drive/MyDrive/byomocap instead
uv run --no-sync python scripts/colab/run_flowhmr_extract.py \
  --video clip_1080p.mp4 \
  --tag my_thrust \
  --out-dir . \
  --smplh-npz /path/to/smplh/neutral/model.npz

# Smooth flat-ground moves (also exports flowhmr_latest in ~+1.3s for comparison):
uv run --no-sync python scripts/colab/run_flowhmr_extract.py \
  --video clip_1080p.mp4 \
  --tag my_block \
  --also-latest \
  --out-dir . \
  --smplh-npz /path/to/smplh/neutral/model.npz
```

#### Step 5 — High-Recall Hand Pose Extraction via WiLoR-mini (`1280 + 3D Wrist ROI`)
```bash
uv run --no-sync python scripts/local/extract_wilor_hands.py \
  --video clip_1080p.mp4 \
  --gvhmr-npz my_thrust_flowhmr_base_static_fk.npz \
  --out-npz my_thrust_wilor.npz \
  --out-qc my_thrust_wilor_qc.png \
  --det-imgsz auto --det-imgsz-max 1280 --wrist-roi fallback
```

#### Step 6 — Fuse FlowHMR Body + WiLoR Hands (Circular-Mean World-Yaw Alignment)
```bash
uv run --no-sync python scripts/local/fuse_body_hands.py \
  --body-npz my_thrust_flowhmr_base_static_fk.npz \
  --hands-npz my_thrust_wilor.npz \
  --out-npz my_thrust_fullbody.npz
```

#### Step 7 — Headless Blender Retargeting with Coupled Weapon-Hand IK, QA & Decoupled glTF 2.0 Export
```bash
# Don't have a rigged .blend yet? Generate an MIT-licensed procedural test rig first:
# blender -b --factory-startup --python-exit-code 1 --python scripts/local/generate_test_rig.py -- --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json --out test_rig.blend

# Recommended SSOT export: animation-only .glb (0 meshes, pure DEF-* NLA clips at configured scene FPS, default 60fps).
# Character geometry/materials stay owned by BYORig; pass --export-glb-dir instead if you need both files.
# Add --strict-gate4 in CI to abort before overwriting .glb/.blend if any clip fails Gate-4.
# (For a production 64-bone BYORig rig, pass its BYORig-emitted rig_profile.json or biped_byorig_staff.example.json.)
# (Bundled polearm recipes use polearm:* strategies/modifiers via --plugin scripts/examples/polearm_combat_plugin.py.)
#
# Option B (FlowHMR + WiLoR from Steps 4–6 — `staff_light_thrust` is verified --strict-gate4 PASS on TestRig54):
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_coupled_ik.py -- \
  --blend-in test_rig.blend \
  --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config configs/examples/thrust_leap_slam.json \
  --action-filter staff_light_thrust \
  --npz-override my_thrust_fullbody.npz \
  --blend-out output_animated.blend \
  --save \
  --strict-gate4 \
  --anims-out ./exported_glbs/anim_hero_combat.glb

# Option A (GEM-SOMA from Step 4, skipping Steps 5–6):
# Note: GEM-SOMA example clips and FlowHMR Leap Slam are tuned for a full BYORig64 production rig and exceed
# TestRig54's G2 wrist-bend threshold; omit --strict-gate4 when smoke-testing them on TestRig54, or swap in a
# calibrated BYORig64 .blend + matching RigProfile.
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_coupled_ik.py -- \
  --blend-in test_rig.blend \
  --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config configs/examples/thrust_leap_slam_gem_soma.json \
  --action-filter staff_light_thrust_gemsoma \
  --npz-override outputs/gem_soma/my_thrust_gem_soma_canonical_v3.npz \
  --blend-out output_animated_gemsoma.blend \
  --save \
  --anims-out ./exported_glbs/anim_hero_combat_gemsoma.glb
```

#### Step 7b (Optional) — Dual-Source FBX / Mixamo Retargeting (Base Locomotion & Routine Combat)
```bash
# Single-clip mode: pass --arm-mode fk|ik-hand|weapon-carry|weapon-2hand,
# --finger-mode retarget|preset, --root-motion in-place|root-xy|root-xyz|hips,
# and --foot-ik none|ground|plant-lock directly via CLI flags:
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/rig_profiles/biped_byorig.json \
  --fbx path/to/walking_forward.fbx \
  --action-name walk_fwd \
  --arm-mode fk --finger-mode retarget --root-motion root-xy --foot-ik plant-lock \
  --anims-out ./exported_glbs/anim_hero_locomotion.glb

# Batch JSON recipe mode (per-clip modes/paths configured inside JSON; copy & fill local .fbx paths
# from configs/examples/fbx_locomotion_combat.example.json; pass --strict-gate4 to gate export):
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config path/to/your_fbx_recipe.json \
  --strict-gate4 \
  --anims-out ./exported_glbs/anim_hero_pack.glb
```

---

## Downstream Engine Contract (Recommended `BYORig` + Godot 4 Handoff)

To keep each pipeline responsible for one asset type (Single Source of Truth), separate static/rigged geometry from motion libraries across the two sister pipelines. The table below describes a recommended handoff convention when pairing **BYOMocap** with **[BYORig](https://github.com/aigengame/BYORig)** and Godot 4 (not a mandatory constraint for Mixamo, Rigify, Unreal, or Unity workflows):

| Pipeline / Layer | Sole Ownership (SSOT) | Recommended Output (`snake_case`) |
|---|---|---|
| **[BYORig](https://github.com/aigengame/BYORig)** | Character/creature meshes, PBR materials, `DEF-*` rig, weapons & props | `chr_<name>_base.glb`, `wpn_<name>.glb`, `--rig-profile` JSON |
| **BYOMocap** (this repo) | Video → 3D motion recovery, FBX / Mixamo retargeting, Coupled Weapon-Hand IK, skeleton-only clips (default 60 FPS) | `anim_<name>_<set>.glb` (via `--anims-out`, `0` meshes) |
| **Game Engine (Godot 4)** | Scene composition, `BoneAttachment3D` weapon attachment, `AnimationPlayer` / `AnimationTree` | Imports `anim_*.glb` as standalone `AnimationLibrary` (`.res`) |

### Godot 4 `AnimationLibrary` Import Guidelines
- **Import As `Animation Library` (`.res`)**: Set `anim_*.glb` to `Import As: Animation Library` (`importer="animation_library"`, `animation/fps=60`) so iterating combat moves never requires reimporting `chr_*_base.glb`.
- **Keep `SkeletonProfileHumanoid` Retargeting OFF for Same-Rig Exports**: `BYOMocap` performs closed-loop IK retargeting directly onto your target rig's `DEF-*` skeleton in Blender. Enabling Godot's 56-bone `SkeletonProfileHumanoid` retargeter on a rig with auxiliary twist/helper bones (for example, a 64-bone `BYORig` Pure-LBS rig containing `DEF-forearm_twist.01/.02`, `DEF-upper_arm_twist.01`, `DEF-shoulder_helper`, `DEF-elbow_helper`, which are not present in `generate_test_rig.py`'s 54-bone smoke-test rig) or a 6-DOF weapon bone (`DEF-weapon_root`) rewrites primary bone rest spaces while leaving unmapped bones behind—causing arm twist artifacts or weapon drift. Use direct same-skeleton `AnimationLibrary` loading for `BYOMocap` clips, and reserve `BoneMap` / `SkeletonProfileHumanoid` for optional third-party external animations.
- **Export Modes**: `--anims-out <file.glb>` (recommended CLI mode) exports only the animation `.glb` and is mutually exclusive with `--export-glb-dir <dir>`. Passing `--export-glb-dir <dir>` (also used by `BYOMocapBlenderCoupledIK`) exports both `character_model.glb` and `character_anims.glb`, or custom single-segment filenames configured via `"export_names": {"model": ..., "anims": ...}` in your `--rig-profile` JSON (e.g., emitted by `BYORig` or adapted from `configs/rig_profiles/*.json`; see [docs/RETARGET_AND_IK.md](docs/RETARGET_AND_IK.md)).

---

## Roadmap
- [x] **ComfyUI Domain 1 Workflows (Steps 2–3)**: Generator-agnostic video wiring contract + deterministic `2xNomosUni SPAN` 1080p super-resolution ([`workflows/comfyui/`](workflows/comfyui/README.md)).
- [x] **End-to-End ComfyUI Custom Node Wrapper (Steps 2–7)**: Dual-mode subprocess-isolated `BYOMocap` Custom Nodes (`comfyui_nodes/`) + live-verified Colab L4 E2E workflows with open-source 33B MiniMax-H3 ([`workflows/comfyui/README.md`](workflows/comfyui/README.md)).
- [x] **Dual-Source Motion Loop (AI Video + Mixamo / Commercial Optical-Mocap FBX)**: Headless project-agnostic `scripts/local/retarget_fbx.py` + declarative `configs/source_profiles/mixamo_humanoid.json` with 30-bone fingers, Root Motion extraction, stance-foot plant lock, and unarmed/armed IK ([`docs/RETARGET_AND_IK.md`](docs/RETARGET_AND_IK.md)).
- [x] **Pluggable 3D HMR Backends & Commercial-Friendly Path**: Decoupled `ExtractionBackendRegistry` + `CanonicalMotion v3` contract with live Colab L4-verified `GEM-SOMA` (NVIDIA `GEM-X` + `SOMA-X 0.3.3`, zero SMPL/MANO/AGPL), `BYOMocapExtract3D` ComfyUI node, and FPS-normalized A/B benchmarks ([`docs/EXTRACTION_BACKENDS.md`](docs/EXTRACTION_BACKENDS.md)).
- [x] **Pure-Stdlib Contract SSOT & Clean Core/Example Boundaries**: Frozen `@dataclass` SSOT (`scripts/local/contract_schemas.py`), Three-Category Numeric Change Boundaries enforced via full-repo zero-bare-magic-numbers & core-to-example AST guards, generic policy/rig templates cleanly separated from combat `--plugin` examples, and 45° A-pose `TestRig54` ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#4-pure-stdlib-contract-ssot-numeric-change-boundaries--pre-v10-breaking-changes)).
- [ ] **Expanded Target Rig Profiles**: Full coupled-IK & production-tested target profiles for native Auto-Rig Pro, Rigify, Unreal Mannequin (UE5), and Unity Humanoid in addition to verified `CTRL+DEF` / BYORig rigs.

---

## Documentation
- [Pipeline Architecture & Empirical A/B Findings](docs/ARCHITECTURE.md)
- [Pluggable 3D Extraction Backends & Commercial Licensing Audit](docs/EXTRACTION_BACKENDS.md)
- [Environment Setup & Model Downloads (Step 1)](docs/MODEL_DOWNLOADS.md)
- [AI Slow-Motion Video Generation Guide (Step 2 — ComfyUI)](docs/VIDEO_GEN_GUIDE.md)
- [ComfyUI Orchestration Workflows](workflows/comfyui/README.md)
- [Jet — Virtual Mocap Actor v2 Visual Specification](docs/JET_SPEC.md)
- [Two-Pass Coupled Weapon-Hand IK & Rig Profiles](docs/RETARGET_AND_IK.md)
- [Third-Party Licenses & Compliance Notice](THIRD_PARTY_LICENSES.md)

## License
Released under the [MIT License](LICENSE). All upstream models and body models remain subject to their respective licenses — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
