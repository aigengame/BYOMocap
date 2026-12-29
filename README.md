# BYOMocap — Build Your Own Mocap

<p align="center">
  <strong>Open-Source AI Mocap Pipeline: From Generative Video to Game-Ready 3D Motion — Runs End-to-End on 8 GB Consumer GPUs in Minutes</strong>
</p>

<p align="center">
  <a href="https://aigengame.xyz/byomocap/">
    <img src="assets/byomocap-hero.svg" alt="BYOMocap — Open-Source AI Motion Capture Pipeline: 8 GB Local CUDA Generative Video (MiniMax-H3 / tela) to Commercial-Friendly 3D Motion Recovery (GEM-SOMA) and Blender glTF 2.0 Game Animation" width="100%" />
  </a>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/aigengame/BYOMocap)](https://github.com/aigengame/BYOMocap/releases)
[![CI](https://github.com/aigengame/BYOMocap/actions/workflows/ci.yml/badge.svg)](https://github.com/aigengame/BYOMocap/actions/workflows/ci.yml)
[![8 GB+ Local CUDA Ready](https://img.shields.io/badge/Local%20CUDA-8%20GB%2B%20E2E%20Verified-10B981.svg)](docs/CLI_PIPELINE.md)
[![ComfyUI Full E2E Nodes](https://img.shields.io/badge/ComfyUI-Full%20E2E%20Nodes-7C3AED.svg)](workflows/comfyui/README.md)
[![Blender 5.2 LTS](https://img.shields.io/badge/Blender-5.2%20LTS-orange.svg)](https://www.blender.org/)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue.svg)](https://www.python.org/)
[![Colab T4 / L4 Ready](https://img.shields.io/badge/Colab-T4%20%2F%20L4%20Ready-yellow.svg)](docs/MODEL_DOWNLOADS.md)

**English** | [简体中文](README_zh-CN.md) | **[Website & Showcase](https://aigengame.xyz/byomocap/)** | **[8 GB Local CLI Guide](docs/CLI_PIPELINE.md)**

---

> **No mocap suit. No studio. No human actor — direct Jet, our vision-engineered virtual actor, to build *Your Own Mocap* locally on an 8 GB consumer GPU (under 5 minutes for single-stage I2V).**

Stop buying canned animation packs or renting optical mocap studios: direct **Jet** (our vision-engineered virtual mocap actor) from **1 keyframe (I2V)**, **3 keyframes (2-Stage FLF2V)**, or **any real-world human video or synthetic 3D Previs (Ref2VA motion transfer)** using **your own** video model (`MiniMax-H3` via `tela` or `ComfyUI`, `Wan`, etc.) and compute (`8 GB+ Local CUDA` or `Colab`), then retarget clean 3D motion straight onto **your own** game character (`glTF 2.0`)—foot-grounded, `< 4 mm` weapon-locked, and 60fps game-ready. For standard locomotion and routine combat, the built-in FBX/Mixamo retargeter (`scripts/local/retarget_fbx.py`) closes the **dual-source motion loop** on the exact same `rig_profile.json`, Two-Bone IK / Foot IK / Weapon IK solvers, and `--anims-out` glTF 2.0 contract.

<p align="center">
  <a href="showcase/videos/combat_polespin_onetake.mp4">
    <img src="showcase/videos/hero_polespin_onetake.webp" alt="Flagship 360-degree Pole-Spin Kick — BYOMocap 8 GB Local Previs-Guided Ref2VA, GEM-SOMA & 0.00 cm Weapon IK to Downstream 60fps Action Montage" width="92%" />
  </a>
</p>
<p align="center">
  <sub><strong>360° Pole-Spin Kick</strong> <em>(inspired by Neo's Burly Brawl in The Matrix Reloaded)</em> — 8 GB GPU <code>BYOMocap</code> + Blender montage<br/>
  <a href="#polespin-breakdown"><strong>3-Act Pipeline Breakdown ↓</strong></a> · <a href="showcase/videos/combat_polespin_onetake.mp4"><strong>60fps MP4</strong></a> · <a href="docs/CASE_STUDY_POLE_SPIN.md"><strong>Case Study</strong></a></sub>
</p>

### Verified Live on an 8 GB Consumer GPU (Minutes per Clip, Zero OOM, Commercial-Friendly `GEM-SOMA`)

Three workflows below ran all 4 stages (`Staff Thrust`, `Basketball Drill`, `360° Pole-Spin Clip`) and one (`Leap Slam v2`) ran Stages 1–3 locally on an **8 GB RTX 4060 Laptop GPU** via **Mode B Declarative CLI** (`tela_minimax_h3` INT8 + `2xNomosUni SPAN` 1080p + `gem_soma` + Headless Blender 5.2; full scorecards & caveats in [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md#7-verified-empirical-8-gb-local-cuda-benchmarks)):

| Verified 8 GB Local Workflow | Wall-Clock Time | Peak VRAM (Gen / 3D HMR) | Key Empirical Result |
|---|---:|---:|---|
| **Pattern A — Single-Stage I2V (`Staff Thrust`, `#109`)** | **`4m36s`** (`275.8 s`, 4 stages) | `7.38 GiB` / `4.21 GiB` | `floor_drift 1.11 cm`, `weapon_lock PASS` (`0.0/0.0 cm`), `biomechanics FAIL` on untuned `TestRig54`, `100%` hands, 60fps `.glb` exported |
| **Pattern B — Two-Stage FLF2V + Splice (`Leap Slam v2`, `#112`)** | **`8m20s`** (`499.5 s`, Stages 1–3) | `7.67 GiB` / `4.73 GiB` | Continuous `128f @ 24 fps` splice, **`floor_drift 0.47 cm`**, 10/10 Jet v2 bands, `100%` hands *(Stages 1–3 only)* |
| **Pattern C — Ref2VA Motion Transfer (`Basketball Drill`, `#113`)** | **`~5m04s`** (`~304 s`, 4 stages) | `7.46 GiB` / `4.85 GiB` | External video → Jet v2 → **`demo martial-arts character rig (BYORig64)`** unarmed IK **`overall_pass: true`** |
| **Pattern C — Previs-Guided Ref2VA (`360° Pole-Spin Clip`, `#116`)** | **`135.7 s`** *(Stage 3 only; Stages 1/2/4 unlogged)* | `Unlogged (8 GB GPU)` / `5.58 GiB` | `107f` `1080p` slow-mo clip → **`weapon_lock PASS` (`0.00/0.00 cm`, `52.0 cm` grip)**, `100%` hands, grounded-default `biomechanics FAIL` (`strict_quality_gate: false`), `--plugin StrategyPlugin` → downstream `216f` 60fps 8-kick montage (`.glb`) |

Built on a **3-Tier Orthogonal Architecture** so orchestration, inference runtimes, and hardware never lock each other in (see [BYOMocap Pipeline](#byomocap-pipeline)):
- **Tier 1 · Dual-Mode Orchestration**: Run **Mode A (ComfyUI visual node graph)** or **Mode B (declarative modular CLI)** over the exact same contracts with zero duplicated logic.
- **Tier 2 · Pluggable Backends & Runtimes**: Hot-swap video engines (`tela` / `ComfyUI`), `PromptSpec` compilers, and 3D HMR extractors (commercial-friendly `GEM-SOMA` / research-default `FlowHMR + WiLoR`).
- **Tier 3 · Compute-Agnostic Topologies**: Override host paths via `RuntimeConfig` (and select backends in the recipe) across an **`8 GB+` consumer CUDA GPU**, a high-VRAM workstation, or **Colab cloud GPUs** (`tela` on Colab not yet live-tested), paired with cross-platform headless `Blender 5.2`.

## Showcase: `Jet` → Keyframe-Anchored Video → Game-Ready 3D

### 1. `Jet` — BYOMocap's Vision-Engineered Virtual Mocap Actor (`v2` Spec)
*A **software-defined mocap suit** engineered for generative video and monocular 3D vision models—not for final rendering.* Rather than feeding armored or loose-clothed characters directly into AI video generators (which degrades 3D depth, hand visibility, and prop rigidity), **BYOMocap** uses **Jet** as a standardized virtual performer decoupled from your final game character:

| `Jet` · 35° Studio Master Anchor | `Jet` · 3-View Turnaround Reference |
| :---: | :---: |
| ![Jet 35deg Master Anchor](showcase/actor_ref/proxy_actor_v2_35deg_master.png) | ![Jet 3-View Turnaround](showcase/actor_ref/proxy_actor_v2_turnaround_3view.png) |

| Visual Engineering Feature | Downstream CV / Retargeting Impact |
|---|---|
| **35° Fixed Oblique Rig + Diagonal Floor Grid** | Locks static camera geometry & ground plane → **-80%** Thrust ankle height span (`9.72 → 1.91 cm`) & **-97%** Leap Slam landing drift (`4.39 → 0.13 cm`) on `FlowHMR (--static_camera)` |
| **Jet-Black Compression Suit + 10 Cyan Joint Bands + Silver Pelvis Belt** | Eliminates loose cloth occlusion & anchors shoulder/elbow/wrist/knee/ankle & pelvis yaw |
| **Bare Hands (Zero Gloves or Sleeve Overlap)** | Paired with 1080p SPAN + 3D Wrist ROI → up to **100%** `WiLoR-mini` recall & clean palm polarity |
| **Rigid Orange-Tipped Prop** | Suppresses weapon bending/melting in AI video → enables **`< 4 mm`** two-handed Weapon IK lock |

See [docs/JET_SPEC.md](docs/JET_SPEC.md) for **Jet**'s full visual tracking specification and prompt guidelines.

### 2. Directing `Jet` — Keyframe-Anchored Slow-Motion Video Generation
High-precision downstream 3D extraction depends on clean source video. First, generate **keyframe anchors** of **Jet** via ImageGen on the exact same locked 35° diagonal floor grid. Next, direct a video generator (e.g. open-source 33B **MiniMax-H3**) under locked-camera prompt and timing constraints (**`720p+`, native `24 fps`, `0.5×` slow motion**) before deterministic `1080p` SPAN super-resolution. Grounded strikes run as **Single-Stage I2V**, while extreme multi-beat airborne actions split into **Multi-Stage FLF2V** and splice frame-accurately (`drop_seam_frames=1` on Segment 2):

- **Pattern A — Single-Stage I2V (`Staff Thrust`, Jet v2)**: 1 pose-matched Jet v2 ImageGen start anchor ([`thrust_start_anchor_v2.png`](showcase/keyframes/thrust_start_anchor_v2.png)) + structured 4-beat `PromptSpec` (`[0–0.5s]` coil → `[0.5–1.5s]` bow-stance lunge → `[1.5–2.2s]` peak hold → `[2.2–3.0s]` recoil) produces explosive continuous physics without over-constraining recovery (generated locally on 8 GB RTX 4060 via `tela_thrust_gemsoma.example.yaml`; preserved v1 anchor remains at [`thrust_start_anchor.png`](showcase/keyframes/thrust_start_anchor.png)).

| Jet v2 Start Anchor (`I2V` Input) | Generated `0.5×` Slow-Mo Key Beats (`720p @ 24 fps → 1080p SPAN`) |
| :---: | :---: |
| ![Jet v2 Thrust Start Anchor](showcase/keyframes/thrust_start_anchor_v2.png) | ![Jet v2 Thrust I2V Key Beats](showcase/keyframes/thrust_i2v_key_beats_v2.png) |

- **Pattern B — Two-Stage FLF2V + Frame-Accurate Splice (`Leap Slam`, Jet v2)**: 3 studio-consistent Jet v2 ImageGen keyframes anchor two independent slow-motion segments (**Segment 1**: `Key-A → Key-B`, **Segment 2**: `Key-B → Key-C`), sharing `Key-B` as the exact boundary frame for zero-jump splicing (`drop_seam_frames=1`, verified locally on 8 GB RTX 4060 in [`input_leap_slam_v2_1080p.mp4`](showcase/videos/input_leap_slam_v2_1080p.mp4), `128f @ 24 fps`, `GEM-SOMA floor_drift_cm = 0.47 cm`; preserved v1 baseline assets remain in `showcase/` for historical A/B benchmarks).

| `Key-A` · Grounded Launch (S1 Start) | `Key-B` · Airborne Apex (S1 End / S2 Start) | `Key-C` · Grounded Impact (S2 End) |
| :---: | :---: | :---: |
| ![Jet v2 Leap Slam Key-A Launch](showcase/keyframes/leap_slam_key_a_launch_v2.png) | ![Jet v2 Leap Slam Key-B Apex](showcase/keyframes/leap_slam_key_b_apex_v2.png) | ![Jet v2 Leap Slam Key-C Impact](showcase/keyframes/leap_slam_key_c_impact_v2.png) |

<details>
<summary><strong>Inspect 16-Frame Seamless Splice Strip (128f Local 8 GB Jet v2 Clip: S1 → f73 S2 SEAM → S2)</strong></summary>

![Jet v2 Leap Slam 16-Frame Spliced Strip](showcase/keyframes/leap_slam_v2_spliced_16f_strip.png)

</details>

- **Pattern C — Single-Pass Ref2VA Motion Transfer (`External Human Video or 3D Previs → Jet v2`)**:
  - **Real-world human video → `Jet v2`**: Pair `Jet`'s empty-handed 3-view sheet (`<Picture 1>`) with any static-camera real-world reference clip (`<Video 1>`) via `tela_ref2va_spectral_int8.json` (`8 GB+` VRAM, `~3m04s`) to transfer human footwork, posture, and choreography directly onto `Jet v2` inside a clean mocap studio (see §3.2 below and [`configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml`](configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml)).
  - **Synthetic `3D Previs` + Bookend Keyframe Anchors (`pins: "none,0,106"`)**: For `360°` self-occluding armed acrobatics where neither real-world footage nor single-pass text-to-video exists, combine a lightweight Blender `3D Previs` slow-motion guide (`107f @ 24 fps`, `19.0f/kick`) with 3 `Jet v2` image refs (`3-view turnaround` + frame-`0`/frame-`106` `Keyframe Anchors`) so `Ref2VA` generates an occlusion-stable reference video for `GEM-SOMA` and `Weapon IK` (see §3.1 below and [docs/CASE_STUDY_POLE_SPIN.md](docs/CASE_STUDY_POLE_SPIN.md)).

See [docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md) and [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md) for declarative `PromptSpec` templates, negative prompts, and multi-segment recipes.

### 3. In Action — Dual-Source 3D Motion Extraction & Retargeting
**BYOMocap** unifies two complementary motion sources onto the exact same target character rig, `rig_profile.json`, Two-Bone IK / Foot IK / Weapon IK solvers, and `--anims-out` glTF 2.0 export contract:

- **Source A — AI Video via `Jet` (Signature Custom Skills)**: Because **Jet** and keyframe-anchored `0.5×` slow-motion capture eliminate clothing occlusion, camera drift, and prop warping at the source, downstream **pluggable 3D HMR backends** (`GEM-SOMA` commercial-friendly or `FlowHMR + WiLoR` research default) + Two-Bone IK & Weapon IK recover clean 3D motion and retarget it onto **any** target game character.
- **Source B — Mixamo / Optical-Mocap FBX (Base Locomotion & Acrobatic Rolls)**: For standard locomotion and routine actions, `scripts/local/retarget_fbx.py` retargets external Mixamo / optical-mocap FBX clips onto the **same** character rig with weapon-carry lock, ground foot-clamping, seamless loop preservation, and automated Motion Quality Gate validation.

> **Version note**: **§3.1–3.2** showcase the latest **8 GB local Jet v2** armed (`Previs-Guided Ref2VA` + `Weapon IK`) and unarmed (`Ref2VA` motion transfer) pipelines; **§3.3–3.4** preserve the original **Colab v1** armed-combat showcase clips so they remain matched 1:1 with the bundled `.npz` fixtures and `FlowHMR vs. GEM-SOMA vs. GVHMR` A/B benchmark table below.

<a id="polespin-breakdown"></a>

#### 3.1 360° Pole-Spin Kick (Source A · 8 GB Local `Previs-Guided Ref2VA` → `GEM-SOMA` → `0.00 cm Weapon IK` → Downstream `60fps` Montage)
[![360-degree Pole-Spin 3-Act Pipeline Breakdown](showcase/videos/hero_polespin_breakdown.webp)](showcase/videos/breakdown_polespin_pipeline.mp4)

- **Scope & 8 GB Local Telemetry (`#116`)**: Guided by an upstream `107f` Blender `3D Previs` (`~15°` camera, 1 closed `0.5×` revolution, `19.0f/kick`) and 3 `Jet v2` refs (`3-view turnaround` + frame-`0`/`106` `Keyframe Anchors`, `pins: "none,0,106"`), **BYOMocap Core (Stages 1–4)** ran `tela_minimax_h3` INT8 `Ref2VA` → `2xNomosUni` `1080p SPAN` → commercial-friendly `GEM-SOMA` (`135.7 s` Stage 3 wall-clock, **`5.58 GiB` peak VRAM**, **`100% / 100%` L/R hand validity**) → headless Blender 5.2 `weapon-2hand` `Weapon IK` (**`0.00 / 0.00 cm` R/L grip error**, `52.0 cm` grip separation) + an external `--plugin` `StrategyPlugin` to export an editable `.glb` clip (`strict_quality_gate: false`; grounded-default `biomechanics` flagged `66.6°` left wrist bend, `110.4°` right forearm twist, and `-2.7 cm` min sole). **Downstream Blender scripts** (outside BYOMocap core) composed that `.glb` into a `216f` (`60fps`) 2-revolution 8-kick `Action Montage`, 12-NPC swept `Hitbox/Hurtbox` & Bullet 6-DOF ragdoll encounter, and continuous bullet-time camera (diving in at `90°` of spin into a `180°–360°` between-feet orbit).
- **Videos & Storyboard**: [3-Act Pipeline Breakdown MP4 (`8.2 s`)](showcase/videos/breakdown_polespin_pipeline.mp4) · [Stages 1–4 Retarget Side-by-Side MP4](showcase/videos/sidebyside_polespin_retarget.mp4) · [60fps One-Take Combat MP4 (`5.08 s`)](showcase/videos/combat_polespin_onetake.mp4) · [8-Frame Camera Storyboard](showcase/charts/story_polespin_onetake_8f.jpg)
- **Engineering Post-Mortem**: [docs/CASE_STUDY_POLE_SPIN.md](docs/CASE_STUDY_POLE_SPIN.md) *(full Previs VAE token math, closed-chain Weapon IK failure-mode fixes, raw Motion Quality Gate scorecard, and downstream montage boundaries)*

#### 3.2 Basketball Drill Motion Transfer (Source A · 8 GB Local `Ref2VA` Jet v2 → `GEM-SOMA` → Unarmed `BYORig64` IK)
![Ref2VA Jet v2 Basketball Drill to 3D Character Retarget Hero](showcase/videos/hero_ref2va_basketball_drill.gif)

- Produced end-to-end locally on an **8 GB RTX 4060 Laptop** in **`~5m04s`** (`Ref2VA 3m04s / 7.46 GiB` → `SPAN 1080p` → `GEM-SOMA 86.3 s / 4.85 GiB` → `Blender 5.2 unarmed IK 18.2 s` on the `demo martial-arts character rig (BYORig64)`, `overall_pass: true`; unarmed `ik-hand` transfers wrist position + thumb/index finger curl without wrist-rotation transfer, and rear-foot toes clip slightly in `f7–12` — full caveats in [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md#7-verified-empirical-8-gb-local-cuda-benchmarks)).
- Videos: [1080p Ref2VA Jet v2 Video](showcase/videos/ref2va_jet_v2_basketball_drill_1080p.mp4) · [3D Demo Rig Render](showcase/videos/blender_ref2va_basketball_drill.mp4) · [Side-by-Side MP4](showcase/videos/sidebyside_ref2va_basketball_drill.mp4)
- PromptSpec Example: [`configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml`](configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml) *(dry-run validated template; requires a user-supplied guide video)*

#### 3.3 Staff Thrust (Source A · `Jet` AI Video — Low Bow-Stance Lunge, Historical Colab v1 Baseline)
![Thrust Side-by-Side Hero (Colab v1 Baseline)](showcase/videos/hero_thrust.gif)

- Videos: [1080p Input AI Video (v1)](showcase/videos/input_thrust_1080p.mp4) · [60fps Blender Render](showcase/videos/blender_thrust_flowhmr.mp4) · [Side-by-Side MP4](showcase/videos/sidebyside_thrust.mp4)
- Keyframe A/B Sheets: [FlowHMR vs. GVHMR (2×6 frames)](showcase/charts/ab_keyframes_thrust.png) · [GEM-SOMA vs. FlowHMR (2×5 frames)](showcase/charts/ab_keyframes_thrust_gem_vs_flowhmr.png)
- Sample Data: [`thrust_flowhmr_wilor_fullbody.npz`](showcase/data/thrust_flowhmr_wilor_fullbody.npz) · [`thrust_gem_soma_canonical_v3.npz`](showcase/data/thrust_gem_soma_canonical_v3.npz)

#### 3.4 Leap Slam (Source A · `Jet` AI Video — Airborne Scissor-Tuck Overhead Cleave, Historical Colab v1 Baseline)
![Leap Slam Side-by-Side Hero (Colab v1 Baseline)](showcase/videos/hero_leap_slam.gif)

- Videos: [1080p Input AI Video (v1)](showcase/videos/input_leap_slam_1080p.mp4) · [1080p Local 8 GB Jet v2 Video](showcase/videos/input_leap_slam_v2_1080p.mp4) · [60fps Blender Render](showcase/videos/blender_leap_slam_flowhmr.mp4) · [Side-by-Side MP4](showcase/videos/sidebyside_leap_slam.mp4)
- Keyframe A/B Sheets: [FlowHMR vs. GVHMR (2×6 frames)](showcase/charts/ab_keyframes_leap_slam.png) · [GEM-SOMA vs. FlowHMR (2×5 frames)](showcase/charts/ab_keyframes_leap_slam_gem_vs_flowhmr.png)
- Sample Data: [`leap_slam_flowhmr_wilor_fullbody.npz`](showcase/data/leap_slam_flowhmr_wilor_fullbody.npz) · [`leap_slam_gem_soma_canonical_v3.npz`](showcase/data/leap_slam_gem_soma_canonical_v3.npz)

#### 3.5 Mixamo Optical-Mocap Locomotion (Source B · FBX — `Walking` · `Running` · `Dodging`)
![Mixamo Optical-Mocap Locomotion Hero](showcase/videos/hero_mixamo_locomotion.gif)

- Videos: [3-Panel Triptych MP4 (30fps)](showcase/videos/triptych_mixamo_locomotion.mp4) · [Walking (60fps)](showcase/videos/blender_mixamo_walking.mp4) · [Running (60fps)](showcase/videos/blender_mixamo_running.mp4) · [Dodging (60fps)](showcase/videos/blender_mixamo_dodging.mp4)
- Config & Profile: [`configs/examples/fbx_locomotion_showcase.json`](configs/examples/fbx_locomotion_showcase.json) · [`configs/source_profiles/mixamo_humanoid.json`](configs/source_profiles/mixamo_humanoid.json)

| Clip (Mixamo In-Place FBX → 60fps Retarget) | Frames / Loop Seam | Mode | Min Sole Z | Weapon Lock (R) | Max Wrist Bend (R / L) | Min Chest Clearance | Quality Gate |
|---|---:|---|---:|---:|---:|---:|---|
| **`walking`** | `75f` · `0.00 cm` seam | `weapon-carry` (`0°` yaw / `+16°` pitch IK) + `ground` | `0.2 cm` | **`0.09 cm`** | `30.2° / 25.9°` | `25.0 cm` | **PASS** (`weapon_carry`) |
| **`running`** | `43f` · `0.00 cm` seam | `weapon-carry` (`0°` yaw / `+22°` pitch IK) + `ground` | `0.2 cm` | **`0.47 cm`** | `32.3° / 20.1°` | `24.6 cm` | **PASS** (`weapon_carry`) |
| **`dodging`** (stand-to-roll) | `143f` · one-shot | `weapon-carry` (`hand-follow`) + `ground` | `0.2 cm` | **`0.00 cm`** | `30.0° / 55.3°`* | `32.0 cm` | **PASS** (`max_wb_deg: 60.0`*) |

> \* `walking` and `running` use `retarget_fbx.py`'s universal 3-DOF IK-guided weapon carry (`carry_yaw_deg`, `carry_pitch_deg`, optional `carry_roll_deg` for oriented blades/axes, and `carry_min_lateral_m`) relative to smoothed pelvis heading to keep long weapons steady (`0.0°` horizontal yaw span) without forearm-across-chest crossing; `dodging` keeps default `hand-follow` so the staff tracks the acrobatic roll while its inline `quality_gate` override (`{"preset": "weapon_carry", "max_wb_deg": 60.0}`) accommodates unarmed left-hand floor-planting dorsiflexion (`55.3°`, armed right wrist `30.0° ≤ 35.0°` default `weapon_carry` bound).
>
> **License Note**: Zero raw Mixamo `.fbx` files are distributed in this repository. Download your own clips from [Mixamo](https://www.mixamo.com/) and point `configs/examples/fbx_locomotion_showcase.json` to your local `.fbx` paths.

<details>
<summary><strong>Reproduce Source B Batch Retarget + Motion Quality Gate via <code>scripts/local/retarget_fbx.py</code></strong></summary>

```bash
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --config configs/examples/fbx_locomotion_showcase.json \
  --run-quality-gate --strict-quality-gate \
  --eval-dir ./mixamo_eval \
  --anims-out ./exported_glbs/anim_hero_locomotion.glb
```

</details>

---

## BYOMocap Pipeline

<p>
  <img src="assets/byomocap-pipeline.svg" alt="BYOMocap 3-Tier Orthogonal AI Mocap Pipeline — Mode A ComfyUI E2E Custom Nodes or Mode B Declarative CLI (PipelineRecipe + RuntimeConfig + tela 8 GB+ INT8) across Video Production Domain, Motion Recovery Domain (GEM-SOMA or FlowHMR + WiLoR), and Retargeting Domain (Blender glTF 2.0)" width="100%" />
</p>

- **Tier 1 — Dual-Mode Orchestration (Top Bar of Diagram)**:
  - **Mode A — Full ComfyUI E2E Pipeline (Steps 2–7)**: `git clone` this repo directly into `ComfyUI/custom_nodes/BYOMocap` to unlock 8 built-in subprocess-isolated Custom Nodes (`BYOMocapSaveVideo`, `BYOMocapSpliceVideos`, `BYOMocapSpanSR`, `BYOMocapExtract3D`, `BYOMocapFlowHMR`, `BYOMocapWiLoRHands`, `BYOMocapFuseBodyHands`, `BYOMocapBlenderIKRetarget`). Pattern A single-stage I2V (`13m55s` graph) and Pattern B two-stage FLF2V + seam-deduplicated splice (`26m01s` graph) are live-verified on Colab L4 (`--fast-disk --cache-none`); `workflows/comfyui/byomocap_gem_soma_extract.json` provides a schema- and CLI-verified commercial-friendly graph — zero external ComfyUI extensions required ([`workflows/comfyui/`](workflows/comfyui/README.md)).
  - **Mode B — Standalone Modular CLI with Declarative Composition (Single Source of Truth)**: Every stage is a standalone script (`scripts/local/*.py`, `scripts/colab/*.py`) communicating via `.mp4` / `.npz` / `.glb` contracts, and **`scripts/local/run_pipeline.py`** composes all 4 stages declaratively from a resumable YAML/JSON **`PipelineRecipe`** (`--dry-run`, `--from-stage` / `--to-stage`) with zero ComfyUI dependency ([`docs/CLI_PIPELINE.md`](docs/CLI_PIPELINE.md)).
- **Tier 2 — Pluggable Backends, `PromptSpec` & `RuntimeConfig` (Middle Domains of Diagram)**:
  - **Video Generation & `PromptSpec`**: `VideoBackendRegistry` (`scripts/local/video_backends.py`, CLI `scripts/local/run_video_gen.py`) supports native **`tela_minimax_h3`** (`8 GB+` VRAM for `i2v`, `flf2v`, `ref2va`; plus `viggle_swap` — see [preset VRAM & testing notes](docs/CLI_PIPELINE.md#4-reusable-tela-videopreset-modes-configsvideo_presets)) and **`comfyui_minimax_h3`** (`24 GB+` VRAM), while `PromptFormatterRegistry` compiles model-agnostic `PromptSpec` YAML into native target grammars (`minimax_h3_fl2va`, `minimax_h3_ref2va`, `plain_timeline`) and supports custom `--plugin` extensions.
  - **Commercial-Friendly 3D HMR (`--backend gem_soma --commercial-only`)**: NVIDIA `GEM-X` + `SOMA-X 0.3.3` single-pass 77-joint whole-body extraction without SMPL-H, MANO, or AGPL dependencies (`4.21–5.58 GiB` peak VRAM on 8 GB local CUDA; `~3.9 GB` on Colab L4; commercial use conditional on NVIDIA Open Model, Apache-2.0, and Meta SAM/DINOv3 terms). See [docs/EXTRACTION_BACKENDS.md](docs/EXTRACTION_BACKENDS.md).
  - **Research-Default 3D HMR (`--backend flowhmr_wilor`)**: `flowhmr_base` + `--static_camera` + `WiLoR-mini` (`1.33 cm` end-to-end drift / `1.91 cm` ankle-Y span on Thrust; `0.13 cm` drift on Leap Slam; upstream uses non-commercial SMPL-H / MANO / WiLoR / Ultralytics AGPL).
  - **Lightweight `RuntimeConfig` Isolation**: Overrides per-stage binaries and caches (`--tela-bin`, `--tela-models`, `--gpu-python`, `--blender-bin`, `--model-cache-root`) over subprocess boundaries so GPU VRAM is fully reclaimed between stages.
- **Tier 3 — Compute-Agnostic Topologies (Bottom Bar of Diagram)**: Neither Mode A nor Mode B is tied to a fixed host — override host binary/cache paths via `RuntimeConfig` and select backends in the `PipelineRecipe` to run across **`8 GB+` Local Consumer CUDA** (`tela` + `gem_soma`, zero OOM), **`16 GB+` (`flowhmr_wilor`)**, **`24 GB+` (ComfyUI `MiniMax-H3`)**, or **Colab cloud GPUs** (`tela` on Colab is not yet live-tested; T4 `sm_75` requires building `tela` from source), paired with cross-platform headless `Blender 5.2` (Windows / macOS / Linux); see [Which Mode & Hardware Path Should I Pick?](#which-mode--hardware-path-should-i-pick).
- **Input-Source Extension — Dual-Source Motion Loop (AI Video + Mixamo / Optical-Mocap FBX)**: Use Steps 2–7 (`retarget_motion.py`) to synthesize signature custom skills from AI video, and use `scripts/local/retarget_fbx.py` + declarative `SourceProfile` configs (`configs/source_profiles/mixamo_humanoid.json`) to batch-retarget Mixamo or commercial optical-mocap FBX clips for base locomotion and routine combat—with 30-bone finger retargeting, `CTRL-root → DEF-root` Root Motion extraction, stance-foot XY plant lock, unarmed Two-Bone IK, single-hand weapon carry, and two-handed Weapon IK. Both paths share a unified `ActionRecipe` schema, `StrategyRegistry` (extensible via `--plugin`), `RigProfile`, and `--anims-out` export contract with zero Auto-Rig Pro runtime dependency.

---

## 3D Extraction & Pose Benchmarks (`flowhmr_wilor` vs. `gem_soma` vs. `GVHMR`)

| Metric (Same 1080p Input Videos) | `GVHMR (-s)` + WiLoR *(Historical Baseline)* | **`flowhmr_wilor`** *(Research Default)* | **`gem_soma`** *(Commercial-Friendly)* |
|---|---|---|---|
| **License Tier** | `research_noncommercial` | `research_noncommercial` | `commercial_clean` *(declared; conditional on NVIDIA Open Model, Apache-2.0 & Meta SAM/DINOv3 terms)* |
| **Thrust** — Floor Drift (`floor_drift_cm`) / Span (`floor_span_cm`) | `—` / `9.72 cm` | **`1.33 cm`** / **`1.91 cm`** | `1.65 cm` / `4.30 cm` |
| **Thrust** — Slower-Ankle Speed Proxy (P95, FPS-normalized) | `~25.0 cm/s` *(hist. conv. from 1.04 cm/f @ 24 fps; unverified method)* | `12.55 cm/s` | **`10.44 cm/s`** *(-16.8% vs. FlowHMR)* |
| **Thrust** — 22-Joint Body Accel RMS (Pre-Denoise) | `—` *(9.44 mm/f² hist.)* | **`4.45 m/s²`** *(7.73 mm/f²)* | `9.01 m/s²` *(10.01 mm/f²)* |
| **Thrust** — Hand Validity (L / R) | `—` *(WiLoR, not re-logged on v3)* | `97.3% / 100.0%` *(conf > 0.5)* | `100.0% / 100.0%` *(geom)* |
| **Thrust** — Weapon Grip Lock Error (R / L) | `0.00 / 0.83 cm` *(init. release, `14c70f1`)* | `0.00 / 0.33 cm` *(hist. BYORig64)* | **`0.00 / 0.26 cm`** *(hist. BYORig64)* |
| **Leap Slam** — Landing Floor Drift (`floor_drift_cm`) | `4.39 cm` | **`0.13 cm`** | `7.64 cm` |
| **Leap Slam** — Slower-Ankle Speed Proxy (P95, FPS-normalized) | `—` | `37.98 cm/s` | **`26.33 cm/s`** *(-30.7% vs. FlowHMR)* |
| **Leap Slam** — 22-Joint Body Accel RMS (Pre-Denoise) | `—` *(9.06 mm/f² hist.)* | **`5.73 m/s²`** *(9.96 mm/f²)* | `10.14 m/s²` *(11.27 mm/f²)* |
| **Leap Slam** — Hand Validity (L / R) | `—` *(WiLoR, not re-logged on v3)* | `58.1% / 65.6%` *(conf > 0.5)* | `100.0% / 100.0%` *(geom)* |
| **Untuned Quality Gate & Recommended Use** | Superseded baseline (not bundled) | **Research / prototyping default**: pure-3D Leap Slam Motion Quality Gate **PASS** on BYORig64; Thrust misses wrist bound by `4°` | **Commercial shipping** (`--backend gem_soma --commercial-only`): untuned clips fail Biomechanics on Thrust (`min_chest=7.2 cm`) & Leap (`wb_R=85.3°`, `min_sole=-3.8 cm`) and benefit from per-clip tuning |

<details>
<summary>Expand Metric Definitions &amp; Provenance</summary>

- **Bundled 22-joint `CanonicalMotion v3` fixtures (`showcase/data/`)**: live Motion Recovery extraction metrics (`flowhmr_wilor` 24 fps, `gem_soma` 30 fps) and both telemetry charts below.
- **Historical Colab L4 20-joint capture + external `BYORig64` scorecards**: untuned `BYORig64` Motion Quality Gate / grip-lock cells for `flowhmr_wilor` and `gem_soma` plus the embedded keyframe sheets below (whose Thrust header displays the pre-22-joint `4.61 vs 9.22 m/s²` RMS; reproduction scope in [docs/EXTRACTION_BACKENDS.md](docs/EXTRACTION_BACKENDS.md#4-empirical-ab-benchmark-flowhmr_wilor-vs-gem_soma-on-jet-1080p-clips)).
- **Initial-release `GVHMR (-s)` baseline**: `showcase/data/benchmark_summary.json` stores the historical SMPL-22 height-span/drift and body-jitter metrics (`9.72 cm` Thrust span, `4.39 cm` Leap Slam landing drift, `9.44 / 9.06 mm/f²` jitter). The historical `1.04 cm/f @ 24 fps` (~25.0 cm/s, originally reported as “Planted Foot Skating (P95)” with unverified methodology vs. today's contact-free proxy) and initial grip-lock errors (`0.00 / 0.83 cm`, paired with FlowHMR's initial `0.00 / 0.39 cm`) come from the initial-release README table (`14c70f1`) and are distinct from the later external `BYORig64` comparison above.
- **Definitions**: `floor_drift_cm` is the absolute difference between start and end edge medians of the lower ankle's height (`floor_span_cm` is the full height range); the slower-ankle speed proxy takes the 95th percentile of the slower ankle's horizontal speed across frame intervals without classifying foot contact; hand validity counts binary geometry validity (`geom`) for `gem_soma` vs. detection confidence (`conf > 0.5`) for `WiLoR-mini`.

</details>

<br />

| Thrust · Keyframe A/B (`Historical BYORig64 retarget · 20-joint input`) | Leap Slam · Keyframe A/B (`Historical BYORig64 retarget · 20-joint input`) |
| :---: | :---: |
| ![Thrust Keyframe Comparison FlowHMR vs GEM-SOMA](showcase/charts/ab_keyframes_thrust_gem_vs_flowhmr.png) | ![Leap Slam Keyframe Comparison FlowHMR vs GEM-SOMA](showcase/charts/ab_keyframes_leap_slam_gem_vs_flowhmr.png) |

| Thrust · Backend Telemetry (`22-bone v3`) | Leap Slam · Backend Telemetry (`22-bone v3`) |
| :---: | :---: |
| ![Thrust Backend Telemetry](showcase/charts/telemetry_thrust_backends.png) | ![Leap Slam Backend Telemetry](showcase/charts/telemetry_leap_slam_backends.png) |

<details>
<summary>Expand Built-in Quality &amp; Retargeting Controls</summary>

The retargeting pipeline ships with FPS-invariant speed-adaptive zero-phase denoising (`denoise_mode: "adaptive"`), opt-in native foot-contact grounding (`use_foot_contact_grounding`), optional 2D weapon-axis priors (`extract_weapon_prior.py`), matched-camera `SourceCam` overlay QA, and declarative per-recipe `anchor_mode` / `clavicle_mode` over the 22-joint `CanonicalMotion v3` contract. See [docs/EXTRACTION_BACKENDS.md](docs/EXTRACTION_BACKENDS.md) and [docs/RETARGET_AND_IK.md](docs/RETARGET_AND_IK.md) for full ablation benchmarks, per-rig Motion Quality Gate matrices, and reproduction commands.

</details>

---

## Why BYOMocap?

BYOMocap builds on the open-source 3D vision ecosystem to deliver an end-to-end **virtual-actor, studio-free game-production workflow** tailored for indie developers and technical artists—**Your Own Mocap** built from three decoupled pillars (**Your Own Virtual Performer `Jet`** × **Your Own Generative Model & Compute** × **Your Own Character Rig**):

| Dimension | Traditional Real-Actor Capture | Conventional Video-to-FK Workflows | **BYOMocap Approach** |
|---|---|---|---|
| **Source Footage & Orchestration** | Requires human performers, cameras, and studio space | Assumes pre-recorded real-world video | **Dual-Mode ComfyUI E2E & Modular CLI**: **Jet** (virtual mocap actor v2) + pluggable `0.5×` slow-mo AI video (default open-source 33B `MiniMax-H3`, swappable for `Wan / etc.`) + streaming 1080p SPAN SR |
| **3D HMR (Motion Recovery)** | Optical / IMU hardware or multi-view calibration | Standard monocular estimators (can drift vertically on leaps/lunges) | **Pluggable 3D HMR**: declared `commercial_clean` **`GEM-SOMA`** (`SOMA-77` whole-body; on tested clips: `-17% to -31%` per-interval slower-ankle P95 speed proxy vs. `FlowHMR`, `100%` geometry-valid hands) or research-default **`FlowHMR (base_static)`** (`-80%` Thrust height span & `-97%` Leap Slam landing drift vs. `GVHMR`; optional `--checkpoint rl_smooth` or `--checkpoint both`, where the second pass adds `~+1.3 s` on cached Colab L4 features with `~26%` lower jitter on tested clips) |
| **Hand Fidelity** | Dedicated mocap gloves | Often omitted or degraded under arm/prop occlusion | **Dual-path hand recovery**: native `SOMA-77` whole-body hands (`GEM-SOMA`, `100%` binary geometry validity on tested clips, zero MANO) or **`WiLoR-mini (<=1280 + 3D Wrist ROI)`** (`hand_conf > 0.5` detection validity, fused via circular-mean world-yaw alignment with `FlowHMR`) |
| **Retargeting & QA** | Manual frame-by-frame DCC mocap cleanup | Direct FK bone copy (prone to foot skating / prop detachment) | **Two-Pass IK Retargeting & Weapon IK** (analytical Two-Bone IK / Foot IK + weapon rail) + automated **Motion Quality Gate** (biomechanical & gameplay checks) |
| **Runtime & Cost** | Specialized studio hardware | Often tied to a fixed local GPU or single-OS app | **Compute-agnostic from `8 GB` up**: **`8 GB+` Local Consumer CUDA** (`4m36s`–`5m04s` full 4-stage E2E via `tela` + `GEM-SOMA`, zero cloud cost), `16 GB+` CUDA / Colab T4 (`FlowHMR + WiLoR`), or `24 GB+` / Colab L4 (ComfyUI `MiniMax-H3`) + cross-platform headless Blender → decoupled glTF 2.0 |

### Which Mode & Hardware Path Should I Pick?

| Your Hardware / Goal | Recommended Path | Guide |
|---|---|---|
| **`8 GB`–`12 GB` Local CUDA Laptop/Desktop** *(commercial-friendly, zero cloud cost)* | **Mode B Declarative CLI**: `tela_minimax_h3` (INT8) + `SPAN` + `gem_soma --commercial-only` + Headless Blender | [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md) |
| **Transfer Real-World Video Motion onto `Jet`** | **Mode B `Ref2VA`** (`tela_ref2va_spectral_int8.json` + `PromptSpec`) → `SPAN` → `gem_soma` → Blender IK | [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md#4-reusable-tela-videopreset-modes-configsvideo_presets) |
| **Visual Node-Graph Editing (`24 GB+` Local or Colab L4)** | **Mode A Full ComfyUI E2E** (`ComfyUI/custom_nodes/BYOMocap`, `MiniMax-H3` + `BYOMocapExtract3D` + Blender) | [workflows/comfyui/README.md](workflows/comfyui/README.md) |
| **No Local CUDA GPU (Colab T4 / L4 + Any Laptop)** | Run Mode A or Mode B GPU stages on Colab (`--model-cache-root /content/drive/MyDrive/byomocap`) + local Blender | [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) |
| **Base Locomotion & Routine Combat (Mixamo / Optical FBX)** | **Source B** `scripts/local/retarget_fbx.py` (CPU-only headless Blender, zero GPU needed) | [docs/RETARGET_AND_IK.md](docs/RETARGET_AND_IK.md) |

---

## Quick Start

> **Important — No Model Weights or Character Assets Included**: This repository contains **zero** model weights, body-model `.npz` files, or proprietary character `.blend` meshes. Follow [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) to configure your environments and obtain upstream assets for your chosen 3D HMR backend: **`gem_soma` (commercial-friendly)** downloads public `nvidia/GEM-X` checkpoints (incl. bundled DINOv3 backbone & `ViTPose`), `nvidia/SOMA-X@v0.3.3` assets, and OpenMMLab `YOLOX-X HumanArt ONNX` — **zero SMPL-H / MANO / AGPL / gated HF token** (commercial use conditional on NVIDIA Open Model, Apache-2.0, and Meta SAM / DINOv3 terms); **`flowhmr_wilor` (research default)** uses `AMASS SMPL-H / MANO`, gated Meta `SAM 3D Body`, `FlowHMR`, `YOLO26m`, and `WiLoR-mini` (plus `ComfyUI`, `2xNomosUni SPAN`, and open-source `Comfy-Org/MiniMax-H3` or your chosen video generator).

### Mode B (Recommended for `8 GB+` Local CUDA) — Declarative One-Command CLI (`PipelineRecipe`)

Run all 4 stages (`tela` INT8 Video Gen → `1080p` SPAN SR → commercial-clean `GEM-SOMA` → Headless Blender 5.2 IK Retargeting & `60fps` `.glb` export) with zero ComfyUI dependency and resumable `--from-stage` / `--to-stage` checkpoints. See [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md) for the exact `tela` weight checklist and all 4 `VideoPreset` modes (`i2v`, `flf2v`, `ref2va`, `viggle_swap`):

```bash
# 0. One-time core environment setup (installs PyYAML & CLI deps):
uv sync

# 1. CPU-only dry run (zero GPU or model weights needed) — validates recipe & compiles PromptSpec:
uv run --no-sync python scripts/local/run_pipeline.py \
  --recipe configs/examples/tela_thrust_gemsoma.example.yaml \
  --dry-run --summary-json outputs/tela_thrust_gemsoma/dry_run_summary.json

# 2. Live 4-stage execution on any 8 GB+ CUDA GPU (override local/cloud runtime paths via CLI flags):
uv run --no-sync python scripts/local/run_pipeline.py \
  --recipe configs/examples/tela_thrust_gemsoma.example.yaml \
  --tela-bin /path/to/tela \
  --tela-models /path/to/tela_models \
  --gpu-python /path/to/.venv-gpu/bin/python \
  --blender-bin /path/to/blender \
  --model-cache-root /path/to/byomocap_cache_parent \
  --work-dir /path/to/persistent_work_dir \
  --summary-json outputs/tela_thrust_gemsoma/run_summary.json
```

---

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

- **Pattern A — Single-Stage I2V (Steps 2–7, e.g. Staff Thrust)**: Submit [`workflows/comfyui/byomocap_full_e2e_minimax_h3_api.json`](workflows/comfyui/byomocap_full_e2e_minimax_h3_api.json) (live-verified in `13m55s` on Colab L4; defaults to `blend_in="AUTO_TEST_RIG"`—a minimal MIT procedural smoke-test rig; when swapping in your calibrated production character `.blend`, also select its matching `rig_profile` for full Biomechanics validation).
- **Pattern B — Two-Stage FLF2V + Seamless Splice (Steps 2–7, e.g. Leap Slam)**: Copy `showcase/keyframes/leap_slam_key_{a_launch,b_apex,c_impact}.png` into `ComfyUI/input/` and submit [`workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json`](workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json) (live-verified in `26m01s` ComfyUI graph on Colab L4: `MiniMax-H3` `length=57/41` decoded `73f + 56f − 1f/seam = 128f` via `BYOMocapSpliceVideos`, `1.03 cm` floor drift, `weapon_lock PASS` `0.00/0.00 cm` on `blend_in="AUTO_TEST_RIG"`—when swapping in a calibrated production `.blend`, also select its matching `rig_profile` for full Biomechanics; `thrust_leap_slam.json` pairs Leap Slam with the `vertical_cleave` `QualityGateContract`).
- **Steps 3–7 Only (Bring Any Video / Generator)**: Submit [`workflows/comfyui/byomocap_steps3_to_7_api.json`](workflows/comfyui/byomocap_steps3_to_7_api.json) (`flowhmr_wilor`) or [`workflows/comfyui/byomocap_gem_soma_extract.json`](workflows/comfyui/byomocap_gem_soma_extract.json) (`gem_soma`, `--commercial-only`) pointing to any `720p+` slow-motion clip.
- **Automated Colab L4 E2E Runner**: Use `scripts/colab/run_comfyui_e2e_verify.py` (`--mode single_i2v` or `--mode flf2v_2stage`; see `--help`) for unattended Colab setup, ComfyUI execution, Motion Quality Gate scorecard output, and tarball bundling. See [`workflows/comfyui/README.md`](workflows/comfyui/README.md) for all 8 node schemas and per-node `python_exe` / `blender_exe` isolation options.

---

### Mode B (Atomic Step-by-Step CLI, Steps 1–7)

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

# Option B — Research-default FlowHMR + WiLoR-mini GPU stack (pulls AGPL ultralytics & CC-BY-NC-ND wilor-mini;
# upstream SAM 3D Body requires torch.jit.load, which PyTorch 2.16+ removed):
# uv sync --extra gpu --no-install-package torch --no-install-package torchvision
# uv pip install --python .venv --torch-backend=auto "torch>=2.5,<2.16" "torchvision>=0.20,<0.30"
# uv pip install --python .venv --no-deps "wilor-mini @ git+https://github.com/warmshao/WiLoR-mini.git"
```
   Obtain the 3D HMR models for your chosen backend (`nvidia/GEM-X` + `SOMA-X@v0.3.3` + `YOLOX-X HumanArt ONNX` for commercial-friendly `gem_soma`, or `AMASS SMPL-H / MANO` + `SAM 3D Body` + `FlowHMR` + `YOLO26m` for research-default `flowhmr_wilor`). See [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) for local GPU and Colab Drive paths.
3. **If Running on Colab — Cache 3D HMR & SPAN SR Models to Google Drive (Optional, One-Time, Zero GPU Quota)**:
   Mount Google Drive natively on the Colab VM (`drive.mount('/content/drive')` in a notebook or `colab drivemount -s <session>` from your workstation), create `/content/drive/MyDrive/byomocap` once on first run, and run the prefetcher inside that mounted Colab VM. The legacy headless `rclone` cache path has been retired—do not use `rclone` on Colab (`googlecolab/google-colab-cli#364`); see [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md).
```bash
# Run inside the mounted Colab VM (default caches FlowHMR + SPAN SR;
# pass --backend gem_soma for commercial-friendly GEM-SOMA + SPAN SR only, or --backend all for both):
mkdir -p /content/drive/MyDrive/byomocap
python3 scripts/colab/cache_models_to_drive.py \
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
# Segment 1 (Key-A -> Key-B) & Segment 2 (Key-B -> Key-C)
uv run --no-sync python scripts/colab/run_minimax_h3_video.py \
  --comfy-python /path/to/comfyui-venv/bin/python \
  --start-image showcase/keyframes/leap_slam_key_a_launch.png \
  --end-image showcase/keyframes/leap_slam_key_b_apex.png \
  --prompt "<Segment 1 launch-to-apex prompt>" --out-mp4 seg1.mp4 --length 57 --seed 42
uv run --no-sync python scripts/colab/run_minimax_h3_video.py \
  --comfy-python /path/to/comfyui-venv/bin/python \
  --start-image showcase/keyframes/leap_slam_key_b_apex.png \
  --end-image showcase/keyframes/leap_slam_key_c_impact.png \
  --prompt "<Segment 2 apex-to-impact prompt>" --out-mp4 seg2.mp4 --length 41 --seed 43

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

# Smooth flat-ground moves (also exports RL-smoothed checkpoint in ~+1.3s for comparison; or use `--checkpoint rl_smooth` alone):
uv run --no-sync python scripts/colab/run_flowhmr_extract.py \
  --video clip_1080p.mp4 \
  --tag my_block \
  --checkpoint both \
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

#### Step 7 — Headless Blender IK Retargeting, Weapon IK, QA & Decoupled glTF 2.0 Export
```bash
# Don't have a rigged .blend yet? Generate an MIT-licensed procedural test rig first:
# blender -b --factory-startup --python-exit-code 1 --python scripts/local/generate_test_rig.py -- --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json --out test_rig.blend

# Recommended SSOT export: animation-only .glb (0 meshes, pure DEF-* NLA clips at configured scene FPS, default 60fps).
# Character geometry/materials stay owned by BYORig; pass --export-glb-dir instead if you need both files.
# Add --strict-quality-gate in CI to abort before overwriting .glb/.blend if any clip fails Motion Quality Gate.
# (For a production 64-bone BYORig rig, pass its BYORig-emitted rig_profile.json or biped_byorig_staff.example.json.)
# (Bundled polearm recipes use polearm:* strategies/modifiers via --plugin scripts/examples/polearm_combat_plugin.py.)
#
# Option B (FlowHMR + WiLoR from Steps 4–6 — `staff_light_thrust` is verified --strict-quality-gate PASS on TestRig54):
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_motion.py -- \
  --blend-in test_rig.blend \
  --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config configs/examples/thrust_leap_slam.json \
  --action-filter staff_light_thrust \
  --npz-override my_thrust_fullbody.npz \
  --blend-out output_animated.blend \
  --save \
  --strict-quality-gate \
  --anims-out ./exported_glbs/anim_hero_combat.glb

# Option A (GEM-SOMA from Step 4, skipping Steps 5–6):
# Note: GEM-SOMA example clips and FlowHMR Leap Slam are tuned for a full BYORig64 production rig and exceed
# TestRig54's Biomechanics wrist-bend threshold; omit --strict-quality-gate when smoke-testing them on TestRig54, or swap in a
# calibrated BYORig64 .blend + matching RigProfile.
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_motion.py -- \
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
# from configs/examples/fbx_locomotion_combat.example.json; pass --strict-quality-gate to gate export):
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config path/to/your_fbx_recipe.json \
  --strict-quality-gate \
  --anims-out ./exported_glbs/anim_hero_pack.glb
```

---

## Downstream Engine Contract (Recommended `BYORig` + Godot 4 Handoff)

To keep each pipeline responsible for one asset type (Single Source of Truth), separate static/rigged geometry from motion libraries across the two sister pipelines. The table below describes a recommended handoff convention when pairing **BYOMocap** with **[BYORig](https://github.com/aigengame/BYORig)** and Godot 4 (not a mandatory constraint for Mixamo, Rigify, Unreal, or Unity workflows):

| Pipeline / Layer | Sole Ownership (SSOT) | Recommended Output (`snake_case`) |
|---|---|---|
| **[BYORig](https://github.com/aigengame/BYORig)** | Character/creature meshes, PBR materials, `DEF-*` rig, weapons & props | `chr_<name>_base.glb`, `wpn_<name>.glb`, `--rig-profile` JSON |
| **BYOMocap** (this repo) | Video → 3D motion recovery, dual-source IK Retargeting (AI video & FBX / Mixamo) with Weapon IK, skeleton-only clips (default 60 FPS) | `anim_<name>_<set>.glb` (via `--anims-out`, `0` meshes) |
| **Game Engine (Godot 4)** | Scene composition, `BoneAttachment3D` weapon attachment, `AnimationPlayer` / `AnimationTree` | Imports `anim_*.glb` as standalone `AnimationLibrary` (`.res`) |

### Godot 4 `AnimationLibrary` Import Guidelines
- **Import As `Animation Library` (`.res`)**: Set `anim_*.glb` to `Import As: Animation Library` (`importer="animation_library"`, `animation/fps=60`) so iterating combat moves never requires reimporting `chr_*_base.glb`.
- **Keep `SkeletonProfileHumanoid` Retargeting OFF for Same-Rig Exports**: `BYOMocap` performs closed-loop IK retargeting directly onto your target rig's `DEF-*` skeleton in Blender. Enabling Godot's 56-bone `SkeletonProfileHumanoid` retargeter on a rig with auxiliary twist/helper bones (for example, a 64-bone `BYORig` Pure-LBS rig containing `DEF-forearm_twist.01/.02`, `DEF-upper_arm_twist.01`, `DEF-shoulder_helper`, `DEF-elbow_helper`, which are not present in `generate_test_rig.py`'s 54-bone smoke-test rig) or a 6-DOF weapon bone (`DEF-weapon_root`) rewrites primary bone rest spaces while leaving unmapped bones behind—causing arm twist artifacts or weapon drift. Use direct same-skeleton `AnimationLibrary` loading for `BYOMocap` clips, and reserve `BoneMap` / `SkeletonProfileHumanoid` for optional third-party external animations.
- **Export Modes**: `--anims-out <file.glb>` (recommended CLI mode) exports only the animation `.glb` and is mutually exclusive with `--export-glb-dir <dir>`. Passing `--export-glb-dir <dir>` (also used by `BYOMocapBlenderIKRetarget`) exports both `character_model.glb` and `character_anims.glb`, or custom single-segment filenames configured via `"export_names": {"model": ..., "anims": ...}` in your `--rig-profile` JSON (e.g., emitted by `BYORig` or adapted from `configs/rig_profiles/*.json`; see [docs/RETARGET_AND_IK.md](docs/RETARGET_AND_IK.md)).

---

## Roadmap
- [x] **ComfyUI Video Production Workflows (Steps 2–3)**: Generator-agnostic video wiring contract + deterministic `2xNomosUni SPAN` 1080p super-resolution ([`workflows/comfyui/`](workflows/comfyui/README.md)).
- [x] **End-to-End ComfyUI Custom Node Wrapper (Steps 2–7)**: Dual-mode subprocess-isolated `BYOMocap` Custom Nodes (`comfyui_nodes/`) + live-verified Colab L4 E2E workflows with open-source 33B MiniMax-H3 ([`workflows/comfyui/README.md`](workflows/comfyui/README.md)).
- [x] **Dual-Source Motion Loop (AI Video + Mixamo / Commercial Optical-Mocap FBX)**: Headless project-agnostic `scripts/local/retarget_fbx.py` + declarative `configs/source_profiles/mixamo_humanoid.json` with 30-bone fingers, Root Motion extraction, stance-foot plant lock, and unarmed/armed IK ([`docs/RETARGET_AND_IK.md`](docs/RETARGET_AND_IK.md)).
- [x] **Pluggable 3D HMR Backends & Commercial-Friendly Path**: Decoupled `ExtractionBackendRegistry` + `CanonicalMotion v3` contract with live Colab L4-verified `GEM-SOMA` (NVIDIA `GEM-X` + `SOMA-X 0.3.3`, zero SMPL/MANO/AGPL), `BYOMocapExtract3D` ComfyUI node, and FPS-normalized A/B benchmarks ([`docs/EXTRACTION_BACKENDS.md`](docs/EXTRACTION_BACKENDS.md)).
- [x] **Pure-Stdlib Contract SSOT & Clean Core/Example Boundaries**: Frozen `@dataclass` SSOT (`scripts/local/contract_schemas.py`), Three-Category Numeric Change Boundaries enforced via full-repo zero-bare-magic-numbers & core-to-example AST guards, generic policy/rig templates cleanly separated from combat `--plugin` examples, and 45° A-pose `TestRig54` ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#4-pure-stdlib-contract-ssot-numeric-change-boundaries--pre-v10-breaking-changes)).
- [x] **8 GB+ Local Consumer CUDA Mode B CLI, Pluggable Video Backends & Declarative `PromptSpec`**: `VideoBackendRegistry` (`tela_minimax_h3` with 4 hardware-agnostic `VideoPreset` modes: `i2v`, `flf2v`, `ref2va`, `viggle_swap`), `PromptFormatterRegistry` (`minimax_h3_fl2va`, `minimax_h3_ref2va`, `plain_timeline`), resumable 4-stage `PipelineRecipe` + `RuntimeConfig` (`scripts/local/run_pipeline.py`), and live 8 GB RTX 4060 verification across I2V (`4m36s`, 4 stages), 2-stage FLF2V (`8m20s`, Stages 1–3), and Ref2VA (`~5m04s`, 4 stages) ([`docs/CLI_PIPELINE.md`](docs/CLI_PIPELINE.md)).
- [ ] **Expanded Target Rig Profiles**: Full IK Retargeting & Weapon IK production-tested target profiles for native Auto-Rig Pro, Rigify, Unreal Mannequin (UE5), and Unity Humanoid in addition to verified `CTRL+DEF` / BYORig rigs.

---

## Documentation
- [Mode B Declarative CLI Pipeline & 8 GB Local CUDA Guide](docs/CLI_PIPELINE.md)
- [Case Study: 360° Pole-Spin Kick on an 8 GB GPU](docs/CASE_STUDY_POLE_SPIN.md)
- [Domain Glossary & Ubiquitous Language](CONTEXT.md)
- [Pipeline Architecture & Empirical A/B Findings](docs/ARCHITECTURE.md)
- [Pluggable 3D Extraction Backends & Commercial Licensing Audit](docs/EXTRACTION_BACKENDS.md)
- [Environment Setup & Model Downloads (Step 1)](docs/MODEL_DOWNLOADS.md)
- [AI Slow-Motion Video Generation Guide (Step 2 — ComfyUI / CLI / tela)](docs/VIDEO_GEN_GUIDE.md)
- [ComfyUI Orchestration Workflows](workflows/comfyui/README.md)
- [Jet — Virtual Mocap Actor v2 Visual Specification](docs/JET_SPEC.md)
- [IK Retargeting, Weapon IK & Rig Profiles](docs/RETARGET_AND_IK.md)
- [Third-Party Licenses & Compliance Notice](THIRD_PARTY_LICENSES.md)

## License
Released under the [MIT License](LICENSE). All upstream models and body models remain subject to their respective licenses — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
