# Case Study: 360° Pole-Spin Kick on an 8 GB GPU — End-to-End Engineering Post-Mortem

**English** | [简体中文](CASE_STUDY_POLE_SPIN_zh-CN.md) | **[Interactive Showcase](https://aigengame.xyz/byomocap/)** | **[8 GB Local CLI Guide](CLI_PIPELINE.md)**

![8-Frame Progression Storyboard — Continuous One-Take Bullet-Time Combat](../showcase/charts/story_polespin_onetake_8f.jpg)

- **Videos in `showcase/videos/`**:
  - [60fps One-Take Combat Render (`5.08 s`)](../showcase/videos/combat_polespin_onetake.mp4)
  - [3-Act Pipeline Breakdown (`8.2 s`: Upstream 3D Previs → BYOMocap Stages 1–4 → Downstream Montage & Physics)](../showcase/videos/breakdown_polespin_pipeline.mp4)
  - [Stages 1–4 Synchronized Retarget Side-by-Side (`Jet v2` 1080p vs. `0.00 cm` Weapon IK)](../showcase/videos/sidebyside_polespin_retarget.mp4)

---

## 1. Problem Statement and Scope Boundaries

For standard locomotion, `scripts/local/retarget_fbx.py` retargets optical-mocap FBX clips quickly. Bottlenecks appear on custom martial-arts combat moves. A horizontal pole spin with alternating `360°` side-kicks is absent from stock animation packs. Keyframing it by hand takes days.

On an **8 GB consumer GPU**, monocular video-to-3D capture faces four failure modes on this move:
1. **Continuous `360°` self-occlusion**: limbs cross in front of and behind the torso throughout the orbit.
2. **Closed-chain two-handed contact**: both hands must hold fixed grips on a rigid planted staff without vertical sliding or head clipping.
3. **Anti-phase kick articulation**: one leg must extend straight while the opposite leg chambers tightly.
4. **Multi-revolution choreography**: game combat requires crisp entry/exit stances, multi-revolution kick cadence, crowd impacts, and readable camerawork.

### Architectural Ownership Across Stages

This case study shows how BYOMocap handles closed-chain aerial combat across core stages, `--plugin` modifiers, and downstream Blender choreography. Issue `#116` earlier evaluated `73f` `Leap Slam` controllability with three decoupled stills (`8.00 GiB` Stage 1 peak VRAM). This `107f` showcase pairs Pattern D (`Previs-Guided Ref2VA`) with core `world_axis` / `yaw_align_mode` Stage 4 retargeting and external Blender montage scripts. A core `TestRig54` Pattern D example recipe ([`tela_pattern_d_previs.example.yaml`](../configs/examples/tela_pattern_d_previs.example.yaml)) and Stage 4 config ([`polespin_world_axis_gem_soma.example.json`](../configs/examples/polespin_world_axis_gem_soma.example.json)) are bundled under `configs/examples/`, while the external `--plugin` and downstream montage scripts remain external. Because the empirical showcase run used `BYORig64` with that external plugin, [CLI_PIPELINE.md](CLI_PIPELINE.md#7-verified-empirical-8-gb-local-cuda-benchmarks) lists only bundled live-verified benchmarks.

| Layer | Ownership | Mechanism & Status |
|---|---|---|
| **Upstream Motion Guide** *(Blender)* | Static camera geometry, `107f` `0.5×` slow-motion timing, anti-phase kick rhythm, and 3 `Jet v2` reference images | Bundled `107f @ 24 fps` `3D Previs` clip ([`previs_polespin_107f.mp4`](../showcase/videos/previs_polespin_107f.mp4)) + [`proxy_actor_v2_turnaround_3view.png`](../showcase/actor_ref/proxy_actor_v2_turnaround_3view.png) + frame-`0` ([`polespin_start_anchor_v2.jpg`](../showcase/keyframes/polespin_start_anchor_v2.jpg)) / frame-`106` ([`polespin_end_anchor_v2.jpg`](../showcase/keyframes/polespin_end_anchor_v2.jpg)) anchors |
| **Stages 1–3 (Core)** *(This Repo, MIT)* | `Video Production Domain` → `Motion Recovery Domain` on an **8 GB consumer CUDA GPU** | `PipelineRecipe` & `PromptSpec` (`minimax_h3_ref2va`, `frames: 107`, `pins: "none,0,106"`) → `tela_minimax_h3` INT8 `Ref2VA` → `2xNomosUni` `1080p SPAN` → `GEM-SOMA` (`CanonicalMotion v3`) |
| **Stage 4 (Core + `--plugin`)** | `Retargeting Domain` in headless Blender 5.2 | Core `weapon-2hand` grip solver (`hand_sep: 0.52`, `yaw_align_mode: "auto"`, `weapon_strategy: "world_axis"`, `Motion Quality Gate`, `.glb` export) + **external `--plugin` `StrategyPlugin`** (`stylized:airborne_leg_contrast`) |
| **Downstream Scene Composition** *(External Blender Scripts)* | Combo assembly, rigid-body encounter physics, and virtual camera over exported `.glb` / `.blend` tracks | `216f` (`60fps`) 2-revolution 8-kick timeline assembly (`action montage`) & root/yaw curve remapping (`motion warping`), 14-ragdoll collision simulation, and bullet-time camera |

> **Asset Policy**: Zero proprietary character `.blend` or `.glb` meshes are distributed in this repository.

---

## 2. Upstream 3D Previs: Single-Revolution Slow-Motion Guide

Here, **3D previs** means a rough 3D block-mannequin animation rendered as a motion guide for `Ref2VA`. Early iterations exposed two failure modes:
1. Pinning four intermediate keyframes over-constrained the generator. The background popped on frame 3, and airborne kicks floated stiffly.
2. Packing two fast revolutions and 6–8 kicks into ~100 video frames blurred the legs and caused three-legged hallucinations.

Separating responsibilities resolved both problems:
- **3D previs controls**: static camera geometry, spatial framing, takeoff/airborne/landing frame counts, and anti-phase leg timing.
- **3D previs omits**: anatomical muscle tension and cloth/secondary motion, which `Ref2VA` synthesizes onto `Jet v2`.

Verified previs settings:
- **Frame cadence (`17k + 5`)**: `107` frames at `24 fps` (`17 × 6 + 5`, matching `H3_TELA_FRAME_MIN = 5` and `H3_TELA_FRAME_STRIDE = 17` in `scripts/local/contract_schemas.py`).
- **Camera geometry**: `45 mm` lens (`36 mm` sensor) at `[0.0, -6.20, 2.75]` looking at `[0.0, 0.0, 1.05]`. That placement gives a `15.3°` downward elevation (labeled `12deg` in the early preset name).
- **Closed `360°` turn**: orbital azimuth sweeps from `-30°` to `+330°` across all `107` frames. Adding a `+30°` local standing yaw offset (`stand_yaw_deg: 30.0`) aligns the actor to `0.0°` camera-facing yaw on both `f000` and `f106`.
- **Airborne spin rate & kick budget**: coil and launch cover `30°` (`f0..15`), airborne spin covers `322°` across `76` frames (`f15..91`, `4.24°/frame`), and landing covers `8°` (`f91..106`). Four alternating kicks divide those `76` airborne frames into **`19.0` frames (`0.79 s @ 24 fps`) per kick**.

---

## 3. Stages 1–2 (`Video Production Domain`): `PromptSpec`, Keyframe Anchors & 8 GB `Ref2VA`

Loose garments and headwear hide joint centers from monocular 3D extractors. BYOMocap captures performance footage on **`Jet` (`v2` spec, [docs/JET_SPEC.md](JET_SPEC.md))** with 10 cyan joint bands, bare hands, and an orange-tipped rigid staff.

### `PipelineRecipe` Video Settings (`frames: 107`, `pins: "none,0,106"`)

Because `tela_ref2va_spectral_int8.json` defaults to `73` frames, pinning frame `106` requires setting `frames: 107` explicitly:

```yaml
video_gen:
  backend: "tela_minimax_h3"
  mode: "ref2va"
  preset: "configs/video_presets/tela_ref2va_spectral_int8.json"
  refs:
    - "showcase/actor_ref/proxy_actor_v2_turnaround_3view.png"
    - "showcase/keyframes/polespin_start_anchor_v2.jpg"
    - "showcase/keyframes/polespin_end_anchor_v2.jpg"
    - "showcase/videos/previs_polespin_107f.mp4"
  pins: "none,0,106"
  frames: 107
  seed: 42
```

*(See [`configs/examples/tela_pattern_d_previs.example.yaml`](../configs/examples/tela_pattern_d_previs.example.yaml) for the complete bundled `PipelineRecipe` with inline `prompt_spec`. Issue `#116` Phase 1b avoided pose keyframes by combining three decoupled identity, studio, and prop stills. This showcase run instead pinned start and landing pose anchors to `f000` and `f106` alongside the 3-view sheet.)*

`PromptFormatter` (`minimax_h3_ref2va`) compiled the `PromptSpec` YAML for `tela` on the 8 GB GPU. Stage 2 then upscaled the `720p` output to `1920×1080` via `2xNomosUni SPAN` (`crf: 15`).

### Why Capture One Slow-Motion Revolution Instead of a Full Combo?

Across six earlier attempts (`v1`–`v6`), generating the full two-revolution combo in one video pass created a three-way tradeoff:
- High spin speed produced extra-limb artifacts and chest-to-back staff jumps.
- `0.5×` slow motion preserved limb geometry, but lacked combat speed when played directly.
- Changing startup or landing stances required regenerating the entire video clip.

In `v7`, `Ref2VA` generated **one occlusion-stable `0.5×` revolution (`107f` 2D reference video)**. Multi-revolution cadence and combat stances moved to deterministic 3D editing in Stage 6.

---

## 4. Stage 3 (`Motion Recovery Domain`): `GEM-SOMA` Telemetry Record

`scripts/local/run_extract.py --backend gem_soma --commercial-only` recovered 77 whole-body and hand joints (`somaskel77`) in static-camera mode and wrote a 22-joint **`CanonicalMotion v3`** `.npz` clip.

Stages 1–4 ran on the same 8 GB RTX 4060 Laptop GPU without separate Stage 1, 2, or 4 timing logs. Recorded Stage 3 fields from `neo_polespin_v7_gem_soma_meta.json`:
- **Schema & tier**: `somaskel77`, `schema_version: "3.0"`, `license_tier: "commercial_clean"` (subject to upstream terms in [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md))
- **Resampled length**: `T = 134` frames at `30.0 fps`
- **Peak GPU VRAM**: **`5.58 GiB`**
- **Stage 3 runtime**: `113.17 s` inference / **`135.68 s` total**
- **Hand geometry validity (L / R)**: **`100.0% / 100.0%`** (`hand_valid_ratio_L: 1.0`, `hand_valid_ratio_R: 1.0`)

---

## 5. Stage 4 (`Retargeting Domain`): Solver Configuration, `world_axis` & Scorecard

Retargeting a horizontal pole spin onto the 64-bone `Pure-LBS` target rig (`BYORig64`) with generic upright settings produced four defects:
1. **180° heading flip** between `Jet` and the target rig during horizontal torso pitch.
2. **Vertical pole slide** down the shaft followed by an upward snap.
3. **Shaft-through-head clipping** at mid-orbit angles.
4. **Drifting hand separation** along the rigid staff.

### Core `Weapon IK`, `world_axis` Strategy & `--plugin` Division

Unlike wrist-derived built-in strategies (`wrist_diff` and `planar_fit`), `world_axis` locks the weapon shaft to a fixed world-space axis while `yaw_align_mode` aligns full-turn clips from their opening stance. The `v7` showcase run below motivated upstreaming both capabilities into `retarget_motion.py` core. That showcase run also paired them with an external `--plugin` posture modifier:

- **Defect 1 (180° heading flip) — Core `yaw_align_mode: "auto"`**: `ActionRecipe` option (default `"auto"`) that detects full-turn unwrapped heading spans (`>= 120°`) and aligns initial pelvis/torso facing to the opening `min(3, T)` frames before horizontal pitch begins.
- **Defects 2 & 3 (slide & clipping) — Core `weapon_strategy: "world_axis"`**: Built-in `retarget_motion.py` strategy configured via `strategy_params` (`axis_world: [0.0, 0.0, 1.0]`, `anchor_xy_mode: "start_midpoint"`, `anchor_z_mode: "floor_contact"`, `min_body_clearance_m: 0.22`) to lock the shaft in world space, shift the character root as needed, and search for torso/head clearance `>= 0.22 m` (emitting a warning with the action name and achieved clearance if the solver does not find a position meeting `min_body_clearance_m`).
- **Defect 4 (grip drift) — Core `Weapon IK`**: Core `weapon-2hand` solver (`hand_sep: 0.52`), which achieved `0.00 / 0.00 cm` grip error in the recorded `v7` showcase scorecard below.
- **Leg contrast & knee clearance — External `--plugin` `StrategyPlugin`**: `stylized_limb_contrast_plugin.py` registered posture modifier `stylized:airborne_leg_contrast`. In airborne frames, it straightens the kicking knee (`~2.5°`), chambers the opposite leg horizontally, and keeps `>= 0.21 m` knee-to-shaft clearance.
- **1:1 intermediate frame count (`target_frames: 107`)**: A default `60 fps` export of a `4.42 s` clip produces `~265` frames. Setting `target_frames: 107` exported `107` frames tagged at `60 fps` (`1.77 s`, `2.5×` faster playback) so Stage 6 could remap source frame indices 1:1.

### Motion Quality Gate Scorecard

Verbatim `byomocap_v7_quality_scorecard.json` from `validate_motion.py` (default `weapon_2hand` `QualityGateContract`):

```json
{
  "action": "staff_skill_neo_polespin_v7_styled",
  "contract": "weapon_2hand",
  "frames": [1, 107],
  "fps": 60.0,
  "gameplay_contract": {
    "pass": true,
    "sweep_az_span_deg": 0.0,
    "min_req_az_deg": 0.0,
    "max_active_elev_deg": 90.0,
    "max_req_elev_deg": 90.0,
    "peak_angvel_dps": 0.0,
    "min_req_angvel_dps": 0.0,
    "max_tip_forward_m": 0.53
  },
  "biomechanics": {
    "pass": false,
    "max_wb_R_deg": 44.2,
    "max_wb_L_deg": 66.6,
    "max_tw_R_deg": 110.4,
    "max_tw_L_deg": 55.8,
    "min_chest_cm": 21.2,
    "min_sole_cm": -2.7
  },
  "weapon_lock": {
    "pass": true,
    "max_ge_R_cm": 0.0,
    "max_ge_L_cm": 0.0,
    "mean_hand_sep_cm": 52.0
  },
  "overall_pass": false
}
```

How to read these three pillars (see [docs/RETARGET_AND_IK.md](RETARGET_AND_IK.md#4-motion-quality-gate-automated-validator-scriptslocalvalidate_motionpy)):
- **`weapon_lock: PASS`**: Right and left radial grip errors stayed at **`0.00 cm / 0.00 cm`** across all `107` frames (`52.0 cm` mean separation vs. `1.2 cm` limit).
- **`biomechanics: FAIL`**: Three upright-default limits failed. Wrist bends hit **`66.6°`** left and **`44.2°`** right (`> 35.0°` limit), and minimum sole height reached **`-2.7 cm`** (`< -2.0 cm` limit). Forearm twists (`110.4°` right, `55.8°` left) are report-only diagnostic metrics with no pass/fail limit.
- **`gameplay_contract: PASS` (uninformative here)**: The baseline `weapon_2hand` contract sets `min_req_az_deg = 0.0°`, `min_req_angvel_dps = 0.0`, and `max_req_elev_deg = 90.0°`. It therefore imposes almost no constraint on a stationary vertical pole (`90.0°` elevation, `0.0°` weapon sweep).

The recipe ran with `strict_quality_gate: false` to export the raw `.glb` / `.blend` clip, leaving stance grounding to Stage 6.

---

## 6. Downstream Blender Composition: Action Montage, 14-Ragdoll Physics & Camera

Separate declarative Blender Python scripts consumed the Stage 4 `.blend` / `.glb` tracks without regenerating AI video:

1. **Action montage and motion warping (`216` frames, `3.60 s @ 60 fps`)**:
   - Here, **action montage** means timeline slicing and clip assembly, and **motion warping** means remapping root timing and orbital yaw curves.
   - Frames `54.6–60.0` (`5.4` frames) of the `107`-frame Stage 4 clip bracket one half-cycle. It spans Pose A (`54.6–56.0`), leg swap (`56.0–58.0`), and Pose B (`58.0–60.0`). The montage script ping-ponged and time-warped that slice across **8 alternating kicks** and **2.0 counter-clockwise revolutions**, landing at `0.0°` camera-facing yaw.
   - Entry choreography adds a horse stance, a two-beat invite gesture, and a 3-phase staff plant (`6f` lift, `15f` coil, `4f` slam). The slam drives the staff tip **`0.24 m` into the ground** (`plant_depth_m: 0.24`), forming a cracked crater (`0.28 m` rim radius).
   - During the spin, procedural mid-shaft deformation flexes the pole up to `0.105 m`. The final landing pose does **not** reuse the vertical-pole landing stance from the AI reference video (`f106`, [`polespin_end_anchor_v2.jpg`](../showcase/keyframes/polespin_end_anchor_v2.jpg)). Instead, for combat performance readability, Blender 3D editing pulls the staff from the ground and transitions into a **two-handed diagonal defensive staff guard** (`26°` diagonal angle, `0.72 m` hand separation). This illustrates the complementary value of AI video capture and 3D skeletal editing: AI video supplies organic airborne momentum, while deterministic 3D editing reshapes entry and exit stances without regenerating video.
2. **Swept Hitbox/Hurtbox collision and 14-ragdoll physics**:
   - The combat script spawned **14 articulated ragdoll opponents** (`12` ring grunts from `enemy_count: 12` plus `2` `featured_slots` camera-flyby rushers). Each `75 kg` opponent uses `11` Bullet 6-DOF rigid-body segments (**`14 × 11 = 154` rigid-body segments** in total).
   - Sprint start frames were back-solved from each kick's sweep azimuth (`2.25–3.00 m/s` ring grunts, `3.75–3.95 m/s` flyby rushers) under 4-substep swept Hitbox/Hurtbox detection.
   - Across the slow-motion window (`f107..156`), all **154 rigid-body segments** were baked to continuous quaternion F-curves with live Bullet stepping disabled. That bake eliminated `20 fps` integer-frame cache stutter during `1/3×` sub-frame motion blur.
3. **Continuous one-take bullet-time camera (`305` frames, `5.08 s @ 60 fps`)**:
   - One virtual camera orbits the staff pivot in subject-locked polar coordinates (`yaw(w) = θ(w) + π`, pitch clamped to `[-18.0°, -16.6°]`, `roll = 0°`).
   - Dive-in starts at **`90°` of character spin (`f111 = 88.8°`)**. A `C²` **`1.0× → 0.15× → 0.333×`** speed dip stretches `9` source frames (`90°–180°`) into `39` output frames.
   - From **`180°–360°`**, the `22 mm` lens tracks between the kicking feet (`0.24×` hit micro-dwell), then pulls back to the final wide guard.

---

## 7. Engineering Takeaways

1. **Match generator frame grids (`17k + 5` for `tela` MiniMax-H3) and budget enough slow-motion frames (`19f/kick` here) for high-speed limb swaps.**
2. **Combine AI video capture with deterministic 3D editing**: use `Ref2VA` + `GEM-SOMA` to capture one clean airborne cycle, then author multi-revolution speed ramps, entry gestures, and custom landing guards (such as the diagonal defensive staff stance) directly in 3D skeletal space without re-rolling video.
3. **Keep core solvers generic**: vertical-pole axis locking (`world_axis`) and stylized leg shaping (`--plugin`) layer onto `Weapon IK` without hardcoding move rules into core retargeting.
