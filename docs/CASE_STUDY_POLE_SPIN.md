# Case Study: 360° Pole-Spin Kick on an 8 GB GPU — End-to-End Engineering Post-Mortem

**English** | [简体中文](CASE_STUDY_POLE_SPIN_zh-CN.md) | **[Interactive Showcase](https://aigengame.xyz/byomocap/)** | **[8 GB Local CLI Guide](CLI_PIPELINE.md)**

![8-Frame Progression Storyboard — Continuous One-Take Bullet-Time Combat](../showcase/charts/story_polespin_onetake_8f.jpg)

- **Videos in `showcase/videos/`**:
  - [60fps One-Take Combat Render (`5.08 s`)](../showcase/videos/combat_polespin_onetake.mp4)
  - [3-Act Pipeline Breakdown (`8.2 s`: Upstream 3D Previs → BYOMocap Stages 1–4 → Downstream Montage & Physics)](../showcase/videos/breakdown_polespin_pipeline.mp4)
  - [Stages 1–4 Synchronized Retarget Side-by-Side (`Jet v2` 1080p vs. `0.00 cm` Weapon IK)](../showcase/videos/sidebyside_polespin_retarget.mp4)

---

## 1. Problem Statement & Scope Boundaries

For standard locomotion—walking, running, and dodging—retargeting optical-mocap FBX clips via `scripts/local/retarget_fbx.py` is fast and deterministic. Production bottlenecks appear on **signature martial-arts combat moves**: a horizontal human-flag pole-spin delivering alternating side-kicks across a `360°` surround does not exist in stock animation packs and takes days to keyframe manually.

For monocular video-to-3D motion capture on an **8 GB consumer GPU**, this move combines four compounding failure modes:
1. **Continuous `360°` self-occlusion**: limbs cross repeatedly in front of and behind the torso as the body orbits the vertical staff.
2. **Closed-chain two-handed contact**: both hands must hold fixed grips on a rigid planted pole; minor IK drift causes vertical pole sliding, drifting hand separation, or shaft-through-head clipping.
3. **High-frequency anti-phase kicks**: one leg must extend fully while the opposite leg chambers tightly, rather than floating in a static split.
4. **Multi-revolution combat choreography**: game combat needs crisp startup/landing framing, multi-revolution kick cadence, crowd impact timing, and readable camerawork.

### Explicit Architectural Scope Boundary

To keep responsibilities orthogonal, this production separates **upstream guide authoring**, **BYOMocap core (`Stages 1–4`, MIT)**, and **downstream Blender scene composition**:

| Layer | Ownership | Stages & Artifacts |
|---|---|---|
| **Upstream Guide Input** *(Blender)* | Locked camera geometry, `107f` `0.5×` slow-motion spin timing, anti-phase kick rhythm, and 3 `Jet v2` reference images | `3D Previs` guide video (`107f @ 24 fps`) + [`proxy_actor_v2_turnaround_3view.png`](../showcase/actor_ref/proxy_actor_v2_turnaround_3view.png) + frame-`0` / frame-`106` `Keyframe Anchors` |
| **BYOMocap Core (`Stages 1–4`)** *(This Repository, MIT)* | `Video Production Domain` → `Motion Recovery Domain` → `Retargeting Domain` on an **8 GB consumer CUDA GPU** | `PipelineRecipe` & `PromptSpec` (`minimax_h3_ref2va`) → `tela_minimax_h3` INT8 `Ref2VA` → `2xNomosUni` `1080p SPAN` → commercial-friendly `GEM-SOMA` (`CanonicalMotion v3`) → headless Blender 5.2 `IK Retargeting` (`weapon-2hand` `Weapon IK`, `Motion Quality Gate`, and `--plugin` `StrategyPlugin` hook loading an external limb-contrast plugin) → editable `60fps` `.glb` / `.blend` clip |
| **Downstream Scene Composition** *(External Declarative Blender Scripts)* | Game/cinematic combo assembly, rigid-body encounter physics, and virtual camerawork built on BYOMocap's exported `.glb` / `.blend` tracks | `216f` (`60fps`) 2-revolution 8-kick `Action Montage` & `Motion Warping`, 12-NPC swept `Hitbox / Hurtbox` detection & Bullet 6-DOF `Ragdoll Physics` (baked to `Quaternion F-Curves`), and continuous `Bullet-Time` one-take camera |

> **Asset Policy**: Per repository guidelines, zero proprietary character `.blend` or `.glb` meshes are distributed in this repository. All core mechanisms used in Stages 1–4 (`run_pipeline.py`, `PromptSpec`, `tela_ref2va_spectral_int8.json`, `run_extract.py --backend gem_soma`, `retarget_motion.py`, `Weapon IK`, and `--plugin` `StrategyPlugin`) ship in BYOMocap core.

---

## 2. Upstream `3D Previs`: Why Single-Revolution Slow Motion Beats One-Shot Prompts

Early iterations attempted two shortcuts that degraded output quality:
1. Posing grey Previs mannequins for detailed martial-arts aesthetics while pinning four intermediate keyframes into video generation. Over-constraining intermediate frames caused background pops and stiffened airborne kicks.
2. Packing two fast revolutions and 6–8 kicks into ~100 video frames. At `< 2` video VAE temporal tokens per kick, generative video models blurred the kicks or hallucinated a third leg.

Defining a strict boundary for **`3D Previs`** resolved both issues:
- **`3D Previs` controls**: static camera intrinsics/extrinsics, spatial framing, takeoff/airborne/landing frame counts, and anti-phase leg rhythm.
- **`3D Previs` leaves open**: anatomical muscle tension and natural secondary motion, which `Ref2VA` synthesizes onto `Jet v2`.

Key verified Previs parameters:
- **Model-native frame count**: `107` frames at `24 fps` (matching MiniMax-H3's `12k + 11` temporal grid at `k = 8` to avoid temporal resampling blur).
- **Camera geometry**: `45 mm` focal length (`36 mm` sensor) at `[0.0, -6.20, 2.75]` aiming at `[0.0, 0.0, 1.05]` (`15.3°` downward elevation; labeled `12deg` in the early preset name). This slight high angle separates the near and far legs in depth without foreshortening the vertical pole.
- **One closed `0.5×` slow-motion revolution**: `-30° → +330°`, closing at `0.0°` camera-facing yaw on both `f000` and `f106`, with `76` airborne spin frames (`4.2°/frame`).
- **Temporal token budget**: `4` alternating kicks across `76` airborne frames allocate **`19.0` frames (`≈ 4.75` video VAE temporal tokens) per kick**, preserving distinct extension and chamber phases.

---

## 3. Stages 1–2 (`Video Production Domain`): `PromptSpec`, `Jet v2` Refs & 8 GB `Ref2VA`

Generating video directly with a robed or armored game character (wide trousers, sleeves, headgear) obscures joints and destabilizes monocular 3D depth. BYOMocap captures motion on **`Jet` (`v2` spec, [docs/JET_SPEC.md](JET_SPEC.md))**—matte-black compression suit, 10 cyan joint bands, silver pelvis belt, bare hands, and an orange-tipped rigid staff.

### Declarative `PipelineRecipe` Binding (`pins: "none,0,106"`)

In `PipelineRecipe`, `video_gen` (`backend: "tela_minimax_h3"`, `mode: "ref2va"`, `preset: "configs/video_presets/tela_ref2va_spectral_int8.json"`) binds **three reference images** plus the `107f` `3D Previs` guide video with `pins: "none,0,106"`:
1. `proxy_actor_v2_turnaround_3view.png` (`none` — unpinned identity reference locking `Jet v2` markers across all `360°` angles).
2. Start `Keyframe Anchor` (`0` — pinned to `f000` front stance).
3. Landing `Keyframe Anchor` (`106` — pinned to `f106` landing stance, leaving frames `1..105` free to follow the Previs motion guide).

`PromptFormatterRegistry` (`minimax_h3_ref2va`) compiles the structured `PromptSpec` YAML, `tela` generates the `720p` slow-motion performance video locally on an **8 GB consumer CUDA GPU**, and Stage 2 upscales deterministically to `1920×1080` via `2xNomosUni SPAN` (`crf: 15`) without hallucinating extra fingers.

### Architectural Pivot: Treat `Ref2VA` as a Motion Clip Source, Not a Final-Cut Editor

Across six failed one-shot iterations (`v1`–`v6`), asking one video generation pass to deliver startup choreography, two high-speed revolutions, eight sharp kicks, and a defensive landing produced a three-way deadlock:
- High angular speed caused extra-limb hallucinations and chest-to-back staff teleportation.
- `0.5×` slow motion preserved clean limb topology, but lacked combat impact speed when played raw.
- Adjusting startup or landing stances required regenerating the entire video clip (`~3+` minutes per iteration).

In `v7`, `Ref2VA` was scoped strictly to **capturing one high-purity, occlusion-stable `0.5×` revolution (`107f` reference video)**, deferring multi-revolution count, kick speed ramps, and startup/landing choreography to deterministic 3D space.

---

## 4. Stage 3 (`Motion Recovery Domain`): Commercial-Friendly `GEM-SOMA` Telemetry

BYOMocap's `ExtractionBackendRegistry` (`scripts/local/run_extract.py --backend gem_soma --commercial-only`) extracted 77 whole-body and hand joints (`somaskel77`) in static-camera mode and emitted a skeleton-agnostic 22-joint Y-up **`CanonicalMotion v3`** `.npz` clip.

Verified Stage 3 telemetry (`#116`, 8 GB local CUDA GPU):
- **Backend & license tier**: `gem_soma` (`commercial_clean` declared tier; zero SMPL-H, MANO, WiLoR CC-BY-NC-ND, or Ultralytics AGPL dependencies; subject to upstream NVIDIA Open Model, Apache-2.0, and Meta SAM/DINOv3 terms in [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md))
- **Peak GPU VRAM**: **`5.58 GiB`**
- **Stage 3 wall-clock time**: `113.17 s` inference / **`135.68 s` total** *(Stages 1, 2, and 4 ran on the same 8 GB GPU without separate per-stage wall-clock/VRAM logs in this run)*
- **Hand geometry validity (L / R)**: **`100.0% / 100.0%`** across all frames

---

## 5. Stage 4 (`Retargeting Domain`): Closed-Chain `Weapon IK`, `StrategyPlugin` & Honest Scorecard

Standard FK or unconstrained limb retargeting onto the 64-bone `Pure-LBS` martial-arts target rig (`BYORig64`) exposed four structural defects on a horizontal pole spin:
1. **180° heading flip** between `Jet` and the target rig during horizontal torso pitch.
2. **Vertical pole slide** (gradual downward drift along the planted shaft followed by an abrupt snap).
3. **Shaft-through-head clipping** at mid-orbit azimuths.
4. **Drifting hand separation** along a rigid staff.

### Root-Cause Fixes in BYOMocap's Retargeting Architecture

- **Weapon-first closed-chain `Weapon IK` (`weapon-2hand` mode)**: `retarget_motion.py` stabilizes the planted staff axis and fixed grip separation first, then solves right/left hand grip targets, analytical `Two-Bone IK` arm chains, and clavicle lift against the weapon rail. Locking the orbital pivot and vertical anchor to the staff axis eliminated vertical sliding, head clipping, and hand-spacing drift simultaneously.
- **Non-invasive stylization via `--plugin` `StrategyPlugin`**: Wide martial-arts trousers visually damped realistic leg extension angles. Instead of hardcoding move-specific rules inside BYOMocap's core solver, an external `StrategyPlugin` (`stylized_limb_contrast_plugin.py`) was passed via `--plugin` to increase kick-extension vs. chamber contrast while keeping core retargeting generic.

### Full `Motion Quality Gate` (`QualityGateContract`) Readout

| Gate Category | Status | Verified Metrics (`107` frames @ `60 fps` export) |
|---|---|---|
| **`gameplay_contract`** | **PASS** | `max_active_elev_deg: 90.0°`, `max_tip_forward_m: 0.53 m` |
| **`weapon_lock`** (`weapon_2hand`) | **PASS** | **`max_ge_R_cm: 0.00 cm`**, **`max_ge_L_cm: 0.00 cm`**, **`mean_hand_sep_cm: 52.0 cm`** |
| **`biomechanics`** *(grounded defaults)* | **FAIL** | `max_wb_L_deg: 66.6°` (`R: 44.2°`), `max_tw_R_deg: 110.4°` (`L: 55.8°`), `min_chest_cm: 21.2 cm`, `min_sole_cm: -2.7 cm` |
| **`overall_pass`** | **`false`** | Exported with `strict_quality_gate: false` as a raw single-revolution motion clip |

**Why disclose `biomechanics: FAIL`?** Default `biomechanics` bounds assume upright grounded combat; suspending the body horizontally around a vertical pole naturally increases wrist bend (`66.6°`) and forearm pronation/supination twist (`110.4°`), while `-2.7 cm` min sole reflects pre-montage landing dip. Exporting the raw `.glb` / `.blend` clip with `strict_quality_gate: false` preserved exact `0.00 cm` weapon lock while letting downstream `Action Montage` ground the entry/exit stances cleanly.

---

## 6. Downstream Composition: From Editable `.glb` Clip to `60fps` One-Take Encounter

Because BYOMocap outputs standard editable `DEF-*` skeletal tracks (`.glb` / `.blend`) rather than a black-box video, downstream declarative Blender scripts composed the full combat sequence without regenerating AI video:

1. **`Action Montage` & `Motion Warping` (`216` frames, `3.60 s @ 60 fps`)**:
   - Extracted the cleanest alternating-kick cycle (`f54.6–f60.0`), looped **8 alternating kicks** across **2.0 counter-clockwise revolutions**, and warped orbital yaw to square landing cleanly at `0.0°` toward the camera.
   - Added a grounded front-back horse-stance startup with a two-beat open-palm invite gesture, a 3-phase staff plant (`6f` lift → `15f` apex coil → `4f` slam into a `0.24 m` crater + `4f` hitstop), arc-coupled right-hand finger cascade onto the shaft, `0.105 m` centrifugal mid-shaft flex, and a `26°` diagonal defensive guard on exit.
2. **Swept `Hitbox / Hurtbox` Detection & 12-NPC `Ragdoll Physics`**:
   - Back-solved spawn radius and sprint trigger frame for 12 11-segment Bullet 6-DOF ragdolls (`75 kg`, `2.25–3.00 m/s`) from each kick's sweep azimuth so attackers enter range on the exact impact frame, evaluated with 4-substep swept collision detection.
   - Baked all **154 rigid-body segments** across the slow-motion window (`f107..156`) into continuous **`Quaternion F-Curves`** and disabled live Bullet integer-frame stepping, preventing `20 fps` ragdoll stutter during `1/3×` sub-frame motion blur.
3. **Continuous One-Take `Bullet-Time` Camera (`305` frames, `5.08 s @ 60 fps`)**:
   - Replaced disorienting multi-camera hard cuts with one subject-locked polar-orbit virtual camera around the staff pivot (`yaw(w) = θ(w) + π`, pitch clamped to `[-18.0°, -16.6°]`, `roll = 0°`).
   - Delayed Dive-In until **`90°` of character spin (`f111 = 88.8°`)** so viewers read the wide launch silhouette first, shaped a smooth `C²` **`1.0× → 0.15× → 0.333×`** bullet-time speed dip across `90° → 180°` (stretching 9 source frames into 39 output frames), orbited **between the kicking feet across `180°–360°`** (`22 mm` lens, `0.24×` hit micro-dwell), and pulled back smoothly to the wide defensive guard.

---

## 7. Key Takeaways for Indie & Technical Animation Pipelines

1. **Use `3D Previs` for camera geometry and temporal token budgeting (`≥ 4–5` VAE tokens per high-speed limb beat)**, and let `Jet v2` + `PromptSpec` give monocular 3D extractors an occlusion-clean signal.
2. **Treat `Ref2VA` + `GEM-SOMA` as a single-cycle 3D motion clip capture tool** for complex moves rather than forcing multi-revolution combat choreography into a single generative video pass.
3. **Enforce closed-chain `Weapon IK` (`0.00 cm` grip error) and isolate character-specific stylization in external `--plugin` `StrategyPlugin` modules**, handing clean `.glb` animation contracts to Blender or Godot 4 (`AnimationLibrary`).
