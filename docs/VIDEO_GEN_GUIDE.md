# AI Slow-Motion Video Generation Guide (Step 2 — ComfyUI or Standalone CLI / `tela`)

This guide covers **Step 2** of **BYOMocap**: turning **Jet**—our canonical [Virtual Mocap Actor v2](JET_SPEC.md) identity sheet and pose-matched keyframe anchors—into a clean `720p+` (`0.5×` slow-motion) video ready for `1080p` SPAN super-resolution (Step 3) and 3D motion recovery (Steps 4–6).

**BYOMocap is both generator-agnostic and orchestration-agnostic.** Run Step 2 visually inside **ComfyUI** (Mode A, `24 GB+` VRAM for 33B MiniMax-H3) or declaratively via **Mode B Standalone CLI + `tela_minimax_h3`** (`8 GB+` consumer CUDA VRAM for `i2v`, `flf2v`, and `ref2va`; plus `viggle_swap` — see [CLI_PIPELINE.md](CLI_PIPELINE.md#4-reusable-tela-videopreset-modes-configsvideo_presets) for preset VRAM and testing notes).

---

## 1. Candidate Video Generation Models (Authoritative List)

Choose any `720p+` I2V / FLF2V model (and whichever ComfyUI integration or deployment method suits your setup):

| Candidate Models | Highlights & BYOMocap Fit |
|---|---|
| **MiniMax-H3 via `tela` (`tela_minimax_h3`, `8 GB+` VRAM)** *(Default Mode B 8 GB local CLI)* | INT8 block-streamed DiT + `LightX2V` 8-step turbo LoRA (`i2v` / `flf2v`, `~2m49s` for 73f on RTX 4060 8 GB) or `Pika` 6-step LoRA + `--spectral speed` (`ref2va`, `~3m04s` on 8 GB), plus `viggle_swap` ([preset VRAM & testing notes](CLI_PIPELINE.md#4-reusable-tela-videopreset-modes-configsvideo_presets)) via reusable `configs/video_presets/*.json` and declarative `PromptSpec` |
| **MiniMax-H3 via ComfyUI (`Comfy-Org/MiniMax-H3`, `24 GB+` VRAM)** *(Default Mode A ComfyUI E2E reference)* | High temporal stability on fast two-handed weapon strikes and acrobatic leaps (`1280×704 @ 24 fps`, `0.5×` slow-motion, native I2V + FLF2V via ComfyUI `MiniMaxH3ImageToVideo`; `INT8_CONVROT` runs on 24 GB VRAM / Colab L4 with `--fast-disk --cache-none`, or via standalone CLI `scripts/colab/run_minimax_h3_video.py`) |
| **Wan 2.1 / Wan 2.2 (I2V / FLF2V)** | Apache-2.0 open weights with built-in ComfyUI core nodes (note: match `BYOMocapSaveVideo` / `VHS_VideoCombine` frame rate to native model FPS, e.g. `16 fps` for Wan 2.1) |
| **Kling / Seedance / Veo** | Strong FLF2V transitions for multi-beat airborne actions (`Key-A -> Key-B -> Key-C`) |
| **HunyuanVideo / LTX-Video** | Lightweight alternatives well suited for grounded strikes, blocks, and idles |

> **Want to test downstream 3D extraction first without generating a video?** Skip directly to **Step 4** using any pre-upscaled sample clip: [`showcase/videos/input_thrust_1080p.mp4`](../showcase/videos/input_thrust_1080p.mp4), [`showcase/videos/input_leap_slam_1080p.mp4`](../showcase/videos/input_leap_slam_1080p.mp4), [`showcase/videos/input_leap_slam_v2_1080p.mp4`](../showcase/videos/input_leap_slam_v2_1080p.mp4) (local 8 GB Jet v2), or [`showcase/videos/ref2va_jet_v2_basketball_drill_1080p.mp4`](../showcase/videos/ref2va_jet_v2_basketball_drill_1080p.mp4) (local 8 GB Ref2VA motion transfer).

---

## 2. Capture Patterns: I2V, Multi-Stage FLF2V, External-Video Ref2VA, and 3D Previs Synthesis

- **Pattern A — Single-Stage I2V (Image-to-Video)** — Best for grounded strikes, lunges, blocks, and idles (e.g., **Staff Thrust**):
  - Input: Always use a **pose-matched ImageGen start anchor** (e.g. Jet v2 [`showcase/keyframes/thrust_start_anchor_v2.png`](../showcase/keyframes/thrust_start_anchor_v2.png) or v1 [`showcase/keyframes/thrust_start_anchor.png`](../showcase/keyframes/thrust_start_anchor.png)) as `first_frame` / `start_image`. Do **not** start a two-handed combat strike directly from the standing identity reference sheet `proxy_actor_v2_35deg_master.png`, as forcing an unprompted one-hand-to-two-hand transition mid-clip can cause weapon-body clipping.
  - Duration & Resolution: `3–5 s` at `0.5×` slow motion, keeping native generator FPS (e.g., `1280×704 @ 24 fps`, `73 frames = 3.0 s` on MiniMax-H3, where `704 = 22×32` satisfies the VAE's mod-32 stride and `BYOMocapSpanSR` / `run_span_sr_1080p.py` cleanly upscales to `1920×1080`; see Jet v2 [`showcase/keyframes/thrust_i2v_key_beats_v2.png`](../showcase/keyframes/thrust_i2v_key_beats_v2.png)).
- **Pattern B — Two-Stage FLF2V (First-Last-Frame-to-Video)** — Best for extreme airborne or multi-beat acrobatics (e.g., **Leap Slam**):
  - Generate consistent studio keyframes from the exact same 35° fixed camera: Jet v2 [`Key-A`](../showcase/keyframes/leap_slam_key_a_launch_v2.png) → [`Key-B`](../showcase/keyframes/leap_slam_key_b_apex_v2.png) → [`Key-C`](../showcase/keyframes/leap_slam_key_c_impact_v2.png) (or preserved v1 [`Key-A`](../showcase/keyframes/leap_slam_key_a_launch.png) → [`Key-B`](../showcase/keyframes/leap_slam_key_b_apex.png) → [`Key-C`](../showcase/keyframes/leap_slam_key_c_impact.png)).
  - Generate Segment 1 (`Key-A -> Key-B`) and Segment 2 (`Key-B -> Key-C`) at `0.35×–0.5×` slow motion.
  - Splice segments frame-accurately while dropping the duplicated `Key-B` boundary frame (`--drop-seam-frames 1`) using **`scripts/local/splice_video_segments.py`** (Standalone CLI, automated by `run_video_gen.py --segments-json`) or **`BYOMocapSpliceVideos`** (ComfyUI Full E2E node) before Step 3 (`SPAN 1080p`). See [`workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json`](../workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json), the 16-frame Jet v2 splice strip [`showcase/keyframes/leap_slam_v2_spliced_16f_strip.png`](../showcase/keyframes/leap_slam_v2_spliced_16f_strip.png), and the verified local 8 GB Jet v2 output [`showcase/videos/input_leap_slam_v2_1080p.mp4`](../showcase/videos/input_leap_slam_v2_1080p.mp4).
- **Pattern C — External-Video Motion Transfer (`Ref2VA` & `Viggle Swap` via `tela_minimax_h3`)** — Best for transferring real-world human choreography, sports drills, or custom video references onto **Jet** without hand-authoring keyframes:
  - **`ref2va`** ([`configs/video_presets/tela_ref2va_spectral_int8.json`](../configs/video_presets/tela_ref2va_spectral_int8.json)): Pairs `<Picture 1>` (empty-handed Jet v2 3-view sheet [`proxy_actor_v2_turnaround_3view.png`](../showcase/actor_ref/proxy_actor_v2_turnaround_3view.png)) with `<Video 1>` (any static-camera full-body guide clip, cleanly padded to `16:9` with floor margin below shoes) to synthesize Jet performing the exact motion inside a plain studio with a diagonal floor grid (verified on 8 GB RTX 4060 in [`showcase/videos/ref2va_jet_v2_basketball_drill_1080p.mp4`](../showcase/videos/ref2va_jet_v2_basketball_drill_1080p.mp4)).
  - **`viggle_swap`** ([`configs/video_presets/tela_viggle_swap_int8.json`](../configs/video_presets/tela_viggle_swap_int8.json)): Replaces the performer in-place while preserving the original background and camera.
- **Pattern D — 3D Previs Synthesis (`Ref2VA` via existing `--ref` and `--pins`)** — Best for custom aerial combat, full-turn self-occluding spins, or choreography absent from real-world reference video. Feeds an upstream **`3D Previs`** video (`<Video 1>`) into the existing `tela_minimax_h3` `ref2va` preset ([`configs/video_presets/tela_ref2va_spectral_int8.json`](../configs/video_presets/tela_ref2va_spectral_int8.json)) with `--ref` and optional `--pins`, adding zero new pipeline stages or schema fields (see [CLI_PIPELINE.md](CLI_PIPELINE.md#65-pattern-d-3d-previs-synthesis-existing---ref-and---pins) and [`configs/examples/tela_pattern_d_previs.example.yaml`](../configs/examples/tela_pattern_d_previs.example.yaml)).
  - **Terminology boundary**: Reserve **"Proxy Actor"** strictly for **Jet** ([docs/JET_SPEC.md](JET_SPEC.md)). Call the upstream 3D Blender guide video **`3D Previs`** (see [CONTEXT.md](../CONTEXT.md)), using one of two stand-in asset styles:
    - **Primitive blockout** ([Issue `#116`](https://github.com/aigengame/BYOMocap/issues/116) Phase 1b): Unjointed beveled geometric primitives (no articulated limbs or flat feet). Use it for free-body jumps and slams so the video model does not copy stiff mannequin joints.
    - **Articulated mannequin** ([PR `#125`](https://github.com/aigengame/BYOMocap/pull/125), [CASE_STUDY_POLE_SPIN.md](CASE_STUDY_POLE_SPIN.md)): A simplified jointed block mannequin timed for rapid alternating limb cycles, such as aerial alternating kicks.
  - **Recorded previs parameters and constraints**:
    - **Frame cadence (`17k + 5`)**: Match `tela_minimax_h3`'s `17k + 5` frame cadence (`73` frames in [Issue `#116`](https://github.com/aigengame/BYOMocap/issues/116) Phase 1b; `107` frames in [PR `#125`](https://github.com/aigengame/BYOMocap/pull/125) / [CASE_STUDY_POLE_SPIN.md](CASE_STUDY_POLE_SPIN.md)).
    - **Single-cycle slow-motion pacing**: Capture one clean slow-motion cycle (`19.0` frames per kick recorded in [PR `#125`](https://github.com/aigengame/BYOMocap/pull/125) / [CASE_STUDY_POLE_SPIN.md](CASE_STUDY_POLE_SPIN.md)) and state the slow-motion speed directly in the prompt text (for example, `0.5x slow motion`).
    - **Lighting and shading**: [Issue `#116`](https://github.com/aigengame/BYOMocap/issues/116) Phase 1b disabled emission shaders and used three-point lighting with one real shadow, including a bright orange staff with zero color bleed.
    - **Keyframe pinning (`--pins`)**: `--pins` requires **one comma-separated entry per raw image `--ref`** (video `--ref`s are not counted in `--pins`; use `none` for unpinned images and omit `--pins` when every image ref is unpinned). [Issue `#116`](https://github.com/aigengame/BYOMocap/issues/116) Phase 1b used zero pose keyframes (unpinned). [PR `#125`](https://github.com/aigengame/BYOMocap/pull/125) ([CASE_STUDY_POLE_SPIN.md](CASE_STUDY_POLE_SPIN.md)) pinned the first and last frames (`pins: "none,0,106"`) using three image refs (the Jet turnaround sheet `<Picture 1>`, start frame `<Picture 2>`, and end frame `<Picture 3>`) alongside the `107`-frame `3D Previs` video `<Video 1>`.

---

## 3. Declarative `PromptSpec` & Canonical Prompt Contract

For Mode B CLI runs (`run_video_gen.py` / `run_pipeline.py`), prefer a structured, model-agnostic **`PromptSpec`** YAML file compiled automatically via `PromptFormatterRegistry` (`minimax_h3_fl2va`, `minimax_h3_ref2va`, `plain_timeline`) rather than hand-formatting model tags — see the starter templates in [`configs/prompt_templates/`](../configs/prompt_templates/static_35deg_mocap.template.yaml), [`configs/examples/tela_thrust_gemsoma.example.yaml`](../configs/examples/tela_thrust_gemsoma.example.yaml), [`configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml`](../configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml), and [CLI_PIPELINE.md](CLI_PIPELINE.md#5-declarative-promptspec--promptformatterregistry).

Whether authoring a `PromptSpec` or raw prose for ComfyUI, always enforce **four invariants** so downstream 3D extraction (`gem_soma` or `FlowHMR + WiLoR`) reaches peak accuracy:

1. **Camera Lock**: `Locked static 35-degree oblique studio camera, zero camera pan, zero zoom, fixed diagonal floor perspective grid.`
2. **Temporal Clarity**: `Smooth 0.5x slow-motion capture, crisp sharp silhouette, zero motion blur.`
3. **Full-Body Framing**: `Full body from head to shoes stays completely inside frame throughout the motion.`
4. **Prop & Hand Rigidity**: `Both bare hands remain firmly locked on the straight rigid prop with orange end caps; prop never bends or warps.`

### Example A — Grounded Strike (`Staff Thrust`, Single-Stage I2V)
```text
Locked static 35-degree oblique studio camera, zero camera pan, zero zoom, fixed diagonal floor perspective grid.
Smooth 0.5x slow-motion martial arts capture: starting from a ready stance, the proxy actor drops smoothly into a deep low bow stance and drives a straight two-handed forward staff thrust toward the forward-left, holding full extension briefly before recovering.
Both bare hands stay clearly visible and firmly locked on the rigid straight wooden staff, feet planted cleanly on the floor grid, full body inside frame, sharp lighting, zero motion blur.
```

### Example B — Acrobatic Cleave (`Leap Slam`, Two-Stage FLF2V)
```text
Locked static 35-degree oblique studio camera, zero camera pan, zero zoom, fixed diagonal floor perspective grid.
Smooth 0.4x slow-motion martial arts capture: the proxy actor launches explosively upward into an airborne scissor-tuck leap while raising the straight rigid staff high overhead with both bare hands, then drives downward into a grounded impact stance.
Full body from raised staff tip to shoes remains completely inside frame, rigid non-bending wooden staff, crisp silhouette, zero motion blur.
```

### Recommended Negative Prompt
```text
camera movement, panning, zooming, tracking shot, dutch angle, bending staff, rubbery weapon, cropped feet, cropped head, extra fingers, gloves, loose cape, heavy motion blur, text, watermark
```

---

## 4. Pre-Extraction Quality Gate (Before Step 3/4)

Reject and re-roll a generated clip if you observe any of the following failure modes:

| Failure Mode | Downstream Impact | Fix |
|---|---|---|
| Camera pans, zooms, or tilts | Breaks `--static_camera` assumption and causes vertical floor drift | Strengthen camera-lock phrasing; switch to FLF2V with identical studio floor grid in start & end frames |
| Feet or overhead hands leave frame | FlowHMR hallucinates occluded limb depth | Zoom out your Proxy Actor reference margin (`~15%` headroom + floor margin) |
| Heavy hand motion blur | WiLoR-mini recall drops sharply | Slow down prompt (`0.4×–0.5×`) or split into 2-stage FLF2V |
| Pre-applied 60 fps optical-flow interpolation (RIFE/Topaz) | Smears fingers and creates ghosted prop edges | **Never** interpolate pixels to 60 fps before Step 4/5 — keep native generator FPS; Step 7 remaps cleanly to `60 fps` in skeletal space via `timing_knots` |
| Soft / bending weapon | Inflates left/right grip-lock error | Explicitly specify `rigid straight wooden staff` and verify against orange end caps |
