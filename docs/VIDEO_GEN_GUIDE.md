# AI Slow-Motion Video Generation Guide (Step 2 — ComfyUI)

This guide covers **Step 2** of **BYOMocap**: turning **Jet**—our canonical [Virtual Mocap Actor v2](JET_SPEC.md) studio anchor—into a clean `720p+` (`0.5×` slow-motion) video ready for `1080p` SPAN super-resolution (Step 3) and 3D motion recovery (Steps 4–6).

**BYOMocap is generator-agnostic.** ComfyUI orchestrates the reference image, prompt contract, your chosen video generator, and `2xNomosUni SPAN` super-resolution across reproducible workflows (which can optionally be chained into a single graph).

---

## 1. Candidate Video Generation Models (Authoritative List)

Choose any `720p+` I2V / FLF2V model (and whichever ComfyUI integration or deployment method suits your setup):

| Candidate Models | Highlights & BYOMocap Fit |
|---|---|
| **MiniMax-H3 (Open-Source 33B — [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3))** *(Default live-verified E2E reference)* | High temporal stability on fast two-handed weapon strikes and acrobatic leaps (`1280×704 @ 24 fps`, `0.5×` slow-motion, native I2V + FLF2V via ComfyUI `MiniMaxH3ImageToVideo`; `INT8_CONVROT` runs on 24 GB VRAM / Colab L4 with `--fast-disk --cache-none`, or via standalone CLI `scripts/colab/run_minimax_h3_video.py`) |
| **Wan 2.1 / Wan 2.2 (I2V / FLF2V)** | Apache-2.0 open weights with built-in ComfyUI core nodes (note: match `BYOMocapSaveVideo` / `VHS_VideoCombine` frame rate to native model FPS, e.g. `16 fps` for Wan 2.1) |
| **Kling / Seedance / Veo** | Strong FLF2V transitions for multi-beat airborne actions (`Key-A -> Key-B -> Key-C`) |
| **HunyuanVideo / LTX-Video** | Lightweight alternatives well suited for grounded strikes, blocks, and idles |

> **Want to test downstream 3D extraction first without generating a video?** Skip directly to **Step 4** using the pre-upscaled sample clip [`showcase/videos/input_thrust_1080p.mp4`](../showcase/videos/input_thrust_1080p.mp4) or [`showcase/videos/input_leap_slam_1080p.mp4`](../showcase/videos/input_leap_slam_1080p.mp4).

---

## 2. Single-Stage I2V vs. Two-Stage FLF2V

- **Single-Stage I2V (Image-to-Video)** — Best for grounded strikes, lunges, blocks, and idles (e.g., **Staff Thrust**):
  - Input: `proxy_actor_v2_35deg_master.png` or an action-specific ImageGen start anchor (e.g. [`showcase/keyframes/thrust_start_anchor.png`](../showcase/keyframes/thrust_start_anchor.png)) as `first_frame` / `start_image`.
  - Duration & Resolution: `3–5 s` at `0.5×` slow motion, keeping native generator FPS (e.g., `1280×704 @ 24 fps`, `73 frames = 3.0 s` on MiniMax-H3, where `704 = 22×32` satisfies the VAE's mod-32 stride and `BYOMocapSpanSR` cleanly upscales to `1920×1080`; see [`showcase/keyframes/thrust_i2v_key_beats.png`](../showcase/keyframes/thrust_i2v_key_beats.png)).
- **Two-Stage FLF2V (First-Last-Frame-to-Video)** — Best for extreme airborne or multi-beat acrobatics (e.g., **Leap Slam**):
  - Generate consistent studio keyframes from the exact same 35° fixed camera: Start Launch [`Key-A`](../showcase/keyframes/leap_slam_key_a_launch.png) → Airborne Apex [`Key-B`](../showcase/keyframes/leap_slam_key_b_apex.png) → Grounded Impact [`Key-C`](../showcase/keyframes/leap_slam_key_c_impact.png).
  - Generate Segment 1 (`Key-A -> Key-B`) and Segment 2 (`Key-B -> Key-C`) at `0.35×–0.5×` slow motion.
  - Concatenate frame-accurately while dropping the duplicated `Key-B` boundary frame from Segment 2 (`--drop-seam-frames 1`) using **`scripts/local/splice_video_segments.py`** (Standalone CLI) or **`BYOMocapSpliceVideos`** (ComfyUI Full E2E node; see [`workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json`](../workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json)) before Step 3 (`SPAN 1080p`); see the verified 16-frame seamless splice result in [`showcase/keyframes/leap_slam_spliced_16f_strip.png`](../showcase/keyframes/leap_slam_spliced_16f_strip.png).

---

## 3. Canonical Prompt Contract (Copy & Adapt)

Always enforce **four invariants** in your prompt so downstream `FlowHMR (--static_camera)` and `WiLoR-mini` reach peak accuracy:

1. **Camera Lock**: `Locked static 35-degree oblique studio camera, zero camera pan, zero zoom, fixed diagonal floor perspective grid.`
2. **Temporal Clarity**: `Smooth 0.5x slow-motion capture, crisp sharp silhouette, zero motion blur.`
3. **Full-Body Framing**: `Full body from head to shoes stays completely inside frame throughout the motion.`
4. **Prop & Hand Rigidity**: `Both bare hands remain firmly locked on the straight rigid prop with orange end caps; prop never bends or warps.`

### Example A — Grounded Strike (`Staff Thrust`, Single-Stage I2V)
```text
Locked static 35-degree oblique studio camera, zero camera pan, zero zoom, fixed diagonal floor perspective grid.
Smooth 0.5x slow-motion martial arts capture: starting from a ready stance, the proxy actor drops smoothly into a deep low bow stance and drives a straight two-handed forward staff thrust toward the front-right, holding full extension briefly before recovering.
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
