# AI Slow-Motion Video Generation Guide (Step 2 — ComfyUI Orchestration)

This guide covers **Step 2** of the **BYOMocap** pipeline: turning a canonical [Mocap Proxy Actor v2](ACTOR_PROXY_SPEC.md) studio anchor into a clean `720p+ @ 24fps` (`0.5×` slow-motion) video ready for `1080p` SPAN super-resolution and 3D motion recovery.

**BYOMocap is generator-agnostic by design** (*Bring Your Own Generator*). ComfyUI orchestrates the reference image, prompt contract, video generator (via hosted API nodes or self-hosted open-weight models on local/cloud GPUs), and `2xNomosUni SPAN` super-resolution in one reproducible workflow.

---

## 1. Quick Decision: Choose Your Video Generator & Access Mode

| Access Mode | Candidate Models | How to Run in ComfyUI | Strengths | Trade-offs |
|---|---|---|---|---|
| **Hosted API / Managed Service** | Proprietary or hosted open-weight models — e.g., **MiniMax-H3 / Hailuo** *(Showcase benchmark reference)*, **Kling**, **Seedance**, **Veo**, or hosted **Wan** APIs | Official / partner ComfyUI API nodes or provider web UI → save MP4 into `ComfyUI/input/` | Strong physics on fast two-handed weapons, acrobatic leaps, and FLF2V transitions; no self-hosted video GPU required | Paid API credits; external rate limits |
| **Self-Hosted Open-Weight Models** *(Local or Cloud GPU)* | **Wan 2.1 / Wan 2.2 (I2V / FLF2V)**, **HunyuanVideo**, **LTX-Video** | Native ComfyUI nodes (start from [`workflows/comfyui/proxy_i2v_wan_template.json`](../workflows/comfyui/proxy_i2v_wan_template.json)) | Full control & privacy, repeatable seeds, single-graph chaining directly into SPAN 1080p SR (on local CUDA or cloud GPU) | Requires 16–24 GB VRAM (or FP8/GGUF quantization) |

> **Want to test downstream 3D extraction first without generating a video?** Skip directly to **Step 4** using the pre-upscaled sample clip [`showcase/videos/input_thrust_1080p.mp4`](../showcase/videos/input_thrust_1080p.mp4) or [`showcase/videos/input_leap_slam_1080p.mp4`](../showcase/videos/input_leap_slam_1080p.mp4).

---

## 2. Single-Stage I2V vs. Two-Stage FLF2V

- **Single-Stage I2V (Image-to-Video)** — Best for grounded strikes, lunges, blocks, and idles (e.g., **Staff Thrust**):
  - Input: `proxy_actor_v2_35deg_master.png` as `start_image`.
  - Duration: `3–5 s` at `0.5×` slow motion (`24 fps`).
- **Two-Stage FLF2V (First-Last-Frame-to-Video)** — Best for extreme airborne or multi-beat acrobatics (e.g., **Leap Slam**):
  - Generate consistent studio keyframes (Start Stance `Key-A` → Airborne Apex `Key-B` → Grounded Impact `Key-C`) from the same 35° fixed camera.
  - Generate Segment 1 (`Key-A -> Key-B`) and Segment 2 (`Key-B -> Key-C`) at `0.35×–0.5×` slow motion, then concatenate frame-accurately in ComfyUI (`VHS_BatchManager` / `ImageBatch`) before Step 3 (`SPAN 1080p`).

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
| Pre-applied 60 fps optical-flow interpolation (RIFE/Topaz) | Smears fingers and creates ghosted prop edges | **Never** interpolate pixels to 60 fps before Step 4/5 — keep native `24 fps`; Step 7 remaps to `60 fps` cleanly in skeletal space via `timing_knots` |
| Soft / bending weapon | Inflates left/right grip-lock error | Explicitly specify `rigid straight wooden staff` and verify against orange end caps |
