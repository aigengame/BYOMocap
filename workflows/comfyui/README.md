# BYOMocap ComfyUI Workflows

Out of the box, **ComfyUI** orchestrates **Domain 1 (Synthetic Video Capture — Steps 2–3)** on either a **Local CUDA GPU** or **Google Colab GPU**, while **Domains 2–3 (3D Recovery, Fusion & Blender Export — Steps 4–7)** execute via decoupled headless CLI scripts over standard `.mp4` and `.npz` contracts.

- **Shipped today (Domain 1 — Steps 2–3)**: ComfyUI wiring contract for pluggable slow-motion AI video generation (Step 2) plus a reference workflow JSON for deterministic `2xNomosUni SPAN` 1080p super-resolution (Step 3), outputting `clip_1080p.mp4`.
- **Full-Pipeline Extensibility (Domains 2–3 — Steps 4–7)**: Because `FlowHMR`, `WiLoR-mini`, `fuse_body_hands.py`, and headless Blender `retarget_coupled_ik.py` all run as clean CLI commands with explicit file contracts, you can **wrap the entire pipeline into ComfyUI Custom Nodes** for end-to-end visual orchestration whenever needed (also tracked on the Roadmap).

## 1. Step 2 — Video Generation Wiring Contract (Any Generator)

Because video generator nodes and widget schemas evolve rapidly across ComfyUI versions and model families, BYOMocap defines a **generator-agnostic ComfyUI wiring contract** rather than bundling an unverified generator-specific JSON:

```text
LoadImage (showcase/actor_ref/proxy_actor_v2_35deg_master.png)
  └──▶ [Your Chosen I2V / FLF2V Generator Subgraph: MiniMax-H3, Wan, Kling, Seedance, etc.]
         + Locked-Camera 0.5× Slow-Motion Prompt (see docs/VIDEO_GEN_GUIDE.md)
  └──▶ VHS_VideoCombine (native generator FPS, CRF 15–16, yuv420p) → input_720p_slow.mp4
```

- Start from your chosen generator's official ComfyUI workflow (e.g., MiniMax-H3 used for our Showcase benchmarks, or ComfyUI's built-in Wan / HunyuanVideo / LTX-Video templates).
- Keep the generator's **native framerate** (e.g., `24 fps` for MiniMax-H3, `16 fps` for Wan 2.1) — never apply 60 fps pixel-space optical-flow interpolation before Step 4/5.
- For two-stage FLF2V (e.g., Leap Slam), concatenate Segment 1 and Segment 2 with `ImageBatch` while dropping the duplicated boundary frame (`skip_first_frames=1` on Segment 2); see [`docs/VIDEO_GEN_GUIDE.md`](../../docs/VIDEO_GEN_GUIDE.md).

## 2. Step 3 — 1080p SPAN Super-Resolution Reference Template

| File | Quick Start Step | Purpose | Required Nodes / Weights |
|---|---|---|---|
| [`span_1080p_upscale.json`](span_1080p_upscale.json) | **Step 3** (1080p SPAN SR) | Reference template for deterministic `2xNomosUni SPAN` super-resolution (`720p -> 1920x1080` via `lanczos` + `center` crop, `CRF 15`, zero finger hallucination). Verify widget bindings in your installed `ComfyUI-VideoHelperSuite` version, or use `scripts/colab/run_span_sr_1080p.py` (which reads source FPS automatically and uses `INTER_AREA` / exact vertical center crop). | Native ComfyUI + [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) + `2xNomosUni_span_multijpg_ldl.safetensors` in `ComfyUI/models/upscale_models/` |

## 3. Setup Checklist

1. Copy [`showcase/actor_ref/proxy_actor_v2_35deg_master.png`](../../showcase/actor_ref/proxy_actor_v2_35deg_master.png) (or your own Proxy Actor image) into `ComfyUI/input/`.
2. Install [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) via ComfyUI Manager for `VHS_LoadVideo` and `VHS_VideoCombine`.
3. Download [`2xNomosUni_span_multijpg_ldl.safetensors`](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl) into `ComfyUI/models/upscale_models/`.
4. Generate your slow-motion clip in Step 2 using your chosen generator (see [`docs/VIDEO_GEN_GUIDE.md`](../../docs/VIDEO_GEN_GUIDE.md)), then run `span_1080p_upscale.json` (or chain `ImageUpscaleWithModel` + `ImageScale` directly onto Step 2's decoded frames) to produce `clip_1080p.mp4` for **Step 4 (`FlowHMR`)** and **Step 5 (`WiLoR-mini`)**.
