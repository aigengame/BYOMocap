# BYOMocap ComfyUI Workflows

**ComfyUI** is BYOMocap's overarching visual orchestration framework — compute-agnostic across **Local CUDA GPUs (16–24 GB)** and **Google Colab GPUs**.

- **Shipped today (Domain 1 — Stages 01–03)**: Ready-to-import workflows for Proxy Actor reference loading, pluggable slow-motion AI video generation, and deterministic `2xNomosUni SPAN` 1080p super-resolution, outputting the standardized `clip_1080p.mp4` contract.
- **Downstream integration (Domains 2–3 — Stages 04–06)**: 3D motion recovery (`FlowHMR` + `WiLoR-mini` + `fuse_body_hands.py`) and headless Blender IK export connect cleanly over the `.mp4` and `.npz` contracts (executed via CLI today on either local CUDA or Colab GPU, and designed to plug into the same ComfyUI graph via isolated-environment Custom Nodes on the Roadmap).

## Included Workflows

| File | Pipeline Stage | Purpose | Required ComfyUI Nodes / Weights |
|---|---|---|---|
| [`proxy_i2v_wan_template.json`](proxy_i2v_wan_template.json) | **Step 2** (AI Video Gen) | Example ComfyUI I2V wiring template anchored on `proxy_actor_v2_35deg_master.png` with the locked-camera `0.5×` slow-motion prompt contract. Demonstrates ComfyUI's built-in **Wan** nodes; swap the generator subgraph for **MiniMax-H3** *(used for Showcase benchmarks)*, **Kling**, **Seedance**, or any I2V/FLF2V node. | Native ComfyUI + [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) + your chosen video model node |
| [`span_1080p_upscale.json`](span_1080p_upscale.json) | **Step 3** (1080p SPAN SR) | Deterministic `2xNomosUni SPAN` super-resolution (`720p -> 1920x1080`, `CRF 15`, native `24 fps`) with zero finger hallucination. Equivalent to `scripts/colab/run_span_sr_1080p.py`. | Native ComfyUI + `ComfyUI-VideoHelperSuite` + `2xNomosUni_span_multijpg_ldl.safetensors` in `ComfyUI/models/upscale_models/` |

## Setup Checklist

1. Copy [`showcase/actor_ref/proxy_actor_v2_35deg_master.png`](../../showcase/actor_ref/proxy_actor_v2_35deg_master.png) (or your own Proxy Actor image) into `ComfyUI/input/`.
2. Install [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) via ComfyUI Manager for `VHS_LoadVideo` and `VHS_VideoCombine`.
3. Download [`2xNomosUni_span_multijpg_ldl.safetensors`](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl) into `ComfyUI/models/upscale_models/`.
4. Choose your preferred video generator in Step 2 (see [`docs/VIDEO_GEN_GUIDE.md`](../../docs/VIDEO_GEN_GUIDE.md) and [`docs/MODEL_DOWNLOADS.md`](../../docs/MODEL_DOWNLOADS.md)).
5. Drag and drop the JSON file onto the ComfyUI canvas, run, and pass the resulting `1080p @ 24fps` MP4 to **Step 4 (`FlowHMR`)** and **Step 5 (`WiLoR-mini`)**.

> **Tip**: You can also wire `ImageUpscaleWithModel` (`2xNomosUni SPAN`) + `ImageScale (1920x1080)` directly after `VAEDecode` inside `proxy_i2v_wan_template.json` to run **Step 2 + Step 3** in a single ComfyUI graph execution.
