# BYOMocap ComfyUI Custom Nodes & Workflows

**BYOMocap** supports **Dual-Mode Orchestration** over a single codebase with zero duplicated CV or IK logic:

1. **Mode A — Full ComfyUI E2E Pipeline (Steps 2–7)**: Clone or symlink this repository directly into `ComfyUI/custom_nodes/BYOMocap` and run the entire pipeline—from **Jet** (`proxy_actor_v2_35deg_master.png`) and open-source 33B **MiniMax-H3** video generation (`1280×704 @ 24 fps`, `0.5×` slow-mo) through 1080p SPAN SR, FlowHMR, WiLoR-mini, world fusion, and headless Blender Coupled IK → decoupled `glTF 2.0 (.glb)`—inside **one single ComfyUI graph**.
2. **Mode B — Standalone Modular CLI (Steps 2–7)**: Every BYOMocap ComfyUI Custom Node is a thin subprocess-isolated wrapper around the atomic CLI scripts (`scripts/colab/*.py`, `scripts/local/*.py`). You can invoke, compose, or re-run any single stage independently from the terminal.

---

## 1. Install BYOMocap as a ComfyUI Custom Node Pack

No external ComfyUI video extensions are required for the Full E2E pipeline:

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/aigengame/BYOMocap.git
# (or symlink an existing checkout: ln -s /path/to/BYOMocap /path/to/ComfyUI/custom_nodes/BYOMocap)
```

> **24 GB VRAM / 52 GiB RAM GPUs (e.g., Colab L4, RTX 3090/4090 with 32–64 GiB RAM)**:
> When running the full open-source 33B `Comfy-Org/MiniMax-H3` (`INT8_CONVROT`) + 32B `Qwen3VL` + `VideoVAE` (`~61.8 GiB` total weights) in the same ComfyUI process as downstream 3D mocap nodes, launch ComfyUI with:
> ```bash
> python3 main.py --listen 127.0.0.1 --port 8188 --fast-disk --cache-none
> ```
> `--fast-disk` keeps DynamicVRAM weights disk-backed in reclaimable OS page cache (`~26 GiB` active RAM during 33B sampling, zero speed penalty), and `BYOMocapSaveVideo` flushes ComfyUI VRAM and host RAM pins (`unload_all_models` + `free_pins` + `cleanup_models_gc` + `malloc_trim(0)`) before handing off to `BYOMocapSpanSR` and `BYOMocapFlowHMR`.

---

## 2. Built-In BYOMocap Custom Nodes (`comfyui_nodes/`)

| Node (`class_type`) | Category | Step | Underlying Atomic CLI | Key Outputs |
|---|---|---|---|---|
| `BYOMocapSaveVideo` | `BYOMocap/Video` | Step 2→3 Bridge | Streaming `ffmpeg` (`libx264`, `yuv420p`) + ComfyUI VRAM/RAM flush | `video_path` (`STRING`), `frame_count` (`INT`) |
| `BYOMocapSpanSR` | `BYOMocap/Video` | Step 3 (1080p SR) | `scripts/colab/run_span_sr_1080p.py` (streaming FP16, `< 200 MB` RAM) | `video_1080p_path` (`STRING`) |
| `BYOMocapFlowHMR` | `BYOMocap/3D Recovery` | Step 4 (Body 3D) | `scripts/colab/run_flowhmr_extract.py` (`--static_camera`, optional `--also-latest`) | `flowhmr_fk_npz`, `flowhmr_latest_fk_npz`, `meta_json` |
| `BYOMocapWiLoRHands` | `BYOMocap/3D Recovery` | Step 5 (Hands 3D) | `scripts/local/extract_wilor_hands.py` (`1280 + 3D Wrist ROI`) | `wilor_npz` (`STRING`), `qc_image` (`IMAGE` for native `SaveImage`), `qc_path` (`STRING`) |
| `BYOMocapFuseBodyHands` | `BYOMocap/3D Recovery` | Step 6 (Fusion) | `scripts/local/fuse_body_hands.py` (circular-mean world-yaw alignment) | `fullbody_npz` (`STRING`), `fusion_log` (`STRING`) |
| `BYOMocapBlenderCoupledIK` | `BYOMocap/Retarget & Export` | Step 7 (IK & glTF) | `scripts/local/retarget_coupled_ik.py` (+ `generate_test_rig.py` if `blend_in="AUTO_TEST_RIG"`) | `model_glb_path`, `anims_glb_path`, `blend_out_path`, `qa_scorecard_json` |

- **Environment Isolation**: Every subprocess node accepts an optional `python_exe` (or `blender_exe`) override so FlowHMR, WiLoR-mini, and Blender can run in dedicated virtualenvs/containers without polluting ComfyUI's base Python environment.

---

## 3. Live-Verified Workflows

| File | Scope | Verification Status | Notes |
|---|---|---|---|
| [`byomocap_full_e2e_minimax_h3_api.json`](byomocap_full_e2e_minimax_h3_api.json) | **Full Steps 2–7 E2E** (`LoadImage` → 33B `MiniMaxH3ImageToVideo` → `VAEDecode` → `BYOMocapSaveVideo` → `BYOMocapSpanSR` → `BYOMocapFlowHMR` → `BYOMocapWiLoRHands` + `SaveImage` → `BYOMocapFuseBodyHands` → `BYOMocapBlenderCoupledIK`) | **Live-verified on Colab L4** (single unbroken prompt: `13m55s` total; `MiniMax-H3` 20 steps `7m00s` + `SPAN` `14.1s` + `FlowHMR` `67.6s` + `WiLoR` + `Fuse` + `Blender 5.2.1` → decoupled `.glb`) | ComfyUI API prompt format (`POST /prompt`). Set `smplh_npz` (local) or `drive_root` / `rclone_remote` (Colab). Defaults to `blend_in="AUTO_TEST_RIG"` (minimal MIT procedural smoke-test rig verifying `G1` gameplay contract, `G3` weapon lock, and `.glb` export; replace `blend_in` with a calibrated production `.blend` for full `G2` biomechanics thresholds). |
| [`byomocap_steps3_to_7_api.json`](byomocap_steps3_to_7_api.json) | **Steps 3–7 Downstream E2E** (`BYOMocapSpanSR` → `FlowHMR` → `WiLoR` → `Fuse` → `Blender Coupled IK`) | **Live-verified on Colab L4** (`4m06s` incl. cold FlowHMR pull; `~2m` warm cache) | Generator-agnostic entry point: wire ANY `720p+` slow-motion video (from **Wan 2.1/2.2**, **Kling**, **Seedance**, **Veo**, **HunyuanVideo**) into node `100`. *(Note: the bundled demo path `showcase/videos/input_thrust_1080p.mp4` is already 1080p; on 16 GB T4 GPUs, already-1080p inputs can wire directly into node `20` `BYOMocapFlowHMR` to skip redundant 2× SPAN SR.)* |
| [`span_1080p_upscale.json`](span_1080p_upscale.json) | **Step 3 Only** (Optional UI template) | Reference UI template | Uses native `UpscaleModelLoader` + `ImageUpscaleWithModel` + `VHS_LoadVideo` / `VHS_VideoCombine` (requires [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite); for low host-RAM GPUs, prefer `BYOMocapSpanSR`). |

---

## 4. Using Other Video Generators (Generator-Agnostic Wiring Contract)

To swap **MiniMax-H3** for another `720p+` I2V / FLF2V model (`Wan 2.1 / Wan 2.2`, `Kling`, `Seedance`, `Veo`, `HunyuanVideo`, `LTX-Video`), replace nodes `1`–`11` in `byomocap_full_e2e_minimax_h3_api.json` while keeping the same handoff into `BYOMocapSaveVideo` (node `12`):

```text
LoadImage (showcase/actor_ref/proxy_actor_v2_35deg_master.png)
  └──▶ [Any 720p+ I2V / FLF2V Generator Subgraph: MiniMax-H3, Wan, Kling, Seedance, etc.]
         + Locked-Camera 0.5× Slow-Motion Prompt (see docs/VIDEO_GEN_GUIDE.md)
  └──▶ BYOMocapSaveVideo (native generator FPS, CRF 15, free_comfy_vram=True)
  └──▶ BYOMocapSpanSR → BYOMocapFlowHMR → BYOMocapWiLoRHands → BYOMocapFuseBodyHands → BYOMocapBlenderCoupledIK
```

- Always keep the generator's **native framerate** (e.g., `24 fps` for MiniMax-H3, `16 fps` for Wan 2.1) — never apply 60 fps pixel-space optical-flow interpolation before Steps 4–5.
- For automated Colab L4 end-to-end verification (including model download, server startup with `--fast-disk --cache-none`, prompt submission, and bundle archiving), see [`scripts/colab/run_comfyui_e2e_verify.py`](../../scripts/colab/run_comfyui_e2e_verify.py).
