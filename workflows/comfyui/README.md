# BYOMocap ComfyUI Custom Nodes & Workflows

**BYOMocap** supports **Dual-Mode Orchestration** over a single codebase with zero duplicated CV or IK logic:

1. **Mode A — Full ComfyUI E2E Pipeline (Steps 2–7)**: Clone or symlink this repository directly into `ComfyUI/custom_nodes/BYOMocap` and run the entire pipeline—from **Jet** (`proxy_actor_v2_35deg_master.png`) and open-source 33B **MiniMax-H3** video generation (`1280×704 @ 24 fps`, `0.5×` slow-mo) through 1080p SPAN SR, FlowHMR, WiLoR-mini, world fusion, and headless Blender IK Retargeting → decoupled `glTF 2.0 (.glb)`—inside **one single ComfyUI graph**.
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
> /path/to/comfyui-venv/bin/python main.py --listen 127.0.0.1 --port 8188 --fast-disk --cache-none
> ```
> `--fast-disk` keeps DynamicVRAM weights disk-backed in reclaimable OS page cache (`~26 GiB` active RAM during 33B sampling, zero speed penalty), and `BYOMocapSaveVideo` flushes ComfyUI VRAM and host RAM pins (`unload_all_models` + `free_pins` + `cleanup_models_gc` + `malloc_trim(0)`) before handing off to `BYOMocapSpanSR` and `BYOMocapFlowHMR`.

---

## 2. Built-In BYOMocap Custom Nodes (`comfyui_nodes/`)

| Node (`class_type`) | Category | Step | Underlying Atomic CLI | Key Outputs |
|---|---|---|---|---|
| `BYOMocapSaveVideo` | `BYOMocap/Video` | Step 2→3 Bridge | Streaming `ffmpeg` (`libx264`, `yuv420p`) + ComfyUI VRAM/RAM flush | `video_path` (`STRING`), `frame_count` (`INT`) |
| `BYOMocapSpliceVideos` | `BYOMocap/Video` | Step 2 Pattern B Splice | `scripts/local/splice_video_segments.py` (frame-accurate `ffmpeg` seam dedup) | `spliced_video_path` (`STRING`), `total_frames` (`INT`), `splice_meta_json` (`STRING`) |
| `BYOMocapSpanSR` | `BYOMocap/Video` | Step 3 (1080p SR) | `scripts/colab/run_span_sr_1080p.py` (streaming FP16, `< 200 MB` RAM) | `video_1080p_path` (`STRING`) |
| `BYOMocapExtract3D` | `BYOMocap/3D Recovery` | Steps 4–6 (Pluggable 3D) | `scripts/local/run_extract.py` (`--backend gem_soma` / `flowhmr_wilor` / `--plugin`, `--commercial-only`) | `canonical_npz`, `native_sidecar_npz`, `license_tier`, `telemetry_json` |
| `BYOMocapFlowHMR` | `BYOMocap/3D Recovery` | Step 4 (Body 3D) | `scripts/colab/run_flowhmr_extract.py` (`--static_camera`, `--checkpoint base\|rl_smooth\|both`) | `flowhmr_fk_npz`, `flowhmr_rl_smooth_fk_npz`, `meta_json` |
| `BYOMocapWiLoRHands` | `BYOMocap/3D Recovery` | Step 5 (Hands 3D) | `scripts/local/extract_wilor_hands.py` (`1280 + 3D Wrist ROI`) | `wilor_npz` (`STRING`), `qc_image` (`IMAGE` for native `SaveImage`), `qc_path` (`STRING`) |
| `BYOMocapFuseBodyHands` | `BYOMocap/3D Recovery` | Step 6 (Fusion) | `scripts/local/fuse_body_hands.py` (circular-mean world-yaw alignment) | `fullbody_npz` (`STRING`), `fusion_log` (`STRING`) |
| `BYOMocapBlenderIKRetarget` | `BYOMocap/Retarget & Export` | Step 7 (IK & glTF) | `scripts/local/retarget_motion.py` (+ `generate_test_rig.py` if `blend_in="AUTO_TEST_RIG"`) | `model_glb_path`, `anims_glb_path`, `blend_out_path`, `qa_scorecard_json` |

- **Environment Isolation**: Every subprocess node accepts an optional `python_exe` (or `blender_exe`) override so FlowHMR, WiLoR-mini, and Blender can run in dedicated virtualenvs/containers without polluting ComfyUI's base Python environment.
- **Export Filenames & CLI-Only `--anims-out`**: `BYOMocapBlenderIKRetarget` preserves its 4-output `(model_glb_path, anims_glb_path, blend_out_path, qa_scorecard_json)` signature using `--export-glb-dir` and automatically resolves optional `rig_profile["export_names"]` overrides (`character_model.glb` / `character_anims.glb` by default). For animation-only exports that skip writing the character model `.glb`, invoke `scripts/local/retarget_motion.py --anims-out <file.glb>` via CLI (Mode B).

---

## 3. Built-In Workflows

| File | Scope | Verification Status | Notes |
|---|---|---|---|
| [`byomocap_full_e2e_minimax_h3_api.json`](byomocap_full_e2e_minimax_h3_api.json) | **Pattern A · Full Steps 2–7 E2E (Single-Stage I2V)** (`LoadImage` → 33B `MiniMaxH3ImageToVideo` → `VAEDecode` → `BYOMocapSaveVideo` → `BYOMocapSpanSR` → `BYOMocapFlowHMR` → `BYOMocapWiLoRHands` + `SaveImage` → `BYOMocapFuseBodyHands` → `BYOMocapBlenderIKRetarget`) | **Live-verified on Colab L4** (single unbroken prompt: `13m55s` total; `MiniMax-H3` 20 steps `7m00s` + `SPAN` `14.1s` + `FlowHMR` `67.6s` + `WiLoR` + `Fuse` + `Blender 5.2.1` → decoupled `.glb`) | Best for grounded continuous strikes (e.g. **Staff Thrust**). ComfyUI API prompt format (`POST /prompt`). Set `smplh_npz` (local) or mounted `drive_root` (Colab). Defaults to `blend_in="AUTO_TEST_RIG"` (minimal MIT procedural smoke-test rig; when replacing with a calibrated production `.blend`, also select its matching `rig_profile` for full Biomechanics thresholds). |
| [`byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json`](byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json) | **Pattern B · Full Steps 2–7 E2E (Two-Stage FLF2V + Seamless Splice)** (`Key-A + Key-B → S1 FLF2V → SaveVideo (flush)` & `Key-B + Key-C → S2 FLF2V → SaveVideo (flush)` → `BYOMocapSpliceVideos (drop_seam_frames=1)` → `BYOMocapSpanSR` → `FlowHMR` → `WiLoR` + `SaveImage` → `Fuse` → `BYOMocapBlenderIKRetarget`) | **Live-verified on Colab L4** (single unbroken prompt: `26m01s` graph / `31m23s` incl. cold setup; `MiniMax-H3` `length=57/41` decoded `73f + 56f − 1f/seam = 128f` spliced zero-OOM + `FlowHMR` `85.8s`, `1.03 cm` floor drift, `2.81 mm` jitter + `WiLoR` + `Blender 5.2.1` `weapon_lock PASS` `0.00/0.00 cm` → decoupled `.glb`) | Best for extreme airborne or multi-beat actions (e.g. **Leap Slam**). Copy `showcase/keyframes/leap_slam_key_{a_launch,b_apex,c_impact}.png` into `ComfyUI/input/`. Supports 2–4 segments natively in `BYOMocapSpliceVideos` (or chain multiple splice nodes). Defaults to `blend_in="AUTO_TEST_RIG"` (minimal MIT procedural smoke-test rig; when swapping in a calibrated production `.blend`, also select its matching `rig_profile`; `thrust_leap_slam.json` pairs Leap Slam with the `vertical_cleave` `QualityGateContract`). |
| [`byomocap_steps3_to_7_api.json`](byomocap_steps3_to_7_api.json) | **Steps 3–7 Downstream E2E (FlowHMR+WiLoR)** (`BYOMocapSpanSR` → `FlowHMR` → `WiLoR` → `Fuse` → `BYOMocapBlenderIKRetarget`) | **Live-verified on Colab L4** (`4m06s` incl. cold FlowHMR pull; `~2m` warm cache) | Generator-agnostic entry point: wire ANY `720p+` slow-motion video (from **Wan 2.1/2.2**, **Kling**, **Seedance**, **Veo**, **HunyuanVideo**) into node `100`. *(Note: the bundled demo path `showcase/videos/input_thrust_1080p.mp4` is already 1080p; on 16 GB T4 GPUs, already-1080p inputs can skip redundant 2× SPAN SR by wiring BOTH node `20` `BYOMocapFlowHMR` and node `21` `BYOMocapWiLoRHands` directly to the original 1080p clip instead of node `100`.)* |
| [`byomocap_gem_soma_extract.json`](byomocap_gem_soma_extract.json) | **Steps 3–7 Commercial-Clean SMPL-Free E2E** (`BYOMocapSpanSR` → `BYOMocapExtract3D (gem_soma, commercial_only=true)` → `BYOMocapBlenderIKRetarget`) | **Schema & CLI-verified** (underlying `run_gem_soma_extract.py` + Blender IK Retargeting live-verified on Colab L4) | Zero SMPL-H / MANO / WiLoR / Ultralytics AGPL. Outputs `CanonicalMotion v3` (`somaskel77`) directly into `BYOMocapBlenderIKRetarget` (`thrust_leap_slam_gem_soma.json`). Pass an isolated `python_exe` if running `GEM-X` in a separate venv from ComfyUI. |
| [`span_1080p_upscale.json`](span_1080p_upscale.json) | **Step 3 Only** (Optional UI template) | Reference UI template | Uses native `UpscaleModelLoader` + `ImageUpscaleWithModel` + `VHS_LoadVideo` / `VHS_VideoCombine` (requires [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite); for low host-RAM GPUs, prefer `BYOMocapSpanSR`). |

> **Colab Model Cache Note:** The legacy `rclone_remote` input on `BYOMocapFlowHMR` and all headless `rclone` paths have been retired (do not use `rclone` on Colab; see `googlecolab/google-colab-cli#364`). On Colab, mount Google Drive natively and pass `drive_root`—see [`docs/MODEL_DOWNLOADS.md`](../../docs/MODEL_DOWNLOADS.md) for setup instructions.

---

## 4. Choosing Pattern A vs. Pattern B & Swapping Video Generators

Select the workflow topology that fits your motion's complexity—both share the exact same downstream 3D nodes:

- **Pattern A (Single-Stage I2V — `byomocap_full_e2e_minimax_h3_api.json`)**: 1 start anchor (`first_frame`) → `BYOMocapSaveVideo` → `BYOMocapSpanSR` → Steps 4–7.
- **Pattern B (Multi-Stage FLF2V + Splice — `byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json`)**: Each stage runs `first_frame` + `last_frame` → `BYOMocapSaveVideo (free_comfy_vram=True)` (flushing 33B weights between stages so host RAM stays safely below 52 GiB instead of stacking uncompressed FP32 tensors in `ImageBatch`) → `BYOMocapSpliceVideos (drop_seam_frames=1)` → `BYOMocapSpanSR` → Steps 4–7.

To swap **MiniMax-H3** for another `720p+` I2V / FLF2V model (`Wan 2.1 / Wan 2.2`, `Kling`, `Seedance`, `Veo`, `HunyuanVideo`, `LTX-Video`), replace the generator subgraph while keeping the same handoff into `BYOMocapSaveVideo` (and `BYOMocapSpliceVideos` for Pattern B):

```text
Pattern A: LoadImage (Start) ──▶ [I2V Generator] ──▶ BYOMocapSaveVideo ────────────────────────────┐
Pattern B: Key-A/B/C ──▶ [FLF2V S1 & S2] ──▶ BYOMocapSaveVideo (S1/S2) ──▶ BYOMocapSpliceVideos ──┴─▶ BYOMocapSpanSR → [BYOMocapExtract3D (gem_soma) OR FlowHMR → WiLoR → Fuse] → Blender IK
```

- Always keep the generator's **native framerate** (e.g., `24 fps` for MiniMax-H3, `16 fps` for Wan 2.1) — never apply 60 fps pixel-space optical-flow interpolation before Steps 4–5.
- For automated Colab L4 end-to-end verification of **both** patterns (`--mode single_i2v` or `--mode flf2v_2stage`), see [`scripts/colab/run_comfyui_e2e_verify.py`](../../scripts/colab/run_comfyui_e2e_verify.py).
