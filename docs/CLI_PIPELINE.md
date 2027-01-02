# Mode B Standalone Modular CLI Pipeline & Runtime Guide (`8 GB+` CUDA)

This guide covers **Mode B (Standalone Modular CLI with declarative composition)** and **`RuntimeConfig`** — allowing you to run the 4-stage AI-video-to-3D motion pipeline (`Video Gen → 1080p SPAN SR → 3D Extraction → Headless Blender IK & glTF 2.0 Export`) from a single declarative YAML/JSON **`PipelineRecipe`** on **an `8 GB+` consumer CUDA GPU** (with `gem_soma` as the commercial-friendly 3D extraction backend; see [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md) for upstream video-model and `tela` license terms), with zero ComfyUI dependency.

---

## 1. Orthogonal Architecture (Tier 1 × Tier 2 × Tier 3)

BYOMocap keeps orchestration, stage runtimes, and hardware topologies strictly decoupled:

| Tier | Axis | Options in BYOMocap |
|---|---|---|
| **Tier 1 — Orchestration Mode** | How the 4 stages are composed | **Mode A: Full ComfyUI E2E Pipeline** (visual node graph via `comfyui_nodes/`) vs. **Mode B: Standalone Modular CLI** (`scripts/local/run_pipeline.py` declarative YAML/JSON composition or atomic per-stage scripts) |
| **Tier 2 — Stage Backends & `RuntimeConfig`** | Which inference engine & isolated runtime executes each stage | Pluggable `VideoGenerationBackend` (`tela_minimax_h3`, `comfyui_minimax_h3`, custom `--plugin`), `PromptFormatterRegistry` (`minimax_h3_fl2va`, `minimax_h3_ref2va`, `plain_timeline`), `ExtractionBackend` (`gem_soma`, `flowhmr_wilor`, custom `--plugin`), and lightweight per-stage `RuntimeConfig` |
| **Tier 3 — Compute Topology** | Where the runtimes execute | **8 GB+ Local CUDA Workstation** (verified on 8 GB RTX 4060 Laptop), **16–24 GB+ Local Workstation**, or **Cloud / Hybrid GPU** (Colab L4/T4 + local Blender; `tela` on Colab is not yet live-tested) |

> **Key architectural invariant**: Local vs. Cloud is a **Tier 3 deployment topology**, not an orchestration mode. `RuntimeConfig` overrides host binary/cache paths without editing the recipe, while the `PipelineRecipe` selects which backends execute each stage. Note that running `tela` on Colab has not been live-tested in BYOMocap (and upstream `tela` release installers do not include T4 `sm_75`, which requires building from source).

---

## 2. Pluggable Stage Runtimes (`RuntimeConfig`)

`run_pipeline.py` spawns each stage in an isolated subprocess so GPU VRAM is fully reclaimed by the OS between Stage 1 (Video Gen), Stage 2 (SPAN SR), Stage 3 (3D HMR), and Stage 4 (Headless Blender).

Every field in `runtime:` inside a `PipelineRecipe` defaults to empty (`""`, resolving from standard system `PATH` / environment variables / current Python) and can be overridden cleanly via CLI flags without editing the recipe:

| `RuntimeConfig` Field | CLI Flag Override | Default Fallback Order | Purpose |
|---|---|---|---|
| `tela_bin` | `--tela-bin` | `$TELA_BIN` → `tela` on `PATH` → Windows `%LOCALAPPDATA%\tela\bin\tela.exe` (on POSIX, add `~/.local/bin` to `PATH` or pass `--tela-bin` / `$TELA_BIN`) | Native [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) video inference binary (`BUSL-1.1`; see [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md) for `< $1M` revenue/funding/budget terms) |
| `tela_models_dir` | `--tela-models` | `$TELA_MODELS` → `tela` default model root | Root directory containing `diffusion_models/`, `loras/`, `text_encoders/`, and `vae/` |
| `gpu_python` | `--gpu-python` | Current `sys.executable` | Isolated PyTorch/CUDA venv Python (e.g. `.venv-gpu`) for Stage 2 (`SPAN SR`) and Stage 3 (`gem_soma` / `flowhmr_wilor`) |
| `blender_bin` | `--blender-bin` | `$BLENDER_BIN` → `blender` on `PATH` | Headless **Blender 5.2 LTS** executable for Stage 4 IK Retargeting & glTF 2.0 export |
| `model_cache_root` | `--model-cache-root` | Stage script defaults | **Parent directory containing `01_models/`** (works identically for local NVMe mirrors and mounted Colab Google Drive caches; resolves `01_models/upscale_models/2xNomosUni_span_multijpg_ldl.safetensors` and `01_models/gem_soma/`) |
| `work_dir` | `--work-dir` | `<out_dir>/_work` | Persistent working directory for cloned/cached extraction repos (`GEM-X`) and intermediate prompt/segment artifacts |

> **FFmpeg requirement**: Ensure `ffmpeg` and `ffprobe` are available on `PATH` for multi-segment splicing (`splice_video_segments.py`), 1080p SPAN encoding, and `gem_soma` 30 fps clip normalization.

---

## 3. Required Weights Checklist (Exact Filenames by Mode)

Zero model weights are bundled in Git. Obtain `tela` MiniMax-H3, INT4 text encoder (`sfumato-ai/MiniMax-H3-INT4`), Viggle Remake (`Viggle/Viggle-Remake` `int8/`), and LoRA weights from the upstream HuggingFace links in [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md) and place them under your `tela_models_dir` subdirectories (`diffusion_models/`, `loras/`, `text_encoders/`, `vae/`).

### 3.1 Core Stack (`i2v` / `flf2v` + Downstream `1080p SPAN` + Commercial-Clean `gem_soma`)

| Stage / Role | Exact Filename | Subdirectory / Source | Notes |
|---|---|---|---|
| **DiT (`i2v` / `flf2v`)** | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `<tela_models>/diffusion_models/` | Pruned INT8 ConvRot DiT (`--quant dit=int8`, block-streamed on 8 GB VRAM) |
| **8-Step Turbo LoRA** | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | `<tela_models>/loras/` | LightX2V 8-step turbo LoRA folded via `:1.0:fold` (~2× faster than 20-step) |
| **Text Encoder** | `qwen3vl_32b_minimax_h3_int4.safetensors` | `<tela_models>/text_encoders/` | Qwen3-VL 32B INT4 (`--quant text=w4a8`, host-mmap oneshot encode then released) |
| **Video VAE (Default)** | `minimax_h3_video_vae_fp16.safetensors` | `<tela_models>/vae/` | Default for `--quant vae-video-dec=fp16` (recommended for sharp faces/hands) |
| **Video VAE (Optional INT8)** | `minimax_h3_video_vae_int8_convrot.safetensors` | `<tela_models>/vae/` | Only needed if overriding `--quant vae-video-dec=int8` |
| **Audio VAE (Optional)** | `minimax_h3_audio_vae_fp32.safetensors` | `<tela_models>/vae/` | Only needed when enabling audio (presets set `--audio none` by default) |
| **Stage 2 SR** | `2xNomosUni_span_multijpg_ldl.safetensors` | `<model_cache_root>/01_models/upscale_models/` | Deterministic non-diffusion 1080p FP16 upscaler (`CC BY 4.0`, `8.9 MB`) |
| **Stage 3 HMR** | `nvidia/GEM-X` checkpoints + `nvidia/SOMA-X@v0.3.3` + `yolox_humanart.onnx` | `<model_cache_root>/01_models/gem_soma/` (or auto-downloaded into `work_dir`) | Commercial-clean 77-joint whole-body extraction (`~4.21–4.85 GiB` peak VRAM; see [MODEL_DOWNLOADS.md](MODEL_DOWNLOADS.md)) |

### 3.2 Optional Mode-Specific `tela` Weights (`ref2va` & `viggle_swap`)

| Mode | Exact Filename | Subdirectory | Notes |
|---|---|---|---|
| **`ref2va`** (Custom Scene Motion Transfer) | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | `<tela_models>/diffusion_models/` | Reference-to-Video DiT (`<Picture 1>` identity + `<Video 1>` motion guide) |
| **`ref2va`** (6-Step Flex LoRA) | `pika_h3_flex_ref2va_v1_bf16.safetensors` | `<tela_models>/loras/` | Folded via `:1.0:fold` + `--sampler lcm --spark on --spectral speed` |
| **`viggle_swap`** (Fixed-Scene Character Swap) | `viggle_remake_swap_pruned_int8_convrot.safetensors` | `<tela_models>/diffusion_models/` | Dedicated in-place performer swap (`--preset viggle-remake`, `keyframe_until=0.9`) |

---

## 4. Reusable `tela` `VideoPreset` Modes (`configs/video_presets/`)

All four built-in presets are hardware-agnostic (`"vram_budget": "auto"`). `i2v`, `flf2v`, and `ref2va` are live-verified through BYOMocap on an `8 GB` RTX 4060 Laptop GPU; for `viggle_swap`, the underlying standalone `tela` engine (`--preset viggle-remake`) was previously verified on an `8 GB` RTX 4060 at `73f` (`6.82 GiB` peak VRAM) with `:0.28mp` guide capping, **but BYOMocap's `tela_viggle_swap_int8.json` wrapper preset has not been live-tested end-to-end yet, and default 1:1 guide sizing can exceed `8 GB` VRAM without `:0.28mp`**:

| Preset File | Mode | Resolution / Length | Key Flags | Best Use Case |
|---|---|---|---|---|
| [`tela_fl2va_i2v_int8.json`](../configs/video_presets/tela_fl2va_i2v_int8.json) | `i2v` | `1280×704`, `73f @ 24 fps` | `euler`, `cfg=1.0`, `shift=6/3`, 8-step LightX2V `:fold`, `spark=on` | Grounded strikes, lunges, blocks, and idles from 1 pose-matched start anchor (e.g. `thrust_start_anchor_v2.png`) |
| [`tela_fl2va_flf2v_int8.json`](../configs/video_presets/tela_fl2va_flf2v_int8.json) | `flf2v` | `1280×704`, `73f` (or per-segment JSON) | Same as I2V + `--last-frame` + multi-segment `--drop-seam-frames 1` | Extreme airborne/multi-beat acrobatics anchored by 3 keyframes (`Key-A → Key-B → Key-C`, e.g. Leap Slam) |
| [`tela_ref2va_spectral_int8.json`](../configs/video_presets/tela_ref2va_spectral_int8.json) | `ref2va` | Driven by guide video aspect (`--guide-megapixels 0.23`), `73f` | `lcm`, `cfg=1.0`, Pika 6-step `:fold`, `spark=on`, `spectral=speed` | Transferring motion from any external human video (`<Video 1>`) onto `Jet` (`<Picture 1>`) inside a clean studio |
| [`tela_viggle_swap_int8.json`](../configs/video_presets/tela_viggle_swap_int8.json) | `viggle_swap` | Native `viggle-remake` 1:1 guide sizing by default (optional `:0.28mp` per-ref suffix on 8 GB GPUs) | `tela_preset=viggle-remake`, `euler`, `spark=on`, `keyframe_until=0.9`, **omits `--frames`** (clips to guide video length) | Replacing the performer in an existing clip while keeping the original scene and camera untouched |

> **Tip for `viggle_swap` on 8 GB GPUs**: If a high-resolution guide video exceeds 8 GB VRAM under default 1:1 sizing, pass `--ref guide.mp4:0.28mp` to cap guide resolution cleanly without editing the preset JSON.

---

## 5. Declarative `PromptSpec` & `PromptFormatterRegistry`

Instead of hand-crafting brittle model-specific syntax, recipes and CLI calls can pass a model-agnostic structured **`PromptSpec`** (`subjects`, `camera`, `scene`, `summary`, `timeline`, `constraints`, `soundscape`, `music`). `PromptFormatterRegistry` (`scripts/local/prompt_formatters.py`) validates required fields (camera, non-empty monotonic timeline within clip duration) and compiles the spec into the active video backend's exact prompt grammar:

- **`minimax_h3_fl2va`**: Compiles structured `subject_definitions` + `camera` + `scene` + `summary` + `[Shot 1]` timestamped `timeline` beats + `constraints` for `i2v` / `flf2v`.
- **`minimax_h3_ref2va`**: Compiles the 6-section MiniMax-H3 Ref2VA contract (`subject_definitions`, `summary` with `[reference generation]` / `[video editing + reference generation]`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`).
- **`plain_timeline`**: Model-agnostic readable timeline prompt fallback for other video generators.
- **Extensible**: Register custom formatters for new video models via `--plugin` (`register_prompt_formatter(prompt_registry)`).
- **Single-pass scope**: `prompt_spec` cannot be combined with multi-segment `segments` (`scripts/local/video_backends.py` raises `ValueError`; multi-segment FLF2V recipes supply per-segment raw `prompt` strings).

### Reusable Starter Templates & Examples
- [`configs/prompt_templates/static_35deg_mocap.template.yaml`](../configs/prompt_templates/static_35deg_mocap.template.yaml) — Generic static 35° oblique mocap capture template (`i2v` / `flf2v`).
- [`configs/prompt_templates/ref2va_inherit_camera.template.yaml`](../configs/prompt_templates/ref2va_inherit_camera.template.yaml) — Generic Ref2VA / Viggle Swap motion-transfer template (`<Picture 1>` + `<Video 1>`).
- [`configs/examples/tela_thrust_gemsoma.example.yaml`](../configs/examples/tela_thrust_gemsoma.example.yaml) — Complete 4-stage `PipelineRecipe` with inline `prompt_spec`.
- [`configs/examples/tela_pattern_d_previs.example.yaml`](../configs/examples/tela_pattern_d_previs.example.yaml) — Complete 4-stage Pattern D (`Previs-Guided Ref2VA`) `PipelineRecipe` for Pole-Spin Kick using bundled `refs` and `pins: "none,0,106"`.
- [`configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml`](../configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml) — Complete Jet v2 Ref2VA `PromptSpec` example.

---

## 6. Running Mode B Declarative Pipelines (`run_pipeline.py`)

### 6.1 CPU-Only Dry Run (Zero GPU / Weights Needed)
Validate your recipe, compile `PromptSpec`, and inspect all 4 resolved stage commands before allocating GPU time:

```bash
# 0. One-time core environment setup (installs PyYAML & CLI dependencies):
uv sync

# 1. Validate recipe & compile PromptSpec without GPU or model weights:
uv run --no-sync python scripts/local/run_pipeline.py \
  --recipe configs/examples/tela_thrust_gemsoma.example.yaml \
  --dry-run \
  --summary-json outputs/tela_thrust_gemsoma/dry_run_summary.json
```

### 6.2 Full 4-Stage Execution (`8 GB+` Local CUDA or Cloud GPU)
Pass your machine's runtime paths via CLI flags (leaving the shared YAML recipe 100% machine-agnostic). Setting `blend_in: "AUTO_TEST_RIG"` auto-generates the MIT procedural `TestRig54` mannequin for smoke verification; swap in your production character `.blend` and matching `--rig-profile` for shipping assets:

```bash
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

### 6.3 Resumable Partial Stage Execution (`--from-stage` / `--to-stage`)
Valid stage names: `video_gen`, `span_sr`, `extract`, `retarget`.

```bash
# Re-run Stage 2 -> Stage 4 from an existing 720p raw video:
uv run --no-sync python scripts/local/run_pipeline.py \
  --recipe configs/examples/tela_thrust_gemsoma.example.yaml \
  --from-stage span_sr --to-stage retarget \
  --input-video outputs/tela_thrust_gemsoma/video/tela_thrust_raw.mp4 \
  --gpu-python /path/to/.venv-gpu/bin/python \
  --blender-bin /path/to/blender

# Re-run Stage 4 retargeting only from an existing CanonicalMotion v3 NPZ:
uv run --no-sync python scripts/local/run_pipeline.py \
  --recipe configs/examples/tela_thrust_gemsoma.example.yaml \
  --from-stage retarget \
  --input-npz outputs/tela_thrust_gemsoma/extract/tela_thrust_gem_soma_canonical_v3.npz \
  --blender-bin /path/to/blender
```

### 6.4 Standalone Video Generation (`run_video_gen.py`)
Use `scripts/local/run_video_gen.py` when generating multi-segment FLF2V or Ref2VA clips directly (note: the committed `jet_ref2va_motion_transfer.prompt.example.yaml` has been validated via `--dry-run` only, and `path/to/external_motion_guide.mp4` is user-supplied and not bundled in this repository):

```bash
# Ref2VA external-video motion transfer onto Jet v2 (dry-run; remove --dry-run to execute):
uv run --no-sync python scripts/local/run_video_gen.py \
  --backend tela_minimax_h3 --mode ref2va \
  --preset configs/video_presets/tela_ref2va_spectral_int8.json \
  --ref showcase/actor_ref/proxy_actor_v2_turnaround_3view.png \
  --ref path/to/external_motion_guide.mp4 \
  --prompt-spec configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml \
  --frames 73 --seed 42 \
  --out-mp4 outputs/jet_ref2va_motion_transfer/jet_v2_transfer.mp4 \
  --dry-run
```

### 6.5 Pattern D: Previs-Guided Ref2VA (Existing `--ref` and `--pins`)
**Pattern D** runs an upstream **`3D Previs`** video through the existing `tela_minimax_h3` `ref2va` path. See [VIDEO_GEN_GUIDE.md](VIDEO_GEN_GUIDE.md#2-capture-patterns-i2v-multi-stage-flf2v-external-video-ref2va-and-previs-guided-ref2va) for `primitive blockout` and `articulated mannequin` guidance. When pinning keyframes, `--pins` requires **one comma-separated entry per raw image `--ref`** (video `--ref`s are excluded). Use `none` for unpinned images, or omit `--pins` when every image ref is unpinned. The bundled `tela_pattern_d_previs.example.yaml` recipe below is verified end-to-end on an 8 GB GPU (see [§7.1](#71-summary-across-all-four-verified-scenarios)); the standalone `run_video_gen.py` command uses a shortened prompt and is dry-run validated only:

```bash
# 4-stage Mode B dry-run using the bundled Pattern D Pole-Spin Kick recipe (pins "none,0,106", 107f):
uv run --no-sync python scripts/local/run_pipeline.py \
  --recipe configs/examples/tela_pattern_d_previs.example.yaml \
  --dry-run \
  --summary-json outputs/tela_pattern_d_previs/dry_run_summary.json

# Direct Stage 1 invocation with bundled Pole-Spin Kick refs (remove --dry-run to execute):
uv run --no-sync python scripts/local/run_video_gen.py \
  --backend tela_minimax_h3 --mode ref2va \
  --preset configs/video_presets/tela_ref2va_spectral_int8.json \
  --ref showcase/actor_ref/proxy_actor_v2_turnaround_3view.png \
  --ref showcase/keyframes/polespin_start_anchor_v2.jpg \
  --ref showcase/keyframes/polespin_end_anchor_v2.jpg \
  --ref showcase/videos/previs_polespin_107f.mp4 \
  --pins none,0,106 \
  --frames 107 --seed 42 \
  --prompt "Smooth 0.5x slow-motion studio capture matching <Video 1> on Jet from <Picture 1>, starting at <Picture 2> and ending at <Picture 3>." \
  --out-mp4 outputs/tela_pattern_d_previs/pattern_d_raw.mp4 \
  --dry-run
```

---

## 7. Verified Empirical 8 GB Local CUDA Benchmarks

Three workflows below ran all 4 stages end-to-end (`#109`, `#113`, `#142`) and one (`#112`) ran Stages 1–3 on a consumer **8 GB VRAM laptop GPU** (`NVIDIA GeForce RTX 4060 Laptop GPU`, `8188 MiB`, `sm_89`, `sfumato - tela v0.5.26`, Windows 11, 64 GB host RAM) with **zero OOM** and full subprocess VRAM reclamation between stages.

### 7.1 Summary Across All Four Verified Scenarios

| Scenario & Run | Stage 1 (`video_gen`) | Stage 2 (`span_sr`) | Stage 3 (`gem_soma`) | Stage 4 (`retarget`) | Total Wall-Clock | Peak VRAM (Stage 1 / Stage 3) | Key Result |
|---|---|---:|---:|---:|---:|---:|---|
| **1. Single-Stage I2V — Jet v2 Staff Thrust** (`#109`, `tela_thrust_gemsoma.example.yaml`) | `170.8 s` (`73f @ 24 fps`) | `13.3 s` | `76.8 s` (`T=91 @ 30 fps`) | `~15 s` (`TestRig54` + QA) | **`4m36s`** (`275.8 s`, 4 stages) | **`7.38 GiB`** / **`4.21 GiB`** | `floor_drift 1.11 cm`, `100%` hands; `gameplay_contract` & `weapon_lock` (`0.0/0.0 cm`) **PASS**, `biomechanics` **FAIL** on untuned `TestRig54` |
| **2. Two-Stage FLF2V + Splice — Jet v2 Leap Slam** (`#112`, `input_leap_slam_v2_1080p.mp4`) | `350.8 s` (S1 `73f` `195.0 s` + S2 `56f` `151.0 s` → `128f @ 24 fps`) | `29.7 s` (`4.08 MB`) | `119.0 s` (`T=160 @ 30 fps`) | *(not run; Stages 1–3 only)* | **`8m20s`** (`499.5 s`, Stages 1–3) | **`7.67 GiB`** / **`4.73 GiB`** | Continuous `f70–75` splice, 10/10 cyan bands, **`floor_drift 0.47 cm`**, `100%` hands (see caveats below) |
| **3. Ref2VA Motion Transfer — Jet v2 Basketball Drill** (`#113`, `ref2va_jet_v2_basketball_drill_1080p.mp4`) | `184.3 s` (`1312×736`, `73f @ 24 fps`, Pika 6-step + `--spectral speed`) | `~15 s` (`2.20 MB`) | `86.3 s` (`T=91 @ 30 fps`) | `18.2 s` (`BYORig64`) / `~20 s` (`TestRig54`) | **`~5m04s`** (`~304 s`, 4 stages on `BYORig64`) | **`7.46 GiB`** / **`4.85 GiB`** | Zero sparkles, full-body framing, `floor_drift 2.81 cm`, `100%` hands; unarmed `Motion Quality Gate` **`overall_pass: true`** on both rigs |
| **4. Previs-Guided Ref2VA — Jet v2 Pole-Spin Kick** (`#142`, `tela_pattern_d_previs.example.yaml`) | `338.5 s` (`1312×736`, `107f @ 24 fps`, Pika 6-step + `--spectral speed`, `pins="none,0,106"`) | `41.3 s` (`3.05 MB`) | `146.6 s` (`T=134 @ 30 fps`) | `13.4 s` (`TestRig54` + QA) | **`9m00s`** (`540.1 s`, 4 stages) | **`8.00 GiB`** / **`4.23 GiB`** | `floor_drift 12.4 cm`, `100%` hands, `weapon_lock` (`0.0/0.0 cm`) **PASS**, `min_sole 1.1 cm`, `min_chest 24.3 cm`, `biomechanics` **FAIL** under upright default wrist-bend limits, `.glb` exported |

**Detailed Scorecards & Honest Caveats**:
- **Scenario 1 (Staff Thrust, `#109` vs. `#102` Run C)**: In `#109` (`PromptSpec` via `minimax_h3_fl2va`), `pelvis_lunge_span_m = 0.3608 m`; untuned `TestRig54` failed `biomechanics` (`max_wb_R = 32.7° > 32°`, `max_wb_L = 67.2°`, `min_chest_cm = 17.1 cm < 22 cm`). Earlier `#102` Run C (raw prose prompt) completed all 4 stages in `283.7 s` (`4m44s`: `168.8 s` / `19.1 s` / `87.0 s` / `8.8 s`, peak `7.37 GiB` / `4.29 GiB`, `floor_drift_cm = 0.20 cm`, `pelvis_lunge_span_m = 0.3583 m`, same `biomechanics` FAIL on untuned `TestRig54`).
- **Scenario 2 (Leap Slam v2, `#112`)**: Ran Stages 1–3 only (`pelvis_lunge_span_m = 0.3263 m`). Observed visual caveats: subtle front-shaft flex across `f106–113` (noticeable `f108–111`, peak `2.11%` at `f110` vs. `0.80%` still baseline), and the raised staff tip crosses the top frame edge in `35/128` frames (`f29–51`, `f84–95`).
- **Scenario 3 (Basketball Drill Ref2VA, `#113`)**: Passed unarmed `Motion Quality Gate` on both rigs (`BYORig64`: `min_chest = 20.1 cm`, `min_sole = 0.2 cm`). Caveats: unarmed `ik-hand` transfers wrist position + thumb/index curl (not wrist rotation; `max_wb = 0°` and `mean_palm_Z = 1.0` are solver/fallback constants), and rear-foot toes clip slightly below floor in `f7–12` (at the time of `#113`, `min_sole_cm` measured only ankle head, not pitched toes).
- **Scenario 4 (Pole-Spin Kick Previs-Guided Ref2VA, `#142`)**: Ran `configs/examples/tela_pattern_d_previs.example.yaml` end-to-end on commit `1e31e08` (after the `#140` / `#141` leg-length fix). Stage 1 generation took `336.7 s` (`tela` reported `peak_vram=8.00 GiB`; `nvidia-smi` observed `6.89 GiB`, zero OOM). Stage 2 SPAN encode took `20.9 s` (`41.3 s` wall-clock). Stage 3 `gem_soma` took `144.5 s` internal (`122.9 s` infer, `4.23 GiB`, `100%` hands). Stage 4 exported a `0.28 MB` 60fps `.glb` on `TestRig54` (`weapon_lock PASS` at `0.0/0.0 cm`, `min_chest_cm = 24.3 cm`, `min_sole_cm = 1.1 cm`, `gameplay_contract PASS`). Caveats:
  - **Vertical floor drift (`12.4 cm`)**: The opening stance sits `12.4 cm` higher than the landing in the recovered clip; `min_sole_cm = 1.1 cm` reports only the clip minimum.
  - **Wrist-bend limit**: `biomechanics` failed upright defaults (`max_wb_R = 46.1°`, `max_wb_L = 54.4°` > `35.0°`), and `gameplay_contract PASS` is uninformative on a stationary vertical pole.
  - **Camera roll error (`9.6°`)**: Estimated static `cam_R_w2c` has `-9.59°` roll (`-19.29°` pitch), which rotates the `SourceCam` overlay.
  - **No leg-contrast plugin**: Airborne leg chambering is looser than in [CASE_STUDY_POLE_SPIN.md](CASE_STUDY_POLE_SPIN.md) (`#125`, `BYORig64` + external `stylized:airborne_leg_contrast` plugin, `5.58 GiB` Stage 3 peak).

### 7.2 Practical Lessons for 8 GB Workstations & Cloud GPUs
- **Keep `LightX2V 8-step` LoRA for I2V / FLF2V**: Controlled A/B tests in `#102` (using a timestamped 4-beat raw text prompt and `thrust_start_anchor_v2.png`) confirmed `LightX2V 8-step` runs **~2× faster** than 20-step undistilled `res_multistep` (`2m49s` vs `5m32s`) while delivering comparable explosive strike amplitude (`pelvis_lunge_span_m = 0.358 m` vs `0.366 m`, within `~2%`).
- **Separate Identity Reference Sheets from Action Start Anchors**: `proxy_actor_v2_35deg_master.png` and `proxy_actor_v2_turnaround_3view.png` are identity/appearance sheets for `<Picture 1>` in Ref2VA or ImageGen conditioning — starting a two-handed combat I2V clip directly from a one-handed standing sheet can cause mid-clip grip switching and prop clipping.
- **Cloud GPU Portability (Colab T4 / L4 — not yet live-tested with `tela`)**: Running Mode B `tela` + `gem_soma` on Colab has **not been live-tested** in BYOMocap yet. In addition, upstream [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela#readme) release installers do not include T4 (`sm_75`) — Colab T4 requires building `tela` from source. On supported GPUs (e.g. L4 `sm_89`), override `RuntimeConfig` paths (`--model-cache-root /content/drive/MyDrive/byomocap`) to reuse cached SPAN SR & `gem_soma` weights across sessions.
