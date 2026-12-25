# Mode B Standalone Modular CLI Pipeline & Runtime Guide (`8 GB+` CUDA)

This guide covers **Mode B (Standalone Modular CLI with declarative composition)** and **`RuntimeConfig`** — allowing you to run the entire 4-stage AI-video-to-3D motion pipeline (`Video Gen → 1080p SPAN SR → Commercial-Clean 3D Extraction → Headless Blender IK & glTF 2.0 Export`) from a single declarative YAML/JSON **`PipelineRecipe`** on **any `8 GB+` consumer CUDA GPU** (or cloud GPU such as Colab T4/L4), with zero ComfyUI dependency.

---

## 1. Orthogonal Architecture (Tier 1 × Tier 2 × Tier 3)

BYOMocap keeps orchestration, stage runtimes, and hardware topologies strictly decoupled:

| Tier | Axis | Options in BYOMocap |
|---|---|---|
| **Tier 1 — Orchestration Mode** | How the 4 stages are composed | **Mode A: Full ComfyUI E2E Pipeline** (visual node graph via `comfyui_nodes/`) vs. **Mode B: Standalone Modular CLI** (`scripts/local/run_pipeline.py` declarative YAML/JSON composition or atomic per-stage scripts) |
| **Tier 2 — Stage Backends & `RuntimeConfig`** | Which inference engine & isolated runtime executes each stage | Pluggable `VideoGenerationBackend` (`tela_minimax_h3`, `comfyui_minimax_h3`, custom `--plugin`), `PromptFormatterRegistry` (`minimax_h3_fl2va`, `minimax_h3_ref2va`, `plain`), `ExtractionBackend` (`gem_soma`, `flowhmr_wilor`, custom `--plugin`), and lightweight per-stage `RuntimeConfig` |
| **Tier 3 — Compute Topology** | Where the runtimes execute | **8 GB+ Local CUDA Workstation** (all 4 stages local), **16–24 GB+ Local Workstation**, or **Cloud / Hybrid GPU** (Colab T4/L4 + local Blender) |

> **Key architectural invariant**: Local vs. Cloud is a **Tier 3 deployment topology**, not an orchestration mode. You can run Mode B (`tela` + `gem_soma`) on a local 8 GB laptop GPU *or* on a cloud Colab T4/L4 VM using the exact same `PipelineRecipe` and overriding only `RuntimeConfig` paths.

---

## 2. Pluggable Stage Runtimes (`RuntimeConfig`)

`run_pipeline.py` spawns each stage in an isolated subprocess so GPU VRAM is fully reclaimed by the OS between Stage 1 (Video Gen), Stage 2 (SPAN SR), Stage 3 (3D HMR), and Stage 4 (Headless Blender).

Every field in `runtime:` inside a `PipelineRecipe` defaults to empty (`""`, resolving from standard system `PATH` / environment variables / current Python) and can be overridden cleanly via CLI flags without editing the recipe:

| `RuntimeConfig` Field | CLI Flag Override | Default Fallback Order | Purpose |
|---|---|---|---|
| `tela_bin` | `--tela-bin` | `$TELA_BIN` → `tela` on `PATH` → platform default (`%LOCALAPPDATA%\tela\bin\tela.exe` on Windows, `~/.local/bin/tela` on POSIX) | Native [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) video inference binary (`BUSL-1.1`, free under $1M revenue) |
| `tela_models_dir` | `--tela-models` | `$TELA_MODELS` → `tela` default model root | Root directory containing `diffusion_models/`, `loras/`, `text_encoders/`, and `vae/` |
| `gpu_python` | `--gpu-python` | Current `sys.executable` | Isolated PyTorch/CUDA venv Python (e.g. `.venv-gpu`) for Stage 2 (`SPAN SR`) and Stage 3 (`gem_soma` / `flowhmr_wilor`) |
| `blender_bin` | `--blender-bin` | `$BLENDER_BIN` → `blender` on `PATH` | Headless **Blender 5.2 LTS** executable for Stage 4 IK Retargeting & glTF 2.0 export |
| `model_cache_root` | `--model-cache-root` | Stage script defaults | **Parent directory containing `01_models/`** (works identically for local NVMe mirrors and mounted Colab Google Drive caches; resolves `01_models/upscale_models/2xNomosUni_span_multijpg_ldl.safetensors` and `01_models/gem_soma/`) |
| `work_dir` | `--work-dir` | `<out_dir>/_work` | Persistent working directory for cloned/cached extraction repos (`GEM-X`) and intermediate prompt/segment artifacts |

> **FFmpeg requirement**: Ensure `ffmpeg` and `ffprobe` are available on `PATH` for multi-segment splicing (`splice_video_segments.py`), 1080p SPAN encoding, and `gem_soma` 30 fps clip normalization.

---

## 3. Required Weights Checklist (Exact Filenames by Mode)

Zero model weights are bundled in Git. Place `tela` weights under your `tela_models_dir` subdirectories (`diffusion_models/`, `loras/`, `text_encoders/`, `vae/`).

### 3.1 Core Stack (`i2v` / `flf2v` + Downstream `1080p SPAN` + Commercial-Clean `gem_soma`)

| Stage / Role | Exact Filename | Subdirectory / Source | Notes |
|---|---|---|---|
| **DiT (`i2v` / `flf2v`)** | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `<tela_models>/diffusion_models/` | Pruned INT8 ConvRot DiT (`--quant dit=int8`, block-streamed on 8 GB VRAM) |
| **8-Step Turbo LoRA** | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | `<tela_models>/loras/` | LightX2V 8-step turbo LoRA folded via `:1.0:fold` (~2× faster than 20-step) |
| **Text Encoder** | `qwen3vl_32b_minimax_h3_int4.safetensors` | `<tela_models>/text_encoders/` | Qwen3-VL 32B INT4 (`--quant text=w4a8`, host-mmap oneshot encode then released) |
| **Video VAE (Default)** | `minimax_h3_video_vae_fp16.safetensors` | `<tela_models>/vae/` | Default for `--quant vae-video-dec=fp16` (recommended for sharp faces/hands) |
| **Video VAE (Optional INT8)** | `minimax_h3_video_vae_int8_convrot.safetensors` | `<tela_models>/vae/` | Only needed if overriding `--quant vae-video-dec=int8` |
| **Audio VAE (Optional)** | `minimax_h3_audio_vae_fp32.safetensors` | `<tela_models>/vae/` | Only needed when enabling audio (presets set `--audio none` by default) |
| **Stage 2 SR** | `2xNomosUni_span_multijpg_ldl.safetensors` | `<model_cache_root>/01_models/upscale_models/` | Deterministic zero-hallucination 1080p FP16 upscaler (`CC BY 4.0`, `8.9 MB`) |
| **Stage 3 HMR** | `nvidia/GEM-X` checkpoints + `nvidia/SOMA-X@v0.3.3` + `yolox_humanart.onnx` | `<model_cache_root>/01_models/gem_soma/` (or auto-downloaded into `work_dir`) | Commercial-clean 77-joint whole-body extraction (`~4.3–4.9 GB` peak VRAM; see [MODEL_DOWNLOADS.md](MODEL_DOWNLOADS.md)) |

### 3.2 Optional Mode-Specific `tela` Weights (`ref2va` & `viggle_swap`)

| Mode | Exact Filename | Subdirectory | Notes |
|---|---|---|---|
| **`ref2va`** (Custom Scene Motion Transfer) | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | `<tela_models>/diffusion_models/` | Reference-to-Video DiT (`<Picture 1>` identity + `<Video 1>` motion guide) |
| **`ref2va`** (6-Step Flex LoRA) | `pika_h3_flex_ref2va_v1_bf16.safetensors` | `<tela_models>/loras/` | Folded via `:1.0:fold` + `--sampler lcm --spark on --spectral speed` |
| **`viggle_swap`** (Fixed-Scene Character Swap) | `viggle_remake_swap_pruned_int8_convrot.safetensors` | `<tela_models>/diffusion_models/` | Dedicated in-place performer swap (`--preset viggle-remake`, `keyframe_until=0.9`) |

---

## 4. Reusable `tela` `VideoPreset` Modes (`configs/video_presets/`)

All four built-in presets are hardware-agnostic (`"vram_budget": "auto"`) and run out-of-the-box on any `8 GB+` CUDA GPU:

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
- **`plain`**: Model-agnostic readable prose fallback for other video generators.
- **Extensible**: Register custom formatters for new video models via `--plugin` (`register_prompt_formatter(prompt_registry)`).

### Reusable Starter Templates & Examples
- [`configs/prompt_templates/static_35deg_mocap.template.yaml`](../configs/prompt_templates/static_35deg_mocap.template.yaml) — Generic static 35° oblique mocap capture template (`i2v` / `flf2v`).
- [`configs/prompt_templates/ref2va_inherit_camera.template.yaml`](../configs/prompt_templates/ref2va_inherit_camera.template.yaml) — Generic Ref2VA / Viggle Swap motion-transfer template (`<Picture 1>` + `<Video 1>`).
- [`configs/examples/tela_thrust_gemsoma.example.yaml`](../configs/examples/tela_thrust_gemsoma.example.yaml) — Complete 4-stage `PipelineRecipe` with inline `prompt_spec`.
- [`configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml`](../configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml) — Complete Jet v2 Ref2VA `PromptSpec` example.

---

## 6. Running Mode B Declarative Pipelines (`run_pipeline.py`)

### 6.1 CPU-Only Dry Run (Zero GPU / Weights Needed)
Validate your recipe, compile `PromptSpec`, and inspect all 4 resolved stage commands before allocating GPU time:

```bash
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
  --input-video outputs/tela_thrust_gemsoma/video_gen/tela_thrust_raw.mp4 \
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
Use `scripts/local/run_video_gen.py` when generating multi-segment FLF2V or Ref2VA clips directly:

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

---

## 7. Verified Empirical 8 GB Local CUDA Benchmarks

All three workflows below were executed live end-to-end on a consumer **8 GB VRAM laptop GPU** (`NVIDIA GeForce RTX 4060 Laptop GPU`, `8188 MiB`, `sm_89`, `sfumato - tela v0.5.26`, Windows 11, 64 GB host RAM) with **zero OOM** and full subprocess VRAM reclamation between stages.

### 7.1 Summary Across All Three Verified Scenarios

| Scenario & Source Mode | Stage 1 (`video_gen`) | Stage 2 (`span_sr`) | Stage 3 (`gem_soma`) | Stage 4 (`retarget`) | Total Wall-Clock | Peak VRAM (Stage 1 / Stage 3) | Key Result & Honest Caveats |
|---|---|---:|---:|---:|---:|---:|---|
| **1. Single-Stage I2V — Jet v2 Staff Thrust** (`#102` / `#109`, `tela_thrust_gemsoma.example.yaml`) | `168.8 s` (`#102`) / `~163 s` (`#109` `PromptSpec`, `73f @ 24 fps`) | `19.1 s` | `87.0 s` (`T=91 @ 30 fps`) | `8.8 s` (`TestRig54` + QA) | **`4m36s`** (`275.8 s`, `#109`) / `4m44s` (`283.7 s`, `#102`) | **`7.38 GiB`** / **`4.29 GiB`** | `floor_drift_cm = 0.20–1.11 cm`, `pelvis_lunge_span = 0.358–0.361 m`, `hand_valid = 100%/100%`; `gameplay_contract` & `weapon_lock` (`0.0/0.0 cm`) **PASS**, `biomechanics` **FAIL** on untuned `TestRig54` (`max_wb_R = 32.7° > 32°`, `max_wb_L = 67.2°`, `min_chest_cm = 17.1 cm < 22 cm`) |
| **2. Two-Stage FLF2V + Splice — Jet v2 Leap Slam** (`#112`, `input_leap_slam_v2_1080p.mp4`) | **`350.8 s`** (`5m51s`: S1 `73f` `195.0 s` + S2 `56f` `151.0 s`, `drop_seam_frames=1` → `128f @ 24 fps`) | `29.7 s` (`4.08 MB`) | `119.0 s` (`T=160 @ 30 fps`) | *(Stage 1–3 benchmark)* | **`8m20s`** (`499.5 s`, Stages 1–3) | **`7.67 GiB`** / **`4.73 GB`** | Seamless `f70–75` splice (zero mid-air freeze), 10/10 cyan bands verified, **`floor_drift_cm = 0.47 cm`**, `pelvis_lunge_span = 0.3263 m`, `hand_valid = 100%/100%`. Caveats: subtle front-shaft flex `f106–113` (noticeable `f108–111`, peak `2.11%` at `f110` vs `0.80%` still baseline); staff tip crosses top edge in `35/128` frames (`f29–51`, `f84–95`) |
| **3. Ref2VA Motion Transfer — Jet v2 Basketball Drill** (`#113`, `ref2va_jet_v2_basketball_drill_1080p.mp4`) | **`184.3 s`** (`3m04s`, `1312×736`, `73f @ 24 fps`, Pika 6-step `:fold` + `--spectral speed`) | `~15 s` (`2.20 MB`) | `86.3 s` (`T=91 @ 30 fps`) | **`18.2 s`** (`demo rig BYORig64`) / `~20 s` (`TestRig54`) | **`~5m04s`** (`~304 s`, `BYORig64`) / `~5m06s` (`~306 s`, `TestRig54`) | **`7.46 GiB`** / **`4.85 GB`** | Zero sparkles, full-body framing, `floor_drift_cm = 2.81 cm`, `hand_valid = 100%/100%`; unarmed `Motion Quality Gate` **`overall_pass: true`** on both rigs (`BYORig64`: `min_chest = 20.1 cm`, `min_sole = 0.2 cm`). Caveats: unarmed `ik-hand` transfers wrist position + thumb/index curl (not wrist rotation; `max_wb=0°` & `mean_palm_Z=1.0` are solver/fallback constants); rear-foot toes clip slightly below floor in `f7–12` (`min_sole_cm` measures ankle head, not pitched toes) |

### 7.2 Practical Lessons for 8 GB Workstations & Cloud GPUs
- **Keep `LightX2V 8-step` LoRA for I2V / FLF2V**: Controlled A/B tests in `#102` confirmed `LightX2V 8-step` runs **~2× faster** than 20-step undistilled `res_multistep` (`2m49s` vs `5m32s`) while delivering identical explosive strike amplitude (`pelvis_lunge_span_m = 0.358 m` vs `0.366 m`) once paired with a pose-matched starting anchor (`thrust_start_anchor_v2.png`) and a timestamped 4-beat `PromptSpec`.
- **Separate Identity Reference Sheets from Action Start Anchors**: `proxy_actor_v2_35deg_master.png` and `proxy_actor_v2_turnaround_3view.png` are identity/appearance sheets for `<Picture 1>` in Ref2VA or ImageGen conditioning — starting a two-handed combat I2V clip directly from a one-handed standing sheet can cause mid-clip grip switching and prop clipping.
- **Cloud GPU Portability (Colab T4 / L4)**: On a 16 GB Colab T4 or 23 GB L4, the same Mode B `tela` + `gem_soma` recipe runs without ComfyUI's 61.8 GiB host-RAM staging footprint (`--fast-disk --cache-none` not needed under `tela` INT8 block-streaming); simply pass `--model-cache-root /content/drive/MyDrive/byomocap` to reuse cached SPAN SR & `gem_soma` weights across sessions.
