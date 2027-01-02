# BYOMocap Architecture & Empirical Design Notes

This document explains *why* each component of **BYOMocap** exists and records the empirical A/B measurements behind every default choice.

## 1. Orthogonal Architecture: Functional Domains × Tier 1 Orchestration × Tier 2 Backends & `RuntimeConfig` × Tier 3 Compute

To avoid coupling pipeline responsibilities to specific hardware or cloud hosts, **BYOMocap** separates functional data contracts from three orthogonal execution tiers:

1. **Functional Domains (Data-Contract Partition; see [CONTEXT.md](../CONTEXT.md))**:
   - **Video Production Domain (Steps 2–3)**: **Jet** (`Proxy Actor v2`) → `Pluggable VideoGenerationBackend` (`tela_minimax_h3` or `comfyui_minimax_h3`, optional `PromptSpec` compilation or multi-segment splice) → `1080p SPAN SR` → outputs **`clip_1080p.mp4`** (`1920×1080`, native generator FPS).
   - **Motion Recovery Domain (Steps 4–6)**: Dispatched via `ExtractionBackendRegistry` (`scripts/local/run_extract.py`), supporting both the **Commercial-Clean SMPL-Free backend (`gem_soma`)** (`NVlabs/GEM-X` + `SOMA-X 0.3.3` 77-joint whole-body via `run_gem_soma_extract.py`, `~4.21–4.85 GiB` peak VRAM) and the **Research Default (`flowhmr_wilor`)** (`FlowHMR` + `WiLoR-mini` → `fuse_body_hands.py`) plus custom `--plugin` extractors → outputs **`CanonicalMotion v3`** (`*_canonical_v3.npz`, strict native 22-joint skeleton-agnostic Y-up world rotations, positions, and hand vectors; legacy `v2` inputs fail closed). See [EXTRACTION_BACKENDS.md](EXTRACTION_BACKENDS.md).
   - **Retargeting Domain (Step 7)**: `IK Retargeting` (`Two-Bone IK` + `Foot IK` + `Weapon IK`) + `Motion Quality Gate` → outputs **animation-only (`--anims-out`) or decoupled (`--export-glb-dir`) `glTF 2.0 (.glb)`** for Godot / Unreal / Unity (see [RETARGET_AND_IK.md](RETARGET_AND_IK.md)).
2. **Tier 1 — Orchestration Plane (Mode A Full ComfyUI E2E Pipeline vs. Mode B Standalone Modular CLI)**:
   - **Mode A — Full ComfyUI E2E Pipeline (Thin Subprocess-Isolated Custom Nodes)**: Root `__init__.py` + `comfyui_nodes/` exposes 8 thin ComfyUI Custom Nodes (`BYOMocapSaveVideo`, `BYOMocapSpliceVideos`, `BYOMocapSpanSR`, `BYOMocapExtract3D`, `BYOMocapFlowHMR`, `BYOMocapWiLoRHands`, `BYOMocapFuseBodyHands`, `BYOMocapBlenderIKRetarget`) that delegate directly to the CLI scripts with zero duplicated CV/IK math. Simply `git clone` BYOMocap into `ComfyUI/custom_nodes/BYOMocap` to run Pattern A (single-stage I2V) or Pattern B (multi-stage FLF2V + seam-deduplicated splice) across Steps 2–7 in a single ComfyUI graph, or run Steps 3–7 starting from an existing video via declared `commercial_clean` `workflows/comfyui/byomocap_gem_soma_extract.json` or declared `research_noncommercial` `workflows/comfyui/byomocap_steps3_to_7_api.json` (`FlowHMR + WiLoR`); each node supports optional `python_exe` / `blender_exe` isolation and flushes ComfyUI VRAM/RAM pins (`unload_all_models` + `free_pins` + `cleanup_models_gc` + `malloc_trim(0)`) before handing off to downstream subprocesses.
   - **Mode B — Standalone Modular CLI with Declarative Composition (Single Source of Truth)**: Every step (`run_video_gen.py`, `run_minimax_h3_video.py`, `splice_video_segments.py`, `run_span_sr_1080p.py`, `run_extract.py`, `run_gem_soma_extract.py`, `run_flowhmr_extract.py`, `extract_wilor_hands.py`, `fuse_body_hands.py`, `retarget_motion.py`, `generate_test_rig.py`) is an independent CLI script communicating strictly through `.mp4` / `.npz` / `.glb` contracts, and **`scripts/local/run_pipeline.py`** composes all four stages declaratively from a resumable YAML/JSON **`PipelineRecipe`** (`--dry-run`, `--from-stage` / `--to-stage`) with zero ComfyUI dependency. See [CLI_PIPELINE.md](CLI_PIPELINE.md).
3. **Tier 2 — Pluggable Stage Backends & Lightweight `RuntimeConfig`**:
   - Each stage swaps implementations cleanly (`VideoBackendRegistry`, `PromptFormatterRegistry`, `ExtractionBackendRegistry`, `StrategyRegistry`, all extensible via `--plugin`) while `RuntimeConfig` (`tela_bin`, `tela_models_dir`, `gpu_python`, `blender_bin`, `model_cache_root`, `work_dir`) isolates per-stage binaries and model roots via subprocess boundaries so VRAM is fully reclaimed between stages.
4. **Tier 3 — Compute & Deployment Topology (Compute-Agnostic)**:
   - Both Mode A and Mode B run locally or in the cloud. With `tela_minimax_h3` (INT8 block-streamed DiT) + `2xNomosUni SPAN` + `gem_soma`, the **entire 4-stage E2E pipeline fits cleanly on an `8 GB` consumer CUDA GPU** (`4m36s` 73f I2V Thrust / `~5m04s` 73f Ref2VA Drill / `9m00s` 107f Pattern D Pole-Spin on an 8 GB RTX 4060 Laptop, zero OOM). `flowhmr_wilor` targets `16 GB+` CUDA / Colab T4/L4 (`~2 min` L4 / `~3.5 min` T4), and ComfyUI `MiniMax-H3` targets `24 GB+` VRAM (`L4 / RTX 3090 / 4090`).

| Topology | GPU Workloads | Blender IK & glTF Export | Best For |
|---|---|---|---|
| **8 GB+ All-Local Workstation (Mode B `tela` + `gem_soma`)** | Local consumer CUDA GPU (`8 GB+` VRAM; Stage 1 `~7.38–8.00 GiB`, Stage 3 `~4.21–4.85 GiB`, zero OOM) | Same machine (Headless Blender 5.2) | Indie developers on laptops/desktops, offline local runs ([CLI_PIPELINE.md](CLI_PIPELINE.md)) |
| **16–24 GB+ Local Workstation (Mode A or B)** | Local CUDA GPU (`16 GB+` for `flowhmr_wilor`; `24 GB+` for ComfyUI `MiniMax-H3`) | Same machine (Headless Blender 5.2) | Visual ComfyUI graph editing, FlowHMR+WiLoR research runs |
| **Colab / Cloud Hybrid (Mode A or B)** | Google Colab T4 (16 GB) / L4 (23 GB) running ComfyUI or Mode B CLI (`tela` on Colab is not yet live-tested; T4 `sm_75` requires building `tela` from source) | Any local machine (macOS / Linux / Windows) | Developers without a dedicated local CUDA GPU |

---

## 2. Pipeline Component Details

1. **Jet — Virtual Mocap Actor v2 (`docs/JET_SPEC.md`, Video Production Domain)**
   - **Jet** is a vision-engineered virtual mocap performer (35° fixed oblique angle, diagonal floor perspective grid, jet-black compression suit with 10 high-contrast cyan limb bands, silver pelvis belt, bare hands, rigid orange-tip prop).
   - Eliminates loose cloth occlusion, camera drift, and low-contrast silhouettes before video generation even begins.
2. **Pluggable Slow-Motion Generative Video (`720p+, 0.5x slow`, Video Production Domain / Step 2)**
   - Generating combat/athletic strikes at `0.5x` slow-motion doubles effective temporal resolution and suppresses motion blur on fast-moving hands and weapons.
   - Dispatched via **`VideoBackendRegistry`** (`scripts/local/video_backends.py`) and **`PromptFormatterRegistry`** (`scripts/local/prompt_formatters.py`):
     - **`tela_minimax_h3` (Mode B Native INT8 Block-Streaming, `8 GB+` VRAM)**: Drives [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) through four reusable `VideoPreset` modes (`configs/video_presets/`), compiling declarative `PromptSpec` files into native MiniMax-H3 FL2VA or 6-section Ref2VA syntax. `i2v`, `flf2v`, and `ref2va` are live-verified on `8 GB` consumer GPUs (`~2m49s` for 73f I2V with LightX2V 8-step LoRA, `~3m04s` for 73f Ref2VA with Pika 6-step LoRA + `--spectral speed`, zero OOM); for `viggle_swap` VRAM and testing status, see [CLI_PIPELINE.md](CLI_PIPELINE.md#4-reusable-tela-videopreset-modes-configsvideo_presets).
     - **`comfyui_minimax_h3` (Mode A Visual Graph or Standalone CLI, `24 GB+` VRAM)**: Orchestrated in **ComfyUI** (see `workflows/comfyui/README.md` and [VIDEO_GEN_GUIDE.md](VIDEO_GEN_GUIDE.md)) or standalone via `scripts/colab/run_minimax_h3_video.py` using open-source 33B **`Comfy-Org/MiniMax-H3`** (`INT8_CONVROT`, `1280×704 @ 24 fps`, `73f = 3.0 s`), while remaining pluggable for **Wan 2.1 / Wan 2.2**, **Kling**, **Seedance**, **Veo**, **HunyuanVideo**, or **LTX-Video**.
   - **24 GB VRAM / 52 GiB RAM Engineering Note (Colab L4 ComfyUI)**: Because `MiniMax-H3 (31.7 GiB) + Qwen3VL (25.3 GiB) + VideoVAE (4.85 GiB)` (`~61.8 GiB` on disk) exceeds 52 GiB host RAM when staged in anonymous RAM, launching ComfyUI with `--fast-disk --cache-none` keeps weights disk-backed in reclaimable Linux page cache (`~26 GiB` used RAM during sampling, zero slowdown at `21 s/it`). Immediately after `VAEDecode`, `BYOMocapSaveVideo` streams the 720p MP4 to disk and releases ComfyUI's VRAM and host RAM pins before handing off to the isolated `BYOMocapSpanSR` subprocess (`~14 s`, `< 200 MB` RAM).
3. **Zero-Hallucination 1080p Super-Resolution (`2xNomosUni SPAN`, Video Production Domain / Step 3)**
   - Diffusion upscalers hallucinate distorted fingers when hands occupy `< 40px`.
   - `2xNomosUni_span_multijpg_ldl.safetensors` (CC BY 4.0) runs via `BYOMocapSpanSR` (ComfyUI streaming FP16 subprocess node, `~14 s/clip` on L4, `< 200 MB` RAM), `workflows/comfyui/span_1080p_upscale.json`, or standalone CLI (`scripts/colab/run_span_sr_1080p.py`, `~30 s/clip` on T4), restoring razor-sharp finger edges with zero hallucination.
4. **Full-Body 3D Recovery (Motion Recovery Domain: `gem_soma` Commercial-Clean or `FlowHMR base_static` Research Default)**
   - **Commercial-Clean SMPL-Free (`--backend gem_soma --commercial-only`)**: Single-pass 77-joint NVIDIA `GEM-X` + `SOMA-X 0.3.3` whole-body recovery (`--camera-mode static --postprocess`) emitting `CanonicalMotion v3` + lossless `*_gem_soma_raw.npz` sidecar with zero SMPL/MANO/AGPL dependencies (see [EXTRACTION_BACKENDS.md](EXTRACTION_BACKENDS.md) §4).
   - **Research Default (`--backend flowhmr_wilor`, `--static_camera` vs `pi4`)**: On a fixed 35° studio rig, trajectory delta between `--static_camera` and `--camera pi4` is `< 0.2 cm`. `--static_camera` skips Pi4 SLAM, saving VRAM and fitting cleanly on 16 GB GPUs (`--sam_chunk_size 16`) and 24 GB GPUs (`--sam_chunk_size 32`).
   - **`base` vs `rl_smooth` vs `GVHMR`**:
     - `base` (upstream `flowhmr_base.ckpt`, default) preserves full dynamic range (airborne scissor-tuck leaps, deep bow-stance lunges) while cutting Thrust ankle height span by **-80%** (`9.72 cm -> 1.91 cm`; current FlowHMR end-to-end drift `1.33 cm`, GVHMR drift unavailable) and Leap Slam landing floor drift by **-97%** (`4.39 cm -> 0.13 cm`).
     - `rl_smooth` (upstream `flowhmr_latest.ckpt`, GRPO post-trained with PHC+ as a physical reward) reduces body jitter (historically `~26%` lower on the bundled Jet clips) while slightly damping extreme acrobatic poses. Use `--checkpoint rl_smooth` standalone or `--checkpoint both` (historically `~+1.3 s` for the second pass on Colab L4 when reusing cached detection & SAM features) on smooth flat-ground moves (blocks, idles, transitions) and pick the better clip.
5. **Wrist-Guided Hand Extraction & World Fusion (`WiLoR-mini 1280 + 3D Wrist ROI` → `fuse_body_hands.py`, Motion Recovery Domain / Steps 5–6)**
   - FlowHMR's native SMPL-H hands fail on heavily occluded hands (palm-Y correlation `-0.30..+0.04`).
   - **Sequential Dependency**: `extract_wilor_hands.py` requires Step 4's body `.npz` (`--gvhmr-npz`) for 3D wrist positions (`joints_3d[t, 20/21]`) used in camera PnP and Pass-2 native-resolution wrist ROI cropping.
   - **Detector sweet spot**: Default YOLO `imgsz=640` downscales 1080p back to 360p; `imgsz=1920` triggers shoe/foot false positives. Capping adaptive `det_imgsz <= 1280` + two-pass **3D wrist-projected native-resolution ROI** raises hard-frame hand detection from `52.1% -> 100%` (thrust R) and `11.8% -> 78.5%` (leap slam).
   - **Coordinate Alignment**: `fuse_body_hands.py` (pure NumPy, zero Blender dependency) unwraps axis-angles, resamples FlowHMR frames to match the WiLoR clip length `T`, runs exact SMPL-22 FK at the FlowHMR raw input boundary, and solves the exact world Y-yaw offset via circular mean `atan2(mean(sin), mean(cos))` (immune to `±180°` wrap flips) to rotate WiLoR palm/thumb/hand vectors and virtual camera metadata into FlowHMR world coordinates, emitting a native 22-joint `CanonicalMotion v3` `.npz` via `motion_contract.save_canonical_motion_v3()`.
6. **IK Retargeting (`Two-Bone IK` + `Foot IK` + `Weapon IK`) + Automated Motion Quality Gate (`docs/RETARGET_AND_IK.md`, Retargeting Domain / Step 7)**
   - Breaks monocular weapon lever-arm amplification (`~2.1m weapon / 0.3m hand spacing`) by stabilizing the weapon rail on the action's gameplay plane while solving closed-loop Two-Bone arm IK + Foot IK + automated Gameplay Contract / Biomechanics / Weapon Lock validation and animation-only (`--anims-out`) or decoupled (`--export-glb-dir`) `glTF 2.0` export in headless Blender.

## 3. Unified Motion Contract (`CanonicalMotion v3`)

The Retargeting Domain (`scripts/local/retarget_motion.py`) loads `CanonicalMotion v3` through `motion_contract.load_canonical_motion()` with `allow_pickle=False`. It requires schema version `"3.0"` and all 22 core joints.

The two built-in extractors and custom `--plugin` extractors share this skeleton-independent `.npz` schema. `T` counts frames and `J` counts joints.

| Key | Shape | Coordinate System & Meaning |
|---|---|---|
| `schema_version` | scalar `str` | Fixed `"3.0"` (`contract_schemas.CANONICAL_MOTION_SCHEMA_VERSION`) |
| `joint_names` | `(J,)` | The built-in skeleton tags `canonical22`, `smplh` and `somaskel77` require the exact 22 names in `CANONICAL_JOINT_NAMES` order. Other skeletons use unique names and may include extra joints. |
| `joint_rot_world` | `(T, J, 3, 3)` | Proper `SO(3)` world rotation matrices (`det = +1`) relative to neutral T-pose |
| `joint_pos_world` | `(T, J, 3)` | World 3D joint positions in meters (canonical Y-up: `+Y` up, `+Z` forward, `+X` left) |
| `root_transl` | `(T, 3)` | Root translation in meters (Y-up) |
| `fps` | scalar or `(1,)` | Finite positive numeric source frame rate. The writer stores one `float32` value. |
| `backend` / `source_skeleton` / `license_tier` | scalar `str` | Extraction provenance & compliance tier metadata |
| `palm_normal_world` | `(T, 2, 3)` | Optional `[L, R]` outward unit palm normals in canonical world space |
| `thumb_axis_world` | `(T, 2, 3)` | Optional `[L, R]` transverse metacarpal unit axes (`pinky_MCP -> index_MCP`) |
| `hand_fwd_world` | `(T, 2, 3)` | Optional `[L, R]` unit wrist-to-middle-MCP vectors |
| `hand_conf` | `(T, 2)` | Optional per-frame `[L, R]` hand scores in `[0, 1]`. GEM-SOMA records binary geometry validity. WiLoR records detection confidence. |
| `finger_curl` | `(T, 2, 5)` | Optional per-finger curl observations `[0..1]` |
| `jump_z_m` / `weapon_pitch_deg` | `(T,)` | Optional external video height / 2D weapon-axis priors |
| `foot_contact_prob` | `(T, 2)` | Optional `[L, R]` foot-ground contact probability `[0.0, 1.0]` |
| `cam_K` / `cam_R_w2c` / `cam_t_w2c` / `cam_wh` | all-or-none | Optional static OpenCV pinhole virtual camera metadata |

See [EXTRACTION_BACKENDS.md](EXTRACTION_BACKENDS.md) §2 for full contract invariants and §4–§6 for live Colab L4 `flowhmr_wilor` vs. `gem_soma` benchmarks.

---

## 4. Pure-Stdlib Contract SSOT, Numeric Change Boundaries & Pre-v1.0 Breaking Changes

All typed configuration, policy, profile, and recipe schemas across the Motion Recovery and Retargeting Domains live in a single pure-stdlib module — **`scripts/local/contract_schemas.py`** (`@dataclass(frozen=True, slots=True)` + `MappingProxyType`-frozen maps, verified with `python -S` to carry zero `bpy` / `numpy` / `yaml` runtime dependencies) — aligned with upstream `BYORig` PR #40. The runtime NumPy motion-array wire model (`CanonicalMotion`) and its `.npz` serialization/validation live separately in **`scripts/local/motion_contract.py`** so the pure-stdlib schema import boundary remains intact.

### Three-Category Numeric Change Boundaries
1. **Asset & Clip Instance Parameters** (`RigProfile`, `WeaponSpec`, `SourceProfile`, clip `f_start`/`f_end`/`yaw_deg`/`timing_knots`): strictly data-driven from JSON/YAML or CLI with zero hardcoded weapon-instance fallbacks (fail closed).
2. **Policy Parameters**: governed by `contract_schemas.py` — `HumanoidRetargetPolicy` (`ClaviclePolicy`, `DenoisePolicy`, `FootContactPolicy`, `HumanoidSolverPolicy`) is bidirectionally locked via unit tests to `configs/retarget_policies/humanoid_base.json`; `ExtractionConfig` and `WiLoRHandsConfig` are bidirectionally locked to `configs/pipeline.example.yaml`; and `WeaponPriorConfig` plus `CORE_QUALITY_GATE_CONTRACTS` (`QualityGateContract`) are governed as pure-stdlib SSOT defaults directly in `contract_schemas.py`.
3. **Engine, Biomechanical & Math Constants**: documented module-level `UPPER_SNAKE_CASE` constants enforced across all production modules under `scripts/` and `comfyui_nodes/` by an auto-discovering AST guard in `tests/test_contract_schemas.py`.

### Generic Core vs. Concrete Example Boundary
- **Generic core**: `scripts/local/`, `configs/rig_profiles/*.json` (strictly unarmed templates), `configs/retarget_policies/humanoid_base.json`, `CORE_QUALITY_GATE_CONTRACTS` (`unarmed`, `weapon_carry`, `weapon_2hand`), `BUILTIN_WEAPON_STRATEGIES` (`wrist_diff`, `planar_fit`, `world_axis`), `BUILTIN_POSTURE_MODIFIERS` (`head_forward_gaze`, `weapon_floor_clamp`), and `comfyui_nodes/` (empty `""` optional/example defaults). An AST guard enforces zero core → `examples/` or `showcase/` runtime reverse dependencies.
- **Concrete examples**: `configs/examples/rig_profiles/*.example.json`, `configs/examples/action_presets/*.example.json`, and `scripts/examples/polearm_combat_plugin.py` (7 `polearm:*` combat strategies + `polearm:overhead_torso_align` loaded via `--plugin`).

### Pre-v1.0 Breaking Changes Summary (Issues #49–#64)
- **Strict `--rig-profile` required**: `retarget_motion.py`, `retarget_fbx.py`, `validate_motion.py`, and `generate_test_rig.py` all require an explicit `--rig-profile` JSON (removed fabricated 2.14 m staff fallback and legacy `smpl_to_ctrl` / `weapon_spec.weapon_bone` keys).
- **`CanonicalMotion v3` with 22 required joints**. The loader rejects legacy v2 and pickled motion arrays. `fuse_body_hands.py` accepts `--body-npz` and `--hands-npz` and emits the 22-joint v3 layout.
- **Combat presets extracted out of core**: `configs/defaults/` retired; combat `QualityGateContract` presets live in `configs/examples/action_presets/combat_quality_gates.example.json`, and 7 combat weapon strategies + `polearm:overhead_torso_align` live in `scripts/examples/polearm_combat_plugin.py` configured via validated `strategy_params`.
- **45° A-pose `TestRig54`**: `generate_test_rig.py` generates a 45° A-pose procedural mannequin matching `BYORig64` (with ~8.5° posterior elbow micro-bend and 30 fingers in the 45° hand-local frame), exercising non-identity T-pose → A-pose calibration across Headless Blender E2E tests.
