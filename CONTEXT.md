# BYOMocap

Modular motion-asset production pipeline that turns slow-motion virtual-actor videos or optical-mocap FBX clips into skeleton-agnostic 3D canonical motions, IK retargeted animations (Two-Bone IK, Foot IK, and Weapon IK), automated quality-gate scorecards, and engine-ready glTF 2.0 animation assets.

## Language

### Pipeline Domains

**Video Production Domain**:
The upstream capture stage that produces high-resolution slow-motion performance footage of the virtual mocap actor `Jet` via pluggable `VideoGenerationBackend` implementations (`i2v`, `flf2v`, `ref2va`, `viggle_swap`), declarative `PromptSpec` compilation, optional multi-segment splicing, and deterministic 1080p super-resolution.
_Avoid_: Domain 1, domain1

**3D Previs**:
An upstream rough 3D previsualization video rendered from a locked virtual camera and supplied as `<Video 1>` to `ref2va` in Pattern D (`3D Previs Synthesis`), using either an unjointed `primitive blockout` (beveled body masses) or a simplified `articulated mannequin` to specify framing, camera geometry, and motion timing.
_Avoid_: Proxy Actor (reserved strictly for Jet), volume-block guide, limb-phase guide, L1, L2

**Motion Recovery Domain**:
The 3D pose-estimation and fusion stage that converts monocular performance video into a skeleton-agnostic `CanonicalMotion` clip with optional hand orientations, virtual camera parameters, and foot-contact probabilities.
_Avoid_: Domain 2, domain2

**Retargeting Domain**:
The downstream `IK Retargeting`, `Two-Bone IK` / `Weapon IK` solving, quality validation, and engine export stage that transfers `CanonicalMotion` or FBX source clips onto a target character rig and emits game-ready assets.
_Avoid_: Domain 3, domain3

### Video Generation & CLI Composition Contracts

**VideoGenerationBackend**:
A pluggable Stage 1 generative video implementation registered in `VideoBackendRegistry` (`scripts/local/video_backends.py`, e.g., `tela_minimax_h3`, `comfyui_minimax_h3`, or custom `--plugin` backends) that turns keyframe anchors or reference videos and a prompt into a slow-motion performance clip.
_Avoid_: video runner, gen wrapper, tela wrapper

**VideoPreset**:
A reusable, hardware-agnostic JSON inference preset under `configs/video_presets/` declaring a `VideoGenerationBackend` mode (`i2v`, `flf2v`, `ref2va`, `viggle_swap`), checkpoint, LoRAs, quantization, sampler, schedule knots, and `"vram_budget": "auto"` defaults without hardcoding host hardware.
_Avoid_: gpu preset, 8gb preset, tela config

**PipelineRecipe**:
A declarative YAML or JSON end-to-end Mode B composition file executed by `scripts/local/run_pipeline.py` that binds Stage 1 (`video_gen`), Stage 2 (`span_sr`), Stage 3 (`extract`), and Stage 4 (`retarget`) with resumable `--from-stage` / `--to-stage` boundaries and optional `RuntimeConfig`.
_Avoid_: workflow script, runner yaml, batch config

**RuntimeConfig**:
The lightweight per-stage execution environment mapping (`tela_bin`, `tela_models_dir`, `gpu_python`, `blender_bin`, `model_cache_root`, `work_dir`) kept orthogonal to `PipelineRecipe` logic and overridable via CLI flags so the same recipe runs across local workstations and cloud GPUs.
_Avoid_: host paths, local env, machine config

**PromptSpec**:
A model-agnostic structured shot specification (`subjects`, `camera`, `scene`, `summary`, `timeline`, `constraints`, `soundscape`, `music`) validated for required camera and monotonic timeline invariants before compilation by a `PromptFormatter`.
_Avoid_: raw prompt, h3 prompt, syntax template

**PromptFormatter**:
A pluggable compiler registered in `PromptFormatterRegistry` (`scripts/local/prompt_formatters.py`, e.g., `minimax_h3_fl2va`, `minimax_h3_ref2va`, `plain_timeline`) that translates a `PromptSpec` into a target video model's native prompt grammar.
_Avoid_: prompt builder, template renderer

### Motion & Rig Contracts

**CanonicalMotion**:
The skeleton-agnostic, Y-up 22-joint world-space intermediate motion contract (`v3`) exchanged between the `Motion Recovery Domain` and the `Retargeting Domain`.
_Avoid_: body npz, raw smpl clip, v2 motion

**ExtractionBackend**:
A pluggable 3D motion recovery implementation registered under a declared license tier that transforms source video into a `CanonicalMotion` clip.
_Avoid_: hmr runner, pose model wrapper

**RigProfile**:
The Single Source of Truth target-rig contract describing an armature's deform and control bone mappings, weapon geometry, and engine handoff metadata consumed by the `Retargeting Domain` (matching BYORig's emitted `RigProfile`).
_Avoid_: rig config, bone map, mocap profile

**SourceProfile**:
The declarative mapping contract that translates an external optical-mocap or Mixamo FBX skeleton's bone hierarchy and axis conventions into the `Retargeting Domain`.
_Avoid_: fbx map, source rig json

**ActionRecipe**:
A declarative per-clip retargeting specification defining input motion paths, arm and clavicle control modes, weapon-solving strategy, denoising, grounding, and quality thresholds.
_Avoid_: move config, clip preset, action dict

**HumanoidRetargetPolicy**:
The move-agnostic baseline policy defining generic humanoid solver, denoising, contact-grounding, and clavicle-swing defaults layered beneath project overrides and `ActionRecipe` entries.
_Avoid_: global defaults, solver constants

### Retargeting & Quality Gate

**IK Retargeting**:
The headless Blender retargeting stage (`scripts/local/retarget_motion.py` for `CanonicalMotion v3`, `scripts/local/retarget_fbx.py` for FBX, and the ComfyUI node `BYOMocapBlenderIKRetarget`) that maps source motion onto a target `RigProfile` using `Two-Bone IK`, `Foot IK`, and optional `Weapon IK`.
_Avoid_: Coupled IK, coupled_ik, retarget_coupled_ik, BYOMocapBlenderCoupledIK

**Two-Bone IK**:
The analytical 3-joint limb inverse kinematics solver used for arm chains (`upper_arm -> forearm -> hand`) and grounded leg chains (`Foot IK`: `thigh -> shin -> foot`) to enforce reach, pole alignment, and floor contact without elbow axial twist.

**Weapon IK**:
The closed-chain weapon-first solver for `weapon-2hand` mode. It stabilizes the weapon axis first, then solves both hand grip targets, `Two-Bone IK` arm chains, and clavicle lift against the weapon rail to prevent lever-arm whipping. Single-hand `weapon-carry` defaults to hand-follow (with optional 3-DOF IK-guided carry in `retarget_fbx.py`).
_Avoid_: Coupled IK, Coupled Weapon-Hand IK, Two-Pass Coupled Weapon-Hand IK

**StrategyPlugin**:
An external module supplying custom `VideoGenerationBackend`, `PromptFormatter`, `ExtractionBackend`, weapon-solving strategy, denoise strategy, posture modifier, weapon tracker, or quality-gate contract definitions without modifying BYOMocap core.
_Avoid_: hook script, custom patch

**Pure-LBS**:
Linear Blend Skinning with volume preservation disabled and at most four bone influences per vertex so deformation matches 1:1 between Blender retargeting and real-time game engines.
_Avoid_: PureLBS, basic skinning, non-DQS

**TestRig54**:
The bundled MIT-licensed procedural 45° A-pose humanoid test rig (54 deform `DEF` bones plus 54 `CTRL` and 2 `MCH` bones; 110 bones total) maintained as a contract-compatible subset of production `BYORig64` for automated headless verification.
_Avoid_: dummy rig, smoke armature

**SourceCam**:
The matched virtual-camera QA sheet that overlays or juxtaposes a retargeted Blender render against the original source video using recovered camera intrinsics and extrinsics.
_Avoid_: cam overlay, video preview

**Motion Quality Gate**:
The automated biomechanical, gameplay-contract, and weapon-lock validation stage in the `Retargeting Domain`, distinct from pre-solve `ActionRecipe` validation and optional strict export blocking. In the BYORig-to-BYOMocap pipeline it serves as the downstream motion validation counterpart after BYORig's `Gate-3B`.
_Avoid_: Gate-4, gate4, mocap check, animation gate

**QualityGateContract**:
A named set of quantitative tolerances and structural thresholds governing `Motion Quality Gate` validation (`gameplay_contract`, `biomechanics`, and `weapon_lock`) for a contact topology or `ActionRecipe`.
_Avoid_: Gate4Contract, gate4_contract, qa thresholds, audit preset
