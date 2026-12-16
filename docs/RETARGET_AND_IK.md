# Layer-2 Coupled Weapon-Hand IK, Rig Profiles & Gate-4 Validation

## 1. Why Naive FK Retargeting Fails for Armed Combat
In monocular 3D human recovery, even a small `2–3 cm` relative Z-depth error between left and right wrists (`~30 cm` apart) is amplified by a **~7× lever arm** on a `2.1 m` staff or polearm — causing the weapon tip to whip `15–20 cm` off-plane, hands to detach from the shaft, or wrists to snap past anatomical limits.

**BYOMocap** solves this with a two-layer decoupled solver (`scripts/local/retarget_coupled_ik.py` + `scripts/local/ik_core.py`):
1. **Pass 1 (Temporal Denoise & Authentic Body Prior)**: Applies the registered `denoise_mode` (default FPS-invariant speed-adaptive zero-phase `adaptive` in `motion_filters.py`, or explicit `fixed` via `smooth_sigma`) to canonical positions, root translation, and SO(3) rotations, then maps Y-up world poses to Blender Z-up using exact T-pose→A-pose rest-alignment matrices (`ik_core.compute_rest_alignment`), preserving authentic pelvis lunge, spine torque, and head gaze.
2. **Pass 2 (Weapon-First Coupled IK & Foot Grounding)**:
   - Stabilizes `CTRL-weapon` via a registered `weapon_strategy` (generic core built-ins `wrist_diff` and `planar_fit`, or `--plugin` strategies such as `polearm:*` from `scripts/examples/polearm_combat_plugin.py`) with generic weapon-direction smoothing (`dir_smooth_sigma`), strategy-private `strategy_params`, and weapon dimensions read strictly from `RigProfile["weapon_spec"]`.
   - Slides grip targets (`MCH-grip.R` / `MCH-grip.L`) along the weapon's local `+Y` shaft rail with reachability clamping (`l_reach_ratio`).
   - Solves **3-iteration closed-loop analytical 2-bone arm IK** (0.0° elbow axial twist by construction, live clavicle lift convergence, WiLoR palm-normal guidance, cylindrical torso clearance, and temporal elbow/palm continuity).
   - Solves **2-bone analytical leg IK** (`ground_both_feet_2bone_ik`) on grounded frames so both soles rest flush at `Z = +0.002 m` without toe burial or floating feet. When `ActionRecipe` sets `"use_foot_contact_grounding": true` (default `false`; enabled on the airborne `gem_soma` Leap Slam showcase recipe while grounded lunges keep `plant_both_feet: true`) and `CanonicalMotion v3` carries optional `foot_contact_prob (T, 2)` (`[L, R]` in `[0.0, 1.0]`, e.g., mapped from `GEM-X` static-joint confidence logits `static_conf_logits`), `retarget_coupled_ik.py` combines the contact smoothstep (`foot_contact_low = 0.25`, `foot_contact_high = 0.65`) with a unilateral floor-proximity gate (`motion_contract.gate_foot_contact_by_height`, attenuating airborne soles over `[0.05 m, 0.11 m]` above `floor_z` while smoothly ramping penetrating soles below `floor_z` back to `1.0` over `0.015 m`) before calling `ground_feet_weighted_2bone_ik`. This eliminates grounded/crouch floor penetration while preventing velocity-static false positives at slow-motion jump apexes from pulling airborne feet to the floor, takes precedence over `plant_both_feet` when `foot_contact_prob` is present, and falls back to legacy grounding when absent.

---

## 2. Adapting to Your Own Character Rig (`RigProfile` JSON)

Generic unarmed skeleton templates live in `configs/rig_profiles/*.json` (strictly `weapon_spec.enabled: false`). For a concrete weapon-equipped character (such as the `my_hero_rig` snippet below or a `BYORig` auto-emitted `rig_profile.json`), save the per-asset profile in your own character/game directory (bundled weapon reference/smoke-test instances live in `configs/examples/rig_profiles/*.example.json`):

```json
{
  "name": "my_hero_rig",
  "armature_name": "Hero_Armature",
  "weapon_mesh_name": "Hero_Staff",
  "character_mesh_prefix": "Hero_",
  "footwear_meshes": { "L": "Hero_Boot_L", "R": "Hero_Boot_R" },
  "weapon_spec": {
    "enabled": true,
    "weapon_socket": "DEF-weapon_root",
    "length_m": 2.14,
    "grip_radius_m": 0.019,
    "grip_l_rest_offset_y": 0.28,
    "ctrl_weapon_bone": "CTRL-weapon",
    "mch_grip_r_bone": "MCH-grip.R",
    "mch_grip_l_bone": "MCH-grip.L"
  },
  "ctrl_bones": {
    "hips": "CTRL-hips",
    "spine.001": "CTRL-spine.001",
    "clavicle.L": "CTRL-clavicle.L",
    "...": "... (all 22 canonical joint keys; legacy smpl_to_ctrl fails closed)"
  },
  "def_bones": {
    "hips": "DEF-hips",
    "...": "... (all 17 canonical deformation bone keys)"
  },
  "clavicle_auto_bones": {
    "L": "MCH-clavicle_auto.L",
    "R": "MCH-clavicle_auto.R"
  }
}
```

- **Generic unarmed skeleton templates (`configs/rig_profiles/`)** — zero concrete weapon dimensions (`weapon_spec.enabled: false`):
  - [`configs/rig_profiles/biped_byorig.json`](../configs/rig_profiles/biped_byorig.json) (generic unarmed BYORig 64-bone Pure-LBS `CTRL+DEF` humanoid template with bilateral `clavicle_auto_bones`)
  - [`configs/rig_profiles/biped_mixamo.json`](../configs/rig_profiles/biped_mixamo.json) (*experimental bone-mapping template* for standard unarmed Adobe Mixamo `mixamorig:*` target rigs)
  - [`configs/rig_profiles/biped_arp_native.json`](../configs/rig_profiles/biped_arp_native.json) (*experimental bone-mapping template* for native Auto-Rig Pro unarmed armatures `c_traj` / `c_root_master.x` / `c_arm_fk.l/r` / `c_index1.l/r` in `retarget_fbx.py` `fk` / `ik-hand` / `root-motion` / `foot-ik` modes)
- **Concrete weapon-equipped example instances (`configs/examples/rig_profiles/`)** — reference/smoke-test instances carrying concrete weapon dimensions (`*.example.json`):
  - [`configs/examples/rig_profiles/biped_byorig_staff.example.json`](../configs/examples/rig_profiles/biped_byorig_staff.example.json) (concrete BYORig 64-bone Pure-LBS humanoid + 2.14 m two-handed staff rail example; matches BYORig auto-emitted `rig_profile.json` 1:1)
  - [`configs/examples/rig_profiles/testrig54_staff.example.json`](../configs/examples/rig_profiles/testrig54_staff.example.json) (concrete 54-DEF-bone 45° A-pose procedural smoke-test rig `TestRig54` + 2.14 m two-handed staff rail matching `scripts/local/generate_test_rig.py`)
- **Solver Scope & Optional External DCC Tool Positioning (Auto-Rig Pro / ARP Remap)**:
  - BYOMocap has **zero runtime dependency** on Auto-Rig Pro (`bpy.ops.arp.*` is never invoked). Weapon-coupled solvers (`retarget_coupled_ik.py`, `validate_motion.py`, and `retarget_fbx.py` `--arm-mode weapon-carry | weapon-2hand`) require `CTRL-*`/`DEF-*`/`MCH-*` rigs (such as BYORig 64-bone or `generate_test_rig.py`).
  - `retarget_fbx.py` also reads `ctrl_bones`, `finger_bones`, and `def_bones` for unarmed modes (`fk`, `ik-hand`, `root-motion`, `foot-ik`) on experimental templates such as `biped_arp_native.json`. Upstream `BYORig` fields (`archetype`, `weapon_spec.parent_bone`, `engine_contract`) maintain cross-pipeline parity: `weapon_spec.enabled: false` actively gates weapon modes in both `retarget_coupled_ik.py` and `retarget_fbx.py`, `weapon_spec.parent_bone` parents the weapon socket in `generate_test_rig.py`, and `engine_contract.def_prefix` drives fallback deform-bone resolution in `RigProfile.resolve_def_bone()`. If you use ARP as an interactive GUI Blender tool for manual animation polish, keep headless batch retargeting and glTF export cleanly inside BYOMocap's SSOT CLI.
- If `footwear_meshes` is left blank, `ik_core.measure_rest_sole_offsets()` automatically scans all armature-deformed meshes to detect the rest sole floor height.
- **Optional `export_names` & Export Modes (`--anims-out` vs `--export-glb-dir`)**:
  - Pass `--anims-out <file.glb>` (recommended CLI SSOT mode) to export **only** the pure-skeleton, 0-mesh animation library `.glb` at the configured positive integer scene rate (default `60 FPS`, configured via `--policy` / `solver.default_fps_out` for Coupled IK or `--fps-out` / `fps_out` for FBX; fractional rates fail closed before export because Blender 5.2.1's glTF 2.0 exporter requires `fps_base = 1.0` for exact timestamps) without touching character geometry owned by `BYORig`. `--anims-out` and `--export-glb-dir` are mutually exclusive.
  - Pass `--export-glb-dir <dir>` (also used by the `BYOMocapBlenderCoupledIK` ComfyUI node) to export both model and animation `.glb` files. You may optionally override the default filenames (`character_model.glb` / `character_anims.glb`) in your rig profile via single-segment filenames:
    ```json
    "export_names": {
      "model": "chr_hero_base.glb",
      "anims": "anim_hero_combat.glb"
    }
    ```

---

## 3. Non-Linear Timing Curves & 2D Weapon-Axis Prior

### 3.1 Non-Linear Timing Curves (`timing_knots`)

Both `retarget_coupled_ik.py` and `retarget_fbx.py` share `retarget_strategies.build_normalized_timing_grid()` for monotonic piecewise-linear time remapping via `timing_knots: [[u_out, u_src], ...]` (normalized `0.0..1.0` output time → source time):
- **AI-Video Slow-Mo Compression (`retarget_coupled_ik.py`)**: Compresses Stage 2 `0.5x` slow-motion clips (`73–93 frames @ 24fps`) into 60fps game animations (e.g., `thrust`, `38 frames @ 60fps = 0.63s`):
  ```json
  "timing_knots": [[0.00, 0.00], [0.22, 0.18], [0.46, 0.44], [0.68, 0.72], [1.00, 1.00]]
  ```
  Produces deliberate wind-up → explosive forward strike → crisp hold → snappy recovery.
- **FBX Combat Rhythm Shaping (`retarget_fbx.py`)**: Shapes anticipation, charge holds, and release arcs across `[src_f0, src_f1]` on external Mixamo/optical FBX timelines.

### 3.2 2D Weapon-Axis Prior Injection (`scripts/local/extract_weapon_prior.py`)

Monocular 3D human trackers do not observe weapons, so overhead cleaves (`polearm:sagittal_cleave`) benefit from tracking the prop directly in 2D video. `extract_weapon_prior.py` extracts `weapon_pitch_deg` and writes it into `CanonicalMotion v3`; `retarget_coupled_ik.py` consumes that field generically when `"use_video_pitch": true` is set in `ActionRecipe` (zero backend branching):

```bash
uv run --no-sync python scripts/local/extract_weapon_prior.py \
  --video showcase/videos/input_leap_slam_1080p.mp4 \
  --motion-npz showcase/data/leap_slam_gem_soma_canonical_v3.npz \
  --out-npz outputs/leap_slam_gem_soma_with_prior_v3.npz \
  --tracker color_line --facing left --pitch-offset-deg -12.0
```

- **Default non-ML tracker (`color_line`)**: Fits Jet's high-contrast orange-tip wooden prop via deterministic per-frame RANSAC + PCA, unwraps continuous pitch modulo 180°, and resamples by normalized clip duration across differing frame rates (e.g., `24 fps` video → `30 fps` `gem_soma`).
- **Oblique-camera calibration (`--pitch-offset-deg`)**: Jet's fixed 35° studio camera looks slightly downward onto the floor grid (`~12°` oblique horizon offset on the showcase `Leap Slam` clip); passing `--pitch-offset-deg -12.0` aligns raw 2D image angles with the sagittal world plane so overhead apex reach stays inside `G3_weapon_lock` bounds.
- **Custom `--plugin` trackers**: Pass `--plugin <module.py>` exporting `register(registry)` calling `registry.register_tracker(name, fn)`. Each tracker callable must follow:
  - Signature: `fn(frame_rgb: np.ndarray, opts: dict[str, Any]) -> extract_weapon_prior.WeaponAxisFrame`
  - Return contract: `WeaponAxisFrame(angle_mod180_deg: float, confidence: float, span_px: float = 0.0)` with `angle_mod180_deg` in `(-90, +90]` (`NaN` on miss; `+0°` along actor facing, `+90°` straight up), `confidence` in `[0, 1]`, and `span_px >= 0`.

---

## 4. Gate-4 Dual-Gate Automated Validator (`scripts/local/validate_motion.py`)

Every retargeted action can be audited headlessly in Blender against either a core physical contact-topology `Gate4Contract` baseline (`unarmed`, `weapon_carry`, `weapon_2hand`), an external JSON contract/pack (`--contract-pack <pack.json>`, `--contract <contract.json>` or `<pack.json>#<name>`, such as [`configs/examples/action_presets/combat_gate4_contracts.example.json`](../configs/examples/action_presets/combat_gate4_contracts.example.json)), or a custom `--plugin` contract. `validate_motion.py` fails closed with exit code `1` whenever `OVERALL_HARD_PASS` is `False` (pass `--no-strict` for exploratory debugging). In batch retargeting, pass `--strict-gate4` to either `retarget_coupled_ik.py` or `retarget_fbx.py` (implies `--run-gate4` on FBX) to abort with exit code `1` **before** writing `--anims-out` / `--export-glb-dir` / `.blend` artifacts while still preserving diagnostic scorecard/telemetry JSONs:
```bash
blender -b --factory-startup --python-exit-code 1 animated.blend --python scripts/local/validate_motion.py -- \
  --action staff_light_thrust \
  --contract configs/examples/action_presets/combat_gate4_contracts.example.json#linear_thrust \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --out-dir /tmp/gate4_eval --tag thrust
```

| Gate | Metrics Checked | Why It Matters |
|---|---|---|
| **G1 — Gameplay Contract** | Horizontal sweep azimuth span, active-phase elevation `|pitch|`, peak weapon-tip angular velocity, forward (`-Y`) tip reach | Prevents "mathematically valid but weak gameplay" animations |
| **G2 — Biomechanics** | Max wrist bend `wb` (R/L), forearm twist `tw` (R/L), forearm-to-chest clearance `min_chest_cm`, floor grounding `min_sole_cm` | Catches broken wrists, mesh clipping, and foot penetration |
| **G3 — Weapon Lock** | Radial grip cavity error `max_ge` (R/L, target `<= 1.2 cm`), mean hand separation, palm-Z orientation | Guarantees zero hand-off-shaft detachment |
| **Soft Gate — 4-View & `SourceCam` QA** | Auto-renders `Front34 / Side / TopDown / GameCam` across 4 phase frames via Blender EEVEE (configurable with `--render-mode {all,4view,sourcecam,none}` on `validate_motion.py`, `--render --render-mode {all,4view,sourcecam}` on `retarget_coupled_ik.py`, plus `--tile-res >= 64` and `--render-samples >= 1`). When a `CanonicalMotion v3` `.npz` carries virtual camera metadata (`cam_K`, `cam_R_w2c`, `cam_t_w2c`, `cam_wh`), pass `--motion-npz` + `--source-video` (+ optional `--source-cam-mode {both,side_by_side,overlay}` and `--yaw-deg`) to `validate_motion.py`—or pass `--render --source-video` (with `--action-filter` on multi-clip batch configs) to `retarget_coupled_ik.py`—to render matched `SourceCam` side-by-side and 50/50 overlay sheets (note: `xy_motion_scale < 1.0` compresses character XY travel relative to a static camera). | Fast human visual verification directly aligned to the source video camera |

---

## 5. Dual-Source Motion Loop: Generic FBX / Mixamo Retargeter (`scripts/local/retarget_fbx.py`)

Alongside AI-video custom hero skills (`retarget_coupled_ik.py`), **BYOMocap** includes a project-agnostic, headless FBX retargeter (`scripts/local/retarget_fbx.py`) to close the **Dual-Source Motion Loop**: **AI video for signature custom skills + Mixamo / commercial optical-mocap FBX for base locomotion and routine combat**. Both paths share `ik_core.py`, `--rig-profile`, Pure-LBS `0°` elbow-twist protection, and `--anims-out` pure-skeleton `.glb` export (default `60 FPS`, configurable to any positive integer rate via `--fps-out` / `fps_out` on FBX or `--policy` `solver.default_fps_out` on Coupled IK).

### Key Capabilities
- **Declarative Source Profiles (`configs/source_profiles/*.json`)**: Ships with [`configs/source_profiles/mixamo_humanoid.json`](../configs/source_profiles/mixamo_humanoid.json) supporting `mixamorig:`, numbered `mixamorigN:`, and unprefixed bone names (22 body bones + 30 finger bones) plus automatic cardinal facing detection (`+Y/-Y/+X/-X → -Y`). Extend to Rokoko, ActorCore, or studio optical FBX by adding a JSON profile—no Python edits needed.
- **30-Bone Finger Retargeting or Grip Presets (`--finger-mode`)**:
  - `retarget`: Parent-relative local-frame retargeting across all 30 finger bones, invariant to T-pose vs. A-pose rest differences and differing bone rolls.
  - `preset`: Applies calibrated `ik_core.HAND_PRESETS` (`Grip_Tight`, `Grip_Slide`, `Grip_ThumbSupport`, `Grip_Open`) for weapon clips (validated fail-fast; mode-aware defaults apply when `--r-preset`/`--l-preset` are omitted).
- **Root Motion Extraction (`--root-motion`)**:
  - `in-place`: Pins `CTRL-root` at origin and zeros horizontal XY drift on `CTRL-hips` while preserving vertical bob.
  - `root-xy` / `root-xyz`: Projects locomotion travel cleanly onto `CTRL-root → DEF-root` (`root-xyz` clamps `DEF-root.z >= 0` so grounded crouches never sink capsules below floor while jumps lift cleanly) while keeping `DEF-hips` locally centered (`0.000 m` XY drift) for Godot `AnimationTree`, Unity, and Unreal Root Motion.
  - `hips`: Keeps `CTRL-root` fixed and preserves hips XY+Z displacement directly.
- **Selective Per-Foot 2-Bone Leg IK & Plant Lock (`--foot-ik`)**:
  - `none`: Pure FK legs.
  - `ground`: Per-foot floor clamping (`sole_z >= floor_z`) while keeping swing feet completely free in mid-air (pass `--plant-both-feet` to pin both feet on stationary combat stances).
  - `plant-lock`: Automatically detects low-velocity stance-foot contact spans and pins XY with smooth C1 heel-strike/toe-off blending to eliminate foot skating across differing leg proportions.
- **Four Arm Modes (`--arm-mode`) & Declarative Clavicle Control (`--clavicle-mode`)**:
  - `fk`: Rest-aligned FK + `0°` forearm axial twist + declarative clavicle control (`--clavicle-mode rig_auto | ik_elevate | source_2dof`; `rig_auto` protects `RigProfile["clavicle_auto_bones"]` while `ik_elevate` and `source_2dof` mute and counter-compensate auto-clavicle layers cleanly).
  - `ik-hand`: Proportional torso-relative 2-bone arm IK + chest clearance + safe wrist-bend clamping for unarmed actions across differing shoulder/arm proportions.
  - `weapon-carry`: Single-hand weapon carry with live torso-forward thigh-clearance abduction (`--carry-hand` CLI flag; JSON recipe keys `carry_rail_pos`, `carry_abduction_deg`, `carry_flip_axis`), optional 3-DOF IK-guided carry orientation relative to smoothed pelvis heading (`--carry-yaw-deg`, `--carry-pitch-deg`, `--carry-roll-deg`, `--carry-min-lateral-m` / matching JSON keys — omitting all four retains default `hand-follow`), and floor-penetration clamping (`posture_modifiers` including `"weapon_floor_clamp"`, enabled by default), driving `CTRL-weapon` directly (`0.00 mm` grip sync).
  - `weapon-2hand`: Two-handed weapon-first coupled IK reusing `ik_core.place_weapon_and_solve_hands()`, dispatched through the shared `StrategyRegistry` via `--weapon-strategy` (generic core built-ins `wrist_diff` and `planar_fit`, or `--plugin` combat strategies such as `polearm:torso_whip`, `polearm:body_radial_sweep`, `polearm:linear_thrust`, `polearm:diagonal_guard`, `polearm:sagittal_cleave`, `polearm:parametric_arc`, and `polearm:hand_faithful` from `scripts/examples/polearm_combat_plugin.py`, configured via `strategy_params` and backed at runtime by `configs/examples/action_presets/polearm_weapon_strategies.example.json`).

### Usage Examples
```bash
# Single FBX clip (unarmed locomotion with 30-bone fingers, Root Motion on DEF-root, stance plant lock):
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/hero_rigged.blend \
  --rig-profile configs/rig_profiles/biped_byorig.json \
  --fbx path/to/walking_forward.fbx \
  --action-name walk_fwd \
  --arm-mode fk --finger-mode retarget --root-motion root-xy --foot-ik plant-lock \
  --anims-out ./exported_glbs/anim_hero_locomotion.glb

# Batch JSON recipe (locomotion + weapon-carry + two-handed combat + unarmed IK in one .glb; pass --strict-gate4 to gate export):
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/hero_rigged.blend \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config configs/examples/fbx_locomotion_combat.example.json \
  --strict-gate4 \
  --anims-out ./exported_glbs/anim_hero_pack.glb
```

---

## 6. Downstream Reuse Contract, Ubiquitous Language & Strategy Plugins (`--plugin`)

**BYOMocap** is a project-agnostic, stateless motion pipeline: given `(rig.blend, RigProfile, motion_source, ActionRecipe)`, every run is deterministic and idempotent, while frame-to-frame continuity (`prev_palms`, `prev_eul`) stays confined to an explicit per-action `FrameSolverState`.

### 3-Tier Downstream Reuse Model
1. **Tier 1 — Declarative CLI & Config (recommended default)**: Downstream game repositories keep pure data (`RigProfile`, `SourceProfile`, project-level `HumanoidRetargetPolicy` overrides, `Gate4Contract` JSON packs, and `ActionRecipe` files) inside their own game repository—never inside BYOMocap—and invoke `retarget_coupled_ik.py`, `retarget_fbx.py`, and `validate_motion.py` as stateless build steps.
   - **Policy & Contract Layering Precedence**:
     `HumanoidRetargetPolicy` SSOT ([`configs/retarget_policies/humanoid_base.json`](../configs/retarget_policies/humanoid_base.json)) → `--policy <project_policy.json>` (ordered partial overrides) → `ActionRecipe (--config)` → explicit CLI override flags (`--fps-out`, `--clavicle-mode` on `retarget_fbx.py`; `--npz-override` on `retarget_coupled_ik.py`).
   - **External Gate-4 Contract Packs**: Load game-specific Gate-4 thresholds via `--contract-pack <contracts.json>` or reference them directly via `<pack.json>#<name>` / `<single_contract.json>` (reference combat examples live in [`configs/examples/action_presets/combat_gate4_contracts.example.json`](../configs/examples/action_presets/combat_gate4_contracts.example.json)).
   - **Blender-Free CI Config Validation (`scripts/local/validate_config.py`)**: Downstream repositories can validate all profiles, policies, contract packs, plugins, and recipes fail-closed in pure Python CI without Blender (pass `--plugin` whenever a recipe references plugin strategies or modifiers, e.g., `--plugin scripts/examples/polearm_combat_plugin.py` for `configs/examples/thrust_leap_slam_gem_soma.json`):
     ```bash
     uv run --no-sync python scripts/local/validate_config.py \
       --rig-profile path/to/hero_rig.json \
       --policy path/to/project_policy.json \
       --contract-pack path/to/combat_contracts.json \
       --plugin path/to/my_strategies.py \
       --recipe path/to/action_recipes.json --solver coupled_ik
     ```
2. **Tier 2 — Strategy Plugin Injection (`--plugin <module.py>`)**: When a game needs bespoke weapon kinematics, posture modifiers, or Gate-4 rules without modifying BYOMocap source, write a small Python plugin exporting `register(registry)` and pass `--plugin path/to/my_strategies.py`:
   ```python
   import motion_filters as mf
   import numpy as np
   import retarget_strategies as strat

   def my_dual_blade_strategy(kin: strat.BodyKinematicsInput, cfg: dict, weapon_spec: strat.WeaponSpec):
       T = kin.num_frames
       dirs = np.tile(np.array([0.0, -1.0, 0.0]), (T, 1))
       return strat.WeaponTrajectoryPlan(
           dirs=dirs,
           seps=np.full(T, 0.34),
           poles_r=np.tile(np.array([-0.6, 0.3, -0.7]), (T, 1)),
           poles_l=np.tile(np.array([+0.6, 0.3, -0.7]), (T, 1)),
           chest_fwds=np.tile(np.array([0.0, -1.0, 0.0]), (T, 1)),
           anchor_mode="wrist_midpoint",
       )

   def my_lean_modifier(arm, ctx: dict) -> None:
       # Invoked across three standard phases with ctx keys:
       #   {
       #     "frame": int, "total_frames": int, "cfg": dict, "w_air": float,
       #     "phase": "pre_arm" | "pre_weapon_solve" | "post_arm",
       #     "video_weapon_pitch_deg": float | None, "profile": RigProfile,
       #     # On phase == "pre_weapon_solve" (weapon-2hand only, validated fail-closed per modifier):
       #     #   r_tgt: Vector (3D world pos), sep: float (> 0), sdir: unit Vector,
       #     #   front_hand: "R" | "L", pole_r / pole_l: unit Vector,
       #     #   pref_r_p / pref_l_p: unit Vector | None, s_r_rail / s_l_rail: float.
       #     # Unknown/extra keys, non-finite values, zero-length vectors, sep <= 0, or invalid
       #     # front_hand raise ValueError immediately. Updating sep or front_hand while leaving
       #     # both rail coordinates untouched auto-recomputes the opposite rail for downstream modifiers.
       #     "solve": {"r_tgt", "sep", "sdir", "front_hand", "pole_r", "pole_l", "pref_r_p", "pref_l_p", "s_r_rail", "s_l_rail"},
       #   }
       if ctx["phase"] != "pre_arm":
           return
       # Adjust CTRL-* pose bones in place (e.g., upper-body anticipation lean)

   def my_denoise(
       joint_pos_world: np.ndarray,
       joint_rot_world: np.ndarray,
       root_transl: np.ndarray,
       fps: float,
       cfg: dict,
   ) -> mf.DenoisedMotion:
       return mf.DenoisedMotion(
           joint_pos_world=joint_pos_world.copy(),
           joint_rot_world=joint_rot_world.copy(),
           root_transl=root_transl.copy(),
       )

   def register(registry: strat.StrategyRegistry) -> None:
       registry.register_weapon_strategy(
           "mygame:dual_blade",
           my_dual_blade_strategy,
           params_validator=lambda p: p,  # Optional fail-closed validator run at recipe parse time
       )
       registry.register_denoise_strategy("mygame:passthrough", my_denoise)
       registry.register_posture_modifier("mygame:forward_lean", my_lean_modifier)
       registry.register_gate4_contract("mygame:boss_slash", {"min_sweep_az_deg": 90.0, "max_active_elev_deg": 35.0})
   ```
3. **Tier 3 — Solver Primitives SDK**: Highly bespoke state-machine timelines (e.g., single-hand carry transitioning into a two-handed guard loop) can import `ik_core.py` and `retarget_strategies.py` primitives directly without duplicating IK or glTF export logic.

### DDD Ubiquitous Language & Per-Retargeter `ActionRecipe` Support Matrix

| Canonical Term | Meaning & Single Source of Truth |
|---|---|
| `RigProfile` | Target skeleton contract (`scripts/local/contract_schemas.py` pure-stdlib frozen `@dataclass` SSOT: 22-key canonical `ctrl_bones`, 17-key `def_bones`, optional bilateral `clavicle_auto_bones`, `finger_bones`, `weapon_spec`, `footwear_meshes`, `export_names`, `engine_contract`; fails closed on legacy `smpl_to_ctrl`). The bundled MIT procedural rig (`TestRig54`, 45° A-pose in `scripts/local/generate_test_rig.py`) is a strict contract-compatible subset of production `BYORig64` (`TestRig54 ⊆ BYORig64`). |
| `SourceProfile` | External FBX/mocap skeleton mapping (`body_map`, `finger_map`, prefix rules, facing/leg reference bones). |
| `HumanoidRetargetPolicy` | Generic weapon-agnostic humanoid retargeting & biomechanics baseline (`clavicle`, `denoise`, `foot_contact`, `solver`; locked 1:1 to `configs/retarget_policies/humanoid_base.json` and layered via `--policy`). |
| `ActionRecipe` | Unified per-clip JSON recipe (`arm_mode`, `clavicle_mode`, `weapon_strategy`, `anchor_mode`, `denoise_mode`, `finger_mode`, `root_motion`, `foot_ik`, `posture_modifiers`, `gate4_contract`). |
| `arm_mode` | `fk` · `ik-hand` · `weapon-carry` · `weapon-2hand`. |
| `clavicle_mode` | Declarative clavicle control across all `arm_mode`s using `<driver>_<mechanism>` grammar (`rig_auto` [default] · `ik_elevate` · `source_2dof`). `ik_elevate` applies 0°–20° 1-DOF elevation from pre-IK hand target height (evaluated prior to `pre_weapon_solve` modifiers such as `polearm:overhead_torso_align` on `weapon-2hand`). Optional `clavicle_gain` (`0.5`), `clavicle_elev_limits_deg` (`[-6, 22]`), and `clavicle_protract_limits_deg` (`[-15, 20]`) are valid only under `source_2dof` (fail closed otherwise); `ik_elevate` and `source_2dof` automatically mute and post-IK counter-compensate `RigProfile["clavicle_auto_bones"]`. |
| `weapon_strategy` | `StrategyRegistry` key for `weapon-2hand`: generic core built-ins (`wrist_diff`, `planar_fit`) or `--plugin` keys (e.g. `polearm:*` from [`scripts/examples/polearm_combat_plugin.py`](../scripts/examples/polearm_combat_plugin.py), backed by [`configs/examples/action_presets/polearm_weapon_strategies.example.json`](../configs/examples/action_presets/polearm_weapon_strategies.example.json)). |
| `strategy_params` | Optional JSON object on `weapon-2hand` `ActionRecipe`s carrying strictly strategy-private parameters (validated fail-closed by the target strategy's optional `params_validator` during `parse_action_recipe()` and `validate_config.py`; fails closed if non-empty outside `weapon-2hand` or if generic top-level keys are duplicated inside `strategy_params`). |
| `anchor_mode` | Optional per-recipe JSON override for `arm_mode="weapon-2hand"` (`wrist_r`, `wrist_midpoint`, `chest_arc`, `chest_guard`; defaults to the selected `weapon_strategy`'s native anchor mode; fails closed if set outside `weapon-2hand`). Both `wrist_r` and `wrist_midpoint` honor optional `plane_z` / `plane_z_blend`; core built-ins (`wrist_diff`, `planar_fit`) use `WeaponStrategyPolicyDefaults` when overriding `anchor_mode` to `chest_arc`/`chest_guard`, while custom chest-anchor geometry offsets are configured via `--plugin` strategies (`plan.defaults`). |
| `denoise_mode` | `StrategyRegistry` temporal filter for canonical motion: `adaptive` (default, `denoise_tau_still_s`, `denoise_tau_fast_s`, `denoise_v_ref_mps`), `fixed` (`smooth_sigma`), or a `--plugin` key (`register_denoise_strategy`). Setting `smooth_sigma` under `adaptive` or `denoise_tau_*`/`denoise_v_ref_mps` under `fixed` fails closed. |
| `finger_mode` | `retarget` (30-bone source retarget) · `preset` (`Grip_Tight`, `Grip_Slide`, `Grip_ThumbSupport`, `Grip_Open`). |
| `root_motion` | `in-place` · `root-xy` · `root-xyz` · `hips`. |
| `foot_ik` | `none` · `ground` · `plant-lock`. |
| `posture_modifiers` | Composable ordered list of generic core modifiers (`head_forward_gaze`, `weapon_floor_clamp`) or `--plugin` keys (`pre_arm` / `pre_weapon_solve` / `post_arm`, e.g., `polearm:overhead_torso_align` from [`scripts/examples/polearm_combat_plugin.py`](../scripts/examples/polearm_combat_plugin.py); legacy `clavicle_shrug` fails closed in favor of `clavicle_mode: "ik_elevate"`). `pre_arm` runs `head_forward_gaze` and plugin hooks in exact recipe order; `weapon_floor_clamp` runs as a fixed post-`pre_weapon_solve` floor-safety clamp inside weapon placement. |
| `Gate4Contract` | Core physical contact-topology baselines (`unarmed`, `weapon_carry`, `weapon_2hand`) + external JSON contracts/packs (`--contract-pack`, `<pack.json>#<name>`) + optional per-field overrides. |
| `StrategyPlugin` | External `.py` module exposing `register(registry)` loaded via `--plugin`. |
| `FrameSolverState` | Explicit per-action transient continuity state (`prev_palms`, `prev_eul`). |

| `ActionRecipe` Field | `retarget_coupled_ik.py` (`CanonicalMotion v3` `.npz`) | `retarget_fbx.py` (FBX / Mixamo) |
|---|---|---|
| `arm_mode` | `fk`, `ik-hand`, `weapon-carry`, `weapon-2hand` (default: `weapon-2hand`) | `fk`, `ik-hand`, `weapon-carry` (optional `carry_yaw_deg` / `carry_pitch_deg` / `carry_roll_deg` / `carry_min_lateral_m` 3-DOF IK carry), `weapon-2hand` (default: `fk`) |
| `clavicle_mode` | `rig_auto` (default), `ik_elevate`, `source_2dof` (`clavicle_gain`, `clavicle_elev_limits_deg`, `clavicle_protract_limits_deg` only under `source_2dof`); zero backend branching; mutes & counter-compensates `RigProfile["clavicle_auto_bones"]` | `rig_auto` (default), `ik_elevate`, `source_2dof` (CLI `--clavicle-mode`); scale-free `SO(3)` source-rest canonicalization decoupled from output `yaw_deg`; mutes & counter-compensates `RigProfile["clavicle_auto_bones"]` |
| `weapon_strategy` | Core built-ins (`wrist_diff`, `planar_fit`; default: `planar_fit`) + `--plugin` (with optional `strategy_params` + `params_validator`) | Core built-ins (`wrist_diff`, `planar_fit`; default: `wrist_diff`) + `--plugin` (with optional `strategy_params` + `params_validator`) |
| `anchor_mode` | Optional JSON recipe override for `weapon-2hand` (`wrist_r`, `wrist_midpoint`, `chest_arc`, `chest_guard`; defaults to the strategy's native anchor mode when omitted; unknown values, plugin-only `"custom"`, or non-`weapon-2hand` modes fail closed with `ValueError`) | Optional JSON `--config` recipe override for `weapon-2hand` (`wrist_r`, `wrist_midpoint`, `chest_arc`, `chest_guard`); identical fail-closed contract |
| `denoise_mode` | `adaptive` (default, FPS-invariant zero-phase SO(3) + position filter in `motion_filters.py`), `fixed` (explicit `smooth_sigma` Gaussian), or `--plugin` (`register_denoise_strategy`); mismatched `smooth_sigma` / `denoise_tau_*` keys fail closed with `ValueError` | Unsupported (FBX clips keep native optical keyframes; `denoise_*` keys fail closed with `ValueError`) |
| `finger_mode` | Preset + optional WiLoR `finger_curl` modulation (`r_preset`/`l_preset`) | `retarget` (30-bone FBX fingers, default) or `preset` (`r_preset`/`l_preset`) |
| `root_motion` | Canonical root/hips translation (`xy_motion_scale` + optional `use_video_jump`) | `in-place` (default), `root-xy`, `root-xyz`, `hips` |
| `foot_ik` | Dual-foot grounding (`plant_both_feet` + airborne C1 blend) or opt-in contact-guided per-foot C1 grounding (`use_foot_contact_grounding`, default `false`; `foot_contact_low = 0.25`, `foot_contact_high = 0.65`, unilateral floor-proximity gated over `[0.05 m, 0.11 m]` with `0.015 m` anti-penetration ramp; takes precedence over `plant_both_feet` when `foot_contact_prob` is present and degrades to legacy grounding when absent) | `none`, `ground` (default, optional `plant_both_feet`), `plant-lock` (`use_foot_contact_grounding` / `foot_contact_*` fail closed with `ValueError`) |
| `timing_knots` | Monotonic `[[u_out, u_src], ...]` piecewise-linear remap over `[f_start, f_end]` | Monotonic `[[u_out, u_src], ...]` piecewise-linear remap over `[src_f0, src_f1]` |
| `posture_modifiers` | Mode-aware default (`["weapon_floor_clamp"]` on weapon modes, `[]` on unarmed `fk`/`ik-hand`), `head_forward_gaze`, + `--plugin` (`pre_arm` / `pre_weapon_solve` / `post_arm`, e.g. `polearm:overhead_torso_align` via `--plugin scripts/examples/polearm_combat_plugin.py`); legacy `clavicle_shrug` fails closed | Mode-aware default (`["weapon_floor_clamp"]` on weapon modes, `[]` on unarmed `fk`/`ik-hand`), `head_forward_gaze`, + `--plugin` (`pre_arm` / `pre_weapon_solve` / `post_arm`); legacy `clavicle_shrug` fails closed |
| `gate4_contract` | Mode-aware physical topology baseline (`unarmed` / `weapon_carry` / `weapon_2hand`), external JSON path (`<pack.json>#<name>`), or preset/dict override (`--strict-gate4` aborts pre-export on failure) | Mode-aware physical topology baseline (`unarmed` / `weapon_carry` / `weapon_2hand`), external JSON path (`<pack.json>#<name>`), or preset/dict override when `--run-gate4` or `--strict-gate4` is passed |

> **Pre-Blender Strict `ActionRecipe` Validation (`retarget_strategies.validate_action_recipe`)**: Both retargeters validate every recipe before solving (and downstream `doctor` checks can import `validate_action_recipe(cfg, solver="coupled_ik"|"fbx")` directly without `bpy`). Deprecated legacy keys (`weapon_mode`, `axis_source`, `staff_chest_angle_deg`, `staff_elev_deg`, `stabilize_clavicles`, `retarget_clavicles`, `overhead_cleave_align`, `head_forward_align`), legacy `posture_modifiers: ["clavicle_shrug"]`, unknown typo keys, invalid `timing_knots`, and mismatched `clavicle_*` or `denoise_*` tuning keys fail closed with `ValueError`. Non-functional annotation fields (`tag`, `notes`, `status`, `tuning_notes`, `description`, `_meta`, `plugin_params`) are explicitly allowed.
