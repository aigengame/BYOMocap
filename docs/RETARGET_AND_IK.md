# IK Retargeting, Weapon IK, Rig Profiles & Motion Quality Gate Validation

## 1. Why Naive FK Retargeting Fails for Armed Combat
In monocular 3D human recovery, even a small `2–3 cm` relative Z-depth error between left and right wrists (`~30 cm` apart) is amplified by a **~7× lever arm** on a `2.1 m` staff or polearm — causing the weapon tip to whip `15–20 cm` off-plane, hands to detach from the shaft, or wrists to snap past anatomical limits.

**BYOMocap** solves this with a two-pass IK Retargeting stage (`scripts/local/retarget_motion.py` + `scripts/local/ik_core.py`):
1. **Pass 1 (Temporal Denoise & Authentic Body Prior)**: Applies the registered `denoise_mode` (default FPS-invariant speed-adaptive zero-phase `adaptive` in `motion_filters.py`, or explicit `fixed` via `smooth_sigma`) to canonical positions, root translation, and SO(3) rotations, then maps Y-up world poses to Blender Z-up using exact T-pose→A-pose rest-alignment matrices (`ik_core.compute_rest_alignment`), preserving authentic pelvis lunge, spine torque, and head gaze.
2. **Pass 2 (Two-Handed Weapon IK & Foot IK Grounding)**:
   - Stabilizes `CTRL-weapon` via a registered `weapon_strategy` (generic core built-ins `wrist_diff`, `planar_fit`, and `retarget_motion.py`-only `world_axis` for world-pinned weapons such as planted poles or horizontal bars, or `--plugin` strategies such as `polearm:*` from `scripts/examples/polearm_combat_plugin.py`) with generic weapon-direction smoothing (`dir_smooth_sigma`), strategy-private `strategy_params`, and weapon dimensions read strictly from `RigProfile["weapon_spec"]`.
   - Slides grip targets (`MCH-grip.R` / `MCH-grip.L`) along the weapon's local `+Y` shaft rail with reachability clamping (`l_reach_ratio`).
   - Solves **3-iteration closed-loop analytical Two-Bone IK** for both arms (closed-chain weapon-first constraint with 0.0° elbow axial twist by construction, live clavicle lift convergence, WiLoR palm-normal guidance, cylindrical torso clearance, and temporal elbow/palm continuity).
   - Solves **Two-Bone Foot IK** (`ground_both_feet_2bone_ik`) on grounded frames so both soles rest flush at `Z = +0.002 m` without toe burial or floating feet. When `ActionRecipe` sets `"use_foot_contact_grounding": true` (default `false`; enabled on the airborne `gem_soma` Leap Slam showcase recipe while grounded lunges keep `plant_both_feet: true`) and `CanonicalMotion v3` carries optional `foot_contact_prob (T, 2)` (`[L, R]` in `[0.0, 1.0]`, e.g., mapped from `GEM-X` static-joint confidence logits `static_conf_logits`), `retarget_motion.py` combines the contact smoothstep (`foot_contact_low = 0.25`, `foot_contact_high = 0.65`) with a unilateral floor-proximity gate (`motion_contract.gate_foot_contact_by_height`, attenuating airborne soles over `[0.05 m, 0.11 m]` above `floor_z` while smoothly ramping penetrating soles below `floor_z` back to `1.0` over `0.015 m`) before calling `ground_feet_weighted_2bone_ik`. This eliminates grounded/crouch floor penetration while preventing velocity-static false positives at slow-motion jump apexes from pulling airborne feet to the floor, takes precedence over `plant_both_feet` when `foot_contact_prob` is present, and falls back to legacy grounding when absent.

---

### Diagnosing a hand orientation failure

1. Separate repeatability, agreement with a saved clip and physical correctness. Keep the video, extraction settings, rig, recipe, plugin, timing and gate fixed. Save the camera, hand observations and scorecard for each run. A historical clip without extrinsics cannot calibrate a camera.
2. On diagnostic copies, swap the hand group in both directions. Restart from the originals for each single-channel swap. Use confidence and the other axes as controls. A change in verdict identifies the sensitive input. Trace where the first incorrect decision occurs.
3. Record the timestamp, units, frame owner and expected direction at every boundary. For example, use mirrored hands with known camera directions, a non-identity camera and a separate world yaw. Verify that an intentionally wrong transform fails. Follow confidence gaps through interpolation, smoothing, fusion, CanonicalMotion reload and the actual retiming grid. Compare the Blender palm preference, grip point in metres and solved wrist in degrees.
4. Test a fitted rotation on held-out poses. Even a good fit can describe two different camera estimates. Require independent evidence before changing a shared transform. If the vectors check out, compare solver candidates and their costs **before** the first visible failure.
5. Change the earliest demonstrated error. Keep a small regression at that boundary and a separate video-to-export check. Verify both hands, a previously passing clip and a strict failure that writes no GLB.

In [#80](https://github.com/aigengame/BYOMocap/issues/80), the first error occurred during the unseeded grip search in [`solve_arm_on_weapon_closed_loop`](../scripts/local/ik_core.py). The lowest coarse cost need not identify the lowest refined cost. The solver now searches every fine window on the circular palm grid before it records the first palm and elbow pole. Once a previous palm exists, tracking retains its single refinement window.

For a reproducible check, run `BYOMOCAP_RUN_BLENDER_TESTS=1 pytest tests/test_blender_integration.py -k unseeded_weapon_ik`. For the real clip, use [README Step 7](../README.md#step-7--headless-blender-ik-retargeting-weapon-ik-qa--decoupled-gltf-20-export) with separate outputs for fresh `base`, fresh `both` (base FK) and the bundled thrust. Keep the [32° gate](../configs/examples/action_presets/combat_quality_gates.example.json) enabled.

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
    "...": "... (17 required canonical deformation bone keys, plus optional toe.L / toe.R)"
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
  - BYOMocap has **zero runtime dependency** on Auto-Rig Pro (`bpy.ops.arp.*` is never invoked). Weapon modes (`weapon-carry` / `weapon-2hand` in `retarget_fbx.py`), `retarget_motion.py`, and `validate_motion.py` require `CTRL-*`/`DEF-*`/`MCH-*` rigs (such as BYORig 64-bone or `generate_test_rig.py`).
  - `retarget_fbx.py` also reads `ctrl_bones`, `finger_bones`, and `def_bones` for unarmed modes (`fk`, `ik-hand`, `root-motion`, `foot-ik`) on experimental templates such as `biped_arp_native.json`. Upstream `BYORig` fields (`archetype`, `weapon_spec.parent_bone`, `engine_contract`) maintain cross-pipeline parity: `weapon_spec.enabled: false` actively gates weapon modes in both `retarget_motion.py` and `retarget_fbx.py`, `weapon_spec.parent_bone` parents the weapon socket in `generate_test_rig.py`, and `engine_contract.def_prefix` drives fallback deform-bone resolution in `RigProfile.resolve_def_bone()`. If you use ARP as an interactive GUI Blender tool for manual animation polish, keep headless batch retargeting and glTF export cleanly inside BYOMocap's SSOT CLI.
- If `footwear_meshes` is left blank, `ik_core.measure_rest_sole_offsets()` automatically scans all armature-deformed meshes to detect the rest sole floor height.
- **Optional `export_names` & Export Modes (`--anims-out` vs `--export-glb-dir`)**:
  - Both retargeters default to **60 FPS**. Use `--policy` with `solver.default_fps_out` for `retarget_motion.py` (`solver="motion"`). FBX uses the policy default unless a recipe sets `fps_out` or the CLI sets `--fps-out`. The CLI takes precedence. All actions in an FBX batch share one rate.
  - Output rates must be integers from **1 to 32,767 FPS**, the Blender 5.2 scene range. This applies even when saving only a `.blend`. A single rate with `fps_base = 1.0` keeps playback and Blender 5.2.1 glTF timestamps aligned. Source motion can have a fractional rate.
  - Pass `--anims-out <file.glb>` to export only the skeleton animation library (zero meshes). `--anims-out` and `--export-glb-dir` are mutually exclusive.
  - Pass `--export-glb-dir <dir>` (also used by the `BYOMocapBlenderIKRetarget` ComfyUI node) to export both model and animation `.glb` files. You may optionally override the default filenames (`character_model.glb` / `character_anims.glb`) in your rig profile via single-segment filenames:
    ```json
    "export_names": {
      "model": "chr_hero_base.glb",
      "anims": "anim_hero_combat.glb"
    }
    ```

---

## 3. Non-Linear Timing Curves & 2D Weapon-Axis Prior

### 3.1 Non-Linear Timing Curves (`timing_knots`)

Both `retarget_motion.py` and `retarget_fbx.py` share `retarget_strategies.build_normalized_timing_grid()` for monotonic piecewise-linear time remapping via `timing_knots: [[u_out, u_src], ...]` (normalized `0.0..1.0` output time → source time):
- **AI-Video Slow-Mo Compression (`retarget_motion.py`)**: Compresses Stage 2 `0.5x` slow-motion clips (`73–93 frames @ 24fps`) into 60fps game animations (e.g., `thrust`, `38 frames @ 60fps = 0.63s`):
  ```json
  "timing_knots": [[0.00, 0.00], [0.22, 0.18], [0.46, 0.44], [0.68, 0.72], [1.00, 1.00]]
  ```
  Produces deliberate wind-up → explosive forward strike → crisp hold → snappy recovery.
- **FBX Combat Rhythm Shaping (`retarget_fbx.py`)**: Shapes anticipation, charge holds, and release arcs across `[src_f0, src_f1]` on external Mixamo/optical FBX timelines.

### 3.2 2D Weapon-Axis Prior Injection (`scripts/local/extract_weapon_prior.py`)

Monocular 3D human trackers do not observe weapons, so overhead cleaves (`polearm:sagittal_cleave`) benefit from tracking the prop directly in 2D video. `extract_weapon_prior.py` extracts `weapon_pitch_deg` and writes it into `CanonicalMotion v3`; `retarget_motion.py` consumes that field generically when `"use_video_pitch": true` is set in `ActionRecipe` (zero backend branching):

```bash
uv run --no-sync python scripts/local/extract_weapon_prior.py \
  --video showcase/videos/input_leap_slam_1080p.mp4 \
  --motion-npz showcase/data/leap_slam_gem_soma_canonical_v3.npz \
  --out-npz outputs/leap_slam_gem_soma_with_prior_v3.npz \
  --tracker color_line --facing left --pitch-offset-deg -12.0
```

- **Default non-ML tracker (`color_line`)**: Fits Jet's high-contrast orange-tip wooden prop via deterministic per-frame RANSAC + PCA, unwraps continuous pitch modulo 180°, and resamples by normalized clip duration across differing frame rates (e.g., `24 fps` video → `30 fps` `gem_soma`).
- **Oblique-camera calibration (`--pitch-offset-deg`)**: Jet's fixed 35° studio camera looks slightly downward onto the floor grid (`~12°` oblique horizon offset on the showcase `Leap Slam` clip); passing `--pitch-offset-deg -12.0` aligns raw 2D image angles with the sagittal world plane so overhead apex reach stays inside `weapon_lock` bounds.
- **Custom `--plugin` trackers**: Pass `--plugin <module.py>` exporting `register(registry)` calling `registry.register_tracker(name, fn)`. Each tracker callable must follow:
  - Signature: `fn(frame_rgb: np.ndarray, opts: dict[str, Any]) -> extract_weapon_prior.WeaponAxisFrame`
  - Return contract: `WeaponAxisFrame(angle_mod180_deg: float, confidence: float, span_px: float = 0.0)` with `angle_mod180_deg` in `(-90, +90]` (`NaN` on miss; `+0°` along actor facing, `+90°` straight up), `confidence` in `[0, 1]`, and `span_px >= 0`.

---

## 4. Motion Quality Gate Automated Validator (`scripts/local/validate_motion.py`)

Every retargeted action can be audited headlessly in Blender against either a core physical contact-topology `QualityGateContract` baseline (`unarmed`, `weapon_carry`, `weapon_2hand`), an external JSON contract/pack (`--contract-pack <pack.json>`, `--contract <contract.json>` or `<pack.json>#<name>`, such as [`configs/examples/action_presets/combat_quality_gates.example.json`](../configs/examples/action_presets/combat_quality_gates.example.json)), or a custom `--plugin` contract. `validate_motion.py` fails closed with exit code `1` whenever `overall_pass` is `False` (pass `--no-strict` for exploratory debugging). In batch retargeting, `retarget_motion.py` always evaluates scorecards (and writes them under `--eval-dir`), whereas `retarget_fbx.py` skips evaluation by default and runs it only when `--run-quality-gate` or `--strict-quality-gate` is passed (pass `--eval-dir` on `retarget_fbx.py` to persist per-action JSON reports to disk). Passing `--strict-quality-gate` to either retargeter (which implies `--run-quality-gate` on FBX) aborts with exit code `1` **before** writing `--anims-out` / `--export-glb-dir` / `.blend` artifacts while still preserving diagnostic scorecard/telemetry JSONs:
```bash
blender -b --factory-startup --python-exit-code 1 animated.blend --python scripts/local/validate_motion.py -- \
  --action staff_light_thrust \
  --contract configs/examples/action_presets/combat_quality_gates.example.json#linear_thrust \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --out-dir /tmp/quality_gate_eval --tag thrust
```

| Pillar | Enforced Pass/Fail Thresholds (`overall_pass`) | Diagnostic Metrics (Logged, Non-Gating) | Why It Matters |
|---|---|---|---|
| **Gameplay Contract (`gameplay_contract`)** | Horizontal sweep azimuth span, active-phase elevation `abs(pitch)`, peak weapon-tip angular velocity (skipped when `weapon_required` is `False`) | Forward (`-Y`) tip reach (`max_tip_forward_m`), `mean_active_elev_deg`, `apex_frame` | Prevents "mathematically valid but weak gameplay" animations |
| **Biomechanics (`biomechanics`)** | Max wrist bend `max_wb_R_deg` / `max_wb_L_deg`, forearm-to-chest clearance `min_chest_cm`, floor grounding `min_sole_cm` (minimum clearance across ankle heads and resolved toe bone head/tail) | Forearm twist `max_tw_R_deg` / `max_tw_L_deg` | Catches broken wrists, mesh clipping, and foot/toe penetration |
| **Weapon Lock (`weapon_lock`)** | Radial grip cavity error `max_ge` on applicable `weapon_hands` against configured `max_ge_cm` (default `1.2 cm`, e.g., `1.5 cm` in `vertical_cleave`; skipped when unarmed) | `mean_hand_sep_cm`, `mean_palm_Z_R` / `L`, `mean_palm_cos_R` / `L` | Keeps gripping hands within the configured weapon-shaft tolerance |

**Optional Visual QA (Non-Gating — 4-View & `SourceCam`)**: Auto-renders `Front34 / Side / TopDown / GameCam` across 4 phase frames via Blender EEVEE (configurable with `--render-mode {all,4view,sourcecam,none}` on `validate_motion.py`, `--render --render-mode {all,4view,sourcecam}` on `retarget_motion.py`, plus `--tile-res >= 64` and `--render-samples >= 1`). When a `CanonicalMotion v3` `.npz` carries virtual camera metadata (`cam_K`, `cam_R_w2c`, `cam_t_w2c`, `cam_wh`), pass `--motion-npz` + `--source-video` (+ optional `--source-cam-mode {both,side_by_side,overlay}` and `--yaw-deg`) to `validate_motion.py`—or pass `--render --source-video` (with `--action-filter` on multi-clip batch configs) to `retarget_motion.py`—to render matched `SourceCam` side-by-side and 50/50 overlay sheets (note: `xy_motion_scale < 1.0` compresses character XY travel relative to a static camera). Visual QA outputs do not affect `overall_pass`.

---

## 5. Dual-Source Motion Loop: Generic FBX / Mixamo Retargeter (`scripts/local/retarget_fbx.py`)

Use `retarget_motion.py` for AI-video motion and `retarget_fbx.py` for Mixamo or optical motion capture. Both use `ik_core.py`, `--rig-profile`, Pure-LBS elbow-twist protection and the same output rate rules in Section 2 (default 60 FPS). Both support skeleton-only export via `--anims-out`.

### Key Capabilities
- **Declarative Source Profiles (`configs/source_profiles/*.json`)**: Ships with [`configs/source_profiles/mixamo_humanoid.json`](../configs/source_profiles/mixamo_humanoid.json) supporting `mixamorig:`, numbered `mixamorigN:`, and unprefixed bone names (22 body bones + 30 finger bones) plus automatic cardinal facing detection (`+Y/-Y/+X/-X → -Y`). Extend to Rokoko, ActorCore, or studio optical FBX by adding a JSON profile—no Python edits needed.
- **30-Bone Finger Retargeting or Grip Presets (`--finger-mode`)**:
  - `retarget`: Parent-relative local-frame retargeting across all 30 finger bones, invariant to T-pose vs. A-pose rest differences and differing bone rolls.
  - `preset`: Applies calibrated `ik_core.HAND_PRESETS` (`Grip_Tight`, `Grip_Slide`, `Grip_ThumbSupport`, `Grip_Open`) for weapon clips (validated fail-fast; mode-aware defaults apply when `--r-preset`/`--l-preset` are omitted).
- **Root Motion Extraction (`--root-motion`)**:
  - `in-place`: Pins `CTRL-root` at origin and zeros horizontal XY drift on `CTRL-hips` while preserving vertical bob.
  - `root-xy` / `root-xyz`: Projects locomotion travel cleanly onto `CTRL-root → DEF-root` (`root-xyz` clamps `DEF-root.z >= 0` so grounded crouches never sink capsules below floor while jumps lift cleanly) while keeping `DEF-hips` locally centered (`0.000 m` XY drift) for Godot `AnimationTree`, Unity, and Unreal Root Motion.
  - `hips`: Keeps `CTRL-root` fixed and preserves hips XY+Z displacement directly.
- **Selective Per-Foot Two-Bone Foot IK & Plant Lock (`--foot-ik`)**:
  - `none`: Pure FK legs.
  - `ground`: Per-foot floor clamping (`sole_z >= floor_z`) while keeping swing feet completely free in mid-air (pass `--plant-both-feet` to pin both feet on stationary combat stances).
  - `plant-lock`: Automatically detects low-velocity stance-foot contact spans and pins XY with smooth C1 heel-strike/toe-off blending to eliminate foot skating across differing leg proportions.
- **Four Arm Modes (`--arm-mode`) & Declarative Clavicle Control (`--clavicle-mode`)**:
  - `fk`: Rest-aligned FK + `0°` forearm axial twist + declarative clavicle control (`--clavicle-mode rig_auto | ik_elevate | source_2dof`; `rig_auto` protects `RigProfile["clavicle_auto_bones"]` while `ik_elevate` and `source_2dof` mute and counter-compensate auto-clavicle layers cleanly).
  - `ik-hand`: Proportional torso-relative Two-Bone IK + chest clearance + safe wrist-bend clamping for unarmed actions across differing shoulder/arm proportions.
  - `weapon-carry`: Single-hand weapon carry with live torso-forward thigh-clearance abduction (`--carry-hand` CLI flag; JSON recipe keys `carry_rail_pos`, `carry_abduction_deg`, `carry_flip_axis`), optional 3-DOF IK-guided carry orientation relative to smoothed pelvis heading (`--carry-yaw-deg`, `--carry-pitch-deg`, `--carry-roll-deg`, `--carry-min-lateral-m` / matching JSON keys — omitting all four retains default `hand-follow`), and floor-penetration clamping (`posture_modifiers` including `"weapon_floor_clamp"`, enabled by default), driving `CTRL-weapon` directly (`0.00 mm` grip sync).
  - `weapon-2hand`: Two-handed Weapon IK (closed-chain constraint) reusing `ik_core.place_weapon_and_solve_hands()`, dispatched through the shared `StrategyRegistry` via `--weapon-strategy` (generic core built-ins `wrist_diff` and `planar_fit`, or `--plugin` combat strategies such as `polearm:torso_whip`, `polearm:body_radial_sweep`, `polearm:linear_thrust`, `polearm:diagonal_guard`, `polearm:sagittal_cleave`, `polearm:parametric_arc`, and `polearm:hand_faithful` from `scripts/examples/polearm_combat_plugin.py`, configured via `strategy_params` and backed at runtime by `configs/examples/action_presets/polearm_weapon_strategies.example.json`).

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

# Batch JSON recipe (locomotion + weapon-carry + two-handed combat + unarmed IK in one .glb; pass --strict-quality-gate to gate export):
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/hero_rigged.blend \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config configs/examples/fbx_locomotion_combat.example.json \
  --strict-quality-gate \
  --anims-out ./exported_glbs/anim_hero_pack.glb
```

---

## 6. Downstream Reuse Contract, Ubiquitous Language & Strategy Plugins (`--plugin`)

**BYOMocap** is a project-agnostic, stateless motion pipeline: given `(rig.blend, RigProfile, motion_source, ActionRecipe)`, every run is deterministic and idempotent, while frame-to-frame continuity (`prev_palms`, `prev_eul`) stays confined to an explicit per-action `FrameSolverState`.

### 3-Tier Downstream Reuse Model
1. **Tier 1 — Declarative CLI & Config (recommended default)**: Downstream game repositories keep pure data (`RigProfile`, `SourceProfile`, project-level `HumanoidRetargetPolicy` overrides, `QualityGateContract` JSON packs, and `ActionRecipe` files) inside their own game repository—never inside BYOMocap—and invoke `retarget_motion.py`, `retarget_fbx.py`, and `validate_motion.py` as stateless build steps.
   - **Policy & Contract Layering Precedence**:
     `HumanoidRetargetPolicy` SSOT ([`configs/retarget_policies/humanoid_base.json`](../configs/retarget_policies/humanoid_base.json)) → `--policy <project_policy.json>` (ordered partial overrides) → `ActionRecipe (--config)` → explicit CLI override flags (`--fps-out`, `--clavicle-mode` on `retarget_fbx.py`; `--npz-override` on `retarget_motion.py`).
   - **External `QualityGateContract` Packs**: Load game-specific Motion Quality Gate thresholds via `--contract-pack <contracts.json>` or reference them directly via `<pack.json>#<name>` / `<single_contract.json>` (reference combat examples live in [`configs/examples/action_presets/combat_quality_gates.example.json`](../configs/examples/action_presets/combat_quality_gates.example.json)).
   - **Blender-Free CI Config Validation (`scripts/local/validate_config.py`)**: Downstream repositories can validate all profiles, policies, contract packs, plugins, and recipes fail-closed in pure Python CI without Blender (pass `--plugin` whenever a recipe references plugin strategies or modifiers, e.g., `--plugin scripts/examples/polearm_combat_plugin.py` for `configs/examples/thrust_leap_slam_gem_soma.json`):
     ```bash
     uv run --no-sync python scripts/local/validate_config.py \
       --rig-profile path/to/hero_rig.json \
       --policy path/to/project_policy.json \
       --contract-pack path/to/combat_contracts.json \
       --plugin path/to/my_strategies.py \
       --recipe path/to/action_recipes.json --solver motion
     ```
2. **Tier 2 — Strategy Plugin Injection (`--plugin <module.py>`)**: When a game needs bespoke weapon kinematics, posture modifiers, or Motion Quality Gate rules without modifying BYOMocap source, write a small Python plugin exporting `register(registry)` and pass `--plugin path/to/my_strategies.py`:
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
       registry.register_quality_gate_contract("mygame:boss_slash", {"min_sweep_az_deg": 90.0, "max_active_elev_deg": 35.0})
   ```
3. **Tier 3 — Solver Primitives SDK**: Highly bespoke state-machine timelines (e.g., single-hand carry transitioning into a two-handed guard loop) can import `ik_core.py` and `retarget_strategies.py` primitives directly without duplicating IK or glTF export logic.

### Per-Retargeter `ActionRecipe` Capabilities & Accepted Keys Matrix

Canonical domain terms (`RigProfile`, `SourceProfile`, `HumanoidRetargetPolicy`, `ActionRecipe`, `StrategyPlugin`, `Pure-LBS`, `TestRig54`, `Motion Quality Gate`, `QualityGateContract`) are defined in [CONTEXT.md](../CONTEXT.md). The matrix below is organized by capability and lists the exact accepted `ActionRecipe` keys per solver (keys specific to the other solver fail closed with `ValueError` in `from_dict` / `validate_action_recipe`):

| Capability | `retarget_motion.py` (`CanonicalMotion v3` `.npz`) | `retarget_fbx.py` (FBX / Mixamo) |
|---|---|---|
| **Arm Mode** (`arm_mode`) | `arm_mode`: `fk`, `ik-hand`, `weapon-carry`, `weapon-2hand` (default: `weapon-2hand`) | `arm_mode`: `fk`, `ik-hand`, `weapon-carry` (optional `carry_yaw_deg` / `carry_pitch_deg` / `carry_roll_deg` / `carry_min_lateral_m` 3-DOF IK carry), `weapon-2hand` (default: `fk`) |
| **Clavicle Control** (`clavicle_mode`) | `clavicle_mode`: `rig_auto` (default), `ik_elevate` (`0°–20°` 1-DOF elevation from pre-IK hand height, evaluated prior to `pre_weapon_solve` modifiers on `weapon-2hand`), `source_2dof` (`clavicle_gain=0.5`, `clavicle_elev_limits_deg=[-6, 22]`, `clavicle_protract_limits_deg=[-15, 20]` valid only under `source_2dof`); zero backend branching; mutes & counter-compensates `RigProfile["clavicle_auto_bones"]` | `clavicle_mode`: `rig_auto` (default), `ik_elevate` (`0°–20°` pre-`pre_weapon_solve` 1-DOF elevation), `source_2dof` (CLI `--clavicle-mode`, same optional `source_2dof`-only limits); scale-free `SO(3)` source-rest canonicalization decoupled from output `yaw_deg`; mutes & counter-compensates `RigProfile["clavicle_auto_bones"]` |
| **Weapon Strategy** (`weapon_strategy`) | `weapon_strategy`: core built-ins (`wrist_diff`, `planar_fit`, `world_axis`; default: `planar_fit`) + `--plugin` (e.g., `polearm:*` from `scripts/examples/polearm_combat_plugin.py`). `world_axis` locks a world-pinned weapon axis (e.g., planted pole or horizontal bar), shifts the character root (`CTRL-hips`) in world space to keep grips pinned and search for torso/head clearance `>= min_body_clearance_m` (warning with the action name and achieved clearance if the solver does not find a position meeting `min_body_clearance_m`), and uses `front_hand` (`"L"` \| `"R"`) to select which hand sits further along `+axis_world` | `weapon_strategy`: core built-ins (`wrist_diff`, `planar_fit`; default: `wrist_diff`) + `--plugin` (`world_axis` is not supported in FBX and fails closed with `ValueError`) |
| **Strategy Params** (`strategy_params`) | `strategy_params`: optional JSON object on `weapon-2hand` recipes carrying strategy-private parameters (validated fail-closed by the target strategy's optional `params_validator` in `parse_action_recipe()` and `validate_config.py`; fails closed if non-empty outside `weapon-2hand` or if generic top-level keys such as `weapon_strategy`, `hand_sep`, `front_hand`, `anchor_mode`, `s_r_rail`, or `s_l_rail_fixed` are duplicated inside `strategy_params`). Built-in `world_axis` accepts exactly 4 validated keys: `axis_world` (non-zero 3D vector, default `[0, 0, 1]`, normalized to unit length before verticality check `\|u · (0,0,1)\| >= 0.9`), `anchor_xy_mode` (`"start_midpoint"` \| `"mean_midpoint"`, default `"start_midpoint"`), `anchor_z_mode` (`"floor_contact"` \| `"mean_midpoint"`, default `"floor_contact"` when vertical else `"mean_midpoint"`; `"floor_contact"` fails closed on non-vertical axes), and `min_body_clearance_m` (non-negative float, default `0.22`) | `strategy_params`: identical `weapon-2hand`-only contract and fail-closed `params_validator` / duplicate-key validation |
| **Weapon Anchor** (`anchor_mode`) | `anchor_mode`: optional JSON recipe override for `weapon-2hand` (`wrist_r`, `wrist_midpoint`, `chest_arc`, `chest_guard`; defaults to the strategy's native anchor mode when omitted; both `wrist_r` and `wrist_midpoint` honor optional `plane_z` / `plane_z_blend`; core built-ins use `WeaponStrategyPolicyDefaults` for `chest_arc`/`chest_guard`, while custom chest-anchor offsets are configured via `--plugin` `plan.defaults`; combining `weapon_strategy: "world_axis"` with top-level `anchor_mode`, `s_r_rail`, or `s_l_rail_fixed`, unknown values, plugin-only `"custom"`, or non-`weapon-2hand` modes fail closed with `ValueError`) | `anchor_mode`: optional JSON `--config` recipe override for `weapon-2hand` (`wrist_r`, `wrist_midpoint`, `chest_arc`, `chest_guard`); identical `plane_z`, `WeaponStrategyPolicyDefaults`, plugin offset, and fail-closed contract |
| **Yaw Alignment** (`yaw_align_mode`) | `yaw_align_mode`: `"auto"` (default, also governed by `HumanoidRetargetPolicy.solver.yaw_align_mode`), `"mid_clip"`, or `"start_pose"`. Explicit numeric `yaw_deg` always overrides `yaw_align_mode`. Under `"auto"`, clips whose total unwrapped heading span `>= 120.0°` align to the circular mean of the opening `min(3, T)` frames (`"start_pose"`), preventing `180°` heading flips on full-turn spins while keeping linear/short-arc clips on the `[20%..80%]` mid-clip window (`"mid_clip"`) | Unsupported (`yaw_align_mode` fails closed with `ValueError`; FBX uses `SourceProfile` cardinal facing detection + explicit `yaw_deg`) |
| **Denoising** (`denoise_mode`) | `denoise_mode`: `adaptive` (default, FPS-invariant zero-phase SO(3) + position filter in `motion_filters.py` with `denoise_tau_still_s`, `denoise_tau_fast_s`, `denoise_v_ref_mps`), `fixed` (explicit `smooth_sigma` Gaussian), or `--plugin` (`register_denoise_strategy`); mismatched `smooth_sigma` under `adaptive` or `denoise_tau_*` / `denoise_v_ref_mps` under `fixed` fail closed with `ValueError` | Unsupported (FBX clips keep native optical keyframes; `denoise_mode` / `denoise_*` keys fail closed with `ValueError`) |
| **Finger Control** | `r_preset`, `l_preset`: grip preset + optional WiLoR `finger_curl` modulation (`finger_mode` is FBX-only and fails closed on `solver="motion"`) | `finger_mode`: `retarget` (30-bone FBX fingers, default) or `preset` (with `r_preset` / `l_preset`) |
| **Root Motion** | `xy_motion_scale` + optional `use_video_jump` (`root_motion` is FBX-only and fails closed on `solver="motion"`) | `root_motion`: `in-place` (default), `root-xy`, `root-xyz`, `hips` |
| **Foot Grounding** | `plant_both_feet` (default `false`; dual-foot grounding + airborne C1 blend — keep `false` or use `use_foot_contact_grounding: true` on tilted/airborne `world_axis` spins so hip drop does not pull hands away from pinned grips) or opt-in `use_foot_contact_grounding` (default `false`; `foot_contact_low = 0.25`, `foot_contact_high = 0.65`, unilateral floor-proximity gated over `[0.05 m, 0.11 m]` with `0.015 m` anti-penetration ramp; takes precedence over `plant_both_feet` when `foot_contact_prob` is present and degrades to legacy grounding when absent); `foot_ik` is FBX-only and fails closed on `solver="motion"` | `foot_ik`: `none`, `ground` (default, optional `plant_both_feet`), `plant-lock` (`plant_height_thresh_m`, `plant_speed_thresh_mps`, `plant_min_frames`, `plant_blend_frames`; `use_foot_contact_grounding` / `foot_contact_*` fail closed on FBX) |
| **Timing Remap** (`timing_knots`) | `timing_knots`: monotonic `[[u_out, u_src], ...]` piecewise-linear remap over `[f_start, f_end]` (or `[t_start, t_end]`) | `timing_knots`: monotonic `[[u_out, u_src], ...]` piecewise-linear remap over `[f_start, f_end]` (or `[t_start, t_end]`) |
| **Posture Modifiers** (`posture_modifiers`) | `posture_modifiers`: mode-aware default (`["weapon_floor_clamp"]` on weapon modes, `[]` on unarmed `fk`/`ik-hand`), `head_forward_gaze`, + `--plugin` (`pre_arm` / `pre_weapon_solve` / `post_arm`, e.g., `polearm:overhead_torso_align` via `--plugin scripts/examples/polearm_combat_plugin.py`); `pre_arm` runs `head_forward_gaze` and plugin hooks in exact recipe order, while `weapon_floor_clamp` runs as a fixed post-`pre_weapon_solve` floor-safety clamp inside weapon placement except on `world_axis` (where axis orientation is world-pinned and floor contact is governed by `anchor_z_mode: "floor_contact"`); legacy `clavicle_shrug` fails closed | `posture_modifiers`: identical mode-aware default, `pre_arm` exact recipe order, fixed post-`pre_weapon_solve` `weapon_floor_clamp` placement, and fail-closed legacy `clavicle_shrug` contract |
| **Motion Quality Gate** (`quality_gate`) | `quality_gate`: mode-aware physical topology baseline (`unarmed` / `weapon_carry` / `weapon_2hand`), external JSON path (`<pack.json>#<name>`), or preset/dict override (always evaluated; `--strict-quality-gate` aborts pre-export on failure) | `quality_gate`: mode-aware physical topology baseline (`unarmed` / `weapon_carry` / `weapon_2hand`), external JSON path (`<pack.json>#<name>`), or preset/dict override (evaluated only when `--run-quality-gate` or `--strict-quality-gate` is passed; only `--strict-quality-gate` blocks export; pass `--eval-dir` to write JSON reports) |

> **Pre-Blender Strict `ActionRecipe` Validation (`retarget_strategies.validate_action_recipe`)**: Both retargeters validate every recipe before solving (and downstream `doctor` checks can import `validate_action_recipe(cfg, solver="motion"|"fbx")` directly without `bpy`). Deprecated legacy keys (`weapon_mode`, `axis_source`, `staff_chest_angle_deg`, `staff_elev_deg`, `stabilize_clavicles`, `retarget_clavicles`, `overhead_cleave_align`, `head_forward_align`), legacy `posture_modifiers: ["clavicle_shrug"]`, unknown typo keys, invalid `timing_knots`, and mismatched `clavicle_*` or `denoise_*` tuning keys fail closed with `ValueError`. Non-functional annotation fields (`tag`, `notes`, `status`, `tuning_notes`, `description`, `_meta`, `plugin_params`) are explicitly allowed.
