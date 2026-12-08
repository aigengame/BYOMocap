# Layer-2 Coupled Weapon-Hand IK, Rig Profiles & Gate-4 Validation

## 1. Why Naive FK Retargeting Fails for Armed Combat
In monocular 3D human recovery, even a small `2–3 cm` relative Z-depth error between left and right wrists (`~30 cm` apart) is amplified by a **~7× lever arm** on a `2.1 m` staff or polearm — causing the weapon tip to whip `15–20 cm` off-plane, hands to detach from the shaft, or wrists to snap past anatomical limits.

**BYOMocap** solves this with a two-layer decoupled solver (`scripts/local/retarget_coupled_ik.py` + `scripts/local/ik_core.py`):
1. **Pass 1 (Authentic Body Prior)**: Maps SMPL-H `global_orient`, `body_pose`, and `transl` from Y-up to Blender Z-up using exact T-pose→A-pose rest-alignment matrices (`ik_core.compute_rest_alignment`), preserving authentic pelvis lunge, spine torque, and head gaze.
2. **Pass 2 (Weapon-First Coupled IK & Foot Grounding)**:
   - Stabilizes `CTRL-weapon` along the action's gameplay contract (`thrust_linear_staff`, `leap_sagittal_cleave`, `block_diagonal_shield`, `monocular_planar_fit`) with smooth Gaussian filtering (`smooth_sigma`).
   - Slides grip targets (`MCH-grip.R` / `MCH-grip.L`) along the weapon's local `+Y` shaft rail with reachability clamping (`l_reach_ratio`).
   - Solves **3-iteration closed-loop analytical 2-bone arm IK** (0.0° elbow axial twist by construction, live clavicle lift convergence, WiLoR palm-normal guidance, cylindrical torso clearance, and temporal elbow/palm continuity).
   - Solves **2-bone analytical leg IK** (`ground_both_feet_2bone_ik`) on grounded frames so both soles rest flush at `Z = +0.002 m` without toe burial or floating feet.

---

## 2. Adapting to Your Own Character Rig (`configs/rig_profiles/*.json`)

Create a JSON rig profile matching your Blender armature (no Python edits required):

```json
{
  "name": "my_hero_rig",
  "armature_name": "Hero_Armature",
  "weapon_mesh_name": "Hero_Staff",
  "character_mesh_prefix": "Hero_",
  "footwear_meshes": { "L": "Hero_Boot_L", "R": "Hero_Boot_R" },
  "weapon_spec": {
    "length_m": 2.14,
    "grip_radius_m": 0.019,
    "grip_l_rest_offset_y": 0.28,
    "ctrl_weapon_bone": "CTRL-weapon",
    "mch_grip_r_bone": "MCH-grip.R",
    "mch_grip_l_bone": "MCH-grip.L"
  },
  "smpl_to_ctrl": {
    "0": "CTRL-hips",
    "...": "..."
  }
}
```

- Starter templates provided:
  - [`configs/rig_profiles/biped_byorig_staff.json`](../configs/rig_profiles/biped_byorig_staff.json) (canonical BYORig 64-bone Pure-LBS `CTRL+DEF` humanoid + two-handed weapon rail; also compatible with `generate_test_rig.py`'s 54-DEF-bone smoke-test rig)
  - [`configs/rig_profiles/biped_arp_staff.json`](../configs/rig_profiles/biped_arp_staff.json) (reference 54-DEF-bone `CTRL+DEF` humanoid + two-handed staff rail matching `scripts/local/generate_test_rig.py`)
  - [`configs/rig_profiles/biped_arp_native.json`](../configs/rig_profiles/biped_arp_native.json) (*experimental bone-mapping template* for native Auto-Rig Pro unarmed armatures `c_traj` / `c_root_master.x` / `c_arm_fk.l/r` / `c_index1.l/r` in `retarget_fbx.py` `fk` / `ik-hand` / `root-motion` / `foot-ik` modes)
  - [`configs/rig_profiles/biped_mixamo_template.json`](../configs/rig_profiles/biped_mixamo_template.json) (*experimental bone-mapping template* for Adobe Mixamo `mixamorig:*` target rigs)
- **Solver Scope & Optional External DCC Tool Positioning (Auto-Rig Pro / ARP Remap)**:
  - BYOMocap has **zero runtime dependency** on Auto-Rig Pro (`bpy.ops.arp.*` is never invoked). Weapon-coupled solvers (`retarget_coupled_ik.py`, `validate_motion.py`, and `retarget_fbx.py` `--arm-mode weapon-carry | weapon-2hand`) require `CTRL-*`/`DEF-*`/`MCH-*` rigs (such as BYORig 64-bone or `generate_test_rig.py`).
  - `retarget_fbx.py` also reads `ctrl_bones`, `finger_bones`, and `def_bones` for unarmed modes (`fk`, `ik-hand`, `root-motion`, `foot-ik`) on experimental templates such as `biped_arp_native.json`. Optional upstream BYORig fields (`archetype`, `weapon_spec.parent_bone`, `engine_contract`) are carried as passthrough metadata for cross-pipeline consistency (while `weapon_spec.enabled: false` actively gates weapon modes in `retarget_fbx.py`). If you use ARP as an interactive GUI Blender tool for manual animation polish, keep headless batch retargeting and glTF export cleanly inside BYOMocap's SSOT CLI.
- If `footwear_meshes` is left blank, `ik_core.measure_rest_sole_offsets()` automatically scans all armature-deformed meshes to detect the rest sole floor height.
- **Optional `export_names` & Export Modes (`--anims-out` vs `--export-glb-dir`)**:
  - Pass `--anims-out <file.glb>` (recommended CLI SSOT mode) to export **only** the pure-skeleton, 0-mesh 60fps animation library `.glb` without touching character geometry owned by `BYORig`. `--anims-out` and `--export-glb-dir` are mutually exclusive.
  - Pass `--export-glb-dir <dir>` (also used by the `BYOMocapBlenderCoupledIK` ComfyUI node) to export both model and animation `.glb` files. You may optionally override the default filenames (`character_model.glb` / `character_anims.glb`) in your rig profile via single-segment filenames:
    ```json
    "export_names": {
      "model": "chr_hero_base.glb",
      "anims": "anim_hero_combat.glb"
    }
    ```

---

## 3. Slow-Mo to Game-Feel Timing Compression (`timing_knots`)

Because Stage 2 generates `0.5x` slow-motion video (`73–93 frames @ 24fps`), `retarget_coupled_ik.py` remaps time non-linearly into 60fps game animations via `timing_knots: [[dst_norm, src_norm], ...]`:
- Example (`thrust`, `38 frames @ 60fps = 0.63s`):
  ```json
  "timing_knots": [[0.00, 0.00], [0.22, 0.18], [0.46, 0.44], [0.68, 0.72], [1.00, 1.00]]
  ```
  Produces deliberate wind-up → explosive forward strike → crisp hold → snappy recovery.

---

## 4. Gate-4 Dual-Gate Automated Validator (`scripts/local/validate_motion.py`)

Every retargeted action can be audited headlessly in Blender:
```bash
blender -b animated.blend --python scripts/local/validate_motion.py -- \
  --action staff_light_thrust \
  --rig-profile configs/rig_profiles/biped_arp_staff.json \
  --out-dir /tmp/gate4_eval --tag thrust
```

| Gate | Metrics Checked | Why It Matters |
|---|---|---|
| **G1 — Gameplay Contract** | Horizontal sweep azimuth span, active-phase elevation `|pitch|`, peak weapon-tip angular velocity, forward (`-Y`) tip reach | Prevents "mathematically valid but weak gameplay" animations |
| **G2 — Biomechanics** | Max wrist bend `wb` (R/L), forearm twist `tw` (R/L), forearm-to-chest clearance `min_chest_cm`, floor grounding `min_sole_cm` | Catches broken wrists, mesh clipping, and foot penetration |
| **G3 — Weapon Lock** | Radial grip cavity error `max_ge` (R/L, target `<= 1.2 cm`), mean hand separation, palm-Z orientation | Guarantees zero hand-off-shaft detachment |
| **Soft Gate — 4-View Sheet** | Auto-renders `Front34 / Side / TopDown / GameCam` across 4 phase frames | Fast human visual verification |

---

## 5. Dual-Source Motion Loop: Generic FBX / Mixamo Retargeter (`scripts/local/retarget_fbx.py`)

Alongside AI-video custom hero skills (`retarget_coupled_ik.py`), **BYOMocap** includes a project-agnostic, headless FBX retargeter (`scripts/local/retarget_fbx.py`) to close the **Dual-Source Motion Loop**: **AI video for signature custom skills + Mixamo / commercial optical-mocap FBX for base locomotion and routine combat**. Both paths share `ik_core.py`, `--rig-profile`, Pure-LBS `0°` elbow-twist protection, and `--anims-out` pure-skeleton 60fps `.glb` export.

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
- **Four Arm Modes (`--arm-mode`)**:
  - `fk`: Rest-aligned FK + `0°` forearm axial twist + `MCH-clavicle_auto` protection (`--retarget-clavicles` to override).
  - `ik-hand`: Proportional torso-relative 2-bone arm IK + chest clearance + safe wrist-bend clamping for unarmed actions across differing shoulder/arm proportions.
  - `weapon-carry`: Single-hand weapon carry with live torso-forward thigh-clearance abduction (`--carry-hand` CLI flag; JSON recipe keys `carry_rail_pos`, `carry_abduction_deg`) and floor-penetration clamping (`clamp_weapon_floor`), driving `CTRL-weapon` directly (`0.00 mm` grip sync).
  - `weapon-2hand`: Two-handed weapon-first coupled IK reusing `ik_core.place_weapon_and_solve_hands()`, supporting `--weapon-axis-source wrist_diff | body_radial_sweep | torso_whip` (use `torso_whip` or `body_radial_sweep` for tight-hilt sword/axe clips).

### Usage Examples
```bash
# Single FBX clip (locomotion with 30-bone fingers, Root Motion on DEF-root, stance plant lock):
blender -b --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/hero_rigged.blend \
  --rig-profile configs/rig_profiles/biped_byorig_staff.json \
  --fbx path/to/walking_forward.fbx \
  --action-name walk_fwd \
  --arm-mode fk --finger-mode retarget --root-motion root-xy --foot-ik plant-lock \
  --anims-out ./exported_glbs/anim_hero_locomotion.glb

# Batch JSON recipe (locomotion + weapon-carry + two-handed combat + unarmed IK in one .glb):
blender -b --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/hero_rigged.blend \
  --rig-profile configs/rig_profiles/biped_byorig_staff.json \
  --config configs/examples/fbx_locomotion_combat.example.json \
  --anims-out ./exported_glbs/anim_hero_pack.glb
```
