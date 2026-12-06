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
  - [`configs/rig_profiles/biped_arp_staff.json`](../configs/rig_profiles/biped_arp_staff.json) (Auto-Rig Pro / CTRL+DEF humanoid + two-handed weapon rail)
  - [`configs/rig_profiles/biped_mixamo_template.json`](../configs/rig_profiles/biped_mixamo_template.json) (Adobe Mixamo `mixamorig:*` starter mapping)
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
