# Jet — BYOMocap Canonical Virtual Mocap Actor (`v2` Spec)

**Jet** is **BYOMocap**'s canonical vision-engineered virtual mocap performer (analogous to Unreal Engine's Manny/Quinn, Mixamo's Y-Bot, or Unity's Robot Kyle)—a **software-defined mocap suit** designed specifically for slow-motion AI video generation, 1080p SPAN super-resolution, pluggable 22-joint 3D HMR recovery (`FlowHMR + WiLoR-mini` or `GEM-SOMA`), and headless Blender IK Retargeting (`Two-Bone IK` + `Weapon IK`; see [ARCHITECTURE.md](ARCHITECTURE.md)). Because **Jet** is decoupled from your final game character, every captured clip retargets cleanly onto any custom rig profile.

| Visual Engineering Feature | Downstream CV / Retargeting Impact |
|---|---|
| **35° Fixed Oblique Rig + Diagonal Floor Grid** | Locks static camera geometry & ground plane → **-80%** Thrust ankle height span (`9.72 → 1.91 cm`) & **-97%** Leap Slam landing drift (`4.39 → 0.13 cm`) on `FlowHMR (--static_camera)` ([benchmark definitions](../README.md#3d-extraction--pose-benchmarks-flowhmr_wilor-vs-gem_soma-vs-gvhmr)) |
| **Jet-Black Compression Suit + 10 Cyan Joint Bands + Silver Pelvis Belt** | Eliminates loose cloth occlusion & anchors shoulder/elbow/wrist/knee/ankle & pelvis yaw |
| **Bare Hands (Zero Gloves or Sleeve Overlap)** | Paired with 1080p SPAN + 3D Wrist ROI → up to **100%** `WiLoR-mini` recall & clean palm polarity |
| **Rigid Orange-Tipped Prop** | Suppresses weapon bending/melting in AI video → enables **`< 4 mm`** two-handed `Weapon IK` lock |

## Reference Assets (`showcase/actor_ref/` & `showcase/keyframes/`)

- [`proxy_actor_v2_35deg_master.png`](../showcase/actor_ref/proxy_actor_v2_35deg_master.png): **Identity & armed-prop appearance reference sheet** on the locked 35° oblique-front studio grid with a straight rigid 2.1 m terracotta-brown wooden bo staff (bright orange tape wraps at both ends). Use this sheet to condition ImageGen when authoring action-specific start/end keyframes — **do not feed this one-handed standing sheet directly as a two-handed combat I2V start frame**, as forcing a mid-clip grip switch can cause weapon-body clipping.
- [`proxy_actor_v2_turnaround_3view.png`](../showcase/actor_ref/proxy_actor_v2_turnaround_3view.png): Empty-handed 3-view **identity reference sheet** (front, 35° oblique 3/4, 90° side profile) showing every suit seam, joint band, bare-hand proportion, and footwear profile unobstructed. Used directly as `<Picture 1>` for `Ref2VA` motion transfer (see [`configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml`](../configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml) and [`showcase/videos/ref2va_jet_v2_basketball_drill_1080p.mp4`](../showcase/videos/ref2va_jet_v2_basketball_drill_1080p.mp4)).
- **Pose-Matched Jet v2 Action Keyframes (`showcase/keyframes/`)**:
  - Single-stage I2V Staff Thrust start anchor: [`thrust_start_anchor_v2.png`](../showcase/keyframes/thrust_start_anchor_v2.png) (two-handed coiled thrust grip, verified on 8 GB local CUDA in [CLI_PIPELINE.md](CLI_PIPELINE.md)).
  - Two-stage FLF2V Leap Slam keyframes: [`leap_slam_key_a_launch_v2.png`](../showcase/keyframes/leap_slam_key_a_launch_v2.png) → [`leap_slam_key_b_apex_v2.png`](../showcase/keyframes/leap_slam_key_b_apex_v2.png) → [`leap_slam_key_c_impact_v2.png`](../showcase/keyframes/leap_slam_key_c_impact_v2.png) (all 10 cyan bands verified; local 8 GB 1080p output in [`showcase/videos/input_leap_slam_v2_1080p.mp4`](../showcase/videos/input_leap_slam_v2_1080p.mp4)).

## Visual-Tracking Engineering Spec (Zero OOD Domain Shift)

Why design a dedicated proxy actor instead of generating videos of your final fantasy/armored character directly? Loose capes, armor pauldrons, gloves, and busy backgrounds degrade monocular 3D HMR depth and hand detection/pose accuracy. Engineering the synthetic actor for vision models yields dramatic stability gains:

1. **10 Thin Bright Cyan Joint Bands**: Upper deltoids/shoulders, elbows, wrists, knees, ankles — provide unambiguous visual joint landmarks without triggering out-of-distribution texture artifacts.
2. **Pelvis Anchor**: Single subtle matte light-silver-gray horizontal athletic waistband wrapping the iliac/pelvis line to stabilize pelvis yaw and tilt estimation in SAM-3D-Body / FlowHMR.
3. **Thorax / Spine Twist Anchor**: Ultra-thin matte light-silver-gray vertical center-sternum seam + subtle rib side-seam to disambiguate chest vs. pelvis twist without loud grids or checkered patterns.
4. **Footwear Upgrade**: Low-profile fitted dark-charcoal martial training shoes with a crisp bright white rubber outsole rim and clear toe/heel contour — dramatically improves foot yaw and floor contact detection over plain dark socks.
5. **Studio & Camera Geometry**:
   - Locked **35° oblique-front camera** (avoids dead-front depth ambiguity AND dead-side self-occlusion of the far limb).
   - Clean light-gray studio cyclorama with crisp **diagonal floor perspective grid** (locks static camera geometry and suppresses vertical floor drift).
6. **Strict Boundaries**:
   - **Bare hands only** — no gloves, no finger tape (maximizes 1080p WiLoR-mini MANO accuracy).
   - **No clavicle/collar bands (even under 22-bone `CanonicalMotion v3`)** — clean dark charcoal crew neck avoids jaw/neck segmentation clutter. Monocular 3D HMR extractors (`FlowHMR`, `GEM-X`) do not track custom optical markers and COCO/ViTPose 2D keypoints have no clavicle landmark; instead, `clavicle.L/R` 2-DOF swing is inferred from the two endpoints already anchored by Jet's **center-sternum seam** (`spine.003`) and **upper-deltoid cyan bands** (`upper_arm.L/R`). Adding high-contrast clavicle/collar bands risks color merging with shoulder/wrist bands during overhead or tight-chest poses, OOD jaw/neck confusion, and temporal flicker in AI-generated video (if a future Jet v3 ever targets bare-handed scapular close-ups, test only a low-contrast matte seam via A/B benchmark).
   - **Rigid prop with high-contrast end caps** — bright orange tape wraps at both ends make weapon-axis verification trivial.
7. **Capture Timing**:
   - Generate at native **`24 fps` + `0.5x` slow motion** (`0.35x–0.4x` or 2-stage FLF2V for ultra-fast acrobatic moves).
   - **Never** apply pixel-space 60fps optical-flow interpolation before FlowHMR/WiLoR (it smears hands and adds phantom blur); instead remap 24fps→60fps cleanly in skeletal space via `timing_knots`.
