# Mocap Proxy Actor v2 — Canonical Studio Reference Specification

Reusable identity & studio reference specification for **BYOMocap** (`35° Oblique-Front Monocular Generative Mocap Proxy Pipeline`: `ComfyUI (Proxy Actor v2 -> Pluggable 720p+@24fps 0.5x slow I2V/FLF2V [MiniMax-H3 / Wan / etc.] -> 1080p SPAN SR) -> FlowHMR (base_static) + WiLoR-mini (1280+ROI) -> Two-Pass Coupled IK`).

## Reference Assets (`showcase/actor_ref/`)

- [`proxy_actor_v2_35deg_master.png`](../showcase/actor_ref/proxy_actor_v2_35deg_master.png): Locked 35° oblique-front studio master anchor with a straight rigid 2.1 m terracotta-brown wooden bo staff (bright orange tape wraps at both ends). Use as the canonical start/identity anchor for FLF2V / I2V motion generation.
- [`proxy_actor_v2_turnaround_3view.png`](../showcase/actor_ref/proxy_actor_v2_turnaround_3view.png): Empty-handed 3-view turnaround (front, 35° oblique 3/4, 90° side profile) showing every suit seam, joint band, bare-hand proportion, and footwear profile unobstructed.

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
   - **No clavicle/collar bands** — clean dark charcoal crew neck avoids jaw/neck segmentation clutter.
   - **Rigid prop with high-contrast end caps** — bright orange tape wraps at both ends make weapon-axis verification trivial.
7. **Capture Timing**:
   - Generate at native **`24 fps` + `0.5x` slow motion** (`0.35x–0.4x` or 2-stage FLF2V for ultra-fast acrobatic moves).
   - **Never** apply pixel-space 60fps optical-flow interpolation before FlowHMR/WiLoR (it smears hands and adds phantom blur); instead remap 24fps→60fps cleanly in skeletal space via `timing_knots`.
