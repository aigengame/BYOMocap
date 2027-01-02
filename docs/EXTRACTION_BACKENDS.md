# Pluggable 3D Extraction Backends & Commercial Licensing Audit

This document records the live upstream license & capability audit for the **BYOMocap Motion Recovery Domain** (3D motion recovery from monocular video) and specifies the skeleton-agnostic **`CanonicalMotion v3`** contract and pluggable **`ExtractionBackendRegistry`** introduced for [Issue #32](https://github.com/aigengame/BYOMocap/issues/32).

---

## 1. Upstream License & Capability Matrix (Live Repository Audit)

BYOMocap itself ships **MIT-licensed code only** with zero bundled weights or body models. Commercial eligibility of a full **Source A** (AI video → 3D) run is determined by the full upstream Motion Recovery dependency chain (source code + pretrained weights + parametric body model + detectors + backbone/hand estimator):

| Backend / Candidate | Scope | Source Code License | Weights / Body Model / Backbone / Detector Licenses | Commercial Clean? | Static Camera & World Trajectory | Status in BYOMocap |
| --- | --- | --- | --- | --- | --- | --- |
| **`flowhmr_wilor`** (`flowhmr/flowhmr` + `warmshao/WiLoR-mini`) | Body (`SMPL-H`) + Hands (`MANO`) | FlowHMR academic license (permissive output clause); WiLoR-mini **`CC-BY-NC-ND 4.0`** | **`AMASS SMPL-H` (Max Planck NC)** + **`MANO` (Max Planck NC)** + `YOLO26m` (**Ultralytics AGPL-3.0**) + `SAM 3D Body` (Meta SAM License) + `DINOv3` (Meta DINOv3 License) | **No** (`research_noncommercial`) | `--static_camera`, verified low floor drift (`1.33 cm` drift / `1.91 cm` span thrust, `0.13 cm` drift leap slam) | **Built-in Research Default** (A/B baseline) |
| **`gem_soma`** (`NVlabs/GEM-X` + `NVlabs/SOMA-X 0.3.3`) | **Whole-body 77 joints (`somaskel77`: body + hands + face)** | **Apache-2.0** (`ATTRIBUTIONS.md` notes per-file `OpenMDW-1.1` on hand utils, `MIT` on guided-diffusion, `BSD-3` on rotation utils, and **Meta `SAM License`** on SAM3D-derived modules — zero GPL/AGPL/NC) | **`nvidia/GEM-X` & `ViTPose` (`vitpose.pth`) checkpoints (NVIDIA Open Model License)** + **`SOMA-X 0.3.3` (Apache-2.0)** + **`DINOv3` backbone (Meta DINOv3 License)** + **`YOLOX-X HumanArt` ONNX (OpenMMLab Apache-2.0)**; optional `EgoHand-v1` + `RT-DETR-Hand-Detector-v1` (NVIDIA Open Model License) | **Conditional** (`commercial_clean` — commercial use permitted under NVIDIA Open Model, Meta SAM & DINOv3 terms/notices; zero SMPL/MANO/AGPL) | Temporal world-space rollout + **`--camera-mode static`** + built-in `--postprocess` Contact/IK | **Built-in Commercial-Clean Target** (live-verified on both **8 GB local consumer CUDA** at `4.21–4.85 GiB` peak VRAM and Colab L4; see Section 4 & [CLI_PIPELINE.md](CLI_PIPELINE.md)) |
| **Meta `SAM 3D Body + MHR`** (`facebook/sam-3d-body-dinov3`) | Single-frame whole-body 3D (`MHR`) | `MHR` **Apache-2.0**; `SAM 3D Body` **Meta SAM License** | **Meta SAM License** (commercial permitted; non-military/restricted-use clauses) + **`DINOv3` (Meta DINOv3 License)** + `MHR` **Apache-2.0** | **Conditional** (`commercial_clean` w/ Meta SAM & DINOv3 terms) | **Single-frame camera-space only** — no native temporal world trajectory or floor grounding | Reference / future `--plugin` candidate (not primary) |
| **`RTMPose3D` / `MediaPipe`** | 3D keypoints only | **Apache-2.0** | **Apache-2.0** | **Yes** | Position-only / camera-relative; lacks bone rotations and world root grounding on martial-arts side views & jumps | Excluded |

> **Key Compliance Finding**: Replacing `FlowHMR` alone is insufficient for commercial game production because `WiLoR-mini` carries both **`CC-BY-NC-ND 4.0`** and **`MANO` (Max Planck NC)**. `GEM-SOMA` (`somaskel77`) derives canonical world-space hand vectors (`palm_normal_world`, `thumb_axis_world`, `hand_fwd_world`, `finger_curl`) directly from SOMA-77 hand joints via `derive_soma77_hand_observations()` without SMPL-H, MANO, or Ultralytics AGPL; empirical combat A/B benchmarks against `flowhmr_wilor` are reported in Section 4 below.

---

## 2. Skeleton-Agnostic `CanonicalMotion v3` Contract

`scripts/local/motion_contract.py` defines the unified intermediate contract between the Motion Recovery Domain and the Retargeting Domain (`scripts/local/retarget_motion.py`):

- **Coordinate Frame**: Right-handed canonical Y-up world space (`+Y` up, `+Z` forward, `+X` character-left), meters.
- **22 Canonical Humanoid Joints (`CANONICAL_JOINT_NAMES`, strict parent-before-child order matching `BYORig` & FBX)**:
  `hips`, `spine.001`, `spine.002`, `spine.003`, `neck`, `head`, `clavicle.L`, `upper_arm.L`, `forearm.L`, `hand.L`, `clavicle.R`, `upper_arm.R`, `forearm.R`, `hand.R`, `thigh.L`, `shin.L`, `foot.L`, `toe.L`, `thigh.R`, `shin.R`, `foot.R`, `toe.R` (with T-pose `R_sp3.T @ R_clav == I`).
- **Serialized `.npz` Keys (`schema_version = "3.0"`)**:
  - `joint_names` has shape `(J,)`. For `source_skeleton` tags `canonical22`, `smplh` and `somaskel77`, `J = 22` and the order must match `CANONICAL_JOINT_NAMES`. Other plugin skeletons must include all 22 core joints with unique names and can include more joints. Each name identifies the corresponding column in both arrays below.
  - `joint_rot_world` has shape `(T, J, 3, 3)` and contains proper world rotations (`det = +1`) relative to the canonical T-pose.
  - `joint_pos_world` has shape `(T, J, 3)` and contains world joint positions in meters.
  - `root_transl`: `(T, 3)` root world translation in meters
  - `fps` is a finite positive numeric source rate, scalar or shape `(1,)`. Fractional source rates are valid. The writer stores one `float32` and rejects values that become zero or infinity.
  - `backend`, `source_skeleton`, `license_tier`, `native_sidecar_path`: provenance metadata (preserving lossless `*_gem_soma_raw.npz` for future SOMA-native tools such as MotionBricks / Kimodo)
  - Optional hand observations `[L, R]`: `palm_normal_world (T, 2, 3)` (outward palm normal), `thumb_axis_world (T, 2, 3)` (transverse metacarpal axis `unit(index_MCP - pinky_MCP)` orthogonal to `palm_normal_world`), `hand_fwd_world (T, 2, 3)` (`unit(middle_MCP - wrist)`), `hand_conf (T, 2)`, `finger_curl (T, 2, 5)`
  - Optional external video priors: `jump_z_m (T,)`, `weapon_pitch_deg (T,)`
  - Optional per-frame foot-contact probability: `foot_contact_prob (T, 2)` (`[L, R]` in `[0.0, 1.0]`, e.g., mapped via `max(sigmoid(ankle), sigmoid(foot))` from `GEM-X` static-joint confidence logits `static_conf_logits`)
  - Optional static virtual camera metadata (**all-or-none**, OpenCV pinhole convention `+X` right, `+Y` down, `+Z` forward): `cam_K (3, 3)` (zero-skew pinhole intrinsics, `fx, fy > 0`, bottom row `[0, 0, 1]`), `cam_R_w2c (3, 3)` (proper `SO(3)` world-to-camera rotation), `cam_t_w2c (3,)` (world-to-camera translation in meters), `cam_wh (2,)` (`[width, height]` positive integers)
- **Strict `CanonicalMotion v3` & `RigProfile` Contracts**: `load_canonical_motion()` loads `CanonicalMotion v3` with the 22 required joints `.npz` files with `allow_pickle=False` and fails closed on legacy `v2` SMPL-H or pickled files (raw SMPL-22 FK lives solely at the FlowHMR ingestion boundary inside `scripts/local/fuse_body_hands.py`). `RigProfile` enforces the 22-key canonical `ctrl_bones` + 17 canonical `def_bones` keys (plus optional `toe.L` / `toe.R`) + optional bilateral `clavicle_auto_bones` contract (see [RETARGET_AND_IK.md](RETARGET_AND_IK.md)) and fails closed on legacy `smpl_to_ctrl`.

---

## 3. Pluggable CLI & Plugin Registration

List registered backends and their compliance tiers:

```bash
uv run --no-sync python scripts/local/run_extract.py --list-backends
uv run --no-sync python scripts/local/run_extract.py --list-backends --commercial-only
```

Preview commands without running GPU stages (`--dry-run`), enforcing commercial-clean backends with `--commercial-only`:

```bash
uv run --no-sync python scripts/local/run_extract.py \
  --backend gem_soma --commercial-only --dry-run \
  --video showcase/videos/input_thrust_1080p.mp4 --out-dir outputs/gem_soma --tag thrust
```

Register a custom third-party extractor (e.g. Meta MHR or studio-internal tracker) via `--plugin my_extractor.py`:

```python
from __future__ import annotations

import subprocess
import sys

from extraction_backends import (
    BackendCapabilities,
    ExtractionBackendRegistry,
    ExtractionRequest,
    ExtractionResult,
)
from motion_contract import load_canonical_motion


class MyCustomBackend:
    capabilities = BackendCapabilities(
        name="my_custom",
        display_name="My Custom SMPL-Free Extractor",
        license_tier="commercial_clean",
        source_skeleton="custom",
        includes_native_hands=True,
        supports_static_camera=True,
        summary="Custom commercial-clean extractor",
        upstream_license_notes="Apache-2.0",
    )

    def build_commands(self, request: ExtractionRequest) -> list[list[str]]:
        py = request.python_exe or sys.executable
        out_npz = request.out_dir.resolve() / f"{request.tag}_custom_v3.npz"
        return [[py, "my_runner.py", "--video", str(request.video_path), "--out-npz", str(out_npz)]]

    def extract(self, request: ExtractionRequest, *, dry_run: bool = False) -> ExtractionResult:
        out_npz = request.out_dir.resolve() / f"{request.tag}_custom_v3.npz"
        if not dry_run:
            request.out_dir.mkdir(parents=True, exist_ok=True)
            for cmd in self.build_commands(request):
                subprocess.run(cmd, check=True)
            load_canonical_motion(out_npz)
        return ExtractionResult(
            backend=self.capabilities.name,
            license_tier=self.capabilities.license_tier,
            canonical_npz=out_npz,
        )


def register(registry: ExtractionBackendRegistry) -> None:
    registry.register_backend(MyCustomBackend())
```

---

## 4. Empirical A/B Benchmark (`flowhmr_wilor` vs. `gem_soma` on Jet 1080p Clips)

Both Jet 1080p combat showcase videos (`input_thrust_1080p.mp4` and `input_leap_slam_1080p.mp4`) were extracted on **Google Colab NVIDIA L4 (23 GB VRAM)** with `scripts/colab/run_gem_soma_extract.py` (`NVlabs/GEM-X --task body --camera-mode static --postprocess` + `NVlabs/SOMA-X 0.3.3` IEEE FP32 FK). Both backends were then retargeted through the same **Headless Blender 5.2.1 LTS IK Retargeting (`Two-Bone IK` + `Weapon IK`) + Motion Quality Gate** pipeline (`scripts/local/retarget_motion.py`).

> **Reproducibility & Telemetry Scope**:
> - Section 4 Motion Quality Gate scorecards and visual keyframe sheets were rendered on the external showcase character `.blend` matching `configs/examples/rig_profiles/biped_byorig_staff.example.json` (not bundled in the public MIT repo). CI validates end-to-end execution of real `thrust_gem_soma_canonical_v3.npz` on the bundled MIT procedural rig (`scripts/local/generate_test_rig.py` + `tests/test_blender_integration.py`).
> - Lossless `*_gem_soma_raw.npz` SOMA-77 sidecars are emitted locally by `run_gem_soma_extract.py` (referenced in `native_sidecar_path`) but omitted from `showcase/data/` to keep git repository size small.
> - Because `flowhmr_wilor` outputs `24.0 fps` while `gem_soma` outputs `30.0 fps` over identical clip durations (`3.000 s` / `3.833 s`), all cross-FPS velocity and acceleration comparisons below use rate-normalized units (`cm/s` for foot skate, `m/s²` for RMS body acceleration).
> - Measured `gem_soma` Leap Slam runtime on the Issue #32 baseline Colab L4 (23 GB VRAM) capture: **`129.82 s` inference / `136.05 s` total** (`Staff Thrust` FK export `1.33 s`). `peak_vram_gb` telemetry was instrumented after that baseline capture; the historical Issue #36 Slice 5 20-joint Colab L4 re-extraction recorded **`3.9 GB` peak VRAM** and **`119.88 s` inference / `126.23 s` total** (see §5 below), before the bundled `.npz` binaries on disk were superseded by the 22-bone Issue #42 Slice 4 Colab L4 refresh listed below and in §6. Pre-bundled `flowhmr_wilor` NPZs do not include matched-GPU `peak_vram_gb` or wall-clock logs.
> - **8 GB Consumer Local CUDA Verification**: `gem_soma` also runs cleanly end-to-end on an **8 GB laptop GPU** (`RTX 4060 Laptop`) at **`4.21–4.85 GiB` peak VRAM** (`76.8–146.6 s/clip`) alongside Mode B `tela` video generation — see [CLI_PIPELINE.md](CLI_PIPELINE.md#7-verified-empirical-8-gb-local-cuda-benchmarks) for the `#102` / `#109` / `#112` / `#113` / `#142` local 8 GB benchmarks.

Bundled canonical v3 outputs & machine-readable benchmark report:
- [`showcase/data/thrust_gem_soma_canonical_v3.npz`](../showcase/data/thrust_gem_soma_canonical_v3.npz) (`91f @ 30 fps`, refreshed in Issue #42 Slice 4 on Colab L4 as strict 22-bone SOMA-77 v3 at `146.03 s` infer / `3.9 GB` peak VRAM with real `cam_*` & `foot_contact_prob`)
- [`showcase/data/leap_slam_gem_soma_canonical_v3.npz`](../showcase/data/leap_slam_gem_soma_canonical_v3.npz) (`116f @ 30 fps`, refreshed in Issue #42 Slice 4 on Colab L4 as strict 22-bone SOMA-77 v3 at `107.93 s` infer / `114.36 s` total / `3.9 GB` peak VRAM with real `cam_*` & `foot_contact_prob`; §4 table preserves the Issue #32 baseline run at `129.82 s` / `136.05 s`)
- [`showcase/data/extraction_ab_summary.json`](../showcase/data/extraction_ab_summary.json)
- [`configs/examples/thrust_leap_slam_gem_soma.json`](../configs/examples/thrust_leap_slam_gem_soma.json)

### 4.1 `GEM-X` `--postprocess` Ablation (Colab NVIDIA L4)

Running `gem-infer motion-video` with `--postprocess` (GEM-X built-in contact/IK postprocessing) is enabled by default in `scripts/colab/run_gem_soma_extract.py` because it cuts world floor drift (`|median(end) - median(start)|` of lowest ankle Y) sharply before Retargeting:

| Clip | Raw Floor Drift | `--postprocess` Floor Drift | Improvement |
| --- | --- | --- | --- |
| **Staff Thrust (1080p)** | `11.04 cm` | **`1.65 cm`** | **-85.1%** |
| **Leap Slam (1080p)** | `14.95 cm` | **`7.64 cm`** | **-48.9%** |

### 4.2 Staff Thrust (1080p) — Motion Recovery & Retargeting A/B

Both backends run on identical pure-3D settings (`use_video_jump=false`, `use_video_pitch=false`, `plant_both_feet=true`) with only `f_end` (`72` vs `90` for `24 fps` vs `30 fps`) and world `yaw_deg` (`+84.5°` vs `-95.0°`, compensating for GEM-X's `-Z`-facing static-camera world frame vs FlowHMR's `+Z` frame) adjusted:

| Backend | License Tier | T @ FPS | Floor Drift (cm) | Foot Skate P95 (cm/s) | Body Accel RMS (m/s²) | Hand Valid (L / R) | Lock R / L (cm) | Max Wrist R / L (°) | Min Chest (cm) | Min Sole (cm) | Quality Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `flowhmr_wilor` (`smplh`) | `research_noncommercial` | 73 @ 24.0 | **1.33** | 12.55 | **4.61** | 97.3% / 100.0% | 0.0 / 0.33 | **35.5 / 36.0** | **37.6** | 0.2 | FAIL |
| `gem_soma` (`somaskel77`) | **`commercial_clean`** | 91 @ 30.0 | 1.65 | **10.44 (-16.8%)** | 9.22 (+100%) | **100.0% / 100.0%** | **0.0 / 0.26** | 43.7 / 58.3 | 7.2 | 0.2 | FAIL |

> **Motion Quality Gate Biomechanics Failure Breakdown (`linear_thrust` requires `max_wb <= 32.0°`, `min_chest >= 22.0 cm`)**: `flowhmr_wilor` fails narrowly on wrist bend (`35.5° / 36.0°`); `gem_soma` fails on both wrist bend (`43.7° / 58.3°`) and forearm-to-chest clearance (`min_chest_cm = 7.2 cm < 22.0 cm`).

![Staff Thrust Extraction A/B Keyframes](../showcase/charts/ab_keyframes_thrust_gem_vs_flowhmr.png)

### 4.3 Leap Slam (1080p, Pure 3D) — Motion Recovery & Retargeting A/B

To keep the comparison strictly apples-to-apples, both backends were evaluated in **pure-3D mode** (`use_video_jump=false`, `use_video_pitch=false`, `plant_both_feet=false`, disabling the external 2D video jump/pitch priors bundled in the FlowHMR showcase `.npz`; `posture_modifiers` retains `polearm:overhead_torso_align` via `scripts/examples/polearm_combat_plugin.py` for recipe parity, where it is a no-op while `use_video_pitch=false`). Motion Recovery raw ankle-Y lift (`floor_span_cm`) is `14.88 cm` (`flowhmr_wilor`) vs `15.16 cm` (`gem_soma`), yielding Retargeting 60-frame foot Z peaks of **`0.317 m @ f13`** vs **`0.319 m @ f14`** and zero staff slip (**`0.00 / 0.00 cm`**). *(The `Min Sole` values below were measured before `#137` and include only the ankles.)*

| Backend | License Tier | T @ FPS | Floor Drift (cm) | Foot Skate P95 (cm/s) | Body Accel RMS (m/s²) | Hand Valid (L / R) | Infer / Total (s) | Lock R / L (cm) | Max Wrist R / L (°) | Min Chest (cm) | Min Sole (cm) | Quality Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `flowhmr_wilor` (`smplh`) | `research_noncommercial` | 93 @ 24.0 | **0.13** | 37.98 | **5.86** | 58.1% / 65.6% | — | **0.0 / 0.0** | **22.8 / 32.5** | 19.2 | **-1.7** | **PASS** |
| `gem_soma` (`somaskel77`) | **`commercial_clean`** | 116 @ 30.0 | 7.64 | **26.33 (-30.7%)** | 10.46 (+78.5%) | **100.0% / 100.0%** | 129.82 / 136.05 | **0.0 / 0.0** | 85.3 / **30.5** | **24.2** | -3.8 | FAIL |

![Leap Slam Pure 3D Extraction A/B Keyframes](../showcase/charts/ab_keyframes_leap_slam_gem_vs_flowhmr.png)

### 4.4 Honest Engineering Trade-offs & Backend Selection Guidance

- **Where `gem_soma` wins**:
  - **Commercial licensing**: zero SMPL-H, zero MANO, zero Ultralytics AGPL-3.0 (declared tier `commercial_clean` under NVIDIA Open Model + Apache-2.0 + Meta SAM/DINOv3 terms; `--commercial-only` filters by each backend's declared `license_tier`, including plugins).
  - **Lower ankle-speed skate proxy (FPS-normalized, tested clips)**: on the historical 20-joint capture, cuts the P95 slower-ankle horizontal speed proxy (computed per frame interval without contact classification) by **16.8%** on Staff Thrust (`12.55 -> 10.44 cm/s`) and **30.7%** on Leap Slam (`37.98 -> 26.33 cm/s`).
  - **Continuous hand geometry availability (tested clips, Motion Recovery extraction)**: single-pass SOMA-77 whole-body tracking produces **100% / 100%** finite non-degenerate hand-geometry frames (binary geometry check in `motion_contract.py`) on the tested airborne swings, whereas 2D crop-based WiLoR reports **58.1% / 65.6%** detection-confidence-valid frames (`hand_conf > 0.5`). Downstream Retargeting weapon grip lock on the historical BYORig64 captures held `0.00 cm` on Leap Slam and `0.00–0.26 cm` on historical GEM Thrust.
  - **Native SOMA-77 sidecar**: preserves lossless `*_gem_soma_raw.npz` for downstream SOMA-native tooling (e.g., NVIDIA Kimodo / MotionBricks).
- **Where `flowhmr_wilor` still leads**:
  - **Airborne landing drift**: FlowHMR holds `0.13 cm` floor drift across the jump-and-land cycle vs `7.64 cm` for GEM-SOMA (`--postprocess`), keeping ankle `min_sole_cm` within Motion Quality Gate's `-2.0 cm` bound (`-1.7 cm` vs `-3.8 cm`, measured before `#137`, ankles only).
  - **Temporal smoothness (FPS-normalized)**: FlowHMR+WiLoR shows roughly half the RMS body acceleration (`4.61 / 5.86 m/s²` vs `9.22 / 10.46 m/s²` on the historical 20-joint capture; `4.45 / 5.73 m/s²` vs `9.01 / 10.14 m/s²` on the current bundled 22-joint fixtures in `showcase/data/extraction_ab_summary.json`).
  - **Untuned Motion Quality Gate biomechanics**: On the historical BYORig64 Staff Thrust run, `flowhmr_wilor` preserves `37.6 cm` chest clearance vs `7.2 cm` clipping on `gem_soma` (and tighter wrist bend `35.5°/36.0°` vs `43.7°/58.3°`); on pure-3D Leap Slam, `flowhmr_wilor` passes Motion Quality Gate out of the box (`22.8°/32.5°` wrist vs `85.3°/30.5°` on `gem_soma`).
- **Default Policy & Reproduction Scope**: BYOMocap keeps **`flowhmr_wilor`** as the default for non-commercial research/prototyping and ships **`gem_soma`** (`--backend gem_soma --commercial-only`) as the verified, pluggable commercial-clean backend. The tables in §4.2–§4.3 record the historical Colab L4 20-joint capture + external BYORig64 Motion Quality Gate scorecards; `compare_extractions.py` below reproduces the **Motion Recovery extraction metrics** (Floor Drift, Foot Skate P95 proxy, Body Accel RMS, Hand Valid %) directly from the current bundled 22-joint fixtures in `showcase/data/` (matching `showcase/data/extraction_ab_summary.json`). To include `Quality Gate` columns, attach scorecard JSONs via `--entry "label=clip.npz,scorecard=sc.json"` (reproducing the historical `Quality Gate` columns requires the corresponding historical BYORig64 scorecards):

```bash
uv run --no-sync python scripts/local/compare_extractions.py \
  --clip-name "Staff Thrust (1080p)" \
  --entry "flowhmr_wilor=showcase/data/thrust_flowhmr_wilor_fullbody.npz" \
  --entry "gem_soma=showcase/data/thrust_gem_soma_canonical_v3.npz"
```

---

## 5. Issue #36 Live 2×2 E2E Optimization Benchmark & Promoted Defaults

For the Issue #36 Slice 5 benchmark, both `showcase/data/*_gem_soma_canonical_v3.npz` clips were re-extracted on a live Colab NVIDIA L4 GPU (`dev@6065d06`, 20-joint v3 capture—later superseded on disk by the 22-bone Issue #42 Slice 4 refresh in §6; peak VRAM `3.9 GB`, Leap Slam `119.88 s` inference / `126.23 s` total), populating **real `cam_K` / `cam_R_w2c` / `cam_t_w2c` / `cam_wh`** (`K_fullimg` `fx = fy = 2202.91`, Kabsch `joints_global -> joints_incam`, `det(R) = 1.0`, `100.0%` in-bounds projection) and **real `foot_contact_prob`** (`static_conf_logits`).

- **Real `foot_contact_prob` Airborne/Contact Separation**: On `0.5×` slow-motion `Leap Slam` (`T = 116`), raw velocity-static `GEM-X` `static_conf_logits` scores `fc_mean = (0.65, 0.80)` with `78/116` frames at both-feet `w >= 0.99` (including the slow-mo mid-air apex `f24..f65` where `dz/dt ≈ 0` despite soles hovering `+22.0 / +22.6 cm`) and only `3/116` takeoff frames (`f13..f15`) at `w <= 0.01`. On `Staff Thrust` (`T = 91`), `fc_mean = (0.63, 0.88)` with `57/91` both-grounded and `0/91` both-airborne. Pairing `foot_contact_prob` with the Retargeting Domain's unilateral floor-proximity gate (`motion_contract.gate_foot_contact_by_height`, attenuating airborne soles over `[0.05 m, 0.11 m]` while smoothly ramping penetrating soles below `floor_z` back to `1.0` over `0.015 m`) keeps near-floor stance/crouch and fast slide push-offs free of ankle floor penetration (`min_sole_cm`: `-4.9 cm → +0.2 cm`, measured before `#137` using ankles only) while leaving the mid-air apex 100% unpinned (`+22.0 cm` median apex sole, `+22.5 cm` peak min-sole—identical to the ungrounded baseline).

### 5.1 Retargeting — Speed-Adaptive Zero-Phase Denoise (`denoise_mode="adaptive"`, Shared Raw 40th-Percentile Low-Speed Mask)

> **Baseline `Fixed` Sigma**: Matches the pre-promotion showcase example recipes (`smooth_sigma = 0.9` on Staff Thrust, `smooth_sigma = 0.8` on Leap Slam) rather than the internal fallback `1.2`.

| Action & Backend | T @ FPS | Low-Speed Hips Jitter RMS (m/s²) (Raw → Fixed → **Adaptive**) | Peak Right-Wrist Velocity Retention (Fixed → **Adaptive**) |
| --- | --- | --- | --- |
| **Staff Thrust** (`flowhmr_wilor`) | 73 @ 24 fps | `0.55` → `0.50 (-9.4%)` → **`0.42 (-23.4%)`** | `90.7%` → **`97.8% (+7.1 pp)`** |
| **Staff Thrust** (`gem_soma`) | 91 @ 30 fps | `1.76` → `0.73 (-58.3%)` → **`0.52 (-70.6%)`** | `82.9%` → **`90.4% (+7.5 pp)`** |
| **Leap Slam** (`flowhmr_wilor`) | 93 @ 24 fps | `0.59` → `0.37 (-37.6%)` → **`0.27 (-54.7%)`** | `84.6%` → **`98.3% (+13.7 pp)`** |
| **Leap Slam** (`gem_soma`) | 116 @ 30 fps | `0.90` → `0.52 (-41.5%)` → **`0.27 (-69.4%)`** | `85.9%` → **`95.3% (+9.3 pp)`** |

### 5.2 Retargeting — Headless Blender 5.2.1 LTS Motion Quality Gate A/B (Bundled 54-Bone Procedural Test Rig)

> **Rig Scope**: All Motion Quality Gate numbers below were measured on the bundled MIT 54-bone procedural rig (`scripts/local/generate_test_rig.py` + `configs/examples/rig_profiles/testrig54_staff.example.json`) using exact example recipes (`configs/examples/thrust_leap_slam*.json`). External calibrated production rigs (e.g., 64-bone BYORig) differ in arm proportions and wrist-bend margins. These `min_sole` values were measured before `#137` and include only the ankles.

| Action & Backend | Variant | Max Elev / Tip Fwd | `wb R/L` (°) | `tw R/L` (°) | `min_sole` (cm) | Lock `R/L` (cm) | Quality Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Thrust** (`flowhmr_wilor`) | Baseline (`fixed`, `sigma=0.9`) | `1.5°` / `2.24 m` | `20.4 / 30.6` | `75.8 / 77.9` | `+0.2` | `0.00 / 0.00` | **PASS** |
| **Thrust** (`flowhmr_wilor`) | **+ Slice 1 (`adaptive`)** | `1.5°` / `2.24 m` | `20.7 / 30.4` | **`74.8 / 77.2`** | `+0.2` | `0.00 / 0.00` | **PASS** |
| **Thrust** (`gem_soma`) | Baseline (`fixed`, `plant_both_feet`) | `1.5°` / `2.25 m` | `29.1 / 20.5` | `89.0 / 89.8` | `+0.2` | `0.00 / 0.00` | **PASS** |
| **Thrust** (`gem_soma`) | **+ Slice 1 (`adaptive`, `plant_both_feet`)** | `1.5°` / `2.25 m` | `29.6 / 20.6` | **`88.8 / 89.5`** | `+0.2` | `0.00 / 0.00` | **PASS** |
| **Thrust** (`gem_soma`) | Slice 1 + Slice 4 (`use_foot_contact_grounding`) | `1.5°` / `2.25 m` | `31.0 / 15.3` | `81.9 / 85.5` | `+0.2` *(+3.1 cm slide lift)* | `0.00 / 0.00` | **PASS** |
| **Leap Slam** (`gem_soma`, pure 3D) | Baseline (`fixed`, no contact grounding) | `39.5°` / `1.81 m` | `22.3 / 19.4` | `43.7 / 151.9` | **`-4.9`** | `0.00 / 0.00` | FAIL |
| **Leap Slam** (`gem_soma`, pure 3D) | **+ Slice 1 & 4 (`adaptive` + `foot_contact_prob`)** | `39.6°` / `1.81 m` | `22.2 / 18.7` | `44.8 / 151.8` | **`+0.2`** *(apex `+22.0 cm`)* | `0.00 / 0.00` | **PASS** |
| **Leap Slam** (`gem_soma`, +2D prior) | Slice 1 & 2 (`extract_weapon_prior`, `-12°`) | **`87.2°`** / `1.89 m` | `41.3 / 66.2` | `88.9 / 126.3` | `-4.8` | `0.00 / 0.00` | FAIL *(biomechanics: rig + sole)* |
| **Leap Slam** (`gem_soma`, +2D prior) | **Slice 1, 2 & 4** | **`87.2°`** / `1.89 m` | `42.6 / 71.0` | `89.0 / 127.6` | **`+0.2`** *(apex `+22.0 cm`)* | `0.00 / 0.00` | FAIL *(biomechanics: test-rig wrist)* |
| **Leap Slam** (`flowhmr_wilor`, `use_video_jump=true, plant_both_feet=true`) | Baseline (`fixed`, `use_video_pitch=false`) | `65.3°` / `1.83 m` | `1.6 / 42.1` | `49.7 / 84.3` | `+0.2` | `0.00 / 0.00` | FAIL *(biomechanics: test-rig wrist)* |
| **Leap Slam** (`flowhmr_wilor`, `use_video_jump=true, plant_both_feet=true`) | **+ Slice 1 & 2 (`adaptive` + 2D prior)** | **`87.3°`** / `1.87 m` | `60.8 / 98.9` | `87.4 / 122.0` | `+0.2` | `0.00 / 0.00` | FAIL *(biomechanics: test-rig wrist)* |

### 5.3 Evidence-Driven Promotion Decisions

1. **Speed-Adaptive Zero-Phase Denoise (`denoise_mode: "adaptive"`) → Promoted as Default**: Pareto-dominates fixed Gaussian smoothing 4/4 across both 24 fps `flowhmr_wilor` and 30 fps `gem_soma` with zero Motion Quality Gate regression. Promoted directly to `DEFAULT_DENOISE_MODE = "adaptive"` in `motion_filters.py` and across [`configs/examples/thrust_leap_slam.json`](../configs/examples/thrust_leap_slam.json) and [`configs/examples/thrust_leap_slam_gem_soma.json`](../configs/examples/thrust_leap_slam_gem_soma.json) (`"fixed"` remains available when explicitly requested; mismatched `smooth_sigma` under `"adaptive"` or `denoise_tau_*` under `"fixed"` fail closed).
2. **Native Foot-Contact-Guided Grounding (`use_foot_contact_grounding: true`) → Promoted for Airborne `gem_soma` Example Recipe Only**: On airborne `Leap Slam`, real `GEM-X` `foot_contact_prob` combined with the Retargeting Domain's C1 floor-proximity gate (`[0.05 m, 0.11 m]`) lifts ankle `min_sole_cm` from `-4.9 cm` to **`+0.2 cm`** (measured before `#137`, ankles only; on the 20-joint `#36` capture this passed `overall_pass`, while after `#137` ungrounded takeoff toe pitch surfaces as `-8.5 cm`) while preserving **`+22.0 cm`** mid-air apex median sole height (`+22.5 cm` peak min-sole). Conversely, on fully grounded lunging `Staff Thrust`, fast foot-sliding frames dip `GEM-X`'s velocity-static score (`fc_L`), allowing up to `+3.1 cm` slide-frame lift—so grounded strikes retain `plant_both_feet: true` (`+0.2 cm` locked stance, PASS).
3. **2D Weapon-Axis Prior (`extract_weapon_prior.py`) → Retained as Explicit Opt-In for Overhead Cleaves**: Restores `gem_soma` `Leap Slam` elevation from `39.5°` to `87.2°` (matching `flowhmr_wilor`'s `87.3°`) and cuts left forearm twist by `25°`, while remaining opt-in (`use_video_pitch: true`) because `polearm:linear_thrust` does not use it and overhead reach trades off against wrist bend on stiff procedural rigs.
4. **Matched-Camera `SourceCam` Overlay QA → Supported Out-of-the-Box on Bundled `gem_soma` NPZs (when `--source-video` is supplied)**: Live Colab L4 `cam_*` metadata is now baked into `showcase/data/*_gem_soma_canonical_v3.npz` and visually verified via native Blender VSE `side_by_side` and `overlay` sheets against both `1080p` Jet videos.
5. **Declarative Weapon-Anchor Policy (`ActionRecipe["anchor_mode"]`) → Exposed as Optional Per-Recipe Override**: Dual-rig A/B testing on `polearm:linear_thrust` (using Slice 5 `adaptive`-denoised recipes) showed that anchoring at `"wrist_midpoint"` (instead of `polearm:linear_thrust`'s default `"wrist_r"`) resolves `gem_soma` chest clipping on the external 64-bone production `BYORig` (`adaptive` baseline `min_chest_cm`: `7.1 → 23.4 cm`, left wrist `58.2° → 25.2°`, right wrist `45.2° → 37.6°`; distinct from §4.2's `fixed`-sigma `7.2 cm / 58.3°` capture and §5.2's 54-bone procedural rig) while also improving `flowhmr_wilor` right wrist (`37.2° → 34.2°`) and forearm twist (`149.0/171.9° → 129.7/160.8°`), whereas on the narrower 54-bone procedural test rig `"wrist_r"` remains superior (`20.7/30.4°` & `29.6/20.6°` PASS vs rear-reach wrist bend under `"wrist_midpoint"`). Exposing `"anchor_mode"` declaratively in `ActionRecipe` (for `weapon-2hand` on both `motion` and `fbx` solvers, with `plane_z` honored consistently on `"wrist_midpoint"`) keeps the anchor choice data-driven per rig/clip with zero backend branching and zero hardcoded global default regressions.

---

## 6. Issue #42 — 22-Bone Topology, `TestRig54 ⊆ BYORig64` Superset Parity & `clavicle_mode` 2×2 E2E Benchmark

To eliminate the historical 20-bone clavicle truncation and align the bundled MIT procedural rig (`TestRig54`) as a strict contract-compatible subset of production `BYORig64` (`TestRig54 ⊆ BYORig64`), [Issue #42](https://github.com/aigengame/BYOMocap/issues/42) upgraded the pipeline across four architectural boundaries:

1. **Lossless 22-Bone `CanonicalMotion v3`**: Both `flowhmr_wilor` (emitted as native 22-joint `v3` by `fuse_body_hands.py` via exact SMPL-22 FK) and `gem_soma` (SOMA-77, refreshed on live Colab NVIDIA L4 in Slice 4: Thrust `146.03 s` infer / `3.9 GB` peak VRAM, Leap Slam `107.93 s` infer / `114.36 s` total / `3.9 GB` peak VRAM) emit identical 22-joint topologies (`+clavicle.L`, `+clavicle.R`, T-pose `R_sp3.T @ R_clav == I`). `validate_canonical_motion()` fails closed on legacy 20-joint clips.
2. **Fail-Closed 22-Key `RigProfile` Alignment**: Target rig profiles enforce the 22-key canonical `ctrl_bones` + 17 canonical `def_bones` keys (plus optional `toe.L` / `toe.R`) + optional bilateral `clavicle_auto_bones` contract (failing closed on legacy `smpl_to_ctrl`).
3. **`TestRig54 ⊆ BYORig64` Superset Alignment**: `scripts/local/generate_test_rig.py` aligns all 54 `DEF-*` bone names and parent edges (`DEF-weapon_root -> DEF-spine.001`), adds `LOCAL` `LIMIT_LOCATION` weapon-rail constraints on `MCH-grip.L/R`, aligns limb `align_roll` local `+Z` axes to `BYORig64`, and enforces Pure-LBS `use_deform_preserve_volume = False` (subsequently upgraded in [Issue #63](https://github.com/aigengame/BYOMocap/issues/63) from T-pose to 45° A-pose with ~8.5° posterior elbow micro-bend matching `BYORig64`, guarded by `test_headless_blender_testrig54_byorig64_superset_contract`).
4. **Declarative `ActionRecipe["clavicle_mode"]` (`rig_auto` | `ik_elevate` | `source_2dof`)**: Replaces legacy `posture_modifiers: ["clavicle_shrug"]` and FBX `--retarget-clavicles` across both solvers and all 4 `arm_mode`s, with twist-free (`0°` axial twist) clamped 2-DOF swing (`compute_clamped_clavicle_2dof_swing_np`) and automatic `RigProfile["clavicle_auto_bones"]` muting + post-IK counter-compensation.

### 6.1 22-Bone `clavicle_mode` E2E Benchmark (Headless Blender 5.2.1 LTS, Aligned `TestRig54` & `BYORig64`)

> **Notes**: All runs use the bundled `configs/examples/thrust_leap_slam*.json` recipes (`denoise_mode: "adaptive"`, Headless Blender 5.2.1 LTS)—consuming native 22-bone `v3` `.npz` files on disk for both `gem_soma` and `flowhmr_wilor` (the latter upgraded deterministically via SMPL-22 FK in Issue #49 Slice 2)—varying only `clavicle_mode` (and optional `anchor_mode: "wrist_midpoint"` on `BYORig64` Thrust). Aligned `TestRig54` reflects `BYORig64`'s palm-down hand roll and chest-clearance geometry directly (compare `gem_soma` Thrust `min_chest_cm`: `11.3 cm` on aligned `TestRig54` vs `7.1 cm` on `BYORig64`). *(Historical provenance: the `TestRig54` rows below were captured during Issue #42 on T-pose `TestRig54`; Issue #63 subsequently upgraded `TestRig54` to 45° A-pose so CI E2E tests exercise non-identity T-pose → A-pose calibration matching `BYORig64`. These `sole` values were measured before `#137` and include only the ankles.)*

| Rig & Clip | Backend | `clavicle_mode` | Elev (°) | `wb R/L` (°) | `chest` (cm) | `sole` (cm) | Lock `R/L` (cm) | Quality Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`TestRig54` · Thrust** | `flowhmr_wilor` | `rig_auto` / `ik_elevate` | `1.5` | `27.2 / 43.2` | `33.9` | `+0.2` | `0.00 / 0.00` | FAIL |
| **`TestRig54` · Thrust** | `flowhmr_wilor` | **`source_2dof`** | `1.5` | **`22.1 / 26.5`** | **`34.3`** | `+0.2` | **`0.00 / 0.00`** | **PASS** |
| **`TestRig54` · Thrust** | `gem_soma` | `rig_auto` / `ik_elevate` | `1.5` | `29.4 / 92.2` | `11.3` | `+0.2` | `0.00 / 0.00` | FAIL |
| **`TestRig54` · Thrust** | `gem_soma` | `source_2dof` | `1.5` | **`26.2`** / `91.7` | `11.0` | `+0.2` | `0.00 / 0.00` | FAIL |
| **`TestRig54` · Leap Slam** | `flowhmr_wilor` | `rig_auto` / `ik_elevate` | `85.6` | `69.3 / 102.0` | `15.4` | `+0.2` | `0.00 / 0.57` | FAIL |
| **`TestRig54` · Leap Slam** | `flowhmr_wilor` | `source_2dof` | `85.6` | `73.6 / 106.1` | `16.7` | `+0.2` | **`0.00 / 0.19`** | FAIL |
| **`TestRig54` · Leap Slam (pure 3D)** | `gem_soma` | `rig_auto` | `41.5` | `19.7 / 43.2` | `29.3` | `+0.2` | `0.00 / 0.00` | FAIL |
| **`TestRig54` · Leap Slam (pure 3D)** | `gem_soma` | `ik_elevate` | `41.5` | `19.7 / 38.2` | `29.3` | `+0.2` | `0.00 / 0.00` | FAIL |
| **`TestRig54` · Leap Slam (pure 3D)** | `gem_soma` | **`source_2dof`** | `41.5` | `21.7 /` **`36.5`** | `29.2` | `+0.2` | `0.00 / 0.00` | FAIL |
| **`BYORig64` · Thrust** | `flowhmr_wilor` | `rig_auto` | `1.5` | `37.2 / 36.4` | `37.2` | `+0.2` | `0.00 / 0.33` | FAIL |
| **`BYORig64` · Thrust** | `flowhmr_wilor` | `ik_elevate` | `1.5` | `38.7 / 54.0` | `24.6` | `+0.2` | `0.00 / 0.00` | FAIL |
| **`BYORig64` · Thrust** | `flowhmr_wilor` | **`source_2dof`** | `1.5` | **`31.9`** / `40.9` | `28.7` | `+0.2` | **`0.00 / 0.00`** | FAIL |
| **`BYORig64` · Thrust** | `gem_soma` | `rig_auto` | `1.5` | `45.2 / 58.2` | `7.1` | `+0.2` | `0.00 / 0.08` | FAIL |
| **`BYORig64` · Thrust** | `gem_soma` | `ik_elevate` | `1.5` | `46.2 / 59.7` | `6.7` | `+0.2` | `0.00 / 0.00` | FAIL |
| **`BYORig64` · Thrust** | `gem_soma` | `source_2dof` | `1.5` | `47.8 / 59.3` | `6.7` | `+0.2` | `0.00 / 0.00` | FAIL |
| **`BYORig64` · Thrust (`wrist_midpoint`)** | `gem_soma` | **`rig_auto`** | `1.5` | **`37.6 / 25.2`** | **`23.4`** | `+0.2` | `0.00 / 0.47` | FAIL |
| **`BYORig64` · Thrust (`wrist_midpoint`)** | `gem_soma` | `source_2dof` | `1.5` | `37.5 / 88.8` | `7.8` | `+0.2` | **`0.00 / 0.00`** | FAIL |
| **`BYORig64` · Leap Slam** | `flowhmr_wilor` | `rig_auto` | `85.6` | `73.8 / 97.7` | `13.1` | `+0.2` | `0.00 / 12.90` | FAIL |
| **`BYORig64` · Leap Slam** | `flowhmr_wilor` | **`ik_elevate`** | `85.6` | **`56.9`** / `116.0` | `11.6` | `+0.2` | **`0.00 / 1.06`** | FAIL |
| **`BYORig64` · Leap Slam** | `flowhmr_wilor` | `source_2dof` | `85.6` | `60.3 / 134.4` | `9.7` | `+0.2` | `0.00 / 3.22` | FAIL |
| **`BYORig64` · Leap Slam (pure 3D)** | `gem_soma` | `rig_auto` | `32.6` | `76.3 / 20.9` | `22.9` | `+0.2` | `0.00 / 0.36` | FAIL |
| **`BYORig64` · Leap Slam (pure 3D)** | `gem_soma` | `ik_elevate` | `32.6` | `85.4 / 30.6` | `24.1` | `+0.2` | **`0.00 / 0.00`** | FAIL |
| **`BYORig64` · Leap Slam (pure 3D)** | `gem_soma` | **`source_2dof`** | `32.6` | `81.9 /` **`8.8`** | `22.7` | `+0.2` | **`0.00 / 0.00`** | FAIL |

- **Empirical Takeaway**: Keeping the data layer uniformly **22-bone** while exposing **`ActionRecipe["clavicle_mode"]`** declaratively gives each rig/action its optimal control law with zero backend branching: `"rig_auto"` stays the safest default on rigs with `MCH-clavicle_auto` (`BYORig64` `gem_soma` `wrist_midpoint` Thrust: `23.4 cm` chest, `25.2°` left wrist), `"ik_elevate"` wins on extreme overhead arcs (`BYORig64` `flowhmr_wilor` Leap Slam: muting `MCH-clavicle_auto` plus pre-`polearm:overhead_torso_align` (`pre_weapon_solve`) target elevation cuts grip slip from `12.90 cm` to **`1.06 cm` weapon-lock PASS**), and twist-free `"source_2dof"` delivers large wrist-bend and grip-lock gains where shoulder protraction helps (`TestRig54` `flowhmr_wilor` Thrust flips FAIL → **PASS** `22.1/26.5°`; `BYORig64` `flowhmr_wilor` Thrust cuts right wrist `37.2° → 31.9°` and slip `0.33 → 0.00 cm`; `BYORig64` pure-3D `gem_soma` Leap Slam cuts left wrist `20.9° → 8.8°` at `0.00/0.00 cm` lock).
