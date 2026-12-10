# Pluggable 3D Extraction Backends & Commercial Licensing Audit

This document records the live upstream license & capability audit for **BYOMocap Domain 2** (3D motion recovery from monocular video) and specifies the skeleton-agnostic **`CanonicalMotion v3`** contract and pluggable **`ExtractionBackendRegistry`** introduced for [Issue #32](https://github.com/aigengame/BYOMocap/issues/32).

---

## 1. Upstream License & Capability Matrix (Live Repository Audit)

BYOMocap itself ships **MIT-licensed code only** with zero bundled weights or body models. Commercial eligibility of a full **Source A** (AI video → 3D) run is determined by the full upstream Domain 2 dependency chain (source code + pretrained weights + parametric body model + detectors + backbone/hand estimator):

| Backend / Candidate | Scope | Source Code License | Weights / Body Model / Backbone / Detector Licenses | Commercial Clean? | Static Camera & World Trajectory | Status in BYOMocap |
| --- | --- | --- | --- | --- | --- | --- |
| **`flowhmr_wilor`** (`flowhmr/flowhmr` + `warmshao/WiLoR-mini`) | Body (`SMPL-H`) + Hands (`MANO`) | FlowHMR academic license (permissive output clause); WiLoR-mini **`CC-BY-NC-ND 4.0`** | **`AMASS SMPL-H` (Max Planck NC)** + **`MANO` (Max Planck NC)** + `YOLO26m` (**Ultralytics AGPL-3.0**) + `SAM 3D Body` (Meta SAM License) + `DINOv3` (Meta DINOv3 License) | **No** (`research_noncommercial`) | `--static_camera`, verified low floor drift (`1.91 cm` thrust, `0.13 cm` leap slam) | **Built-in Research Default** (A/B baseline) |
| **`gem_soma`** (`NVlabs/GEM-X` + `NVlabs/SOMA-X 0.3.3`) | **Whole-body 77 joints (`somaskel77`: body + hands + face)** | **Apache-2.0** (`ATTRIBUTIONS.md` notes per-file `OpenMDW-1.1` on hand utils, `MIT` on guided-diffusion, `BSD-3` on rotation utils, and **Meta `SAM License`** on SAM3D-derived modules — zero GPL/AGPL/NC) | **`nvidia/GEM-X` & `ViTPose` (`vitpose.pth`) checkpoints (NVIDIA Open Model License)** + **`SOMA-X 0.3.3` (Apache-2.0)** + **`DINOv3` backbone (Meta DINOv3 License)** + **`YOLOX-X HumanArt` ONNX (OpenMMLab Apache-2.0)**; optional `EgoHand-v1` + `RT-DETR-Hand-Detector-v1` (NVIDIA Open Model License) | **Conditional** (`commercial_clean` — commercial use permitted under NVIDIA Open Model, Meta SAM & DINOv3 terms/notices; zero SMPL/MANO/AGPL) | Temporal world-space rollout + **`--camera-mode static`** + built-in `--postprocess` Contact/IK | **Built-in Commercial-Clean Target** (Colab L4 GPU runner + live A/B verified; see Section 4) |
| **Meta `SAM 3D Body + MHR`** (`facebook/sam-3d-body-dinov3`) | Single-frame whole-body 3D (`MHR`) | `MHR` **Apache-2.0**; `SAM 3D Body` **Meta SAM License** | **Meta SAM License** (commercial permitted; non-military/restricted-use clauses) + **`DINOv3` (Meta DINOv3 License)** + `MHR` **Apache-2.0** | **Conditional** (`commercial_clean` w/ Meta SAM & DINOv3 terms) | **Single-frame camera-space only** — no native temporal world trajectory or floor grounding | Reference / future `--plugin` candidate (not primary) |
| **`RTMPose3D` / `MediaPipe`** | 3D keypoints only | **Apache-2.0** | **Apache-2.0** | **Yes** | Position-only / camera-relative; lacks bone rotations and world root grounding on martial-arts side views & jumps | Excluded |

> **Key Compliance Finding**: Replacing `FlowHMR` alone is insufficient for commercial game production because `WiLoR-mini` carries both **`CC-BY-NC-ND 4.0`** and **`MANO` (Max Planck NC)**. `GEM-SOMA` (`somaskel77`) derives canonical world-space hand vectors (`palm_normal_world`, `thumb_axis_world`, `hand_fwd_world`, `finger_curl`) directly from SOMA-77 hand joints via `derive_soma77_hand_observations()` without SMPL-H, MANO, or Ultralytics AGPL; empirical combat A/B benchmarks against `flowhmr_wilor` are reported in Section 4 below.

---

## 2. Skeleton-Agnostic `CanonicalMotion v3` Contract

`scripts/local/motion_contract.py` defines the unified intermediate contract between Domain 2 and Domain 3 (`scripts/local/retarget_coupled_ik.py`):

- **Coordinate Frame**: Right-handed canonical Y-up world space (`+Y` up, `+Z` forward, `+X` character-left), meters.
- **20 Canonical Humanoid Joints (`CANONICAL_JOINT_NAMES`)**:
  `hips`, `spine.001`, `spine.002`, `spine.003`, `neck`, `head`, `thigh.L`, `shin.L`, `foot.L`, `toe.L`, `thigh.R`, `shin.R`, `foot.R`, `toe.R`, `upper_arm.L`, `forearm.L`, `hand.L`, `upper_arm.R`, `forearm.R`, `hand.R`.
- **Serialized `.npz` Keys (`schema_version = "3.0"`)**:
  - `joint_names`: `(20,)` canonical joint names
  - `joint_rot_world`: `(T, 20, 3, 3)` proper world rotation matrices (`det = +1`) relative to canonical T-pose
  - `joint_pos_world`: `(T, 20, 3)` world joint positions in meters
  - `root_transl`: `(T, 3)` root world translation in meters
  - `fps`: `(1,)` clip frame rate
  - `backend`, `source_skeleton`, `license_tier`, `native_sidecar_path`: provenance metadata (preserving lossless `*_gem_soma_raw.npz` for future SOMA-native tools such as MotionBricks / Kimodo)
  - Optional hand observations `[L, R]`: `palm_normal_world (T, 2, 3)` (outward palm normal), `thumb_axis_world (T, 2, 3)` (transverse metacarpal axis `unit(index_MCP - pinky_MCP)` orthogonal to `palm_normal_world`), `hand_fwd_world (T, 2, 3)` (`unit(middle_MCP - wrist)`), `hand_conf (T, 2)`, `finger_curl (T, 2, 5)`
  - Optional external video priors: `jump_z_m (T,)`, `weapon_pitch_deg (T,)`
- **Backward Compatibility**: `load_canonical_motion()` seamlessly loads both `v3` canonical `.npz` files and legacy `v2` SMPL-H `.npz` files (`global_orient`, `body_pose`, `transl`/`trans`, `joints_3d`), lifting `v2` clips in-memory via exact SMPL-22 FK. `RigProfile` resolves the established `ctrl_bones` mapping first (see [RETARGET_AND_IK.md](RETARGET_AND_IK.md)) and retains legacy `smpl_to_ctrl` as a backward-compatible fallback.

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

Both Jet 1080p combat showcase videos (`input_thrust_1080p.mp4` and `input_leap_slam_1080p.mp4`) were extracted end-to-end with `scripts/colab/run_gem_soma_extract.py` on **Google Colab NVIDIA L4 (23 GB VRAM)** using `NVlabs/GEM-X` (`--task body --camera-mode static --postprocess`) + `NVlabs/SOMA-X 0.3.3` (IEEE FP32 forward kinematics), then retargeted through the exact same **Headless Blender 5.2.1 LTS Coupled Weapon-Hand IK + Gate-4 QA** pipeline (`scripts/local/retarget_coupled_ik.py` + `configs/rig_profiles/biped_byorig_staff.json`).

Bundled canonical v3 outputs & machine-readable benchmark report:
- [`showcase/data/thrust_gem_soma_canonical_v3.npz`](../showcase/data/thrust_gem_soma_canonical_v3.npz) (`91f @ 30 fps`)
- [`showcase/data/leap_slam_gem_soma_canonical_v3.npz`](../showcase/data/leap_slam_gem_soma_canonical_v3.npz) (`116f @ 30 fps`, L4 inference `129.8s`, total `136.1s`)
- [`showcase/data/extraction_ab_summary.json`](../showcase/data/extraction_ab_summary.json)
- [`configs/examples/thrust_leap_slam_gem_soma.json`](../configs/examples/thrust_leap_slam_gem_soma.json)

### 4.1 `GEM-X` `--postprocess` Ablation (Colab NVIDIA L4)

Running `gem-infer motion-video` with `--postprocess` (GEM-X built-in contact/IK postprocessing) is enabled by default in `scripts/colab/run_gem_soma_extract.py` because it cuts world floor drift sharply before Domain 3 retargeting:

| Clip | Raw Floor Drift | `--postprocess` Floor Drift | Improvement |
| --- | --- | --- | --- |
| **Staff Thrust (1080p)** | `11.04 cm` | **`1.65 cm`** | **-85.1%** |
| **Leap Slam (1080p)** | `14.95 cm` | **`7.64 cm`** | **-48.9%** |

### 4.2 Staff Thrust (1080p) — Domain 2 & Domain 3 A/B

Both backends run on identical pure-3D outputs (`use_video_jump=false`, `use_video_pitch=false`, `plant_both_feet=true`) with only `f_end` (`72` vs `90` for `24 fps` vs `30 fps`) and world `yaw_deg` (`+84.5°` vs `-95.0°`, matching GEM-SOMA's ~180° Y-world frame offset) adjusted:

| Backend | License Tier | T @ FPS | Floor Drift (cm) | Foot Skate P95 (cm/f) | Body Jitter (mm) | Hand Valid (L / R) | Lock R / L (cm) | Max Wrist R / L (°) | Min Sole (cm) | Gate-4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `flowhmr_wilor` (`smplh`) | `research_noncommercial` | 73 @ 24.0 | **1.33** | 0.523 | **8.00** | 97.3% / 100.0% | 0.0 / 0.33 | **35.5 / 36.0** | 0.2 | FAIL |
| `gem_soma` (`somaskel77`) | **`commercial_clean`** | 91 @ 30.0 | 1.65 | **0.348 (-33%)** | 10.24 | **100.0% / 100.0%** | **0.0 / 0.26** | 43.7 / 58.3 | 0.2 | FAIL |

![Staff Thrust Extraction A/B Keyframes](../showcase/charts/ab_keyframes_thrust_gem_vs_flowhmr.png)

### 4.3 Leap Slam (1080p, Pure 3D) — Domain 2 & Domain 3 A/B

To keep the comparison strictly apples-to-apples, both backends were evaluated in **pure-3D mode** (`use_video_jump=false`, `use_video_pitch=false`, `plant_both_feet=false` — disabling the external 2D video jump/pitch priors bundled in the FlowHMR showcase `.npz`). Both recovered nearly identical airborne jump peaks natively in 3D (**`0.317 m @ f13`** vs **`0.319 m @ f14`**) and zero staff slip (**`0.00 / 0.00 cm`**):

| Backend | License Tier | T @ FPS | Floor Drift (cm) | Foot Skate P95 (cm/f) | Body Jitter (mm) | Hand Valid (L / R) | Lock R / L (cm) | Max Wrist R / L (°) | Min Sole (cm) | Gate-4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `flowhmr_wilor` (`smplh`) | `research_noncommercial` | 93 @ 24.0 | **0.13** | 1.582 | **10.17** | 58.1% / 65.6% | **0.0 / 0.0** | **22.8 / 32.5** | **-1.7** | **PASS** |
| `gem_soma` (`somaskel77`) | **`commercial_clean`** | 116 @ 30.0 | 7.64 | **0.878 (-45%)** | 11.62 | **100.0% / 100.0%** | **0.0 / 0.0** | 85.3 / **30.5** | -3.8 | FAIL |

![Leap Slam Pure 3D Extraction A/B Keyframes](../showcase/charts/ab_keyframes_leap_slam_gem_vs_flowhmr.png)

### 4.4 Honest Engineering Trade-offs & Backend Selection Guidance

- **Where `gem_soma` wins**:
  - **Commercial licensing**: zero SMPL-H, zero MANO, zero Ultralytics AGPL-3.0 (`commercial_clean` under NVIDIA Open Model + Apache-2.0 + Meta SAM/DINOv3 terms).
  - **Foot stability**: cuts P95 foot skating by **33%** on Staff Thrust (`0.523 -> 0.348 cm/f`) and **45%** on Leap Slam (`1.582 -> 0.878 cm/f`).
  - **Hand coverage**: single-pass SOMA-77 whole-body tracking delivers **100% / 100%** valid hand frames on fast airborne swings where 2D crop-based WiLoR drops to `58.1% / 65.6%`, while keeping weapon grip lock at `0.00–0.26 cm`.
  - **Native SOMA-77 sidecar**: preserves lossless `*_gem_soma_raw.npz` for downstream SOMA-native tooling (e.g., NVIDIA Kimodo / MotionBricks).
- **Where `flowhmr_wilor` still leads**:
  - **Airborne landing drift**: FlowHMR holds `0.13 cm` floor drift across the jump-and-land cycle vs `7.64 cm` for GEM-SOMA (`--postprocess`), which keeps `min_sole_cm` within Gate-4's `-2.0 cm` bound (`-1.7 cm` vs `-3.8 cm`) without extra landing grounding.
  - **Wrist bend under extreme two-handed twists & slight jitter**: FlowHMR+WiLoR has ~12–22% lower Domain 2 body jitter (`8.00 / 10.17 mm` vs `10.24 / 11.62 mm`) and tighter untuned max wrist bend (`22.8° / 32.5°` vs `85.3° / 30.5°` on pure-3D Leap Slam), passing Gate-4 out of the box on untuned pure-3D Leap Slam.
- **Default Policy**: BYOMocap keeps **`flowhmr_wilor`** as the default for non-commercial research/prototyping and ships **`gem_soma`** (`--backend gem_soma --commercial-only`) as the verified, pluggable commercial-clean backend. Reproduce this A/B table locally with:

```bash
uv run --no-sync python scripts/local/compare_extractions.py \
  --clip-name "Staff Thrust (1080p)" \
  --entry "flowhmr_wilor=showcase/data/thrust_flowhmr_wilor_fullbody.npz" \
  --entry "gem_soma=showcase/data/thrust_gem_soma_canonical_v3.npz"
```
