# Pluggable 3D Extraction Backends & Commercial Licensing Audit

This document records the live upstream license & capability audit for **BYOMocap Domain 2** (3D motion recovery from monocular video) and specifies the skeleton-agnostic **`CanonicalMotion v3`** contract and pluggable **`ExtractionBackendRegistry`** introduced for [Issue #32](https://github.com/aigengame/BYOMocap/issues/32).

---

## 1. Upstream License & Capability Matrix (Live Repository Audit)

BYOMocap itself ships **MIT-licensed code only** with zero bundled weights or body models. Commercial eligibility of a full **Source A** (AI video → 3D) run is determined by the full upstream Domain 2 dependency chain (source code + pretrained weights + parametric body model + detectors + backbone/hand estimator):

| Backend / Candidate | Scope | Source Code License | Weights / Body Model / Backbone / Detector Licenses | Commercial Clean? | Static Camera & World Trajectory | Status in BYOMocap |
| --- | --- | --- | --- | --- | --- | --- |
| **`flowhmr_wilor`** (`flowhmr/flowhmr` + `warmshao/WiLoR-mini`) | Body (`SMPL-H`) + Hands (`MANO`) | FlowHMR academic license (permissive output clause); WiLoR-mini **`CC-BY-NC-ND 4.0`** | **`AMASS SMPL-H` (Max Planck NC)** + **`MANO` (Max Planck NC)** + `YOLO26m` (**Ultralytics AGPL-3.0**) + `SAM 3D Body` (Meta SAM License) + `DINOv3` (Meta DINOv3 License) | **No** (`research_noncommercial`) | `--static_camera`, verified low floor drift (`1.91 cm` thrust, `0.13 cm` leap slam) | **Built-in Research Default** (A/B baseline) |
| **`gem_soma`** (`NVlabs/GEM-X` + `NVlabs/SOMA-X 0.3.3`) | **Whole-body 77 joints (`somaskel77`: body + hands + face)** | **Apache-2.0** (`ATTRIBUTIONS.md` notes per-file `OpenMDW-1.1` on hand utils, `MIT` on guided-diffusion, `BSD-3` on rotation utils, and **Meta `SAM License`** on SAM3D-derived modules — zero GPL/AGPL/NC) | **`nvidia/GEM-X` & `ViTPose` (`vitpose.pth`) checkpoints (NVIDIA Open Model License)** + **`SOMA-X 0.3.3` (Apache-2.0)** + **`DINOv3` backbone (Meta DINOv3 License)** + **`YOLOX-X HumanArt` ONNX (OpenMMLab Apache-2.0)**; optional `EgoHand-v1` + `RT-DETR-Hand-Detector-v1` (NVIDIA Open Model License) | **Conditional** (`commercial_clean` — commercial use permitted under NVIDIA Open Model, Meta SAM & DINOv3 terms/notices; zero SMPL/MANO/AGPL) | Temporal world-space rollout + **`--camera-mode static`** + optional built-in `--postprocess` Contact/IK | **Built-in Commercial-Clean Target** (GPU runner & live A/B benchmark in PR 2) |
| **Meta `SAM 3D Body + MHR`** (`facebook/sam-3d-body-dinov3`) | Single-frame whole-body 3D (`MHR`) | `MHR` **Apache-2.0**; `SAM 3D Body` **Meta SAM License** | **Meta SAM License** (commercial permitted; non-military/restricted-use clauses) + **`DINOv3` (Meta DINOv3 License)** + `MHR` **Apache-2.0** | **Conditional** (`commercial_clean` w/ Meta SAM & DINOv3 terms) | **Single-frame camera-space only** — no native temporal world trajectory or floor grounding | Reference / future `--plugin` candidate (not primary) |
| **`RTMPose3D` / `MediaPipe`** | 3D keypoints only | **Apache-2.0** | **Apache-2.0** | **Yes** | Position-only / camera-relative; lacks bone rotations and world root grounding on martial-arts side views & jumps | Excluded |

> **Key Compliance Finding**: Replacing `FlowHMR` alone is insufficient for commercial game production because `WiLoR-mini` carries both **`CC-BY-NC-ND 4.0`** and **`MANO` (Max Planck NC)**. `GEM-SOMA` (`somaskel77`) is designed to let BYOMocap derive canonical world-space hand vectors (`palm_normal_world`, `thumb_axis_world`, `hand_fwd_world`, `finger_curl`) directly from SOMA-77 hand joints without SMPL-H, MANO, or Ultralytics AGPL; empirical combat hand-tracking parity against `flowhmr_wilor` (and whether optional `EgoHand-v1` + `RT-DETR-Hand-Detector-v1` are needed for weapon combat clips) will be evaluated in PR 2.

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
