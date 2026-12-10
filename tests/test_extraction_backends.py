"""Unit tests for CanonicalMotion v3 contract, SOMA-77 adapter, and pluggable ExtractionBackendRegistry."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
if str(SCRIPTS_LOCAL) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_LOCAL))

import extraction_backends as eb  # noqa: E402
import motion_contract as mc  # noqa: E402


def _make_synthetic_soma77_clip(num_frames: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Build a valid canonical Y-up T-pose SOMA-77 motion sequence with realistic hand geometry."""
    J = len(mc.SOMA77_JOINT_NAMES)
    idx = mc.SOMA77_JOINT_INDEX

    # Identity world rotations with gentle yaw swing on hips/spine
    R = np.broadcast_to(np.eye(3, dtype=np.float64), (num_frames, J, 3, 3)).copy()
    P = np.zeros((num_frames, J, 3), dtype=np.float64)

    # Canonical Y-up humanoid T-pose (+Y up, +Z facing, +X character-left)
    base_pos = {
        "Hips": (0.0, 0.95, 0.0),
        "Spine1": (0.0, 1.08, 0.0),
        "Spine2": (0.0, 1.22, 0.0),
        "Chest": (0.0, 1.38, 0.0),
        "Neck1": (0.0, 1.50, 0.0),
        "Head": (0.0, 1.65, 0.0),
        "LeftLeg": (0.10, 0.92, 0.0),
        "LeftShin": (0.10, 0.50, 0.0),
        "LeftFoot": (0.10, 0.08, 0.0),
        "LeftToeBase": (0.10, 0.02, 0.14),
        "RightLeg": (-0.10, 0.92, 0.0),
        "RightShin": (-0.10, 0.50, 0.0),
        "RightFoot": (-0.10, 0.08, 0.0),
        "RightToeBase": (-0.10, 0.02, 0.14),
        "LeftArm": (0.18, 1.42, 0.0),
        "LeftForeArm": (0.46, 1.42, 0.0),
        "LeftHand": (0.72, 1.42, 0.0),
        "RightArm": (-0.18, 1.42, 0.0),
        "RightForeArm": (-0.46, 1.42, 0.0),
        "RightHand": (-0.72, 1.42, 0.0),
    }
    for name, xyz in base_pos.items():
        P[:, idx[name], :] = np.asarray(xyz, dtype=np.float64)

    # Populate Left/Right hand landmarks with palms facing -Y (down) and thumbs pointing +Z (forward)
    for side, sgn in (("Left", +1.0), ("Right", -1.0)):
        wx = 0.72 * sgn
        wy = 1.42
        # Thumb points forward (+Z) and slightly outward
        P[:, idx[f"{side}HandThumb1"]] = (wx + 0.02 * sgn, wy, 0.03)
        P[:, idx[f"{side}HandThumb2"]] = (wx + 0.04 * sgn, wy, 0.06)
        P[:, idx[f"{side}HandThumb3"]] = (wx + 0.06 * sgn, wy - 0.02, 0.08)
        # Fingers fan along Z (+Z=Index, -Z=Pinky) and curl downward (-Y)
        for fname, z_off in (("Index", 0.035), ("Middle", 0.010), ("Ring", -0.015), ("Pinky", -0.035)):
            P[:, idx[f"{side}Hand{fname}1"]] = (wx + 0.04 * sgn, wy, z_off)
            P[:, idx[f"{side}Hand{fname}2"]] = (wx + 0.08 * sgn, wy, z_off)
            P[:, idx[f"{side}Hand{fname}3"]] = (wx + 0.11 * sgn, wy - 0.03, z_off)
            P[:, idx[f"{side}Hand{fname}4"]] = (wx + 0.11 * sgn, wy - 0.06, z_off)

    # Gentle forward lunge translation and yaw on torso
    for t in range(num_frames):
        u = t / max(1, num_frames - 1)
        P[t, :, 2] += 0.20 * u
        yaw = 0.25 * math.sin(math.pi * u)
        c, s = math.cos(yaw), math.sin(yaw)
        Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        R[t, idx["Hips"]] = Ry
        R[t, idx["Spine1"]] = Ry

    return R, P


def test_load_legacy_v2_showcase_npz_lifts_to_canonical() -> None:
    sample = REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"
    assert sample.is_file(), f"Missing bundled showcase sample: {sample}"

    motion = mc.load_canonical_motion(sample)
    assert motion.schema_version == "2.0-lifted"
    assert motion.source_skeleton == "smplh"
    assert motion.license_tier == "research_noncommercial"
    assert motion.joint_names == mc.CANONICAL_JOINT_NAMES
    assert motion.num_joints == 20
    assert motion.num_frames > 10
    assert motion.palm_normal_world is not None and motion.palm_normal_world.shape == (motion.num_frames, 2, 3)
    assert motion.thumb_axis_world is not None and motion.thumb_axis_world.shape == (motion.num_frames, 2, 3)
    assert motion.hand_conf is not None and motion.hand_conf.shape == (motion.num_frames, 2)


def test_canonical_v3_roundtrip_and_validation(tmp_path: Path) -> None:
    R_soma, P_soma = _make_synthetic_soma77_clip(14)
    motion = mc.soma77_to_canonical_v3(
        R_soma,
        P_soma,
        fps=30.0,
        backend="gem_soma",
        license_tier="commercial_clean",
        native_sidecar_path="clip_gem_soma_raw.npz",
    )

    # Verify SOMA-77 hand derivation chirality (palms face -Y, thumbs face +Z, curls in [0, 1])
    assert motion.palm_normal_world is not None
    assert np.all(motion.palm_normal_world[:, 0, 1] < -0.95)  # Left palm -Y
    assert np.all(motion.palm_normal_world[:, 1, 1] < -0.95)  # Right palm -Y
    assert motion.thumb_axis_world is not None
    assert np.all(motion.thumb_axis_world[:, :, 2] > 0.7)  # Both thumbs +Z
    assert motion.finger_curl is not None
    assert float(motion.finger_curl.min()) >= 0.0 and float(motion.finger_curl.max()) <= 1.0
    assert float(motion.finger_curl[:, :, 1:].mean()) > 0.2  # Curled fingers > 0

    out_npz = tmp_path / "gem_soma_v3.npz"
    mc.save_canonical_motion_v3(motion, out_npz)
    reloaded = mc.load_canonical_motion(out_npz)

    assert reloaded.schema_version == mc.SCHEMA_VERSION_V3
    assert reloaded.backend == "gem_soma"
    assert reloaded.source_skeleton == "somaskel77"
    assert reloaded.license_tier == "commercial_clean"
    assert reloaded.native_sidecar_path == "clip_gem_soma_raw.npz"
    assert np.allclose(reloaded.joint_rot_world, motion.joint_rot_world, atol=1e-5)
    assert np.allclose(reloaded.joint_pos_world, motion.joint_pos_world, atol=1e-5)
    assert np.allclose(reloaded.root_transl, motion.root_transl, atol=1e-5)

    # Improper reflection matrix (det = -1) must be rejected
    bad_rot = reloaded.joint_rot_world.copy()
    bad_rot[0, 0] = np.diag([1.0, 1.0, -1.0])
    reloaded.joint_rot_world = bad_rot
    with pytest.raises(ValueError, match="improper reflection"):
        mc.validate_canonical_motion(reloaded)


def test_soma77_rest_rotation_normalization() -> None:
    R_soma, P_soma = _make_synthetic_soma77_clip(6)
    # Apply a fixed arbitrary rest rotation to every SOMA joint; normalizing by R_rest must recover identity delta!
    R_rest_single = mc.rodrigues_batch(np.array([0.4, -0.7, 0.3]))
    R_rest_all = np.broadcast_to(R_rest_single, (len(mc.SOMA77_JOINT_NAMES), 3, 3)).copy()
    R_world_with_rest = np.matmul(R_soma, R_rest_all[None, :, :, :])

    m_norm = mc.soma77_to_canonical_v3(R_world_with_rest, P_soma, soma_rest_rot_world=R_rest_all)
    m_ref = mc.soma77_to_canonical_v3(R_soma, P_soma)
    assert np.allclose(m_norm.joint_rot_world, m_ref.joint_rot_world, atol=1e-6)


def test_smooth_and_resample_rotations_preserves_so3_across_wrap() -> None:
    T = 12
    angles = np.linspace(0.0, 1.8 * math.pi, T)
    aa = np.zeros((T, 2, 3), dtype=np.float64)
    aa[:, 0, 1] = angles
    aa[:, 1, 0] = 0.5 * np.sin(angles)
    R = mc.rodrigues_batch(aa)

    grid = np.linspace(0.0, T - 1, 20)
    R_out = mc.smooth_and_resample_rotations(R, grid, sigma=1.0)
    assert R_out.shape == (20, 2, 3, 3)
    eye = np.broadcast_to(np.eye(3), R_out.shape)
    assert float(np.max(np.abs(np.matmul(np.swapaxes(R_out, -1, -2), R_out) - eye))) < 1e-6
    assert float(np.min(np.linalg.det(R_out))) > 0.999


def test_extraction_backend_registry_and_commercial_guard(tmp_path: Path) -> None:
    reg = eb.create_default_registry()
    all_names = [c.name for c in reg.list_backends()]
    assert all_names == ["flowhmr_wilor", "gem_soma"]

    comm_names = [c.name for c in reg.list_backends(commercial_only=True)]
    assert comm_names == ["gem_soma"]

    # Non-commercial backend must be blocked when commercial_only=True
    with pytest.raises(PermissionError, match="commercial-only"):
        reg.get("flowhmr_wilor", commercial_only=True)

    gem = reg.get("gem_soma", commercial_only=True)
    req = eb.ExtractionRequest(
        video_path=tmp_path / "dummy.mp4",
        out_dir=tmp_path / "out",
        tag="thrust",
        camera_mode="static",
    )
    cmds = gem.build_commands(req)
    assert len(cmds) == 1
    assert "--camera-mode" in cmds[0] and "static" in cmds[0]
    res = gem.extract(req, dry_run=True)
    assert res.backend == "gem_soma"
    assert res.license_tier == "commercial_clean"
    assert res.canonical_npz.name == "thrust_gem_soma_canonical_v3.npz"


def test_extractor_plugin_loading_and_cli_dry_run(tmp_path: Path) -> None:
    plugin_file = tmp_path / "custom_mhr_plugin.py"
    plugin_file.write_text(
        """
from pathlib import Path
from extraction_backends import BackendCapabilities, ExtractionRequest, ExtractionResult

class CustomMHRBackend:
    capabilities = BackendCapabilities(
        name="custom_mhr",
        display_name="Custom MHR Test Plugin",
        license_tier="commercial_clean",
        source_skeleton="mhr",
        includes_native_hands=True,
        supports_static_camera=True,
        summary="Test plugin",
        upstream_license_notes="Apache-2.0",
    )
    def build_commands(self, request: ExtractionRequest) -> list[list[str]]:
        return [["echo", str(request.video_path)]]
    def extract(self, request: ExtractionRequest, *, dry_run: bool = False) -> ExtractionResult:
        return ExtractionResult(
            backend=self.capabilities.name,
            license_tier=self.capabilities.license_tier,
            canonical_npz=request.out_dir / f"{request.tag}_mhr_v3.npz",
        )

def register(registry):
    registry.register_backend(CustomMHRBackend())
""",
        encoding="utf-8",
    )

    dummy_video = tmp_path / "clip.mp4"
    dummy_video.write_bytes(b"")

    # CLI --list-backends --commercial-only with plugin
    p_list = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_LOCAL / "run_extract.py"),
            "--plugin", str(plugin_file),
            "--list-backends", "--commercial-only",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    listed = json.loads(p_list.stdout)
    assert [item["name"] for item in listed] == ["custom_mhr", "gem_soma"]

    # CLI --dry-run using pipeline.example.yaml + --backend gem_soma + --commercial-only
    p_dry = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_LOCAL / "run_extract.py"),
            "--config", str(REPO_ROOT / "configs" / "pipeline.example.yaml"),
            "--backend", "gem_soma",
            "--commercial-only",
            "--dry-run",
            "--video", str(dummy_video),
            "--out-dir", str(tmp_path / "out_gem"),
            "--tag", "thrust",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dry_info = json.loads(p_dry.stdout)
    assert dry_info["backend"] == "gem_soma"
    assert dry_info["license_tier"] == "commercial_clean"
    assert dry_info["canonical_npz"].endswith("thrust_gem_soma_canonical_v3.npz")

    # CLI --commercial-only must reject default flowhmr_wilor from pipeline.example.yaml
    p_blocked = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_LOCAL / "run_extract.py"),
            "--config", str(REPO_ROOT / "configs" / "pipeline.example.yaml"),
            "--commercial-only",
            "--dry-run",
            "--video", str(dummy_video),
            "--out-dir", str(tmp_path / "out_blocked"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_blocked.returncode != 0
    assert "commercial-only" in (p_blocked.stderr + p_blocked.stdout)
