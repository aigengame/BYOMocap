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


def _make_synthetic_soma77_clip(num_frames: int = 16, *, straight_fingers: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Build a valid canonical Y-up T-pose SOMA-77 motion sequence with realistic hand geometry."""
    J = len(mc.SOMA77_JOINT_NAMES)
    idx = mc.SOMA77_JOINT_INDEX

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

    # Populate Left/Right hand landmarks with palms facing -Y (down) and index->pinky along +Z -> -Z
    for side, sgn in (("Left", +1.0), ("Right", -1.0)):
        wx = 0.72 * sgn
        wy = 1.42
        if straight_fingers:
            P[:, idx[f"{side}HandThumb1"]] = (wx + 0.02 * sgn, wy, 0.03)
            P[:, idx[f"{side}HandThumb2"]] = (wx + 0.04 * sgn, wy, 0.05)
            P[:, idx[f"{side}HandThumb3"]] = (wx + 0.06 * sgn, wy, 0.07)
            P[:, idx[f"{side}HandThumbEnd"]] = (wx + 0.08 * sgn, wy, 0.09)
        else:
            P[:, idx[f"{side}HandThumb1"]] = (wx + 0.02 * sgn, wy, 0.03)
            P[:, idx[f"{side}HandThumb2"]] = (wx + 0.05 * sgn, wy, 0.05)
            P[:, idx[f"{side}HandThumb3"]] = (wx + 0.05 * sgn, wy - 0.03, 0.05)
            P[:, idx[f"{side}HandThumbEnd"]] = (wx + 0.03 * sgn, wy - 0.05, 0.03)

        for fname, z_off in (("Index", 0.035), ("Middle", 0.000), ("Ring", -0.018), ("Pinky", -0.035)):
            P[:, idx[f"{side}Hand{fname}1"]] = (wx + 0.04 * sgn, wy, z_off)
            P[:, idx[f"{side}Hand{fname}2"]] = (wx + 0.08 * sgn, wy, z_off)
            if straight_fingers:
                P[:, idx[f"{side}Hand{fname}3"]] = (wx + 0.11 * sgn, wy, z_off)
                P[:, idx[f"{side}Hand{fname}4"]] = (wx + 0.14 * sgn, wy, z_off)
                P[:, idx[f"{side}Hand{fname}End"]] = (wx + 0.16 * sgn, wy, z_off)
            else:
                P[:, idx[f"{side}Hand{fname}3"]] = (wx + 0.11 * sgn, wy, z_off)
                P[:, idx[f"{side}Hand{fname}4"]] = (wx + 0.11 * sgn, wy - 0.03, z_off)
                P[:, idx[f"{side}Hand{fname}End"]] = (wx + 0.08 * sgn, wy - 0.04, z_off)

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


def test_legacy_v2_flattened_body_pose_and_missing_transl(tmp_path: Path) -> None:
    T = 5
    p_flat = tmp_path / "v2_flat63.npz"
    np.savez(
        p_flat,
        global_orient=np.zeros((T, 3), dtype=np.float32),
        body_pose=np.zeros((T, 63), dtype=np.float32),
        trans=np.zeros((T, 3), dtype=np.float32),
        joints_3d=np.zeros((T, 24, 3), dtype=np.float32),
        mocap_framerate=np.array([30.0], dtype=np.float32),
    )
    m = mc.load_canonical_motion(p_flat)
    assert m.num_frames == T and m.num_joints == 20

    p_no_tr = tmp_path / "v2_missing_tr.npz"
    np.savez(
        p_no_tr,
        global_orient=np.zeros((T, 3), dtype=np.float32),
        body_pose=np.zeros((T, 21, 3), dtype=np.float32),
        joints_3d=np.zeros((T, 24, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="missing both `transl` and `trans`"):
        mc.load_canonical_motion(p_no_tr)


def test_soma77_hand_contract_orthogonality_and_curl(tmp_path: Path) -> None:
    R_curled, P_curled = _make_synthetic_soma77_clip(14, straight_fingers=False)
    m_curled = mc.soma77_to_canonical_v3(
        R_curled,
        P_curled,
        fps=30.0,
        backend="gem_soma",
        license_tier="commercial_clean",
        native_sidecar_path="clip_gem_soma_raw.npz",
    )

    assert m_curled.palm_normal_world is not None
    assert m_curled.thumb_axis_world is not None
    assert m_curled.finger_curl is not None

    # Exact WiLoR contract parity: thumb_axis = unit(index_MCP - pinky_MCP) = (0, 0, +1),
    # palm_normal = (0, -1, 0), and |dot(palm_normal, thumb_axis)| == 0
    assert np.allclose(m_curled.thumb_axis_world, np.array([0.0, 0.0, 1.0]), atol=1e-3)
    assert np.allclose(m_curled.palm_normal_world, np.array([0.0, -1.0, 0.0]), atol=1e-3)
    dots = np.abs(np.sum(m_curled.palm_normal_world * m_curled.thumb_axis_world, axis=-1))
    assert float(dots.max()) < 1e-6

    # Curled 2-joint bend vs straight fingers
    R_str, P_str = _make_synthetic_soma77_clip(6, straight_fingers=True)
    m_str = mc.soma77_to_canonical_v3(R_str, P_str, fps=30.0)
    assert m_str.finger_curl is not None
    assert float(m_str.finger_curl.max()) == 0.0
    assert float(m_curled.finger_curl[:, :, 1:].mean()) > 0.7

    out_npz = tmp_path / "gem_soma_v3.npz"
    mc.save_canonical_motion_v3(m_curled, out_npz)
    reloaded = mc.load_canonical_motion(out_npz)
    assert reloaded.schema_version == mc.SCHEMA_VERSION_V3
    assert reloaded.backend == "gem_soma"
    assert reloaded.source_skeleton == "somaskel77"
    assert reloaded.license_tier == "commercial_clean"
    assert reloaded.native_sidecar_path == "clip_gem_soma_raw.npz"
    assert np.allclose(reloaded.joint_rot_world, m_curled.joint_rot_world, atol=1e-5)
    assert np.allclose(reloaded.joint_pos_world, m_curled.joint_pos_world, atol=1e-5)
    assert np.allclose(reloaded.root_transl, m_curled.root_transl, atol=1e-5)


def test_validate_canonical_motion_strict_guards() -> None:
    R_soma, P_soma = _make_synthetic_soma77_clip(50)
    m = mc.soma77_to_canonical_v3(R_soma, P_soma, fps=30.0)

    # Non-finite fps rejected
    for bad_fps in (float("nan"), float("inf"), -1.0):
        m_bad = mc.CanonicalMotion(**{**m.__dict__, "fps": bad_fps})
        with pytest.raises(ValueError, match="finite and positive"):
            mc.validate_canonical_motion(m_bad)

    # Missing required core joints rejected
    m_missing = mc.CanonicalMotion(
        joint_names=("hips",),
        joint_rot_world=m.joint_rot_world[:, :1],
        joint_pos_world=m.joint_pos_world[:, :1],
        root_transl=m.root_transl,
        fps=30.0,
    )
    with pytest.raises(ValueError, match="missing required core joint"):
        mc.validate_canonical_motion(m_missing)

    # Duplicate joint names rejected
    m_dup = mc.CanonicalMotion(**{**m.__dict__, "joint_names": ("hips",) * m.num_joints})
    with pytest.raises(ValueError, match="duplicate joint_names"):
        mc.validate_canonical_motion(m_dup)

    # Optional array shape & NaN guards
    m_bad_opt = mc.CanonicalMotion(**{**m.__dict__, "palm_normal_world": np.zeros((3, 2, 3))})
    with pytest.raises(ValueError, match="palm_normal_world"):
        mc.validate_canonical_motion(m_bad_opt)

    bad_conf = m.hand_conf.copy()
    bad_conf[4, 0] = float("nan")
    m_nan_opt = mc.CanonicalMotion(**{**m.__dict__, "hand_conf": bad_conf})
    with pytest.raises(ValueError, match="NaN or Inf"):
        mc.validate_canonical_motion(m_nan_opt)

    # Reflection matrix on a non-sampled interior frame (frame 5 of 50) must still be caught!
    bad_rot = m.joint_rot_world.copy()
    bad_rot[5, 0] = np.diag([1.0, 1.0, -1.0])
    m_refl = mc.CanonicalMotion(**{**m.__dict__, "joint_rot_world": bad_rot})
    with pytest.raises(ValueError, match="improper reflection"):
        mc.validate_canonical_motion(m_refl)


def test_soma77_rest_rotation_normalization_and_shape_guards() -> None:
    R_soma, P_soma = _make_synthetic_soma77_clip(6)
    R_rest_single = mc.rodrigues_batch(np.array([0.4, -0.7, 0.3]))
    R_rest_all = np.broadcast_to(R_rest_single, (len(mc.SOMA77_JOINT_NAMES), 3, 3)).copy()
    R_world_with_rest = np.matmul(R_soma, R_rest_all[None, :, :, :])

    m_norm = mc.soma77_to_canonical_v3(R_world_with_rest, P_soma, soma_rest_rot_world=R_rest_all)
    m_ref = mc.soma77_to_canonical_v3(R_soma, P_soma)
    assert np.allclose(m_norm.joint_rot_world, m_ref.joint_rot_world, atol=1e-6)

    with pytest.raises(ValueError, match="joint_names length"):
        mc.soma77_to_canonical_v3(R_soma, P_soma, joint_names=("Hips",))
    with pytest.raises(ValueError, match="soma_rest_rot_world"):
        mc.soma77_to_canonical_v3(R_soma, P_soma, soma_rest_rot_world=np.eye(3)[None, :, :])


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


def test_extraction_backend_registry_and_flowhmr_config_preservation(tmp_path: Path) -> None:
    reg = eb.create_default_registry()
    assert [c.name for c in reg.list_backends()] == ["flowhmr_wilor", "gem_soma"]
    assert [c.name for c in reg.list_backends(commercial_only=True)] == ["gem_soma"]

    with pytest.raises(PermissionError, match="commercial-only"):
        reg.get("flowhmr_wilor", commercial_only=True)

    # FlowHMRWiLoRBackend must reject dynamic camera_mode
    fh = reg.get("flowhmr_wilor")
    with pytest.raises(ValueError, match="only supports camera_mode='static'"):
        fh.build_commands(eb.ExtractionRequest(video_path=tmp_path / "v.mp4", out_dir=tmp_path, camera_mode="dynamic"))

    # When --config is provided and extra_options does not override WiLoR flags, do NOT emit CLI overrides!
    cmds_cfg = fh.build_commands(
        eb.ExtractionRequest(
            video_path=tmp_path / "v.mp4",
            out_dir=tmp_path / "out",
            tag="thrust",
            config_path=str(REPO_ROOT / "configs" / "pipeline.example.yaml"),
            extra_options={"use_latest": True},
        )
    )
    assert "--also-latest" in cmds_cfg[0]
    assert "--config" in cmds_cfg[1]
    assert "--det-imgsz-max" not in cmds_cfg[1]
    assert "--wrist-roi" not in cmds_cfg[1]
    assert cmds_cfg[1][cmds_cfg[1].index("--gvhmr-npz") + 1].endswith("thrust_flowhmr_latest_static_fk.npz")

    # GemSomaBackend must reject non-bool string "false" for postprocess
    gem = reg.get("gem_soma", commercial_only=True)
    with pytest.raises(ValueError, match="Expected boolean"):
        gem.build_commands(
            eb.ExtractionRequest(
                video_path=tmp_path / "v.mp4",
                out_dir=tmp_path / "out",
                extra_options={"postprocess": "false"},
            )
        )


def test_dataclass_plugin_loading_idempotency_and_cli_validation(tmp_path: Path) -> None:
    plugin_file = tmp_path / "custom_mhr_plugin.py"
    plugin_file.write_text(
        """from __future__ import annotations
from dataclasses import dataclass
from extraction_backends import BackendCapabilities, ExtractionRequest, ExtractionResult

@dataclass
class CustomMHRBackend:
    capabilities: BackendCapabilities = BackendCapabilities(
        name="custom_mhr",
        display_name="Custom MHR Test Plugin",
        license_tier="commercial_clean",
        source_skeleton="mhr",
        includes_native_hands=True,
        supports_static_camera=True,
        summary="Test dataclass plugin",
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

    # Idempotent loading of @dataclass + `from __future__ import annotations` plugin
    reg = eb.create_default_registry()
    reg.load_plugin(plugin_file)
    reg.load_plugin(plugin_file)  # Second call is a clean no-op
    assert "custom_mhr" in [c.name for c in reg.list_backends(commercial_only=True)]

    dummy_video = tmp_path / "clip.mp4"
    dummy_video.write_bytes(b"")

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
    assert [item["name"] for item in json.loads(p_list.stdout)] == ["custom_mhr", "gem_soma"]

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

    # Malformed YAML configs fail cleanly with ValueError instead of AttributeError
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("extraction:\n  backends: not_a_dict\n", encoding="utf-8")
    p_bad = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_LOCAL / "run_extract.py"),
            "--config", str(bad_yaml),
            "--dry-run",
            "--video", str(dummy_video),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad.returncode != 0
    assert "Expected YAML mapping under `extraction.backends:`" in (p_bad.stderr + p_bad.stdout)

    # CLI --commercial-only blocks default flowhmr_wilor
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


def test_gem_soma_runner_cli_and_fk_alignment_guard() -> None:
    colab_dir = REPO_ROOT / "scripts" / "colab"
    if str(colab_dir) not in sys.path:
        sys.path.insert(0, str(colab_dir))
    import run_gem_soma_extract as gem_runner  # noqa: E402

    ap = gem_runner.build_arg_parser()
    args_def = ap.parse_args(["--video", "clip.mp4"])
    assert args_def.camera_mode == "static"
    assert args_def.postprocess is True
    args_raw = ap.parse_args(["--video", "clip.mp4", "--no-postprocess", "--camera-mode", "dynamic"])
    assert args_raw.camera_mode == "dynamic"
    assert args_raw.postprocess is False

    # Verify SOMA-X 0.3.3 78->77 alignment (index 0 = internal root, 1..77 = public SOMA joints)
    T, J = 5, 77
    rng = np.random.default_rng(42)
    joints = rng.normal(size=(T, J, 3))
    tf78 = np.broadcast_to(np.eye(4), (T, J + 1, 4, 4)).copy()
    tf78[:, 0, :3, 3] = np.array([9.0, -9.0, 9.0])
    tf78[:, 1:, :3, 3] = joints
    rest78 = np.broadcast_to(np.eye(4), (J + 1, 4, 4)).copy()

    tf_al, rest_al, err = gem_runner.align_soma_fk_transforms(tf78, rest78, joints)
    assert tf_al.shape == (T, J, 4, 4)
    assert rest_al.shape == (J, 4, 4)
    assert err < 1e-12

    # Direct 77-joint input also passes
    tf_al77, rest_al77, err77 = gem_runner.align_soma_fk_transforms(tf78[:, 1:], rest78[1:], joints)
    assert tf_al77.shape == (T, J, 4, 4)
    assert rest_al77.shape == (J, 4, 4)
    assert err77 < 1e-12

    # Shifted / corrupted joint order must fail loudly
    tf_bad = tf78.copy()
    tf_bad[:, 1:, :3, 3] += 0.05
    with pytest.raises(RuntimeError, match="does not match"):
        gem_runner.align_soma_fk_transforms(tf_bad, rest78, joints)


def test_bundled_gem_soma_v3_clips_and_compare_extractions_cli(tmp_path: Path) -> None:
    thrust_gem = REPO_ROOT / "showcase" / "data" / "thrust_gem_soma_canonical_v3.npz"
    leap_gem = REPO_ROOT / "showcase" / "data" / "leap_slam_gem_soma_canonical_v3.npz"
    thrust_fh = REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"
    assert thrust_gem.is_file() and leap_gem.is_file() and thrust_fh.is_file()

    for p, expected_t in ((thrust_gem, 91), (leap_gem, 116)):
        m = mc.load_canonical_motion(p)
        assert m.schema_version == mc.SCHEMA_VERSION_V3
        assert m.backend == "gem_soma"
        assert m.source_skeleton == "somaskel77"
        assert m.license_tier == "commercial_clean"
        assert m.num_frames == expected_t
        assert m.hand_conf is not None and float(np.mean(m.hand_conf > 0.5)) == 1.0

    # Run compare_extractions.py end-to-end CLI on real bundled clips
    out_json = tmp_path / "ab_report.json"
    out_md = tmp_path / "ab_report.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_LOCAL / "compare_extractions.py"),
            "--clip-name", "Staff Thrust (1080p)",
            "--entry", f"flowhmr_wilor={thrust_fh}",
            "--entry", f"gem_soma={thrust_gem}",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "gem_soma" in proc.stdout and "commercial_clean" in proc.stdout
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(rep["rows"]) == 2
    assert rep["rows"][0]["license_tier"] == "research_noncommercial"
    assert rep["rows"][1]["license_tier"] == "commercial_clean"
    assert rep["rows"][1]["planted_skate_p95_cm_f"] < rep["rows"][0]["planted_skate_p95_cm_f"]
    assert out_md.is_file() and "| `gem_soma`" in out_md.read_text(encoding="utf-8")

    # Verify bundled summary JSON and GEM-SOMA example recipes parse cleanly
    ab_summary = json.loads((REPO_ROOT / "showcase" / "data" / "extraction_ab_summary.json").read_text(encoding="utf-8"))
    assert "staff_thrust_1080p" in ab_summary["clips"]
    assert "leap_slam_1080p_pure3d" in ab_summary["clips"]
    gem_recipes = json.loads((REPO_ROOT / "configs" / "examples" / "thrust_leap_slam_gem_soma.json").read_text(encoding="utf-8"))
    assert len(gem_recipes) == 2
    for rec in gem_recipes:
        assert (REPO_ROOT / rec["npz"]).is_file()

