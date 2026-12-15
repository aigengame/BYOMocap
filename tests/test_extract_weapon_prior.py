from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
if str(SCRIPTS_LOCAL) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_LOCAL))

import extract_weapon_prior as ewp  # noqa: E402
import motion_contract as mc  # noqa: E402


def _render_synthetic_staff_frame(
    angle_deg: float,
    *,
    facing: str = "left",
    height: int = 360,
    width: int = 640,
    add_distractors: bool = True,
) -> np.ndarray:
    """Render a synthetic studio frame with a straight orange-brown staff at `angle_deg`."""
    img = np.full((height, width, 3), (212, 214, 218), dtype=np.uint8)
    yy, xx = np.mgrid[0:height, 0:width]

    if add_distractors:
        # Dark-cyan compression suit torso + compact warm skin-tone face blob
        suit = ((xx - width * 0.55) ** 2 / 40.0**2 + (yy - height * 0.55) ** 2 / 70.0**2) <= 1.0
        img[suit] = (45, 50, 58)
        cyan = suit & (np.abs(yy - height * 0.45) <= 4)
        img[cyan] = (40, 195, 220)
        face = ((xx - width * 0.52) ** 2 + (yy - height * 0.28) ** 2) <= 14.0**2
        img[face] = (205, 165, 140)

    cx, cy = width * 0.5, height * 0.5
    facing_sign = -1.0 if facing == "left" else +1.0
    rad = math.radians(angle_deg)
    dx = facing_sign * math.cos(rad)
    dy = -math.sin(rad)

    rx = xx - cx
    ry = yy - cy
    along = rx * dx + ry * dy
    perp = np.abs(-rx * dy + ry * dx)
    staff = (np.abs(along) <= 130.0) & (perp <= 4.5)
    img[staff] = (175, 82, 34)
    tips = staff & (np.abs(along) >= 112.0)
    img[tips] = (235, 115, 28)
    return img


def test_isolated_import_of_extract_weapon_prior() -> None:
    code = (
        "import importlib.util, pathlib, sys\n"
        f"p = pathlib.Path({str(SCRIPTS_LOCAL / 'extract_weapon_prior.py')!r})\n"
        "spec = importlib.util.spec_from_file_location('isolated_ewp', p)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['isolated_ewp'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "reg = mod.create_default_tracker_registry()\n"
        "assert 'color_line' in reg.list_trackers()\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"Isolated import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.parametrize("facing", ["left", "right"])
def test_color_line_tracks_unwrapped_overhead_arc_on_synthetic_frames(facing: str) -> None:
    # Continuous 225-deg overhead sweep crossing +90 deg and +180 deg without 180-deg flips
    gt_angles = np.concatenate([
        np.linspace(-30.0, 195.0, 24),
        np.linspace(195.0, -30.0, 24)[1:],
    ])
    frames = [_render_synthetic_staff_frame(float(a), facing=facing) for a in gt_angles]
    res = ewp.extract_weapon_prior_from_frames(
        frames,
        fps=24.0,
        tracker_name="color_line",
        facing=facing,
        smooth_tau_s=0.0,
        downsample=1,
    )
    assert res.detected_frames == len(gt_angles)
    assert float(np.min(res.confidence)) > 0.7
    mae = float(np.mean(np.abs(res.weapon_pitch_deg - gt_angles)))
    assert mae < 2.0, f"Unexpected synthetic MAE={mae:.2f} deg for facing={facing}"


def test_color_line_matches_bundled_showcase_videos_and_injects_cross_fps(tmp_path: Path) -> None:
    leap_video = REPO_ROOT / "showcase" / "videos" / "input_leap_slam_1080p.mp4"
    thrust_video = REPO_ROOT / "showcase" / "videos" / "input_thrust_1080p.mp4"
    leap_flow_v3 = REPO_ROOT / "showcase" / "data" / "leap_slam_flowhmr_wilor_fullbody.npz"
    leap_gem_v3 = REPO_ROOT / "showcase" / "data" / "leap_slam_gem_soma_canonical_v3.npz"

    res_leap = ewp.extract_weapon_prior_from_video(leap_video, facing="left")
    assert res_leap.total_frames == 93
    assert res_leap.detected_frames == 93
    gt_pitch = mc.load_canonical_motion(leap_flow_v3).weapon_pitch_deg
    assert gt_pitch is not None
    corr = float(np.corrcoef(res_leap.weapon_pitch_deg, gt_pitch)[0, 1])
    assert corr > 0.995, f"Expected >0.995 correlation with showcase GT pitch, got {corr:.4f}"

    res_thrust = ewp.extract_weapon_prior_from_video(thrust_video, facing="left")
    assert res_thrust.total_frames == 73
    assert res_thrust.detected_frames == 73
    assert float(np.min(res_thrust.weapon_pitch_deg)) > -10.0
    assert float(np.max(res_thrust.weapon_pitch_deg)) < 15.0

    # Inject 24 fps (93f) prior into 30 fps (116f) GEM-SOMA v3 clip
    out_gem = tmp_path / "leap_gem_with_prior.npz"
    out_p, n_gem = ewp.inject_weapon_pitch_into_motion(leap_gem_v3, res_leap.weapon_pitch_deg, out_gem)
    assert out_p == out_gem and n_gem == 116
    orig_gem = mc.load_canonical_motion(leap_gem_v3)
    m_gem = mc.load_canonical_motion(out_gem)
    assert m_gem.schema_version == mc.SCHEMA_VERSION
    assert m_gem.num_frames == 116 and m_gem.fps == pytest.approx(30.0)
    assert m_gem.license_tier == "commercial_clean"
    assert m_gem.weapon_pitch_deg is not None and m_gem.weapon_pitch_deg.shape == (116,)
    assert np.allclose(m_gem.joint_pos_world, orig_gem.joint_pos_world, atol=1e-5)
    assert m_gem.weapon_pitch_deg[0] == pytest.approx(res_leap.weapon_pitch_deg[0], abs=1e-3)
    assert m_gem.weapon_pitch_deg[-1] == pytest.approx(res_leap.weapon_pitch_deg[-1], abs=1e-3)

    # Inject 24 fps (93f) prior into 24 fps native v3 FlowHMR clip
    out_flow = tmp_path / "leap_flow_with_prior.npz"
    _, n_flow = ewp.inject_weapon_pitch_into_motion(leap_flow_v3, res_leap.weapon_pitch_deg, out_flow)
    assert n_flow == 93
    m_flow = mc.load_canonical_motion(out_flow)
    assert m_flow.schema_version == mc.SCHEMA_VERSION
    assert m_flow.weapon_pitch_deg is not None and m_flow.weapon_pitch_deg.shape == (93,)

    # Atomic in-place overwrite on v3 succeeds without corruption
    ewp.inject_weapon_pitch_into_motion(out_gem, res_leap.weapon_pitch_deg - 12.0, out_gem)
    m_inplace = mc.load_canonical_motion(out_gem)
    assert m_inplace.weapon_pitch_deg is not None
    assert m_inplace.weapon_pitch_deg[0] == pytest.approx(res_leap.weapon_pitch_deg[0] - 12.0, abs=1e-3)

    # Clean-cut v3: inject_weapon_pitch_into_motion fails closed on legacy v2 SMPL-H NPZ input
    legacy_v2 = tmp_path / "legacy_v2_smpl.npz"
    np.savez(
        legacy_v2,
        global_orient=np.zeros((5, 3), dtype=np.float32),
        body_pose=np.zeros((5, 21, 3), dtype=np.float32),
        transl=np.zeros((5, 3), dtype=np.float32),
        joints_3d=np.zeros((5, 24, 3), dtype=np.float32),
        fps=np.array([24.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Only native CanonicalMotion v3 is supported"):
        ewp.inject_weapon_pitch_into_motion(legacy_v2, res_leap.weapon_pitch_deg, tmp_path / "should_not_exist.npz")

    # REV-4: WeaponPriorConfig SSOT rejects bool/float-seed violations at runtime
    with pytest.raises(ValueError, match="fps"):
        ewp.unwrap_and_smooth_weapon_pitch(np.zeros(4), np.ones(4), fps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        ewp.extract_weapon_prior_from_frames([_render_synthetic_staff_frame(10.0)], seed=1.5)  # type: ignore[arg-type]

    # REV-1: Explicit caller fps override takes precedence over container metadata
    res_fps_override = ewp.extract_weapon_prior_from_video(thrust_video, fps=30.0)
    assert res_fps_override.video_fps == pytest.approx(30.0)


def test_vertical_90deg_contract_and_edge_validation() -> None:
    # REV-2: Exact vertical staff (+90 deg) must stay in (-90, +90] and not flip to -90 deg
    for facing in ("left", "right"):
        vert_frame = _render_synthetic_staff_frame(90.0, facing=facing, add_distractors=False)
        obs = ewp._track_frame_color_line(vert_frame, {"facing": facing, "downsample": 1})
        assert obs.confidence > 0.8
        assert 88.0 <= obs.angle_mod180_deg <= 90.0

    # REV-2: Starting upright at +90 deg unwraps forward to +90, +110, +130 (NOT -90, -70, -50)
    upright = ewp.unwrap_and_smooth_weapon_pitch(
        np.array([90.0, -70.0, -50.0]),
        np.array([1.0, 1.0, 1.0]),
        smooth_tau_s=0.0,
    )
    assert np.allclose(upright, [90.0, 110.0, 130.0], atol=1e-9)

    # REV-2: -90 maps to +90 in (-90, +90]
    neg90 = ewp.unwrap_and_smooth_weapon_pitch(np.array([-90.0]), np.array([1.0]), smooth_tau_s=0.0)
    assert neg90[0] == pytest.approx(90.0)

    # REV-4: smooth_tau_s cap & min_conf bounds
    with pytest.raises(ValueError, match="smooth_tau_s"):
        ewp.unwrap_and_smooth_weapon_pitch(np.array([0.0]), np.array([1.0]), smooth_tau_s=10.0)
    with pytest.raises(ValueError, match="min_conf"):
        ewp.unwrap_and_smooth_weapon_pitch(np.array([0.0]), np.array([1.0]), min_conf=-0.1)
    with pytest.raises(ValueError, match="min_conf"):
        ewp.unwrap_and_smooth_weapon_pitch(np.array([0.0]), np.array([1.0]), min_conf=1.5)

    # REV-5: invalid downsample, facing, ransac_*, extra_opts override, and unpaired --out-npz fail closed
    dummy = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="downsample"):
        ewp.extract_weapon_prior_from_frames([dummy], downsample=0)
    with pytest.raises(ValueError, match="facing"):
        ewp.extract_weapon_prior_from_frames([dummy], extra_opts={"facing": "up"})
    with pytest.raises(ValueError, match="ransac_iters"):
        ewp._track_frame_color_line(dummy, {"ransac_iters": 0})
    with pytest.raises(ValueError, match="ransac_sample_pts"):
        ewp._track_frame_color_line(dummy, {"ransac_sample_pts": 1})
    with pytest.raises(SystemExit) as exc_info:
        ewp.main(["--video", str(REPO_ROOT / "showcase" / "videos" / "input_thrust_1080p.mp4"), "--out-npz", "/tmp/x.npz"])
    assert exc_info.value.code == 2

    # REV-6: per-frame deterministic RNG makes frame t invariant to prefix trimming
    f0 = _render_synthetic_staff_frame(15.0, facing="left")
    f1 = _render_synthetic_staff_frame(45.0, facing="left")
    o_a = ewp._track_frame_color_line(f1, {"facing": "left", "downsample": 1, "seed": 42, "frame_index": 5})
    o_b = ewp._track_frame_color_line(f1, {"facing": "left", "downsample": 1, "seed": 42, "frame_index": 5})
    _ = ewp._track_frame_color_line(f0, {"facing": "left", "downsample": 1, "seed": 42, "frame_index": 0})
    assert o_a == o_b


def test_gap_interpolation_unwrapping_and_fail_closed_validation() -> None:
    angles = np.array([-20.0, 20.0, 60.0, float("nan"), float("nan"), -60.0, -20.0])
    confs = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    pitch = ewp.unwrap_and_smooth_weapon_pitch(angles, confs, fps=24.0, smooth_tau_s=0.0)
    # -60 mod 180 unwrapped after +60 is +120, followed by +160
    assert pitch[0] == pytest.approx(-20.0)
    assert pitch[5] == pytest.approx(120.0)
    assert pitch[6] == pytest.approx(160.0)
    assert 60.0 < pitch[3] < pitch[4] < 120.0

    # Fail-closed on 0 detections or below min_detect_ratio
    with pytest.raises(RuntimeError, match="0 valid frames"):
        ewp.unwrap_and_smooth_weapon_pitch(np.full(5, float("nan")), np.zeros(5))
    with pytest.raises(RuntimeError, match="min_detect_ratio"):
        ewp.unwrap_and_smooth_weapon_pitch(
            np.array([10.0, float("nan"), float("nan"), float("nan"), float("nan")]),
            np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
            min_detect_ratio=0.5,
        )

    # Invalid arguments fail closed
    with pytest.raises(ValueError):
        ewp.unwrap_and_smooth_weapon_pitch(np.array([0.0]), np.array([1.0]), init_sign="sideways")
    with pytest.raises(ValueError):
        ewp.unwrap_and_smooth_weapon_pitch(np.array([0.0]), np.array([1.0]), smooth_tau_s=-0.1)
    with pytest.raises(ValueError):
        ewp.resample_prior_by_normalized_duration(np.array([0.0, float("nan")]), 5)


def test_weapon_tracker_plugin_and_cli_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plugin_file = tmp_path / "const_tracker_plugin.py"
    plugin_file.write_text(
        "import extract_weapon_prior as ewp\n"
        "def _const_tracker(frame, opts):\n"
        "    return ewp.WeaponAxisFrame(angle_mod180_deg=35.0, confidence=0.95, span_px=200.0)\n"
        "def register(registry):\n"
        "    registry.register_tracker('const_35', _const_tracker)\n",
        encoding="utf-8",
    )

    rc_list = ewp.main(["--plugin", str(plugin_file), "--list-trackers"])
    assert rc_list == 0
    listed = json.loads(capsys.readouterr().out)
    assert set(listed["trackers"]) >= {"color_line", "const_35"}

    out_npz = tmp_path / "cli_out_v3.npz"
    out_json = tmp_path / "cli_report.json"
    rc_run = ewp.main([
        "--video", str(REPO_ROOT / "showcase" / "videos" / "input_thrust_1080p.mp4"),
        "--motion-npz", str(REPO_ROOT / "showcase" / "data" / "thrust_gem_soma_canonical_v3.npz"),
        "--out-npz", str(out_npz),
        "--plugin", str(plugin_file),
        "--tracker", "const_35",
        "--pitch-offset-deg", "-5.0",
        "--json-out", str(out_json),
    ])
    assert rc_run == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["tracker"] == "const_35"
    assert report["detected_frames"] == 73
    assert report["pitch_min_deg"] == pytest.approx(30.0, abs=0.1)
    assert report["pitch_max_deg"] == pytest.approx(30.0, abs=0.1)
    m = mc.load_canonical_motion(out_npz)
    assert m.weapon_pitch_deg is not None and np.allclose(m.weapon_pitch_deg, 30.0, atol=1e-3)

    # Invalid tracker output fails closed
    reg_bad = ewp.WeaponTrackerRegistry()
    reg_bad.register_tracker("bad", lambda frame, opts: ewp.WeaponAxisFrame(10.0, confidence=1.5))
    with pytest.raises(ValueError, match="invalid confidence"):
        ewp.extract_weapon_prior_from_frames(
            [np.zeros((16, 16, 3), dtype=np.uint8)],
            tracker_name="bad",
            registry=reg_bad,
        )
