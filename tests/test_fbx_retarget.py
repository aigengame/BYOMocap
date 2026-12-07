from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
if str(SCRIPTS_LOCAL) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_LOCAL))

import retarget_fbx as rfbx  # noqa: E402


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_source_profile_mixamo_resolves_prefixed_numbered_and_unprefixed_bones() -> None:
    prof = rfbx.load_source_profile(REPO_ROOT / "configs" / "source_profiles" / "mixamo_humanoid.json")
    assert prof["name"] == "mixamo_humanoid"
    assert len(prof["finger_map"]) == 30

    bare_names = [v[0] for v in prof["body_map"].values()] + [v[0] for v in prof["finger_map"].values()]
    for prefix in ("", "mixamorig:", "mixamorig1:", "mixamorig12:"):
        avail = [f"{prefix}{bn}" for bn in bare_names]
        res = rfbx.resolve_source_bones(avail, prof, include_fingers=True)
        assert res["missing_required"] == []
        assert len(res["body"]) == len(rfbx.CANONICAL_BODY_KEYS)
        assert len(res["fingers"]) == 30
        assert res["body"]["hips"] == f"{prefix}Hips"
        assert res["fingers"]["index.02.R"] == f"{prefix}RightHandIndex2"
        assert res["facing"]["foot"] == f"{prefix}LeftFoot"
        assert res["facing"]["toe"] == f"{prefix}LeftToeBase"


def test_rig_profiles_resolve_byorig_and_arp_native_ctrl_bones() -> None:
    byorig_prof = json.loads(
        (REPO_ROOT / "configs" / "rig_profiles" / "biped_byorig_staff.json").read_text(encoding="utf-8")
    )
    byorig_bones = [
        "CTRL-root",
        "CTRL-hips",
        "CTRL-spine.001",
        "CTRL-upper_arm.L",
        "CTRL-index.01.R",
    ]
    assert rfbx.resolve_target_ctrl_bone("root", byorig_prof, byorig_bones) == "CTRL-root"
    assert rfbx.resolve_target_ctrl_bone("hips", byorig_prof, byorig_bones) == "CTRL-hips"
    assert rfbx.resolve_target_ctrl_bone("upper_arm.L", byorig_prof, byorig_bones) == "CTRL-upper_arm.L"
    assert rfbx.resolve_target_ctrl_bone("index.01.R", byorig_prof, byorig_bones) == "CTRL-index.01.R"

    arp_prof = json.loads(
        (REPO_ROOT / "configs" / "rig_profiles" / "biped_arp_native.json").read_text(encoding="utf-8")
    )
    arp_bones = ["c_traj", "c_root_master.x", "c_arm_fk.l", "c_shoulder.r"]
    assert rfbx.resolve_target_ctrl_bone("root", arp_prof, arp_bones) == "c_traj"
    assert rfbx.resolve_target_ctrl_bone("hips", arp_prof, arp_bones) == "c_root_master.x"
    assert rfbx.resolve_target_ctrl_bone("upper_arm.L", arp_prof, arp_bones) == "c_arm_fk.l"
    assert rfbx.resolve_target_ctrl_bone("clavicle.R", arp_prof, arp_bones) == "c_shoulder.r"


def test_compute_facing_yaw_deg_handles_all_cardinal_directions_and_toe_out() -> None:
    # Already facing -Y (with slight 6° natural toe-out) -> 0°
    assert rfbx.compute_facing_yaw_deg((0.02, -0.18), snap_cardinal=True) == 0.0
    # Facing +Y (typical Mixamo FBX import) -> 180°
    assert rfbx.compute_facing_yaw_deg((0.01, +0.18), snap_cardinal=True) == 180.0
    # Facing +X -> -90°
    assert rfbx.compute_facing_yaw_deg((+0.18, 0.01), snap_cardinal=True) == -90.0
    # Facing -X -> +90°
    assert rfbx.compute_facing_yaw_deg((-0.18, -0.01), snap_cardinal=True) == 90.0


def test_build_fbx_sample_times_resamples_30fps_to_60fps_cleanly() -> None:
    times = rfbx.build_fbx_sample_times(1.0, 31.0, src_fps=30.0, fps_out=60.0)
    assert len(times) == 61
    assert math.isclose(times[0], 1.0)
    assert math.isclose(times[-1], 31.0)
    assert math.isclose(times[1] - times[0], 0.5)

    times_fixed = rfbx.build_fbx_sample_times(1.0, 31.0, src_fps=30.0, fps_out=60.0, target_frames=25)
    assert len(times_fixed) == 25


def test_compute_root_motion_split_invariants() -> None:
    t = np.linspace(0.0, 1.0, 21)
    hips = np.stack([0.2 * t, -1.8 * t, 0.05 * np.sin(2.0 * math.pi * t)], axis=1)

    r_ip, h_ip = rfbx.compute_root_motion_split(hips, "in-place")
    assert np.allclose(r_ip, 0.0)
    assert np.allclose(h_ip[:, :2], 0.0)
    assert np.allclose(h_ip[:, 2], hips[:, 2])

    r_xy, h_xy = rfbx.compute_root_motion_split(hips, "root-xy", xy_scale=1.0)
    assert np.allclose(r_xy[0], 0.0)
    assert math.isclose(r_xy[-1, 1], -1.8)
    assert np.allclose(r_xy[:, 2], 0.0)
    assert np.allclose(h_xy[:, :2], 0.0)
    assert np.allclose(r_xy + h_xy, hips)

    r_xyz, h_xyz = rfbx.compute_root_motion_split(hips, "root-xyz", xy_scale=1.0)
    assert np.allclose(r_xyz[0], 0.0)
    assert np.allclose(r_xyz + h_xyz, hips)
    assert np.allclose(h_xyz[:, :2], 0.0)

    r_hp, h_hp = rfbx.compute_root_motion_split(hips, "hips", xy_scale=0.5)
    assert np.allclose(r_hp, 0.0)
    assert math.isclose(h_hp[-1, 1], -0.9)


def test_compute_foot_plant_xy_targets_pins_stance_and_leaves_swing_free() -> None:
    T = 30
    fps = 60.0
    ankle = np.zeros((T, 3), dtype=np.float64)
    sole_z = np.zeros(T, dtype=np.float64)
    # Frames 0..11: stance with slight 1.5cm skating drift (speed ~0.08 m/s <= 0.28)
    for i in range(12):
        ankle[i] = [0.10 + i * 0.0012, -0.05 + i * 0.001, 0.08]
        sole_z[i] = 0.005
    # Frames 12..29: fast swing lifted 15cm off ground
    for i in range(12, T):
        ankle[i] = [0.12, -0.04 - (i - 11) * 0.03, 0.23]
        sole_z[i] = 0.15

    tgt_xy, w = rfbx.compute_foot_plant_xy_targets(
        ankle, sole_z, fps=fps, height_thresh_m=0.045, speed_thresh_mps=0.28, min_plant_frames=3, blend_frames=2
    )
    # Stance frames locked to constant anchor XY (zero skate!)
    assert np.all(w[:11] == 1.0)
    assert np.allclose(tgt_xy[:11], tgt_xy[0:1], atol=1e-9)
    # Swing frames completely untouched
    assert np.all(w[15:] == 0.0)
    assert np.allclose(tgt_xy[15:], ankle[15:, :2])
    # Smooth C1 ramp-out between stance and swing
    assert 0.0 < w[12] < 1.0


def test_parent_relative_finger_retarget_is_apose_and_roll_invariant() -> None:
    # Source hand in T-pose, finger curls +45° around local X axis
    R_sp_r = np.eye(3)
    R_sb_r = _rot_y(30.0)  # arbitrary source bone roll
    R_sp_p = _rot_z(25.0)  # arbitrary parent wrist rotation in pose
    # Curl 45° around world X in source rest, then rotate with parent pose
    R_curl_s = _rot_x(45.0)
    R_sb_p = R_sp_p @ R_curl_s @ R_sb_r

    # Target hand in A-pose (tilted -38° around Y) AND different bone roll (-60° around Y)
    R_t2a = _rot_y(-38.0)
    R_dp_r = R_t2a @ _rot_y(15.0)
    R_db_r = R_t2a @ _rot_y(-60.0)

    # 1. Rest pose -> exact identity
    R_id = rfbx.compute_parent_relative_local_rot(
        R_sp_r, R_sb_r, R_sp_r, R_sb_r, R_dp_r, R_db_r, R_hand_align=R_t2a
    )
    assert np.allclose(R_id, np.eye(3), atol=1e-10)

    # 2. Posed 45° curl -> exact 45° rotation angle preserved regardless of A-pose tilt & roll!
    R_loc = rfbx.compute_parent_relative_local_rot(
        R_sp_r, R_sb_r, R_sp_p, R_sb_p, R_dp_r, R_db_r, R_hand_align=R_t2a
    )
    # Orthogonal rotation matrix with det=+1
    assert np.allclose(R_loc.T @ R_loc, np.eye(3), atol=1e-10)
    assert math.isclose(np.linalg.det(R_loc), 1.0, abs_tol=1e-10)
    trace_val = max(-1.0, min(1.0, (np.trace(R_loc) - 1.0) * 0.5))
    angle_deg = math.degrees(math.acos(trace_val))
    assert math.isclose(angle_deg, 45.0, abs_tol=1e-6)


def test_validate_clip_config_and_example_recipe_schema() -> None:
    recipe_path = REPO_ROOT / "configs" / "examples" / "fbx_locomotion_combat.example.json"
    items = json.loads(recipe_path.read_text(encoding="utf-8"))
    assert len(items) == 4
    modes_seen = set()
    for item in items:
        norm = rfbx.validate_clip_config(item)
        modes_seen.add(norm["arm_mode"])
    assert modes_seen == set(rfbx.VALID_ARM_MODES)

    with pytest.raises(ValueError, match="arm_mode"):
        rfbx.validate_clip_config({"fbx": "a.fbx", "arm_mode": "invalid"})
    with pytest.raises(ValueError, match="finger_mode"):
        rfbx.validate_clip_config({"fbx": "a.fbx", "finger_mode": "invalid"})
    with pytest.raises(ValueError, match="root_motion"):
        rfbx.validate_clip_config({"fbx": "a.fbx", "root_motion": "invalid"})
    with pytest.raises(ValueError, match="foot_ik"):
        rfbx.validate_clip_config({"fbx": "a.fbx", "foot_ik": "invalid"})
    with pytest.raises(ValueError, match="weapon_axis_source"):
        rfbx.validate_clip_config({"fbx": "a.fbx", "weapon_axis_source": "invalid"})


def test_cli_mutual_exclusivity_rejects_bad_combinations(tmp_path: Path) -> None:
    ap = rfbx.build_arg_parser()
    # Neither --config nor --fbx
    args_none = ap.parse_args(["--blend-in", "rig.blend"])
    with pytest.raises(SystemExit) as exc:
        rfbx._load_clip_configs_from_args(args_none, ap)
    assert exc.value.code == 2

    # Both --config and --fbx
    args_both = ap.parse_args(["--blend-in", "rig.blend", "--fbx", "a.fbx", "--config", "c.json"])
    with pytest.raises(SystemExit) as exc:
        rfbx._load_clip_configs_from_args(args_both, ap)
    assert exc.value.code == 2

    # Both --anims-out and --export-glb-dir
    args_exp = ap.parse_args(
        [
            "--blend-in",
            "rig.blend",
            "--fbx",
            "a.fbx",
            "--anims-out",
            str(tmp_path / "a.glb"),
            "--export-glb-dir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(SystemExit) as exc:
        rfbx._load_clip_configs_from_args(args_exp, ap)
    assert exc.value.code == 2
