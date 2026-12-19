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
    assert prof.name == "mixamo_humanoid"
    assert len(prof.finger_map) == 30

    bare_names = [v[0] for v in prof.body_map.values()] + [v[0] for v in prof.finger_map.values()]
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
        (REPO_ROOT / "configs" / "rig_profiles" / "biped_byorig.json").read_text(encoding="utf-8")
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
    arp_bones = ["c_traj", "c_root_master.x", "c_arm_fk.l", "c_shoulder.r"] + list(arp_prof["finger_bones"].values())
    assert rfbx.resolve_target_ctrl_bone("root", arp_prof, arp_bones) == "c_traj"
    assert rfbx.resolve_target_ctrl_bone("hips", arp_prof, arp_bones) == "c_root_master.x"
    assert rfbx.resolve_target_ctrl_bone("upper_arm.L", arp_prof, arp_bones) == "c_arm_fk.l"
    assert rfbx.resolve_target_ctrl_bone("clavicle.R", arp_prof, arp_bones) == "c_shoulder.r"
    resolved_arp_fingers = [
        rfbx.resolve_target_ctrl_bone(fk, arp_prof, arp_bones) for fk in rfbx.CANONICAL_FINGER_KEYS
    ]
    assert all(bn is not None for bn in resolved_arp_fingers)
    assert len(resolved_arp_fingers) == 30
    assert rfbx.resolve_target_ctrl_bone("index.01.L", arp_prof, arp_bones) == "c_index1.l"
    assert rfbx.resolve_target_ctrl_bone("thumb.03.R", arp_prof, arp_bones) == "c_thumb3.r"

    # Canonical body key order matches motion_contract.CANONICAL_JOINT_NAMES SSOT
    import motion_contract as mc
    assert rfbx.CANONICAL_BODY_KEYS == mc.CANONICAL_JOINT_NAMES

    # Mixamo template has no separate Root bone -> resolve_target_ctrl_bone("root") returns None
    mixamo_prof = json.loads(
        (REPO_ROOT / "configs" / "rig_profiles" / "biped_mixamo.json").read_text(encoding="utf-8")
    )
    assert rfbx.resolve_target_ctrl_bone("root", mixamo_prof, ["mixamorig:Hips", "mixamorig:Spine"]) is None
    assert rfbx.resolve_target_ctrl_bone("hips", mixamo_prof, ["mixamorig:Hips"]) == "mixamorig:Hips"

    # Whitespace stripping & explicit empty prefix preservation + fail-closed contract validation
    assert rfbx.resolve_target_ctrl_bone("hips", {"ctrl_bones": {"hips": "  CTRL-hips  "}}, ["CTRL-hips"]) == "CTRL-hips"
    assert rfbx.resolve_target_ctrl_bone("hips", {"ctrl_prefixes": {"body_ctrl": ""}}, ["hips"]) == "hips"
    with pytest.raises(ValueError, match="smpl_to_ctrl"):
        rfbx.resolve_target_ctrl_bone("hips", {"smpl_to_ctrl": {"0": "CTRL-hips"}}, ["CTRL-hips"])
    with pytest.raises(ValueError, match="clavicle_auto_bones"):
        rfbx.resolve_target_ctrl_bone("hips", {"clavicle_auto_bones": {"L": "MCH-auto.L"}}, ["CTRL-hips"])
    with pytest.raises(ValueError, match="ctrl_bones"):
        rfbx.resolve_target_ctrl_bone("hips", {"ctrl_bones": ["CTRL-hips"]}, ["CTRL-hips"])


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

    # Native timing_knots support: fast wind-up (0.5 -> 0.85) then slow hold to 1.0, strictly monotonic & bounded
    knots = [[0.0, 0.0], [0.5, 0.85], [1.0, 1.0]]
    times_warped = rfbx.build_fbx_sample_times(
        1.0, 31.0, src_fps=30.0, fps_out=60.0, target_frames=25, timing_knots=knots
    )
    assert len(times_warped) == 25
    assert math.isclose(times_warped[0], 1.0)
    assert math.isclose(times_warped[-1], 31.0)
    assert np.all(np.diff(times_warped) >= -1e-9)
    # Midpoint must be well ahead of linear midpoint (16.0)
    assert times_warped[12] > 22.0

    # Invalid empty / None-element / non-monotonic / out-of-range timing_knots must fail closed
    for bad_knots in (
        [],
        [[0.0, 0.0]],
        [[None, 0.0], [1.0, 1.0]],
        [[0.1, 0.0], [1.0, 1.0]],
        [[0.0, 0.0], [0.6, 0.8], [0.5, 0.9], [1.0, 1.0]],
        [[0.0, 0.0], [0.5, 0.8], [0.8, 0.4], [1.0, 1.0]],
        [[0.0, 0.0], [0.5, 1.2], [1.0, 1.0]],
    ):
        with pytest.raises(ValueError, match="timing_knots"):
            rfbx.build_fbx_sample_times(1.0, 31.0, src_fps=30.0, fps_out=60.0, target_frames=20, timing_knots=bad_knots)

    # CLI parser exposes --strict-quality-gate, requires --rig-profile, and rejects legacy Gate-4 flags
    ap = rfbx.build_arg_parser()
    with pytest.raises(SystemExit) as exc:
        ap.parse_args(["--blend-in", "a.blend", "--fbx", "clip.fbx", "--strict-quality-gate"])
    assert exc.value.code == 2
    for legacy_flag in ("--run-gate4", "--strict-gate4"):
        with pytest.raises(SystemExit) as exc_legacy:
            ap.parse_args(["--blend-in", "a.blend", "--rig-profile", "prof.json", "--fbx", "clip.fbx", legacy_flag])
        assert exc_legacy.value.code == 2
    parsed = ap.parse_args(
        ["--blend-in", "a.blend", "--rig-profile", "prof.json", "--fbx", "clip.fbx", "--strict-quality-gate"]
    )
    assert parsed.strict_quality_gate is True
    assert parsed.rig_profile == "prof.json"


def test_compute_root_motion_split_invariants() -> None:
    t = np.linspace(0.0, 1.0, 21)
    # Non-zero frame-0 XY origin + negative crouch and positive jump in Z
    hips = np.stack([0.35 + 0.2 * t, -0.40 - 1.8 * t, 0.20 * np.sin(2.0 * math.pi * t)], axis=1)

    r_ip, h_ip = rfbx.compute_root_motion_split(hips, "in-place")
    assert np.allclose(r_ip, 0.0)
    assert np.allclose(h_ip[:, :2], 0.0)
    assert np.allclose(h_ip[:, 2], hips[:, 2])

    r_xy, h_xy = rfbx.compute_root_motion_split(hips, "root-xy", xy_scale=1.0)
    assert np.allclose(r_xy[0], 0.0)
    assert math.isclose(r_xy[-1, 0], 0.2)
    assert math.isclose(r_xy[-1, 1], -1.8)
    assert np.allclose(r_xy[:, 2], 0.0)
    assert np.allclose(h_xy[:, :2], 0.0)
    assert np.allclose(r_xy[:, :2] + hips[0:1, :2], hips[:, :2])
    assert np.allclose(h_xy[:, 2], hips[:, 2])

    r_xyz, h_xyz = rfbx.compute_root_motion_split(hips, "root-xyz", xy_scale=1.0)
    assert np.allclose(r_xyz[0], 0.0)
    assert np.all(r_xyz[:, 2] >= 0.0)  # grounded crouch never sinks DEF-root underground
    assert np.max(r_xyz[:, 2]) > 0.15  # airborne jump lifts DEF-root above Z=0
    assert np.allclose(r_xyz[:, 2] + h_xyz[:, 2], hips[:, 2])
    assert np.allclose(h_xyz[:, :2], 0.0)

    r_hp, h_hp = rfbx.compute_root_motion_split(hips, "hips", xy_scale=0.5)
    assert np.allclose(r_hp, 0.0)
    assert math.isclose(h_hp[-1, 1], -0.9)


def test_wrap_angle_diff_rad_eliminates_360_degree_loop_snaps() -> None:
    # -4.4° vs +355.6° are identical orientations -> wrapped delta must be ~0.0°
    d_same = rfbx.wrap_angle_diff_rad(math.radians(-4.4), math.radians(355.6))
    assert math.isclose(d_same, 0.0, abs_tol=1e-9)
    # +10° vs +350° -> shortest arc is +20°, not -340°
    d_short = rfbx.wrap_angle_diff_rad(math.radians(10.0), math.radians(350.0))
    assert math.isclose(math.degrees(d_short), 20.0, abs_tol=1e-9)
    # -170° vs +170° -> shortest arc is +20°
    d_cross = rfbx.wrap_angle_diff_rad(math.radians(-170.0), math.radians(170.0))
    assert math.isclose(math.degrees(d_cross), 20.0, abs_tol=1e-9)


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
    import retarget_strategies as strat

    reg_with_plugin = strat.create_default_registry(
        plugins=[REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"]
    )
    recipe_path = REPO_ROOT / "configs" / "examples" / "fbx_locomotion_combat.example.json"
    items = json.loads(recipe_path.read_text(encoding="utf-8"))
    assert len(items) == 4
    modes_seen = set()
    for item in items:
        norm = rfbx.validate_clip_config(item, registry=reg_with_plugin, recipe_dir=recipe_path.parent)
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
    with pytest.raises(ValueError, match="weapon_strategy"):
        rfbx.validate_clip_config({"fbx": "a.fbx", "weapon_strategy": "invalid"})
    with pytest.raises(ValueError, match="r_preset"):
        rfbx.validate_clip_config({"fbx": "a.fbx", "r_preset": "Open_Relaxed"})
    with pytest.raises(ValueError, match="l_preset"):
        rfbx.validate_clip_config({"fbx": "a.fbx", "l_preset": "Open_Relaxed"})

    # Mode-aware hand preset defaults (weapon-2hand vs weapon-carry L/R)
    w2h = rfbx.validate_clip_config({"fbx": "a.fbx", "arm_mode": "weapon-2hand"})
    assert (w2h["r_preset"], w2h["l_preset"]) == ("Grip_Tight", "Grip_ThumbSupport")
    wc_l = rfbx.validate_clip_config({"fbx": "a.fbx", "arm_mode": "weapon-carry", "carry_hand": "L"})
    assert (wc_l["r_preset"], wc_l["l_preset"]) == ("Grip_Open", "Grip_Tight")
    wc_r = rfbx.validate_clip_config({"fbx": "a.fbx", "arm_mode": "weapon-carry", "carry_hand": "R"})
    assert (wc_r["r_preset"], wc_r["l_preset"]) == ("Grip_Tight", "Grip_Open")


def test_load_source_profile_error_paths(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        rfbx.load_source_profile(tmp_path / "does_not_exist.json")
    bad_json = tmp_path / "bad_profile.json"
    bad_json.write_text(json.dumps({"name": "broken"}), encoding="utf-8")
    with pytest.raises(ValueError, match="body_map"):
        rfbx.load_source_profile(bad_json)


def test_cli_config_relative_paths_filtering_fps_guard_and_single_fbx_defaults(tmp_path: Path) -> None:
    ap = rfbx.build_arg_parser()

    # Single-FBX CLI --arm-mode weapon-2hand preserves mode-aware l_preset=Grip_ThumbSupport
    args_w2h = ap.parse_args(
        [
            "--blend-in", "rig.blend",
            "--rig-profile", "prof.json",
            "--fbx", "slash.fbx",
            "--arm-mode", "weapon-2hand",
            "--finger-mode", "preset",
        ]
    )
    cfgs_w2h = rfbx._load_clip_configs_from_args(args_w2h, ap)
    assert cfgs_w2h[0].r_preset == "Grip_Tight"
    assert cfgs_w2h[0].l_preset == "Grip_ThumbSupport"

    # Single-FBX CLI 3-DOF weapon-carry flags propagate into validated clip config
    args_wc = ap.parse_args(
        [
            "--blend-in", "rig.blend",
            "--rig-profile", "prof.json",
            "--fbx", "run.fbx",
            "--arm-mode", "weapon-carry",
            "--carry-hand", "R",
            "--carry-yaw-deg", "0",
            "--carry-pitch-deg", "22",
            "--carry-roll-deg", "15",
            "--carry-min-lateral-m", "0.33",
        ]
    )
    cfgs_wc = rfbx._load_clip_configs_from_args(args_wc, ap)
    assert cfgs_wc[0].carry_yaw_deg == 0.0
    assert cfgs_wc[0].carry_pitch_deg == 22.0
    assert cfgs_wc[0].carry_roll_deg == 15.0
    assert cfgs_wc[0].carry_min_lateral_m == 0.33

    # Relative fbx inside --config resolves relative to config directory + --action-filter works
    rec_dir = tmp_path / "recipes"
    rec_dir.mkdir()
    rel_fbx = rec_dir / "walk_local.fbx"
    rel_fbx.write_bytes(b"FBX")
    cfg_file = rec_dir / "pack.json"
    cfg_file.write_text(
        json.dumps(
            [
                {"action": "walk_a", "tag": "loco", "fbx": "walk_local.fbx", "fps_out": 60},
                {"action": "slash_b", "tag": "combat", "fbx": "walk_local.fbx", "fps_out": 30},
            ]
        ),
        encoding="utf-8",
    )
    args_flt = ap.parse_args(
        ["--blend-in", "rig.blend", "--rig-profile", "prof.json", "--config", str(cfg_file), "--action-filter", "loco"]
    )
    cfgs_flt = rfbx._load_clip_configs_from_args(args_flt, ap)
    assert len(cfgs_flt) == 1
    assert cfgs_flt[0].action == "walk_a"
    assert Path(cfgs_flt[0].fbx) == rel_fbx.resolve()

    # Mixed fps_out in a single batch GLB export is rejected cleanly
    args_mixed_fps = ap.parse_args(
        [
            "--blend-in", "rig.blend",
            "--rig-profile", "prof.json",
            "--config", str(cfg_file),
            "--anims-out", str(tmp_path / "out.glb"),
        ]
    )
    with pytest.raises(SystemExit) as exc:
        rfbx._load_clip_configs_from_args(args_mixed_fps, ap)
    assert exc.value.code == 2


def test_cli_mutual_exclusivity_rejects_bad_combinations(tmp_path: Path) -> None:
    ap = rfbx.build_arg_parser()
    # Neither --config nor --fbx
    args_none = ap.parse_args(["--blend-in", "rig.blend", "--rig-profile", "prof.json"])
    with pytest.raises(SystemExit) as exc:
        rfbx._load_clip_configs_from_args(args_none, ap)
    assert exc.value.code == 2

    # Both --config and --fbx
    args_both = ap.parse_args(
        ["--blend-in", "rig.blend", "--rig-profile", "prof.json", "--fbx", "a.fbx", "--config", "c.json"]
    )
    with pytest.raises(SystemExit) as exc:
        rfbx._load_clip_configs_from_args(args_both, ap)
    assert exc.value.code == 2

    # Both --anims-out and --export-glb-dir
    args_exp = ap.parse_args(
        [
            "--blend-in",
            "rig.blend",
            "--rig-profile",
            "prof.json",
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


def test_cli_clavicle_mode_replaces_legacy_retarget_clavicles() -> None:
    ap = rfbx.build_arg_parser()
    for mode in ("rig_auto", "ik_elevate", "source_2dof"):
        args = ap.parse_args(
            ["--blend-in", "rig.blend", "--rig-profile", "prof.json", "--fbx", "clip.fbx", "--clavicle-mode", mode]
        )
        cfgs = rfbx._load_clip_configs_from_args(args, ap)
        assert cfgs[0].clavicle.mode == mode

    # Removed pre-v1.0 enum names fail closed in CLI parser
    for old_mode in ("auto_rig", "shrug"):
        with pytest.raises(SystemExit) as exc:
            ap.parse_args(
                ["--blend-in", "rig.blend", "--rig-profile", "prof.json", "--fbx", "clip.fbx", "--clavicle-mode", old_mode]
            )
        assert exc.value.code == 2

    # Legacy CLI flag --retarget-clavicles is removed pre-v1.0
    with pytest.raises(SystemExit) as exc:
        ap.parse_args(
            ["--blend-in", "rig.blend", "--rig-profile", "prof.json", "--fbx", "clip.fbx", "--retarget-clavicles"]
        )
    assert exc.value.code == 2

    # Legacy JSON keys fail closed in validate_clip_config
    with pytest.raises(ValueError, match="Deprecated legacy"):
        rfbx.validate_clip_config({"fbx": "clip.fbx", "retarget_clavicles": True})
    with pytest.raises(ValueError, match="clavicle_mode"):
        rfbx.validate_clip_config({"fbx": "clip.fbx", "posture_modifiers": ["clavicle_shrug"]})


def test_fbx_cli_policy_and_contract_pack_precedence(tmp_path: Path) -> None:
    """Issue #55 precedence: SSOT -> --policy -> ActionRecipe -> explicit CLI flags + --contract-pack."""
    import contract_schemas as cs
    import retarget_strategies as strat

    pol_path = tmp_path / "project_policy.json"
    pol_path.write_text(
        json.dumps(
            {
                "clavicle": {"mode": "source_2dof", "gain": 0.65},
                "foot_contact": {"floor_z": 0.005},
                "solver": {"default_fps_out": 30.0, "max_wrist_bend_deg": 34.0},
            }
        ),
        encoding="utf-8",
    )
    ap = rfbx.build_arg_parser()

    # 1. Single-FBX CLI mode: omitted --fps-out / --clavicle-mode inherit from --policy
    args_inherit = ap.parse_args(
        [
            "--blend-in", "rig.blend",
            "--rig-profile", "rig.json",
            "--policy", str(pol_path),
            "--fbx", "walk.fbx",
        ]
    )
    pol = cs.load_humanoid_policy_json(args_inherit.policy)
    reg = strat.create_default_registry(plugins=args_inherit.plugin, contract_packs=args_inherit.contract_pack)
    recs_inherit = rfbx._load_clip_configs_from_args(args_inherit, ap, registry=reg, base_policy=pol)
    assert recs_inherit[0].fps_out == 30.0
    assert recs_inherit[0].clavicle.mode == "source_2dof"
    assert recs_inherit[0].clavicle.gain == 0.65
    assert recs_inherit[0].floor_z == 0.005
    assert recs_inherit[0].max_wrist_bend_deg == 34.0

    # 2. Explicit CLI flags override --policy
    args_cli = ap.parse_args(
        [
            "--blend-in", "rig.blend",
            "--rig-profile", "rig.json",
            "--policy", str(pol_path),
            "--fbx", "walk.fbx",
            "--fps-out", "48",
            "--clavicle-mode", "ik_elevate",
        ]
    )
    recs_cli = rfbx._load_clip_configs_from_args(args_cli, ap, registry=reg, base_policy=pol)
    assert recs_cli[0].fps_out == 48.0
    assert recs_cli[0].clavicle.mode == "ik_elevate"

    # 3. Batch --config with --policy and --contract-pack: ActionRecipe overrides --policy
    cfg_path = tmp_path / "batch.json"
    cfg_path.write_text(
        json.dumps(
            [
                {
                    "action": "slash_a",
                    "fbx": "slash.fbx",
                    "arm_mode": "weapon-2hand",
                    "quality_gate": "horizontal_sweep",
                    "max_wrist_bend_deg": 31.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    pack_path = REPO_ROOT / "configs" / "examples" / "action_presets" / "combat_quality_gates.example.json"
    args_batch = ap.parse_args(
        [
            "--blend-in", "rig.blend",
            "--rig-profile", "rig.json",
            "--policy", str(pol_path),
            "--contract-pack", str(pack_path),
            "--config", str(cfg_path),
        ]
    )
    reg_pack = strat.create_default_registry(plugins=args_batch.plugin, contract_packs=args_batch.contract_pack)
    recs_batch = rfbx._load_clip_configs_from_args(args_batch, ap, registry=reg_pack, base_policy=pol)
    assert recs_batch[0].fps_out == 30.0  # inherited from --policy
    assert recs_batch[0].max_wrist_bend_deg == 31.0  # overridden by ActionRecipe
    assert recs_batch[0].quality_gate == "horizontal_sweep"
    assert reg_pack.resolve_quality_gate_contract(recs_batch[0].quality_gate).min_sweep_az_deg == 140.0

    # 4. P1-1: explicit CLI --fps-out / --clavicle-mode override BOTH --policy AND batch --config ActionRecipe
    cfg_override = tmp_path / "batch_override.json"
    cfg_override.write_text(
        json.dumps(
            [
                {
                    "action": "walk_a",
                    "fbx": "walk.fbx",
                    "fps_out": 60.0,
                    "clavicle_mode": "source_2dof",
                    "clavicle_gain": 0.7,
                }
            ]
        ),
        encoding="utf-8",
    )
    args_batch_cli = ap.parse_args(
        [
            "--blend-in", "rig.blend",
            "--rig-profile", "rig.json",
            "--policy", str(pol_path),
            "--config", str(cfg_override),
            "--fps-out", "24",
            "--clavicle-mode", "ik_elevate",
        ]
    )
    recs_batch_cli = rfbx._load_clip_configs_from_args(args_batch_cli, ap, registry=reg, base_policy=pol)
    assert recs_batch_cli[0].fps_out == 24.0
    assert recs_batch_cli[0].clavicle.mode == "ik_elevate"

    # 5. P0-1: config-relative quality_gate survives both _load_clip_configs_from_args and retarget_fbx_action config_dir
    import inspect

    assert "config_dir" in inspect.signature(rfbx.retarget_fbx_action).parameters
    game_dir = tmp_path / "downstream_game"
    (game_dir / "contracts").mkdir(parents=True)
    (game_dir / "recipes").mkdir(parents=True)
    (game_dir / "contracts" / "boss.json").write_text(
        json.dumps({"boss_slash": {"require_weapon": True, "weapon_hands": "both", "max_wb_deg": 38.0}}),
        encoding="utf-8",
    )
    rel_cfg = game_dir / "recipes" / "combat.json"
    rel_cfg.write_text(
        json.dumps(
            [
                {
                    "action": "boss_a",
                    "fbx": "boss.fbx",
                    "arm_mode": "weapon-2hand",
                    "quality_gate": "../contracts/boss.json#boss_slash",
                }
            ]
        ),
        encoding="utf-8",
    )
    args_rel = ap.parse_args(["--blend-in", "rig.blend", "--rig-profile", "rig.json", "--config", str(rel_cfg)])
    recs_rel = rfbx._load_clip_configs_from_args(args_rel, ap, registry=reg, base_policy=pol)
    # Re-parsing with recipe_dir=rel_cfg.parent (exactly what retarget_fbx_action does) must resolve cleanly
    reparsed = strat.parse_action_recipe(recs_rel[0], solver="fbx", registry=reg, base_policy=pol, recipe_dir=rel_cfg.parent)
    assert reparsed.action == "boss_a"


