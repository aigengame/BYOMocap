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
import retarget_strategies as strat  # noqa: E402


def _make_sample_kinematics(T: int = 24) -> strat.BodyKinematicsInput:
    t = np.linspace(0.0, 1.0, T)
    c_ch = np.stack([np.zeros(T), np.zeros(T), np.full(T, 1.25)], axis=1)
    s_l = np.stack([np.full(T, +0.18), np.zeros(T), np.full(T, 1.45)], axis=1)
    s_r = np.stack([np.full(T, -0.18), np.zeros(T), np.full(T, 1.45)], axis=1)
    e_l = np.stack([np.full(T, +0.34), np.full(T, -0.10), np.full(T, 1.22)], axis=1)
    e_r = np.stack([np.full(T, -0.34), np.full(T, -0.10), np.full(T, 1.22)], axis=1)
    # Sweep wrists cleanly across front (-Y)
    ang = np.linspace(-0.7, +0.7, T)
    w_l = np.stack([0.20 + 0.35 * np.sin(ang), -0.45 * np.cos(ang), 1.08 + 0.05 * np.sin(t * math.pi)], axis=1)
    w_r = np.stack([-0.20 + 0.35 * np.sin(ang), -0.35 * np.cos(ang), 1.00 + 0.05 * np.sin(t * math.pi)], axis=1)
    pitch = np.linspace(-15.0, 95.0, T)
    return strat.BodyKinematicsInput(
        C_ch=c_ch,
        S_l=s_l,
        E_l=e_l,
        W_l=w_l,
        S_r=s_r,
        E_r=e_r,
        W_r=w_r,
        j3_wrist_l=w_l.copy(),
        j3_wrist_r=w_r.copy(),
        video_weapon_pitch_deg=pitch,
    )


def test_all_builtin_weapon_strategies_produce_normalized_plans() -> None:
    reg = strat.create_default_registry()
    assert strat.BUILTIN_WEAPON_STRATEGIES == ("wrist_diff", "planar_fit", "world_axis")
    assert set(reg.list_weapon_strategies()) == set(strat.BUILTIN_WEAPON_STRATEGIES)
    kin = _make_sample_kinematics(24)
    wspec = strat.WeaponSpec()

    for name in strat.BUILTIN_WEAPON_STRATEGIES:
        fn = reg.get_weapon_strategy(name)
        plan = fn(kin, {"front_hand": "L", "min_sep": 0.26, "max_sep": 0.56}, wspec)
        assert isinstance(plan, strat.WeaponTrajectoryPlan)
        assert plan.dirs.shape == (24, 3)
        assert plan.seps.shape == (24,)
        assert plan.poles_r.shape == (24, 3)
        assert plan.poles_l.shape == (24, 3)
        assert plan.chest_fwds.shape == (24, 3)
        norms = np.linalg.norm(plan.dirs, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5), f"{name} produced non-unit dirs: {norms}"

    # All 7 extracted combat strategies must be absent from bare core registry (zero legacy aliases)
    for retired_bare in (
        "hand_faithful",
        "linear_thrust",
        "torso_whip",
        "body_radial_sweep",
        "diagonal_guard",
        "sagittal_cleave",
        "parametric_arc",
    ):
        with pytest.raises(ValueError, match="Unknown weapon_strategy"):
            reg.get_weapon_strategy(retired_bare)


def test_weapon_spec_resolution_and_validation() -> None:
    prof = {
        "weapon_spec": {
            "enabled": True,
            "length_m": 1.60,
            "grip_radius_m": 0.022,
            "grip_l_rest_offset_y": 0.24,
            "weapon_socket": "DEF-spear_root",
            "ctrl_weapon_bone": "CTRL-spear",
            "mch_grip_r_bone": "MCH-spear_r",
            "mch_grip_l_bone": "MCH-spear_l",
        }
    }
    ws = strat.resolve_weapon_spec(prof)
    assert ws.enabled is True
    assert math.isclose(ws.length_m, 1.60)
    assert math.isclose(ws.half_length_m, 0.80)
    assert math.isclose(ws.grip_radius_m, 0.022)
    assert math.isclose(ws.grip_l_rest_offset_y, 0.24)
    assert ws.rail_bounds_y == (-0.72, 0.72)  # Derived via Decimal ROUND_DOWN (1.60 * 0.45)
    assert ws.weapon_socket == "DEF-spear_root"
    assert ws.ctrl_weapon_bone == "CTRL-spear"

    # Omitted weapon_spec or omitted enabled defaults to unarmed (enabled=False, zero fabricated staff dimensions)
    ws_unarmed = strat.resolve_weapon_spec({})
    assert ws_unarmed.enabled is False
    assert ws_unarmed.length_m is None
    assert ws_unarmed.grip_radius_m is None
    assert ws_unarmed.rail_bounds_y is None

    # Legacy weapon_bone must fail closed (direct contract switch)
    with pytest.raises(ValueError, match="weapon_socket"):
        strat.resolve_weapon_spec({"weapon_spec": {"weapon_bone": "DEF-weapon_root"}})

    # Sole read path: engine_contract.weapon_socket is passthrough metadata and does not enable or override weapon_spec
    ws_ec_only = strat.resolve_weapon_spec({"engine_contract": {"weapon_socket": "DEF-ignored_ec"}})
    assert ws_ec_only.enabled is False
    assert ws_ec_only.weapon_socket == "DEF-weapon_root"

    # Defensive validation: non-dict weapon_spec, whitespace strip, empty bone name fails closed on armed specs
    with pytest.raises(ValueError, match="dict"):
        strat.resolve_weapon_spec({"weapon_spec": "invalid"})
    armed_base = {"enabled": True, "length_m": 1.60, "grip_radius_m": 0.022, "grip_l_rest_offset_y": 0.24}
    assert strat.resolve_weapon_spec({"weapon_spec": {**armed_base, "weapon_socket": " DEF-axe "}}).weapon_socket == "DEF-axe"
    with pytest.raises(ValueError, match="weapon_socket"):
        strat.resolve_weapon_spec({"weapon_spec": {**armed_base, "weapon_socket": "   "}})

    # Missing required instance dimensions on armed spec fail closed (no 2.14 / 0.019 / 0.28 fallback)
    for req_k in ("length_m", "grip_radius_m", "grip_l_rest_offset_y"):
        missing = {k: v for k, v in armed_base.items() if k != req_k}
        with pytest.raises(ValueError, match=req_k):
            strat.resolve_weapon_spec({"weapon_spec": missing})

    for bad_override in (
        {"length_m": True},
        {"length_m": float("nan")},
        {"length_m": 0.0},
        {"grip_radius_m": True},
        {"grip_radius_m": float("inf")},
        {"grip_radius_m": -0.01},
        {"grip_l_rest_offset_y": float("nan")},
        {"rail_bounds_y": [-0.5, 0.5], "rail_slide_ratio": 0.45},
    ):
        with pytest.raises(ValueError):
            strat.resolve_weapon_spec({"weapon_spec": {**armed_base, **bad_override}})


def test_quality_gate_presets_and_inline_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = strat.create_default_registry()
    assert reg.list_quality_gate_contracts() == ("unarmed", "weapon_carry", "weapon_2hand")
    assert set(reg.list_quality_gate_contracts()) == set(strat.BUILTIN_QUALITY_GATE_CONTRACTS)

    unarmed = reg.resolve_quality_gate_contract("unarmed")
    assert isinstance(unarmed, strat.QualityGateContract)
    assert unarmed.require_weapon is False
    assert unarmed.weapon_hands == "none"

    carry = reg.resolve_quality_gate_contract("weapon_carry")
    assert carry.require_weapon is True
    assert carry.weapon_hands == "R"

    w2h = reg.resolve_quality_gate_contract("weapon_2hand")
    assert w2h.require_weapon is True
    assert w2h.weapon_hands == "both"

    # Retired concrete combat names fail closed unless loaded via --contract-pack or '<pack.json>#<name>'
    for retired_name in ("single_hand_carry", "linear_thrust", "horizontal_sweep"):
        with pytest.raises(ValueError, match="Unknown quality_gate"):
            reg.resolve_quality_gate_contract(retired_name)

    # External JSON contract pack via '<pack.json>#<name>' and inline override dict
    pack_ref = "configs/examples/action_presets/combat_quality_gates.example.json#horizontal_sweep"
    custom = reg.resolve_quality_gate_contract({"preset": pack_ref, "min_sweep_az_deg": 110.0, "max_wb_deg": 35.0})
    assert custom.min_sweep_az_deg == 110.0
    assert custom.max_wb_deg == 35.0
    assert custom.min_peak_angvel_dps == 220.0

    # External single-contract JSON file loaded directly via path
    single_json = tmp_path / "boss_cleave.json"
    single_json.write_text(
        json.dumps({"require_weapon": True, "weapon_hands": "both", "max_wb_deg": 38.0, "max_ge_cm": 1.4}),
        encoding="utf-8",
    )
    single_c = reg.resolve_quality_gate_contract(str(single_json))
    assert single_c.name == "boss_cleave"
    assert single_c.max_wb_deg == 38.0

    # External pack loaded via create_default_registry(contract_packs=[...])
    reg_with_pack = strat.create_default_registry(
        contract_packs=["configs/examples/action_presets/combat_quality_gates.example.json"]
    )
    thrust = reg_with_pack.resolve_quality_gate_contract("linear_thrust")
    assert thrust.max_active_elev_deg == 25.0

    inline_only = reg.resolve_quality_gate_contract({"name": "inline_custom", "max_wb_deg": 40.0, "require_weapon": False})
    assert inline_only.name == "inline_custom"
    assert inline_only.max_wb_deg == 40.0
    assert inline_only.require_weapon is False

    with pytest.raises(ValueError, match="Unknown quality_gate"):
        reg.resolve_quality_gate_contract("nonexistent_contract")

    # P1-4: base_dir (recipe_dir) takes precedence over CWD for relative quality_gate paths
    cwd_dir = tmp_path / "cwd_sim"
    rec_dir = tmp_path / "rec_sim"
    cwd_dir.mkdir()
    rec_dir.mkdir()
    (cwd_dir / "c.json").write_text(json.dumps({"name": "from_cwd", "max_wb_deg": 11.0}), encoding="utf-8")
    (rec_dir / "c.json").write_text(json.dumps({"name": "from_rec", "max_wb_deg": 22.0}), encoding="utf-8")
    monkeypatch.chdir(cwd_dir)
    resolved_rec = reg.resolve_quality_gate_contract("c.json", base_dir=rec_dir)
    assert resolved_rec.name == "from_rec" and resolved_rec.max_wb_deg == 22.0
    resolved_cwd = reg.resolve_quality_gate_contract("c.json", base_dir=None)
    assert resolved_cwd.name == "from_cwd" and resolved_cwd.max_wb_deg == 11.0

    # P2-2: inline dict without "preset" inherits mode-aware default_contract (unarmed / weapon_carry L)
    unarmed_override = reg.resolve_quality_gate_contract(
        {"max_wb_deg": 45.0},
        default_contract=strat.default_quality_gate_contract_for_arm_mode("fk"),
    )
    assert unarmed_override.require_weapon is False
    assert unarmed_override.weapon_hands == "none"
    assert unarmed_override.max_wb_deg == 45.0

    carry_l_override = reg.resolve_quality_gate_contract(
        {"max_wb_deg": 50.0},
        default_contract=strat.default_quality_gate_contract_for_arm_mode("weapon-carry", carry_hand="L"),
    )
    assert carry_l_override.require_weapon is True
    assert carry_l_override.weapon_hands == "L"
    assert carry_l_override.max_wb_deg == 50.0

    # P2-4: register_quality_gate_contract supports external JSON path in `preset`
    reg.register_quality_gate_contract(
        "game:custom_sweep",
        {"preset": pack_ref, "min_sweep_az_deg": 125.0},
    )
    assert reg.resolve_quality_gate_contract("game:custom_sweep").min_sweep_az_deg == 125.0
    assert reg.resolve_quality_gate_contract("game:custom_sweep").min_peak_angvel_dps == 220.0


def test_plugin_loader_injects_custom_strategy_modifier_and_contract(tmp_path: Path) -> None:
    plugin_file = tmp_path / "downstream_game_plugin.py"
    plugin_file.write_text(
        """
import numpy as np
import retarget_strategies as strat

def _fixed_forward_strategy(kin, cfg, weapon_spec):
    T = kin.num_frames
    dirs = np.tile(np.array([0.0, -1.0, 0.0]), (T, 1))
    seps = np.full(T, 0.35)
    pr = np.tile(np.array([-0.6, 0.3, -0.7]), (T, 1))
    pl = np.tile(np.array([+0.6, 0.3, -0.7]), (T, 1))
    cf = np.tile(np.array([0.0, -1.0, 0.0]), (T, 1))
    return strat.WeaponTrajectoryPlan(dirs=dirs, seps=seps, poles_r=pr, poles_l=pl, chest_fwds=cf, anchor_mode="wrist_r")

def _custom_mod(arm, ctx):
    return ctx["frame"]

def register(registry):
    registry.register_weapon_strategy("game:fixed_forward", _fixed_forward_strategy)
    registry.register_posture_modifier("game:custom_mod", _custom_mod)
    registry.register_quality_gate_contract("game:boss_cleave", {"min_sweep_az_deg": 90.0, "max_active_elev_deg": 45.0})
""",
        encoding="utf-8",
    )

    reg = strat.create_default_registry(plugins=[plugin_file])
    plan = reg.get_weapon_strategy("game:fixed_forward")(_make_sample_kinematics(10), {}, strat.WeaponSpec())
    assert plan.dirs.shape == (10, 3)
    assert np.allclose(plan.dirs[0], [0.0, -1.0, 0.0])

    mods = strat.resolve_posture_modifiers({"posture_modifiers": ["weapon_floor_clamp", "game:custom_mod"]}, reg)
    assert mods == ["weapon_floor_clamp", "game:custom_mod"]

    c = reg.resolve_quality_gate_contract("game:boss_cleave")
    assert isinstance(c, strat.QualityGateContract)
    assert c.min_sweep_az_deg == 90.0
    assert c.max_active_elev_deg == 45.0

    # Custom strategy, posture modifier & QualityGateContract all validate cleanly inside retarget_fbx ActionRecipe!
    norm = rfbx.validate_clip_config(
        {
            "fbx": "slash.fbx",
            "arm_mode": "weapon-2hand",
            "weapon_strategy": "game:fixed_forward",
            "posture_modifiers": ["weapon_floor_clamp", "game:custom_mod"],
            "quality_gate": "game:boss_cleave",
        },
        registry=reg,
    )
    assert norm["weapon_strategy"] == "game:fixed_forward"
    assert norm["posture_modifiers"] == ["weapon_floor_clamp", "game:custom_mod"]
    assert "clamp_weapon_floor" not in norm

    with pytest.raises(ValueError, match="Unknown posture_modifier"):
        rfbx.validate_clip_config({"fbx": "slash.fbx", "posture_modifiers": ["nonexistent_mod"]}, registry=reg)
    with pytest.raises(ValueError, match="Unknown quality_gate"):
        rfbx.validate_clip_config({"fbx": "slash.fbx", "quality_gate": "nonexistent_contract"}, registry=reg)


def test_plugin_loader_supports_future_annotations_dataclass_and_deduplicates(tmp_path: Path) -> None:
    plugin_file = tmp_path / "dc_plugin.py"
    plugin_file.write_text(
        """from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import retarget_strategies as strat

@dataclass
class CustomCfg:
    sep: float = 0.36

def _dc_strategy(kin, cfg, weapon_spec):
    T = kin.num_frames
    cc = CustomCfg()
    return strat.WeaponTrajectoryPlan(
        dirs=np.tile(np.array([0.0, -1.0, 0.0]), (T, 1)),
        seps=np.full(T, cc.sep),
        poles_r=np.tile(np.array([-0.6, 0.3, -0.7]), (T, 1)),
        poles_l=np.tile(np.array([+0.6, 0.3, -0.7]), (T, 1)),
        chest_fwds=np.tile(np.array([0.0, -1.0, 0.0]), (T, 1)),
        anchor_mode="wrist_r",
    )

def register(registry):
    registry.register_weapon_strategy("dc:strat", _dc_strategy)
""",
        encoding="utf-8",
    )
    # Passing the same plugin path twice must deduplicate cleanly instead of failing on duplicate key
    reg = strat.create_default_registry(plugins=[plugin_file, plugin_file])
    plan = reg.get_weapon_strategy("dc:strat")(_make_sample_kinematics(6), {}, strat.WeaponSpec())
    strat.validate_weapon_trajectory_plan(plan, 6, strategy_name="dc:strat")
    assert np.allclose(plan.seps, 0.36)


def test_validate_weapon_trajectory_plan_fails_fast_on_malformed_outputs() -> None:
    with pytest.raises(TypeError, match="WeaponTrajectoryPlan"):
        strat.validate_weapon_trajectory_plan({"dirs": []}, 4, strategy_name="bad_type")

    good = strat.WeaponTrajectoryPlan(
        dirs=np.tile(np.array([0.0, -1.0, 0.0]), (4, 1)),
        seps=np.full(4, 0.32),
        poles_r=np.tile(np.array([-0.6, 0.3, -0.7]), (4, 1)),
        poles_l=np.tile(np.array([+0.6, 0.3, -0.7]), (4, 1)),
        chest_fwds=np.tile(np.array([0.0, -1.0, 0.0]), (4, 1)),
    )
    strat.validate_weapon_trajectory_plan(good, 4, strategy_name="good")

    with pytest.raises(ValueError, match="shape"):
        strat.validate_weapon_trajectory_plan(good, 8, strategy_name="wrong_len")

    bad_custom = strat.WeaponTrajectoryPlan(
        dirs=good.dirs,
        seps=good.seps,
        poles_r=good.poles_r,
        poles_l=good.poles_l,
        chest_fwds=good.chest_fwds,
        anchor_mode="custom",
        custom_anchors=None,
    )
    with pytest.raises(ValueError, match="custom_anchors"):
        strat.validate_weapon_trajectory_plan(bad_custom, 4, strategy_name="bad_custom")


def test_plugin_loader_fails_fast_on_missing_or_invalid_plugin(tmp_path: Path) -> None:
    reg = strat.create_default_registry()
    with pytest.raises(FileNotFoundError):
        reg.load_plugin(tmp_path / "missing_plugin.py")

    bad_plugin = tmp_path / "no_register.py"
    bad_plugin.write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="register"):
        reg.load_plugin(bad_plugin)


def test_clamp_weapon_axis_floor_np_prevents_tip_penetration() -> None:
    anchor = np.array([0.0, 0.0, 0.85])
    steep_down = np.array([0.0, -0.5, -0.8660254])
    clamped = strat.clamp_weapon_axis_floor_np(anchor, steep_down, rail_pos=-0.35, half_weapon_len=1.07, z_tip_min=0.03)
    assert math.isclose(float(np.linalg.norm(clamped)), 1.0, abs_tol=1e-6)
    z_fwd = anchor[2] + (1.07 - (-0.35)) * clamped[2]
    z_bck = anchor[2] + (-1.07 - (-0.35)) * clamped[2]
    assert min(z_fwd, z_bck) >= 0.029


def test_carry_weapon_frame_yaw_pitch_roll_orthonormality_and_validation() -> None:
    # 0 yaw / +20 pitch / 0 roll along Blender forward (-Y)
    s_ax, x_st, z_st, palm_r = strat.compute_carry_weapon_frame(
        np.array([0.0, -1.0, 0.0]), yaw_deg=0.0, pitch_deg=20.0, roll_deg=0.0, carry_hand="R"
    )
    assert np.allclose(s_ax, [0.0, -math.cos(math.radians(20.0)), math.sin(math.radians(20.0))], atol=1e-6)
    R0 = np.column_stack([x_st, s_ax, z_st])
    assert np.allclose(R0.T @ R0, np.eye(3), atol=1e-6)
    assert math.isclose(float(np.linalg.det(R0)), 1.0, abs_tol=1e-6)
    assert palm_r[0] > 0.8  # R hand neutral palm faces inward (+X)

    # +90 deg axial roll around weapon +Y shaft rotates x_st -> -z_0 and z_st -> +x_0 (det=+1)
    s90, x90, z90, palm90 = strat.compute_carry_weapon_frame(
        np.array([0.0, -1.0, 0.0]), yaw_deg=0.0, pitch_deg=0.0, roll_deg=90.0, carry_hand="R"
    )
    assert np.allclose(s90, [0.0, -1.0, 0.0], atol=1e-6)
    assert np.allclose(x90, [0.0, 0.0, -1.0], atol=1e-6)
    assert np.allclose(z90, [-1.0, 0.0, 0.0], atol=1e-6)
    assert math.isclose(float(np.linalg.det(np.column_stack([x90, s90, z90]))), 1.0, abs_tol=1e-6)
    assert palm90[2] > 0.8  # Rolled +90 deg shifts R palm upward (+Z)

    # Left hand carry mirrors inward palm polarity (-X) & handles vertical (+90 pitch) without singularity
    s_up, x_up, z_up, palm_l = strat.compute_carry_weapon_frame(
        np.array([0.0, -1.0, 0.0]), yaw_deg=0.0, pitch_deg=90.0, roll_deg=0.0, carry_hand="L"
    )
    assert np.allclose(s_up, [0.0, 0.0, 1.0], atol=1e-6)
    assert math.isclose(float(np.linalg.det(np.column_stack([x_up, s_up, z_up]))), 1.0, abs_tol=1e-6)
    assert math.isclose(float(np.linalg.norm(palm_l)), 1.0, abs_tol=1e-6)

    # REV-2 continuity guard: smooth basis across BOTH upward (+66->+68) AND downward (-66->-68) pole thresholds
    # and across non-zero yaw (yaw=90, pitch=70)
    for p_lo, p_hi in ((66.0, 68.0), (-66.0, -68.0)):
        for yaw_test in (0.0, 90.0, 180.0):
            _, x1, z1, _ = strat.compute_carry_weapon_frame(
                np.array([0.0, -1.0, 0.0]), yaw_deg=yaw_test, pitch_deg=p_lo, roll_deg=0.0, carry_hand="R"
            )
            _, x2, z2, _ = strat.compute_carry_weapon_frame(
                np.array([0.0, -1.0, 0.0]), yaw_deg=yaw_test, pitch_deg=p_hi, roll_deg=0.0, carry_hand="R"
            )
            assert float(np.dot(x1, x2)) > 0.99, f"180-deg flip at yaw={yaw_test}, pitch {p_lo}->{p_hi}"
            assert float(np.dot(z1, z2)) > 0.99, f"z flip at yaw={yaw_test}, pitch {p_lo}->{p_hi}"

    # Recipe validation accepts finite carry angles + non-negative lateral clearance, rejects invalid values
    reg = strat.create_default_registry()
    ok = strat.validate_action_recipe(
        {
            "fbx": "walk.fbx",
            "arm_mode": "weapon-carry",
            "carry_yaw_deg": 0.0,
            "carry_pitch_deg": 18.0,
            "carry_roll_deg": -15.0,
            "carry_min_lateral_m": 0.32,
        },
        solver="fbx",
        registry=reg,
    )
    assert ok["carry_yaw_deg"] == 0.0
    assert ok["carry_pitch_deg"] == 18.0
    assert ok["carry_roll_deg"] == -15.0
    assert ok["carry_min_lateral_m"] == 0.32

    for bad_key in ("carry_yaw_deg", "carry_pitch_deg", "carry_roll_deg"):
        for bad_val in (True, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=bad_key):
                strat.validate_action_recipe({"fbx": "walk.fbx", bad_key: bad_val}, solver="fbx", registry=reg)
    for bad_lat in (True, -0.05, float("nan")):
        with pytest.raises(ValueError, match="carry_min_lateral_m"):
            strat.validate_action_recipe({"fbx": "walk.fbx", "carry_min_lateral_m": bad_lat}, solver="fbx", registry=reg)


def test_showcase_example_recipes_conform_to_ubiquitous_language() -> None:
    reg = strat.create_default_registry(plugins=[REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"])
    for ex_ik in ("thrust_leap_slam.json", "thrust_leap_slam_gem_soma.json"):
        showcase = json.loads((REPO_ROOT / "configs" / "examples" / ex_ik).read_text(encoding="utf-8"))
        assert len(showcase) == 2
        for item in showcase:
            assert "weapon_mode" not in item
            validated = strat.validate_action_recipe(item, solver="motion", registry=reg)
            assert validated["arm_mode"] in strat.VALID_ARM_MODES

    for ex_name in ("fbx_locomotion_combat.example.json", "fbx_locomotion_showcase.json"):
        fbx_ex = json.loads((REPO_ROOT / "configs" / "examples" / ex_name).read_text(encoding="utf-8"))
        assert len(fbx_ex) >= 3
        for item in fbx_ex:
            assert "weapon_axis_source" not in item
            rfbx.validate_clip_config(item, registry=reg)

    # Verify all bundled RigProfiles conform to BYORig#33 22-bone contract (zero smpl_to_ctrl / weapon_bone)
    expected_ctrl_keys = [
        "hips", "spine.001", "spine.002", "spine.003", "neck", "head",
        "clavicle.L", "upper_arm.L", "forearm.L", "hand.L",
        "clavicle.R", "upper_arm.R", "forearm.R", "hand.R",
        "thigh.L", "shin.L", "foot.L", "toe.L",
        "thigh.R", "shin.R", "foot.R", "toe.R",
    ]
    expected_def_keys = [
        "root", "hips", "chest",
        "clavicle.L", "upper_arm.L", "forearm.L", "hand.L",
        "clavicle.R", "upper_arm.R", "forearm.R", "hand.R",
        "thigh.L", "shin.L", "foot.L",
        "thigh.R", "shin.R", "foot.R",
    ]
    optional_def_keys = {"toe.L", "toe.R"}
    templates_dir = REPO_ROOT / "configs" / "rig_profiles"
    examples_dir = REPO_ROOT / "configs" / "examples" / "rig_profiles"
    bundled_profiles = sorted(templates_dir.glob("*.json")) + sorted(examples_dir.glob("*.json"))
    assert len(bundled_profiles) == 5
    for prof_path in bundled_profiles:
        prof_name = prof_path.name
        p_data = json.loads(prof_path.read_text(encoding="utf-8"))
        prof_obj = strat.validate_rig_profile_contract(p_data, source=prof_name)
        assert "smpl_to_ctrl" not in p_data
        assert list(p_data["ctrl_bones"].keys()) == expected_ctrl_keys
        actual_def_keys = list(p_data["def_bones"].keys())
        assert [k for k in actual_def_keys if k not in optional_def_keys] == expected_def_keys
        assert set(actual_def_keys) <= (set(expected_def_keys) | optional_def_keys)
        assert "body_ctrl" in p_data["ctrl_prefixes"]
        if prof_name == "biped_mixamo.json":
            # Standard Mixamo has no separate Root bone; root_ctrl must NOT alias hips
            assert not p_data.get("root_ctrl")
            assert "engine_contract" in p_data
            assert prof_obj.resolve_def_bone("toe.L") == "mixamorig:LeftToeBase"
            assert prof_obj.resolve_def_bone("toe.R") == "mixamorig:RightToeBase"
        else:
            assert p_data.get("root_ctrl")
            assert p_data["root_ctrl"] != p_data["ctrl_bones"]["hips"]
        if prof_name == "biped_byorig.json":
            assert prof_obj.resolve_def_bone("toe.L") == "DEF-toe.L"
            assert prof_obj.resolve_def_bone("toe.R") == "DEF-toe.R"
        if prof_path.parent == templates_dir:
            # Generic templates under configs/rig_profiles/ are strictly unarmed
            assert strat.resolve_weapon_spec(p_data).enabled is False
        else:
            assert "weapon_bone" not in p_data["weapon_spec"]
            assert strat.resolve_weapon_spec(p_data).enabled is True
            assert strat.resolve_weapon_spec(p_data).weapon_socket == "DEF-weapon_root"
        if prof_name in ("biped_byorig.json", "biped_byorig_staff.example.json"):
            assert strat.resolve_clavicle_auto_bones(p_data) == {
                "L": "MCH-clavicle_auto.L",
                "R": "MCH-clavicle_auto.R",
            }
        else:
            assert "clavicle_auto_bones" not in p_data
            assert strat.resolve_clavicle_auto_bones(p_data) == {}

    # Fail-closed RigProfile contract validation: legacy smpl_to_ctrl, weapon_bone, non-dict / empty values, partial clavicle_auto_bones
    with pytest.raises(ValueError, match="smpl_to_ctrl"):
        strat.validate_rig_profile_contract({"name": "legacy", "smpl_to_ctrl": {"0": "CTRL-hips"}})
    with pytest.raises(ValueError, match="weapon_socket"):
        strat.validate_rig_profile_contract({"weapon_spec": {"weapon_bone": "DEF-weapon_root"}})
    for bad_prof in (
        {"ctrl_bones": ["CTRL-hips"]},
        {"def_bones": "DEF-hips"},
        {"ctrl_prefixes": ["CTRL-"]},
        {"engine_contract": "invalid"},
        {"root_ctrl": 123},
        {"ctrl_bones": {"hips": None}},
        {"ctrl_bones": {"hips": 123}},
        {"ctrl_bones": {"hips": ""}},
        {"ctrl_bones": {"hips": "   "}},
        {"def_bones": {"clavicle.L": None}},
        {"def_bones": {"clavicle.L": "  "}},
        {"ctrl_prefixes": {"body_ctrl": 42}},
        {"engine_contract": {"def_prefix": 99}},
    ):
        with pytest.raises(ValueError):
            strat.validate_rig_profile_contract(bad_prof)
    for bad_clav in (
        ["MCH-clavicle_auto.L", "MCH-clavicle_auto.R"],
        {"C": "MCH-clavicle_auto.C"},
        {"L": "", "R": "MCH-clavicle_auto.R"},
        {"L": "   ", "R": "MCH-clavicle_auto.R"},
        {"L": "MCH-clavicle_auto.L"},
        {"R": "MCH-clavicle_auto.R"},
    ):
        with pytest.raises(ValueError, match="clavicle_auto_bones"):
            strat.validate_rig_profile_contract({"clavicle_auto_bones": bad_clav})
    assert strat.resolve_clavicle_auto_bones({"clavicle_auto_bones": {}}) == {}
    assert strat.resolve_clavicle_auto_bones(
        {"clavicle_auto_bones": {"L": " MCH-auto.L ", "R": "\tMCH-auto.R\n"}}
    ) == {"L": "MCH-auto.L", "R": "MCH-auto.R"}
    assert strat.resolve_clavicle_ctrl_bones(
        {"ctrl_bones": {"clavicle.L": " c_clav.l ", "clavicle.R": "c_clav.r"}}
    ) == {"L": "c_clav.l", "R": "c_clav.r"}
    assert strat.resolve_clavicle_ctrl_bones({"ctrl_prefixes": {"body_ctrl": ""}}) == {
        "L": "clavicle.L",
        "R": "clavicle.R",
    }
    assert strat.resolve_clavicle_ctrl_bones({}) == {"L": "CTRL-clavicle.L", "R": "CTRL-clavicle.R"}
    assert strat.resolve_clavicle_def_bones(
        {"def_bones": {"clavicle.L": " d_clav.l ", "clavicle.R": "d_clav.r"}}
    ) == {"L": "d_clav.l", "R": "d_clav.r"}
    assert strat.resolve_clavicle_def_bones({"engine_contract": {"def_prefix": ""}}) == {
        "L": "clavicle.L",
        "R": "clavicle.R",
    }
    assert strat.resolve_clavicle_def_bones({}) == {"L": "DEF-clavicle.L", "R": "DEF-clavicle.R"}


def test_testrig54_profile_strict_subset_of_byorig64() -> None:
    """TestRig54 (`testrig54_staff.example.json`) must match BYORig64 (`biped_byorig_staff.example.json`) on all shared contract keys."""
    byorig_p = json.loads(
        (REPO_ROOT / "configs" / "examples" / "rig_profiles" / "biped_byorig_staff.example.json").read_text(encoding="utf-8")
    )
    testrig_p = json.loads(
        (REPO_ROOT / "configs" / "examples" / "rig_profiles" / "testrig54_staff.example.json").read_text(encoding="utf-8")
    )
    shared_contract_keys = (
        "archetype",
        "armature_name",
        "weapon_mesh_name",
        "character_mesh_prefix",
        "root_ctrl",
        "footwear_meshes",
        "ctrl_prefixes",
        "weapon_spec",
        "ctrl_bones",
        "def_bones",
        "engine_contract",
    )
    for k in shared_contract_keys:
        assert testrig_p[k] == byorig_p[k], f"TestRig54 vs BYORig64 RigProfile drift on key {k!r}"
    assert set(byorig_p.keys()) - set(testrig_p.keys()) == {"clavicle_auto_bones"}
    assert set(testrig_p.keys()) - set(byorig_p.keys()) == set()


def test_unified_validate_action_recipe_legacy_typo_modifiers_metadata_and_quality_gate_strict() -> None:
    reg = strat.create_default_registry()

    # REV-1 regression guard: omitted front_hand MUST default to "L" on both motion and fbx
    default_ik = strat.validate_action_recipe({"action": "a", "npz": "x.npz"}, solver="motion", registry=reg)
    assert default_ik["front_hand"] == "L"
    default_fbx = strat.validate_action_recipe({"fbx": "x.fbx"}, solver="fbx", registry=reg)
    assert default_fbx["front_hand"] == "L"

    # REV-4 defensive checks: float target_frames, bool/NaN fps_out & smooth_sigma
    with pytest.raises(ValueError, match="target_frames"):
        strat.validate_action_recipe({"action": "a", "npz": "x.npz", "target_frames": 25.9}, solver="motion", registry=reg)
    for bad_fps in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fps_out"):
            strat.validate_action_recipe({"fbx": "x.fbx", "fps_out": bad_fps}, solver="fbx", registry=reg)
    for bad_sig in (True, float("nan"), -0.1):
        with pytest.raises(ValueError, match="smooth_sigma"):
            strat.validate_action_recipe(
                {"action": "a", "npz": "x.npz", "denoise_mode": "fixed", "smooth_sigma": bad_sig},
                solver="motion",
                registry=reg,
            )

    # REV-2 (PR #41): mismatched denoise parameters must fail closed instead of silently no-oping
    with pytest.raises(ValueError, match="smooth_sigma"):
        strat.validate_action_recipe({"action": "a", "npz": "x.npz", "smooth_sigma": 0.9}, solver="motion", registry=reg)
    with pytest.raises(ValueError, match="smooth_sigma"):
        strat.validate_action_recipe(
            {"action": "a", "npz": "x.npz", "denoise_mode": "adaptive", "smooth_sigma": 0.0},
            solver="motion",
            registry=reg,
        )
    with pytest.raises(ValueError, match="denoise_tau_still_s"):
        strat.validate_action_recipe(
            {"action": "a", "npz": "x.npz", "denoise_mode": "fixed", "denoise_tau_still_s": 0.08},
            solver="motion",
            registry=reg,
        )

    # Valid motion recipe with non-functional metadata annotations (core built-ins only)
    ok_ik = strat.validate_action_recipe(
        {
            "action": "staff_thrust",
            "npz": "clip.npz",
            "weapon_strategy": "planar_fit",
            "clavicle_mode": "ik_elevate",
            "posture_modifiers": ["head_forward_gaze", "weapon_floor_clamp"],
            "timing_knots": [[0.0, 0.0], [0.5, 0.7], [1.0, 1.0]],
            "notes": "tuning run",
            "status": "production",
            "tuning_notes": "verified",
            "_meta": {"author": "ci"},
        },
        solver="motion",
        registry=reg,
    )
    assert ok_ik["arm_mode"] == "weapon-2hand"
    assert ok_ik["clavicle_mode"] == "ik_elevate"

    # Legacy keys must fail closed with migration hint
    for bad_key in (
        "weapon_mode",
        "axis_source",
        "staff_chest_angle_deg",
        "staff_elev_deg",
        "stabilize_clavicles",
        "retarget_clavicles",
        "overhead_cleave_align",
        "head_forward_align",
    ):
        with pytest.raises(ValueError, match="Deprecated legacy"):
            strat.validate_action_recipe({"action": "a", "npz": "x.npz", bad_key: 1}, solver="motion", registry=reg)

    # Unknown typo keys must fail closed
    with pytest.raises(ValueError, match="Unknown or unsupported"):
        strat.validate_action_recipe({"action": "a", "npz": "x.npz", "weapn_strategy": "planar_fit"}, solver="motion", registry=reg)
    with pytest.raises(ValueError, match="Unknown or unsupported"):
        strat.validate_action_recipe({"fbx": "a.fbx", "typo_field": 123}, solver="fbx", registry=reg)

    # Legacy posture_modifier 'clavicle_shrug' fails closed across BOTH solvers
    with pytest.raises(ValueError, match="clavicle_mode"):
        strat.validate_action_recipe(
            {"action": "a", "npz": "x.npz", "posture_modifiers": ["clavicle_shrug"]},
            solver="motion",
            registry=reg,
        )
    with pytest.raises(ValueError, match="clavicle_mode"):
        strat.validate_action_recipe(
            {"fbx": "a.fbx", "posture_modifiers": ["clavicle_shrug"]},
            solver="fbx",
            registry=reg,
        )
    # Issue #56: overhead_torso_align is no longer a core built-in; fails closed on BOTH solvers without plugin
    for bad_solver, base_rec in (("motion", {"action": "a", "npz": "x.npz"}), ("fbx", {"fbx": "a.fbx"})):
        with pytest.raises(ValueError, match="Unknown posture_modifier='overhead_torso_align'"):
            strat.validate_action_recipe(
                {**base_rec, "posture_modifiers": ["overhead_torso_align"]},
                solver=bad_solver,
                registry=reg,
            )
    ok_fbx = strat.validate_action_recipe(
        {
            "fbx": "sweep.fbx",
            "arm_mode": "weapon-2hand",
            "weapon_strategy": "wrist_diff",
            "timing_knots": [[0.0, 0.0], [0.55, 0.92], [1.0, 1.0]],
            "posture_modifiers": ["head_forward_gaze", "weapon_floor_clamp"],
            "notes": "heavy sweep charge curve",
        },
        solver="fbx",
        registry=reg,
    )
    assert ok_fbx["action"] == "sweep"

    # enforce_quality_gate_strict raises SystemExit(1) when strict=True and failed list is non-empty
    strat.enforce_quality_gate_strict([], strict=True)
    strat.enforce_quality_gate_strict(["bad_clip"], strict=False)
    with pytest.raises(SystemExit) as exc_info:
        strat.enforce_quality_gate_strict(["bad_clip"], strict=True)
    assert exc_info.value.code == 1


def test_fuse_body_hands_cli_canonical_flags_and_legacy_rejected() -> None:
    import fuse_body_hands as fbh

    ap = fbh.build_arg_parser()
    a_generic = ap.parse_args(["--body-npz", "body.npz", "--hands-npz", "hands.npz", "--out-npz", "out.npz"])
    assert a_generic.body_npz == "body.npz"
    assert a_generic.hands_npz == "hands.npz"
    assert a_generic.out_npz == "out.npz"

    with pytest.raises(SystemExit) as exc_legacy:
        ap.parse_args(["--flowhmr-fk", "fk.npz", "--wilor-fullbody", "w.npz", "--out-npz", "o.npz"])
    assert exc_legacy.value.code == 2


def test_declarative_anchor_mode_validation_and_plan_override() -> None:
    reg = strat.create_default_registry()

    # Both motion and fbx accept all declarative anchor_modes (and strip whitespace)
    for am in strat.VALID_RECIPE_ANCHOR_MODES:
        ok_ik = strat.validate_action_recipe(
            {"action": "thrust", "npz": "clip.npz", "weapon_strategy": "planar_fit", "anchor_mode": f" {am} "},
            solver="motion",
            registry=reg,
        )
        assert ok_ik["anchor_mode"] == am
        ok_fbx = strat.validate_action_recipe(
            {"fbx": "thrust.fbx", "arm_mode": "weapon-2hand", "weapon_strategy": "planar_fit", "anchor_mode": am},
            solver="fbx",
            registry=reg,
        )
        assert ok_fbx["anchor_mode"] == am

    # Invalid values (including plugin-only "custom", empty, None, non-string, typo) fail closed
    for bad_am in ("custom", "", "  ", None, 123, "wrist_left"):
        with pytest.raises(ValueError, match="anchor_mode"):
            strat.validate_action_recipe(
                {"action": "thrust", "npz": "clip.npz", "arm_mode": "weapon-2hand", "anchor_mode": bad_am},
                solver="motion",
                registry=reg,
            )
        with pytest.raises(ValueError, match="anchor_mode"):
            strat.validate_action_recipe(
                {"fbx": "thrust.fbx", "arm_mode": "weapon-2hand", "anchor_mode": bad_am},
                solver="fbx",
                registry=reg,
            )

    # R2-2: anchor_mode fails closed when arm_mode != "weapon-2hand" (including FBX default arm_mode="fk")
    for non_2h in ("fk", "ik-hand", "weapon-carry"):
        with pytest.raises(ValueError, match="weapon-2hand"):
            strat.validate_action_recipe(
                {"action": "a", "npz": "clip.npz", "arm_mode": non_2h, "anchor_mode": "wrist_midpoint"},
                solver="motion",
                registry=reg,
            )
    with pytest.raises(ValueError, match="weapon-2hand"):
        strat.validate_action_recipe(
            {"fbx": "thrust.fbx", "anchor_mode": "wrist_midpoint"},
            solver="fbx",
            registry=reg,
        )

    # Plan validation rejects unknown anchor_mode; apply_recipe_plan_overrides updates plan declaratively
    kin = _make_sample_kinematics(12)
    spec = strat.WeaponSpec()
    plan = reg.get_weapon_strategy("planar_fit")(kin, {"front_hand": "R"}, spec)
    assert plan.anchor_mode == "wrist_r"
    strat.validate_weapon_trajectory_plan(plan, 12, strategy_name="planar_fit")

    # Omitted anchor_mode keeps strategy default untouched
    strat.apply_recipe_plan_overrides(plan, {"action": "a", "npz": "x.npz"})
    assert plan.anchor_mode == "wrist_r"

    # Explicit anchor_mode strips whitespace and overrides declaratively; overriding "custom" clears custom_anchors
    plan.anchor_mode = "custom"
    plan.custom_anchors = np.zeros((12, 3), dtype=np.float64)
    strat.apply_recipe_plan_overrides(plan, {"anchor_mode": " wrist_midpoint "})
    assert plan.anchor_mode == "wrist_midpoint"
    assert plan.custom_anchors is None

    # Unknown anchor_mode on WeaponTrajectoryPlan and None/custom in apply_recipe_plan_overrides fail closed
    plan.anchor_mode = "bogus_mode"
    with pytest.raises(ValueError, match="anchor_mode"):
        strat.validate_weapon_trajectory_plan(plan, 12, strategy_name="planar_fit")
    with pytest.raises(ValueError, match="anchor_mode"):
        strat.apply_recipe_plan_overrides(plan, {"anchor_mode": "custom"})
    with pytest.raises(ValueError, match="anchor_mode"):
        strat.apply_recipe_plan_overrides(plan, {"anchor_mode": None})


def test_clavicle_mode_recipe_validation() -> None:
    reg = strat.create_default_registry()

    # Default clavicle_mode is "rig_auto" across both solvers
    ik_def = strat.validate_action_recipe({"action": "a", "npz": "x.npz"}, solver="motion", registry=reg)
    fbx_def = strat.validate_action_recipe({"fbx": "x.fbx"}, solver="fbx", registry=reg)
    assert ik_def["clavicle_mode"] == "rig_auto"
    assert fbx_def["clavicle_mode"] == "rig_auto"
    assert "clavicle_gain" not in ik_def

    # All 3 clavicle modes validate across both solvers
    for mode in ("rig_auto", "ik_elevate", "source_2dof"):
        ik_ok = strat.validate_action_recipe(
            {"action": "a", "npz": "x.npz", "clavicle_mode": mode}, solver="motion", registry=reg
        )
        fbx_ok = strat.validate_action_recipe({"fbx": "x.fbx", "clavicle_mode": mode}, solver="fbx", registry=reg)
        assert ik_ok["clavicle_mode"] == mode
        assert fbx_ok["clavicle_mode"] == mode

    # source_2dof populates anatomical defaults and accepts valid custom bounds
    ik_s2 = strat.validate_action_recipe(
        {"action": "a", "npz": "x.npz", "clavicle_mode": "source_2dof"}, solver="motion", registry=reg
    )
    assert ik_s2["clavicle_gain"] == pytest.approx(0.5)
    assert ik_s2["clavicle_elev_limits_deg"] == [-6.0, 22.0]
    assert ik_s2["clavicle_protract_limits_deg"] == [-15.0, 20.0]

    ik_custom = strat.validate_action_recipe(
        {
            "action": "a",
            "npz": "x.npz",
            "clavicle_mode": "source_2dof",
            "clavicle_gain": 0.8,
            "clavicle_elev_limits_deg": [-10.0, 25.0],
            "clavicle_protract_limits_deg": [-12.0, 18.0],
        },
        solver="motion",
        registry=reg,
    )
    assert ik_custom["clavicle_gain"] == pytest.approx(0.8)
    assert ik_custom["clavicle_elev_limits_deg"] == [-10.0, 25.0]
    assert ik_custom["clavicle_protract_limits_deg"] == [-12.0, 18.0]

    # Tuning parameters fail closed under rig_auto and ik_elevate
    for mode in ("rig_auto", "ik_elevate"):
        for k, v in (
            ("clavicle_gain", 0.5),
            ("clavicle_elev_limits_deg", [-6.0, 22.0]),
            ("clavicle_protract_limits_deg", [-15.0, 20.0]),
        ):
            with pytest.raises(ValueError, match="source_2dof"):
                strat.validate_action_recipe(
                    {"action": "a", "npz": "x.npz", "clavicle_mode": mode, k: v},
                    solver="motion",
                    registry=reg,
                )

    # Invalid mode (including pre-v1.0 removed names "auto_rig" / "shrug") / gain / limits fail closed
    for bad_mode in ("", "raw_3dof", "auto_rig", "shrug", None, 123):
        with pytest.raises(ValueError, match="clavicle_mode"):
            strat.validate_action_recipe(
                {"action": "a", "npz": "x.npz", "clavicle_mode": bad_mode}, solver="motion", registry=reg
            )
    for bad_gain in (0.0, -0.5, 1.6, True, float("nan"), float("inf"), "0.5"):
        with pytest.raises(ValueError, match="clavicle_gain"):
            strat.validate_action_recipe(
                {"action": "a", "npz": "x.npz", "clavicle_mode": "source_2dof", "clavicle_gain": bad_gain},
                solver="motion",
                registry=reg,
            )
    for lim_key in ("clavicle_elev_limits_deg", "clavicle_protract_limits_deg"):
        for bad_lim in ([10.0], [10.0, 20.0, 30.0], [20.0, 10.0], [-95.0, 20.0], [-10.0, 95.0], [True, 10.0], [float("nan"), 10.0]):
            with pytest.raises(ValueError, match=lim_key):
                strat.validate_action_recipe(
                    {"action": "a", "npz": "x.npz", "clavicle_mode": "source_2dof", lim_key: bad_lim},
                    solver="motion",
                    registry=reg,
                )

    # Bundled example recipes validate cleanly with declarative clavicle_mode
    reg_polearm = strat.create_default_registry(
        plugins=[REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"]
    )
    expected_thrust_clav = {
        "thrust_leap_slam.json": "source_2dof",
        "thrust_leap_slam_gem_soma.json": "rig_auto",
    }
    for ex_name, exp_clav in expected_thrust_clav.items():
        entries = json.loads((REPO_ROOT / "configs" / "examples" / ex_name).read_text(encoding="utf-8"))
        validated = [strat.validate_action_recipe(e, solver="motion", registry=reg_polearm) for e in entries]
        assert validated[0]["clavicle_mode"] == exp_clav
        assert validated[1]["clavicle_mode"] == "ik_elevate"
        assert "clavicle_shrug" not in validated[1]["posture_modifiers"]

    # P2-6: quality_gate={'preset': bad} must fail closed for false/0/null/blank in inline resolution,
    # recipe validation, AND direct plugin registration (while absent 'preset' keeps default base).
    for bad_preset in (False, 0, None, "", "   "):
        with pytest.raises(ValueError, match="preset"):
            reg.resolve_quality_gate_contract({"preset": bad_preset}, default_name="weapon_2hand")
        with pytest.raises(ValueError, match="preset"):
            reg.register_quality_gate_contract("bad_plugin_contract", {"preset": bad_preset})
        with pytest.raises(ValueError, match="preset"):
            strat.validate_action_recipe(
                {"action": "a", "npz": "x.npz", "quality_gate": {"preset": bad_preset}},
                solver="motion",
                registry=reg,
            )
    reg.register_quality_gate_contract("valid_no_preset", {"max_wb_deg": 40.0})
    assert reg.resolve_quality_gate_contract("valid_no_preset").max_wb_deg == 40.0


def _rot_axis_angle_np(axis: tuple[float, float, float], deg: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    th = math.radians(deg)
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _measure_axial_twist_deg_np(R_swing: np.ndarray, u0: np.ndarray) -> float:
    """Decompose `R_swing` around `u0` via swing-twist: pure swing around axis perp to `u0` has 0° twist."""
    u1 = R_swing @ u0
    c = np.cross(u0, u1)
    d = float(np.dot(u0, u1))
    if np.linalg.norm(c) < 1e-12:
        R_pure_swing = np.eye(3)
    else:
        K = np.array([[0.0, -c[2], c[1]], [c[2], 0.0, -c[0]], [-c[1], c[0], 0.0]], dtype=np.float64)
        R_pure_swing = np.eye(3) + K + (K @ K) / (1.0 + d)
    R_twist = R_pure_swing.T @ R_swing
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_twist)) - 1.0)))
    return math.degrees(math.acos(tr))


def test_compute_clamped_clavicle_2dof_swing_np() -> None:
    I3 = np.eye(3, dtype=np.float64)

    for side in ("L", "R"):
        sgn = +1.0 if side == "L" else -1.0
        u0 = np.array([sgn, 0.0, 0.0], dtype=np.float64)

        # 1. Neutral T-pose -> identity
        R_neu = strat.compute_clamped_clavicle_2dof_swing_np(I3, I3, side)
        assert np.allclose(R_neu, I3, atol=1e-12)

        # 2. Pure axial twist (-59.6° SMPL-H collar twist or +120°) -> completely annihilated (exact I3)
        for twist_deg in (-59.6, +45.0, +120.0):
            R_tw = _rot_axis_angle_np((1.0, 0.0, 0.0), twist_deg)
            R_out = strat.compute_clamped_clavicle_2dof_swing_np(I3, R_tw, side, gain=1.0)
            assert np.allclose(R_out, I3, atol=1e-12)

        # 3. Pure elevation (+30° upward) with gain=0.5 -> +15° elevation, 0° twist
        R_elev30 = _rot_axis_angle_np((0.0, -1.0, 0.0), sgn * 30.0)
        R_out = strat.compute_clamped_clavicle_2dof_swing_np(I3, R_elev30, side, gain=0.5)
        assert np.allclose(R_out.T @ R_out, I3, atol=1e-10)
        assert np.linalg.det(R_out) == pytest.approx(1.0, abs=1e-10)
        u_out = R_out @ u0
        assert math.degrees(math.asin(float(u_out[2]))) == pytest.approx(15.0, abs=1e-6)
        assert abs(float(u_out[1])) < 1e-10
        assert _measure_axial_twist_deg_np(R_out, u0) < 1e-6

        # 4. Extreme elevation (+60°) & depression (-40°) clamp cleanly to [-6°, +22°]
        R_hi = _rot_axis_angle_np((0.0, -1.0, 0.0), sgn * 60.0)
        u_hi = strat.compute_clamped_clavicle_2dof_swing_np(I3, R_hi, side, gain=1.0) @ u0
        assert math.degrees(math.asin(float(u_hi[2]))) == pytest.approx(22.0, abs=1e-6)

        R_lo = _rot_axis_angle_np((0.0, -1.0, 0.0), sgn * -40.0)
        u_lo = strat.compute_clamped_clavicle_2dof_swing_np(I3, R_lo, side, gain=1.0) @ u0
        assert math.degrees(math.asin(float(u_lo[2]))) == pytest.approx(-6.0, abs=1e-6)

        # 5. Extreme protraction (+60° forward toward -Y) & retraction (-50° toward +Y) clamp to [-15°, +20°]
        R_pro = _rot_axis_angle_np((0.0, 0.0, 1.0), -sgn * 60.0)
        u_pro = strat.compute_clamped_clavicle_2dof_swing_np(I3, R_pro, side, gain=1.0) @ u0
        assert math.degrees(math.atan2(-float(u_pro[1]), sgn * float(u_pro[0]))) == pytest.approx(20.0, abs=1e-6)

        R_ret = _rot_axis_angle_np((0.0, 0.0, 1.0), sgn * 50.0)
        u_ret = strat.compute_clamped_clavicle_2dof_swing_np(I3, R_ret, side, gain=1.0) @ u0
        assert math.degrees(math.atan2(-float(u_ret[1]), sgn * float(u_ret[0]))) == pytest.approx(-15.0, abs=1e-6)

        # 6. Torso frame invariance + combined 2-DOF + -59.6° axial twist -> strictly 0° twist
        R_sp3 = _rot_axis_angle_np((0.2, 0.4, 0.9), 47.0)
        R_rel = (
            _rot_axis_angle_np((0.0, -1.0, 0.0), sgn * 24.0)
            @ _rot_axis_angle_np((0.0, 0.0, 1.0), -sgn * 18.0)
            @ _rot_axis_angle_np((1.0, 0.0, 0.0), -59.6)
        )
        R_from_world = strat.compute_clamped_clavicle_2dof_swing_np(R_sp3, R_sp3 @ R_rel, side, gain=0.6)
        R_from_local = strat.compute_clamped_clavicle_2dof_swing_np(I3, R_rel, side, gain=0.6)
        assert np.allclose(R_from_world, R_from_local, atol=1e-10)
        assert _measure_axial_twist_deg_np(R_from_world, u0) < 1e-6

    # Scale invariance (REV-1): cm-scaled (0.01) source matrices produce identical swing to unit SO(3)
    R_e30 = _rot_axis_angle_np((0.0, -1.0, 0.0), 30.0)
    R_unit = strat.compute_clamped_clavicle_2dof_swing_np(I3, R_e30, "L", gain=0.5)
    R_cm = strat.compute_clamped_clavicle_2dof_swing_np(0.01 * I3, 0.01 * R_e30, "L", gain=0.5)
    assert np.allclose(R_cm, R_unit, atol=1e-10)

    # Invalid direct-caller inputs fail closed (REV-7)
    with pytest.raises(ValueError, match="side"):
        strat.compute_clamped_clavicle_2dof_swing_np(I3, I3, "C")
    with pytest.raises(ValueError, match="finite"):
        strat.compute_clamped_clavicle_2dof_swing_np(np.full((3, 3), np.nan), I3, "L")
    with pytest.raises(ValueError, match="Degenerate"):
        strat.compute_clamped_clavicle_2dof_swing_np(I3, np.zeros((3, 3)), "L")
    for bad_g in (0.0, -0.5, 2.0, True, float("nan")):
        with pytest.raises(ValueError, match="clavicle_gain"):
            strat.compute_clamped_clavicle_2dof_swing_np(I3, I3, "L", gain=bad_g)
    for bad_lim in ([20.0, 10.0], [-95.0, 20.0], [float("nan"), 10.0], [True, 10.0]):
        with pytest.raises(ValueError, match="elev_limits_deg"):
            strat.compute_clamped_clavicle_2dof_swing_np(I3, I3, "L", elev_limits_deg=bad_lim)


def test_pr54_review_regressions_strategy_policy_alignment_and_mapping_parse() -> None:
    """Regression locks for PR #54 REV-1, REV-3, REV-5, and REV-7."""
    from types import MappingProxyType

    reg = strat.create_default_registry()
    ws_pol = strat.DEFAULT_WEAPON_STRATEGY_POLICY
    kin = _make_sample_kinematics(24)
    kin_no_pitch = strat.BodyKinematicsInput(
        C_ch=kin.C_ch,
        S_l=kin.S_l,
        E_l=kin.E_l,
        W_l=kin.W_l,
        S_r=kin.S_r,
        E_r=kin.E_r,
        W_r=kin.W_r,
        j3_wrist_l=kin.j3_wrist_l,
        j3_wrist_r=kin.j3_wrist_r,
        video_weapon_pitch_deg=None,
    )
    wspec = strat.WeaponSpec()

    # REV-1: core strategies match WeaponStrategyPolicyDefaults; polearm:* strategies match JSON presets
    plugin_path = REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"
    reg_polearm = strat.create_default_registry(plugins=[plugin_path])
    presets_json = json.loads(
        (REPO_ROOT / "configs" / "examples" / "action_presets" / "polearm_weapon_strategies.example.json").read_text(
            encoding="utf-8"
        )
    )
    for s_name, pol_attr in (("planar_fit", "dir_smooth_planar_fit"), ("wrist_diff", "dir_smooth_wrist_diff")):
        fn = reg.get_weapon_strategy(s_name)
        plan_default = fn(kin, {}, wspec)
        plan_explicit = fn(kin, {"dir_smooth_sigma": getattr(ws_pol, pol_attr)}, wspec)
        assert np.allclose(plan_default.dirs, plan_explicit.dirs, atol=1e-12), f"{s_name} drifted from {pol_attr}"

    for s_name, kin_in in (
        ("polearm:hand_faithful", kin),
        ("polearm:torso_whip", kin),
        ("polearm:body_radial_sweep", kin),
        ("polearm:diagonal_guard", kin),
        ("polearm:sagittal_cleave", kin_no_pitch),
    ):
        fn = reg_polearm.get_weapon_strategy(s_name)
        plan_default = fn(kin_in, {}, wspec)
        plan_explicit = fn(kin_in, {"dir_smooth_sigma": presets_json[s_name]["dir_smooth_sigma"]}, wspec)
        assert np.allclose(plan_default.dirs, plan_explicit.dirs, atol=1e-12), f"{s_name} drifted from JSON preset"

    # REV-7 / Issue #57: all 7 polearm:* strategies produce normalized plans and honor JSON defaults + strategy_params
    for s_name in (
        "polearm:hand_faithful",
        "polearm:linear_thrust",
        "polearm:torso_whip",
        "polearm:body_radial_sweep",
        "polearm:diagonal_guard",
        "polearm:sagittal_cleave",
        "polearm:parametric_arc",
    ):
        plan = reg_polearm.get_weapon_strategy(s_name)(kin, {"front_hand": "L", "min_sep": 0.26, "max_sep": 0.56}, wspec)
        assert isinstance(plan, strat.WeaponTrajectoryPlan)
        assert plan.dirs.shape == (24, 3)
        assert np.allclose(np.linalg.norm(plan.dirs, axis=1), 1.0, atol=1e-5)
        strat.validate_weapon_trajectory_plan(plan, 24, strategy_name=s_name)
        if s_name == "polearm:parametric_arc":
            assert plan.body_yaws_rad is not None and plan.body_yaws_rad.shape == (24,)
    assert reg_polearm.get_weapon_strategy("polearm:hand_faithful")(kin, {}, wspec).defaults["l_reach_ratio"] == presets_json["polearm:hand_faithful"]["l_reach_ratio"]
    assert reg_polearm.get_weapon_strategy("polearm:sagittal_cleave")(kin, {}, wspec).defaults["l_reach_ratio"] == presets_json["polearm:sagittal_cleave"]["l_reach_ratio"]
    assert reg_polearm.get_weapon_strategy("polearm:parametric_arc")(kin, {}, wspec).defaults["plane_z_blend"] == presets_json["polearm:parametric_arc"]["plane_z_blend"]

    # PR #60 P0-2: generic top-level ActionRecipe fields must NOT be duplicated inside strategy_params
    for dup_key, dup_val in (
        ("dir_smooth_sigma", 1.5),
        ("max_pitch_deg", 12.0),
        ("hand_sep", 0.35),
        ("l_reach_ratio", 0.92),
        ("plane_z_blend", 0.5),
    ):
        with pytest.raises(ValueError, match="Unknown strategy_params"):
            strat.parse_action_recipe(
                {
                    "action": "a",
                    "npz": "c.npz",
                    "weapon_strategy": "polearm:torso_whip",
                    "strategy_params": {dup_key: dup_val},
                },
                solver="motion",
                registry=reg_polearm,
            )

    # PR #60 P1-3: falsy non-mapping strategy_params fail closed even on direct strategy_fn calls
    for bad_sp in (None, [], "", 0, False):
        for s_name, r_use in (("wrist_diff", reg), ("planar_fit", reg), ("polearm:linear_thrust", reg_polearm)):
            with pytest.raises(ValueError, match="strategy_params"):
                r_use.get_weapon_strategy(s_name)(kin, {"strategy_params": bad_sp}, wspec)

    # PR #60 P1-2: validate_weapon_trajectory_plan fails closed on invalid plan.defaults
    bad_plan = reg.get_weapon_strategy("planar_fit")(kin, {}, wspec)
    bad_plan.defaults = None  # type: ignore[assignment]
    with pytest.raises(ValueError, match="plan.defaults"):
        strat.validate_weapon_trajectory_plan(bad_plan, 24, strategy_name="planar_fit")
    bad_plan.defaults = {"arc_radius": -1.0}
    with pytest.raises(ValueError, match="arc_radius"):
        strat.validate_weapon_trajectory_plan(bad_plan, 24, strategy_name="planar_fit")

    # PR #60 P1-1: load_polearm_strategy_presets validates inner schema/domains fail-closed and freezes cache
    import importlib.util
    import tempfile

    spec_p = importlib.util.spec_from_file_location("polearm_plugin_check", plugin_path)
    assert spec_p and spec_p.loader
    pcp = importlib.util.module_from_spec(spec_p)
    spec_p.loader.exec_module(pcp)
    frozen_presets = pcp.load_polearm_strategy_presets()
    with pytest.raises(TypeError):
        frozen_presets["polearm:linear_thrust"]["injected"] = 123  # type: ignore[index]
    with tempfile.TemporaryDirectory() as td:
        for bad_mut in (
            lambda d: d["polearm:parametric_arc"].update({"phase_span_u": 0.0}),
            lambda d: d["polearm:torso_whip"].update({"dir_smooth_sigma": -1.0}),
            lambda d: d["polearm:diagonal_guard"].update({"fallback_dir": [0.0, 0.0, 0.0]}),
            lambda d: d["polearm:linear_thrust"].pop("thrust_pitch_deg"),
            lambda d: d["polearm:linear_thrust"].update({"unexpected_key": 1.0}),
        ):
            mutated = json.loads(json.dumps(presets_json))
            bad_mut(mutated)
            bad_p = Path(td) / f"bad_{id(bad_mut)}.json"
            bad_p.write_text(json.dumps(mutated), encoding="utf-8")
            with pytest.raises(ValueError):
                pcp.load_polearm_strategy_presets(bad_p)

    # strategy_params validation fails closed on unknown keys and bad ranges for both core & polearm:* strategies
    with pytest.raises(ValueError, match="Unknown strategy_params"):
        strat.parse_action_recipe(
            {"action": "a", "npz": "c.npz", "weapon_strategy": "planar_fit", "strategy_params": {"bogus": 1}},
            solver="motion",
            registry=reg,
        )
    with pytest.raises(ValueError, match="Unknown strategy_params"):
        strat.parse_action_recipe(
            {
                "action": "a",
                "npz": "c.npz",
                "weapon_strategy": "polearm:linear_thrust",
                "strategy_params": {"whip_gain": 0.5},
            },
            solver="motion",
            registry=reg_polearm,
        )
    with pytest.raises(ValueError, match="pelvis_share"):
        strat.parse_action_recipe(
            {
                "action": "a",
                "npz": "c.npz",
                "weapon_strategy": "polearm:parametric_arc",
                "strategy_params": {"pelvis_share": 1.5},
            },
            solver="motion",
            registry=reg_polearm,
        )
    # Valid polearm:diagonal_guard strategy_params propagate cleanly to plan.defaults
    dg_plan = reg_polearm.get_weapon_strategy("polearm:diagonal_guard")(
        kin,
        {"strategy_params": {"guard_dist_m": 0.42, "guard_x_offset_m": -0.05, "guard_z_m": 1.25}},
        wspec,
    )
    assert dg_plan.defaults["guard_dist_m"] == pytest.approx(0.42)
    assert dg_plan.defaults["guard_x_offset_m"] == pytest.approx(-0.05)
    assert dg_plan.defaults["guard_z_m"] == pytest.approx(1.25)

    # REV-5: parse_action_recipe accepts non-dict Mapping (MappingProxyType) & resolve_posture_modifiers rejects explicit None
    mp_recipe = strat.parse_action_recipe(
        MappingProxyType({"action": "a", "npz": "clip.npz"}),
        solver="motion",
        registry=reg,
    )
    assert mp_recipe.action == "a"
    with pytest.raises(ValueError, match="posture_modifiers"):
        strat.resolve_posture_modifiers({"posture_modifiers": None}, reg, solver="motion")

    # REV-3 / Issue #56: core BUILTIN_POSTURE_MODIFIERS retains only head_forward_gaze & weapon_floor_clamp
    assert strat.BUILTIN_POSTURE_MODIFIERS == ("head_forward_gaze", "weapon_floor_clamp")
    assert strat.VALID_POSTURE_MODIFIER_PHASES == ("pre_arm", "pre_weapon_solve", "post_arm")
    fbx_bad_mod = strat.FbxActionRecipe.from_dict({"fbx": "walk.fbx", "posture_modifiers": ["overhead_torso_align"]})
    with pytest.raises(ValueError, match="overhead_torso_align"):
        strat.parse_action_recipe(fbx_bad_mod, solver="fbx", registry=reg)
    cik_bad_mod = strat.MotionActionRecipe.from_dict({"action": "a", "npz": "a.npz", "posture_modifiers": ["clavicle_shrug"]})
    with pytest.raises(ValueError, match="clavicle_shrug"):
        strat.parse_action_recipe(cik_bad_mod, solver="motion", registry=reg)


def test_pre_weapon_solve_validator_and_polearm_combat_plugin_registration() -> None:
    """Issue #56: validate_pre_weapon_solve_inputs fails closed; polearm_combat_plugin registers modifier & Motion Quality Gate pack."""
    valid_solve = {
        "r_tgt": (0.2, -0.4, 1.3),
        "sep": 0.30,
        "sdir": (0.0, -2.0, 0.0),
        "front_hand": "R",
        "pole_r": (-0.6, 0.3, -0.7),
        "pole_l": (0.6, 0.3, -0.7),
        "pref_r_p": (0.9, 0.0, -0.4),
        "pref_l_p": None,
        "s_r_rail": -0.52,
        "s_l_rail": -0.82,
    }
    norm = strat.validate_pre_weapon_solve_inputs(valid_solve, modifier_name="test:mod")
    assert norm["sep"] == pytest.approx(0.30)
    assert norm["sdir"] == pytest.approx((0.0, -1.0, 0.0))
    assert norm["pref_l_p"] is None
    assert norm["pref_r_p"] is not None
    assert np.isclose(np.linalg.norm(norm["pref_r_p"]), 1.0)

    for bad_override in (
        {"sep": 0.0},
        {"sep": -0.2},
        {"sep": float("nan")},
        {"front_hand": "X"},
        {"r_tgt": (0.0, float("inf"), 1.0)},
        {"sdir": (0.0, 0.0, 0.0)},
        {"pole_l": (0.0, 0.0, 0.0)},
        {"pref_r_p": (0.0, 0.0, 0.0)},
        {"s_r_rail": True},
        {"pref_r_palm": (0.0, 1.0, 0.0)},
        {"r_target": (0.0, 0.0, 1.0)},
    ):
        bad = {**valid_solve, **bad_override}
        with pytest.raises(ValueError, match="test:mod"):
            strat.validate_pre_weapon_solve_inputs(bad, modifier_name="test:mod")
    with pytest.raises(ValueError, match="missing required solve key"):
        strat.validate_pre_weapon_solve_inputs({"sep": 0.3}, modifier_name="test:mod")

    # P0-2 / P1-1 / P2-3: shared run_pre_weapon_solve_modifiers handles front_hand flip,
    # per-modifier rail recomputation, and chained rail/sep composition cleanly.
    reg_chain = strat.create_default_registry()
    seen_by_second: dict[str, object] = {}

    def _flip_front_and_widen(_arm, ctx):
        ctx["solve"]["front_hand"] = "L"
        ctx["solve"]["sep"] = 0.40

    def _shift_rails(_arm, ctx):
        ctx["solve"]["s_r_rail"] = -0.30
        ctx["solve"]["s_l_rail"] = -0.60

    def _widen_only(_arm, ctx):
        seen_by_second.update(ctx["solve"])
        ctx["solve"]["sep"] = 0.50

    reg_chain.register_posture_modifier("test:flip_widen", _flip_front_and_widen)
    reg_chain.register_posture_modifier("test:shift_rails", _shift_rails)
    reg_chain.register_posture_modifier("test:widen_only", _widen_only)

    # (a) front_hand flipped R -> L recomputes opposite rail with -sep sign (s_l_rail=-0.82 => s_r_rail=-0.82 - 0.40)
    res_flip = strat.run_pre_weapon_solve_modifiers(
        None,
        [("test:flip_widen", reg_chain.get_posture_modifier("test:flip_widen"))],
        frame=0,
        total_frames=10,
        cfg={},
        w_air=0.0,
        video_weapon_pitch_deg=None,
        profile=strat.RigProfile(),
        solve_inputs=dict(valid_solve),
        s_l_rail_fixed=-0.82,
    )
    assert res_flip["front_hand"] == "L"
    assert res_flip["sep"] == pytest.approx(0.40)
    assert res_flip["s_l_rail"] == pytest.approx(-0.82)
    assert res_flip["s_r_rail"] == pytest.approx(-0.82 - 0.40)

    # (b) Modifier A shifts rails explicitly -> Modifier B widens sep without touching rails:
    #     Modifier A's shifted rail anchor (-0.60) is preserved while Modifier B updates s_r_rail to -0.60 + 0.50 = -0.10.
    seen_by_second.clear()
    res_chain = strat.run_pre_weapon_solve_modifiers(
        None,
        [
            ("test:shift_rails", reg_chain.get_posture_modifier("test:shift_rails")),
            ("test:widen_only", reg_chain.get_posture_modifier("test:widen_only")),
        ],
        frame=0,
        total_frames=10,
        cfg={},
        w_air=0.0,
        video_weapon_pitch_deg=None,
        profile=strat.RigProfile(),
        solve_inputs=dict(valid_solve),
        s_l_rail_fixed=-0.82,
    )
    assert seen_by_second["s_r_rail"] == pytest.approx(-0.30)
    assert seen_by_second["s_l_rail"] == pytest.approx(-0.60)
    assert res_chain["s_l_rail"] == pytest.approx(-0.60)
    assert res_chain["s_r_rail"] == pytest.approx(-0.10)

    # (c) Modifier A flips front_hand + widens sep -> Modifier B immediately sees updated rails before running
    seen_by_second.clear()
    res_flip_chain = strat.run_pre_weapon_solve_modifiers(
        None,
        [
            ("test:flip_widen", reg_chain.get_posture_modifier("test:flip_widen")),
            ("test:widen_only", reg_chain.get_posture_modifier("test:widen_only")),
        ],
        frame=0,
        total_frames=10,
        cfg={},
        w_air=0.0,
        video_weapon_pitch_deg=None,
        profile=strat.RigProfile(),
        solve_inputs=dict(valid_solve),
        s_l_rail_fixed=-0.82,
    )
    assert seen_by_second["front_hand"] == "L"
    assert seen_by_second["s_r_rail"] == pytest.approx(-1.22)
    assert res_flip_chain["s_r_rail"] == pytest.approx(-0.82 - 0.50)

    # Standalone reference plugin loads cleanly in pure Python (zero bpy) and registers modifier + combat Motion Quality Gate pack
    plugin_path = REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"
    reg = strat.create_default_registry(plugins=[plugin_path])
    assert "polearm:overhead_torso_align" in reg.list_posture_modifiers()
    for cname in ("horizontal_sweep", "linear_thrust", "vertical_cleave", "guard_stance"):
        assert cname in reg.list_quality_gate_contracts()

    # P1-3: user --contract-pack override registered before --plugin must NOT be clobbered by polearm_combat_plugin
    reg_override = strat.create_default_registry()
    reg_override.register_quality_gate_contract("vertical_cleave", {"max_ge_cm": 0.77})
    reg_override.load_plugin(plugin_path)
    assert reg_override.resolve_quality_gate_contract("vertical_cleave").max_ge_cm == pytest.approx(0.77)
    assert "linear_thrust" in reg_override.list_quality_gate_contracts()

    # Bundled Leap Slam recipes validate cleanly against the standalone plugin (zero core privilege)
    for rec_file in ("thrust_leap_slam.json", "thrust_leap_slam_gem_soma.json"):
        raw_list = json.loads((REPO_ROOT / "configs" / "examples" / rec_file).read_text(encoding="utf-8"))
        for rec in raw_list:
            parsed = strat.parse_action_recipe(
                rec,
                solver="motion",
                registry=reg,
                recipe_dir=REPO_ROOT / "configs" / "examples",
            )
            assert parsed.action
    # Plugin modifier is a clean no-op when video_weapon_pitch_deg is None/below threshold or w_air is None (P2-2)
    mod_fn = reg.get_posture_modifier("polearm:overhead_torso_align")
    mod_fn(None, {"phase": "pre_arm", "video_weapon_pitch_deg": None, "w_air": None})
    mod_fn(None, {"phase": "pre_weapon_solve", "video_weapon_pitch_deg": 10.0, "w_air": None, "solve": dict(valid_solve)})
    mod_fn(None, {"phase": "post_arm", "video_weapon_pitch_deg": 90.0, "w_air": None})

    # Core retarget_motion.py must contain zero hardcoded overhead_torso_align branches or OVERHEAD_ constants
    cik_src = (REPO_ROOT / "scripts" / "local" / "retarget_motion.py").read_text(encoding="utf-8")
    assert "overhead_torso_align" not in cik_src
    assert "OVERHEAD_" not in cik_src


def _wrap_deg_180(ang: float) -> float:
    return ((ang + 180.0) % 360.0) - 180.0


def test_yaw_align_mode_unwrapped_span_and_opening_window() -> None:
    # Helper: build fwd_xy from yaw_deg sequence relative to -Y forward (0 deg -> [0, -1])
    def _fwd_from_deg(angles_deg: np.ndarray) -> np.ndarray:
        rad = np.deg2rad(angles_deg)
        return np.stack([np.sin(rad), -np.cos(rad)], axis=1)

    # 1. Uniform 360-degree turn (107 frames) starting at +35 deg
    t_u = np.linspace(0.0, 1.0, 107)
    ang_360 = 35.0 + 360.0 * t_u
    yaw_360 = strat.compute_auto_facing_yaw_deg(_fwd_from_deg(ang_360), mode="auto")
    yaw_360_start = strat.compute_auto_facing_yaw_deg(_fwd_from_deg(ang_360), mode="start_pose")
    assert yaw_360 == pytest.approx(yaw_360_start, abs=1e-6)
    assert abs(_wrap_deg_180(yaw_360 + 35.0)) <= 5.0

    # 2. Uniform 420-degree turn (107 frames) starting at -60 deg
    ang_420 = -60.0 + 420.0 * t_u
    yaw_420 = strat.compute_auto_facing_yaw_deg(_fwd_from_deg(ang_420), mode="auto")
    yaw_420_start = strat.compute_auto_facing_yaw_deg(_fwd_from_deg(ang_420), mode="start_pose")
    assert yaw_420 == pytest.approx(yaw_420_start, abs=1e-6)
    assert abs(_wrap_deg_180(yaw_420 - 60.0)) <= 5.0

    # 3. #125 pole-spin timing (107 frames): 16f launch (30 deg), 76f airborne spin (322 deg), 15f landing (8 deg) = 360 deg
    ang_125 = np.zeros(107, dtype=np.float64)
    ang_125[:16] = np.linspace(20.0, 50.0, 16)
    ang_125[16:92] = np.linspace(50.0, 372.0, 76)
    ang_125[92:] = np.linspace(372.0, 380.0, 15)
    yaw_125 = strat.compute_auto_facing_yaw_deg(_fwd_from_deg(ang_125), mode="auto")
    yaw_125_start = strat.compute_auto_facing_yaw_deg(_fwd_from_deg(ang_125), mode="start_pose")
    assert yaw_125 == pytest.approx(yaw_125_start, abs=1e-6)
    assert abs(_wrap_deg_180(yaw_125 + 20.0)) <= 5.0

    # 4. Linear forward move (< 45 deg heading span) -> selects mid_clip; explicit yaw_deg overrides yaw_align_mode
    ang_lin = np.linspace(10.0, 40.0, 60)
    fwd_lin = _fwd_from_deg(ang_lin)
    yaw_lin_auto = strat.compute_auto_facing_yaw_deg(fwd_lin, mode="auto")
    yaw_lin_mid = strat.compute_auto_facing_yaw_deg(fwd_lin, mode="mid_clip")
    yaw_lin_start = strat.compute_auto_facing_yaw_deg(fwd_lin, mode="start_pose")
    assert yaw_lin_auto == pytest.approx(yaw_lin_mid, abs=1e-6)
    assert abs(_wrap_deg_180(yaw_lin_auto - yaw_lin_start)) > 5.0

    for mode_name in ("auto", "mid_clip", "start_pose"):
        assert strat.resolve_facing_yaw_deg(fwd_lin, yaw_deg=123.5, mode=mode_name) == pytest.approx(123.5, abs=1e-9)
        assert strat.resolve_facing_yaw_deg(_fwd_from_deg(ang_360), yaw_deg=-42.25, mode=mode_name) == pytest.approx(
            -42.25, abs=1e-9
        )
    assert strat.resolve_facing_yaw_deg(fwd_lin, yaw_deg=None, mode="auto") == pytest.approx(yaw_lin_mid, abs=1e-6)

    # Invalid mode fails closed
    with pytest.raises(ValueError, match="yaw_align_mode"):
        strat.compute_auto_facing_yaw_deg(fwd_lin, mode="invalid")


def test_world_axis_validation_normalization_and_non_vertical_axis() -> None:
    reg = strat.create_default_registry()
    fn = reg.get_weapon_strategy("world_axis")
    kin = _make_sample_kinematics(36)
    wspec = strat.resolve_weapon_spec(
        {
            "weapon_spec": {
                "enabled": True,
                "length_m": 2.14,
                "grip_radius_m": 0.019,
                "grip_l_rest_offset_y": 0.28,
                "weapon_socket": "DEF-weapon_root",
                "ctrl_weapon_bone": "CTRL-weapon",
                "mch_grip_r_bone": "MCH-grip.R",
                "mch_grip_l_bone": "MCH-grip.L",
            }
        }
    )

    # Built-in wrist_diff and planar_fit still reject non-empty strategy_params
    for s_name in ("wrist_diff", "planar_fit"):
        with pytest.raises(ValueError, match="Unknown strategy_params"):
            reg.get_weapon_strategy(s_name)(kin, {"strategy_params": {"axis_world": [0, 0, 1]}}, wspec)

    # world_axis rejects unknown keys, retired weight keys, and duplicated top-level keys
    for bad_key in (
        "unknown_param",
        "root_constraint_weight",
        "anchor_xy",
        "hand_sep",
        "front_hand",
        "anchor_mode",
        "s_r_rail",
        "s_l_rail_fixed",
    ):
        with pytest.raises(ValueError):
            fn(kin, {"strategy_params": {bad_key: 1.0}}, wspec)

    # world_axis rejects conflicting top-level anchor_mode, s_r_rail, and s_l_rail_fixed
    plan_ok = fn(kin, {"hand_sep": 0.44, "front_hand": "L"}, wspec)
    with pytest.raises(ValueError, match="anchor_mode"):
        fn(kin, {"anchor_mode": "wrist_r", "hand_sep": 0.44}, wspec)
    with pytest.raises(ValueError, match="anchor_mode"):
        strat.apply_recipe_plan_overrides(plan_ok, {"weapon_strategy": "world_axis", "anchor_mode": "wrist_r"})
    for bad_rail in ({"s_r_rail": -0.3}, {"s_l_rail_fixed": -0.6}):
        with pytest.raises(ValueError, match="s_r_rail|s_l_rail_fixed"):
            fn(kin, {**bad_rail, "hand_sep": 0.44}, wspec)
        with pytest.raises(ValueError, match="s_r_rail|s_l_rail_fixed"):
            strat.apply_recipe_plan_overrides(plan_ok, {"weapon_strategy": "world_axis", **bad_rail})

    # Explicit hand_sep > default max_sep (0.56 m) is honored up to rail span without silent clamping
    p_wide = fn(kin, {"hand_sep": 0.72, "front_hand": "L"}, wspec)
    assert float(np.mean(p_wide.seps)) == pytest.approx(0.72, abs=1e-4)

    # anchor_xy_mode="mean_midpoint" differs from "start_midpoint" when wrists drift in XY
    drift = np.linspace(0.0, 0.30, kin.num_frames)[:, None] * np.array([[1.0, 0.5, 0.0]])
    kin_drift = strat.BodyKinematicsInput(
        C_ch=kin.C_ch + drift,
        S_l=kin.S_l + drift,
        E_l=kin.E_l + drift,
        W_l=kin.W_l + drift,
        S_r=kin.S_r + drift,
        E_r=kin.E_r + drift,
        W_r=kin.W_r + drift,
        hips=kin.C_ch + drift - np.array([[0.0, 0.0, 0.30]]),
    )
    p_xy_start = fn(
        kin_drift,
        {"hand_sep": 0.44, "strategy_params": {"anchor_xy_mode": "start_midpoint"}},
        wspec,
    )
    p_xy_mean = fn(
        kin_drift,
        {"hand_sep": 0.44, "strategy_params": {"anchor_xy_mode": "mean_midpoint"}},
        wspec,
    )
    g_raw_d = 0.5 * (kin_drift.W_r + kin_drift.W_l)
    assert np.allclose(p_xy_start.custom_anchors[:, :2], g_raw_d[0, :2], atol=1e-5)
    assert np.allclose(p_xy_mean.custom_anchors[:, :2], np.mean(g_raw_d[:, :2], axis=0), atol=1e-5)
    assert float(np.linalg.norm(p_xy_mean.custom_anchors[0, :2] - p_xy_start.custom_anchors[0, :2])) > 0.10

    # Unreachable clearance emits UserWarning per distinct action under default warning deduplication
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        fn(kin, {"action": "batch_clip_a", "hand_sep": 0.46, "strategy_params": {"min_body_clearance_m": 0.85}}, wspec)
        fn(kin, {"action": "batch_clip_b", "hand_sep": 0.46, "strategy_params": {"min_body_clearance_m": 0.85}}, wspec)
    clr_msgs = [str(w.message) for w in caught if "did not find a root position" in str(w.message)]
    assert len(clr_msgs) == 2
    assert any("batch_clip_a" in m for m in clr_msgs)
    assert any("batch_clip_b" in m for m in clr_msgs)

    # Axis normalization BEFORE verticality check:
    # [0, 0, 0.5] normalizes to [0, 0, 1] -> vertical -> accepts floor_contact
    p_vert_nonunit = fn(
        kin,
        {"hand_sep": 0.48, "strategy_params": {"axis_world": [0.0, 0.0, 0.5], "anchor_z_mode": "floor_contact"}},
        wspec,
    )
    assert np.allclose(p_vert_nonunit.dirs, np.array([0.0, 0.0, 1.0]), atol=1e-6)

    # [1, 0, 1] normalizes to [0.707, 0, 0.707] (dot=0.707 < 0.9) -> non-vertical -> rejects floor_contact
    with pytest.raises(ValueError, match="floor_contact"):
        fn(
            kin,
            {"hand_sep": 0.48, "strategy_params": {"axis_world": [1.0, 0.0, 1.0], "anchor_z_mode": "floor_contact"}},
            wspec,
        )

    # Non-vertical horizontal bar [1, 0, 0]: verifies default anchor_z_mode='mean_midpoint',
    # pinned line anchors, constant hand_sep, and active torso clearance push-out
    T_h = 24
    c_bar = np.tile(np.array([0.0, -0.05, 1.25]), (T_h, 1))
    kin_bar = strat.BodyKinematicsInput(
        C_ch=c_bar.copy(),
        S_l=np.tile(np.array([+0.18, -0.05, 1.38]), (T_h, 1)),
        E_l=np.tile(np.array([+0.22, -0.22, 1.20]), (T_h, 1)),
        W_l=np.tile(np.array([+0.23, -0.18, 1.25]), (T_h, 1)),
        S_r=np.tile(np.array([-0.18, -0.05, 1.38]), (T_h, 1)),
        E_r=np.tile(np.array([-0.22, -0.22, 1.20]), (T_h, 1)),
        W_r=np.tile(np.array([-0.23, -0.18, 1.25]), (T_h, 1)),
        hips=np.tile(np.array([0.0, -0.05, 0.95]), (T_h, 1)),
        head_base=np.tile(np.array([0.0, -0.05, 1.48]), (T_h, 1)),
        head_top=np.tile(np.array([0.0, -0.05, 1.68]), (T_h, 1)),
    )
    p_horiz, aux_horiz = strat.solve_world_axis_with_aux(
        kin_bar,
        {
            "hand_sep": 0.46,
            "front_hand": "L",
            "strategy_params": {"axis_world": [1.0, 0.0, 0.0], "min_body_clearance_m": 0.22},
        },
        wspec,
    )
    dots = np.clip(np.sum(p_horiz.dirs * np.array([[1.0, 0.0, 0.0]]), axis=1), -1.0, 1.0)
    ang_dev_deg = np.rad2deg(np.arccos(dots))
    assert float(np.max(ang_dev_deg)) <= 0.5
    assert float(np.max(np.abs(p_horiz.seps - 0.46))) <= 0.005
    # All anchors must lie strictly on the horizontal bar line (constant Y and mean_midpoint Z)
    expected_yz = np.array([-0.18, 1.25])
    assert np.allclose(p_horiz.custom_anchors[:, 1:], expected_yz[None, :], atol=1e-5)
    # Without clearance push-out, chest sits at y=-0.05 (0.13 m from bar y=-0.18 < 0.22 m);
    # with clearance active, solved chest+head distance to bar must be >= 0.22 m
    assert aux_horiz.root_offset_xyz is not None
    solved_chest = kin_bar.C_ch + aux_horiz.root_offset_xyz
    bar_yz_dist = np.linalg.norm(solved_chest[:, 1:] - expected_yz[None, :], axis=1)
    assert float(np.min(bar_yz_dist)) >= 0.22 - 1e-6

    # Public WeaponTrajectoryPlan remains unchanged (no undocumented world_axis fields exposed)
    for private_attr in ("root_offset_xyz", "body_tilt_rots", "s_r_rails", "pin_in_world"):
        assert not hasattr(p_horiz, private_attr)

    # Custom replacement registered with overwrite=True runs via dispatch_weapon_strategy (not bypassed by name)
    reg_ow = strat.create_default_registry()
    called = {"n": 0}

    def _custom_world_axis(k, c, ws):
        called["n"] += 1
        return p_horiz

    plan_bi, aux_bi = strat.dispatch_weapon_strategy(
        reg_ow.get_weapon_strategy("world_axis"),
        kin_bar,
        {"weapon_strategy": "world_axis", "hand_sep": 0.46, "front_hand": "L", "strategy_params": {"axis_world": [1.0, 0.0, 0.0]}},
        wspec,
        floor_z=0.002,
        dz_gnd=0.0,
    )
    assert aux_bi is not None
    assert plan_bi.anchor_mode == "custom"

    reg_ow.register_weapon_strategy("world_axis", _custom_world_axis, overwrite=True)
    plan_ow, aux_ow = strat.dispatch_weapon_strategy(
        reg_ow.get_weapon_strategy("world_axis"),
        kin_bar,
        {"weapon_strategy": "world_axis"},
        wspec,
        floor_z=0.002,
        dz_gnd=0.0,
    )
    assert aux_ow is None
    assert plan_ow is p_horiz
    assert called["n"] == 1
