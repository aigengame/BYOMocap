from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
SCRIPTS_COLAB = REPO_ROOT / "scripts" / "colab"
for p in (SCRIPTS_LOCAL, SCRIPTS_COLAB):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import extract_weapon_prior as ewp  # noqa: E402
import motion_contract as mc  # noqa: E402
import retarget_strategies as strat  # noqa: E402
import run_gem_soma_extract as gem_runner  # noqa: E402


def test_canonical_motion_v3_foot_contact_roundtrip_and_validation(tmp_path: Path) -> None:
    src = mc.load_canonical_motion(REPO_ROOT / "showcase" / "data" / "leap_slam_gem_soma_canonical_v3.npz")
    # Bundled live Colab L4 GEM-SOMA showcase NPZ carries real foot_contact_prob from GEM-X static_conf_logits
    assert src.has_foot_contact is True
    assert src.foot_contact_prob is not None and src.foot_contact_prob.shape == (src.num_frames, 2)
    assert float(src.foot_contact_prob.min()) >= 0.0 and float(src.foot_contact_prob.max()) <= 1.0

    src.foot_contact_prob = None
    assert src.has_foot_contact is False

    T = src.num_frames
    fc = np.column_stack(
        [
            np.linspace(0.95, 0.05, T, dtype=np.float64),
            np.linspace(0.05, 0.95, T, dtype=np.float64),
        ]
    )
    src.foot_contact_prob = fc
    assert src.has_foot_contact is True

    out_npz = tmp_path / "with_foot_contact_v3.npz"
    mc.save_canonical_motion_v3(src, out_npz)
    reloaded = mc.load_canonical_motion(out_npz)
    assert reloaded.has_foot_contact is True
    assert reloaded.foot_contact_prob is not None
    assert reloaded.foot_contact_prob.shape == (T, 2)
    assert np.allclose(reloaded.foot_contact_prob, fc, atol=1e-5)

    # Wrong shape fails closed
    src.foot_contact_prob = np.ones((T, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="foot_contact_prob"):
        mc.validate_canonical_motion(src)

    # Out-of-range probability fails closed
    bad_hi = fc.copy()
    bad_hi[0, 0] = 1.05
    src.foot_contact_prob = bad_hi
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        mc.validate_canonical_motion(src)

    bad_lo = fc.copy()
    bad_lo[0, 1] = -0.01
    src.foot_contact_prob = bad_lo
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        mc.validate_canonical_motion(src)

    # NaN fails closed
    bad_nan = fc.copy()
    bad_nan[2, 0] = np.nan
    src.foot_contact_prob = bad_nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        mc.validate_canonical_motion(src)

    # Bool array fails closed
    src.foot_contact_prob = np.ones((T, 2), dtype=np.bool_)
    with pytest.raises(ValueError, match="non-boolean"):
        mc.validate_canonical_motion(src)

    # Legacy v2 NPZ lifted with optional foot_contact_prob preserves it cleanly
    v2_src = REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"
    v2_with_fc = tmp_path / "v2_with_fc.npz"
    with np.load(v2_src, allow_pickle=False) as z:
        payload = {k: z[k] for k in z.files}
    T_v2 = int(payload["global_orient"].shape[0])
    fc_v2 = np.full((T_v2, 2), 0.75, dtype=np.float32)
    payload["foot_contact_prob"] = fc_v2
    np.savez_compressed(v2_with_fc, **payload)
    lifted = mc.load_canonical_motion(v2_with_fc)
    assert lifted.has_foot_contact is True
    assert lifted.foot_contact_prob is not None and np.allclose(lifted.foot_contact_prob, fc_v2, atol=1e-5)

    # extract_weapon_prior.inject_weapon_pitch_into_motion preserves foot_contact_prob across v3 save/load
    injected_npz = tmp_path / "with_fc_and_pitch_v3.npz"
    ewp.inject_weapon_pitch_into_motion(out_npz, np.zeros(T, dtype=np.float64), injected_npz)
    re_inj = mc.load_canonical_motion(injected_npz)
    assert re_inj.has_foot_contact is True
    assert re_inj.foot_contact_prob is not None and np.allclose(re_inj.foot_contact_prob, fc, atol=1e-5)


def test_compute_foot_contact_weights_c1_smoothstep() -> None:
    p = np.array(
        [
            [0.0, 0.25],
            [0.45, 0.65],
            [1.0, 0.35],
        ],
        dtype=np.float64,
    )
    w = mc.compute_foot_contact_weights(p, low=0.25, high=0.65)
    assert w.shape == (3, 2)
    assert w[0, 0] == pytest.approx(0.0)
    assert w[0, 1] == pytest.approx(0.0)
    assert w[1, 0] == pytest.approx(0.5)  # midpoint of [0.25, 0.65] -> smoothstep(0.5) = 0.5
    assert w[1, 1] == pytest.approx(1.0)
    assert w[2, 0] == pytest.approx(1.0)
    assert 0.0 < w[2, 1] < 0.5

    # Monotonicity and smooth derivative across dense ramp
    ramp = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    w_ramp = mc.compute_foot_contact_weights(np.column_stack([ramp, ramp]), low=0.25, high=0.65)[:, 0]
    assert np.all(np.diff(w_ramp) >= -1e-12)
    assert np.max(np.abs(np.diff(w_ramp, n=2))) < 0.01

    # T=1 single-frame works cleanly
    w1 = mc.compute_foot_contact_weights(np.array([[0.45, 0.9]], dtype=np.float64), low=0.25, high=0.65)
    assert w1.shape == (1, 2) and w1[0, 0] == pytest.approx(0.5) and w1[0, 1] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="low < high"):
        mc.compute_foot_contact_weights(p, low=0.7, high=0.5)
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        mc.compute_foot_contact_weights(np.array([[1.2, 0.5]]), low=0.25, high=0.65)
    with pytest.raises(ValueError, match="low must be"):
        mc.compute_foot_contact_weights(p, low=False, high=0.8)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="high must be"):
        mc.compute_foot_contact_weights(p, low=0.2, high=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="low must be"):
        mc.compute_foot_contact_weights(p, low="0.2", high=0.8)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="low must be"):
        mc.compute_foot_contact_weights(p, low=None, high=0.8)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-boolean"):
        mc.compute_foot_contact_weights(np.array([[True, False]], dtype=np.bool_), low=0.25, high=0.65)


def test_extract_foot_contact_from_real_gemx_static_conf_logits() -> None:
    T = 8
    # Upstream NVlabs/GEM-X layout: (1, T, 6) = [L_ankle, L_foot, R_ankle, R_foot, L_wrist, R_wrist]
    logits = np.zeros((1, T, 6), dtype=np.float32)
    # Frame 0: Left heel planted (+4), toe lifted (-4); Right both airborne (-4, -4)
    logits[0, 0] = [4.0, -4.0, -4.0, -4.0, 10.0, 10.0]
    # Frame 1: Left toe-off (-4, +4); Right flat-foot (+6, +6)
    logits[0, 1] = [-4.0, 4.0, 6.0, 6.0, -10.0, -10.0]
    # Frame 2: Extreme logits (+/- 500) must not overflow exp()
    logits[0, 2] = [500.0, -500.0, -500.0, -500.0, 0.0, 0.0]

    saved = {"static_conf_logits": logits}
    fc = gem_runner.extract_foot_contact_from_gem_saved(saved, expected_frames=T)
    assert fc is not None
    assert fc.shape == (T, 2)
    sig4 = 1.0 / (1.0 + np.exp(-4.0))
    sig_m4 = 1.0 / (1.0 + np.exp(4.0))
    sig6 = 1.0 / (1.0 + np.exp(-6.0))
    assert fc[0, 0] == pytest.approx(sig4, abs=1e-6)  # max(heel, toe) preserves heel-strike
    assert fc[0, 1] == pytest.approx(sig_m4, abs=1e-6)
    assert fc[1, 0] == pytest.approx(sig4, abs=1e-6)  # max(heel, toe) preserves toe-off
    assert fc[1, 1] == pytest.approx(sig6, abs=1e-6)
    assert fc[2, 0] == pytest.approx(1.0, abs=1e-6)
    assert fc[2, 1] == pytest.approx(0.0, abs=1e-6)
    assert np.all((fc >= 0.0) & (fc <= 1.0))

    # Secondary fallback under model_output
    fc_nested = gem_runner.extract_foot_contact_from_gem_saved(
        {"model_output": {"static_conf_logits": logits[0]}},
        expected_frames=T,
    )
    assert fc_nested is not None and np.allclose(fc_nested, fc)

    # NaN in wrist channels (4:6) does not break valid foot channels (0:4); T=1 single-frame works
    wrist_nan = logits.copy()
    wrist_nan[0, :, 4:] = np.nan
    fc_wn = gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": wrist_nan}, expected_frames=T)
    assert fc_wn is not None and np.allclose(fc_wn, fc)
    fc_t1 = gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": logits[:, :1, :]}, expected_frames=1)
    assert fc_t1 is not None and fc_t1.shape == (1, 2)

    # Frame mismatch, NaN/Inf in foot channels, non-numeric/bool/4D/empty/absent -> clean None (never raises)
    assert gem_runner.extract_foot_contact_from_gem_saved(saved, expected_frames=T + 1) is None
    bad_nan = logits.copy()
    bad_nan[0, 3, 1] = np.nan
    assert gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": bad_nan}, expected_frames=T) is None
    bad_inf = logits.copy()
    bad_inf[0, 1, 2] = np.inf
    assert gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": bad_inf}, expected_frames=T) is None
    assert gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": "bad_logits"}) is None
    assert gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": {"a": 1}}) is None
    assert gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": np.array([None, None], dtype=object)}) is None
    assert gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": np.ones((1, T, 6), dtype=np.bool_)}) is None
    assert gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": np.zeros((1, 1, T, 6))}) is None
    assert gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": np.zeros((0, T, 6))}) is None
    assert gem_runner.extract_foot_contact_from_gem_saved({"static_conf_logits": np.zeros((T, 3))}) is None
    assert gem_runner.extract_foot_contact_from_gem_saved({"pred_soma_params_global": {}}) is None


def test_action_recipe_foot_contact_grounding_validation() -> None:
    base = {"action": "test_leap", "npz": "dummy.npz"}
    out_default = strat.validate_action_recipe(base, solver="coupled_ik")
    assert out_default["use_foot_contact_grounding"] is False
    assert out_default["foot_contact_low"] == pytest.approx(0.25)
    assert out_default["foot_contact_high"] == pytest.approx(0.65)

    out_enabled = strat.validate_action_recipe(
        {**base, "use_foot_contact_grounding": True, "foot_contact_low": 0.2, "foot_contact_high": 0.7},
        solver="coupled_ik",
    )
    assert out_enabled["use_foot_contact_grounding"] is True
    assert out_enabled["foot_contact_low"] == pytest.approx(0.2)
    assert out_enabled["foot_contact_high"] == pytest.approx(0.7)

    with pytest.raises(ValueError, match="use_foot_contact_grounding"):
        strat.validate_action_recipe({**base, "use_foot_contact_grounding": "yes"}, solver="coupled_ik")
    with pytest.raises(ValueError, match="foot_contact_low"):
        strat.validate_action_recipe({**base, "foot_contact_low": 0.8, "foot_contact_high": 0.5}, solver="coupled_ik")
    with pytest.raises(ValueError, match="foot_contact_high"):
        strat.validate_action_recipe({**base, "foot_contact_high": 1.2}, solver="coupled_ik")

    # solver="fbx" must fail closed on all three Slice 4 keys
    for key, val in (
        ("use_foot_contact_grounding", True),
        ("foot_contact_low", 0.2),
        ("foot_contact_high", 0.7),
    ):
        with pytest.raises(ValueError, match="Unknown or unsupported ActionRecipe key"):
            strat.validate_action_recipe({"fbx": "walk.fbx", key: val}, solver="fbx")


def test_gate_foot_contact_by_height_preserves_stance_and_unpins_airborne_apex() -> None:
    # Penetrating or near-floor stance (<= 0.05 m above floor_z) keeps full weight
    wl, wr = mc.gate_foot_contact_by_height(1.0, 0.8, -0.04, 0.04, floor_z=0.002)
    assert wl == pytest.approx(1.0)
    assert wr == pytest.approx(0.8)

    # Slow-mo airborne apex (>= 0.11 m above floor_z) is unpinned even when velocity-static fc=1.0
    wl_air, wr_air = mc.gate_foot_contact_by_height(1.0, 1.0, 0.14, 0.22, floor_z=0.002)
    assert wl_air == pytest.approx(0.0)
    assert wr_air == pytest.approx(0.0)

    # Midpoint of [0.05, 0.11] band gives exact C1 smoothstep 0.5
    wl_mid, wr_mid = mc.gate_foot_contact_by_height(1.0, 0.5, 0.082, 0.082, floor_z=0.002)
    assert wl_mid == pytest.approx(0.5)
    assert wr_mid == pytest.approx(0.25)

    # Unilateral anti-penetration: fast push-off foot penetrating below floor_z lifts even when w=0.0,
    # smoothstep midpoint at -penetration_ramp_m/2 equals 0.5, and hovering foot with w=0.0 stays 0.0
    wl_pen, wr_hov = mc.gate_foot_contact_by_height(0.0, 0.0, -0.025, 0.05, floor_z=0.002)
    assert wl_pen == pytest.approx(1.0)
    assert wr_hov == pytest.approx(0.0)
    wl_pen_mid, wr_pen_mid = mc.gate_foot_contact_by_height(
        0.0, 0.0, 0.002 - 0.0075, 0.002 - 0.0075, floor_z=0.002, penetration_ramp_m=0.015
    )
    assert wl_pen_mid == pytest.approx(0.5)
    assert wr_pen_mid == pytest.approx(0.5)

    # Invalid bounds, non-finite values, and booleans fail closed
    with pytest.raises(ValueError, match="height_low_m"):
        mc.gate_foot_contact_by_height(1.0, 1.0, 0.0, 0.0, height_low_m=0.11, height_high_m=0.05)
    with pytest.raises(ValueError, match="height_low_m"):
        mc.gate_foot_contact_by_height(1.0, 1.0, 0.0, 0.0, height_low_m=-0.01, height_high_m=0.11)
    with pytest.raises(ValueError, match="penetration_ramp_m"):
        mc.gate_foot_contact_by_height(1.0, 1.0, 0.0, 0.0, penetration_ramp_m=0.0)
    with pytest.raises(ValueError, match="w_left"):
        mc.gate_foot_contact_by_height(float("nan"), 0.0, 0.01, 0.01)
    with pytest.raises(ValueError, match="height_low_m"):
        mc.gate_foot_contact_by_height(1.0, 1.0, 0.20, 0.20, height_low_m=float("nan"))
    with pytest.raises(ValueError, match="height_low_m"):
        mc.gate_foot_contact_by_height(1.0, 1.0, 0.0, 0.0, height_low_m=False, height_high_m=True)
