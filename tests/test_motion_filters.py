from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
if str(SCRIPTS_LOCAL) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_LOCAL))

import motion_contract as mc  # noqa: E402
import motion_filters as mf  # noqa: E402
import retarget_strategies as strat  # noqa: E402


def _assert_proper_so3(R: np.ndarray, tol: float = 1e-10) -> None:
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), R.shape)
    orth_err = float(np.max(np.abs(np.matmul(np.swapaxes(R, -1, -2), R) - eye)))
    dets = np.linalg.det(R)
    assert orth_err < tol, f"Rotation matrices not orthonormal: max |R^T R - I| = {orth_err}"
    assert float(np.min(dets)) > 1.0 - tol, f"Proper det=+1 violated: min det = {float(np.min(dets))}"


def test_fixed_denoise_preserves_bit_for_bit_legacy_behavior() -> None:
    npz_path = REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"
    m = mc.load_canonical_motion(npz_path)
    pos = m.joint_pos_world[:40]
    rot = m.joint_rot_world[:40]
    tr = m.root_transl[:40]
    grid = np.linspace(0.0, len(pos) - 1, 30, dtype=np.float64)

    # Legacy path
    legacy_tr = strat.gaussian_smooth_1d(tr, sigma=1.2)
    legacy_pos = strat.gaussian_smooth_1d(pos, sigma=1.2)
    legacy_rot_rs = mc.smooth_and_resample_rotations(rot, grid, sigma=1.2)

    # New StrategyRegistry default fixed path
    reg = strat.create_default_registry()
    cfg = strat.validate_action_recipe(
        {"action": "legacy_check", "npz": str(npz_path)},
        solver="coupled_ik",
        registry=reg,
    )
    assert cfg["denoise_mode"] == "fixed"
    res = reg.get_denoise_strategy(cfg["denoise_mode"])(pos, rot, tr, m.fps, cfg)
    assert res.joint_quat_world is not None
    new_rot_rs = mc.resample_quats_to_mat3(res.joint_quat_world, grid)

    assert np.array_equal(res.root_transl, legacy_tr)
    assert np.array_equal(res.joint_pos_world, legacy_pos)
    assert np.array_equal(new_rot_rs, legacy_rot_rs)
    _assert_proper_so3(res.joint_rot_world)


def test_adaptive_denoise_so3_orthonormality_across_hemisphere_flip() -> None:
    T, J = 45, 4
    fps = 30.0
    t = np.arange(T, dtype=np.float64) / fps
    # Full 360-degree spin crossing the pi/-pi quaternion hemisphere boundary
    angles = np.linspace(0.0, 2.0 * math.pi, T)
    aa = np.zeros((T, J, 3), dtype=np.float64)
    aa[:, 0, 1] = angles
    aa[:, 1, 0] = 0.8 * np.sin(2.0 * math.pi * t)
    aa[:, 2, 2] = angles * 0.5
    aa[:, 3, 1] = 0.05 * np.sin(12.0 * math.pi * t)  # high-freq small jitter
    rot = mc.rodrigues_batch(aa)

    pos = np.zeros((T, J, 3), dtype=np.float64)
    pos[:, 0, 2] = 0.5 * np.sin(math.pi * t / t[-1])
    pos[:, 3, 0] = 0.002 * np.sin(14.0 * math.pi * t)
    tr = pos[:, 0].copy()

    res = mf.denoise_motion_adaptive(pos, rot, tr, fps, {})
    _assert_proper_so3(res.joint_rot_world)
    assert res.joint_quat_world is not None
    q_norms = np.linalg.norm(res.joint_quat_world, axis=-1)
    assert np.allclose(q_norms, 1.0, atol=1e-12)


def test_adaptive_gaussian_is_zero_phase() -> None:
    T = 61
    center = 30
    idx = np.arange(T, dtype=np.float64)
    # Symmetric Gaussian strike pulse centered at frame 30
    pulse = np.exp(-0.5 * ((idx - center) / 4.0) ** 2)[:, None]
    pos = np.concatenate([pulse, np.zeros((T, 2))], axis=1)
    speed = mf.compute_speed_envelope(pos, fps=30.0, vel_smooth_s=0.03)
    sigma = mf.compute_adaptive_sigma_frames(speed, fps=30.0)
    sm = mf.adaptive_gaussian_smooth_1d(pos, sigma)

    assert int(np.argmax(sm[:, 0])) == center
    # Output must remain symmetric around the pulse center
    assert np.allclose(sm[:, 0], sm[::-1, 0], atol=1e-12)


def test_adaptive_denoise_is_fps_invariant_across_24_and_30_fps() -> None:
    duration_s = 2.0
    cfg = {
        "denoise_mode": "adaptive",
        "denoise_tau_still_s": 0.08,
        "denoise_tau_fast_s": 0.015,
        "denoise_v_ref_mps": 1.2,
        "denoise_vel_smooth_s": 0.03,
    }

    def _sample_continuous(fps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        T = int(round(duration_s * fps)) + 1
        t = np.linspace(0.0, duration_s, T, dtype=np.float64)
        # Smooth strike displacement centered at t=1.0s (peak velocity ~3.0 m/s) + still holds
        disp = 0.6 / (1.0 + np.exp(-20.0 * (t - 1.0)))
        pos = np.zeros((T, 2, 3), dtype=np.float64)
        pos[:, 0, 2] = disp  # fast joint
        pos[:, 1, 1] = 1.0  # static joint
        aa = np.zeros((T, 2, 3), dtype=np.float64)
        aa[:, 0, 0] = 1.4 * disp
        rot = mc.rodrigues_batch(aa)
        return t, pos, rot, pos[:, 0].copy()

    t24, p24, r24, tr24 = _sample_continuous(24.0)
    t30, p30, r30, tr30 = _sample_continuous(30.0)

    res24 = mf.denoise_motion_adaptive(p24, r24, tr24, 24.0, cfg)
    res30 = mf.denoise_motion_adaptive(p30, r30, tr30, 30.0, cfg)

    # Compare at common physical timestamps (interior avoiding endpoint discretization)
    t_eval = np.linspace(0.15, 1.85, 69, dtype=np.float64)
    z24 = np.interp(t_eval, t24, res24.joint_pos_world[:, 0, 2])
    z30 = np.interp(t_eval, t30, res30.joint_pos_world[:, 0, 2])
    assert float(np.max(np.abs(z24 - z30))) < 5e-3  # < 5 mm difference across 24 vs 30 fps

    v24_peak = float(np.max(np.gradient(res24.joint_pos_world[:, 0, 2], 1.0 / 24.0)))
    v30_peak = float(np.max(np.gradient(res30.joint_pos_world[:, 0, 2], 1.0 / 30.0)))
    assert abs(v24_peak - v30_peak) / max(v24_peak, v30_peak) < 0.03


@pytest.mark.parametrize(
    ("filename", "min_peak_retention"),
    [
        ("thrust_gem_soma_canonical_v3.npz", 0.80),
        ("leap_slam_gem_soma_canonical_v3.npz", 0.88),
    ],
)
def test_adaptive_denoise_improves_bundled_gem_soma_clips(filename: str, min_peak_retention: float) -> None:
    m = mc.load_canonical_motion(REPO_ROOT / "showcase" / "data" / filename)
    fps = m.fps
    res_fix = mf.denoise_motion_fixed(m.joint_pos_world, m.joint_rot_world, m.root_transl, fps, {"smooth_sigma": 1.2})
    res_adp = mf.denoise_motion_adaptive(m.joint_pos_world, m.joint_rot_world, m.root_transl, fps, {})
    _assert_proper_so3(res_adp.joint_rot_world)

    idx_hips = m.joint_index("hips")
    idx_wr = m.joint_index("hand.R")

    def _stats(pos: np.ndarray) -> tuple[float, float]:
        a2 = np.diff(pos, n=2, axis=0) * (fps**2)
        v = np.linalg.norm(np.diff(pos, axis=0) * fps, axis=-1)
        v_mid = 0.5 * (v[:-1, idx_hips] + v[1:, idx_hips])
        still = v_mid < np.percentile(v_mid, 40)
        still_rms = float(np.sqrt(np.mean(np.sum(a2[still, idx_hips] ** 2, axis=-1))))
        peak_wr = float(np.max(v[:, idx_wr]))
        return still_rms, peak_wr

    raw_still, raw_peak = _stats(m.joint_pos_world)
    fix_still, fix_peak = _stats(res_fix.joint_pos_world)
    adp_still, adp_peak = _stats(res_adp.joint_pos_world)

    # Cuts still hips jitter by >= 50% vs raw AND strictly outperforms fixed sigma=1.2
    assert adp_still <= raw_still * 0.50
    assert adp_still < fix_still
    # Preserves peak wrist velocity strictly better than fixed sigma=1.2
    assert adp_peak > fix_peak
    assert adp_peak / raw_peak >= min_peak_retention


def test_adaptive_denoise_edge_cases() -> None:
    # Short clips (T=1, T=2) and zero-tau passthrough
    for T in (1, 2):
        pos = np.ones((T, 2, 3), dtype=np.float64)
        rot = np.broadcast_to(np.eye(3, dtype=np.float64), (T, 2, 3, 3)).copy()
        tr = np.ones((T, 3), dtype=np.float64)
        res = mf.denoise_motion_adaptive(pos, rot, tr, 30.0, {})
        assert np.allclose(res.joint_pos_world, pos)
        _assert_proper_so3(res.joint_rot_world)

    # tau_still == tau_fast == 0 is exact identity
    T = 10
    rng = np.random.default_rng(7)
    pos = rng.normal(size=(T, 3, 3))
    rot = mc.rodrigues_batch(rng.normal(scale=0.3, size=(T, 3, 3)))
    tr = rng.normal(size=(T, 3))
    res0 = mf.denoise_motion_adaptive(
        pos,
        rot,
        tr,
        30.0,
        {"denoise_tau_still_s": 0.0, "denoise_tau_fast_s": 0.0},
    )
    assert np.allclose(res0.joint_pos_world, pos, atol=1e-12)
    assert np.allclose(res0.joint_rot_world, rot, atol=1e-12)
    assert np.allclose(res0.root_transl, tr, atol=1e-12)


def test_action_recipe_denoise_validation_and_plugin_extensibility(tmp_path: Path) -> None:
    reg = strat.create_default_registry()
    assert set(reg.list_denoise_strategies()) >= {"fixed", "adaptive"}

    ok_cfg = strat.validate_action_recipe(
        {
            "action": "adp_clip",
            "npz": "clip.npz",
            "denoise_mode": "adaptive",
            "denoise_tau_still_s": 0.09,
            "denoise_tau_fast_s": 0.02,
            "denoise_v_ref_mps": 1.5,
            "denoise_vel_smooth_s": 0.025,
        },
        solver="coupled_ik",
        registry=reg,
    )
    assert ok_cfg["denoise_mode"] == "adaptive"

    # Fail-closed validation cases
    bad_cases = [
        {"denoise_mode": "nonexistent"},
        {"denoise_mode": ""},
        {"denoise_tau_still_s": -0.01},
        {"denoise_tau_fast_s": 0.10, "denoise_tau_still_s": 0.05},
        {"denoise_v_ref_mps": 0.0},
        {"denoise_v_ref_mps": True},
        {"denoise_vel_smooth_s": float("nan")},
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            strat.validate_action_recipe({"action": "bad", "npz": "clip.npz", **bad}, solver="coupled_ik", registry=reg)

    # Custom `--plugin` denoise strategy registration
    plugin_file = tmp_path / "custom_denoise_plugin.py"
    plugin_file.write_text(
        "import motion_filters as mf\n"
        "def _passthrough(pos, rot, tr, fps, cfg):\n"
        "    return mf.DenoisedMotion(joint_pos_world=pos.copy(), joint_rot_world=rot.copy(), root_transl=tr.copy())\n"
        "def register(registry):\n"
        "    registry.register_denoise_strategy('my_passthrough', _passthrough)\n",
        encoding="utf-8",
    )
    reg_p = strat.create_default_registry([plugin_file])
    assert "my_passthrough" in reg_p.list_denoise_strategies()
    cfg_p = strat.validate_action_recipe(
        {"action": "plug_clip", "npz": "clip.npz", "denoise_mode": "my_passthrough"},
        solver="coupled_ik",
        registry=reg_p,
    )
    pos = np.zeros((6, 2, 3), dtype=np.float64)
    rot = np.broadcast_to(np.eye(3, dtype=np.float64), (6, 2, 3, 3)).copy()
    tr = np.zeros((6, 3), dtype=np.float64)
    res_p = mf.validate_denoised_motion(
        reg_p.get_denoise_strategy("my_passthrough")(pos, rot, tr, 30.0, cfg_p),
        expected_pos_shape=pos.shape,
        expected_rot_shape=rot.shape,
        expected_transl_shape=tr.shape,
        strategy_name="my_passthrough",
    )
    assert res_p.joint_quat_world is None

    # Invalid plugin output (reflection matrix det = -1) fails closed
    bad_rot = rot.copy()
    bad_rot[0, 0, 0, 0] = -1.0
    with pytest.raises(ValueError, match="non-SO\\(3\\)"):
        mf.validate_denoised_motion(
            mf.DenoisedMotion(joint_pos_world=pos, joint_rot_world=bad_rot, root_transl=tr),
            expected_pos_shape=pos.shape,
            expected_rot_shape=rot.shape,
            expected_transl_shape=tr.shape,
            strategy_name="bad_plugin",
        )
