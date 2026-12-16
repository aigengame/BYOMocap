from __future__ import annotations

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

import motion_contract as mc  # noqa: E402
import motion_filters as mf  # noqa: E402
import retarget_strategies as strat  # noqa: E402


def _assert_proper_so3(R: np.ndarray, tol: float = 1e-10) -> None:
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), R.shape)
    orth_err = float(np.max(np.abs(np.matmul(np.swapaxes(R, -1, -2), R) - eye)))
    dets = np.linalg.det(R)
    assert orth_err < tol, f"Rotation matrices not orthonormal: max |R^T R - I| = {orth_err}"
    assert float(np.min(dets)) > 1.0 - tol, f"Proper det=+1 violated: min det = {float(np.min(dets))}"


def test_isolated_import_of_retarget_strategies_and_motion_filters() -> None:
    """REV-1 regression: importing directly via importlib without scripts/local on sys.path must succeed."""
    code = (
        "import importlib.util, pathlib, sys\n"
        f"p = pathlib.Path({str(SCRIPTS_LOCAL / 'retarget_strategies.py')!r})\n"
        "spec = importlib.util.spec_from_file_location('isolated_strat', p)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['isolated_strat'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "cfg = mod.validate_action_recipe({'action': 'a', 'npz': 'x.npz', 'denoise_mode': 'adaptive'}, solver='coupled_ik')\n"
        "assert cfg['denoise_mode'] == 'adaptive'\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"Isolated import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_fixed_denoise_preserves_bit_for_bit_legacy_behavior() -> None:
    npz_path = REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"
    m = mc.load_canonical_motion(npz_path)
    pos = m.joint_pos_world[:40]
    rot = m.joint_rot_world[:40]
    tr = m.root_transl[:40]
    grid = np.linspace(0.0, len(pos) - 1, 30, dtype=np.float64)

    # Legacy fixed-sigma Gaussian baseline
    legacy_tr = strat.gaussian_smooth_1d(tr, sigma=1.2)
    legacy_pos = strat.gaussian_smooth_1d(pos, sigma=1.2)
    legacy_rot_rs = mc.smooth_and_resample_rotations(rot, grid, sigma=1.2)

    # Default ActionRecipe now uses `adaptive`; explicit `fixed` matches Gaussian smoothing bit-for-bit
    reg = strat.create_default_registry()
    default_cfg = strat.validate_action_recipe(
        {"action": "default_check", "npz": str(npz_path)},
        solver="coupled_ik",
        registry=reg,
    )
    assert default_cfg["denoise_mode"] == "adaptive"

    cfg = strat.validate_action_recipe(
        {"action": "fixed_check", "npz": str(npz_path), "denoise_mode": "fixed"},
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
    speed = mf.compute_speed_envelope(pos, fps=30.0)
    sigma = mf.compute_adaptive_sigma_frames(speed, fps=30.0)
    sm = mf.adaptive_gaussian_smooth_1d(pos, sigma)

    assert int(np.argmax(sm[:, 0])) == center
    # Output must remain symmetric around the pulse center
    assert np.allclose(sm[:, 0], sm[::-1, 0], atol=1e-12)


def test_adaptive_denoise_is_fps_invariant_across_24_and_30_fps() -> None:
    """REV-6: verify FPS-invariance on joint_pos_world, root_transl, AND SO(3) joint_rot_world."""
    duration_s = 2.0
    cfg = {
        "denoise_mode": "adaptive",
        "denoise_tau_still_s": 0.08,
        "denoise_tau_fast_s": 0.015,
        "denoise_v_ref_mps": 0.5,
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
        tr = np.stack([0.1 * disp, np.zeros_like(disp), disp], axis=1)
        return t, pos, rot, tr

    t24, p24, r24, tr24 = _sample_continuous(24.0)
    t30, p30, r30, tr30 = _sample_continuous(30.0)

    res24 = mf.denoise_motion_adaptive(p24, r24, tr24, 24.0, cfg)
    res30 = mf.denoise_motion_adaptive(p30, r30, tr30, 30.0, cfg)

    # Compare at common physical timestamps (interior avoiding endpoint discretization)
    t_eval = np.linspace(0.15, 1.85, 69, dtype=np.float64)
    z24 = np.interp(t_eval, t24, res24.joint_pos_world[:, 0, 2])
    z30 = np.interp(t_eval, t30, res30.joint_pos_world[:, 0, 2])
    assert float(np.max(np.abs(z24 - z30))) < 5e-3  # < 5 mm across 24 vs 30 fps

    tr24_eval = np.column_stack([np.interp(t_eval, t24, res24.root_transl[:, c]) for c in range(3)])
    tr30_eval = np.column_stack([np.interp(t_eval, t30, res30.root_transl[:, c]) for c in range(3)])
    assert float(np.max(np.linalg.norm(tr24_eval - tr30_eval, axis=-1))) < 5e-3

    # Geodesic rotation agreement on joint 0 across 24 vs 30 fps
    grid24 = t_eval * 24.0
    grid30 = t_eval * 30.0
    rot24_eval = mc.resample_rotations_at_grid(res24.joint_rot_world, grid24)[:, 0]
    rot30_eval = mc.resample_rotations_at_grid(res30.joint_rot_world, grid30)[:, 0]
    rel_tr = np.trace(np.matmul(np.swapaxes(rot24_eval, -1, -2), rot30_eval), axis1=-2, axis2=-1)
    geodesic_deg = np.degrees(np.arccos(np.clip(0.5 * (rel_tr - 1.0), -1.0, 1.0)))
    assert float(np.max(geodesic_deg)) < 1.0

    v24_peak = float(np.max(np.gradient(res24.joint_pos_world[:, 0, 2], 1.0 / 24.0)))
    v30_peak = float(np.max(np.gradient(res30.joint_pos_world[:, 0, 2], 1.0 / 30.0)))
    assert abs(v24_peak - v30_peak) / max(v24_peak, v30_peak) < 0.03


@pytest.mark.parametrize(
    ("filename", "example_sigma", "min_peak_retention"),
    [
        ("thrust_gem_soma_canonical_v3.npz", 0.9, 0.89),
        ("leap_slam_gem_soma_canonical_v3.npz", 0.8, 0.93),
    ],
)
def test_adaptive_denoise_improves_bundled_gem_soma_clips(
    filename: str,
    example_sigma: float,
    min_peak_retention: float,
) -> None:
    """REV-5 & REV-6: evaluate on a shared raw-velocity mask against both example sigma and 1.2."""
    m = mc.load_canonical_motion(REPO_ROOT / "showcase" / "data" / filename)
    fps = m.fps
    res_fix_ex = mf.denoise_motion_fixed(
        m.joint_pos_world, m.joint_rot_world, m.root_transl, fps, {"smooth_sigma": example_sigma}
    )
    res_fix_12 = mf.denoise_motion_fixed(
        m.joint_pos_world, m.joint_rot_world, m.root_transl, fps, {"smooth_sigma": 1.2}
    )
    res_adp = mf.denoise_motion_adaptive(m.joint_pos_world, m.joint_rot_world, m.root_transl, fps, {})
    _assert_proper_so3(res_adp.joint_rot_world)

    idx_hips = m.joint_index("hips")
    idx_wr = m.joint_index("hand.R")

    # Shared low-speed mask computed ONCE from raw motion (REV-6)
    v_raw = np.linalg.norm(np.diff(m.joint_pos_world, axis=0) * fps, axis=-1)
    v_mid_raw = 0.5 * (v_raw[:-1, idx_hips] + v_raw[1:, idx_hips])
    still_mask = v_mid_raw < np.percentile(v_mid_raw, 40)

    def _stats(pos: np.ndarray) -> tuple[float, float]:
        a2 = np.diff(pos, n=2, axis=0) * (fps**2)
        v = np.linalg.norm(np.diff(pos, axis=0) * fps, axis=-1)
        still_rms = float(np.sqrt(np.mean(np.sum(a2[still_mask, idx_hips] ** 2, axis=-1))))
        peak_wr = float(np.max(v[:, idx_wr]))
        return still_rms, peak_wr

    raw_still, raw_peak = _stats(m.joint_pos_world)
    fix_ex_still, fix_ex_peak = _stats(res_fix_ex.joint_pos_world)
    fix_12_still, fix_12_peak = _stats(res_fix_12.joint_pos_world)
    adp_still, adp_peak = _stats(res_adp.joint_pos_world)

    # Cuts still hips jitter by >= 60% vs raw AND strictly outperforms both fixed baselines
    assert adp_still <= raw_still * 0.40
    assert adp_still < fix_ex_still
    assert adp_still < fix_12_still
    # Preserves peak wrist velocity strictly better than both fixed baselines and meets Issue #36 target
    assert adp_peak > fix_ex_peak
    assert adp_peak > fix_12_peak
    assert adp_peak / raw_peak >= min_peak_retention


def test_adaptive_denoise_edge_cases_and_bounds() -> None:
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

    # REV-3: reject -inf / negative sigma_frames and bad direct compute_adaptive_sigma_frames inputs
    with pytest.raises(ValueError, match="non-finite"):
        mf.adaptive_gaussian_smooth_1d(pos, np.full((T, 3), -np.inf))
    bad_sig = np.full((T, 3), 2.0)
    bad_sig[0, 0] = -np.inf
    with pytest.raises(ValueError, match="non-finite"):
        mf.adaptive_gaussian_smooth_1d(pos, bad_sig)
    with pytest.raises(ValueError, match="non-negative"):
        mf.adaptive_gaussian_smooth_1d(pos, np.full((T, 3), -0.5))
    with pytest.raises(ValueError):
        mf.compute_adaptive_sigma_frames(np.zeros((T, 3)), 30.0, tau_fast_s=-0.05)
    with pytest.raises(ValueError):
        mf.compute_adaptive_sigma_frames(np.zeros((T, 3)), 30.0, tau_still_s=float("inf"))
    with pytest.raises(ValueError, match="non-finite"):
        mf.compute_adaptive_sigma_frames(np.array([0.0, np.nan]), 30.0)

    # REV-3: antipodal zero-norm quaternion cancellation falls back cleanly to q_fallback
    q_fb = np.array([[[1.0, 0.0, 0.0, 0.0]]])
    q_zero = np.zeros_like(q_fb)
    q_out = mf._normalize_quats_with_fallback(q_zero, q_fb)
    assert np.allclose(q_out, q_fb)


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
            "denoise_v_ref_mps": 0.6,
        },
        solver="coupled_ik",
        registry=reg,
    )
    assert ok_cfg["denoise_mode"] == "adaptive"

    # FBX solver fails closed on denoise_* keys
    with pytest.raises(ValueError, match="Unknown or unsupported ActionRecipe key"):
        strat.validate_action_recipe(
            {"action": "fbx_bad", "fbx": "a.fbx", "denoise_mode": "adaptive"},
            solver="fbx",
            registry=reg,
        )

    # Fail-closed validation cases (including REV-3 tau cap & removed denoise_vel_smooth_s key)
    bad_cases = [
        {"denoise_mode": "nonexistent"},
        {"denoise_mode": ""},
        {"denoise_tau_still_s": -0.01},
        {"denoise_tau_still_s": 5.0},
        {"denoise_tau_fast_s": 0.10, "denoise_tau_still_s": 0.05},
        {"denoise_v_ref_mps": 0.0},
        {"denoise_v_ref_mps": True},
        {"denoise_vel_smooth_s": 0.03},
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

    # REV-2: validate_denoised_motion coerces Python lists -> float64 ndarrays and enforces quat invariants
    q_id = np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0]), (6, 2, 4)).copy()
    q_flipped = q_id.copy()
    q_flipped[1::2] *= -1.0  # alternating sign flips must be normalized to continuous hemisphere
    coerced = mf.validate_denoised_motion(
        mf.DenoisedMotion(
            joint_pos_world=pos.tolist(),
            joint_rot_world=rot.tolist(),
            root_transl=tr.tolist(),
            joint_quat_world=q_flipped.tolist(),
        ),
        expected_pos_shape=pos.shape,
        expected_rot_shape=rot.shape,
        expected_transl_shape=tr.shape,
        strategy_name="list_plugin",
    )
    assert isinstance(coerced.joint_pos_world, np.ndarray) and coerced.joint_pos_world.dtype == np.float64
    assert coerced.joint_quat_world is not None
    assert np.all(np.sum(coerced.joint_quat_world[1:] * coerced.joint_quat_world[:-1], axis=-1) > 0.0)

    # REV-2: empty T=0 fails cleanly
    with pytest.raises(ValueError, match="at least 1 frame"):
        mf.validate_denoised_motion(
            mf.DenoisedMotion(
                joint_pos_world=np.zeros((0, 2, 3)),
                joint_rot_world=np.zeros((0, 2, 3, 3)),
                root_transl=np.zeros((0, 3)),
            ),
            expected_pos_shape=(0, 2, 3),
            expected_rot_shape=(0, 2, 3, 3),
            expected_transl_shape=(0, 3),
            strategy_name="empty",
        )

    # REV-2: zero-norm, NaN (distinct error message!), and rot-inconsistent quats fail closed
    with pytest.raises(ValueError, match="non-unit"):
        mf.validate_denoised_motion(
            mf.DenoisedMotion(joint_pos_world=pos, joint_rot_world=rot, root_transl=tr, joint_quat_world=np.zeros((6, 2, 4))),
            expected_pos_shape=pos.shape,
            expected_rot_shape=rot.shape,
            expected_transl_shape=tr.shape,
            strategy_name="zero_q",
        )
    q_nan = q_id.copy()
    q_nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN/Inf"):
        mf.validate_denoised_motion(
            mf.DenoisedMotion(joint_pos_world=pos, joint_rot_world=rot, root_transl=tr, joint_quat_world=q_nan),
            expected_pos_shape=pos.shape,
            expected_rot_shape=rot.shape,
            expected_transl_shape=tr.shape,
            strategy_name="nan_q",
        )
    q_wrong = np.broadcast_to(np.array([0.0, 1.0, 0.0, 0.0]), (6, 2, 4)).copy()  # 180 deg != identity rot
    with pytest.raises(ValueError, match="inconsistent"):
        mf.validate_denoised_motion(
            mf.DenoisedMotion(joint_pos_world=pos, joint_rot_world=rot, root_transl=tr, joint_quat_world=q_wrong),
            expected_pos_shape=pos.shape,
            expected_rot_shape=rot.shape,
            expected_transl_shape=tr.shape,
            strategy_name="wrong_q",
        )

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
