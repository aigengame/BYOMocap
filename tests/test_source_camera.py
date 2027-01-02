from __future__ import annotations

import math
import subprocess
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

import motion_contract as mc  # noqa: E402
import run_gem_soma_extract as gem_runner  # noqa: E402


def _make_sample_camera() -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    W, H = 1920, 1080
    # Slightly off-center principal point and non-square focal length to test shift_x/y & pixel_aspect
    K = np.array(
        [
            [1420.0, 0.0, 982.5],
            [0.0, 1410.0, 526.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # 35-deg oblique tripod camera at C_yup = (1.6, 1.45, 2.5) looking toward (0, 0.9, 0)
    C_yup = np.array([1.6, 1.45, 2.5], dtype=np.float64)
    target = np.array([0.0, 0.9, 0.0], dtype=np.float64)
    z_cv = target - C_yup
    z_cv /= np.linalg.norm(z_cv)
    up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_cv = np.cross(z_cv, up_world)
    x_cv /= np.linalg.norm(x_cv)
    y_cv = np.cross(z_cv, x_cv)  # points downward in OpenCV camera frame
    R_w2c = np.vstack([x_cv, y_cv, z_cv])
    t_w2c = -(R_w2c @ C_yup)
    return K, R_w2c, t_w2c, (W, H)


def test_canonical_motion_v3_camera_roundtrip_and_validation(tmp_path: Path) -> None:
    K, R_w2c, t_w2c, wh = _make_sample_camera()
    src = mc.load_canonical_motion(REPO_ROOT / "showcase" / "data" / "thrust_gem_soma_canonical_v3.npz")
    # Bundled live Colab L4 GEM-SOMA showcase NPZ carries real virtual camera metadata
    assert src.has_camera is True
    assert src.cam_wh == (1920, 1080)
    assert src.cam_R_w2c is not None and float(np.linalg.det(src.cam_R_w2c)) == pytest.approx(1.0, abs=1e-4)

    # Stripping camera metadata degrades has_camera cleanly to False
    src.cam_K = src.cam_R_w2c = src.cam_t_w2c = src.cam_wh = None
    assert src.has_camera is False

    src.cam_K = K
    src.cam_R_w2c = R_w2c
    src.cam_t_w2c = t_w2c
    src.cam_wh = wh
    assert src.has_camera is True

    out_npz = tmp_path / "with_camera_v3.npz"
    mc.save_canonical_motion_v3(src, out_npz)
    reloaded = mc.load_canonical_motion(out_npz)
    assert reloaded.has_camera is True
    assert reloaded.cam_wh == wh
    assert np.allclose(reloaded.cam_K, K, atol=1e-4)
    assert np.allclose(reloaded.cam_R_w2c, R_w2c, atol=1e-5)
    assert np.allclose(reloaded.cam_t_w2c, t_w2c, atol=1e-5)

    # All-or-none partial camera metadata fails closed
    src.cam_wh = None
    with pytest.raises(ValueError, match="all four fields"):
        mc.validate_canonical_motion(src)

    # Non-SO(3) camera rotation fails closed
    src.cam_wh = wh
    src.cam_R_w2c = -R_w2c
    with pytest.raises(ValueError, match="SO\\(3\\)"):
        mc.validate_canonical_motion(src)

    # Non-positive focal length fails closed
    src.cam_R_w2c = R_w2c
    bad_K = K.copy()
    bad_K[0, 0] = 0.0
    src.cam_K = bad_K
    with pytest.raises(ValueError, match="focal lengths"):
        mc.validate_canonical_motion(src)


    # Skewed cam_K fails closed
    bad_skew = K.copy()
    bad_skew[0, 1] = 0.5
    src.cam_K = bad_skew
    with pytest.raises(ValueError, match="zero-skew"):
        mc.validate_canonical_motion(src)

    # Boolean cam_wh in NPZ fails closed on load (never coerced to (1, 1))
    bad_wh_npz = tmp_path / "bool_cam_wh_v3.npz"
    with np.load(out_npz) as z:
        payload = {k: z[k] for k in z.files}
    payload["cam_wh"] = np.array([True, True], dtype=np.bool_)
    np.savez_compressed(bad_wh_npz, **payload)
    with pytest.raises(ValueError, match="integer cam_wh"):
        mc.load_canonical_motion(bad_wh_npz)


@pytest.mark.parametrize(
    ("fx", "fy", "cx", "cy"),
    [
        (1420.0, 1410.0, 982.5, 526.0),
        (1400.0, 1100.0, 1100.0, 400.0),  # strong non-square + off-center principal point (REV-2)
    ],
)
def test_canonical_camera_to_blender_pose_matches_opencv_projection_exactly(
    fx: float, fy: float, cx: float, cy: float
) -> None:
    _, R_w2c, t_w2c, (W, H) = _make_sample_camera()
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    yaw_deg = -73.5
    anchor_yup = np.array([0.12, 0.92, -0.05], dtype=np.float64)
    anchor_bl = np.array([0.03, -0.04, 0.98], dtype=np.float64)
    scale = 1.07

    pose = mc.canonical_camera_to_blender_pose(
        K,
        R_w2c,
        t_w2c,
        (W, H),
        yaw_deg=yaw_deg,
        anchor_yup=anchor_yup,
        anchor_bl=anchor_bl,
        scale=scale,
    )
    # Verify proper SO(3) camera rotation
    assert float(np.max(np.abs(pose.rotation_matrix.T @ pose.rotation_matrix - np.eye(3)))) < 1e-12
    assert float(np.linalg.det(pose.rotation_matrix)) == pytest.approx(1.0, abs=1e-12)

    # Project 5 test points in canonical Y-up world through OpenCV vs. exact Blender pinhole model
    rng = np.random.default_rng(123)
    pts_yup = anchor_yup[None, :] + rng.uniform(-0.6, 0.6, size=(5, 3))
    yaw_rad = math.radians(yaw_deg)
    R_yaw = np.array(
        [
            [math.cos(yaw_rad), -math.sin(yaw_rad), 0.0],
            [math.sin(yaw_rad), math.cos(yaw_rad), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    R_yup2bl = R_yaw @ mc._R_YUP_TO_BL

    for p_yup in pts_yup:
        # 1. Ground-truth OpenCV projection
        p_cv = R_w2c @ p_yup + t_w2c
        u_cv = K[0, 0] * (p_cv[0] / p_cv[2]) + K[0, 2]
        v_cv = K[1, 1] * (p_cv[1] / p_cv[2]) + K[1, 2]

        # 2. Exact Blender sensor-space projection (shift_y applied BEFORE pixel_aspect_y scaling)
        p_bl = anchor_bl + scale * (R_yup2bl @ (p_yup - anchor_yup))
        p_blcam = pose.rotation_matrix.T @ (p_bl - pose.location)
        assert p_blcam[2] < 0.0  # in front of Blender camera (-Z)
        z_fwd = -p_blcam[2]
        x_s = (p_blcam[0] / z_fwd) * (pose.lens_mm / pose.sensor_width_mm)
        y_s = (p_blcam[1] / z_fwd) * (pose.lens_mm / pose.sensor_width_mm)
        u_norm = (x_s - pose.shift_x) + 0.5
        v_norm_up = (y_s - pose.shift_y) / (H * pose.pixel_aspect_y / W) + 0.5
        u_bl = u_norm * W
        v_bl = (1.0 - v_norm_up) * H

        assert abs(u_bl - u_cv) < 1e-6, f"u mismatch: {u_bl} vs {u_cv}"
        assert abs(v_bl - v_cv) < 1e-6, f"v mismatch: {v_bl} vs {v_cv}"


def test_canonical_camera_to_blender_pose_rejects_invalid_inputs() -> None:
    K, R_w2c, t_w2c, wh = _make_sample_camera()
    nan_K = K.copy()
    nan_K[0, 0] = np.nan
    with pytest.raises(ValueError, match="cam_K"):
        mc.canonical_camera_to_blender_pose(nan_K, R_w2c, t_w2c, wh)

    with pytest.raises(ValueError, match="SO\\(3\\)"):
        mc.canonical_camera_to_blender_pose(K, -R_w2c, t_w2c, wh)

    with pytest.raises(ValueError, match="cam_t_w2c"):
        mc.canonical_camera_to_blender_pose(K, R_w2c, np.array([1.0, np.inf, 0.0]), wh)

    with pytest.raises(ValueError, match="yaw_deg"):
        mc.canonical_camera_to_blender_pose(K, R_w2c, t_w2c, wh, yaw_deg=float("nan"))

    with pytest.raises(ValueError, match="both be provided"):
        mc.canonical_camera_to_blender_pose(K, R_w2c, t_w2c, wh, anchor_yup=np.zeros(3))


def test_gem_soma_camera_extractor_from_real_gemx_layout() -> None:
    K, R_w2c, t_w2c, wh = _make_sample_camera()
    T, J = 12, 20
    rng = np.random.default_rng(42)
    # Realistic SOMA global joints (Y-up) vs. OpenCV incam joints (+Y down) including rest pelvis offset
    joints_global = rng.uniform(-0.8, 0.8, size=(T, J, 3)) + np.array([0.0, 0.95, 0.0])
    joints_incam = np.einsum("ij,tkj->tki", R_w2c, joints_global) + t_w2c[None, None, :]

    # Mirrors upstream NVlabs/GEM-X `--camera-mode static` motion.pt layout:
    # K_fullimg under conditions["K_fullimg"] (1, T, 3, 3), camera["R_w2c"] = I_3 (inter-frame VO, NOT global->incam)
    saved = {
        "conditions": {
            "K_fullimg": np.broadcast_to(K, (1, T, 3, 3)).astype(np.float32),
        },
        "camera": {
            "R_w2c": np.broadcast_to(np.eye(3), (T, 3, 3)).astype(np.float32),
        },
        "pred_soma_params_global": {"transl": np.zeros((T, 3), dtype=np.float32)},
        "pred_soma_params_incam": {"transl": np.ones((T, 3), dtype=np.float32)},
    }
    cam = gem_runner.extract_camera_from_gem_saved(
        saved,
        joints_global=joints_global,
        joints_incam=joints_incam,
        video_wh=wh,
    )
    assert cam is not None
    assert cam["cam_wh"] == wh
    assert np.allclose(cam["cam_K"], K, atol=1e-4)
    assert np.allclose(cam["cam_R_w2c"], R_w2c, atol=1e-6)
    assert np.allclose(cam["cam_t_w2c"], t_w2c, atol=1e-6)

    # Without joints_incam or explicit t_w2c, MUST return None instead of misusing camera["R_w2c"] = I_3
    assert gem_runner.extract_camera_from_gem_saved(saved, video_wh=wh) is None

    # Explicit (R_w2c, t_w2c) fallback still works
    saved_explicit = {
        "conditions": {"K_fullimg": K.astype(np.float32)},
        "cam_R_w2c": R_w2c.astype(np.float32),
        "cam_t_w2c": t_w2c.astype(np.float32),
    }
    cam_exp = gem_runner.extract_camera_from_gem_saved(saved_explicit, video_wh=wh)
    assert cam_exp is not None
    assert np.allclose(cam_exp["cam_R_w2c"], R_w2c, atol=1e-5)
    assert np.allclose(cam_exp["cam_t_w2c"], t_w2c, atol=1e-5)

    # NaN / empty leading axis inputs return None cleanly without LinAlgError / IndexError
    assert gem_runner.extract_camera_from_gem_saved({"conditions": {"K_fullimg": np.zeros((0, 3, 3))}}) is None
    assert (
        gem_runner.extract_camera_from_gem_saved(
            {
                "conditions": {"K_fullimg": K},
                "cam_R_w2c": np.full((3, 3), np.nan),
                "cam_t_w2c": t_w2c,
            }
        )
        is None
    )
    assert gem_runner.extract_camera_from_gem_saved({"pred_soma_params_global": {}}) is None


def test_fuse_body_hands_preserves_and_aligns_camera_metadata(tmp_path: Path) -> None:
    K, R_w2c_gv, t_w2c_gv, wh = _make_sample_camera()
    T = 10
    # Synthetic body & hands NPZs rotated by +30 deg Y-yaw between worlds
    yaw_rad = math.radians(30.0)
    R_align = np.array(
        [
            [math.cos(yaw_rad), 0.0, math.sin(yaw_rad)],
            [0.0, 1.0, 0.0],
            [-math.sin(yaw_rad), 0.0, math.cos(yaw_rad)],
        ],
        dtype=np.float64,
    )
    d_t = np.array([0.25, -0.05, 0.15], dtype=np.float64)

    rng = np.random.default_rng(7)
    j3_gv = rng.uniform(-0.4, 0.4, size=(T, 22, 3)) + np.array([0.0, 0.85, 0.0])
    j3_fh = np.einsum("ij,tkj->tki", R_align, j3_gv) + d_t[None, None, :]
    # Deliberately give `transl` a 22 cm vertical SMPL rest-pelvis offset mismatch vs `joints_3d`
    # to prove fuse_body_hands aligns camera translation from `joints_3d` (matching solvePnPRansac).
    tr_gv = j3_gv[:, 0, :] + np.array([0.0, 0.22, 0.0])
    tr_fh = j3_fh[:, 0, :] + np.array([0.0, 0.05, 0.0])
    go_gv = np.zeros((T, 3), dtype=np.float32)
    go_fh = np.tile(np.array([0.0, yaw_rad, 0.0], dtype=np.float32), (T, 1))
    bp = np.zeros((T, 21, 3), dtype=np.float32)

    body_npz = tmp_path / "body.npz"
    hands_npz = tmp_path / "hands.npz"
    out_npz = tmp_path / "fused.npz"
    np.savez(
        body_npz,
        global_orient=go_fh,
        body_pose=bp,
        trans=tr_fh.astype(np.float32),
        betas=np.zeros((T, 10), dtype=np.float32),
        joints_3d=j3_fh.astype(np.float32),
        mocap_framerate=np.array([24.0], dtype=np.float32),
    )
    np.savez(
        hands_npz,
        global_orient=go_gv,
        body_pose=bp,
        transl=tr_gv.astype(np.float32),
        joints_3d=j3_gv.astype(np.float32),
        fps=np.array([24.0], dtype=np.float32),
        cam_K=K.astype(np.float32),
        cam_R_w2c=R_w2c_gv.astype(np.float32),
        cam_t_w2c=t_w2c_gv.astype(np.float32),
        cam_wh=np.array(wh, dtype=np.int32),
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_LOCAL / "fuse_body_hands.py"),
            "--body-npz", str(body_npz),
            "--hands-npz", str(hands_npz),
            "--out-npz", str(out_npz),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ADAPT-OK" in proc.stdout

    fused = mc.load_canonical_motion(out_npz)
    assert fused.has_camera is True
    assert fused.cam_wh == wh
    # Verify a 3D joint transformed from GV world -> FH world projects to the exact same camera coordinates
    p_gv = j3_gv[5, 21]
    p_fh = j3_fh[5, 21]
    p_cam_orig = R_w2c_gv @ p_gv + t_w2c_gv
    p_cam_fused = fused.cam_R_w2c @ p_fh + fused.cam_t_w2c
    assert np.allclose(p_cam_fused, p_cam_orig, atol=1e-4)


def test_compute_motion_leg_span_m_is_pose_invariant() -> None:
    """Verify #140: bilateral 3D thigh+shin leg span is invariant under rigid 3D pose rotation."""
    src = mc.load_canonical_motion(REPO_ROOT / "showcase" / "data" / "thrust_gem_soma_canonical_v3.npz")
    upright_span = mc.compute_motion_leg_span_m(src)
    assert upright_span == pytest.approx(0.800, abs=0.01)

    # Rotate the entire clip 80 degrees around X (near-horizontal) — skeleton lengths must not change
    rad = math.radians(80.0)
    R_pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(rad), -math.sin(rad)],
            [0.0, math.sin(rad), math.cos(rad)],
        ],
        dtype=np.float64,
    )
    rotated = mc.CanonicalMotion(
        joint_names=src.joint_names,
        joint_rot_world=np.einsum("ij,tkjl->tkil", R_pitch, src.joint_rot_world),
        joint_pos_world=np.einsum("ij,tkj->tki", R_pitch, src.joint_pos_world),
        root_transl=np.einsum("ij,tj->ti", R_pitch, src.root_transl),
        fps=src.fps,
    )
    horizontal_span = mc.compute_motion_leg_span_m(rotated)
    assert horizontal_span == pytest.approx(upright_span, rel=1e-6)

    # Near-horizontal pole-spin clip must return its anatomical ~0.81 m bone length, not the 0.35 m guard
    polespin = mc.load_canonical_motion(REPO_ROOT / "showcase" / "data" / "polespin_gem_soma_canonical_v3.npz")
    assert mc.compute_motion_leg_span_m(polespin) == pytest.approx(0.809, abs=0.01)

    # Lower guard still protects against degenerate sub-threshold skeletons
    tiny = mc.CanonicalMotion(
        joint_names=src.joint_names,
        joint_rot_world=src.joint_rot_world,
        joint_pos_world=src.joint_pos_world * 0.1,
        root_transl=src.root_transl * 0.1,
        fps=src.fps,
    )
    assert mc.compute_motion_leg_span_m(tiny) == pytest.approx(mc.DEFAULT_MIN_LEG_SPAN_M, abs=1e-9)
