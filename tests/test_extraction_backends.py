"""Unit tests for CanonicalMotion v3 contract, SOMA-77 adapter, and pluggable ExtractionBackendRegistry."""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
if str(SCRIPTS_LOCAL) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_LOCAL))

import contract_schemas as cs  # noqa: E402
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


def test_load_bundled_showcase_v3_npz() -> None:
    for fname in ("thrust_flowhmr_wilor_fullbody.npz", "leap_slam_flowhmr_wilor_fullbody.npz"):
        sample = REPO_ROOT / "showcase" / "data" / fname
        assert sample.is_file(), f"Missing bundled showcase sample: {sample}"

        motion = mc.load_canonical_motion(sample)
        assert motion.schema_version == mc.SCHEMA_VERSION
        assert motion.source_skeleton == "smplh"
        assert motion.license_tier == "research_noncommercial"
        assert motion.joint_names == mc.CANONICAL_JOINT_NAMES
        assert motion.num_joints == 22
        assert "clavicle.L" in motion.joint_names and "clavicle.R" in motion.joint_names
        assert motion.joint_names.index("clavicle.L") < motion.joint_names.index("upper_arm.L")
        assert motion.joint_names.index("clavicle.R") < motion.joint_names.index("upper_arm.R")
        assert motion.num_frames > 10
        assert motion.palm_normal_world is not None and motion.palm_normal_world.shape == (motion.num_frames, 2, 3)
        assert motion.thumb_axis_world is not None and motion.thumb_axis_world.shape == (motion.num_frames, 2, 3)
        assert motion.hand_conf is not None and motion.hand_conf.shape == (motion.num_frames, 2)


def test_fuse_body_hands_smpl22_fk_to_v3_and_v2_loader_fail_closed(tmp_path: Path) -> None:
    import fuse_body_hands as fbh

    T = 5
    # 1. Flattened (T, 63) body_pose + neutral T-pose guarantees R_sp3.T @ R_clav == I
    body_flat = {
        "global_orient": np.zeros((T, 3), dtype=np.float32),
        "body_pose": np.zeros((T, 63), dtype=np.float32),
        "trans": np.zeros((T, 3), dtype=np.float32),
        "joints_3d": np.zeros((T, 24, 3), dtype=np.float32),
        "mocap_framerate": np.array([30.0], dtype=np.float32),
    }
    m, yaw_diag = fbh.fuse_smpl_body_and_hands_to_v3(body_flat)
    for invalid in (np.array([True]), np.array([24, 30]), "30"):
        with pytest.raises(ValueError, match="fps"):
            fbh.fuse_smpl_body_and_hands_to_v3({**body_flat, "mocap_framerate": invalid})
        with pytest.raises(ValueError, match="fps"):
            fbh.fuse_smpl_body_and_hands_to_v3(body_flat, {**body_flat, "fps": invalid})
    assert yaw_diag is None
    assert m.schema_version == mc.SCHEMA_VERSION
    assert m.backend == "flowhmr"
    assert m.num_frames == T and m.num_joints == 22
    idx_sp3 = m.joint_index("spine.003")
    for cj in ("clavicle.L", "clavicle.R"):
        idx_c = m.joint_index(cj)
        rel = np.matmul(np.swapaxes(m.joint_rot_world[:, idx_sp3], -1, -2), m.joint_rot_world[:, idx_c])
        assert np.allclose(rel, np.eye(3)[None, :, :], atol=1e-6)

    # 2. Non-zero asymmetric SMPL-22 L/R collar rotations verify exact index 13/14 mapping & chirality
    aa_l = np.array([0.12, -0.25, 0.30], dtype=np.float64)
    aa_r = np.array([-0.18, 0.22, -0.35], dtype=np.float64)
    bp_asym = np.zeros((T, 21, 3), dtype=np.float64)
    bp_asym[:, 8] = np.array([0.10, 0.05, -0.04])  # spine.003 (SMPL idx 9 -> body_pose[8])
    bp_asym[:, 12] = aa_l  # clavicle.L (SMPL idx 13 -> body_pose[12])
    bp_asym[:, 13] = aa_r  # clavicle.R (SMPL idx 14 -> body_pose[13])
    p_body = tmp_path / "raw_flowhmr_asym.npz"
    p_hands = tmp_path / "raw_wilor_hands.npz"
    p_out = tmp_path / "fused_v3.npz"
    np.savez(
        p_body,
        global_orient=np.zeros((T, 3), dtype=np.float32),
        body_pose=bp_asym.astype(np.float32),
        transl=np.zeros((T, 3), dtype=np.float32),
        joints_3d=np.zeros((T, 24, 3), dtype=np.float32),
        fps=np.array([30.0], dtype=np.float32),
    )
    np.savez(
        p_hands,
        global_orient=np.tile(np.array([[0.0, 0.5, 0.0]], dtype=np.float32), (T, 1)),
        palm_normal_world=np.tile(np.array([[[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float32), (T, 1, 1)),
        thumb_axis_world=np.tile(np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]], dtype=np.float32), (T, 1, 1)),
        hand_fwd_world=np.tile(np.array([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]], dtype=np.float32), (T, 1, 1)),
        hand_conf=np.ones((T, 2), dtype=np.float32),
        finger_curl=np.full((T, 2, 5), 0.7, dtype=np.float32),
        jump_z_m=np.linspace(0.0, 0.4, T, dtype=np.float32),
        weapon_pitch_deg=np.linspace(-10.0, 40.0, T, dtype=np.float32),
        fps=np.array([24.0], dtype=np.float32),
    )
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_LOCAL / "fuse_body_hands.py"),
            "--body-npz", str(p_body),
            "--hands-npz", str(p_hands),
            "--out-npz", str(p_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    m_asym = mc.load_canonical_motion(p_out)
    assert m_asym.schema_version == mc.SCHEMA_VERSION
    assert m_asym.backend == "flowhmr_wilor"
    assert m_asym.fps == pytest.approx(24.0)
    assert m_asym.jump_z_m is not None and m_asym.weapon_pitch_deg is not None
    idx_sp3 = m_asym.joint_index("spine.003")
    R_sp3_T = np.swapaxes(m_asym.joint_rot_world[:, idx_sp3], -1, -2)
    rel_l = np.matmul(R_sp3_T, m_asym.joint_rot_world[:, m_asym.joint_index("clavicle.L")])
    rel_r = np.matmul(R_sp3_T, m_asym.joint_rot_world[:, m_asym.joint_index("clavicle.R")])
    assert np.allclose(rel_l, mc.rodrigues_batch(aa_l)[None, :, :], atol=1e-5)
    assert np.allclose(rel_r, mc.rodrigues_batch(aa_r)[None, :, :], atol=1e-5)
    assert not np.allclose(rel_l, rel_r, atol=1e-2)

    # 3. Missing transl/trans fails closed in fuse_body_hands
    with pytest.raises(ValueError, match="missing both `transl` and `trans`"):
        fbh.fuse_smpl_body_and_hands_to_v3(
            {
                "global_orient": np.zeros((T, 3), dtype=np.float32),
                "body_pose": np.zeros((T, 21, 3), dtype=np.float32),
                "joints_3d": np.zeros((T, 24, 3), dtype=np.float32),
                "fps": np.array([30.0], dtype=np.float32),
            }
        )

    # 4. REV-5: fuse_body_hands fails closed on legacy prior keys, partial cam_* metadata, and bool foot_contact_prob
    with pytest.raises(ValueError, match="legacy prior key"):
        fbh.fuse_smpl_body_and_hands_to_v3(
            body_flat,
            {"global_orient": np.zeros((T, 3), dtype=np.float32), "video_staff_pitch_deg": np.zeros(T)},
        )
    with pytest.raises(ValueError, match="Incomplete virtual camera metadata"):
        fbh.fuse_smpl_body_and_hands_to_v3(
            body_flat,
            {"global_orient": np.zeros((T, 3), dtype=np.float32), "cam_K": np.eye(3, dtype=np.float32)},
        )
    with pytest.raises(ValueError, match="non-boolean"):
        fbh.fuse_smpl_body_and_hands_to_v3(
            body_flat,
            {"global_orient": np.zeros((T, 3), dtype=np.float32), "foot_contact_prob": np.ones((T, 2), dtype=np.bool_)},
        )

    # 5. REV-2: motion_contract.load_canonical_motion() strictly rejects legacy v2, pickled arrays,
    #    missing/float schema_version, and bool foot_contact_prob in .npz
    with pytest.raises(ValueError, match="Only native CanonicalMotion v3 is supported"):
        mc.load_canonical_motion(p_body)

    p_pickle = tmp_path / "pickled_obj.npz"
    np.savez(p_pickle, bad_obj=np.array([{"x": 1}], dtype=object))
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        mc.load_canonical_motion(p_pickle)

    with np.load(p_out, allow_pickle=False) as z_ok:
        ok_payload = {k: z_ok[k] for k in z_ok.files}

    p_bad_ver = tmp_path / "bad_schema_version.npz"
    np.savez_compressed(p_bad_ver, **{**ok_payload, "schema_version": np.asarray("2.0-lifted")})
    with pytest.raises(ValueError, match="schema_version"):
        mc.load_canonical_motion(p_bad_ver)

    p_missing_ver = tmp_path / "missing_schema_version.npz"
    no_sv_payload = {k: v for k, v in ok_payload.items() if k != "schema_version"}
    np.savez_compressed(p_missing_ver, **no_sv_payload)
    with pytest.raises(ValueError, match="schema_version"):
        mc.load_canonical_motion(p_missing_ver)

    p_float_ver = tmp_path / "float_schema_version.npz"
    np.savez_compressed(p_float_ver, **{**ok_payload, "schema_version": np.asarray(3.0, dtype=np.float32)})
    with pytest.raises(ValueError, match="scalar string"):
        mc.load_canonical_motion(p_float_ver)

    p_bool_fc = tmp_path / "bool_foot_contact.npz"
    np.savez_compressed(p_bool_fc, **{**ok_payload, "foot_contact_prob": np.ones((T, 2), dtype=np.bool_)})
    with pytest.raises(ValueError, match="non-boolean"):
        mc.load_canonical_motion(p_bool_fc)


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
    assert reloaded.schema_version == mc.SCHEMA_VERSION
    assert reloaded.backend == "gem_soma"
    assert reloaded.source_skeleton == "somaskel77"
    assert reloaded.license_tier == "commercial_clean"
    assert reloaded.native_sidecar_path == "clip_gem_soma_raw.npz"
    assert reloaded.num_joints == 22
    assert reloaded.joint_names == mc.CANONICAL_JOINT_NAMES
    assert np.allclose(reloaded.joint_rot_world, m_curled.joint_rot_world, atol=1e-5)
    assert np.allclose(reloaded.joint_pos_world, m_curled.joint_pos_world, atol=1e-5)
    assert np.allclose(reloaded.root_transl, m_curled.root_transl, atol=1e-5)

    # SOMA-77 with non-identity clavicle rest ribcage offset must still yield neutral T-pose R_sp3.T @ R_clav == I
    R_rest = np.broadcast_to(np.eye(3, dtype=np.float64), (len(mc.SOMA77_JOINT_NAMES), 3, 3)).copy()
    R_rest[mc.SOMA77_JOINT_INDEX["LeftShoulder"]] = mc.rodrigues_batch(np.array([0.2, -0.35, 0.15]))
    R_rest[mc.SOMA77_JOINT_INDEX["RightShoulder"]] = mc.rodrigues_batch(np.array([0.2, +0.35, -0.15]))
    R_tpose = np.broadcast_to(R_rest[None, :, :, :], (4, len(mc.SOMA77_JOINT_NAMES), 3, 3)).copy()
    _, P_tpose = _make_synthetic_soma77_clip(4, straight_fingers=True)
    m_tpose = mc.soma77_to_canonical_v3(R_tpose, P_tpose, fps=30.0, soma_rest_rot_world=R_rest)
    assert m_tpose.num_joints == 22
    idx_sp3 = m_tpose.joint_index("spine.003")
    for cj in ("clavicle.L", "clavicle.R"):
        idx_c = m_tpose.joint_index(cj)
        rel = np.matmul(np.swapaxes(m_tpose.joint_rot_world[:, idx_sp3], -1, -2), m_tpose.joint_rot_world[:, idx_c])
        assert np.allclose(rel, np.eye(3)[None, :, :], atol=1e-6)

    # Non-zero asymmetric SOMA-77 L/R clavicle deltas on top of non-identity rest ribcage offset
    R_dl = mc.rodrigues_batch(np.array([0.14, 0.0, 0.28]))
    R_dr = mc.rodrigues_batch(np.array([-0.10, 0.0, -0.32]))
    R_pose_soma = R_tpose.copy()
    R_pose_soma[:, mc.SOMA77_JOINT_INDEX["LeftShoulder"]] = R_dl @ R_rest[mc.SOMA77_JOINT_INDEX["LeftShoulder"]]
    R_pose_soma[:, mc.SOMA77_JOINT_INDEX["RightShoulder"]] = R_dr @ R_rest[mc.SOMA77_JOINT_INDEX["RightShoulder"]]
    m_soma_asym = mc.soma77_to_canonical_v3(R_pose_soma, P_tpose, fps=30.0, soma_rest_rot_world=R_rest)
    R_sp3_sT = np.swapaxes(m_soma_asym.joint_rot_world[:, m_soma_asym.joint_index("spine.003")], -1, -2)
    assert np.allclose(
        np.matmul(R_sp3_sT, m_soma_asym.joint_rot_world[:, m_soma_asym.joint_index("clavicle.L")]),
        R_dl[None, :, :],
        atol=1e-6,
    )
    assert np.allclose(
        np.matmul(R_sp3_sT, m_soma_asym.joint_rot_world[:, m_soma_asym.joint_index("clavicle.R")]),
        R_dr[None, :, :],
        atol=1e-6,
    )


def test_validate_canonical_motion_strict_guards() -> None:
    R_soma, P_soma = _make_synthetic_soma77_clip(50)
    m = mc.soma77_to_canonical_v3(R_soma, P_soma, fps=30.0)

    # Non-finite fps rejected
    for bad_fps in (float("nan"), float("inf"), -1.0):
        m_bad = mc.CanonicalMotion(**{**m.__dict__, "fps": bad_fps})
        with pytest.raises(ValueError, match="finite and positive"):
            mc.validate_canonical_motion(m_bad)

    # Missing required core joints rejected (including legacy 20-joint clips lacking clavicle.L/R)
    m_missing = mc.CanonicalMotion(
        joint_names=("hips",),
        joint_rot_world=m.joint_rot_world[:, :1],
        joint_pos_world=m.joint_pos_world[:, :1],
        root_transl=m.root_transl,
        fps=30.0,
    )
    with pytest.raises(ValueError, match="missing required core joint"):
        mc.validate_canonical_motion(m_missing)

    keep_20 = [i for i, jn in enumerate(m.joint_names) if jn not in ("clavicle.L", "clavicle.R")]
    m_legacy20 = mc.CanonicalMotion(
        joint_names=tuple(m.joint_names[i] for i in keep_20),
        joint_rot_world=m.joint_rot_world[:, keep_20],
        joint_pos_world=m.joint_pos_world[:, keep_20],
        root_transl=m.root_transl,
        fps=m.fps,
    )
    with pytest.raises(ValueError, match="clavicle.L"):
        mc.validate_canonical_motion(m_legacy20)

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
            extra_options={"checkpoint": "rl_smooth"},
        )
    )
    assert "--checkpoint" in cmds_cfg[0]
    assert cmds_cfg[0][cmds_cfg[0].index("--checkpoint") + 1] == "rl_smooth"
    assert "--config" in cmds_cfg[1]
    assert "--det-imgsz-max" not in cmds_cfg[1]
    assert "--wrist-roi" not in cmds_cfg[1]
    assert cmds_cfg[1][cmds_cfg[1].index("--gvhmr-npz") + 1].endswith("thrust_flowhmr_rl_smooth_static_fk.npz")

    # checkpoint='both' passes --checkpoint both while routing 'base' downstream to WiLoR + fusion
    cmds_both = fh.build_commands(
        eb.ExtractionRequest(
            video_path=tmp_path / "v.mp4",
            out_dir=tmp_path / "out",
            tag="thrust",
            extra_options={"checkpoint": "both"},
        )
    )
    assert cmds_both[0][cmds_both[0].index("--checkpoint") + 1] == "both"
    assert cmds_both[1][cmds_both[1].index("--gvhmr-npz") + 1].endswith("thrust_flowhmr_base_static_fk.npz")

    # CLI parsers accept --checkpoint / --skip-rl-smooth and reject legacy --also-latest / --skip-latest
    for script_name, ok_args, legacy_args in (
        ("run_flowhmr_extract.py", ["--video", "v.mp4", "--checkpoint", "both"], ["--video", "v.mp4", "--also-latest"]),
        ("cache_models_to_drive.py", ["--skip-rl-smooth"], ["--skip-latest"]),
    ):
        cli_spec = importlib.util.spec_from_file_location(
            f"cli_test_{script_name.replace('.', '_')}",
            REPO_ROOT / "scripts" / "colab" / script_name,
        )
        assert cli_spec and cli_spec.loader
        cli_mod = importlib.util.module_from_spec(cli_spec)
        cli_spec.loader.exec_module(cli_mod)
        ap = cli_mod.build_arg_parser()
        ap.parse_args(ok_args)
        with pytest.raises(SystemExit) as exc_legacy:
            ap.parse_args(legacy_args)
        assert exc_legacy.value.code == 2

    # REV-4: FlowHMRWiLoRBackend validates extra_options through FlowHMRWiLoROptions
    for bad_fh_opts in (
        {"checkpoint": "latest"},
        {"also_latest": True},
        {"use_latest": True},
        {"det_imgsz_max": True},
        {"wrist_roi": "INVALID"},
        {"bogus_opt": 123},
    ):
        with pytest.raises(ValueError):
            fh.build_commands(
                eb.ExtractionRequest(
                    video_path=tmp_path / "v.mp4",
                    out_dir=tmp_path / "out",
                    extra_options=bad_fh_opts,
                )
            )

    # GemSomaBackend validates extra_options through GemSomaOptions & emits --device consistently
    gem = reg.get("gem_soma", commercial_only=True)
    cmds_gem = gem.build_commands(eb.ExtractionRequest(video_path=tmp_path / "v.mp4", out_dir=tmp_path / "out"))
    assert "--device" in cmds_gem[0] and cmds_gem[0][cmds_gem[0].index("--device") + 1] == "cuda"
    with pytest.raises(ValueError, match="Expected boolean"):
        gem.build_commands(
            eb.ExtractionRequest(
                video_path=tmp_path / "v.mp4",
                out_dir=tmp_path / "out",
                extra_options={"postprocess": "false"},
            )
        )
    with pytest.raises(ValueError, match="Unknown"):
        gem.build_commands(
            eb.ExtractionRequest(
                video_path=tmp_path / "v.mp4",
                out_dir=tmp_path / "out",
                extra_options={"bogus_gem": 1},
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

    # REV-3: Falsy non-mapping YAML roots (`[]`, `false`, `0`) fail closed in load_extraction_config()
    import run_extract as re_cli

    for bad_root in ("[]\n", "false\n", "0\n"):
        falsy_yaml = tmp_path / "falsy.yaml"
        falsy_yaml.write_text(bad_root, encoding="utf-8")
        with pytest.raises(ValueError, match="Expected YAML mapping"):
            re_cli.load_extraction_config(str(falsy_yaml))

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


def test_gem_soma_runner_cli_and_fk_alignment_guard(tmp_path: Path) -> None:
    colab_dir = REPO_ROOT / "scripts" / "colab"
    if str(colab_dir) not in sys.path:
        sys.path.insert(0, str(colab_dir))
    import run_gem_soma_extract as gem_runner  # noqa: E402

    # REV-8: default local work dir must live inside excluded ./work/ tree
    assert gem_runner.default_work_dir().as_posix().endswith("work/gem_soma") or gem_runner.default_work_dir().as_posix() == "/content/work_gem_soma"

    ap = gem_runner.build_arg_parser()
    args_def = ap.parse_args(["--video", "clip.mp4"])
    assert args_def.camera_mode == "static"
    assert args_def.postprocess is True
    args_raw = ap.parse_args(["--video", "clip.mp4", "--no-postprocess", "--camera-mode", "static"])
    assert args_raw.camera_mode == "static"
    assert args_raw.postprocess is False
    # P2-1: unsupported camera_mode='dynamic' fails closed (upstream gem-infer expects static|vipe|background|provided)
    with pytest.raises(SystemExit):
        ap.parse_args(["--video", "clip.mp4", "--camera-mode", "dynamic"])

    # GemSomaBackend forwards drive_root, rejects dynamic & retired rclone keys, and exposes native_fps == 30.0
    gem = eb.create_default_registry().get("gem_soma", commercial_only=True)
    assert gem.capabilities.native_fps == 30.0
    assert eb.create_default_registry().get("flowhmr_wilor").capabilities.native_fps is None
    with pytest.raises(ValueError, match="camera_mode='static'"):
        gem.build_commands(
            eb.ExtractionRequest(
                video_path=tmp_path / "v.mp4",
                out_dir=tmp_path / "out",
                camera_mode="dynamic",
            )
        )
    cmds_stat = gem.build_commands(
        eb.ExtractionRequest(
            video_path=tmp_path / "v.mp4",
            out_dir=tmp_path / "out",
            camera_mode="static",
            extra_options={
                "drive_root": str(tmp_path / "drive"),
            },
        )
    )
    assert "--camera-mode" in cmds_stat[0] and cmds_stat[0][cmds_stat[0].index("--camera-mode") + 1] == "static"
    assert "--drive-root" in cmds_stat[0] and cmds_stat[0][cmds_stat[0].index("--drive-root") + 1] == str(tmp_path / "drive")
    assert "--remote" not in cmds_stat[0] and "--rclone-conf" not in cmds_stat[0]

    # Verify run_extract.py emits non-blocking FPS advisory (without contradicting optical-flow ban),
    # supports --result-json & --no-postprocess, and warns when --postprocess is passed to flowhmr_wilor
    thrust_mp4 = REPO_ROOT / "showcase" / "videos" / "input_thrust_1080p.mp4"
    if thrust_mp4.is_file():
        res_json = tmp_path / "extract_res.json"
        p_adv = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_LOCAL / "run_extract.py"),
                "--backend", "gem_soma",
                "--commercial-only",
                "--no-postprocess",
                "--dry-run",
                "--result-json", str(res_json),
                "--video", str(thrust_mp4),
                "--out-dir", str(tmp_path / "out_adv"),
                "--tag", "thrust",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[FPS-ADVISORY]" in p_adv.stderr
        assert "avoid pixel-space optical-flow" in p_adv.stderr
        assert "--no-postprocess" in json.loads(p_adv.stdout)["commands"][0]
        assert json.loads(res_json.read_text(encoding="utf-8"))["backend"] == "gem_soma"

        p_warn = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_LOCAL / "run_extract.py"),
                "--backend", "flowhmr_wilor",
                "--postprocess",
                "--dry-run",
                "--video", str(thrust_mp4),
                "--out-dir", str(tmp_path / "out_fh"),
                "--tag", "thrust",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[WARN]" in p_warn.stderr and "flowhmr_wilor" in p_warn.stderr

    # REV-6: _link_or_copy cleans up broken symlinks without raising FileExistsError
    src_f = tmp_path / "src.bin"
    src_f.write_bytes(b"ok")
    dst_f = tmp_path / "dst.bin"
    if hasattr(os, "symlink"):
        try:
            dst_f.symlink_to(tmp_path / "nonexistent_target.bin")
        except OSError:
            pass
    gem_runner._link_or_copy(src_f, dst_f)
    assert dst_f.read_bytes() == b"ok"

    # Verify SOMA-X 0.3.3 78->77 alignment (index 0 = internal root, 1..77 = public SOMA joints)
    T, J = 5, 77
    rng = np.random.default_rng(42)
    joints = rng.normal(size=(T, J, 3))
    rest_pos = rng.normal(size=(J, 3))
    tf78 = np.broadcast_to(np.eye(4), (T, J + 1, 4, 4)).copy()
    tf78[:, 0, :3, 3] = np.array([9.0, -9.0, 9.0])
    tf78[:, 1:, :3, 3] = joints
    rest78 = np.broadcast_to(np.eye(4), (J + 1, 4, 4)).copy()
    rest78[1:, :3, 3] = rest_pos

    tf_al, rest_al, err = gem_runner.align_soma_fk_transforms(tf78, rest78, joints, rest_pos_w=rest_pos)
    assert tf_al.shape == (T, J, 4, 4)
    assert rest_al.shape == (J, 4, 4)
    assert err < 1e-12

    # Direct 77-joint input also passes
    tf_al77, rest_al77, err77 = gem_runner.align_soma_fk_transforms(tf78[:, 1:], rest78[1:], joints, rest_pos_w=rest_pos)
    assert tf_al77.shape == (T, J, 4, 4)
    assert rest_al77.shape == (J, 4, 4)
    assert err77 < 1e-12

    # REV-9: frame-count broadcasting mismatch and rest-position mismatch must fail loudly
    with pytest.raises(ValueError, match="Frame count mismatch"):
        gem_runner.align_soma_fk_transforms(tf78, rest78, joints[:1])
    with pytest.raises(RuntimeError, match="rest_transforms"):
        gem_runner.align_soma_fk_transforms(tf78, rest78, joints, rest_pos_w=rest_pos + 0.05)

    # Shifted / corrupted joint order must fail loudly
    tf_bad = tf78.copy()
    tf_bad[:, 1:, :3, 3] += 0.05
    with pytest.raises(RuntimeError, match="does not match"):
        gem_runner.align_soma_fk_transforms(tf_bad, rest78, joints)


def test_bundled_gem_soma_v3_clips_and_compare_extractions_cli(tmp_path: Path) -> None:
    import compare_extractions as ce  # noqa: E402

    thrust_gem = REPO_ROOT / "showcase" / "data" / "thrust_gem_soma_canonical_v3.npz"
    leap_gem = REPO_ROOT / "showcase" / "data" / "leap_slam_gem_soma_canonical_v3.npz"
    thrust_fh = REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"
    assert thrust_gem.is_file() and leap_gem.is_file() and thrust_fh.is_file()

    for p, expected_t in ((thrust_gem, 91), (leap_gem, 116)):
        m = mc.load_canonical_motion(p)
        assert m.schema_version == mc.SCHEMA_VERSION
        assert m.backend == "gem_soma"
        assert m.source_skeleton == "somaskel77"
        assert m.license_tier == "commercial_clean"
        assert m.num_frames == expected_t
        assert m.num_joints == 22
        assert m.joint_names == mc.CANONICAL_JOINT_NAMES
        assert m.has_camera is True
        assert m.has_foot_contact is True
        assert m.hand_conf is not None and float(np.mean(m.hand_conf > 0.5)) == 1.0

    # REV-5: explicit nonexistent meta/scorecard must fail closed with FileNotFoundError
    with pytest.raises(FileNotFoundError, match="metadata JSON"):
        ce.compute_recovery_metrics(thrust_gem, meta_path=tmp_path / "missing_meta.json")
    with pytest.raises(FileNotFoundError, match="scorecard JSON"):
        ce.compute_recovery_metrics(thrust_gem, scorecard_path=tmp_path / "missing_sc.json")

    # REV-5 & REV-3: mixed Motion Quality Gate table renders '—' (never false 'FAIL') for unevaluated rows and includes Min Chest
    sc_file = tmp_path / "sc.json"
    sc_file.write_text(
        json.dumps(
            {
                "overall_pass": True,
                "gameplay_contract": {"pass": True},
                "biomechanics": {"pass": True, "max_wb_R_deg": 20.0, "max_wb_L_deg": 22.0, "min_chest_cm": 31.0, "min_sole_cm": 0.2},
                "weapon_lock": {"pass": True, "max_ge_R_cm": 0.0, "max_ge_L_cm": None},
            }
        ),
        encoding="utf-8",
    )
    row_with_sc = ce.compute_recovery_metrics(thrust_fh, label="fh", scorecard_path=sc_file)
    assert row_with_sc["quality_gate"]["overall_pass"] is True
    assert row_with_sc["quality_gate"]["gameplay_pass"] is True
    assert row_with_sc["quality_gate"]["biomechanics_pass"] is True
    assert row_with_sc["quality_gate"]["weapon_lock_pass"] is True
    row_no_sc = ce.compute_recovery_metrics(thrust_gem, label="gem")
    md_mixed = ce.format_markdown_table([row_with_sc, row_no_sc], clip_name="Mixed")
    assert "| Quality Gate |" in md_mixed
    assert "Min Chest (cm)" in md_mixed
    assert "0.0 / —" in md_mixed
    gem_line = next(line for line in md_mixed.splitlines() if "`gem`" in line)
    assert "| FAIL |" not in gem_line and gem_line.endswith("| — |")

    # S1: valid JSON false scorecard preserves FAIL and exits 0; malformed string/missing/null booleans fail closed
    sc_fail = tmp_path / "sc_fail.json"
    sc_fail.write_text(
        json.dumps(
            {
                "overall_pass": False,
                "gameplay_contract": {"pass": True},
                "biomechanics": {"pass": False, "max_wb_R_deg": 48.0, "max_wb_L_deg": 22.0, "min_chest_cm": 31.0, "min_sole_cm": 0.2},
                "weapon_lock": {"pass": True, "max_ge_R_cm": 0.0, "max_ge_L_cm": 0.0},
            }
        ),
        encoding="utf-8",
    )
    row_fail = ce.compute_recovery_metrics(thrust_fh, label="fail_row", scorecard_path=sc_fail)
    assert row_fail["quality_gate"]["overall_pass"] is False
    assert row_fail["quality_gate"]["biomechanics_pass"] is False
    md_fail = ce.format_markdown_table([row_fail], clip_name="FailCheck")
    assert "| FAIL |" in md_fail and "**PASS**" not in md_fail

    bad_cases = [
        (
            "string_false.json",
            {
                "overall_pass": "false",
                "gameplay_contract": {"pass": True},
                "biomechanics": {"pass": "false"},
                "weapon_lock": {"pass": True},
            },
            "overall_pass",
        ),
        (
            "null_overall.json",
            {
                "overall_pass": None,
                "gameplay_contract": {"pass": True},
                "biomechanics": {"pass": True},
                "weapon_lock": {"pass": True},
            },
            "overall_pass",
        ),
        (
            "missing_pillar_pass.json",
            {
                "overall_pass": True,
                "gameplay_contract": {"pass": True},
                "biomechanics": {},
                "weapon_lock": {"pass": True},
            },
            "biomechanics.pass",
        ),
        (
            "int_pillar_pass.json",
            {
                "overall_pass": True,
                "gameplay_contract": {"pass": True},
                "biomechanics": {"pass": True},
                "weapon_lock": {"pass": 1},
            },
            "weapon_lock.pass",
        ),
    ]
    for fname, payload, expected_field in bad_cases:
        bad_p = tmp_path / fname
        bad_p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError) as exc_info:
            ce.compute_recovery_metrics(thrust_fh, label="bad", scorecard_path=bad_p)
        assert fname in str(exc_info.value) and expected_field in str(exc_info.value)

    # CLI exits nonzero and names path + field on string "false" (never reports false PASS)
    proc_bad = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_LOCAL / "compare_extractions.py"),
            "--entry", f"boolean={thrust_fh},scorecard={sc_fail}",
            "--entry", f"string={thrust_fh},scorecard={tmp_path / 'string_false.json'}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode != 0
    assert "string_false.json" in proc_bad.stderr and "overall_pass" in proc_bad.stderr
    assert "**PASS**" not in proc_bad.stdout

    # Colab E2E summary reader also rejects missing / non-boolean scorecard fields fail-closed
    e2e_spec = importlib.util.spec_from_file_location(
        "run_comfyui_e2e_verify_test_mod",
        REPO_ROOT / "scripts" / "colab" / "run_comfyui_e2e_verify.py",
    )
    assert e2e_spec and e2e_spec.loader
    e2e_mod = importlib.util.module_from_spec(e2e_spec)
    e2e_spec.loader.exec_module(e2e_mod)
    assert e2e_mod._load_validated_scorecard(sc_fail)["overall_pass"] is False
    for fname, _payload, expected_field in bad_cases:
        with pytest.raises(ValueError) as exc_e2e:
            e2e_mod._load_validated_scorecard(tmp_path / fname)
        assert fname in str(exc_e2e.value) and expected_field in str(exc_e2e.value)

    # N1: contradictory boolean conjunction fails closed in BOTH directions across comparator, CLI, and Colab E2E reader
    mismatch_cases = [
        (
            "overall_true_bio_false.json",
            {
                "overall_pass": True,
                "gameplay_contract": {"pass": True},
                "biomechanics": {"pass": False},
                "weapon_lock": {"pass": True},
            },
            "biomechanics.pass=False",
        ),
        (
            "overall_false_all_true.json",
            {
                "overall_pass": False,
                "gameplay_contract": {"pass": True},
                "biomechanics": {"pass": True},
                "weapon_lock": {"pass": True},
            },
            "expected overall_pass=True",
        ),
    ]
    for fname, payload, expected_detail in mismatch_cases:
        mis_p = tmp_path / fname
        mis_p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError) as exc_ce:
            ce.compute_recovery_metrics(thrust_fh, label="mis", scorecard_path=mis_p)
        assert fname in str(exc_ce.value) and "overall_pass" in str(exc_ce.value) and expected_detail in str(exc_ce.value)
        with pytest.raises(ValueError) as exc_e2e_mis:
            e2e_mod._load_validated_scorecard(mis_p)
        assert fname in str(exc_e2e_mis.value) and "overall_pass" in str(exc_e2e_mis.value) and expected_detail in str(exc_e2e_mis.value)
        proc_mis = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_LOCAL / "compare_extractions.py"),
                "--entry", f"mis={thrust_fh},scorecard={mis_p}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_mis.returncode != 0
        assert fname in proc_mis.stderr and "overall_pass" in proc_mis.stderr
        assert "**PASS**" not in proc_mis.stdout

    # S1 multi-action E2E: validates ALL matched scorecards (both file orders) while preserving valid FAIL cards
    eval_multi = tmp_path / "multi_eval"
    eval_multi.mkdir()
    valid_pass_card = {
        "action": "staff_light_thrust",
        "overall_pass": True,
        "gameplay_contract": {"pass": True},
        "biomechanics": {"pass": True},
        "weapon_lock": {"pass": True},
    }
    valid_fail_card = {
        "action": "staff_skill_leap_slam",
        "overall_pass": False,
        "gameplay_contract": {"pass": True},
        "biomechanics": {"pass": False},
        "weapon_lock": {"pass": True},
    }
    malformed_card = {
        "action": "staff_skill_leap_slam",
        "overall_pass": "false",
        "gameplay_contract": {"pass": True},
        "biomechanics": {"pass": False},
        "weapon_lock": {"pass": True},
    }
    c1 = eval_multi / "paired_staff_light_thrust_scorecard.json"
    c2 = eval_multi / "paired_staff_skill_leap_slam_scorecard.json"

    # Both valid (one PASS + one ordinary valid FAIL) -> both accepted
    c1.write_text(json.dumps(valid_pass_card), encoding="utf-8")
    c2.write_text(json.dumps(valid_fail_card), encoding="utf-8")
    loaded_both = e2e_mod._load_and_validate_all_scorecards(eval_multi, tag="paired", action_filter="")
    assert [p.name for p, _ in loaded_both] == [c1.name, c2.name]
    assert [sc["overall_pass"] for _, sc in loaded_both] == [True, False]

    # Second card malformed -> rejected naming second file + field
    c1.write_text(json.dumps(valid_pass_card), encoding="utf-8")
    c2.write_text(json.dumps(malformed_card), encoding="utf-8")
    with pytest.raises(ValueError) as exc_second:
        e2e_mod._load_and_validate_all_scorecards(eval_multi, tag="paired", action_filter="")
    assert c2.name in str(exc_second.value) and "overall_pass" in str(exc_second.value)

    # First card malformed -> rejected naming first file + field
    c1.write_text(json.dumps(malformed_card), encoding="utf-8")
    c2.write_text(json.dumps(valid_pass_card), encoding="utf-8")
    with pytest.raises(ValueError) as exc_first:
        e2e_mod._load_and_validate_all_scorecards(eval_multi, tag="paired", action_filter="")
    assert c1.name in str(exc_first.value) and "overall_pass" in str(exc_first.value)

    # Run compare_extractions.py end-to-end CLI on real bundled clips (REV-1 FPS-normalized assertions)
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
    assert "Foot Skate P95 (cm/s)" in proc.stdout and "Body Accel RMS (m/s²)" in proc.stdout
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(rep["rows"]) == 2
    assert rep["rows"][0]["license_tier"] == "research_noncommercial"
    assert rep["rows"][1]["license_tier"] == "commercial_clean"
    assert rep["rows"][1]["planted_skate_p95_cm_s"] < rep["rows"][0]["planted_skate_p95_cm_s"]
    assert rep["rows"][1]["body_jitter_mps2"] > rep["rows"][0]["body_jitter_mps2"]
    assert out_md.is_file() and "| `gem_soma`" in out_md.read_text(encoding="utf-8")

    # Verify bundled summary JSON (including Retargeting peak fields) and GEM-SOMA example recipes
    ab_summary = json.loads((REPO_ROOT / "showcase" / "data" / "extraction_ab_summary.json").read_text(encoding="utf-8"))
    assert "staff_thrust_1080p" in ab_summary["clips"]
    leap_rows = ab_summary["clips"]["leap_slam_1080p_pure3d"]["rows"]
    assert leap_rows[0]["retargeted_foot_peak_z_m"] == 0.317
    assert leap_rows[1]["retargeted_foot_peak_z_m"] == 0.319
    gem_recipes = json.loads((REPO_ROOT / "configs" / "examples" / "thrust_leap_slam_gem_soma.json").read_text(encoding="utf-8"))
    assert len(gem_recipes) == 2
    assert "polearm:overhead_torso_align" in gem_recipes[1]["posture_modifiers"]
    for rec in gem_recipes:
        assert (REPO_ROOT / rec["npz"]).is_file()


def test_cache_models_to_drive_preserves_unrelated_user_hf_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-2: GEM-SOMA cache misses must only clean staging HF cache and never delete ~/.cache/huggingface/hub."""
    from unittest import mock

    colab_dir = REPO_ROOT / "scripts" / "colab"
    if str(colab_dir) not in sys.path:
        sys.path.insert(0, str(colab_dir))
    import cache_models_to_drive as cmd_mod  # noqa: E402

    fake_home = tmp_path / "home"
    unrelated_file = fake_home / ".cache" / "huggingface" / "hub" / "unrelated-model" / "keep"
    unrelated_file.parent.mkdir(parents=True, exist_ok=True)
    unrelated_file.write_text("do-not-delete", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    monkeypatch.setattr(cmd_mod, "SPAN_SR_SPEC", ("http://stub/span", "01_models/span/span.safetensors", 16))
    monkeypatch.setattr(cmd_mod, "YOLOX_MIN_BYTES", 16)
    monkeypatch.setattr(cmd_mod, "GEM_WEIGHT_SPECS", (("gem_a.pt", 16), ("gem_b.pt", 16)))
    monkeypatch.setattr(cmd_mod, "SOMA_ASSET_SPECS", (("soma_a.npz", 16), ("soma_b.npz", 16)))

    drive_root = tmp_path / "drive"
    stage_dir = tmp_path / "stage"
    # Treat the entire staging root as borrowed, including names previously used for downloads.
    for folder in ("hf_cache", "gem_soma_weights", "gem_soma_assets"):
        sibling = stage_dir / folder / "other-task" / "keep"
        sibling.parent.mkdir(parents=True, exist_ok=True)
        sibling.write_bytes(b"keep")
    (stage_dir / "gem_soma_drive_manifest.json").write_bytes(b"other run")

    def staging_snapshot():
        return {p.relative_to(stage_dir): p.read_bytes() if p.is_file() else None for p in stage_dir.rglob("*")}

    before = staging_snapshot()

    def _seed_drive(skip_rel: str) -> None:
        if drive_root.exists():
            shutil.rmtree(drive_root)
        all_specs = [
            (cmd_mod.SPAN_SR_SPEC[1], cmd_mod.SPAN_SR_SPEC[2]),
            ("01_models/gem_soma/weights/yolox_humanart.onnx", cmd_mod.YOLOX_MIN_BYTES),
            *[(f"01_models/gem_soma/weights/{fn}", mb) for fn, mb in cmd_mod.GEM_WEIGHT_SPECS],
            *[(f"01_models/gem_soma/soma_v0.3.3/{fn}", mb) for fn, mb in cmd_mod.SOMA_ASSET_SPECS],
        ]
        for rel, min_b in all_specs:
            if rel == skip_rel:
                continue
            dst = drive_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"x" * (min_b + 8))

    used_cache_dirs: list[str] = []

    def _fake_hf_download(repo_id: str, filename: str, *, local_dir: str, cache_dir: str | None = None, **kw) -> str:
        assert cache_dir is not None, "hf_hub_download must receive dedicated staging cache_dir"
        used_cache_dirs.append(cache_dir)
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        (Path(cache_dir) / "temp_blob").write_bytes(b"tmp")
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x" * 32)
        return str(out)

    import importlib.machinery

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.__spec__ = importlib.machinery.ModuleSpec("huggingface_hub", None)
    fake_hf.hf_hub_download = _fake_hf_download
    fake_hf.snapshot_download = lambda *a, **kw: None

    # 0. All-hit cache run (zero downloads) must preserve both global HF cache AND shared staging files
    _seed_drive(skip_rel="__NONE__")
    fake_hf_fail = types.ModuleType("huggingface_hub")
    fake_hf_fail.__spec__ = importlib.machinery.ModuleSpec("huggingface_hub", None)
    fake_hf_fail.hf_hub_download = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected download on cache hit"))
    fake_hf_fail.snapshot_download = fake_hf_fail.hf_hub_download
    manifest = drive_root / "01_models/gem_soma/gem_soma_drive_manifest.json"
    existing_tmp = manifest.with_suffix(".json.tmp")
    existing_tmp.write_bytes(b"other upload")
    argv = [
        "--backend", "gem_soma",
        "--drive-root", str(drive_root),
        "--stage-dir", str(stage_dir),
        "--hf-token-file", str(tmp_path / "no_token"),
    ]
    with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_fail}):
        cmd_mod.main(argv)
    assert unrelated_file.is_file() and unrelated_file.read_text(encoding="utf-8") == "do-not-delete"
    assert staging_snapshot() == before
    assert manifest.is_file() and existing_tmp.read_bytes() == b"other upload"

    with mock.patch.object(cmd_mod, "ensure_huggingface_hub", side_effect=RuntimeError("setup failed")):
        with pytest.raises(RuntimeError, match="setup failed"):
            cmd_mod.main(argv)
    assert staging_snapshot() == before

    # 1 & 2. Cache misses for GEM weight and SOMA asset use per-invocation temp cache dirs and leave sibling/global intact
    for missing_rel in (
        f"01_models/gem_soma/weights/{cmd_mod.GEM_WEIGHT_SPECS[0][0]}",
        f"01_models/gem_soma/soma_v0.3.3/{cmd_mod.SOMA_ASSET_SPECS[0][0]}",
    ):
        _seed_drive(missing_rel)
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            cmd_mod.main(argv)
        assert unrelated_file.is_file(), f"Unrelated HF cache file was deleted during {missing_rel} upload!"
        assert unrelated_file.read_text(encoding="utf-8") == "do-not-delete"
        assert staging_snapshot() == before
        assert (drive_root / missing_rel).is_file()
    assert len(used_cache_dirs) == 2
    assert len(set(used_cache_dirs)) == 2, "Each invocation must use a distinct per-invocation cache dir"
    assert all(str(stage_dir) in d for d in used_cache_dirs)

    _seed_drive("01_models/gem_soma/weights/gem_a.pt")
    with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_fail}):
        with pytest.raises(AssertionError, match="unexpected download"):
            cmd_mod.main(argv)
    assert staging_snapshot() == before


def test_resolve_gem_infer_cmd_respects_symlinked_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P2-2: Symlinked venv python must resolve gem-infer from the venv scripts dir before PATH."""
    colab_dir = REPO_ROOT / "scripts" / "colab"
    if str(colab_dir) not in sys.path:
        sys.path.insert(0, str(colab_dir))
    import run_gem_soma_extract as gem_runner  # noqa: E402

    base_bin = tmp_path / "base_python_bin"
    venv_bin = tmp_path / "my_venv" / "bin"
    other_path_bin = tmp_path / "other_path"
    for d in (base_bin, venv_bin, other_path_bin):
        d.mkdir(parents=True)

    real_py = base_bin / "python3.12"
    real_py.write_text("#!/bin/sh\n", encoding="utf-8")
    venv_py = venv_bin / "python"
    try:
        venv_py.symlink_to(real_py)
    except OSError:
        pytest.skip("Symlinks unsupported in this test environment")

    exe_name = "gem-infer.exe" if os.name == "nt" else "gem-infer"
    venv_gem = venv_bin / exe_name
    path_gem = other_path_bin / exe_name
    venv_gem.write_text("#!/bin/sh\necho venv\n", encoding="utf-8")
    path_gem.write_text("#!/bin/sh\necho path\n", encoding="utf-8")
    venv_gem.chmod(0o755)
    path_gem.chmod(0o755)

    monkeypatch.setattr(sys, "executable", str(venv_py))
    monkeypatch.setattr(gem_runner.sysconfig, "get_path", lambda name: str(venv_bin) if name == "scripts" else "")
    monkeypatch.setenv("PATH", str(other_path_bin))
    resolved = gem_runner._resolve_gem_infer_cmd()
    assert resolved == [str(venv_gem)]


def test_motion_fps_survives_adaptation_and_wire_conversion(tmp_path: Path) -> None:
    R, P = _make_synthetic_soma77_clip(6)
    for fps in (True, np.bool_(True), "30", np.array([30, 60])):
        with pytest.raises(ValueError, match="fps"):
            mc.soma77_to_canonical_v3(R, P, fps=fps)

    path = tmp_path / "clip.npz"
    motion = mc.soma77_to_canonical_v3(R, P, fps=29.97)
    for fps in (29.97, np.array([29.97])):
        motion.fps = fps
        mc.save_canonical_motion_v3(motion, path)
        assert mc.load_canonical_motion(path).fps == pytest.approx(29.97)

    # Reject overflow and underflow before touching the last valid output.
    saved = path.read_bytes()
    for fps in (1e-48, 1e40):
        motion.fps = fps
        with pytest.raises(ValueError, match="fps"):
            mc.save_canonical_motion_v3(motion, path)
        assert path.read_bytes() == saved


def test_canonical_motion_rejects_bad_fps_and_reordered_canonical22(tmp_path: Path) -> None:
    """S1: CanonicalMotion rejects non-scalar/boolean/string fps on read+write and enforces order for all built-in producers."""
    R, P = _make_synthetic_soma77_clip(6)
    m = mc.soma77_to_canonical_v3(R, P, fps=30.0)
    good_npz = tmp_path / "good_v3.npz"
    mc.save_canonical_motion_v3(m, good_npz)
    base_data = dict(np.load(good_npz, allow_pickle=False))

    # Writer rejects np.bool_(True) and string "30"
    for bad_write_fps in (np.bool_(True), True, "30"):
        m_bad = mc.soma77_to_canonical_v3(R, P, fps=30.0)
        m_bad.fps = bad_write_fps  # type: ignore[assignment]
        with pytest.raises(ValueError, match="fps"):
            mc.save_canonical_motion_v3(m_bad, tmp_path / "bad_write.npz")

    # Reader rejects multi-element [30, 60] and boolean [True] fps
    for bad_fps in (np.array([30.0, 60.0], dtype=np.float64), np.array([True], dtype=bool)):
        bad_p = tmp_path / f"bad_fps_{bad_fps.dtype}_{bad_fps.size}.npz"
        payload = dict(base_data)
        payload["fps"] = bad_fps
        np.savez(bad_p, **payload)
        with pytest.raises(ValueError, match="fps"):
            mc.load_canonical_motion(bad_p)

    # Reordered joint_names fails closed for ALL built-in source_skeleton identities (canonical22, smplh, somaskel77)
    reordered = list(mc.CANONICAL_JOINT_NAMES)
    reordered[1], reordered[2] = reordered[2], reordered[1]
    for builtin_skel in ("canonical22", "smplh", "somaskel77"):
        bad_order_p = tmp_path / f"bad_order_{builtin_skel}.npz"
        payload_ord = dict(base_data)
        payload_ord["source_skeleton"] = np.asarray(builtin_skel)
        payload_ord["joint_names"] = np.asarray(reordered)
        np.savez(bad_order_p, **payload_ord)
        with pytest.raises(ValueError, match="canonical parent-before-child"):
            mc.load_canonical_motion(bad_order_p)

    # Actual shipped showcase NPZs also fail closed if spine.001/spine.002 are swapped in a temporary copy
    for npz_name in (
        "thrust_flowhmr_wilor_fullbody.npz",
        "leap_slam_flowhmr_wilor_fullbody.npz",
        "thrust_gem_soma_canonical_v3.npz",
        "leap_slam_gem_soma_canonical_v3.npz",
    ):
        shipped = REPO_ROOT / "showcase" / "data" / npz_name
        if not shipped.is_file():
            continue
        raw = dict(np.load(shipped, allow_pickle=False))
        names = list(raw["joint_names"].tolist())
        names[1], names[2] = names[2], names[1]
        raw["joint_names"] = np.asarray(names)
        corrupted = tmp_path / f"swapped_{npz_name}"
        np.savez(corrupted, **raw)
        with pytest.raises(ValueError, match="canonical parent-before-child"):
            mc.load_canonical_motion(corrupted)

    # Custom plugin skeleton with explicit source_skeleton not in BUILTIN_CANONICAL_SKELETONS remains name-indexed
    custom_p = tmp_path / "custom_skel.npz"
    payload_custom = dict(base_data)
    payload_custom["joint_names"] = np.asarray(reordered)
    payload_custom["source_skeleton"] = np.asarray("custom_plugin_skel")
    np.savez(custom_p, **payload_custom)
    loaded_custom = mc.load_canonical_motion(custom_p)
    assert loaded_custom.joint_names[1] == "spine.002"


def test_flowhmr_source_bound_output_resolution_and_archive_isolation(tmp_path: Path) -> None:
    """PR #78 S1/S2/S3: bind FlowHMR exports cryptographically to input video SHA-256 and archive only current-run files."""
    import hashlib
    import tarfile
    from unittest import mock

    import contract_schemas as cs

    # S3: SSOT checkpoint helpers validate and map all modes consistently
    assert cs.resolve_flowhmr_selected_variants("base") == ("base",)
    assert cs.resolve_flowhmr_selected_variants("rl_smooth") == ("rl_smooth",)
    assert cs.resolve_flowhmr_selected_variants("both") == ("base", "rl_smooth")
    assert cs.resolve_flowhmr_primary_variant("base") == "base"
    assert cs.resolve_flowhmr_primary_variant("rl_smooth") == "rl_smooth"
    assert cs.resolve_flowhmr_primary_variant("both") == "base"
    with pytest.raises(ValueError):
        cs.resolve_flowhmr_primary_variant("latest")

    rf_spec = importlib.util.spec_from_file_location(
        "run_flowhmr_extract_s1_s2_mod",
        REPO_ROOT / "scripts" / "colab" / "run_flowhmr_extract.py",
    )
    assert rf_spec and rf_spec.loader
    rf = importlib.util.module_from_spec(rf_spec)
    rf_spec.loader.exec_module(rf)

    # Minimal synthetic 52-joint SMPL-H body model for real NumPy export_smplh_fk execution
    smplh_npz = tmp_path / "smplh_neutral.npz"
    v_count = 52
    j_count = 52
    parents = np.array([-1] + [0] * (j_count - 1), dtype=np.int64)
    np.savez(
        smplh_npz,
        v_template=np.zeros((v_count, 3), dtype=np.float32),
        shapedirs=np.zeros((v_count, 3, 10), dtype=np.float32),
        J_regressor=np.eye(j_count, v_count, dtype=np.float32),
        kintree_table=np.vstack([parents, np.arange(j_count, dtype=np.int64)]),
    )

    # Exact upstream flowhmr.utils.video_cache.video_output_name directory allocator semantics
    def upstream_video_output_name(video: Path, output_root: Path) -> str:
        stem = video.stem
        key = hashlib.sha256(video.read_bytes()).hexdigest()

        def matches(folder: Path) -> bool:
            marker = folder / ".source.sha256"
            return marker.is_file() and marker.read_bytes().strip() == key.encode("ascii")

        alternate = f"{stem}-{key[:12]}"
        if matches(output_root / alternate):
            return alternate
        for name in (stem, alternate):
            folder = output_root / name
            try:
                folder.mkdir(parents=True)
            except FileExistsError:
                if not matches(folder):
                    continue
            else:
                (folder / ".source.sha256").write_text(key + "\n", encoding="ascii")
            return name
        raise FileExistsError(f"Cannot allocate output dir for {video}")

    # Two distinct videos sharing the exact same stem `clip.mp4`
    vid_a = tmp_path / "A" / "clip.mp4"
    vid_b = tmp_path / "B" / "clip.mp4"
    vid_a.parent.mkdir(parents=True)
    vid_b.parent.mkdir(parents=True)
    src_thrust = REPO_ROOT / "showcase" / "videos" / "input_thrust_1080p.mp4"
    src_leap = REPO_ROOT / "showcase" / "videos" / "input_leap_slam_1080p.mp4"
    if src_thrust.is_file() and src_leap.is_file():
        shutil.copy2(src_thrust, vid_a)
        shutil.copy2(src_leap, vid_b)
    else:
        vid_a.write_bytes(b"video-A-payload")
        vid_b.write_bytes(b"video-B-payload")

    sha_a = hashlib.sha256(vid_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(vid_b.read_bytes()).hexdigest()
    markers_by_sha = {sha_a: 1.0, sha_b: 2.0}

    def _make_fake_upstream_run(repo_dir: Path, *, after_write=None):
        def _fake_run(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None, check: bool = True) -> None:
            video_p = Path(cmd[2]).resolve()
            ckpt_arg = cmd[cmd.index("--ckpt") + 1]
            upstream_id = Path(ckpt_arg).stem
            out_name = upstream_video_output_name(video_p, repo_dir / "output")
            marker_val = markers_by_sha[hashlib.sha256(video_p.read_bytes()).hexdigest()]
            raw_out = repo_dir / "output" / out_name / f"{upstream_id}.npz"
            np.savez(
                raw_out,
                poses=np.zeros((10, 52, 3), dtype=np.float32),
                trans=np.full((10, 3), marker_val, dtype=np.float32),
                betas=np.zeros((10,), dtype=np.float32),
                mocap_framerate=np.asarray(30.0, dtype=np.float32),
            )
            if after_write is not None:
                after_write(video_p, upstream_id)

        return _fake_run

    # S1 Sequence 1: A (--tag a --checkpoint both) then B (--tag b --checkpoint rl_smooth) in shared work-dir
    repo1 = tmp_path / "work1" / "FlowHMR"
    repo1.mkdir(parents=True)
    out_dir1 = tmp_path / "exports1"
    out_dir1.mkdir(parents=True)
    with mock.patch.object(rf, "run", side_effect=_make_fake_upstream_run(repo1)):
        rf.export_flowhmr_variants(
            repo=repo1,
            video=vid_a,
            tag="a",
            selected_variants=cs.resolve_flowhmr_selected_variants("both"),
            smplh_dst=smplh_npz,
            out_dir=out_dir1,
            out_tar=tmp_path / "tar_a_both.tar",
            vram_mb=24000,
            chunk_sz="32",
            env={},
        )
        rf.export_flowhmr_variants(
            repo=repo1,
            video=vid_b,
            tag="b",
            selected_variants=cs.resolve_flowhmr_selected_variants("rl_smooth"),
            smplh_dst=smplh_npz,
            out_dir=out_dir1,
            out_tar=tmp_path / "tar_b_rl.tar",
            vram_mb=24000,
            chunk_sz="32",
            env={},
        )
    b_raw = np.load(out_dir1 / "b_flowhmr_rl_smooth_static.npz")
    b_fk = np.load(out_dir1 / "b_flowhmr_rl_smooth_static_fk.npz")
    assert np.allclose(b_raw["trans"], 2.0)
    assert np.allclose(b_fk["trans"], 2.0)
    assert np.allclose(b_fk["joints_3d"][:, 0, :], 2.0)

    # S1 Sequence 2: fresh work-dir, A (--checkpoint base only) then B (--checkpoint rl_smooth)
    repo2 = tmp_path / "work2" / "FlowHMR"
    repo2.mkdir(parents=True)
    out_dir2 = tmp_path / "exports2"
    out_dir2.mkdir(parents=True)
    with mock.patch.object(rf, "run", side_effect=_make_fake_upstream_run(repo2)):
        rf.export_flowhmr_variants(
            repo=repo2,
            video=vid_a,
            tag="a",
            selected_variants=cs.resolve_flowhmr_selected_variants("base"),
            smplh_dst=smplh_npz,
            out_dir=out_dir2,
            out_tar=tmp_path / "tar2_a_base.tar",
            vram_mb=24000,
            chunk_sz="32",
            env={},
        )
        rf.export_flowhmr_variants(
            repo=repo2,
            video=vid_b,
            tag="b",
            selected_variants=cs.resolve_flowhmr_selected_variants("rl_smooth"),
            smplh_dst=smplh_npz,
            out_dir=out_dir2,
            out_tar=tmp_path / "tar2_b_rl.tar",
            vram_mb=24000,
            chunk_sz="32",
            env={},
        )
    assert np.allclose(np.load(out_dir2 / "b_flowhmr_rl_smooth_static.npz")["trans"], 2.0)
    assert np.allclose(np.load(out_dir2 / "b_flowhmr_rl_smooth_static_fk.npz")["trans"], 2.0)

    # S1 fail-closed: unmarked bare stem output directory is rejected (never silently reused)
    repo3 = tmp_path / "work3" / "FlowHMR"
    bare = repo3 / "output" / "clip"
    bare.mkdir(parents=True)
    (bare / "flowhmr_latest.npz").write_bytes(b"stale")
    with pytest.raises(RuntimeError, match=r"\.source\.sha256"):
        rf.resolve_flowhmr_output_npz(repo3, vid_b, "flowhmr_latest")

    # S2: TAR contains ONLY current-run artifacts (same tag successive runs AND different tags in shared out_dir)
    shared_out = tmp_path / "shared_exports"
    shared_out.mkdir(parents=True)
    tar_1 = tmp_path / "s2_a_both.tar"
    tar_2 = tmp_path / "s2_a_rl.tar"
    tar_3 = tmp_path / "s2_b_base.tar"
    with mock.patch.object(rf, "run", side_effect=_make_fake_upstream_run(repo1)):
        rf.export_flowhmr_variants(
            repo=repo1,
            video=vid_a,
            tag="a",
            selected_variants=cs.resolve_flowhmr_selected_variants("both"),
            smplh_dst=smplh_npz,
            out_dir=shared_out,
            out_tar=tar_1,
            vram_mb=24000,
            chunk_sz="32",
            env={},
        )
        rf.export_flowhmr_variants(
            repo=repo1,
            video=vid_a,
            tag="a",
            selected_variants=cs.resolve_flowhmr_selected_variants("rl_smooth"),
            smplh_dst=smplh_npz,
            out_dir=shared_out,
            out_tar=tar_2,
            vram_mb=24000,
            chunk_sz="32",
            env={},
        )
        rf.export_flowhmr_variants(
            repo=repo1,
            video=vid_b,
            tag="b",
            selected_variants=cs.resolve_flowhmr_selected_variants("base"),
            smplh_dst=smplh_npz,
            out_dir=shared_out,
            out_tar=tar_3,
            vram_mb=24000,
            chunk_sz="32",
            env={},
        )
    with tarfile.open(tar_2, "r") as tf2:
        assert sorted(tf2.getnames()) == [
            "a_flowhmr_meta.json",
            "a_flowhmr_rl_smooth_static.npz",
            "a_flowhmr_rl_smooth_static_fk.npz",
        ]
    # Earlier base files remain untouched on disk even though excluded from tar_2
    assert (shared_out / "a_flowhmr_base_static.npz").is_file()
    assert (shared_out / "a_flowhmr_base_static_fk.npz").is_file()
    with tarfile.open(tar_3, "r") as tf3:
        assert sorted(tf3.getnames()) == [
            "b_flowhmr_base_static.npz",
            "b_flowhmr_base_static_fk.npz",
            "b_flowhmr_meta.json",
        ]

    # N1 Case 1 (in-flight replacement between pass 1 and pass 2 of --checkpoint both):
    # Atomically replacing clip.mp4 with B right after pass 1's export_smplh_fk must NOT mix A and B in the TAR.
    repo_n1 = tmp_path / "work_n1" / "FlowHMR"
    repo_n1.mkdir(parents=True)
    out_n1 = tmp_path / "exports_n1"
    out_n1.mkdir(parents=True)
    tar_n1 = tmp_path / "tar_n1_both.tar"
    mutable_clip = tmp_path / "mutable_dir" / "clip.mp4"
    mutable_clip.parent.mkdir(parents=True)
    shutil.copy2(vid_a, mutable_clip)
    staged_b = tmp_path / "mutable_dir" / "staged_b.mp4"
    shutil.copy2(vid_b, staged_b)

    real_export_fk = rf.export_smplh_fk
    fk_calls = 0

    def _replace_after_first_fk(raw_npz: Path, smplh_p: Path, out_fk_npz: Path) -> dict:
        nonlocal fk_calls
        res = real_export_fk(raw_npz, smplh_p, out_fk_npz)
        fk_calls += 1
        if fk_calls == 1:
            os.replace(staged_b, mutable_clip)
        return res

    with (
        mock.patch.object(rf, "run", side_effect=_make_fake_upstream_run(repo_n1)),
        mock.patch.object(rf, "export_smplh_fk", side_effect=_replace_after_first_fk),
    ):
        rf.export_flowhmr_variants(
            repo=repo_n1,
            video=mutable_clip,
            tag="n1",
            selected_variants=cs.resolve_flowhmr_selected_variants("both"),
            smplh_dst=smplh_npz,
            out_dir=out_n1,
            out_tar=tar_n1,
            vram_mb=24000,
            chunk_sz="32",
            env={},
        )
    assert hashlib.sha256(mutable_clip.read_bytes()).hexdigest() == sha_b
    with tarfile.open(tar_n1, "r") as tf_n1:
        assert sorted(tf_n1.getnames()) == [
            "n1_flowhmr_base_static.npz",
            "n1_flowhmr_base_static_fk.npz",
            "n1_flowhmr_meta.json",
            "n1_flowhmr_rl_smooth_static.npz",
            "n1_flowhmr_rl_smooth_static_fk.npz",
        ]
        for member in (
            "n1_flowhmr_base_static.npz",
            "n1_flowhmr_base_static_fk.npz",
            "n1_flowhmr_rl_smooth_static.npz",
            "n1_flowhmr_rl_smooth_static_fk.npz",
        ):
            extracted = tf_n1.extractfile(member)
            assert extracted is not None
            arr = np.load(extracted)
            assert np.allclose(arr["trans"], 1.0), f"Expected pure A marker 1.0 in {member}"

    # N1 Case 2 (in-flight restore of cached A after B's upstream inference returns, before NPZ resolution):
    # Must export B's marker 2.0 (never stale cached A marker 1.0).
    repo_n2 = tmp_path / "work_n2" / "FlowHMR"
    repo_n2.mkdir(parents=True)
    out_n2 = tmp_path / "exports_n2"
    out_n2.mkdir(parents=True)
    clip_n2 = tmp_path / "mutable_dir2" / "clip.mp4"
    clip_n2.parent.mkdir(parents=True)
    shutil.copy2(vid_a, clip_n2)
    with mock.patch.object(rf, "run", side_effect=_make_fake_upstream_run(repo_n2)):
        rf.export_flowhmr_variants(
            repo=repo_n2,
            video=clip_n2,
            tag="cached_a",
            selected_variants=cs.resolve_flowhmr_selected_variants("rl_smooth"),
            smplh_dst=smplh_npz,
            out_dir=out_n2,
            out_tar=tmp_path / "tar_n2_a.tar",
            vram_mb=24000,
            chunk_sz="32",
            env={},
        )
    shutil.copy2(vid_b, clip_n2)
    staged_a_restore = tmp_path / "mutable_dir2" / "staged_a.mp4"
    shutil.copy2(vid_a, staged_a_restore)
    tar_n2_b = tmp_path / "tar_n2_b.tar"

    def _restore_a_after_b_inference(_vp: Path, _uid: str) -> None:
        os.replace(staged_a_restore, clip_n2)

    with mock.patch.object(
        rf,
        "run",
        side_effect=_make_fake_upstream_run(repo_n2, after_write=_restore_a_after_b_inference),
    ):
        rf.export_flowhmr_variants(
            repo=repo_n2,
            video=clip_n2,
            tag="run_b",
            selected_variants=cs.resolve_flowhmr_selected_variants("rl_smooth"),
            smplh_dst=smplh_npz,
            out_dir=out_n2,
            out_tar=tar_n2_b,
            vram_mb=24000,
            chunk_sz="32",
            env={},
        )
    assert hashlib.sha256(clip_n2.read_bytes()).hexdigest() == sha_a
    with tarfile.open(tar_n2_b, "r") as tf_n2:
        assert sorted(tf_n2.getnames()) == [
            "run_b_flowhmr_meta.json",
            "run_b_flowhmr_rl_smooth_static.npz",
            "run_b_flowhmr_rl_smooth_static_fk.npz",
        ]
        for member in ("run_b_flowhmr_rl_smooth_static.npz", "run_b_flowhmr_rl_smooth_static_fk.npz"):
            extracted = tf_n2.extractfile(member)
            assert extracted is not None
            arr = np.load(extracted)
            assert np.allclose(arr["trans"], 2.0), f"Expected pure B marker 2.0 in {member}"


@pytest.fixture
def flowhmr_extract_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_flowhmr_extract_test_mod",
        REPO_ROOT / "scripts" / "colab" / "run_flowhmr_extract.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_flowhmr_torch_runtime_preflight_and_doc_alignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flowhmr_extract_module,
) -> None:
    """Issue #79: fail closed before downloads on missing jit.load/CUDA, target active python, and keep docs aligned."""
    import shlex
    import types
    from unittest import mock

    rf = flowhmr_extract_module
    custom_py = tmp_path / "custom env" / "bin" / "python"
    monkeypatch.chdir(tmp_path)
    expected_cmd = rf.format_flowhmr_torch_install_cmd(custom_py)
    assert f"--python {shlex.quote(str(custom_py))}" in expected_cmd
    assert "--python .venv" not in expected_cmd

    tv_stub = types.SimpleNamespace(__version__="0.29.2+cu132")
    cuda_ok = types.SimpleNamespace(is_available=lambda: True)
    cuda_off = types.SimpleNamespace(is_available=lambda: False)

    # 1. Missing torch.jit.load (PyTorch 2.16+ regression) names SAM 3D Body & active interpreter recovery command
    torch_216 = types.SimpleNamespace(
        __version__="2.16.0+cu132",
        version=types.SimpleNamespace(cuda="13.2"),
        cuda=cuda_ok,
        jit=types.SimpleNamespace(),
    )
    with pytest.raises(RuntimeError) as exc_info:
        rf.verify_flowhmr_torch_runtime(torch_mod=torch_216, torchvision_mod=tv_stub, python_exe=custom_py)
    msg = str(exc_info.value)
    assert "2.16.0+cu132" in msg
    assert "SAM 3D Body" in msg
    assert "mhr_head.py" in msg
    assert "torch.jit.load" in msg
    assert expected_cmd in msg
    assert "gem_soma" in msg

    # Non-callable / absent jit attribute also fails closed
    for bad_torch in (
        types.SimpleNamespace(__version__="2.16.0", cuda=cuda_ok, jit=None),
        types.SimpleNamespace(__version__="2.16.0", cuda=cuda_ok, jit=types.SimpleNamespace(load=None)),
    ):
        with pytest.raises(RuntimeError, match="torch.jit.load"):
            rf.verify_flowhmr_torch_runtime(torch_mod=bad_torch, torchvision_mod=tv_stub, python_exe=custom_py)

    # Missing torch or broken torchvision ABI fails closed with active interpreter recovery command
    with mock.patch.object(rf.importlib, "import_module", side_effect=ModuleNotFoundError("No module named 'torch'")):
        with pytest.raises(RuntimeError) as exc_missing:
            rf.verify_flowhmr_torch_runtime(python_exe=custom_py)
        assert expected_cmd in str(exc_missing.value)

    torch_215 = types.SimpleNamespace(
        __version__="2.15.0+cu132",
        version=types.SimpleNamespace(cuda="13.2"),
        cuda=cuda_ok,
        jit=types.SimpleNamespace(load=lambda *a, **kw: None),
    )
    with mock.patch.object(rf.importlib, "import_module", side_effect=OSError("libtorch_cuda.so ABI mismatch")):
        with pytest.raises(RuntimeError) as exc_tv:
            rf.verify_flowhmr_torch_runtime(torch_mod=torch_215, python_exe=custom_py)
        assert "torchvision" in str(exc_tv.value)
        assert expected_cmd in str(exc_tv.value)

    # CPU-only wheel fails closed and provides recovery command
    torch_215_cpu = types.SimpleNamespace(
        __version__="2.15.0+cpu",
        version=types.SimpleNamespace(cuda=None),
        cuda=cuda_off,
        jit=types.SimpleNamespace(load=lambda *a, **kw: None),
    )
    with pytest.raises(RuntimeError) as exc_cpu:
        rf.verify_flowhmr_torch_runtime(
            torch_mod=torch_215_cpu,
            torchvision_mod=types.SimpleNamespace(__version__="0.29.2+cpu"),
            python_exe=custom_py,
        )
    cpu_msg = str(exc_cpu.value)
    assert "CUDA is unavailable" in cpu_msg
    assert "CPU-only PyTorch wheel" in cpu_msg
    assert expected_cmd in cpu_msg

    # CUDA-built wheel with unavailable GPU directs driver/device visibility checks first
    torch_215_cu_no_dev = types.SimpleNamespace(
        __version__="2.15.0+cu132",
        version=types.SimpleNamespace(cuda="13.2"),
        cuda=cuda_off,
        jit=types.SimpleNamespace(load=lambda *a, **kw: None),
    )
    with pytest.raises(RuntimeError) as exc_cu_off:
        rf.verify_flowhmr_torch_runtime(
            torch_mod=torch_215_cu_no_dev,
            torchvision_mod=tv_stub,
            python_exe=custom_py,
        )
    cu_off_msg = str(exc_cu_off.value)
    assert "already includes CUDA support" in cu_off_msg
    assert "nvidia-smi" in cu_off_msg
    assert expected_cmd in cu_off_msg

    # Healthy CUDA runtime passes and returns full diagnostic metadata
    info = rf.verify_flowhmr_torch_runtime(torch_mod=torch_215, torchvision_mod=tv_stub)
    assert info == {
        "torch_version": "2.15.0+cu132",
        "torchvision_version": "0.29.2+cu132",
        "cuda_version": "13.2",
        "cuda_available": True,
        "has_torch_jit_load": True,
    }

    # 2. main() fails closed BEFORE running nvidia-smi, git clone, pip install, or checkpoint downloads
    fake_video = tmp_path / "thrust.mp4"
    fake_video.write_bytes(b"fake-video")
    with (
        mock.patch.object(rf, "verify_flowhmr_torch_runtime", side_effect=RuntimeError("incompatible torch 2.16")),
        mock.patch.object(rf, "run") as m_run,
    ):
        with pytest.raises(RuntimeError, match="incompatible torch 2.16"):
            rf.main(["--video", str(fake_video), "--work-dir", str(tmp_path / "work")])
        m_run.assert_not_called()

    # 3. Installation docs agree with Option B constants while keeping Option A (gem_soma) independent
    for doc_rel in ("README.md", "README_zh-CN.md", "docs/MODEL_DOWNLOADS.md"):
        doc_text = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
        assert f'"{rf.FLOWHMR_TORCH_SPEC}" "{rf.FLOWHMR_TORCHVISION_SPEC}"' in doc_text, (
            f"{doc_rel} must specify {rf.FLOWHMR_TORCH_SPEC} and {rf.FLOWHMR_TORCHVISION_SPEC} for Option B"
        )
        assert '"torch>=2.10,<3.0" "torchvision>=0.25,<1.0"' in doc_text, (
            f"{doc_rel} must keep Option A (gem_soma) independently installable"
        )


def test_option_b_intentional_exceptions_and_chumpy_stub(flowhmr_extract_module) -> None:
    """Issue #79: verify the five documented Option B overrides align with pyproject.toml and the chumpy stub works."""
    import tomllib

    rf = flowhmr_extract_module
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    gpu_deps = set(pyproject["project"]["optional-dependencies"]["gpu"])
    excluded = set(pyproject["tool"]["uv"]["exclude-dependencies"])

    assert rf.FLOWHMR_ULTRALYTICS_SPEC in gpu_deps
    assert rf.FLOWHMR_OPENCV_HEADLESS_SPEC in gpu_deps
    assert "opencv-python" in excluded

    guide_text = (REPO_ROOT / "docs" / "MODEL_DOWNLOADS.md").read_text(encoding="utf-8")
    for expected_entry in (
        "`wilor-mini` -> `torch`",
        "`wilor-mini` -> `ultralytics`",
        "`wilor-mini` -> `opencv-python`",
        "`wilor-mini` -> `chumpy`",
        "`ultralytics` -> `opencv-python`",
    ):
        assert expected_entry in guide_text, f"Missing documented Option B exception in docs/MODEL_DOWNLOADS.md: {expected_entry}"

    # Verify the intentional WiLoR pure-Python chumpy unpickling stub in extract_wilor_hands.py works
    stub_probe = (
        "import ast, pickle, sys, types\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        f"src = Path({str(REPO_ROOT / 'scripts' / 'local' / 'extract_wilor_hands.py')!r}).read_text(encoding='utf-8')\n"
        "tree = ast.parse(src)\n"
        "# Execute up through the chumpy stub block (stops before `import torch`)\n"
        "body = []\n"
        "for node in tree.body:\n"
        "    if isinstance(node, ast.Import) and any(a.name == 'torch' for a in node.names):\n"
        "        break\n"
        "    body.append(node)\n"
        "ns = {}\n"
        "exec(compile(ast.Module(body=body, type_ignores=[]), '<chumpy_stub>', 'exec'), ns)\n"
        "ch = sys.modules['chumpy.ch'].Ch()\n"
        "ch.__setstate__({'x': np.array([1.0, 2.0, 3.0], dtype=np.float32)})\n"
        "assert np.allclose(np.asarray(ch), [1.0, 2.0, 3.0])\n"
        "sel = sys.modules['chumpy.reordering'].Select()\n"
        "sel.__setstate__({'a': np.arange(6, dtype=np.float32), 'idxs': [5, 3, 1, 0], 'preferred_shape': (2, 2)})\n"
        "assert np.allclose(sel.r, [[5.0, 3.0], [1.0, 0.0]])\n"
    )
    proc = subprocess.run([sys.executable, "-c", stub_probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"chumpy stub probe failed:\n{proc.stderr}"


def test_flowhmr_fallback_installer_constraints_and_fresh_subprocess_check(
    tmp_path: Path,
    flowhmr_extract_module,
) -> None:
    """Issue #79: fallback install passes torch/vision constraints and verifies in a fresh subprocess."""
    import importlib
    from unittest import mock

    rf = flowhmr_extract_module
    site_dir = tmp_path / "disposable_site"
    site_dir.mkdir()

    torch_215_src = (
        "__version__ = '2.15.0+cu132'\n"
        "class _Ver:\n"
        "    cuda = '13.2'\n"
        "version = _Ver()\n"
        "class _Cuda:\n"
        "    @staticmethod\n"
        "    def is_available():\n"
        "        return True\n"
        "cuda = _Cuda()\n"
        "class _Jit:\n"
        "    @staticmethod\n"
        "    def load(*a, **kw):\n"
        "        return None\n"
        "jit = _Jit()\n"
    )
    torch_216_src = (
        "__version__ = '2.16.0+cu132'\n"
        "class _Ver:\n"
        "    cuda = '13.2'\n"
        "version = _Ver()\n"
        "class _Cuda:\n"
        "    @staticmethod\n"
        "    def is_available():\n"
        "        return True\n"
        "cuda = _Cuda()\n"
        "class _Jit:\n"
        "    pass\n"
        "jit = _Jit()\n"
    )
    (site_dir / "torch.py").write_text(torch_215_src, encoding="utf-8")
    (site_dir / "torchvision.py").write_text("__version__ = '0.29.2+cu132'\n", encoding="utf-8")

    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = f"{site_dir}{os.pathsep}{child_env['PYTHONPATH']}" if child_env.get("PYTHONPATH") else str(site_dir)

    # Simulate first in-process preflight importing torch 2.15 before fallback install runs
    sys.path.insert(0, str(site_dir))
    saved_torch = sys.modules.pop("torch", None)
    saved_tv = sys.modules.pop("torchvision", None)
    try:
        in_proc_torch = importlib.import_module("torch")
        assert in_proc_torch.__version__ == "2.15.0+cu132"
        rf.verify_flowhmr_torch_runtime()

        # Case 1: Installer mutates on-disk torch to 2.16 (without jit.load); fresh subprocess MUST fail
        # and MUST NOT write `.flowhmr_deps_ok` even though in-process sys.modules["torch"] is still 2.15.
        work_fail = tmp_path / "work_fail"
        work_fail.mkdir()
        seen_constraints: list[str] = []

        def _mutating_installer(cmd: list[str], *, cwd=None, env=None, check=True) -> None:
            assert "-c" in cmd, f"Fallback install must pass -c constraints file: {cmd}"
            c_path = Path(cmd[cmd.index("-c") + 1])
            seen_constraints.append(c_path.read_text(encoding="utf-8"))
            (site_dir / "torch.py").write_text(torch_216_src, encoding="utf-8")

        with (
            mock.patch.object(rf.importlib.util, "find_spec", side_effect=lambda name: None if name == "roma" else object()),
            mock.patch.object(rf, "run", side_effect=_mutating_installer),
        ):
            with pytest.raises(RuntimeError, match=r"2\.16\.0\+cu132|torch\.jit\.load"):
                rf.ensure_flowhmr_fallback_deps(work_fail, python_exe=sys.executable, env=child_env)

        assert seen_constraints and rf.FLOWHMR_TORCH_SPEC in seen_constraints[0]
        assert rf.FLOWHMR_TORCHVISION_SPEC in seen_constraints[0]
        assert not (work_fail / ".flowhmr_deps_ok").exists()

        # Case 2: On-disk torch remains healthy 2.15; fresh subprocess passes and writes `.flowhmr_deps_ok`
        (site_dir / "torch.py").write_text(torch_215_src, encoding="utf-8")
        work_ok = tmp_path / "work_ok"
        work_ok.mkdir()
        with (
            mock.patch.object(rf.importlib.util, "find_spec", side_effect=lambda name: None if name == "roma" else object()),
            mock.patch.object(rf, "run", return_value=None),
        ):
            assert rf.ensure_flowhmr_fallback_deps(work_ok, python_exe=sys.executable, env=child_env) is True
        assert (work_ok / ".flowhmr_deps_ok").is_file()
    finally:
        if str(site_dir) in sys.path:
            sys.path.remove(str(site_dir))
        sys.modules.pop("torch", None)
        sys.modules.pop("torchvision", None)
        if saved_torch is not None:
            sys.modules["torch"] = saved_torch
        if saved_tv is not None:
            sys.modules["torchvision"] = saved_tv


@pytest.mark.skipif(
    os.environ.get("BYOMOCAP_RUN_GPU_TESTS", "").strip().lower() not in {"1", "true", "yes"},
    reason="Set BYOMOCAP_RUN_GPU_TESTS=1 on a CUDA runtime to run FlowHMR/SAM GPU smoke tests.",
)
def test_flowhmr_gpu_runtime_and_synthetic_jit_smoke(tmp_path: Path, flowhmr_extract_module) -> None:
    """Issue #79 GPU smoke test: verifies CUDA torch/torchvision ABI, synthetic TorchScript roundtrip, and Option B packages."""
    import importlib.metadata as md

    import cv2
    import torch
    import torchvision.ops
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    rf = flowhmr_extract_module
    info = rf.verify_flowhmr_torch_runtime()
    assert info["has_torch_jit_load"] is True
    assert info["cuda_available"] is True
    assert hasattr(cv2, "solvePnPRansac")

    # Exercise torchvision CUDA C++ ABI
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], device="cuda")
    scores = torch.tensor([0.9, 0.8], device="cuda")
    keep = torchvision.ops.nms(boxes, scores, 0.5)
    assert keep.numel() >= 1

    # Exercise synthetic TorchScript serialization/deserialization on CUDA
    class _TinyMhrProbe(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0 + 1.0

    probe_pt = tmp_path / "tiny_probe.pt"
    torch.jit.save(torch.jit.script(_TinyMhrProbe()), str(probe_pt))
    loaded_probe = torch.jit.load(str(probe_pt), map_location="cuda")
    probe_out = loaded_probe(torch.tensor([3.0], device="cuda"))
    assert float(probe_out.item()) == pytest.approx(7.0)

    # Verify the five documented Option B package/override invariants directly in the live GPU venv
    for req_spec in (
        rf.FLOWHMR_TORCH_SPEC,
        rf.FLOWHMR_TORCHVISION_SPEC,
        rf.FLOWHMR_ULTRALYTICS_SPEC,
        rf.FLOWHMR_OPENCV_HEADLESS_SPEC,
        "wilor-mini",
    ):
        req = Requirement(req_spec)
        installed_ver = md.version(req.name)
        assert req.specifier.contains(Version(installed_ver), prereleases=True), (
            f"Installed {req.name}=={installed_ver} does not satisfy {req_spec}"
        )
    for excluded_pkg in ("opencv-python", "chumpy"):
        with pytest.raises(md.PackageNotFoundError):
            md.version(excluded_pkg)

    wilor_reqs = {
        Requirement(r).name.lower(): Requirement(r)
        for r in (md.distribution("wilor-mini").requires or ())
        if Requirement(r).marker is None or Requirement(r).marker.evaluate({"extra": ""})
    }
    assert wilor_reqs["torch"].specifier == SpecifierSet(">=2.0,<=2.5")
    assert wilor_reqs["ultralytics"].specifier == SpecifierSet("==8.1.34")
    assert wilor_reqs["opencv-python"].specifier == SpecifierSet("")
    assert (wilor_reqs["chumpy"].url or "").rstrip("/").removesuffix(".git") == "git+https://github.com/mattloper/chumpy"

    ultra_reqs = {
        Requirement(r).name.lower(): Requirement(r)
        for r in (md.distribution("ultralytics").requires or ())
        if Requirement(r).marker is None or Requirement(r).marker.evaluate({"extra": ""})
    }
    assert ultra_reqs["opencv-python"].specifier == SpecifierSet(">=4.7.0,!=4.13.0.90")


@pytest.mark.skipif(
    os.environ.get("BYOMOCAP_RUN_GPU_TESTS", "").strip().lower() not in {"1", "true", "yes"},
    reason="Set BYOMOCAP_RUN_GPU_TESTS=1 on a CUDA runtime to run real SAM MHR deserialization smoke test.",
)
def test_flowhmr_real_sam_mhr_deserialization_smoke(flowhmr_extract_module) -> None:
    """Issue #79 real-asset GPU smoke test: loads staged SAM 3D Body `mhr_model.pt` onto CUDA via `torch.jit.load`."""
    import torch

    sam_mhr_env = os.environ.get("BYOMOCAP_SAM_MHR_PT", "").strip()
    if not sam_mhr_env:
        drive_root = os.environ.get("BYOMOCAP_DRIVE_ROOT", "").strip()
        if drive_root:
            cand = Path(drive_root) / "01_models/flowhmr/ckpts/sam-3d-body-dinov3/assets/mhr_model.pt"
            if cand.is_file():
                sam_mhr_env = str(cand)
    if not sam_mhr_env:
        pytest.skip("Set BYOMOCAP_SAM_MHR_PT or BYOMOCAP_DRIVE_ROOT with staged SAM mhr_model.pt to run real MHR load.")

    sam_mhr_path = Path(sam_mhr_env)
    assert sam_mhr_path.is_file(), f"Missing staged SAM mhr_model.pt: {sam_mhr_path}"
    flowhmr_extract_module.verify_flowhmr_torch_runtime()
    mhr_mod = torch.jit.load(str(sam_mhr_path), map_location="cuda")
    assert isinstance(mhr_mod, torch.jit.ScriptModule)


def _write_synthetic_dinov3_zip(
    zip_path: Path,
    *,
    root_name: str = "facebookresearch-dinov3-abc1234",
    include_hubconf: bool = True,
    include_dinov3_pkg: bool = True,
    include_hub_backbones: bool = True,
    extra_entries: dict[str, str] | None = None,
) -> Path:
    import zipfile

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if include_hubconf:
            zf.writestr(
                f"{root_name}/hubconf.py",
                (
                    "from dinov3.hub.backbones import dinov3_vitl16\n"
                    "__all__ = ['dinov3_vitl16']\n"
                ),
            )
        if include_dinov3_pkg:
            zf.writestr(f"{root_name}/dinov3/__init__.py", "__all__ = ['hub']\n")
            zf.writestr(f"{root_name}/dinov3/hub/__init__.py", "__all__ = ['backbones']\n")
            if include_hub_backbones:
                zf.writestr(
                    f"{root_name}/dinov3/hub/backbones.py",
                    (
                        "def dinov3_vitl16(*args, **kwargs):\n"
                        "    return {'entrypoint': 'dinov3_vitl16', 'args': args, 'kwargs': kwargs}\n"
                    ),
                )
        for rel_name, content in (extra_entries or {}).items():
            zf.writestr(rel_name, content)
    return zip_path


def test_resolve_torch_hub_dir_precedence(tmp_path: Path, flowhmr_extract_module) -> None:
    rf = flowhmr_extract_module
    torch_home = tmp_path / "custom_torch"
    xdg_home = tmp_path / "custom_xdg"
    assert rf.resolve_torch_hub_dir({"TORCH_HOME": str(torch_home), "XDG_CACHE_HOME": str(xdg_home)}) == (
        torch_home / "hub"
    )
    assert rf.resolve_torch_hub_dir({"TORCH_HOME": "", "XDG_CACHE_HOME": str(xdg_home)}) == (
        xdg_home / "torch" / "hub"
    )
    assert rf.resolve_torch_hub_dir({}) == (Path.home() / ".cache" / "torch" / "hub")


def test_dinov3_cache_cold_stage_and_warm_reuse_preserves_drive_and_siblings(
    tmp_path: Path,
    flowhmr_extract_module,
) -> None:
    """Issue #81: cold start extracts verified DINOv3 tree; warm start reuses it with zero Drive writes."""
    import hashlib
    from unittest import mock

    rf = flowhmr_extract_module
    drive_root = tmp_path / "drive"
    archive_path = _write_synthetic_dinov3_zip(
        drive_root / rf.DINOV3_ARCHIVE_REL_PATH,
        root_name="facebookresearch-dinov3-deadbeef",
    )
    archive_bytes = archive_path.read_bytes()
    archive_sha = hashlib.sha256(archive_bytes).hexdigest()
    os.chmod(archive_path, 0o444)

    torch_home = tmp_path / "torch_home"
    sibling_file = torch_home / "hub" / "unrelated_repo_main" / "sentinel.txt"
    sibling_file.parent.mkdir(parents=True)
    sibling_file.write_text("keep-me", encoding="utf-8")

    try:
        cold = rf.stage_dinov3_torch_hub_cache(
            drive_root=drive_root,
            env={"TORCH_HOME": str(torch_home)},
        )
        assert cold["status"] == "staged_from_archive"
        assert cold["extracted_root_name"] == "facebookresearch-dinov3-deadbeef"
        assert cold["archive_sha256"] == archive_sha
        expected_dir = (torch_home / "hub" / rf.DINOV3_HUB_DIRNAME).resolve()
        assert cold["repo_dir"] == expected_dir
        assert (expected_dir / "hubconf.py").is_file()
        assert (expected_dir / "dinov3" / "hub" / "backbones.py").is_file()
        assert archive_path.read_bytes() == archive_bytes
        assert sibling_file.read_text(encoding="utf-8") == "keep-me"

        # Warm reuse must NOT touch Drive or re-validate/re-extract the archive.
        with mock.patch.object(rf, "validate_dinov3_archive", side_effect=AssertionError("should not re-read zip")):
            warm = rf.stage_dinov3_torch_hub_cache(
                drive_root=drive_root,
                env={"TORCH_HOME": str(torch_home)},
            )
        assert warm["status"] == "warm_hit"
        assert warm["repo_dir"] == expected_dir
        assert archive_path.read_bytes() == archive_bytes
        assert sibling_file.read_text(encoding="utf-8") == "keep-me"
    finally:
        os.chmod(archive_path, 0o644)


def test_dinov3_cache_corrupt_incomplete_missing_and_zipslip_rejection(
    tmp_path: Path,
    flowhmr_extract_module,
) -> None:
    """Issue #81: missing/corrupt/incomplete/unsafe inputs never false-hit and preserve unrelated Hub entries."""
    import zipfile

    rf = flowhmr_extract_module
    torch_home = tmp_path / "torch_home"
    hub_dir = torch_home / "hub"
    sibling = hub_dir / "other_hub_repo" / "keep.txt"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("intact", encoding="utf-8")

    # 1. Missing archive
    empty_drive = tmp_path / "empty_drive"
    res_missing = rf.stage_dinov3_torch_hub_cache(drive_root=empty_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_missing["status"] == "cache_absent"
    assert res_missing["repo_dir"] is None
    assert "cache_models_to_drive.py" in str(res_missing["error"])
    assert sibling.read_text(encoding="utf-8") == "intact"

    # 2. Corrupt non-ZIP archive
    corrupt_drive = tmp_path / "corrupt_drive"
    corrupt_zip = corrupt_drive / rf.DINOV3_ARCHIVE_REL_PATH
    corrupt_zip.parent.mkdir(parents=True)
    corrupt_zip.write_bytes(b"<html>not a zip archive</html>")
    res_corrupt = rf.stage_dinov3_torch_hub_cache(drive_root=corrupt_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_corrupt["status"] == "archive_invalid"
    assert res_corrupt["repo_dir"] is None
    assert not (hub_dir / rf.DINOV3_HUB_DIRNAME).exists()

    # 3. Incomplete ZIP (missing hubconf.py)
    no_hubconf_drive = tmp_path / "no_hubconf_drive"
    _write_synthetic_dinov3_zip(
        no_hubconf_drive / rf.DINOV3_ARCHIVE_REL_PATH,
        include_hubconf=False,
        include_dinov3_pkg=True,
    )
    res_no_hub = rf.stage_dinov3_torch_hub_cache(drive_root=no_hubconf_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_no_hub["status"] == "archive_invalid"
    assert res_no_hub["repo_dir"] is None
    assert "hubconf.py" in str(res_no_hub["error"])

    # 4. Zipslip traversal and symlink rejection
    slip_drive = tmp_path / "slip_drive"
    _write_synthetic_dinov3_zip(
        slip_drive / rf.DINOV3_ARCHIVE_REL_PATH,
        extra_entries={"../escaped.py": "pwned = True\n"},
    )
    res_slip = rf.stage_dinov3_torch_hub_cache(drive_root=slip_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_slip["status"] == "archive_invalid"
    assert res_slip["repo_dir"] is None
    assert not (torch_home / "escaped.py").exists()

    symlink_drive = tmp_path / "symlink_drive"
    symlink_zip = symlink_drive / rf.DINOV3_ARCHIVE_REL_PATH
    symlink_zip.parent.mkdir(parents=True)
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        zf.writestr("facebookresearch-dinov3-abc/hubconf.py", "pass\n")
        zf.writestr("facebookresearch-dinov3-abc/dinov3/__init__.py", "")
        zinfo = zipfile.ZipInfo("facebookresearch-dinov3-abc/link")
        zinfo.external_attr = (0o120777 << 16)
        zf.writestr(zinfo, "/etc/passwd")
    res_sym = rf.stage_dinov3_torch_hub_cache(drive_root=symlink_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_sym["status"] == "archive_invalid"
    assert res_sym["repo_dir"] is None

    # 5. Incomplete pre-existing target dir + missing archive -> corrupt target removed, sibling untouched
    bad_target = hub_dir / rf.DINOV3_HUB_DIRNAME
    bad_target.mkdir(parents=True)
    (bad_target / "partial.tmp").write_text("broken", encoding="utf-8")
    res_clean = rf.stage_dinov3_torch_hub_cache(drive_root=empty_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_clean["status"] == "cache_absent"
    assert res_clean["repo_dir"] is None
    assert not bad_target.exists()
    assert sibling.read_text(encoding="utf-8") == "intact"

    # 6. Incomplete pre-existing target dir + valid archive -> repaired atomically, sibling untouched
    bad_target.mkdir(parents=True)
    (bad_target / "stale.tmp").write_text("broken", encoding="utf-8")
    good_drive = tmp_path / "good_drive"
    _write_synthetic_dinov3_zip(good_drive / rf.DINOV3_ARCHIVE_REL_PATH)
    res_repair = rf.stage_dinov3_torch_hub_cache(drive_root=good_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_repair["status"] == "staged_from_archive"
    assert res_repair["repo_dir"] == bad_target.resolve()
    assert (bad_target / "hubconf.py").is_file()
    assert not (bad_target / "stale.tmp").exists()
    assert sibling.read_text(encoding="utf-8") == "intact"

    # 7. P2-1: Incomplete warm directory missing a module imported by hubconf.py must NOT false-hit;
    #    valid Drive archive must repair it so the entry point is importable again.
    backbones_py = bad_target / "dinov3" / "hub" / "backbones.py"
    assert backbones_py.is_file()
    backbones_py.unlink()
    res_warm_repair = rf.stage_dinov3_torch_hub_cache(drive_root=good_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_warm_repair["status"] == "staged_from_archive"
    assert res_warm_repair["repo_dir"] == bad_target.resolve()
    assert backbones_py.is_file()
    assert sibling.read_text(encoding="utf-8") == "intact"

    # 8. P2-1: Incomplete ZIP missing a module imported by hubconf.py (while still containing dinov3/__init__.py)
    #    must fail validation for both consumer staging and Drive prefetch.
    missing_mod_drive = tmp_path / "missing_mod_drive"
    missing_mod_zip = _write_synthetic_dinov3_zip(
        missing_mod_drive / rf.DINOV3_ARCHIVE_REL_PATH,
        include_hub_backbones=False,
    )
    with pytest.raises(ValueError, match=r"dinov3\.hub\.backbones"):
        rf.validate_dinov3_archive(missing_mod_zip)
    shutil.rmtree(bad_target)
    res_missing_mod = rf.stage_dinov3_torch_hub_cache(
        drive_root=missing_mod_drive,
        env={"TORCH_HOME": str(torch_home)},
    )
    assert res_missing_mod["status"] == "archive_invalid"
    assert res_missing_mod["repo_dir"] is None
    assert "dinov3.hub.backbones" in str(res_missing_mod["error"])
    assert not bad_target.exists()

    # 8b. P2-1-R: Truncated/empty hubconf.py (0 bytes) and non-dinov3 stub hubconf.py must NOT pass
    #     vacuously — warm cache must rebuild from valid Drive ZIP, and damaged CRC-valid ZIP must fail.
    res_restage = rf.stage_dinov3_torch_hub_cache(drive_root=good_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_restage["status"] == "staged_from_archive"
    (bad_target / "hubconf.py").write_text("", encoding="utf-8")
    res_empty_warm = rf.stage_dinov3_torch_hub_cache(drive_root=good_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_empty_warm["status"] == "staged_from_archive"
    assert res_empty_warm["repo_dir"] == bad_target.resolve()
    assert (bad_target / "hubconf.py").read_text(encoding="utf-8").strip() != ""

    (bad_target / "hubconf.py").write_text("dependencies = ['torch']\n", encoding="utf-8")
    res_stub_warm = rf.stage_dinov3_torch_hub_cache(drive_root=good_drive, env={"TORCH_HOME": str(torch_home)})
    assert res_stub_warm["status"] == "staged_from_archive"
    assert res_stub_warm["repo_dir"] == bad_target.resolve()

    shutil.rmtree(bad_target)
    empty_hubconf_drive = tmp_path / "empty_hubconf_drive"
    empty_hubconf_zip = _write_synthetic_dinov3_zip(
        empty_hubconf_drive / rf.DINOV3_ARCHIVE_REL_PATH,
        include_hubconf=False,
        extra_entries={"facebookresearch-dinov3-abc1234/hubconf.py": ""},
    )
    with zipfile.ZipFile(empty_hubconf_zip, "r") as zf:
        assert zf.testzip() is None
    res_empty_zip = rf.stage_dinov3_torch_hub_cache(
        drive_root=empty_hubconf_drive,
        env={"TORCH_HOME": str(torch_home)},
    )
    assert res_empty_zip["status"] == "archive_invalid"
    assert res_empty_zip["repo_dir"] is None
    assert "hubconf.py" in str(res_empty_zip["error"])
    assert not bad_target.exists()

    # 9. P2-2: Corrupt DEFLATE stream inside a readable ZIP raises zlib.error in testzip();
    #    staging must catch it, return archive_invalid with remediation, and preserve online fallback.
    import zlib

    deflate_drive = tmp_path / "deflate_drive"
    deflate_zip = _write_synthetic_dinov3_zip(
        deflate_drive / rf.DINOV3_ARCHIVE_REL_PATH,
        extra_entries={
            "facebookresearch-dinov3-abc1234/dinov3/hub/padding.py": (
                "DATA = " + repr("dinov3_deflate_block_payload_" * 64) + "\n"
            ),
        },
    )
    with zipfile.ZipFile(deflate_zip, "r") as zf:
        target_info = zf.getinfo("facebookresearch-dinov3-abc1234/dinov3/hub/padding.py")
        data_offset = target_info.header_offset + 30 + len(target_info.filename.encode("utf-8")) + len(target_info.extra)
    raw = bytearray(deflate_zip.read_bytes())
    corrupted = False
    for delta in range(target_info.compress_size):
        cand = bytearray(raw)
        cand[data_offset + delta] ^= 0xFF
        deflate_zip.write_bytes(bytes(cand))
        try:
            with zipfile.ZipFile(deflate_zip, "r") as zf:
                zf.testzip()
        except zlib.error:
            corrupted = True
            break
    assert corrupted, "Failed to construct a synthetic ZIP triggering zlib.error in testzip()"

    res_deflate = rf.stage_dinov3_torch_hub_cache(
        drive_root=deflate_drive,
        env={"TORCH_HOME": str(torch_home)},
    )
    assert res_deflate["status"] == "archive_invalid"
    assert res_deflate["repo_dir"] is None
    assert "cache_models_to_drive.py" in str(res_deflate["error"])
    assert not bad_target.exists()
    assert sibling.read_text(encoding="utf-8") == "intact"


def test_dinov3_local_hub_sitecustomize_zero_network_and_scoping(
    tmp_path: Path,
    flowhmr_extract_module,
) -> None:
    """Issue #81: generated sitecustomize redirects only verified DINOv3 default/main loads to source='local'."""
    rf = flowhmr_extract_module

    drive_root = tmp_path / "drive"
    _write_synthetic_dinov3_zip(drive_root / rf.DINOV3_ARCHIVE_REL_PATH)
    torch_home = tmp_path / "torch_home"
    staged = rf.stage_dinov3_torch_hub_cache(drive_root=drive_root, env={"TORCH_HOME": str(torch_home)})
    verified_dir = staged["repo_dir"]
    assert isinstance(verified_dir, Path)

    # Simulate an incomplete warm cache (missing module imported by hubconf.py) and verify repair loads cleanly.
    (verified_dir / "dinov3" / "hub" / "backbones.py").unlink()
    repaired = rf.stage_dinov3_torch_hub_cache(drive_root=drive_root, env={"TORCH_HOME": str(torch_home)})
    assert repaired["status"] == "staged_from_archive"
    assert repaired["repo_dir"] == verified_dir

    # Stub torch.hub that blocks any non-local call (simulating GitHub disabled) and counts calls.
    stub_pkg_dir = tmp_path / "stub_pkgs"
    (stub_pkg_dir / "torch").mkdir(parents=True)
    (stub_pkg_dir / "torch" / "__init__.py").write_text("from . import hub\n", encoding="utf-8")
    (stub_pkg_dir / "torch" / "hub.py").write_text(
        (
            "import importlib.util, os, sys\n"
            "GITHUB_CALLS = []\n"
            "LOCAL_CALLS = []\n"
            "def load(repo_or_dir, model, *args, source='github', force_reload=False, **kwargs):\n"
            "    if str(source).lower() != 'local':\n"
            "        GITHUB_CALLS.append((repo_or_dir, model, source, force_reload))\n"
            "        raise RuntimeError(f'GITHUB_NETWORK_BLOCKED:{repo_or_dir}:{source}:{force_reload}')\n"
            "    LOCAL_CALLS.append((repo_or_dir, model, source))\n"
            "    sys.path.insert(0, repo_or_dir)\n"
            "    try:\n"
            "        spec = importlib.util.spec_from_file_location('_dinov3_hubconf', os.path.join(repo_or_dir, 'hubconf.py'))\n"
            "        mod = importlib.util.module_from_spec(spec)\n"
            "        spec.loader.exec_module(mod)\n"
            "        return getattr(mod, model)(*args, **kwargs)\n"
            "    finally:\n"
            "        if sys.path and sys.path[0] == repo_or_dir:\n"
            "            sys.path.pop(0)\n"
        ),
        encoding="utf-8",
    )

    # Downstream sitecustomize.py that must remain chained.
    downstream_dir = tmp_path / "downstream_site"
    downstream_dir.mkdir(parents=True)
    (downstream_dir / "sitecustomize.py").write_text(
        "import os\nos.environ['BYOMOCAP_CHAINED_SITECUSTOMIZE'] = 'ok'\n",
        encoding="utf-8",
    )

    bootstrap_dir = tmp_path / "bootstrap"
    rf.write_dinov3_sitecustomize(bootstrap_dir, verified_dir)

    sub_env = os.environ.copy()
    sub_env[rf.DINOV3_LOCAL_DIR_ENV] = str(verified_dir)
    sub_env["PYTHONPATH"] = os.pathsep.join([str(bootstrap_dir), str(stub_pkg_dir), str(downstream_dir)])

    probe_code = """
import json, os, torch.hub

assert os.environ.get('BYOMOCAP_CHAINED_SITECUSTOMIZE') == 'ok'

r1 = torch.hub.load('facebookresearch/dinov3', 'dinov3_vitl16', source='github', pretrained=False)
r2 = torch.hub.load('facebookresearch/dinov3:main', 'dinov3_vitl16', pretrained=False)
r3 = torch.hub.load(repo_or_dir='facebookresearch/dinov3', model='dinov3_vitl16', source='github', pretrained=False)
assert len(torch.hub.GITHUB_CALLS) == 0, f'Unexpected GitHub calls: {torch.hub.GITHUB_CALLS}'
assert len(torch.hub.LOCAL_CALLS) == 3

blocked = []
for label, fn in [
    ('other_ref', lambda: torch.hub.load('facebookresearch/dinov3:v2', 'dinov3_vitl16', source='github')),
    ('force_reload', lambda: torch.hub.load('facebookresearch/dinov3', 'dinov3_vitl16', source='github', force_reload=True)),
    ('other_repo', lambda: torch.hub.load('pytorch/vision', 'resnet18', source='github')),
]:
    try:
        fn()
    except RuntimeError as exc:
        assert 'GITHUB_NETWORK_BLOCKED' in str(exc)
        blocked.append(label)
    else:
        raise AssertionError(f'{label} should not have been hijacked')

print(json.dumps({
    'r1': r1['entrypoint'],
    'r2': r2['entrypoint'],
    'r3': r3['entrypoint'],
    'local_calls': len(torch.hub.LOCAL_CALLS),
    'blocked': blocked,
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip())
    assert payload == {
        "r1": "dinov3_vitl16",
        "r2": "dinov3_vitl16",
        "r3": "dinov3_vitl16",
        "local_calls": 3,
        "blocked": ["other_ref", "force_reload", "other_repo"],
    }


def test_export_flowhmr_variants_wires_dinov3_local_bootstrap_env(
    tmp_path: Path,
    flowhmr_extract_module,
) -> None:
    """Issue #81: export_flowhmr_variants injects private sitecustomize PYTHONPATH only when dinov3_local_dir is set."""
    import hashlib
    from unittest import mock

    rf = flowhmr_extract_module
    drive_root = tmp_path / "drive"
    _write_synthetic_dinov3_zip(drive_root / rf.DINOV3_ARCHIVE_REL_PATH)
    staged = rf.stage_dinov3_torch_hub_cache(
        drive_root=drive_root,
        env={"TORCH_HOME": str(tmp_path / "torch_home")},
    )
    verified_dir = staged["repo_dir"]
    assert isinstance(verified_dir, Path)

    repo = tmp_path / "FlowHMR"
    repo.mkdir(parents=True)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"synthetic-video-payload")
    smplh_npz = tmp_path / "smplh.npz"
    np.savez(
        smplh_npz,
        v_template=np.zeros((10, 3), dtype=np.float32),
        shapedirs=np.zeros((10, 3, 10), dtype=np.float32),
        J_regressor=np.zeros((52, 10), dtype=np.float32),
        kintree_table=np.vstack([np.arange(-1, 51, dtype=np.int64), np.arange(52, dtype=np.int64)]),
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)

    captured_envs: list[dict[str, str]] = []
    captured_hook_present: list[bool] = []

    def _fake_run(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None, check: bool = True) -> None:
        assert env is not None
        captured_envs.append(dict(env))
        pp_entries = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        captured_hook_present.append(bool(pp_entries and (Path(pp_entries[0]) / "sitecustomize.py").is_file()))
        video_p = Path(cmd[2]).resolve()
        sha = hashlib.sha256(video_p.read_bytes()).hexdigest()
        out_folder = repo / "output" / f"{video_p.stem}-{sha[:12]}"
        out_folder.mkdir(parents=True, exist_ok=True)
        (out_folder / ".source.sha256").write_text(sha, encoding="utf-8")
        np.savez(
            out_folder / "flowhmr_base.npz",
            poses=np.zeros((4, 52, 3), dtype=np.float32),
            trans=np.zeros((4, 3), dtype=np.float32),
            betas=np.zeros((10,), dtype=np.float32),
            mocap_framerate=np.asarray(30.0, dtype=np.float32),
        )

    base_env = {"PYTHONPATH": "/existing/path"}
    with mock.patch.object(rf, "run", side_effect=_fake_run):
        rf.export_flowhmr_variants(
            repo=repo,
            video=video,
            tag="with_cache",
            selected_variants=("base",),
            smplh_dst=smplh_npz,
            out_dir=out_dir,
            out_tar=tmp_path / "with_cache.tar",
            vram_mb=24000,
            chunk_sz="32",
            env=base_env,
            dinov3_local_dir=verified_dir,
        )
        rf.export_flowhmr_variants(
            repo=repo,
            video=video,
            tag="no_cache",
            selected_variants=("base",),
            smplh_dst=smplh_npz,
            out_dir=out_dir,
            out_tar=tmp_path / "no_cache.tar",
            vram_mb=24000,
            chunk_sz="32",
            env=base_env,
            dinov3_local_dir=None,
        )

    assert captured_hook_present == [True, False]
    assert captured_envs[0][rf.DINOV3_LOCAL_DIR_ENV] == str(verified_dir)
    assert captured_envs[0]["PYTHONPATH"].endswith(f"{os.pathsep}/existing/path")
    assert rf.DINOV3_LOCAL_DIR_ENV not in captured_envs[1]
    assert captured_envs[1]["PYTHONPATH"] == "/existing/path"
    assert base_env == {"PYTHONPATH": "/existing/path"}


def test_colab_rclone_retired_fail_closed_and_zero_invocations(
    tmp_path: Path,
    flowhmr_extract_module,
) -> None:
    """Issue #88: retired rclone options fail closed and production scripts/configs contain zero rclone invocations."""
    # 1. GemSomaOptions rejects legacy rclone keys fail-closed
    for bad_key in ("remote", "rclone_conf"):
        with pytest.raises(ValueError, match=bad_key):
            cs.GemSomaOptions.from_dict({bad_key: "legacy"})

    # 2. All Colab script CLIs reject removed rclone flags via argparse (exit 2)
    def _load_colab(name: str):
        spec = importlib.util.spec_from_file_location(f"test_issue88_{name}", REPO_ROOT / "scripts/colab" / f"{name}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    for flag, val in (("--rclone-conf", "/tmp/c"), ("--remote", "gdrive:byomocap")):
        with pytest.raises(SystemExit) as exc_f:
            flowhmr_extract_module.build_arg_parser().parse_args(["--video", "clip.mp4", flag, val])
        assert exc_f.value.code == 2

    gem_mod = _load_colab("run_gem_soma_extract")
    for flag, val in (("--rclone-conf", "/tmp/c"), ("--remote", "gdrive:byomocap")):
        with pytest.raises(SystemExit) as exc_g:
            gem_mod.build_arg_parser().parse_args(["--video", "clip.mp4", flag, val])
        assert exc_g.value.code == 2

    cache_mod = _load_colab("cache_models_to_drive")
    for flag, val in (("--rclone-conf", "/tmp/c"), ("--remote", "gdrive:byomocap")):
        with pytest.raises(SystemExit) as exc_c:
            cache_mod.build_arg_parser().parse_args([flag, val])
        assert exc_c.value.code == 2

    # Missing or non-directory --drive-root fails fast BEFORE creating --stage-dir or installing deps
    def _fail_if_deps_reached() -> None:
        raise AssertionError("ensure_huggingface_hub must not run before --drive-root is validated")

    orig_ensure_hf = cache_mod.ensure_huggingface_hub
    cache_mod.ensure_huggingface_hub = _fail_if_deps_reached
    try:
        # 2a. Separate --stage-dir with absent --drive-root
        unmounted_root = tmp_path / "unmounted_drive"
        separate_stage = tmp_path / "separate_stage"
        with pytest.raises(FileNotFoundError, match=r"colab drivemount"):
            cache_mod.main([
                "--backend", "gem_soma",
                "--drive-root", str(unmounted_root),
                "--stage-dir", str(separate_stage),
            ])
        assert not unmounted_root.exists()
        assert not separate_stage.exists()

        # 2b. Nested --stage-dir inside absent --drive-root (P1-2: staging must not create --drive-root)
        mydrive = tmp_path / "MyDrive"
        mydrive.mkdir()
        nested_root = mydrive / "byomocap"
        nested_stage = nested_root / "stage"
        with pytest.raises(FileNotFoundError, match=r"colab drivemount"):
            cache_mod.main([
                "--backend", "gem_soma",
                "--drive-root", str(nested_root),
                "--stage-dir", str(nested_stage),
            ])
        assert not nested_root.exists()
        assert not nested_stage.exists()

        # 2c. Regular file path passed as --drive-root must also fail fast
        file_as_root = tmp_path / "not_a_dir"
        file_as_root.write_text("file", encoding="utf-8")
        file_stage = tmp_path / "file_stage"
        with pytest.raises(FileNotFoundError, match=r"colab drivemount"):
            cache_mod.main([
                "--backend", "gem_soma",
                "--drive-root", str(file_as_root),
                "--stage-dir", str(file_stage),
            ])
        assert not file_stage.exists()
    finally:
        cache_mod.ensure_huggingface_hub = orig_ensure_hf

    for flag in ("--rclone-conf", "--remote-root", "--blender-remote"):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts/colab/run_comfyui_e2e_verify.py"), flag, "legacy"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, f"Expected exit 2 for {flag}, got {proc.returncode}: {proc.stderr}"

    # 3. Static repo guard: zero rclone references in production code, pipeline config, or ComfyUI workflow JSONs
    checked_files: list[Path] = [
        *sorted((REPO_ROOT / "scripts").rglob("*.py")),
        *sorted((REPO_ROOT / "comfyui_nodes").rglob("*.py")),
        REPO_ROOT / "configs" / "pipeline.example.yaml",
        *sorted((REPO_ROOT / "workflows" / "comfyui").glob("*.json")),
    ]
    offenders = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in checked_files
        if "__pycache__" not in p.parts and "rclone" in p.read_text(encoding="utf-8").lower()
    ]
    assert offenders == [], f"Unexpected rclone references remain in production files: {offenders}"

    # 4. Protective .gitignore rule stays intact
    assert "*rclone*.conf" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")


