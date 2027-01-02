"""End-to-end headless Blender 5.2+ dual-source integration smoke tests.

Guarded by `BYOMOCAP_RUN_BLENDER_TESTS=1` so fast pure-Python unit tests stay under
a few seconds, while CI's `blender-integration` job (and local developers with
Blender 5.2 LTS installed) verify real `bpy` execution across BOTH motion sources:
  1. `generate_test_rig.py` -> MIT procedural rig `.blend`
  2. Source A: `retarget_motion.py` on bundled `showcase/data/thrust_flowhmr_wilor_fullbody.npz`
     + `validate_motion.py --no-render --no-strict` + binary glTF 2.0 contract check
  3. Source B: synthetic animated Mixamo-style FBX -> `retarget_fbx.py` (`fk`, `weapon-carry`,
     `weapon-2hand` with `timing_knots` and `--run-quality-gate`) + binary glTF 2.0 contract check
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from comfyui_nodes.common import resolve_blender_exe  # noqa: E402

SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
COMBAT_QUALITY_GATES_PACK = REPO_ROOT / "configs" / "examples" / "action_presets" / "combat_quality_gates.example.json"
POLEARM_PLUGIN = REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"
RUN_BLENDER = os.environ.get("BYOMOCAP_RUN_BLENDER_TESTS", "").strip().lower() in {"1", "true", "yes"}

pytestmark = pytest.mark.skipif(
    not RUN_BLENDER,
    reason="Set BYOMOCAP_RUN_BLENDER_TESTS=1 to run headless Blender 5.2+ integration tests.",
)


def _resolve_blender() -> str:
    resolved = resolve_blender_exe("")
    if Path(resolved).is_file():
        return resolved
    found = shutil.which(resolved)
    if found:
        return found
    env_bin = os.environ.get("BLENDER_BIN", "").strip()
    if env_bin:
        pytest.fail(f"BLENDER_BIN={env_bin!r} does not exist.")
    pytest.fail("Blender 5.2+ not found. Set BLENDER_BIN or add blender to PATH.")


def _run_blender(blender_bin: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = [blender_bin, "-b", "--factory-startup", "--python-exit-code", "1", *args]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        tail_out = (proc.stdout or "")[-2500:]
        tail_err = (proc.stderr or "")[-2500:]
        pytest.fail(
            f"Blender command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{tail_out}\n--- STDERR ---\n{tail_err}"
        )
    return proc


def _parse_glb_json(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    assert len(raw) >= 20, f"GLB too short: {glb_path}"
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF", f"Invalid GLB magic {magic!r}"
    assert version == 2, f"Expected glTF 2.0, got {version}"
    assert total_len == len(raw), f"GLB length mismatch: header={total_len}, file={len(raw)}"
    chunk_len, chunk_type = struct.unpack_from("<I4s", raw, 12)
    assert chunk_type == b"JSON", f"First chunk must be JSON, got {chunk_type!r}"
    return json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))


def _read_glb_anim_time_span(glb_path: Path, anim_name: str) -> tuple[int, float]:
    """Return `(keyframe_count, last_time - first_time)` from the binary float32 time accessor in a GLB."""
    raw = glb_path.read_bytes()
    json_len, _ = struct.unpack_from("<I4s", raw, 12)
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<I4s", raw, bin_off)
    assert bin_type == b"BIN\x00", f"Expected BIN chunk, got {bin_type!r}"
    bin_blob = raw[bin_off + 8 : bin_off + 8 + bin_len]

    anim = next(a for a in gltf["animations"] if a.get("name") == anim_name)
    best_count = 0
    best_span = 0.0
    for smp in anim["samplers"]:
        acc = gltf["accessors"][smp["input"]]
        cnt = int(acc["count"])
        if cnt < best_count:
            continue
        bv = gltf["bufferViews"][acc["bufferView"]]
        offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        times = struct.unpack_from(f"<{cnt}f", bin_blob, offset)
        best_count = cnt
        best_span = float(times[-1] - times[0])
    return best_count, best_span


def _assert_anims_only_glb(glb_path: Path, expected_anims: set[str]) -> None:
    assert glb_path.is_file(), f"Missing exported GLB: {glb_path}"
    gltf = _parse_glb_json(glb_path)
    assert len(gltf.get("meshes", [])) == 0, f"Animation-only GLB must contain 0 meshes, got {len(gltf.get('meshes', []))}"
    nodes = gltf.get("nodes", [])
    accessors = gltf.get("accessors", [])
    skins = gltf.get("skins", [])
    animations = gltf.get("animations", [])

    anim_by_name = {a.get("name", ""): a for a in animations}
    missing = expected_anims - set(anim_by_name.keys())
    assert not missing, f"Missing exported animation(s) {sorted(missing)}; got {sorted(anim_by_name.keys())}"

    animated_node_indices: set[int] = set()
    for name in sorted(expected_anims):
        anim = anim_by_name[name]
        channels = anim.get("channels", [])
        samplers = anim.get("samplers", [])
        assert channels and samplers, f"Exported animation {name!r} has empty channels/samplers"
        max_keyframes = 0
        for smp in samplers:
            inp_idx = smp.get("input")
            assert isinstance(inp_idx, int) and 0 <= inp_idx < len(accessors), f"Invalid sampler input in {name!r}"
            max_keyframes = max(max_keyframes, int(accessors[inp_idx].get("count", 0)))
        assert max_keyframes >= 2, f"Exported animation {name!r} has <2 keyframes (max={max_keyframes})"
        for ch in channels:
            tgt_node = (ch.get("target") or {}).get("node")
            if isinstance(tgt_node, int):
                animated_node_indices.add(tgt_node)

    joint_names: list[str] = []
    if skins:
        for j_idx in skins[0].get("joints", []):
            joint_names.append(nodes[j_idx].get("name", ""))
    else:
        # Animation-only GLBs have no skins; verify every targeted node in animations is a DEF-* bone.
        joint_names = [nodes[idx].get("name", "") for idx in sorted(animated_node_indices)]
    assert joint_names, "No skeleton joint nodes found in exported animation GLB"
    non_def = [jn for jn in joint_names if not jn.startswith("DEF-")]
    assert not non_def, f"Non-DEF bones leaked into animation GLB: {non_def}"


def _assert_scorecard_valid(sc: dict, *, expected_action: str, expected_frames: int | None = None) -> None:
    assert sc.get("action") == expected_action, sc
    assert isinstance(sc.get("overall_pass"), bool), sc
    frames = sc.get("frames")
    assert isinstance(frames, list) and len(frames) == 2 and frames[1] >= frames[0], sc
    if expected_frames is not None:
        assert frames[1] - frames[0] + 1 == expected_frames, sc
    for section in ("gameplay_contract", "biomechanics", "weapon_lock"):
        assert isinstance(sc.get(section), dict) and isinstance(sc[section].get("pass"), bool), (section, sc)
    min_sole = sc["biomechanics"].get("min_sole_cm")
    assert min_sole is None or math.isfinite(float(min_sole)), sc
    for ge_key in ("max_ge_R_cm", "max_ge_L_cm"):
        val = sc["weapon_lock"].get(ge_key)
        assert val is None or math.isfinite(float(val)), sc


_SYNTH_MIXAMO_FBX_SCRIPT = """
import math, sys
from pathlib import Path
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
out_fbx = argv[0]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start = 1
scene.frame_end = 20

arm_data = bpy.data.armatures.new("MixamoSynth")
arm = bpy.data.objects.new("MixamoSynth", arm_data)
bpy.context.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
eb = arm_data.edit_bones

# Canonical Mixamo skeleton (facing +Y, Z-up, 22 body bones matching configs/source_profiles/mixamo_humanoid.json)
specs = [
    ("Hips",         (0.00, 0.00, 0.95), (0.00, 0.00, 1.07), None),
    ("Spine",        (0.00, 0.00, 1.07), (0.00, 0.00, 1.21), "Hips"),
    ("Spine1",       (0.00, 0.00, 1.21), (0.00, 0.00, 1.37), "Spine"),
    ("Spine2",       (0.00, 0.00, 1.37), (0.00, 0.00, 1.49), "Spine1"),
    ("Neck",         (0.00, 0.00, 1.49), (0.00, 0.00, 1.58), "Spine2"),
    ("Head",         (0.00, 0.00, 1.58), (0.00, 0.00, 1.78), "Neck"),
    ("LeftUpLeg",    (-0.10, 0.00, 0.93), (-0.10, 0.00, 0.51), "Hips"),
    ("LeftLeg",      (-0.10, 0.00, 0.51), (-0.10, -0.01, 0.08), "LeftUpLeg"),
    ("LeftFoot",     (-0.10, -0.01, 0.08), (-0.10, 0.14, 0.02), "LeftLeg"),
    ("LeftToeBase",  (-0.10, 0.14, 0.02), (-0.10, 0.22, 0.02), "LeftFoot"),
    ("RightUpLeg",   (0.10, 0.00, 0.93), (0.10, 0.00, 0.51), "Hips"),
    ("RightLeg",     (0.10, 0.00, 0.51), (0.10, -0.01, 0.08), "RightUpLeg"),
    ("RightFoot",    (0.10, -0.01, 0.08), (0.10, 0.14, 0.02), "RightLeg"),
    ("RightToeBase", (0.10, 0.14, 0.02), (0.10, 0.22, 0.02), "RightFoot"),
    ("LeftShoulder", (-0.03, 0.00, 1.45), (-0.18, 0.00, 1.45), "Spine2"),
    ("LeftArm",      (-0.18, 0.00, 1.45), (-0.46, 0.00, 1.45), "LeftShoulder"),
    ("LeftForeArm",  (-0.46, 0.00, 1.45), (-0.72, 0.00, 1.45), "LeftArm"),
    ("LeftHand",     (-0.72, 0.00, 1.45), (-0.81, 0.00, 1.45), "LeftForeArm"),
    ("RightShoulder",(0.03, 0.00, 1.45), (0.18, 0.00, 1.45), "Spine2"),
    ("RightArm",     (0.18, 0.00, 1.45), (0.46, 0.00, 1.45), "RightShoulder"),
    ("RightForeArm", (0.46, 0.00, 1.45), (0.72, 0.00, 1.45), "RightArm"),
    ("RightHand",    (0.72, 0.00, 1.45), (0.81, 0.00, 1.45), "RightForeArm"),
]
# 30 T-pose Mixamo finger bones (facing +Y, -X Left / +X Right, dorsal +Z up) for finger_mode="retarget" E2E (#63)
for side_lbl, sx_m in (("Left", -1.0), ("Right", 1.0)):
    for f_lbl, fy_m, fz_m, f_lens in (
        ("Thumb",  0.035, -0.012, (0.030, 0.028, 0.024)),
        ("Index",  0.028,  0.000, (0.036, 0.026, 0.020)),
        ("Middle", 0.008,  0.003, (0.040, 0.028, 0.021)),
        ("Ring",  -0.012,  0.000, (0.037, 0.026, 0.020)),
        ("Pinky", -0.030, -0.004, (0.030, 0.021, 0.017)),
    ):
        cx = 0.75 if f_lbl == "Thumb" else 0.805
        par_f = f"{side_lbl}Hand"
        for seg_i, slen in enumerate(f_lens, 1):
            nx = cx + slen
            f_nm = f"{side_lbl}Hand{f_lbl}{seg_i}"
            specs.append((f_nm, (sx_m * cx, fy_m, 1.45 + fz_m), (sx_m * nx, fy_m, 1.45 + fz_m), par_f))
            par_f = f_nm
            cx = nx

bones = {}
for name, h, t, par in specs:
    b = eb.new(f"mixamorig:{name}")
    b.head = Vector(h)
    b.tail = Vector(t)
    b.use_connect = False
    if par:
        b.parent = bones[par]
    bones[name] = b

bpy.ops.object.mode_set(mode="POSE")
for pb in arm.pose.bones:
    pb.rotation_mode = "XYZ"

for fr in range(1, 21):
    u = (fr - 1) / 19.0
    ang = math.sin(2.0 * math.pi * u)
    pb_hips = arm.pose.bones["mixamorig:Hips"]
    pb_hips.location = (0.0, 0.30 * u, 0.02 * abs(ang))
    pb_hips.keyframe_insert(data_path="location", frame=fr)
    pb_spine = arm.pose.bones["mixamorig:Spine1"]
    pb_spine.rotation_euler = (0.0, 0.0, 0.25 * ang)
    pb_spine.keyframe_insert(data_path="rotation_euler", frame=fr)
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        pb_arm = arm.pose.bones[f"mixamorig:{side}Arm"]
        pb_arm.rotation_euler = (0.35 * sgn * ang, 0.0, -0.55 * sgn)
        pb_arm.keyframe_insert(data_path="rotation_euler", frame=fr)
        pb_leg = arm.pose.bones[f"mixamorig:{side}UpLeg"]
        pb_leg.rotation_euler = (0.25 * sgn * ang, 0.0, 0.0)
        pb_leg.keyframe_insert(data_path="rotation_euler", frame=fr)
        # Keep frame 1 at 0 deg so FBX bind pose stays neutral T-pose; curl -45 deg palmar on frames 2..20 (#63)
        pb_idx1 = arm.pose.bones[f"mixamorig:{side}HandIndex1"]
        pb_idx1.rotation_euler = (0.0 if fr == 1 else math.radians(-45.0), 0.0, 0.0)
        pb_idx1.keyframe_insert(data_path="rotation_euler", frame=fr)

scene.frame_set(1)
bpy.context.view_layer.update()

bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
Path(out_fbx).parent.mkdir(parents=True, exist_ok=True)
bpy.ops.export_scene.fbx(
    filepath=out_fbx,
    use_selection=True,
    object_types={"ARMATURE"},
    add_leaf_bones=True,
    bake_anim=True,
    bake_anim_use_nla_strips=False,
    bake_anim_use_all_actions=False,
    bake_anim_simplify_factor=0.0,
)
print(f"SYNTH_MIXAMO_FBX={out_fbx}", flush=True)
"""


def test_headless_blender_dual_source_retarget_and_export(tmp_path: Path) -> None:
    blender_bin = _resolve_blender()
    rig_profile = REPO_ROOT / "configs" / "examples" / "rig_profiles" / "testrig54_staff.example.json"
    source_profile = REPO_ROOT / "configs" / "source_profiles" / "mixamo_humanoid.json"
    sample_npz = REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"
    assert sample_npz.is_file(), f"Missing bundled showcase sample NPZ: {sample_npz}"

    # 1. Generate MIT procedural test rig inside real Blender 5.2+ (explicit --rig-profile required)
    test_rig = tmp_path / "test_rig.blend"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--rig-profile",
            str(rig_profile),
            "--out",
            str(test_rig),
        ],
    )
    assert test_rig.is_file() and test_rig.stat().st_size > 0

    # 2. Source A: IK retarget on bundled showcase NPZ + animation-only GLB + Motion Quality Gate validation
    ik_cfg = tmp_path / "motion_ik_smoke.json"
    ik_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_ik_thrust",
                    "action": "ci_thrust",
                    "npz": str(sample_npz),
                    "f_start": 0,
                    "f_end": 20,
                    "target_frames": 12,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "front_hand": "R",
                    "quality_gate": "linear_thrust",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    motion_blend = tmp_path / "motion_out.blend"
    motion_glb = tmp_path / "anim_motion.glb"
    eval_ik = tmp_path / "eval_ik"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(ik_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(rig_profile),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--blend-out",
            str(motion_blend),
            "--anims-out",
            str(motion_glb),
            "--eval-dir",
            str(eval_ik),
            "--tag",
            "ci_ik",
        ],
    )
    assert motion_blend.is_file()
    _assert_anims_only_glb(motion_glb, {"ci_thrust"})
    assert (eval_ik / "ci_ik_ci_thrust_scorecard.json").is_file()

    eval_val = tmp_path / "eval_val"
    _run_blender(
        blender_bin,
        [
            str(motion_blend),
            "--python",
            str(SCRIPTS_LOCAL / "validate_motion.py"),
            "--",
            "--action",
            "ci_thrust",
            "--contract",
            f"{COMBAT_QUALITY_GATES_PACK}#linear_thrust",
            "--rig-profile",
            str(rig_profile),
            "--out-dir",
            str(eval_val),
            "--tag",
            "ci_val",
            "--no-render",
            "--no-strict",
        ],
    )
    val_sc = json.loads((eval_val / "ci_val_ci_thrust_scorecard.json").read_text(encoding="utf-8"))
    _assert_scorecard_valid(val_sc, expected_action="ci_thrust", expected_frames=12)

    # 3. Source B: Synthesize Mixamo-style FBX inside Blender and retarget across fk / weapon-carry / weapon-2hand
    synth_script = tmp_path / "make_synth_fbx.py"
    synth_script.write_text(_SYNTH_MIXAMO_FBX_SCRIPT, encoding="utf-8")
    synth_fbx = tmp_path / "synth_mixamo.fbx"
    _run_blender(blender_bin, ["--python", str(synth_script), "--", str(synth_fbx)])
    assert synth_fbx.is_file() and synth_fbx.stat().st_size > 0

    fbx_cfg = tmp_path / "fbx_smoke.json"
    fbx_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_fbx_fk",
                    "action": "ci_fbx_fk",
                    "fbx": str(synth_fbx),
                    "arm_mode": "fk",
                    "finger_mode": "retarget",
                    "root_motion": "root-xy",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 14,
                    "quality_gate": "unarmed",
                },
                {
                    "tag": "ci_fbx_carry",
                    "action": "ci_fbx_carry",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-carry",
                    "carry_hand": "R",
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "loop_seamless": True,
                    "fps_out": 60,
                    "target_frames": 14,
                    "posture_modifiers": ["weapon_floor_clamp"],
                    "quality_gate": "weapon_carry",
                },
                {
                    "tag": "ci_fbx_carry_guided",
                    "action": "ci_fbx_carry_guided",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-carry",
                    "carry_hand": "R",
                    "carry_rail_pos": 0.0,
                    "carry_yaw_deg": 0.0,
                    "carry_pitch_deg": 18.0,
                    "carry_min_lateral_m": 0.30,
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "loop_seamless": True,
                    "fps_out": 60,
                    "target_frames": 14,
                    "posture_modifiers": ["weapon_floor_clamp"],
                    "quality_gate": "weapon_carry",
                },
                {
                    "tag": "ci_fbx_carry_roll0",
                    "action": "ci_fbx_carry_roll0",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-carry",
                    "carry_hand": "R",
                    "carry_rail_pos": 0.0,
                    "carry_yaw_deg": 0.0,
                    "carry_pitch_deg": 18.0,
                    "carry_roll_deg": 0.0,
                    "carry_min_lateral_m": 0.30,
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 10,
                    "posture_modifiers": ["weapon_floor_clamp"],
                    "quality_gate": "weapon_carry",
                },
                {
                    "tag": "ci_fbx_carry_roll45",
                    "action": "ci_fbx_carry_roll45",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-carry",
                    "carry_hand": "R",
                    "carry_rail_pos": 0.0,
                    "carry_yaw_deg": 0.0,
                    "carry_pitch_deg": 18.0,
                    "carry_roll_deg": 45.0,
                    "carry_min_lateral_m": 0.30,
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 10,
                    "posture_modifiers": ["weapon_floor_clamp"],
                    "quality_gate": "weapon_carry",
                },
                {
                    "tag": "ci_fbx_carry_left",
                    "action": "ci_fbx_carry_left",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-carry",
                    "carry_hand": "L",
                    "carry_rail_pos": 0.0,
                    "carry_yaw_deg": 0.0,
                    "carry_pitch_deg": 18.0,
                    "carry_min_lateral_m": 0.30,
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 10,
                    "posture_modifiers": ["weapon_floor_clamp"],
                    "quality_gate": {"preset": "weapon_carry", "weapon_hands": "L"},
                },
                {
                    "tag": "ci_fbx_carry_flip",
                    "action": "ci_fbx_carry_flip",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-carry",
                    "carry_hand": "R",
                    "carry_rail_pos": 0.0,
                    "carry_yaw_deg": 0.0,
                    "carry_pitch_deg": 18.0,
                    "carry_flip_axis": True,
                    "carry_min_lateral_m": 0.30,
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 10,
                    "posture_modifiers": ["weapon_floor_clamp"],
                    "quality_gate": "weapon_carry",
                },
                {
                    "tag": "ci_fbx_2hand",
                    "action": "ci_fbx_2hand",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:torso_whip",
                    "front_hand": "R",
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 14,
                    "timing_knots": [[0.0, 0.0], [0.5, 0.7], [1.0, 1.0]],
                    "posture_modifiers": ["weapon_floor_clamp"],
                    "quality_gate": "horizontal_sweep",
                },
                {
                    "tag": "ci_fbx_2hand_mid",
                    "action": "ci_fbx_2hand_mid",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "anchor_mode": "wrist_midpoint",
                    "plane_z": 0.95,
                    "plane_z_blend": 0.45,
                    "front_hand": "R",
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 10,
                    "posture_modifiers": ["weapon_floor_clamp"],
                    "quality_gate": "linear_thrust",
                },
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    fbx_blend = tmp_path / "fbx_out.blend"
    fbx_glb = tmp_path / "anim_fbx.glb"
    eval_fbx = tmp_path / "eval_fbx"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_fbx.py"),
            "--",
            "--config",
            str(fbx_cfg),
            "--blend-in",
            str(test_rig),
            "--blend-out",
            str(fbx_blend),
            "--save",
            "--rig-profile",
            str(rig_profile),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--source-profile",
            str(source_profile),
            "--run-quality-gate",
            "--eval-dir",
            str(eval_fbx),
            "--tag",
            "ci_fbx",
            "--anims-out",
            str(fbx_glb),
        ],
    )
    expected_fbx_actions = {
        "ci_fbx_fk": 14,
        "ci_fbx_carry": 14,
        "ci_fbx_carry_guided": 14,
        "ci_fbx_carry_roll0": 10,
        "ci_fbx_carry_roll45": 10,
        "ci_fbx_carry_left": 10,
        "ci_fbx_carry_flip": 10,
        "ci_fbx_2hand": 14,
        "ci_fbx_2hand_mid": 10,
    }
    _assert_anims_only_glb(fbx_glb, set(expected_fbx_actions.keys()))
    for act, exp_f in expected_fbx_actions.items():
        fbx_k_cnt, fbx_k_span = _read_glb_anim_time_span(fbx_glb, act)
        assert fbx_k_cnt == exp_f, f"{act}: expected {exp_f} keys, got {fbx_k_cnt}"
        assert fbx_k_span == pytest.approx((exp_f - 1) / 60.0, abs=1e-4), (
            f"{act}: GLB time span {fbx_k_span} != {(exp_f - 1) / 60.0}"
        )
        rep_p = eval_fbx / f"ci_fbx_{act}_report.json"
        assert rep_p.is_file(), f"Missing FBX telemetry report: {rep_p}"
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        assert "quality_gate" in rep, rep
        _assert_scorecard_valid(rep["quality_gate"], expected_action=act, expected_frames=exp_f)
        if act == "ci_fbx_carry_guided":
            assert rep["quality_gate"]["gameplay_contract"]["sweep_az_span_deg"] < 3.0, rep["quality_gate"]
            assert abs(rep["quality_gate"]["gameplay_contract"]["mean_active_elev_deg"] - 18.0) < 1.5, rep["quality_gate"]
            assert rep["quality_gate"]["weapon_lock"]["pass"] is True, rep["quality_gate"]
        elif act == "ci_fbx_carry_left":
            assert rep["quality_gate"]["weapon_lock"]["pass"] is True, rep["quality_gate"]
            assert rep["metrics"]["max_wb_L_deg"] < 40.0, rep["metrics"]
        elif act == "ci_fbx_carry_flip":
            assert rep["quality_gate"]["weapon_lock"]["pass"] is True, rep["quality_gate"]
            assert rep["metrics"]["max_wb_R_deg"] < 45.0, rep["metrics"]

    # REV-1 regression guard: verify carry_roll_deg=0 -> 45 rotates BOTH DEF-weapon_root +X and DEF-hand.R palm ~45 deg
    roll_script = tmp_path / "check_roll.py"
    roll_script.write_text(
        f"""import math, sys, bpy
sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base
profile = base.load_rig_profile({str(rig_profile)!r})
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
gr = base.measure_curled_grip_data(arm, "R", grip_radius_m=profile.weapon_spec.grip_radius_m)
arm.animation_data.use_nla = False
res = {{}}
for an in ("ci_fbx_carry_roll0", "ci_fbx_carry_roll45"):
    arm.animation_data.action = bpy.data.actions[an]
    bpy.context.scene.frame_set(5)
    bpy.context.view_layer.update()
    wm = arm.matrix_world @ arm.pose.bones["DEF-weapon_root"].matrix
    hm = arm.matrix_world @ arm.pose.bones["DEF-hand.R"].matrix
    res[an] = (
        wm.to_3x3().col[0].normalized(),
        (hm.to_3x3() @ gr.get("true_palm_n_loc", gr["palm_n_loc"])).normalized(),
    )
w_deg = math.degrees(math.acos(max(-1.0, min(1.0, res["ci_fbx_carry_roll0"][0].dot(res["ci_fbx_carry_roll45"][0])))))
p_deg = math.degrees(math.acos(max(-1.0, min(1.0, res["ci_fbx_carry_roll0"][1].dot(res["ci_fbx_carry_roll45"][1])))))
print(f"ROLL_CHECK weapon_deg={{w_deg:.2f}} palm_deg={{p_deg:.2f}}", flush=True)
assert 42.0 <= w_deg <= 48.0, f"weapon roll {{w_deg}}"
assert 40.0 <= p_deg <= 50.0, f"palm roll {{p_deg}}"

# Issue #63 P1-2: verify T-pose Mixamo FBX -> 45-deg A-pose TestRig54 FK arm directions (R_ax) on frame 1
# AND parent-relative finger curl retargeting (R_hand_align_np) on ci_fbx_fk frame 5
arm.animation_data.action = bpy.data.actions["ci_fbx_fk"]
bpy.context.scene.frame_set(1)
bpy.context.view_layer.update()
for side, sx in (("L", +1.0), ("R", -1.0)):
    for seg_nm in ("upper_arm", "forearm", "hand"):
        pb_seg = arm.pose.bones[f"DEF-{{seg_nm}}.{{side}}"]
        seg_dir = (arm.matrix_world.to_3x3() @ pb_seg.matrix.to_3x3().col[1]).normalized()
        assert abs(seg_dir.z) < 0.12, f"ci_fbx_fk DEF-{{seg_nm}}.{{side}} dropped out of horizontal plane: {{seg_dir}}"
        assert sx * seg_dir.x > 0.70, f"ci_fbx_fk DEF-{{seg_nm}}.{{side}} lateral polarity broken: {{seg_dir}}"
bpy.context.scene.frame_set(5)
bpy.context.view_layer.update()
for side, exp_palm_x in (("L", -1.0), ("R", +1.0)):
    hm_fk = (arm.matrix_world @ arm.pose.bones[f"DEF-hand.{{side}}"].matrix).to_3x3()
    im_fk = (arm.matrix_world @ arm.pose.bones[f"DEF-index.01.{{side}}"].matrix).to_3x3()
    idx_in_hand = (hm_fk.transposed() @ im_fk.col[1]).normalized()
    curl_deg = math.degrees(math.acos(max(-1.0, min(1.0, idx_in_hand.y))))
    assert 40.0 <= curl_deg <= 50.0, f"ci_fbx_fk DEF-index.01.{{side}} curl={{curl_deg:.2f}} deg != 45"
    assert idx_in_hand.x * exp_palm_x > 0.65, (
        f"ci_fbx_fk DEF-index.01.{{side}} curled wrong side in hand frame: {{idx_in_hand}}"
    )
    # Small (~0.16) lateral component comes from synth_mixamo.fbx frame-1 -0.55 rad arm yaw bind-pose holonomy
    assert abs(idx_in_hand.z) < 0.25, f"ci_fbx_fk DEF-index.01.{{side}} drifted laterally: {{idx_in_hand}}"
print("FBX_FK_AND_FINGER_RETARGET_OK=1", flush=True)
""",
        encoding="utf-8",
    )
    roll_check = _run_blender(blender_bin, [str(fbx_blend), "--python", str(roll_script)])
    assert "ROLL_CHECK" in roll_check.stdout
    assert "FBX_FK_AND_FINGER_RETARGET_OK=1" in roll_check.stdout


def test_headless_blender_canonical_v3_smpl_free_retarget(tmp_path: Path) -> None:
    """Verify SMPL-free CanonicalMotion v3 (.npz) + established `ctrl_bones` rig profile end-to-end in Blender."""
    if str(SCRIPTS_LOCAL) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_LOCAL))
    import motion_contract as mc

    blender_bin = _resolve_blender()
    base_profile_path = REPO_ROOT / "configs" / "examples" / "rig_profiles" / "testrig54_staff.example.json"
    sample_v3 = REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"
    assert sample_v3.is_file(), f"Missing bundled showcase sample: {sample_v3}"

    # 1. Build a pure `ctrl_bones` RigProfile (zero `smpl_to_ctrl` key) with alphabetical key order
    #    (so "hips" is NOT at index 0, verifying REV-4 order-independence!)
    prof_data = json.loads(base_profile_path.read_text(encoding="utf-8"))
    assert "smpl_to_ctrl" not in prof_data
    prof_data["ctrl_bones"] = dict(sorted(prof_data["ctrl_bones"].items(), key=lambda kv: kv[0]))
    assert next(iter(prof_data["ctrl_bones"])) != "hips"
    canonical_profile = tmp_path / "ctrl_bones_profile.json"
    canonical_profile.write_text(json.dumps(prof_data, indent=2), encoding="utf-8")

    # 2. Re-tag the bundled 22-bone CanonicalMotion v3 NPZ as commercial_clean / gem_soma to verify backend-agnostic parity
    loaded_v3 = mc.load_canonical_motion(sample_v3)
    assert loaded_v3.num_joints == 22
    loaded_v3.backend = "gem_soma"
    loaded_v3.source_skeleton = "somaskel77"
    loaded_v3.license_tier = "commercial_clean"
    v3_npz = tmp_path / "thrust_canonical_v3.npz"
    mc.save_canonical_motion_v3(loaded_v3, v3_npz)

    # 3. Generate MIT procedural rig and run retarget_motion.py strictly on v3 NPZ + canonical_to_ctrl
    test_rig = tmp_path / "test_rig_v3.blend"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--rig-profile",
            str(base_profile_path),
            "--out",
            str(test_rig),
        ],
    )

    ik_cfg = tmp_path / "v3_smoke.json"
    ik_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_v3_thrust",
                    "action": "ci_v3_thrust",
                    "npz": str(v3_npz),
                    "f_start": 0,
                    "f_end": 20,
                    "target_frames": 12,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "front_hand": "R",
                    "quality_gate": "linear_thrust",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    out_blend = tmp_path / "v3_out.blend"
    out_glb = tmp_path / "anim_v3.glb"
    eval_dir = tmp_path / "eval_v3"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(ik_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(canonical_profile),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--blend-out",
            str(out_blend),
            "--anims-out",
            str(out_glb),
            "--eval-dir",
            str(eval_dir),
            "--tag",
            "ci_v3",
        ],
    )
    assert out_blend.is_file()
    _assert_anims_only_glb(out_glb, {"ci_v3_thrust"})

    sc_path = eval_dir / "ci_v3_ci_v3_thrust_scorecard.json"
    assert sc_path.is_file(), f"Missing v3 scorecard: {sc_path}"
    sc_v3 = json.loads(sc_path.read_text(encoding="utf-8"))
    _assert_scorecard_valid(sc_v3, expected_action="ci_v3_thrust", expected_frames=12)

    # 4. Run bundled flowhmr_wilor v3 on the exact same rig and verify backend-tag & ctrl_bones order numerical parity
    ik_ref_cfg = tmp_path / "v3_parity.json"
    ik_ref_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_ref_thrust",
                    "action": "ci_ref_thrust",
                    "npz": str(sample_v3),
                    "f_start": 0,
                    "f_end": 20,
                    "target_frames": 12,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "front_hand": "R",
                    "quality_gate": "linear_thrust",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    eval_ref = tmp_path / "eval_ref"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(ik_ref_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(base_profile_path),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--eval-dir",
            str(eval_ref),
            "--tag",
            "ci_ref",
        ],
    )
    sc_ref = json.loads((eval_ref / "ci_ref_ci_ref_thrust_scorecard.json").read_text(encoding="utf-8"))
    assert abs(sc_v3["weapon_lock"]["max_ge_R_cm"] - sc_ref["weapon_lock"]["max_ge_R_cm"]) < 0.05
    assert abs(sc_v3["weapon_lock"]["max_ge_L_cm"] - sc_ref["weapon_lock"]["max_ge_L_cm"]) < 0.05
    assert abs(sc_v3["biomechanics"]["min_sole_cm"] - sc_ref["biomechanics"]["min_sole_cm"]) < 0.05
    assert abs(sc_v3["biomechanics"]["max_wb_R_deg"] - sc_ref["biomechanics"]["max_wb_R_deg"]) < 0.5
    assert abs(sc_v3["gameplay_contract"]["max_tip_forward_m"] - sc_ref["gameplay_contract"]["max_tip_forward_m"]) < 0.02

    # 5. Pure SOMA-77 synthetic clip (zero SMPL origin) through soma77_to_canonical_v3 -> Blender IK Retargeting
    import numpy as np

    T_s = 14
    J_s = len(mc.SOMA77_JOINT_NAMES)
    idx_s = mc.SOMA77_JOINT_INDEX
    R_soma = np.broadcast_to(np.eye(3, dtype=np.float64), (T_s, J_s, 3, 3)).copy()
    P_soma = np.zeros((T_s, J_s, 3), dtype=np.float64)
    for jname, xyz in {
        "Hips": (0.0, 0.95, 0.0), "Spine1": (0.0, 1.08, 0.0), "Spine2": (0.0, 1.22, 0.0),
        "Chest": (0.0, 1.38, 0.0), "Neck1": (0.0, 1.50, 0.0), "Head": (0.0, 1.65, 0.0),
        "LeftLeg": (0.10, 0.92, 0.0), "LeftShin": (0.10, 0.50, 0.0), "LeftFoot": (0.10, 0.08, 0.0), "LeftToeBase": (0.10, 0.02, 0.14),
        "RightLeg": (-0.10, 0.92, 0.0), "RightShin": (-0.10, 0.50, 0.0), "RightFoot": (-0.10, 0.08, 0.0), "RightToeBase": (-0.10, 0.02, 0.14),
        "LeftArm": (0.18, 1.42, 0.0), "LeftForeArm": (0.46, 1.42, 0.0), "LeftHand": (0.30, 1.15, 0.45),
        "RightArm": (-0.18, 1.42, 0.0), "RightForeArm": (-0.46, 1.42, 0.0), "RightHand": (-0.15, 1.12, 0.25),
    }.items():
        P_soma[:, idx_s[jname], :] = np.asarray(xyz, dtype=np.float64)
    for side, sgn in (("Left", +1.0), ("Right", -1.0)):
        wxyz = P_soma[0, idx_s[f"{side}Hand"]]
        P_soma[:, idx_s[f"{side}HandThumb1"]] = wxyz + np.array([0.02 * sgn, 0.0, 0.03])
        P_soma[:, idx_s[f"{side}HandThumb2"]] = wxyz + np.array([0.04 * sgn, 0.0, 0.06])
        P_soma[:, idx_s[f"{side}HandThumb3"]] = wxyz + np.array([0.06 * sgn, -0.02, 0.08])
        P_soma[:, idx_s[f"{side}HandThumbEnd"]] = wxyz + np.array([0.06 * sgn, -0.04, 0.08])
        for fname, z_off in (("Index", 0.035), ("Middle", 0.00), ("Ring", -0.018), ("Pinky", -0.035)):
            P_soma[:, idx_s[f"{side}Hand{fname}1"]] = wxyz + np.array([0.04 * sgn, 0.0, z_off])
            P_soma[:, idx_s[f"{side}Hand{fname}2"]] = wxyz + np.array([0.08 * sgn, 0.0, z_off])
            P_soma[:, idx_s[f"{side}Hand{fname}3"]] = wxyz + np.array([0.11 * sgn, 0.0, z_off])
            P_soma[:, idx_s[f"{side}Hand{fname}4"]] = wxyz + np.array([0.11 * sgn, -0.03, z_off])
            P_soma[:, idx_s[f"{side}Hand{fname}End"]] = wxyz + np.array([0.09 * sgn, -0.04, z_off])

    soma_motion = mc.soma77_to_canonical_v3(R_soma, P_soma, fps=30.0)
    soma_v3_npz = tmp_path / "pure_soma77_v3.npz"
    mc.save_canonical_motion_v3(soma_motion, soma_v3_npz)

    soma_cfg = tmp_path / "soma_smoke.json"
    soma_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_soma_thrust",
                    "action": "ci_soma_thrust",
                    "npz": str(soma_v3_npz),
                    "f_start": 0,
                    "f_end": 13,
                    "target_frames": 10,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "front_hand": "L",
                    "quality_gate": "linear_thrust",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    soma_glb = tmp_path / "anim_soma.glb"
    eval_soma = tmp_path / "eval_soma"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(soma_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(canonical_profile),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--anims-out",
            str(soma_glb),
            "--eval-dir",
            str(eval_soma),
            "--tag",
            "ci_soma",
        ],
    )
    _assert_anims_only_glb(soma_glb, {"ci_soma_thrust"})
    sc_soma = json.loads((eval_soma / "ci_soma_ci_soma_thrust_scorecard.json").read_text(encoding="utf-8"))
    _assert_scorecard_valid(sc_soma, expected_action="ci_soma_thrust", expected_frames=10)

    # 6. Real Colab L4 GEM-SOMA v3 clip (`showcase/data/thrust_gem_soma_canonical_v3.npz`) -> Blender IK Retargeting + GLB
    real_gem_npz = REPO_ROOT / "showcase" / "data" / "thrust_gem_soma_canonical_v3.npz"
    assert real_gem_npz.is_file(), f"Missing bundled GEM-SOMA sample: {real_gem_npz}"
    gem_cfg = tmp_path / "real_gem_smoke.json"
    gem_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_real_gem_thrust",
                    "action": "ci_real_gem_thrust",
                    "npz": str(real_gem_npz),
                    "f_start": 0,
                    "f_end": 30,
                    "target_frames": 12,
                    "yaw_deg": -95.0,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "front_hand": "R",
                    "quality_gate": "linear_thrust",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    gem_glb = tmp_path / "anim_real_gem.glb"
    eval_gem = tmp_path / "eval_real_gem"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(gem_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(canonical_profile),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--anims-out",
            str(gem_glb),
            "--eval-dir",
            str(eval_gem),
            "--tag",
            "ci_real_gem",
        ],
    )
    _assert_anims_only_glb(gem_glb, {"ci_real_gem_thrust"})
    sc_gem = json.loads((eval_gem / "ci_real_gem_ci_real_gem_thrust_scorecard.json").read_text(encoding="utf-8"))
    _assert_scorecard_valid(sc_gem, expected_action="ci_real_gem_thrust", expected_frames=12)

    # 7. Real GEM-SOMA v3 clip with opt-in `denoise_mode="fixed"` + `smooth_sigma` AND a second action
    #    exercising declarative `anchor_mode="wrist_midpoint"` with `plane_z` -> Blender IK Retargeting + GLB
    #    (Step 6 already exercises the default `denoise_mode="adaptive"` + `"wrist_r"` path end-to-end.)
    gem_fix_cfg = tmp_path / "real_gem_fixed_smoke.json"
    gem_fix_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_real_gem_thrust_fix",
                    "action": "ci_real_gem_thrust_fix",
                    "npz": str(real_gem_npz),
                    "f_start": 0,
                    "f_end": 30,
                    "target_frames": 12,
                    "yaw_deg": -95.0,
                    "denoise_mode": "fixed",
                    "smooth_sigma": 0.9,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "front_hand": "R",
                    "quality_gate": "linear_thrust",
                },
                {
                    "tag": "ci_real_gem_thrust_mid",
                    "action": "ci_real_gem_thrust_mid",
                    "npz": str(real_gem_npz),
                    "f_start": 0,
                    "f_end": 30,
                    "target_frames": 12,
                    "yaw_deg": -95.0,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "anchor_mode": "wrist_midpoint",
                    "plane_z": 0.92,
                    "plane_z_blend": 0.45,
                    "front_hand": "R",
                    "quality_gate": "linear_thrust",
                },
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    gem_fix_glb = tmp_path / "anim_real_gem_fix.glb"
    eval_gem_fix = tmp_path / "eval_real_gem_fix"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(gem_fix_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(canonical_profile),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--anims-out",
            str(gem_fix_glb),
            "--eval-dir",
            str(eval_gem_fix),
            "--tag",
            "ci_real_gem_fix",
        ],
    )
    _assert_anims_only_glb(gem_fix_glb, {"ci_real_gem_thrust_fix", "ci_real_gem_thrust_mid"})
    sc_gem_fix = json.loads(
        (eval_gem_fix / "ci_real_gem_fix_ci_real_gem_thrust_fix_scorecard.json").read_text(encoding="utf-8")
    )
    _assert_scorecard_valid(sc_gem_fix, expected_action="ci_real_gem_thrust_fix", expected_frames=12)
    sc_gem_mid = json.loads(
        (eval_gem_fix / "ci_real_gem_fix_ci_real_gem_thrust_mid_scorecard.json").read_text(encoding="utf-8")
    )
    _assert_scorecard_valid(sc_gem_mid, expected_action="ci_real_gem_thrust_mid", expected_frames=12)
    # R2-4: verify declarative anchor_mode="wrist_midpoint" measurably alters the solve vs default wrist_r
    assert sc_gem_mid["biomechanics"] != sc_gem["biomechanics"], (
        f"anchor_mode='wrist_midpoint' had no measurable effect vs wrist_r: {sc_gem_mid['biomechanics']}"
    )

    # 8. 2D weapon-axis prior (24 fps video -> 30 fps GEM-SOMA & 24 fps FlowHMR Leap Slam) -> Blender IK Retargeting + Motion Quality Gate QA
    import extract_weapon_prior as ewp

    leap_video = REPO_ROOT / "showcase" / "videos" / "input_leap_slam_1080p.mp4"
    leap_gem_npz = REPO_ROOT / "showcase" / "data" / "leap_slam_gem_soma_canonical_v3.npz"
    leap_flow_npz = REPO_ROOT / "showcase" / "data" / "leap_slam_flowhmr_wilor_fullbody.npz"
    assert leap_video.is_file() and leap_gem_npz.is_file() and leap_flow_npz.is_file()
    prior_res = ewp.extract_weapon_prior_from_video(leap_video, facing="left", pitch_offset_deg=-12.0)
    assert prior_res.detected_frames == 93

    leap_gem_prior_npz = tmp_path / "leap_slam_gem_soma_with_prior_v3.npz"
    ewp.inject_weapon_pitch_into_motion(leap_gem_npz, prior_res.weapon_pitch_deg, leap_gem_prior_npz)
    leap_flow_prior_npz = tmp_path / "leap_slam_flowhmr_with_prior_v3.npz"
    ewp.inject_weapon_pitch_into_motion(leap_flow_npz, prior_res.weapon_pitch_deg, leap_flow_prior_npz)

    leap_gem_base = json.loads(
        (REPO_ROOT / "configs" / "examples" / "thrust_leap_slam_gem_soma.json").read_text(encoding="utf-8")
    )[1]
    leap_gem_noprior = dict(
        leap_gem_base,
        action="ci_gem_leap_noprior",
        npz=str(leap_gem_npz),
        use_video_pitch=False,
    )
    leap_gem_prior = dict(
        leap_gem_base,
        action="ci_gem_leap_prior",
        npz=str(leap_gem_prior_npz),
        use_video_pitch=True,
    )
    leap_flow_base = json.loads(
        (REPO_ROOT / "configs" / "examples" / "thrust_leap_slam.json").read_text(encoding="utf-8")
    )[1]
    leap_flow_prior = dict(
        leap_flow_base,
        action="ci_flow_leap_prior",
        npz=str(leap_flow_prior_npz),
        use_video_pitch=True,
    )
    leap_prior_cfg = tmp_path / "leap_prior_smoke.json"
    leap_prior_cfg.write_text(
        json.dumps([leap_gem_noprior, leap_gem_prior, leap_flow_prior], indent=2),
        encoding="utf-8",
    )

    leap_prior_blend = tmp_path / "leap_prior.blend"
    leap_prior_glb = tmp_path / "anim_leap_prior.glb"
    eval_leap_prior = tmp_path / "eval_leap_prior"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(leap_prior_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(canonical_profile),
            "--plugin",
            str(REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"),
            "--blend-out",
            str(leap_prior_blend),
            "--save",
            "--anims-out",
            str(leap_prior_glb),
            "--eval-dir",
            str(eval_leap_prior),
            "--tag",
            "ci_leap_prior",
        ],
    )
    _assert_anims_only_glb(leap_prior_glb, {"ci_gem_leap_noprior", "ci_gem_leap_prior", "ci_flow_leap_prior"})
    sc_gem_no = json.loads(
        (eval_leap_prior / "ci_leap_prior_ci_gem_leap_noprior_scorecard.json").read_text(encoding="utf-8")
    )
    sc_gem_pr = json.loads(
        (eval_leap_prior / "ci_leap_prior_ci_gem_leap_prior_scorecard.json").read_text(encoding="utf-8")
    )
    sc_flow_pr = json.loads(
        (eval_leap_prior / "ci_leap_prior_ci_flow_leap_prior_scorecard.json").read_text(encoding="utf-8")
    )
    _assert_scorecard_valid(sc_gem_no, expected_action="ci_gem_leap_noprior", expected_frames=60)
    _assert_scorecard_valid(sc_gem_pr, expected_action="ci_gem_leap_prior", expected_frames=60)
    _assert_scorecard_valid(sc_flow_pr, expected_action="ci_flow_leap_prior", expected_frames=60)

    # 30 fps GEM-SOMA A/B: 2D prior restores full overhead cleave elevation (+45° delta to ~87°, matching BYORig64)
    # with 0 cm grip lock. (The earlier `max_tw_L_deg < noprior` check was retired after aligning TestRig54 arm local
    # +Z axes from roll=0.0 to BYORig64 +Y posterior, where both TestRig54 and BYORig64 measure ~154-157°.)
    assert sc_gem_pr["gameplay_contract"]["pass"] is True
    assert sc_gem_pr["gameplay_contract"]["max_active_elev_deg"] >= sc_gem_no["gameplay_contract"]["max_active_elev_deg"] + 35.0
    assert sc_gem_pr["gameplay_contract"]["max_active_elev_deg"] >= 80.0
    bio_pr = sc_gem_pr["biomechanics"]
    # Verify the 2D weapon prior does not alter sole clearance relative to noprior, FlowHMR Leap Slam
    # stays >= -0.5 cm, and contact-guided ankle clearance on GEM-SOMA Leap Slam stays >= -0.5 cm
    # (guards against regressions in `use_foot_contact_grounding` even when toe head/tail dips at takeoff).
    assert abs(bio_pr["min_sole_cm"] - sc_gem_no["biomechanics"]["min_sole_cm"]) <= 0.5
    assert sc_flow_pr["biomechanics"]["min_sole_cm"] >= -0.5
    leap_ankle_probe = tmp_path / "probe_leap_prior_ankle.py"
    leap_ankle_probe.write_text(
        f"""\
import sys
import bpy
sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base

prof = base.load_rig_profile({str(canonical_profile)!r})
arm = base.resolve_armature(prof)
sole_off = base.measure_rest_sole_offsets(arm, prof.footwear_meshes, def_bones=prof.def_bones)
act = bpy.data.actions["ci_gem_leap_prior"]
arm.animation_data.use_nla = False
arm.animation_data.action = act
if getattr(act, "slots", None):
    arm.animation_data.action_slot = act.slots[0]
f0, f1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
ankle_min_cm = 999.0
for fr in range(f0, f1 + 1):
    bpy.context.scene.frame_set(fr)
    bpy.context.view_layer.update()
    c = base.compute_frame_min_sole_cm(arm, prof, sole_off, None)
    assert c is not None
    ankle_min_cm = min(ankle_min_cm, c)
assert ankle_min_cm >= -0.5, f"GEM-SOMA Leap Slam ankle clearance regressed: {{ankle_min_cm:.2f}} cm < -0.5 cm"
print(f"LEAP_PRIOR_ANKLE_OK={{ankle_min_cm:.2f}}")
""",
        encoding="utf-8",
    )
    la_proc = _run_blender(blender_bin, [str(leap_prior_blend), "--python", str(leap_ankle_probe)])
    assert "LEAP_PRIOR_ANKLE_OK=" in la_proc.stdout
    assert bio_pr["min_chest_cm"] >= 10.0
    for ang_key in ("max_wb_R_deg", "max_wb_L_deg", "max_tw_R_deg", "max_tw_L_deg"):
        assert 0.0 <= bio_pr[ang_key] < 180.0, f"Degenerate biomechanics angle {ang_key}={bio_pr[ang_key]}"
    assert sc_gem_pr["weapon_lock"]["pass"] is True
    assert sc_gem_pr["weapon_lock"]["max_ge_R_cm"] <= 0.5
    assert sc_gem_pr["weapon_lock"]["max_ge_L_cm"] <= 0.5

    # 24 fps FlowHMR (lifted v3 with injected prior): full overhead elevation + weapon-lock pass
    assert sc_flow_pr["gameplay_contract"]["pass"] is True
    assert sc_flow_pr["gameplay_contract"]["max_active_elev_deg"] >= 75.0
    assert sc_flow_pr["weapon_lock"]["pass"] is True
    assert sc_flow_pr["weapon_lock"]["max_ge_R_cm"] <= 0.5
    assert sc_flow_pr["weapon_lock"]["max_ge_L_cm"] <= 0.5

    # 9. Matched-Camera Overlay QA (`SourceCam`):
    #    - real Blender world_to_camera_view projection check (non-square fx!=fy + off-center cx/cy + portrait tile rounding)
    #    - retarget_motion.py --render --source-video with omitted yaw_deg (auto-yaw) & sliced timing_knots
    #    - unconditional side_by_side & overlay PNG verification + clean .blend (no leaked QA_SourceCam)
    #    - standalone validate_motion.py auto-inheriting Action yaw/timing metadata + graceful no-camera degradation
    cam_probe_script = tmp_path / "probe_sourcecam_proj.py"
    cam_probe_script.write_text(
        f"""
import math, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view

sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import motion_contract as mc

scene = bpy.context.scene
C_yup = np.array([1.6, 1.45, 2.5], dtype=np.float64)
target = np.array([0.0, 0.9, 0.0], dtype=np.float64)
z_cv = target - C_yup
z_cv /= np.linalg.norm(z_cv)
x_cv = np.cross(z_cv, np.array([0.0, 1.0, 0.0]))
x_cv /= np.linalg.norm(x_cv)
y_cv = np.cross(z_cv, x_cv)
R_w2c = np.vstack([x_cv, y_cv, z_cv])
t_w2c = -(R_w2c @ C_yup)

cases = [
    (1920, 1080, 1400.0, 1100.0, 1100.0, 400.0, 480),
    (1920, 1080, 1100.0, 1400.0, 1100.0, 400.0, 480),
    (1080, 1920, 1300.0, 1250.0, 520.0, 990.0, 480),
]
for W, H, fx, fy, cx, cy, tw in cases:
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    pose = mc.canonical_camera_to_blender_pose(K, R_w2c, t_w2c, (W, H), yaw_deg=-55.0)
    th = max(64, int(round(tw * float(H) / float(W)) // 2 * 2))
    tile_pa_y = pose.pixel_aspect_y * (float(H) * float(tw)) / (float(W) * float(th))
    cam_d = bpy.data.cameras.new("ProbeCam")
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = pose.sensor_width_mm
    cam_d.lens = pose.lens_mm
    cam_d.shift_x = pose.shift_x
    cam_d.shift_y = pose.shift_y
    cam_o = bpy.data.objects.new("ProbeCam", cam_d)
    scene.collection.objects.link(cam_o)
    R_c, loc_c = pose.rotation_matrix, pose.location
    cam_o.matrix_world = Matrix((
        (float(R_c[0, 0]), float(R_c[0, 1]), float(R_c[0, 2]), float(loc_c[0])),
        (float(R_c[1, 0]), float(R_c[1, 1]), float(R_c[1, 2]), float(loc_c[1])),
        (float(R_c[2, 0]), float(R_c[2, 1]), float(R_c[2, 2]), float(loc_c[2])),
        (0.0, 0.0, 0.0, 1.0),
    ))
    scene.render.resolution_x = tw
    scene.render.resolution_y = th
    if tile_pa_y >= 1.0:
        scene.render.pixel_aspect_x = 1.0
        scene.render.pixel_aspect_y = tile_pa_y
    else:
        scene.render.pixel_aspect_x = 1.0 / tile_pa_y
        scene.render.pixel_aspect_y = 1.0
    bpy.context.view_layer.update()

    yaw_rad = math.radians(-55.0)
    R_yaw = np.array([[math.cos(yaw_rad), -math.sin(yaw_rad), 0.0],
                      [math.sin(yaw_rad), math.cos(yaw_rad), 0.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
    R_yup2bl = R_yaw @ mc._R_YUP_TO_BL
    for pt in ([0.0, 0.9, 0.0], [0.3, 1.4, -0.2], [-0.4, 0.4, 0.3]):
        p_yup = np.array(pt, dtype=np.float64)
        p_cv = R_w2c @ p_yup + t_w2c
        u_cv_tile = (fx * (p_cv[0] / p_cv[2]) + cx) * (float(tw) / float(W))
        v_cv_tile = (fy * (p_cv[1] / p_cv[2]) + cy) * (float(th) / float(H))
        p_bl = R_yup2bl @ p_yup
        co = world_to_camera_view(scene, cam_o, Vector(p_bl.tolist()))
        u_bl = float(co.x) * float(tw)
        v_bl = (1.0 - float(co.y)) * float(th)
        assert abs(u_bl - u_cv_tile) < 1e-3, f"u mismatch ({{W}}x{{H}}): {{u_bl}} vs {{u_cv_tile}}"
        assert abs(v_bl - v_cv_tile) < 1e-3, f"v mismatch ({{W}}x{{H}}): {{v_bl}} vs {{v_cv_tile}}"
    bpy.data.objects.remove(cam_o, do_unlink=True)
    bpy.data.cameras.remove(cam_d)
print("BLENDER_SOURCECAM_PROJ_OK=1")
""",
        encoding="utf-8",
    )
    proj_proc = _run_blender(blender_bin, ["--python", str(cam_probe_script)])
    assert "BLENDER_SOURCECAM_PROJ_OK=1" in proj_proc.stdout

    # Use real bundled Colab L4 GEM-SOMA NPZ directly (already carries real cam_* metadata!)
    m_real_cam = mc.load_canonical_motion(real_gem_npz)
    assert m_real_cam.has_camera is True
    cam_npz = real_gem_npz
    nocam_npz = tmp_path / "thrust_gem_nocam_v3.npz"
    m_real_cam.cam_K = m_real_cam.cam_R_w2c = m_real_cam.cam_t_w2c = m_real_cam.cam_wh = None
    mc.save_canonical_motion_v3(m_real_cam, nocam_npz)

    # Deliberately omit `yaw_deg` (auto-yaw) and use a sub-clip [10..40] + timing_knots to verify REV-3 & REV-4
    thrust_video = REPO_ROOT / "showcase" / "videos" / "input_thrust_1080p.mp4"
    sc_blend = tmp_path / "sourcecam_anim.blend"
    sc_cfg = tmp_path / "sourcecam_smoke.json"
    sc_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_sc_thrust",
                    "action": "ci_sc_thrust",
                    "npz": str(cam_npz),
                    "f_start": 10,
                    "f_end": 40,
                    "target_frames": 10,
                    "timing_knots": [[0.0, 0.0], [0.4, 0.7], [1.0, 1.0]],
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "front_hand": "R",
                    "quality_gate": "linear_thrust",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    eval_sc = tmp_path / "eval_sourcecam"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(sc_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(canonical_profile),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--blend-out",
            str(sc_blend),
            "--save",
            "--render",
            "--render-mode",
            "all",
            "--tile-res",
            "128",
            "--render-samples",
            "1",
            "--source-video",
            str(thrust_video),
            "--eval-dir",
            str(eval_sc),
            "--tag",
            "ci_sc",
        ],
    )
    assert sc_blend.is_file()
    rt_4v_manifest = eval_sc / "ci_sc_ci_sc_thrust_manifest.json"
    assert rt_4v_manifest.is_file(), "retarget_motion.py --render --render-mode all must emit 4-view manifest"
    rt_4v = json.loads(rt_4v_manifest.read_text(encoding="utf-8"))
    assert len(rt_4v["tiles"]) == 16
    for tile in rt_4v["tiles"]:
        tile_path = eval_sc / tile["file"]
        assert tile_path.is_file() and tile_path.stat().st_size > 0, f"Missing 4-view EEVEE tile: {tile_path}"
    rt_sc_manifest = eval_sc / "ci_sc_ci_sc_thrust_SourceCam_manifest.json"
    assert rt_sc_manifest.is_file(), "retarget_motion.py --render --source-video must emit SourceCam manifest"
    rt_man = json.loads(rt_sc_manifest.read_text(encoding="utf-8"))
    # Auto-computed yaw_deg must be preserved (non-zero on GEM-SOMA thrust)
    assert abs(rt_man["camera_pose"]["yaw_deg"]) > 10.0, f"Auto-yaw dropped: {rt_man['camera_pose']}"
    # Sub-clip [10..40] out of 91 frames must map video frames strictly inside ~[7..33], NOT end-of-video 72
    assert len(rt_man["video_frame_indices"]) == 4
    assert min(rt_man["video_frame_indices"]) >= 6
    assert max(rt_man["video_frame_indices"]) <= 35
    # Unconditional comparison-sheet verification (native Blender VSE decode requires zero external ffmpeg)
    assert "side_by_side" in rt_man["sheets"] and "overlay" in rt_man["sheets"]
    tw, th = rt_man["resolution"]
    assert tw == 128, f"Expected --tile-res 128 on SourceCam sheet, got {tw}"
    sbs_path = Path(rt_man["sheets"]["side_by_side"])
    ov_path = Path(rt_man["sheets"]["overlay"])
    first_4v_tile = eval_sc / rt_4v["tiles"][0]["file"]
    assert sbs_path.is_file() and sbs_path.stat().st_size > 0
    assert ov_path.is_file() and ov_path.stat().st_size > 0

    # Verify sheet PNG dimensions AND zero leaked QA_SourceCam objects/cameras in saved .blend
    verify_blend_script = tmp_path / "verify_sc_blend.py"
    verify_blend_script.write_text(
        f"""
import bpy
assert "QA_SourceCam" not in bpy.data.objects, "QA_SourceCam object leaked into saved .blend"
assert not any(c.name.startswith("QA_SourceCam") for c in bpy.data.cameras), "QA_SourceCam camera datablock leaked"
im_4v = bpy.data.images.load({str(first_4v_tile)!r}, check_existing=False)
assert list(im_4v.size) == [128, 128], f"Unexpected 4-view tile size {{list(im_4v.size)}}"
im_sbs = bpy.data.images.load({str(sbs_path)!r}, check_existing=False)
im_ov = bpy.data.images.load({str(ov_path)!r}, check_existing=False)
assert list(im_sbs.size) == [{4 * tw}, {2 * th}], f"Unexpected side_by_side size {{list(im_sbs.size)}}"
assert list(im_ov.size) == [{4 * tw}, {th}], f"Unexpected overlay size {{list(im_ov.size)}}"
print("SC_BLEND_CLEAN_AND_SHEETS_OK=1")
""",
        encoding="utf-8",
    )
    vproc = _run_blender(blender_bin, [str(sc_blend), "--python", str(verify_blend_script)])
    assert "SC_BLEND_CLEAN_AND_SHEETS_OK=1" in vproc.stdout

    # 9a. Standalone validate_motion.py (without --yaw-deg) inherits Action yaw & timing metadata automatically
    val_out = tmp_path / "val_sourcecam"
    _run_blender(
        blender_bin,
        [
            str(sc_blend),
            "--python",
            str(SCRIPTS_LOCAL / "validate_motion.py"),
            "--",
            "--action",
            "ci_sc_thrust",
            "--contract",
            f"{COMBAT_QUALITY_GATES_PACK}#linear_thrust",
            "--rig-profile",
            str(canonical_profile),
            "--motion-npz",
            str(cam_npz),
            "--source-video",
            str(thrust_video),
            "--out-dir",
            str(val_out),
            "--tag",
            "sc_with_cam",
            "--render-mode",
            "sourcecam",
            "--tile-res",
            "128",
            "--render-samples",
            "1",
            "--no-strict",
        ],
    )
    assert not (val_out / "sc_with_cam_ci_sc_thrust_manifest.json").exists(), (
        "--render-mode sourcecam must not render 4-view contact sheets"
    )
    sc_manifest_path = val_out / "sc_with_cam_ci_sc_thrust_SourceCam_manifest.json"
    assert sc_manifest_path.is_file(), "Expected SourceCam manifest JSON when camera metadata is present"
    sc_man = json.loads(sc_manifest_path.read_text(encoding="utf-8"))
    assert len(sc_man["render_tiles"]) == 4
    assert sc_man["resolution"][0] == 128, f"Expected --tile-res 128 on standalone SourceCam sheet, got {sc_man['resolution']}"
    assert sc_man["camera_pose"]["yaw_deg"] == pytest.approx(rt_man["camera_pose"]["yaw_deg"], abs=1e-4)
    assert sc_man["video_frame_indices"] == rt_man["video_frame_indices"]
    assert "side_by_side" in sc_man["sheets"] and "overlay" in sc_man["sheets"]
    for sheet_path in sc_man["sheets"].values():
        assert Path(sheet_path).is_file() and Path(sheet_path).stat().st_size > 0

    # 9b. Graceful degradation when motion NPZ has no camera metadata
    val_nocam = tmp_path / "val_nocam"
    _run_blender(
        blender_bin,
        [
            str(sc_blend),
            "--python",
            str(SCRIPTS_LOCAL / "validate_motion.py"),
            "--",
            "--action",
            "ci_sc_thrust",
            "--contract",
            f"{COMBAT_QUALITY_GATES_PACK}#linear_thrust",
            "--rig-profile",
            str(canonical_profile),
            "--motion-npz",
            str(nocam_npz),
            "--source-video",
            str(thrust_video),
            "--out-dir",
            str(val_nocam),
            "--tag",
            "sc_no_cam",
            "--render-mode",
            "sourcecam",
            "--no-strict",
        ],
    )
    assert not (val_nocam / "sc_no_cam_ci_sc_thrust_manifest.json").exists()
    assert not (val_nocam / "sc_no_cam_ci_sc_thrust_SourceCam_manifest.json").exists()

    # 9c. P1-3 & P2-4: SourceCam review must preserve pre-existing QA_SourceCam + UserCamData,
    #     unrelated hidden mesh visibility, and handle 50% scene render scale on success, exception, and save/reopen.
    sc_preserve_blend = tmp_path / "sourcecam_preserve_copy.blend"
    shutil.copy2(sc_blend, sc_preserve_blend)
    sc_preserve_out = tmp_path / "val_sc_preserve"
    sc_preserve_script = tmp_path / "test_sc_preserve.py"
    sc_preserve_script.write_text(
        f"""
import sys
import bpy

sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base
import validate_motion as vm

scene = bpy.context.scene
profile = base.load_rig_profile({str(canonical_profile)!r})
arm = base.resolve_armature(profile)

# Add an unrelated hidden mesh and a pre-existing camera named QA_SourceCam with UserCamData
bpy.ops.mesh.primitive_cube_add(location=(5.0, 5.0, 0.5))
unrelated = bpy.context.active_object
unrelated.name = "UserHiddenProp"
unrelated.hide_viewport = True
unrelated.hide_render = True

user_cam_data = bpy.data.cameras.new("UserCamData")
user_cam_obj = bpy.data.objects.new("QA_SourceCam", user_cam_data)
scene.collection.objects.link(user_cam_obj)
shot = bpy.data.objects.new("Shot", bpy.data.cameras.new("ShotData"))
scene.collection.objects.link(shot)
marker = scene.timeline_markers.new("Shot change", frame=1)
marker.camera = shot
scene.frame_set(5, subframe=0.5)
scene.camera = user_cam_obj
scene.render.resolution_percentage = 50
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
original_scenes = set(bpy.data.scenes)
original_action = arm.animation_data.action
original_nla = arm.animation_data.use_nla

def assert_restored():
    assert bpy.context.scene == scene and set(bpy.data.scenes) == original_scenes
    assert scene.camera == user_cam_obj and marker.camera == shot
    assert (scene.frame_current, scene.frame_subframe) == (5, 0.5)
    assert scene.render.image_settings.file_format == "OPEN_EXR"
    assert scene.render.image_settings.color_depth == "32"
    assert arm.animation_data.action == original_action and arm.animation_data.use_nla == original_nla

render_cameras = []
def capture_camera(render_scene, *args):
    if render_scene.camera:
        render_cameras.append(render_scene.camera.data.name)
bpy.app.handlers.render_pre.append(capture_camera)

# 1. Success path at 50% input render scale
man = vm.render_sourcecam_comparison_sheet(
    arm,
    "ci_sc_thrust",
    [1],
    {str(sc_preserve_out)!r},
    "pres",
    motion_npz={str(cam_npz)!r},
    source_video={str(thrust_video)!r},
    profile=profile,
    tile_width=128,
    samples=1,
)
assert man is not None
assert render_cameras == ["QA_SourceCam"], render_cameras
assert_restored()
render_cameras.clear()
vm.render_4view_contact_sheet(
    arm, "ci_sc_thrust", [1], {str(sc_preserve_out)!r}, "pres4v", profile=profile, tile_res=128, samples=1,
)
bpy.app.handlers.render_pre.remove(capture_camera)
assert render_cameras == ["QA_Cam"] * 4, render_cameras
assert_restored()
assert man["resolution"] == [128, 72], man["resolution"]
assert "side_by_side" in man["sheets"] and "overlay" in man["sheets"]
im_sbs = bpy.data.images.load(man["sheets"]["side_by_side"], check_existing=False)
assert list(im_sbs.size) == [128, 144], f"50% scale corrupted side_by_side size: {{list(im_sbs.size)}}"
assert unrelated.hide_viewport is True and unrelated.hide_render is True
assert "QA_SourceCam" in bpy.data.objects and bpy.data.objects["QA_SourceCam"].data == user_cam_data
assert "UserCamData" in bpy.data.cameras
assert scene.camera == user_cam_obj
assert scene.render.resolution_percentage == 50

# 2. Exception path inside render_sourcecam_comparison_sheet must also restore all scene state
orig_load = vm._load_rgba_image_blender
def _boom(_p):
    raise RuntimeError("injected_render_failure")
vm._load_rgba_image_blender = _boom
try:
    failed = False
    try:
        vm.render_sourcecam_comparison_sheet(
            arm,
            "ci_sc_thrust",
            [1],
            {str(sc_preserve_out)!r},
            "pres_err",
            motion_npz={str(cam_npz)!r},
            source_video={str(thrust_video)!r},
            profile=profile,
            tile_width=128,
            samples=1,
        )
    except RuntimeError as exc:
        assert "injected_render_failure" in str(exc)
        failed = True
    assert failed, "Expected injected RuntimeError"
finally:
    vm._load_rgba_image_blender = orig_load

assert_restored()
assert unrelated.hide_viewport is True and unrelated.hide_render is True
assert "QA_SourceCam" in bpy.data.objects and bpy.data.objects["QA_SourceCam"].data == user_cam_data
assert "UserCamData" in bpy.data.cameras
assert scene.render.resolution_percentage == 50

# 2b. N2: _collect_target_meshes must match footwear_meshes values (not L/R keys) and weapon_mesh_name
import contract_schemas as cs
n2_profile = cs.RigProfile(
    character_mesh_prefix="Body_",
    footwear_meshes={{"L": "BootL", "R": "BootR"}},
    weapon_mesh_name="NamedProp",
)
n2_created = []
for mname in ("Body_Test", "BootL", "BootR", "NamedProp", "L", "R", "BootL ", "NamedProp "):
    md = bpy.data.meshes.new(mname + "_Mesh")
    mo = bpy.data.objects.new(mname, md)
    scene.collection.objects.link(mo)
    mo.hide_viewport = True
    mo.hide_render = True
    n2_created.append((mo, md))
try:
    selected_names = {{o.name for o in vm._collect_target_meshes(arm, n2_profile)}}
    assert {{"Body_Test", "BootL", "BootR", "NamedProp"}} <= selected_names, selected_names
    assert "L" not in selected_names and "R" not in selected_names, selected_names
    exact = cs.RigProfile(footwear_meshes={{"L": "BootL "}}, weapon_mesh_name="NamedProp ", character_mesh_prefix="")
    selected = {{o.name for o in vm._collect_target_meshes(arm, exact)}}
    assert selected & {{o.name for o, _ in n2_created}} == {{"BootL ", "NamedProp "}}, selected
finally:
    for mo, md in n2_created:
        bpy.data.objects.remove(mo, do_unlink=True)
        bpy.data.meshes.remove(md)

# 2c. P2-4: Early setup failure (out_dir is an existing regular file) must not mutate render scale or target visibility
blocking_file = {str(tmp_path / "out_dir_blocker.txt")!r}
with open(blocking_file, "w", encoding="utf-8") as bf:
    bf.write("not-a-dir")
target_meshes = vm._collect_target_meshes(arm, profile)
assert target_meshes
saved_target_flags = [(o, o.hide_viewport, o.hide_render) for o in target_meshes]
for o, _, _ in saved_target_flags:
    o.hide_viewport = True
    o.hide_render = True
try:
    got_fex = False
    try:
        vm.render_4view_contact_sheet(arm, "ci_sc_thrust", [1], blocking_file, "fail4v", profile=profile, tile_res=128, samples=1)
    except FileExistsError:
        got_fex = True
    assert got_fex, "Expected FileExistsError when out_dir is a regular file"
    assert scene.render.resolution_percentage == 50
    for o, _, _ in saved_target_flags:
        assert o.hide_viewport is True and o.hide_render is True
finally:
    for o, hv, hr in saved_target_flags:
        o.hide_viewport = hv
        o.hide_render = hr

# 3. Save and reopen round trip confirms no leaked datablocks or mutated visibility
bpy.ops.wm.save_as_mainfile(filepath={str(sc_preserve_blend)!r})
bpy.ops.wm.open_mainfile(filepath={str(sc_preserve_blend)!r})
assert bpy.data.objects["UserHiddenProp"].hide_viewport is True
assert bpy.data.objects["UserHiddenProp"].hide_render is True
assert "QA_SourceCam" in bpy.data.objects and bpy.data.objects["QA_SourceCam"].data.name == "UserCamData"
assert len([c for c in bpy.data.cameras if c.name.startswith("QA_SourceCam")]) == 0
assert bpy.context.scene.render.resolution_percentage == 50
assert bpy.context.scene.render.image_settings.color_depth == "32"
assert bpy.context.scene.timeline_markers["Shot change"].camera.name == "Shot"
print("SOURCECAM_PRESERVE_AND_SCALE50_OK=1")
""",
        encoding="utf-8",
    )
    pres_proc = _run_blender(blender_bin, [str(sc_preserve_blend), "--python", str(sc_preserve_script)])
    assert "SOURCECAM_PRESERVE_AND_SCALE50_OK=1" in pres_proc.stdout

    # 9d. P1-3 CLI default --render --save (--render-mode all) must preserve ALL user cameras, lights, QA_Marker,
    #     active camera, hidden unrelated mesh, and 50% render scale without leaving temporary QA_Floor/Cam/Key behind.
    cli_user_in = tmp_path / "cli_user_scene_in.blend"
    cli_user_out = tmp_path / "cli_user_scene_out.blend"
    shutil.copy2(test_rig, cli_user_in)
    seed_user_scene = tmp_path / "seed_user_scene.py"
    seed_user_scene.write_text(
        f"""
import bpy
scene = bpy.context.scene
cam1_d = bpy.data.cameras.new("UserCam1Data")
cam1 = bpy.data.objects.new("QA_SourceCam", cam1_d)
scene.collection.objects.link(cam1)
cam2_d = bpy.data.cameras.new("OtherCamData")
cam2 = bpy.data.objects.new("OtherCam", cam2_d)
scene.collection.objects.link(cam2)
scene.camera = cam2
lt_d = bpy.data.lights.new("UserLightData", type="POINT")
lt = bpy.data.objects.new("UserLight", lt_d)
scene.collection.objects.link(lt)
mk = bpy.data.objects.new("QA_Marker", None)
scene.collection.objects.link(mk)
bpy.ops.mesh.primitive_cube_add(location=(6.0, 6.0, 0.5))
uh = bpy.context.active_object
uh.name = "UserHiddenProp"
uh.hide_viewport = True
uh.hide_render = True
scene.render.resolution_percentage = 50
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
bpy.ops.wm.save_as_mainfile(filepath={str(cli_user_in)!r})
""",
        encoding="utf-8",
    )
    _run_blender(blender_bin, [str(cli_user_in), "--python", str(seed_user_scene)])
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(sc_cfg),
            "--blend-in",
            str(cli_user_in),
            "--blend-out",
            str(cli_user_out),
            "--rig-profile",
            str(canonical_profile),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--render",
            "--save",
            "--tile-res",
            "128",
            "--render-samples",
            "1",
            "--source-video",
            str(thrust_video),
            "--eval-dir",
            str(tmp_path / "eval_cli_default_all"),
            "--tag",
            "cli_all",
        ],
    )
    check_user_scene = tmp_path / "check_user_scene.py"
    check_user_scene.write_text(
        """
import bpy
scene = bpy.context.scene
for keep in ("QA_SourceCam", "OtherCam", "UserLight", "QA_Marker", "UserHiddenProp"):
    assert keep in bpy.data.objects, f"User object deleted by default --render --save: {keep}"
assert scene.camera is not None and scene.camera.name == "OtherCam", f"Active camera mutated: {scene.camera}"
assert bpy.data.objects["UserHiddenProp"].hide_viewport is True
assert bpy.data.objects["UserHiddenProp"].hide_render is True
assert scene.render.resolution_percentage == 50
assert scene.render.image_settings.file_format == "OPEN_EXR"
assert scene.render.image_settings.color_depth == "32"
for leaked in ("QA_Floor", "QA_Cam", "QA_Key", "QA_Fill", "QA_Rim", "QA_SC_Key"):
    assert leaked not in bpy.data.objects, f"Temporary QA object leaked into saved .blend: {leaked}"
assert not any(w.name.startswith("QA_World") for w in bpy.data.worlds)
print("CLI_DEFAULT_RENDER_SAVE_PRESERVED_OK=1")
""",
        encoding="utf-8",
    )
    cproc = _run_blender(blender_bin, [str(cli_user_out), "--python", str(check_user_scene)])
    assert "CLI_DEFAULT_RENDER_SAVE_PRESERVED_OK=1" in cproc.stdout

    # 10. Native Foot-Contact-Guided Grounding (Issue #36 Slice 4):
    #     - On real GEM-SOMA Leap Slam (which shows ~-4.9 cm baseline ankle floor penetration on this 54-bone
    #       procedural test rig, vs -3.8 cm on external BYORig in docs/EXTRACTION_BACKENDS.md),
    #       contact-guided C1 grounding brings ankle clearance >= -2.0 cm (verified by `air_res`) while
    #       preserving native airborne jump lift (unlike naive plant_both_feet=True which pins airborne frames).
    #     - Verifies asymmetric single-foot grounding (REV-1), QUATERNION-mode Tier-3 safety (REV-4),
    #       use_video_jump + use_foot_contact_grounding composition (REV-2), and graceful degradation.
    real_gem_leap_npz = REPO_ROOT / "showcase" / "data" / "leap_slam_gem_soma_canonical_v3.npz"
    m_real_fc = mc.load_canonical_motion(real_gem_leap_npz)
    assert m_real_fc.has_foot_contact is True
    # Stripped copy without foot_contact_prob to verify graceful degradation
    nofc_npz = tmp_path / "leap_slam_gem_nofc_v3.npz"
    m_nofc = mc.load_canonical_motion(real_gem_leap_npz)
    m_nofc.foot_contact_prob = None
    mc.save_canonical_motion_v3(m_nofc, nofc_npz)

    # Also build a clean airborne-ramp copy to verify naive plant_both_feet vs contact-guided airborne preservation
    fc_npz = tmp_path / "leap_slam_gem_with_contact_v3.npz"
    m_fc = mc.load_canonical_motion(real_gem_leap_npz)
    T_fc = m_fc.num_frames
    p_fc = np.full((T_fc, 2), 0.95, dtype=np.float64)
    p_fc[20:79, :] = 0.05
    for k, f_idx in enumerate(range(16, 20)):
        p_fc[f_idx, :] = 0.95 - 0.90 * ((k + 1) / 5.0)
    for k, f_idx in enumerate(range(79, 84)):
        p_fc[f_idx, :] = 0.05 + 0.90 * ((k + 1) / 6.0)
    m_fc.foot_contact_prob = p_fc
    mc.save_canonical_motion_v3(m_fc, fc_npz)

    fc_blend = tmp_path / "foot_contact_ab.blend"
    fc_cfg = tmp_path / "foot_contact_ab.json"
    fc_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_fc_base",
                    "action": "ci_fc_base",
                    "npz": str(real_gem_leap_npz),
                    "target_frames": 40,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:sagittal_cleave",
                    "front_hand": "R",
                    "plant_both_feet": False,
                    "use_foot_contact_grounding": False,
                    "quality_gate": "vertical_cleave",
                },
                {
                    "tag": "ci_fc_real_guided",
                    "action": "ci_fc_real_guided",
                    "npz": str(real_gem_leap_npz),
                    "target_frames": 40,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:sagittal_cleave",
                    "front_hand": "R",
                    "plant_both_feet": False,
                    "use_foot_contact_grounding": True,
                    "quality_gate": "vertical_cleave",
                },
                {
                    "tag": "ci_fc_naive_plant",
                    "action": "ci_fc_naive_plant",
                    "npz": str(fc_npz),
                    "target_frames": 40,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:sagittal_cleave",
                    "front_hand": "R",
                    "plant_both_feet": True,
                    "use_foot_contact_grounding": False,
                    "quality_gate": "vertical_cleave",
                },
                {
                    "tag": "ci_fc_guided",
                    "action": "ci_fc_guided",
                    "npz": str(fc_npz),
                    "target_frames": 40,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:sagittal_cleave",
                    "front_hand": "R",
                    "plant_both_feet": False,
                    "use_foot_contact_grounding": True,
                    "quality_gate": "vertical_cleave",
                },
                {
                    "tag": "ci_fc_degrade",
                    "action": "ci_fc_degrade",
                    "npz": str(nofc_npz),
                    "target_frames": 40,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:sagittal_cleave",
                    "front_hand": "R",
                    "plant_both_feet": False,
                    "use_foot_contact_grounding": True,
                    "quality_gate": "vertical_cleave",
                },
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    eval_fc = tmp_path / "eval_fc"
    fc_proc = _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(fc_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(canonical_profile),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--blend-out",
            str(fc_blend),
            "--save",
            "--eval-dir",
            str(eval_fc),
            "--tag",
            "ci_fc",
        ],
    )
    assert "degrading to legacy grounding" in fc_proc.stdout

    sc_fc_base = json.loads((eval_fc / "ci_fc_ci_fc_base_scorecard.json").read_text(encoding="utf-8"))
    sc_fc_real_guided = json.loads((eval_fc / "ci_fc_ci_fc_real_guided_scorecard.json").read_text(encoding="utf-8"))
    sc_fc_naive_plant = json.loads((eval_fc / "ci_fc_ci_fc_naive_plant_scorecard.json").read_text(encoding="utf-8"))
    sc_fc_guided = json.loads((eval_fc / "ci_fc_ci_fc_guided_scorecard.json").read_text(encoding="utf-8"))
    sc_fc_degrade = json.loads((eval_fc / "ci_fc_ci_fc_degrade_scorecard.json").read_text(encoding="utf-8"))

    # Baseline reproduces GEM-SOMA Leap Slam landing/stance penetration (< -2.0 cm)
    assert sc_fc_base["biomechanics"]["min_sole_cm"] < -2.0
    # Flat-planted feet pass the Motion Quality Gate floor check cleanly (>= -0.5 cm).
    # Contact-guided grounding eliminates ankle crouch/landing penetration (verified below via
    # `air_res[...]["min_min_sole_m"] >= -0.02`) and must not worsen overall `min_sole_cm`.
    assert sc_fc_naive_plant["biomechanics"]["min_sole_cm"] >= -0.5
    assert sc_fc_real_guided["biomechanics"]["min_sole_cm"] >= sc_fc_base["biomechanics"]["min_sole_cm"] - 0.2
    assert sc_fc_guided["biomechanics"]["min_sole_cm"] > sc_fc_base["biomechanics"]["min_sole_cm"]
    # Graceful degradation without foot_contact_prob matches legacy baseline min_sole_cm
    assert sc_fc_degrade["biomechanics"]["min_sole_cm"] == pytest.approx(
        sc_fc_base["biomechanics"]["min_sole_cm"], abs=0.2
    )

    # Also verify REV-1 (asymmetric w_L=1, w_R=0 never pushes swing foot below floor) & REV-4 (QUATERNION safety)
    probe_edge_script = tmp_path / "probe_fc_edges.py"
    probe_edge_script.write_text(
        f"""
import math, sys
import bpy
from mathutils import Euler, Vector
sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base

profile = base.load_rig_profile({str(canonical_profile)!r})
arm = base.resolve_armature(profile)
sole_offsets = base.measure_rest_sole_offsets(arm, profile.footwear_meshes, def_bones=profile.def_bones)
mw = arm.matrix_world

# Case A (REV-1): Elevated + tilted pelvis with asymmetric w_L=1.0, w_R=0.0 -> swing foot R must not penetrate floor
base.reset_all_ctrl_bones(arm)
pb_h = arm.pose.bones["CTRL-hips"]
cur_hp = (mw @ pb_h.head).copy()
cur_hR = (mw @ pb_h.matrix).to_3x3()
from mathutils import Matrix
base.set_pose_bone_world_transform(
    arm,
    pb_h,
    cur_hp + Vector((0.0, 0.0, 0.07)),
    Matrix.Rotation(math.radians(-20.0), 3, "Y") @ cur_hR,
)
bpy.context.view_layer.update()
sole_l_pre = (mw @ arm.pose.bones["DEF-foot.L"].head).z - sole_offsets["L"]
sole_r_pre = (mw @ arm.pose.bones["DEF-foot.R"].head).z - sole_offsets["R"]
assert sole_l_pre > 0.05 and sole_r_pre > 0.02, f"Unexpected pre soles: L={{sole_l_pre}}, R={{sole_r_pre}}"
base.ground_feet_weighted_2bone_ik(arm, sole_offsets, w_left=1.0, w_right=0.0, floor_z=0.002)
sole_l_post = (mw @ arm.pose.bones["DEF-foot.L"].head).z - sole_offsets["L"]
sole_r_post = (mw @ arm.pose.bones["DEF-foot.R"].head).z - sole_offsets["R"]
assert abs(sole_l_post - 0.002) < 0.005, f"Grounded L foot off floor: {{sole_l_post}}"
assert sole_r_post >= 0.0, f"Swing foot R penetrated floor after asymmetric hip drop: {{sole_r_post}}"

# Case B (REV-4): QUATERNION-mode leg bones with small w_left=0.01 must not snap into floor
base.reset_all_ctrl_bones(arm)
for bn in ("CTRL-thigh.L", "CTRL-shin.L", "CTRL-foot.L", "CTRL-toe.L"):
    pb = arm.pose.bones[bn]
    pb.rotation_mode = "QUATERNION"
arm.pose.bones["CTRL-thigh.L"].rotation_quaternion = Euler((math.radians(-30.0), 0.0, 0.0), "XYZ").to_quaternion()
arm.pose.bones["CTRL-shin.L"].rotation_quaternion = Euler((math.radians(30.0), 0.0, 0.0), "XYZ").to_quaternion()
bpy.context.view_layer.update()
sole_q_pre = (mw @ arm.pose.bones["DEF-foot.L"].head).z - sole_offsets["L"]
base.ground_feet_weighted_2bone_ik(arm, sole_offsets, w_left=0.01, w_right=0.0, floor_z=0.002)
sole_q_post = (mw @ arm.pose.bones["DEF-foot.L"].head).z - sole_offsets["L"]
assert abs(sole_q_post - sole_q_pre) < 0.015, f"QUATERNION pose snapped at w=0.01: {{sole_q_pre}} -> {{sole_q_post}}"
assert arm.pose.bones["CTRL-thigh.L"].rotation_mode == "QUATERNION"
assert arm.pose.bones["CTRL-toe.L"].rotation_mode == "QUATERNION"
print("FC_EDGE_PROBES_OK=1")
""",
        encoding="utf-8",
    )
    edge_proc = _run_blender(blender_bin, [str(test_rig), "--python", str(probe_edge_script)])
    assert "FC_EDGE_PROBES_OK=1" in edge_proc.stdout

    # Case C (REV-2 + R2-1): use_foot_contact_grounding + use_video_jump preserves jump_lift even on
    # frames where unlifted 3D soles are below floor_z (e.g. f01 crouch penetration)
    fc_jump_npz = tmp_path / "leap_slam_gem_fc_jump_v3.npz"
    m_fcj = mc.load_canonical_motion(fc_npz)
    m_fcj.jump_z_m = np.full(m_fcj.num_frames, 0.20, dtype=np.float64)
    mc.save_canonical_motion_v3(m_fcj, fc_jump_npz)
    fc_jump_cfg = tmp_path / "fc_jump_combo.json"
    fc_jump_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_fc_no_vjump",
                    "action": "ci_fc_no_vjump",
                    "npz": str(fc_jump_npz),
                    "target_frames": 20,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:sagittal_cleave",
                    "front_hand": "R",
                    "use_foot_contact_grounding": True,
                    "use_video_jump": False,
                    "quality_gate": "vertical_cleave",
                },
                {
                    "tag": "ci_fc_with_vjump",
                    "action": "ci_fc_with_vjump",
                    "npz": str(fc_jump_npz),
                    "target_frames": 20,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:sagittal_cleave",
                    "front_hand": "R",
                    "use_foot_contact_grounding": True,
                    "use_video_jump": True,
                    "jump_scale": 1.0,
                    "quality_gate": "vertical_cleave",
                },
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    fc_jump_blend = tmp_path / "fc_jump_combo.blend"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(fc_jump_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(canonical_profile),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--blend-out",
            str(fc_jump_blend),
            "--save",
            "--eval-dir",
            str(tmp_path / "eval_fc_jump"),
            "--tag",
            "ci_fcj",
        ],
    )
    probe_vjump = tmp_path / "probe_fc_vjump.py"
    probe_vjump.write_text(
        f"""
import sys
import bpy
sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base

profile = base.load_rig_profile({str(canonical_profile)!r})
arm = base.resolve_armature(profile)
scene = bpy.context.scene
mw = arm.matrix_world
sole_offsets = base.measure_rest_sole_offsets(arm, profile.footwear_meshes, def_bones=profile.def_bones)
hips_z = {{}}
sole_r_f1 = {{}}
for an in ("ci_fc_no_vjump", "ci_fc_with_vjump"):
    act = bpy.data.actions[an]
    arm.animation_data.use_nla = False
    arm.animation_data.action = act
    if act.slots:
        arm.animation_data.action_slot = act.slots[0]
    scene.frame_set(1)
    bpy.context.view_layer.update()
    sole_r_f1[an] = (mw @ arm.pose.bones["DEF-foot.R"].head).z - sole_offsets["R"]
    scene.frame_set(18)
    bpy.context.view_layer.update()
    hips_z[an] = (mw @ arm.pose.bones["DEF-hips"].head).z
assert hips_z["ci_fc_with_vjump"] > hips_z["ci_fc_no_vjump"] + 0.12, f"jump_lift cancelled: {{hips_z}}"
# On f01 with pose-invariant leg length, +20 cm jump_lift puts true post-lift sole at ~+16.2 cm (unpinned).
# If unlifted penetration falsely triggered floor-plant IK before hoisting, sole_r would jump to ~+20.2 cm!
assert 0.04 < sole_r_f1["ci_fc_with_vjump"] < 0.19, f"f01 unlifted penetration falsely floor-planted before jump_lift: {{sole_r_f1}}"
print("FC_VJUMP_OK=1")
""",
        encoding="utf-8",
    )
    vj_proc = _run_blender(blender_bin, [str(fc_jump_blend), "--python", str(probe_vjump)])
    assert "FC_VJUMP_OK=1" in vj_proc.stdout

    # Verify airborne sole lift is preserved on BOTH real Colab L4 GEM-X (`ci_fc_real_guided`) AND
    # synthetic ramp (`ci_fc_guided`), including sustained mid-air apex height (unlike naive plant_both_feet)
    probe_air_script = tmp_path / "probe_fc_airborne.py"
    probe_air_script.write_text(
        f"""
import json, statistics, sys
import bpy
sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base

profile = base.load_rig_profile({str(canonical_profile)!r})
arm = base.resolve_armature(profile)
sole_offsets = base.measure_rest_sole_offsets(arm, profile.footwear_meshes, def_bones=profile.def_bones)
scene = bpy.context.scene
mw = arm.matrix_world
res = {{}}
for act_name in ("ci_fc_base", "ci_fc_real_guided", "ci_fc_naive_plant", "ci_fc_guided"):
    act = bpy.data.actions[act_name]
    arm.animation_data.use_nla = False
    arm.animation_data.action = act
    if act.slots:
        arm.animation_data.action_slot = act.slots[0]
    f0, f1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
    mins = []
    for fr in range(f0, f1 + 1):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        zl = (mw @ arm.pose.bones["DEF-foot.L"].head).z - sole_offsets["L"]
        zr = (mw @ arm.pose.bones["DEF-foot.R"].head).z - sole_offsets["R"]
        mins.append(min(zl, zr))
    # Sustained mid-air apex window on 40-frame Leap Slam (src f24..f65 -> output f9..f23)
    apex_slice = mins[8:23]
    res[act_name] = {{
        "max_min_sole_m": max(mins),
        "min_min_sole_m": min(mins),
        "apex_med_min_sole_m": statistics.median(apex_slice),
    }}
print("FC_AIR_PROBE=" + json.dumps(res))
""",
        encoding="utf-8",
    )
    air_proc = _run_blender(blender_bin, [str(fc_blend), "--python", str(probe_air_script)])
    air_line = [ln for ln in air_proc.stdout.splitlines() if ln.startswith("FC_AIR_PROBE=")][0]
    air_res = json.loads(air_line.split("=", 1)[1])
    # Naive plant_both_feet pins the entire jump near floor (~0.2 cm), while both real & synthetic
    # contact-guided grounding eliminate crouch penetration AND preserve sustained mid-air apex lift!
    assert air_res["ci_fc_base"]["min_min_sole_m"] < -0.02
    assert air_res["ci_fc_naive_plant"]["max_min_sole_m"] < 0.02
    assert air_res["ci_fc_naive_plant"]["apex_med_min_sole_m"] < 0.02
    assert air_res["ci_fc_guided"]["max_min_sole_m"] >= 0.06
    assert air_res["ci_fc_guided"]["min_min_sole_m"] >= -0.02
    assert air_res["ci_fc_real_guided"]["min_min_sole_m"] >= -0.02
    assert air_res["ci_fc_real_guided"]["max_min_sole_m"] >= 0.12
    assert air_res["ci_fc_real_guided"]["max_min_sole_m"] >= air_res["ci_fc_base"]["max_min_sole_m"] - 0.01
    assert air_res["ci_fc_real_guided"]["apex_med_min_sole_m"] >= air_res["ci_fc_base"]["apex_med_min_sole_m"] - 0.01


def test_headless_blender_testrig54_byorig64_superset_contract(tmp_path: Path) -> None:
    """Verify TestRig54 (`generate_test_rig.py`) is a contract-compatible subset of BYORig64.

    Enforces `#42` Slice 2 (`D-1`, `D-2`, `D-3`, `D-5`, `D-9`):
      - All 54 `DEF-*` bone names and `(bone, parent)` edges (incl. `DEF-weapon_root -> DEF-spine.001`)
        are an exact subset of BYORig64's 64-bone `DEF-*` hierarchy (zero non-DEF deform bones),
        and match loaded `testrig54_staff.example.json` (`ctrl_bones`, `def_bones`, `weapon_spec`, no auto-clavicle).
      - `MCH-grip.L/R` carry `LOCAL` `LIMIT_LOCATION` rail constraints (`X=0, Z=0`), with `MCH-grip.L`
        rest-offset-compensated (`[min_m - grip_l_rest_offset_y, max_m - grip_l_rest_offset_y]`) so BOTH
        grips clamp symmetrically to `weapon_spec.rail_bounds_y` in `CTRL-weapon` space (including unclipped
        rear grip `s_L = -0.82 m`, closing `#45`), and custom/unarmed `RigProfile` configs drive rig generation.
      - Limb local `+Z` axis alignment matches BYORig64 (`thigh/shin` -> `-Y`, `upper_arm/forearm/hand`
        -> `+Y`, `clavicle/foot/toe` -> `+Z`) on both `DEF-*` and `CTRL-*`.
      - 45-degree A-pose rest geometry with 5–10° posterior elbow micro-bend, signed non-identity (~45°)
        `compute_rest_alignment()` T-pose → A-pose calibration on `CTRL-upper_arm/forearm/hand` (neutral on
        `CTRL-clavicle`), and all 30 finger bones (`thumb`..`pinky` × `01..03` × `L/R`) aligned to 45° hand-local
        `+Y` (distal) and explicit dorsal `+Z` rolls on both `DEF-*` and `CTRL-*` (`#63`).
      - Pure-LBS Armature modifiers (`arm_mod.object == arm`, `use_deform_preserve_volume is False`,
        max weights <= 4).
      - `HAND_PRESETS` grip measurement matches palm-down BYORig64 hand-local frame and
        `ground_feet_weighted_2bone_ik()` preserves knee-forward placement AND axial twist polarity
        (w=0.5 & w=1.0) on both BYORig64-aligned rolls and a synthetic flipped (`+pi` on thigh/shin/foot) rig.
    """
    blender_bin = _resolve_blender()
    test_rig = tmp_path / "test_rig_superset.blend"
    rig_profile = REPO_ROOT / "configs" / "examples" / "rig_profiles" / "testrig54_staff.example.json"

    # Issue #61: generate_test_rig.py must fail closed when --rig-profile is omitted (zero examples/ default)
    missing_prof_proc = subprocess.run(
        [
            blender_bin,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--out",
            str(tmp_path / "should_not_exist.blend"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert missing_prof_proc.returncode != 0
    assert "--rig-profile" in (missing_prof_proc.stdout + missing_prof_proc.stderr)
    assert not (tmp_path / "should_not_exist.blend").exists()

    # Issue #61 P2-1: whitespace-only --rig-profile fails closed with ValueError and creates no output .blend
    blank_prof_out = tmp_path / "should_not_exist_blank.blend"
    blank_prof_proc = subprocess.run(
        [
            blender_bin,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--rig-profile",
            "   ",
            "--out",
            str(blank_prof_out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert blank_prof_proc.returncode != 0
    assert "ValueError" in (blank_prof_proc.stdout + blank_prof_proc.stderr)
    assert not blank_prof_out.exists()

    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--rig-profile",
            str(rig_profile),
            "--out",
            str(test_rig),
        ],
    )
    assert test_rig.is_file()

    audit_script = tmp_path / "audit_testrig54_superset.py"
    audit_script.write_text(
        f"""
import math, sys
import bpy
from mathutils import Vector
sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base

profile = base.load_rig_profile({str(rig_profile)!r})
arm = base.resolve_armature(profile)
mw = arm.matrix_world
R_mw = mw.to_3x3()

# 1. Exact 54-DEF-bone names & (bone, parent) edges match BYORig64 subset 1:1 & agree with RigProfile (D-1, D-9)
expected_def_parents = {{
    "DEF-root": None,
    "DEF-hips": "DEF-root",
    "DEF-spine.001": "DEF-hips",
    "DEF-spine.002": "DEF-spine.001",
    "DEF-spine.003": "DEF-spine.002",
    "DEF-neck": "DEF-spine.003",
    "DEF-head": "DEF-neck",
    "DEF-weapon_root": "DEF-spine.001",
}}
for side in ("L", "R"):
    expected_def_parents.update({{
        f"DEF-thigh.{{side}}": "DEF-hips",
        f"DEF-shin.{{side}}": f"DEF-thigh.{{side}}",
        f"DEF-foot.{{side}}": f"DEF-shin.{{side}}",
        f"DEF-toe.{{side}}": f"DEF-foot.{{side}}",
        f"DEF-clavicle.{{side}}": "DEF-spine.003",
        f"DEF-upper_arm.{{side}}": f"DEF-clavicle.{{side}}",
        f"DEF-forearm.{{side}}": f"DEF-upper_arm.{{side}}",
        f"DEF-hand.{{side}}": f"DEF-forearm.{{side}}",
    }})
    for fn in ("thumb", "index", "middle", "ring", "pinky"):
        expected_def_parents[f"DEF-{{fn}}.01.{{side}}"] = f"DEF-hand.{{side}}"
        expected_def_parents[f"DEF-{{fn}}.02.{{side}}"] = f"DEF-{{fn}}.01.{{side}}"
        expected_def_parents[f"DEF-{{fn}}.03.{{side}}"] = f"DEF-{{fn}}.02.{{side}}"

deform_bones = [b for b in arm.data.bones if b.use_deform]
assert len(deform_bones) == 54, f"Expected 54 DEF bones, got {{len(deform_bones)}}"
actual_def_parents = {{b.name: (b.parent.name if b.parent else None) for b in deform_bones}}
assert actual_def_parents == expected_def_parents, f"DEF tree drift: {{actual_def_parents}}"
assert all(b.name.startswith("DEF-") for b in deform_bones), "Non-DEF deform bone leaked"

# Cross-check live TestRig54 armature directly against loaded testrig54_staff.example.json
ws = profile.weapon_spec
assert ws.enabled is True
assert ws.rail_bounds_y is not None
assert actual_def_parents[ws.weapon_socket] == ws.parent_bone
all_bone_names = set(arm.data.bones.keys())
assert profile.root_ctrl in all_bone_names
assert profile.ctrl_bones is not None and profile.def_bones is not None
for k, bn in profile.ctrl_bones.items():
    assert bn in all_bone_names, f"ctrl_bones[{{k!r}}]={{bn!r}} missing on TestRig54"
for k, bn in profile.def_bones.items():
    assert bn in actual_def_parents, f"def_bones[{{k!r}}]={{bn!r}} missing from TestRig54 DEF tree"
for wk in ("ctrl_weapon_bone", "mch_grip_r_bone", "mch_grip_l_bone"):
    wbn = getattr(ws, wk)
    assert wbn in all_bone_names, f"weapon_spec.{{wk}}={{wbn!r}} missing on TestRig54"
assert profile.clavicle_auto_bones is None
assert "MCH-clavicle_auto.L" not in all_bone_names and "MCH-clavicle_auto.R" not in all_bone_names

# 2. Weapon rail LOCAL LIMIT_LOCATION constraint on MCH-grip.L/R — rest-offset-compensated symmetric rail_bounds_y (#45)
rail_min_m, rail_max_m = ws.rail_bounds_y
ctrl_w_rest_inv = arm.data.bones[ws.ctrl_weapon_bone].matrix_local.inverted()
grip_specs = (
    (ws.mch_grip_r_bone, 0.0),
    (ws.mch_grip_l_bone, ws.grip_l_rest_offset_y),
)
for mch_bn, rest_off_y in grip_specs:
    pb = arm.pose.bones[mch_bn]
    lims = [c for c in pb.constraints if c.type == "LIMIT_LOCATION"]
    assert len(lims) == 1, f"Expected 1 LIMIT_LOCATION on {{mch_bn}}, got {{len(lims)}}"
    c = lims[0]
    assert c.owner_space == "LOCAL"
    assert c.use_min_x and c.use_max_x and abs(c.min_x) < 1e-6 and abs(c.max_x) < 1e-6
    assert c.use_min_z and c.use_max_z and abs(c.min_z) < 1e-6 and abs(c.max_z) < 1e-6
    assert c.use_min_y and c.use_max_y
    exp_loc_min, exp_loc_max = ws.grip_local_y_bounds(rest_off_y)
    assert abs(c.min_y - exp_loc_min) < 1e-4, f"{{mch_bn}} min_y={{c.min_y}} != {{exp_loc_min}}"
    assert abs(c.max_y - exp_loc_max) < 1e-4, f"{{mch_bn}} max_y={{c.max_y}} != {{exp_loc_max}}"

    # Empirical clamp check in CTRL-weapon space on both +Y and -Y overflow with off-rail X/Z
    for probe_loc, exp_w_y in (
        (Vector((0.25, +2.00, -0.30)), rail_max_m),
        (Vector((-0.25, -2.00, +0.30)), rail_min_m),
    ):
        pb.location = probe_loc
        bpy.context.view_layer.update()
        eval_in_weapon = (ctrl_w_rest_inv @ pb.matrix).to_translation()
        assert abs(eval_in_weapon.x) < 1e-4 and abs(eval_in_weapon.z) < 1e-4, (
            f"{{mch_bn}} leaked off-rail X/Z in CTRL-weapon space: {{eval_in_weapon}}"
        )
        assert abs(eval_in_weapon.y - exp_w_y) < 1e-4, (
            f"{{mch_bn}} CTRL-weapon Y not clamped to {{exp_w_y}}: {{eval_in_weapon}}"
        )
    pb.location = Vector((0.0, 0.0, 0.0))

# Issue #45 regression probe: rear grip s_L = -0.82 m must NOT be clipped to -0.683 m
pb_gl = arm.pose.bones[ws.mch_grip_l_bone]
pb_gl.location = Vector((0.0, -0.82 - ws.grip_l_rest_offset_y, 0.0))
bpy.context.view_layer.update()
rear_in_weapon = (ctrl_w_rest_inv @ pb_gl.matrix).to_translation()
assert abs(rear_in_weapon.y - (-0.82)) < 1e-4, (
    f"MCH-grip.L rear grip s_L=-0.82 m was clipped: {{rear_in_weapon}}"
)
pb_gl.location = Vector((0.0, 0.0, 0.0))
bpy.context.view_layer.update()

# 3. Limb local +Z axis alignment matches BYORig64 on both DEF-* and CTRL-* (D-3)
expected_z_axes = {{
    "thigh": Vector((0.0, -1.0, 0.0)),
    "shin": Vector((0.0, -1.0, 0.0)),
    "foot": Vector((0.0, 0.0, 1.0)),
    "toe": Vector((0.0, 0.0, 1.0)),
    "clavicle": Vector((0.0, 0.0, 1.0)),
    "upper_arm": Vector((0.0, 1.0, 0.0)),
    "forearm": Vector((0.0, 1.0, 0.0)),
    "hand": Vector((0.0, 1.0, 0.0)),
}}
for seg, exp_z in expected_z_axes.items():
    for side in ("L", "R"):
        for pref in ("DEF-", "CTRL-"):
            bn = f"{{pref}}{{seg}}.{{side}}"
            rot_w = R_mw @ arm.data.bones[bn].matrix_local.to_3x3()
            y_w = rot_w.col[1].normalized()
            z_w = rot_w.col[2].normalized()
            exp_orth = (exp_z - y_w * exp_z.dot(y_w)).normalized()
            dot_z = z_w.dot(exp_orth)
            assert dot_z > 0.999, f"{{bn}} local +Z {{tuple(round(v, 3) for v in z_w)}} != {{tuple(round(v, 3) for v in exp_orth)}} (dot={{dot_z:.4f}})"

# 3b. 45-deg A-pose arm & 30-finger geometry + signed T-pose -> A-pose compute_rest_alignment contract (#63)
M_align = base.compute_rest_alignment(arm, profile=profile)
apose_cos = math.cos(math.radians(45.0))
apose_sin = math.sin(math.radians(45.0))
for side, sx in (("L", +1.0), ("R", -1.0)):
    clav_b = arm.data.bones[f"CTRL-clavicle.{{side}}"]
    u_b = arm.data.bones[f"CTRL-upper_arm.{{side}}"]
    f_b = arm.data.bones[f"CTRL-forearm.{{side}}"]
    h_b = arm.data.bones[f"CTRL-hand.{{side}}"]
    u_dir = (R_mw @ (u_b.tail_local - u_b.head_local)).normalized()
    f_dir = (R_mw @ (f_b.tail_local - f_b.head_local)).normalized()
    h_dir = (R_mw @ (h_b.tail_local - h_b.head_local)).normalized()
    for seg_nm, d_vec in (("upper_arm", u_dir), ("forearm", f_dir), ("hand", h_dir)):
        xz_drop_deg = math.degrees(math.atan2(-d_vec.z, sx * d_vec.x))
        pitch_3d_deg = math.degrees(math.asin(max(-1.0, min(1.0, -d_vec.z))))
        assert abs(xz_drop_deg - 45.0) < 0.5, f"{{seg_nm}}.{{side}} A-pose XZ drop={{xz_drop_deg:.2f}} deg != 45.0"
        assert abs(pitch_3d_deg - 45.0) < 0.5, f"{{seg_nm}}.{{side}} A-pose 3D pitch={{pitch_3d_deg:.2f}} deg != 45.0"
    assert abs(h_dir.y) < 1e-4, f"hand.{{side}} unexpectedly swept out of XZ plane: {{h_dir}}"
    elbow_bend_deg = math.degrees(u_dir.angle(f_dir))
    assert 5.0 <= elbow_bend_deg <= 10.0, f"elbow.{{side}} micro-bend={{elbow_bend_deg:.2f}} deg outside [5, 10]"
    assert u_b.tail_local.y > u_b.head_local.y + 0.01, f"elbow.{{side}} not bent posteriorly (+Y)"

    t_dir_expected = Vector((sx, 0.0, 0.0))
    for seg_nm, ctrl_b, d_vec in (("upper_arm", u_b, u_dir), ("forearm", f_b, f_dir), ("hand", h_b, h_dir)):
        def_b = arm.data.bones[f"DEF-{{seg_nm}}.{{side}}"]
        R_ctrl_rest = (mw @ ctrl_b.matrix_local).to_3x3()
        R_def_rest = (mw @ def_b.matrix_local).to_3x3()
        assert (R_ctrl_rest.transposed() @ R_def_rest).to_quaternion().angle < 1e-5, (
            f"CTRL/DEF rest rotation mismatch on {{seg_nm}}.{{side}}"
        )
        M_seg = M_align[f"CTRL-{{seg_nm}}.{{side}}"]
        R_delta = M_seg @ R_ctrl_rest.transposed()
        cal_deg = math.degrees(R_delta.to_quaternion().angle)
        assert 40.0 <= cal_deg <= 50.0, f"CTRL-{{seg_nm}}.{{side}} T->A calibration={{cal_deg:.2f}} deg != ~45"
        # Signed T-pose mapping guard (P1-1): catches inverted-transpose bugs that preserve unsigned cal_deg
        assert M_seg.col[1].normalized().dot(t_dir_expected) > 0.999, (
            f"CTRL-{{seg_nm}}.{{side}} M_align col[1] {{tuple(round(v, 3) for v in M_seg.col[1])}} != T-pose {{t_dir_expected}}"
        )
        assert (R_delta @ d_vec).normalized().dot(t_dir_expected) > 0.999, (
            f"CTRL-{{seg_nm}}.{{side}} R_delta @ d_vec failed signed T-pose mapping"
        )
    R_clav_rest = (mw @ clav_b.matrix_local).to_3x3()
    R_clav_delta = M_align[f"CTRL-clavicle.{{side}}"] @ R_clav_rest.transposed()
    clav_cal_deg = math.degrees(R_clav_delta.to_quaternion().angle)
    assert clav_cal_deg < 1e-3, f"CTRL-clavicle.{{side}} calibration must stay neutral, got {{clav_cal_deg:.4f}} deg"

    # P1-3: all 30 finger bones (incl. thumb.01..03) align to 45-deg hand_fwd (+Y) and explicit dorsal (+Z) on DEF-* & CTRL-*
    exp_finger_fwd = Vector((sx * apose_cos, 0.0, -apose_sin))
    exp_finger_dorsal = Vector((sx * apose_sin, 0.0, apose_cos))
    for fn in ("thumb", "index", "middle", "ring", "pinky"):
        for seg in ("01", "02", "03"):
            for pref in ("DEF-", "CTRL-"):
                fbn = f"{{pref}}{{fn}}.{{seg}}.{{side}}"
                frot = R_mw @ arm.data.bones[fbn].matrix_local.to_3x3()
                assert frot.col[1].normalized().dot(exp_finger_fwd) > 0.999, (
                    f"{{fbn}} distal +Y {{tuple(round(v, 3) for v in frot.col[1])}} != {{exp_finger_fwd}}"
                )
                assert frot.col[2].normalized().dot(exp_finger_dorsal) > 0.999, (
                    f"{{fbn}} dorsal +Z {{tuple(round(v, 3) for v in frot.col[2])}} != {{exp_finger_dorsal}}"
                )

# 4. Pure-LBS Armature modifier invariant (D-5)
skinned_meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.parent == arm]
assert len(skinned_meshes) >= 2
for mo in skinned_meshes:
    arm_mods = [m for m in mo.modifiers if m.type == "ARMATURE"]
    assert len(arm_mods) == 1
    assert arm_mods[0].object == arm, f"{{mo.name}} Armature modifier target mismatch"
    assert arm_mods[0].use_deform_preserve_volume is False, f"{{mo.name}} preserve_volume not False"
    max_w = max((len(v.groups) for v in mo.data.vertices), default=0)
    assert max_w <= 4, f"{{mo.name}} exceeds Pure-LBS 4 weights/vert: {{max_w}}"

# 5. Grip curl compatibility (matches palm-down BYORig64 hand-local frame: palm_n ~= -X_L / +X_R, weapon_ax ~= -Z)
for side, exp_palm_x in (("R", +1.0), ("L", -1.0)):
    gd = base.measure_curled_grip_data(arm, side, grip_radius_m=ws.grip_radius_m)
    assert gd["grip_ctr_loc"].length > 0.01
    palm_dot = gd["true_palm_n_loc"].normalized().dot(Vector((exp_palm_x, 0.0, 0.0)))
    weapon_dot = gd["weapon_ax_loc"].normalized().dot(Vector((0.0, 0.0, -1.0)))
    assert palm_dot > 0.90, f"{{side}} curled palm not aligned with palm-down BYORig64 hand local {{exp_palm_x:+.0f}}X: {{gd['true_palm_n_loc']}}"
    assert weapon_dot > 0.85, f"{{side}} weapon grip axis not aligned with palm-down BYORig64 hand local -Z: {{gd['weapon_ax_loc']}}"

# 6. Leg IK grounding + axial twist polarity check (w=0.5 partial slerp & w=1.0 full) on BOTH BYORig64 rolls and +pi flipped thigh/shin/foot
sole_offsets = base.measure_rest_sole_offsets(arm, profile.footwear_meshes, def_bones=profile.def_bones)
def _verify_leg_ik_on_current_rolls(tag: str, z_sign: float) -> None:
    for w_g in (0.5, 1.0):
        base.reset_all_ctrl_bones(arm)
        pb_h = arm.pose.bones["CTRL-hips"]
        cur_hp = (mw @ pb_h.head).copy()
        cur_hR = (mw @ pb_h.matrix).to_3x3()
        base.set_pose_bone_world_transform(arm, pb_h, cur_hp + Vector((0.0, 0.0, -0.06)), cur_hR)
        bpy.context.view_layer.update()
        sole_pre = {{
            s: (mw @ arm.pose.bones[f"DEF-foot.{{s}}"].head).z - sole_offsets[s]
            for s in ("L", "R")
        }}
        base.ground_feet_weighted_2bone_ik(arm, sole_offsets, w_left=w_g, w_right=w_g, floor_z=0.002)
        for side in ("L", "R"):
            sole_z = (mw @ arm.pose.bones[f"DEF-foot.{{side}}"].head).z - sole_offsets[side]
            knee_y = (mw @ arm.pose.bones[f"DEF-shin.{{side}}"].head).y
            hip_y = (mw @ arm.pose.bones[f"DEF-thigh.{{side}}"].head).y
            if w_g >= 0.99:
                assert abs(sole_z - 0.002) < 0.006, f"{{tag}} w={{w_g}} {{side}} sole_z={{sole_z:.4f}}"
            else:
                assert sole_pre[side] + 0.002 < sole_z < 0.002, (
                    f"{{tag}} w={{w_g}} {{side}} partial slerp sole_z={{sole_z:.4f}} vs pre={{sole_pre[side]:.4f}}"
                )
            assert knee_y < hip_y - 0.01, f"{{tag}} w={{w_g}} {{side}} knee bent backward: knee_y={{knee_y:.4f}} vs hip_y={{hip_y:.4f}}"

            # Axial twist polarity guard: catches 180° flips around bone +Y that head/tail positions alone miss
            for seg, ref_world_z in (("thigh", Vector((0.0, -1.0, 0.0))), ("shin", Vector((0.0, -1.0, 0.0))), ("foot", Vector((0.0, 0.0, 1.0)))):
                rm_p = (mw @ arm.pose.bones[f"DEF-{{seg}}.{{side}}"].matrix).to_3x3()
                y_p = rm_p.col[1].normalized()
                z_p = rm_p.col[2].normalized()
                exp_z_p = ((ref_world_z * z_sign) - y_p * (ref_world_z * z_sign).dot(y_p)).normalized()
                ax_dot = z_p.dot(exp_z_p)
                assert ax_dot > 0.90, f"{{tag}} w={{w_g}} DEF-{{seg}}.{{side}} axial twist flip detected (dot={{ax_dot:.3f}})"

_verify_leg_ik_on_current_rolls("byorig64_aligned", +1.0)

# Flip thigh/shin/foot roll by +pi (simulating heterogeneous non-BYORig rig) and verify knee-forward + zero 180° axial twist
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
for side in ("L", "R"):
    for seg in ("thigh", "shin", "foot"):
        for pref in ("CTRL-", "DEF-"):
            arm.data.edit_bones[f"{{pref}}{{seg}}.{{side}}"].roll += math.pi
bpy.ops.object.mode_set(mode="POSE")
_verify_leg_ik_on_current_rolls("flipped_pi_heterogeneous", -1.0)

# Issue #140: verify target rest-pose leg length (mean left/right thigh+shin) is 0.850 m (not 0.870 m hip-to-ankle height)
# and small rigs (0.3x -> 0.255 m) are NOT clamped to the 0.35 m source lower bound.
rig_leg_len = base.compute_rig_leg_length_m(arm, profile)
assert abs(rig_leg_len - 0.8501) < 0.002, f"Unexpected TestRig54 leg length: {{rig_leg_len}}"
arm.scale = (0.3, 0.3, 0.3)
bpy.context.view_layer.update()
small_rig_leg_len = base.compute_rig_leg_length_m(arm, profile)
assert abs(small_rig_leg_len - 0.2550) < 0.002, f"Small rig leg length was clamped or mismeasured: {{small_rig_leg_len}}"
arm.scale = (1.0, 1.0, 1.0)
bpy.context.view_layer.update()

print("SUPERSET_CONTRACT_OK=1")
""",
        encoding="utf-8",
    )
    proc = _run_blender(blender_bin, [str(test_rig), "--python", str(audit_script)])
    assert "SUPERSET_CONTRACT_OK=1" in proc.stdout

    # 7. Data-driven generate_test_rig.py verification: custom asymmetric weapon profile + unarmed profile (#49 Slice 1)
    base_prof_raw = json.loads(rig_profile.read_text(encoding="utf-8"))
    custom_prof_data = json.loads(json.dumps(base_prof_raw))
    custom_prof_data["name"] = "ci_asymmetric_polearm"
    custom_prof_data["character_mesh_prefix"] = "PolearmHero_"
    custom_prof_data["weapon_mesh_name"] = ""  # Exercises neutral fallback DEFAULT_WEAPON_MESH_NAME="Weapon_Prop"
    custom_prof_data["weapon_spec"] = {
        **base_prof_raw["weapon_spec"],
        "weapon_socket": "Weapon_Root",  # Non-DEF- custom socket verifies REV-1 COPY_TRANSFORMS wiring
        "length_m": 1.90,
        "grip_radius_m": 0.016,
        "grip_l_rest_offset_y": 0.50,
        "rail_bounds_y": [-0.35, 1.45],
    }
    custom_prof_path = tmp_path / "custom_polearm_profile.json"
    custom_prof_path.write_text(json.dumps(custom_prof_data, indent=2), encoding="utf-8")
    custom_rig = tmp_path / "custom_polearm_rig.blend"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--rig-profile",
            str(custom_prof_path),
            "--out",
            str(custom_rig),
        ],
    )
    assert custom_rig.is_file()

    # REV-1: invalid weapon_spec.parent_bone must fail closed (non-zero Blender exit)
    bad_parent_prof = json.loads(json.dumps(base_prof_raw))
    bad_parent_prof["weapon_spec"]["parent_bone"] = "DEF-nonexistent_spine"
    bad_parent_path = tmp_path / "bad_parent_profile.json"
    bad_parent_path.write_text(json.dumps(bad_parent_prof, indent=2), encoding="utf-8")
    bad_parent_proc = subprocess.run(
        [
            blender_bin,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--rig-profile",
            str(bad_parent_path),
            "--out",
            str(tmp_path / "should_not_exist.blend"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert bad_parent_proc.returncode != 0
    assert "DEF-nonexistent_spine" in (bad_parent_proc.stderr + bad_parent_proc.stdout)

    unarmed_prof_data = json.loads(json.dumps(base_prof_raw))
    unarmed_prof_data["name"] = "ci_unarmed"
    unarmed_prof_data["archetype"] = "biped_unarmed"
    unarmed_prof_data["weapon_mesh_name"] = ""
    unarmed_prof_data["weapon_spec"] = {"enabled": False}
    unarmed_prof_data["engine_contract"]["weapon_socket"] = ""
    unarmed_prof_path = tmp_path / "unarmed_profile.json"
    unarmed_prof_path.write_text(json.dumps(unarmed_prof_data, indent=2), encoding="utf-8")
    unarmed_rig = tmp_path / "unarmed_rig.blend"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--rig-profile",
            str(unarmed_prof_path),
            "--out",
            str(unarmed_rig),
        ],
    )
    assert unarmed_rig.is_file()

    custom_audit = tmp_path / "audit_custom_and_unarmed.py"
    custom_audit.write_text(
        f"""
import sys, bpy
from mathutils import Vector
sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base

# A. Custom asymmetric polearm rig
bpy.ops.wm.open_mainfile(filepath={str(custom_rig)!r})
prof = base.load_rig_profile({str(custom_prof_path)!r})
arm = base.resolve_armature(prof)
ws = prof.weapon_spec
assert ws.enabled and ws.rail_bounds_y == (-0.35, 1.45)
assert ws.weapon_socket == "Weapon_Root"

# REV-1: character_mesh_prefix honored & non-DEF weapon_socket wired with COPY_TRANSFORMS -> CTRL-weapon
assert "PolearmHero_ProxyBody" in bpy.data.objects
pb_sock = arm.pose.bones[ws.weapon_socket]
ct_cons = [c for c in pb_sock.constraints if c.type == "COPY_TRANSFORMS"]
assert len(ct_cons) == 1 and ct_cons[0].subtarget == ws.ctrl_weapon_bone, f"Missing COPY_TRANSFORMS on {{ws.weapon_socket}}"

ctrl_w_inv = arm.data.bones[ws.ctrl_weapon_bone].matrix_local.inverted()

# Verify rest head of MCH-grip.L sits at +0.50 m along CTRL-weapon Y
gl_rest_in_w = (ctrl_w_inv @ arm.data.bones[ws.mch_grip_l_bone].matrix_local).to_translation()
assert abs(gl_rest_in_w.y - 0.50) < 1e-4, f"Custom MCH-grip.L rest offset mismatch: {{gl_rest_in_w}}"

# Verify LOCAL bounds & CTRL-weapon space clamping for both grips
for mch_bn, off_y in ((ws.mch_grip_r_bone, 0.0), (ws.mch_grip_l_bone, ws.grip_l_rest_offset_y)):
    pb = arm.pose.bones[mch_bn]
    c = [x for x in pb.constraints if x.type == "LIMIT_LOCATION"][0]
    exp_lo, exp_hi = ws.grip_local_y_bounds(off_y)
    assert abs(c.min_y - exp_lo) < 1e-4 and abs(c.max_y - exp_hi) < 1e-4
    for dy, exp_wy in ((+3.0, 1.45), (-3.0, -0.35)):
        pb.location = Vector((0.0, dy, 0.0))
        bpy.context.view_layer.update()
        wy = (ctrl_w_inv @ pb.matrix).to_translation().y
        assert abs(wy - exp_wy) < 1e-4, f"{{mch_bn}} custom clamp got {{wy}} != {{exp_wy}}"
    pb.location = Vector((0.0, 0.0, 0.0))

# REV-1 / Issue #61 P2-2: empty weapon_mesh_name falls back to Weapon_Prop + WeaponProxyMat,
# and weapon cylinder is centered at rail_mid_y = (-0.35 + 1.45)/2 = +0.55 m so rail lies strictly inside cylinder
assert "Weapon_Prop" in bpy.data.objects, f"Expected fallback Weapon_Prop mesh, got {{sorted(bpy.data.objects.keys())}}"
assert "WeaponProxyMat" in bpy.data.materials, f"Expected WeaponProxyMat material, got {{sorted(bpy.data.materials.keys())}}"
w_obj = bpy.data.objects["Weapon_Prop"]
y_coords = [v.co.y for v in w_obj.data.vertices]
z_coords = [v.co.z for v in w_obj.data.vertices]
y_min, y_max = min(y_coords), max(y_coords)
w_len = y_max - y_min
w_diam = max(z_coords) - min(z_coords)
assert abs(w_len - 1.90) < 1e-3, f"Custom weapon length {{w_len}} != 1.90"
assert abs(w_diam - 0.032) < 1e-3, f"Custom weapon diameter {{w_diam}} != 0.032"
assert y_min <= -0.35 + 1e-3 and y_max >= 1.45 - 1e-3, f"Asymmetric rail outside weapon cylinder [{{y_min}}, {{y_max}}]"

# B. Unarmed rig (REV-2 / ART-1): 53 DEF bones, no weapon bones, and exact mesh set has zero weapon mesh
bpy.ops.wm.open_mainfile(filepath={str(unarmed_rig)!r})
u_prof = base.load_rig_profile({str(unarmed_prof_path)!r})
u_arm = base.resolve_armature(u_prof)
u_defs = [b.name for b in u_arm.data.bones if b.use_deform]
assert len(u_defs) == 53, f"Expected 53 DEF bones on unarmed rig, got {{len(u_defs)}}"
for absent_bn in ("DEF-weapon_root", "CTRL-weapon", "MCH-grip.R", "MCH-grip.L"):
    assert absent_bn not in u_arm.data.bones, f"Unarmed rig unexpectedly has {{absent_bn}}"
mesh_names = sorted(o.name for o in bpy.data.objects if o.type == "MESH")
assert mesh_names == ["Character_ProxyBody"], f"Unexpected meshes on unarmed rig: {{mesh_names}}"
assert "Weapon_Prop" not in bpy.data.objects
print("CUSTOM_AND_UNARMED_OK=1")
""",
        encoding="utf-8",
    )
    c_proc = _run_blender(blender_bin, ["--python", str(custom_audit)])
    assert "CUSTOM_AND_UNARMED_OK=1" in c_proc.stdout

    # C. End-to-end unarmed retarget + standalone validate_motion.py --contract unarmed (REV-2, REV-6, ART-1)
    sample_npz = REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"
    unarmed_cfg = tmp_path / "unarmed_action.json"
    unarmed_cfg.write_text(
        json.dumps(
            [
                {
                    "tag": "ci_unarmed_ik",
                    "action": "ci_unarmed_ik",
                    "npz": str(sample_npz),
                    "target_frames": 10,
                    "arm_mode": "ik-hand",
                    "quality_gate": "unarmed",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    unarmed_anim_blend = tmp_path / "unarmed_anim.blend"
    unarmed_eval_dir = tmp_path / "unarmed_eval"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(unarmed_cfg),
            "--blend-in",
            str(unarmed_rig),
            "--rig-profile",
            str(unarmed_prof_path),
            "--blend-out",
            str(unarmed_anim_blend),
            "--save",
            "--eval-dir",
            str(unarmed_eval_dir),
            "--tag",
            "ci_unarmed",
        ],
    )
    assert (unarmed_eval_dir / "ci_unarmed_ci_unarmed_ik_scorecard.json").is_file()

    val_unarmed_dir = tmp_path / "unarmed_val"
    _run_blender(
        blender_bin,
        [
            str(unarmed_anim_blend),
            "--python",
            str(SCRIPTS_LOCAL / "validate_motion.py"),
            "--",
            "--action",
            "ci_unarmed_ik",
            "--contract",
            "unarmed",
            "--rig-profile",
            str(unarmed_prof_path),
            "--out-dir",
            str(val_unarmed_dir),
            "--tag",
            "val_unarmed",
            "--no-render",
            "--no-strict",
        ],
    )
    val_sc_path = val_unarmed_dir / "val_unarmed_ci_unarmed_ik_scorecard.json"
    assert val_sc_path.is_file()
    val_sc = json.loads(val_sc_path.read_text(encoding="utf-8"))
    assert val_sc["action"] == "ci_unarmed_ik"
    assert val_sc["weapon_lock"]["pass"] is True


def test_headless_blender_clavicle_mode_contract(tmp_path: Path) -> None:
    """Verify declarative `clavicle_mode` (`rig_auto` | `ik_elevate` | `source_2dof`) end-to-end in Blender 5.2+

    Covers:
      - `TestRig54` (no `clavicle_auto_bones`, `CTRL-upper_arm` child of `CTRL-clavicle`)
      - Procedural `BYORig64`-topology auto-clavicle rig (`MCH-clavicle_auto.L/R` with `ClavicleAutoFollow`,
        `CTRL-clavicle` child of `MCH-clavicle_auto`, `CTRL-upper_arm` child of `CTRL-spine.003`)
      - Twist-free (`< 1°` axial twist despite `-59.6°` source collar twist), clamped 2-DOF swing
      - Post-IK counter-compensation on `MCH-clavicle_auto` + unmuted constraint invariant
      - No `CTRL-upper_arm` double-rotation under `arm_mode="fk"` on `TestRig54`
      - Contract-level fail-closed rejection of a legacy 20-joint clip even under default `clavicle_mode="rig_auto"`
      - Parity across both `retarget_motion.py` and `retarget_fbx.py`
    """
    if str(SCRIPTS_LOCAL) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_LOCAL))
    import numpy as np
    import motion_contract as mc

    blender_bin = _resolve_blender()
    base_profile_path = REPO_ROOT / "configs" / "examples" / "rig_profiles" / "testrig54_staff.example.json"
    source_profile = REPO_ROOT / "configs" / "source_profiles" / "mixamo_humanoid.json"
    sample_v3 = REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"
    assert sample_v3.is_file(), f"Missing bundled showcase sample: {sample_v3}"

    # 1. Generate TestRig54 and a procedural BYORig64-topology auto-clavicle rig
    rig54_blend = tmp_path / "rig54.blend"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--rig-profile",
            str(base_profile_path),
            "--out",
            str(rig54_blend),
        ],
    )

    rig_auto_blend = tmp_path / "rig_auto_clav.blend"
    build_auto_script = tmp_path / "build_auto_clav_rig.py"
    build_auto_script.write_text(
        f"""import bpy
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.data.edit_bones
for side in ("L", "R"):
    src = eb[f"CTRL-clavicle.{{side}}"]
    mch = eb.new(f"MCH-clavicle_auto.{{side}}")
    mch.head = src.head.copy()
    mch.tail = src.tail.copy()
    mch.roll = src.roll
    mch.use_deform = False
    mch.use_connect = False
    mch.parent = eb["CTRL-spine.003"]
    src.use_connect = False
    src.parent = mch
    ua = eb[f"CTRL-upper_arm.{{side}}"]
    ua.use_connect = False
    ua.parent = eb["CTRL-spine.003"]
bpy.ops.object.mode_set(mode="POSE")
for side in ("L", "R"):
    pb = arm.pose.bones[f"MCH-clavicle_auto.{{side}}"]
    c = pb.constraints.new("COPY_ROTATION")
    c.name = "ClavicleAutoFollow"
    c.target = arm
    c.subtarget = f"CTRL-upper_arm.{{side}}"
    c.target_space = "WORLD"
    c.owner_space = "WORLD"
    c.influence = 0.35
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.wm.save_as_mainfile(filepath={str(rig_auto_blend)!r})
print("AUTO_CLAV_RIG_READY=1")
""",
        encoding="utf-8",
    )
    proc_auto = _run_blender(blender_bin, [str(rig54_blend), "--python", str(build_auto_script)])
    assert "AUTO_CLAV_RIG_READY=1" in proc_auto.stdout

    prof_auto_data = json.loads(base_profile_path.read_text(encoding="utf-8"))
    prof_auto_data["clavicle_auto_bones"] = {"L": "MCH-clavicle_auto.L", "R": "MCH-clavicle_auto.R"}
    prof_auto_path = tmp_path / "profile_auto_clav.json"
    prof_auto_path.write_text(json.dumps(prof_auto_data, indent=2), encoding="utf-8")

    # 2. Build 22-joint CanonicalMotion v3 NPZ with known clavicle elevation (+28°), protraction (+24°),
    #    and severe spurious axial collar twist (-59.6°) + elevated hands for ik_elevate testing.
    lifted = mc.load_canonical_motion(sample_v3)
    T = 16
    rot_sub = lifted.joint_rot_world[:T].copy()
    pos_sub = lifted.joint_pos_world[:T].copy()
    tr_sub = lifted.root_transl[:T].copy()

    def _rot_aa_np(axis: tuple[float, float, float], deg: float) -> np.ndarray:
        ax = np.asarray(axis, dtype=np.float64)
        ax /= np.linalg.norm(ax)
        th = math.radians(deg)
        K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
        return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)

    # Convert desired Blender Z-up relative clavicle rotation back to canonical Y-up:
    # R_gv2bl maps Y-up -> Z-up; R_yup = R_gv2bl.T @ R_bl @ R_gv2bl.
    R_gv2bl = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    idx_sp3 = lifted.joint_index("spine.003")
    for side, sgn in (("L", +1.0), ("R", -1.0)):
        idx_c = lifted.joint_index(f"clavicle.{side}")
        # In Blender Z-up (+X left, -Y forward, +Z up):
        # elevation +28° around (-Y) * sgn, protraction +24° around (+Z) * (-sgn), axial twist -59.6° around (+X)
        R_rel_bl = (
            _rot_aa_np((0.0, -1.0, 0.0), sgn * 28.0)
            @ _rot_aa_np((0.0, 0.0, 1.0), -sgn * 24.0)
            @ _rot_aa_np((1.0, 0.0, 0.0), -59.6)
        )
        R_rel_yup = R_gv2bl.T @ R_rel_bl @ R_gv2bl
        for ti in range(T):
            rot_sub[ti, idx_c] = rot_sub[ti, idx_sp3] @ R_rel_yup

    # Raise wrists in Y-up (+Y up) so clavicle_mode="ik_elevate" produces clear upward elevation (> 5°)
    pos_sub[:, lifted.joint_index("hand.L"), 1] += 0.55
    pos_sub[:, lifted.joint_index("hand.R"), 1] += 0.55

    motion_22 = mc.CanonicalMotion(
        schema_version=mc.SCHEMA_VERSION,
        backend="gem_soma",
        source_skeleton="somaskel77",
        license_tier="commercial_clean",
        fps=30.0,
        joint_names=lifted.joint_names,
        joint_pos_world=pos_sub,
        joint_rot_world=rot_sub,
        root_transl=tr_sub,
        palm_normal_world=lifted.palm_normal_world[:T].copy() if lifted.palm_normal_world is not None else None,
        thumb_axis_world=lifted.thumb_axis_world[:T].copy() if lifted.thumb_axis_world is not None else None,
        hand_conf=lifted.hand_conf[:T].copy() if lifted.hand_conf is not None else None,
        finger_curl=lifted.finger_curl[:T].copy() if lifted.finger_curl is not None else None,
    )
    npz_22 = tmp_path / "clav_22_v3.npz"
    mc.save_canonical_motion_v3(motion_22, npz_22)

    # Also write a raw legacy 20-joint NPZ (without clavicles) directly to disk to verify fail-closed rejection
    keep_20 = [i for i, jn in enumerate(lifted.joint_names) if jn not in ("clavicle.L", "clavicle.R")]
    npz_20 = tmp_path / "clav_20_v3.npz"
    np.savez_compressed(
        npz_20,
        schema_version=np.asarray(mc.SCHEMA_VERSION),
        backend=np.asarray("gem_soma"),
        source_skeleton=np.asarray("somaskel77"),
        license_tier=np.asarray("commercial_clean"),
        joint_names=np.asarray(tuple(lifted.joint_names[i] for i in keep_20)),
        joint_rot_world=rot_sub[:, keep_20, :, :].astype(np.float32),
        joint_pos_world=pos_sub[:, keep_20, :].astype(np.float32),
        root_transl=tr_sub.astype(np.float32),
        fps=np.array([30.0], dtype=np.float32),
    )

    # 3. Run retarget_motion.py on BOTH TestRig54 and auto_clav_rig across modes & arm_modes
    recipes = [
        {
            "action": "ik_fk_auto",
            "npz": str(npz_22),
            "target_frames": 10,
            "yaw_deg": 0.0,
            "arm_mode": "fk",
            "clavicle_mode": "rig_auto",
            "quality_gate": "unarmed",
        },
        {
            "action": "ik_fk_s2",
            "npz": str(npz_22),
            "target_frames": 10,
            "yaw_deg": 0.0,
            "arm_mode": "fk",
            "clavicle_mode": "source_2dof",
            "clavicle_gain": 0.5,
            "clavicle_elev_limits_deg": [-6.0, 22.0],
            "clavicle_protract_limits_deg": [-15.0, 20.0],
            "quality_gate": "unarmed",
        },
        {
            "action": "ik_hand_s2",
            "npz": str(npz_22),
            "target_frames": 10,
            "yaw_deg": 0.0,
            "arm_mode": "ik-hand",
            "clavicle_mode": "source_2dof",
            "quality_gate": "unarmed",
        },
        {
            "action": "ik_carry_s2",
            "npz": str(npz_22),
            "target_frames": 10,
            "yaw_deg": 0.0,
            "arm_mode": "weapon-carry",
            "carry_hand": "R",
            "clavicle_mode": "source_2dof",
            "quality_gate": "weapon_carry",
        },
        {
            "action": "ik_2h_auto",
            "npz": str(npz_22),
            "target_frames": 10,
            "yaw_deg": 0.0,
            "arm_mode": "weapon-2hand",
            "weapon_strategy": "polearm:linear_thrust",
            "front_hand": "R",
            "clavicle_mode": "rig_auto",
            "quality_gate": "linear_thrust",
        },
        {
            "action": "ik_2h_elev",
            "npz": str(npz_22),
            "target_frames": 10,
            "yaw_deg": 0.0,
            "arm_mode": "weapon-2hand",
            "weapon_strategy": "polearm:linear_thrust",
            "plane_z": 1.70,
            "plane_z_blend": 1.0,
            "front_hand": "R",
            "clavicle_mode": "ik_elevate",
            "quality_gate": "linear_thrust",
        },
        {
            "action": "ik_2h_s2",
            "npz": str(npz_22),
            "target_frames": 10,
            "yaw_deg": 0.0,
            "arm_mode": "weapon-2hand",
            "weapon_strategy": "polearm:linear_thrust",
            "front_hand": "R",
            "clavicle_mode": "source_2dof",
            "clavicle_gain": 0.5,
            "clavicle_elev_limits_deg": [-6.0, 22.0],
            "clavicle_protract_limits_deg": [-15.0, 20.0],
            "quality_gate": "linear_thrust",
        },
        {
            "action": "ik_2h_para_s2",
            "npz": str(npz_22),
            "target_frames": 10,
            "yaw_deg": 0.0,
            "arm_mode": "weapon-2hand",
            "weapon_strategy": "polearm:parametric_arc",
            "front_hand": "R",
            "clavicle_mode": "source_2dof",
            "clavicle_gain": 0.5,
            "clavicle_elev_limits_deg": [-6.0, 22.0],
            "clavicle_protract_limits_deg": [-15.0, 20.0],
            "quality_gate": "horizontal_sweep",
        },
    ]
    ik_cfg = tmp_path / "clav_ik_cfg.json"
    ik_cfg.write_text(json.dumps(recipes, indent=2), encoding="utf-8")

    inspect_script = tmp_path / "inspect_clavicles.py"
    inspect_script.write_text(
        f"""import json, math, sys, bpy
from mathutils import Vector
sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base

argv = sys.argv[sys.argv.index("--") + 1:]
has_auto = argv[0] == "1"

arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
mw = arm.matrix_world
arm.animation_data.use_nla = False

def _eval_clav(action_name: str, frame: int = 5):
    arm.animation_data.action = bpy.data.actions[action_name]
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    R_sp_live = (mw @ arm.pose.bones["CTRL-spine.003"].matrix).to_3x3()
    R_sp_rest = (mw @ arm.data.bones["CTRL-spine.003"].matrix_local).to_3x3()
    R_sp_delta = R_sp_live @ R_sp_rest.transposed()
    out = {{}}
    for side, sgn in (("L", +1.0), ("R", -1.0)):
        pb_c = arm.pose.bones[f"CTRL-clavicle.{{side}}"]
        pb_d = arm.pose.bones[f"DEF-clavicle.{{side}}"]
        R_c_rest = (mw @ arm.data.bones[f"DEF-clavicle.{{side}}"].matrix_local).to_3x3()
        R_d_live = (mw @ pb_d.matrix).to_3x3()
        # Swing in torso-canonical Blender Z-up frame: R_swing = R_sp_delta.T @ R_d_live @ R_c_rest.T
        R_sw = R_sp_delta.transposed() @ R_d_live @ R_c_rest.transposed()
        u0 = Vector((sgn, 0.0, 0.0))
        u1 = (R_sw @ u0).normalized()
        elev = math.degrees(math.atan2(u1.z, math.hypot(max(sgn * u1.x, 1e-4), -u1.y)))
        prot = math.degrees(math.atan2(-u1.y, max(sgn * u1.x, 1e-4)))
        # Axial twist around clavicle bone +Y (canonical u0)
        q_sw = u0.rotation_difference(u1).to_matrix()
        R_tw = q_sw.transposed() @ R_sw
        tr = max(-1.0, min(1.0, 0.5 * (R_tw[0][0] + R_tw[1][1] + R_tw[2][2] - 1.0)))
        twist_deg = math.degrees(math.acos(tr))
        ctrl_eul_deg = math.degrees(Vector(pb_c.rotation_euler).length)
        R_ua = (mw @ arm.pose.bones[f"DEF-upper_arm.{{side}}"].matrix).to_3x3()
        auto_muted = None
        if has_auto:
            pb_a = arm.pose.bones[f"MCH-clavicle_auto.{{side}}"]
            auto_muted = any(c.mute for c in pb_a.constraints)
        out[side] = {{
            "elev_deg": elev,
            "prot_deg": prot,
            "twist_deg": twist_deg,
            "ctrl_eul_deg": ctrl_eul_deg,
            "auto_muted": auto_muted,
            "R_ua": R_ua,
        }}
    return out

r_fk_auto = _eval_clav("ik_fk_auto")
r_fk_s2 = _eval_clav("ik_fk_s2")
r_ik_s2 = _eval_clav("ik_hand_s2")
r_carry_s2 = _eval_clav("ik_carry_s2")
r_2h_auto = _eval_clav("ik_2h_auto")
r_2h_elev = _eval_clav("ik_2h_elev")
r_2h_s2 = _eval_clav("ik_2h_s2")
r_para_s2 = _eval_clav("ik_2h_para_s2")

for side in ("L", "R"):
    # rig_auto keeps CTRL-clavicle at 0 deg
    assert r_fk_auto[side]["ctrl_eul_deg"] < 0.05, (side, r_fk_auto[side])
    assert r_2h_auto[side]["ctrl_eul_deg"] < 0.05, (side, r_2h_auto[side])

    # source_2dof hits clamped ~14 deg elevation, ~12 deg protraction, < 1 deg axial twist across ALL 4 arm_modes + parametric_arc body_yaws_rad
    for tag, res in (("fk", r_fk_s2), ("ik-hand", r_ik_s2), ("carry", r_carry_s2), ("2hand", r_2h_s2), ("para_arc", r_para_s2)):
        m = res[side]
        assert 12.0 <= m["elev_deg"] <= 16.0, (tag, side, m)
        assert 10.0 <= m["prot_deg"] <= 14.0, (tag, side, m)
        assert m["twist_deg"] < 1.0, (tag, side, m)
        if has_auto:
            assert m["auto_muted"] is False, (tag, side, m)

    # fk mode preserves DEF-upper_arm world rotation (no double-rotation when CTRL-upper_arm is child of CTRL-clavicle!)
    R_diff = r_fk_auto[side]["R_ua"].transposed() @ r_fk_s2[side]["R_ua"]
    tr_u = max(-1.0, min(1.0, 0.5 * (R_diff[0][0] + R_diff[1][1] + R_diff[2][2] - 1.0)))
    ua_diff_deg = math.degrees(math.acos(tr_u))
    assert ua_diff_deg < 0.5, f"fk upper_arm double-rotated on {{side}}: {{ua_diff_deg:.3f}} deg"

    # ik_elevate mode produces positive upward clavicle elevation with < 1 deg axial twist
    ms = r_2h_elev[side]
    assert ms["elev_deg"] > 2.0, (side, ms)
    assert ms["twist_deg"] < 1.0, (side, ms)
    if has_auto:
        assert ms["auto_muted"] is False, (side, ms)

print("CLAVICLE_INSPECT_OK=1", flush=True)
""",
        encoding="utf-8",
    )

    for tag, blend_in, prof_in, has_auto_flag in (
        ("rig54", rig54_blend, base_profile_path, "0"),
        ("auto_clav", rig_auto_blend, prof_auto_path, "1"),
    ):
        out_b = tmp_path / f"out_{tag}.blend"
        eval_d = tmp_path / f"eval_{tag}"
        _run_blender(
            blender_bin,
            [
                "--python",
                str(SCRIPTS_LOCAL / "retarget_motion.py"),
                "--",
                "--config",
                str(ik_cfg),
                "--blend-in",
                str(blend_in),
                "--blend-out",
                str(out_b),
                "--save",
                "--rig-profile",
                str(prof_in),
                "--contract-pack",
                str(COMBAT_QUALITY_GATES_PACK),
                "--plugin",
                str(POLEARM_PLUGIN),
                "--eval-dir",
                str(eval_d),
                "--tag",
                tag,
            ],
        )
        for act_name in ("ik_carry_s2", "ik_2h_elev", "ik_2h_s2"):
            sc = json.loads((eval_d / f"{tag}_{act_name}_scorecard.json").read_text(encoding="utf-8"))
            assert sc["weapon_lock"]["pass"] is True, (tag, act_name, sc["weapon_lock"])
        insp = _run_blender(blender_bin, [str(out_b), "--python", str(inspect_script), "--", has_auto_flag])
        assert "CLAVICLE_INSPECT_OK=1" in insp.stdout

    # 4. Contract-level fail-closed check: legacy 20-joint NPZ (missing clavicles) must exit non-zero even under default rig_auto
    bad_cfg = tmp_path / "clav_20_fail.json"
    bad_cfg.write_text(
        json.dumps(
            {
                "action": "should_fail_20j",
                "npz": str(npz_20),
                "target_frames": 8,
                "arm_mode": "fk",
                "clavicle_mode": "rig_auto",
            }
        ),
        encoding="utf-8",
    )
    proc_fail = subprocess.run(
        [
            blender_bin,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(bad_cfg),
            "--blend-in",
            str(rig54_blend),
            "--rig-profile",
            str(base_profile_path),
            "--eval-dir",
            str(tmp_path / "eval_fail"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc_fail.returncode != 0
    assert "clavicle.L" in (proc_fail.stdout + proc_fail.stderr)

    # 5. FBX solver parity on auto_clav_rig with a REAL cm-scaled (0.01) Mixamo FBX animating shoulders
    #    (+28° elev, +24° protract, -59.6° axial twist) + raised arms, under BOTH auto-yaw and yaw_deg=90° (REV-1/2/6).
    synth_fbx = tmp_path / "synth_clav_cm.fbx"
    fbx_gen = tmp_path / "gen_synth_fbx_clav_cm.py"
    fbx_gen.write_text(
        f"""import math, sys
from pathlib import Path
import bpy
from mathutils import Matrix, Vector

out_fbx = {str(synth_fbx)!r}
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start = 1
scene.frame_end = 16

arm_data = bpy.data.armatures.new("MixamoCmClav")
arm = bpy.data.objects.new("MixamoCmClav", arm_data)
bpy.context.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
# Standard Mixamo FBX cm scale (0.01): edit bones authored in centimeters!
arm.scale = (0.01, 0.01, 0.01)
bpy.ops.object.mode_set(mode="EDIT")
eb = arm_data.edit_bones
specs = [
    ("Hips",         (0.0, 0.0, 95.0), (0.0, 0.0, 107.0), None),
    ("Spine",        (0.0, 0.0, 107.0), (0.0, 0.0, 121.0), "Hips"),
    ("Spine1",       (0.0, 0.0, 121.0), (0.0, 0.0, 137.0), "Spine"),
    ("Spine2",       (0.0, 0.0, 137.0), (0.0, 0.0, 149.0), "Spine1"),
    ("Neck",         (0.0, 0.0, 149.0), (0.0, 0.0, 158.0), "Spine2"),
    ("Head",         (0.0, 0.0, 158.0), (0.0, 0.0, 178.0), "Neck"),
    ("LeftUpLeg",    (-10.0, 0.0, 93.0), (-10.0, 0.0, 51.0), "Hips"),
    ("LeftLeg",      (-10.0, 0.0, 51.0), (-10.0, -1.0, 8.0), "LeftUpLeg"),
    ("LeftFoot",     (-10.0, -1.0, 8.0), (-10.0, 14.0, 2.0), "LeftLeg"),
    ("LeftToeBase",  (-10.0, 14.0, 2.0), (-10.0, 22.0, 2.0), "LeftFoot"),
    ("RightUpLeg",   (10.0, 0.0, 93.0), (10.0, 0.0, 51.0), "Hips"),
    ("RightLeg",     (10.0, 0.0, 51.0), (10.0, -1.0, 8.0), "RightUpLeg"),
    ("RightFoot",    (10.0, -1.0, 8.0), (10.0, 14.0, 2.0), "RightLeg"),
    ("RightToeBase", (10.0, 14.0, 2.0), (10.0, 22.0, 2.0), "RightFoot"),
    ("LeftShoulder", (-3.0, 0.0, 145.0), (-18.0, 0.0, 145.0), "Spine2"),
    ("LeftArm",      (-18.0, 0.0, 145.0), (-46.0, 0.0, 145.0), "LeftShoulder"),
    ("LeftForeArm",  (-46.0, 0.0, 145.0), (-72.0, 0.0, 145.0), "LeftArm"),
    ("LeftHand",     (-72.0, 0.0, 145.0), (-81.0, 0.0, 145.0), "LeftForeArm"),
    ("RightShoulder",(3.0, 0.0, 145.0), (18.0, 0.0, 145.0), "Spine2"),
    ("RightArm",     (18.0, 0.0, 145.0), (46.0, 0.0, 145.0), "RightShoulder"),
    ("RightForeArm", (46.0, 0.0, 145.0), (72.0, 0.0, 145.0), "RightArm"),
    ("RightHand",    (72.0, 0.0, 145.0), (81.0, 0.0, 145.0), "RightForeArm"),
]
bones = {{}}
for name, h, t, par in specs:
    b = eb.new(f"mixamorig:{{name}}")
    b.head = Vector(h)
    b.tail = Vector(t)
    b.use_connect = False
    if par:
        b.parent = bones[par]
    bones[name] = b

bpy.ops.object.mode_set(mode="POSE")
for pb in arm.pose.bones:
    pb.rotation_mode = "XYZ"

# In Mixamo +Y-facing world (Left = -X, Forward = +Y, Up = +Z):
#   elevation +28 deg lifts LeftShoulder (-X) toward +Z => rot(+28, +Y); lifts RightShoulder (+X) toward +Z => rot(-28, +Y)
#   protraction +24 deg swings LeftShoulder (-X) toward +Y => rot(-24, +Z); swings RightShoulder (+X) toward +Y => rot(+24, +Z)
#   spurious axial twist -59.6 deg around X
R_src_rest = {{
    bn: arm.data.bones[bn].matrix_local.to_3x3().normalized()
    for bn in ("mixamorig:Spine2", "mixamorig:LeftShoulder", "mixamorig:RightShoulder", "mixamorig:LeftArm", "mixamorig:RightArm")
}}
for fr in range(1, 17):
    pb_sp = arm.pose.bones["mixamorig:Spine2"]
    if fr == 1:
        # Keep frame 1 at neutral T-pose so Blender FBX exporter preserves exact horizontal clavicle bind pose
        pb_sp.rotation_euler = (0.0, 0.0, 0.0)
        pb_sp.keyframe_insert(data_path="rotation_euler", frame=fr)
        for side in ("Left", "Right"):
            for part in ("Shoulder", "Arm"):
                pb_x = arm.pose.bones[f"mixamorig:{{side}}{{part}}"]
                pb_x.rotation_euler = (0.0, 0.0, 0.0)
                pb_x.keyframe_insert(data_path="rotation_euler", frame=fr)
        continue

    pb_sp.rotation_euler = (0.0, 0.0, math.radians(10.0 * math.sin(fr * 0.2)))
    pb_sp.keyframe_insert(data_path="rotation_euler", frame=fr)
    bpy.context.view_layer.update()
    R_sp_w = pb_sp.matrix.to_3x3().normalized()
    R_sp_delta = R_sp_w @ R_src_rest["mixamorig:Spine2"].transposed()

    for side, sgn in (("Left", +1.0), ("Right", -1.0)):
        bn_c = f"mixamorig:{{side}}Shoulder"
        pb_c = arm.pose.bones[bn_c]
        # Build desired world rotation in Mixamo +Y-facing coords:
        R_rel_mix = (
            Matrix.Rotation(math.radians(sgn * 28.0), 3, Vector((0.0, 1.0, 0.0)))
            @ Matrix.Rotation(math.radians(-sgn * 24.0), 3, Vector((0.0, 0.0, 1.0)))
            @ Matrix.Rotation(math.radians(-59.6), 3, Vector((1.0, 0.0, 0.0)))
        )
        R_des_w = R_sp_delta @ R_rel_mix @ R_src_rest[bn_c]
        rest_rel = arm.data.bones["mixamorig:Spine2"].matrix_local.inverted() @ arm.data.bones[bn_c].matrix_local
        basis = (pb_sp.matrix @ rest_rel).to_3x3().normalized()
        pb_c.rotation_euler = (basis.transposed() @ R_des_w).to_euler("XYZ")
        pb_c.keyframe_insert(data_path="rotation_euler", frame=fr)

        # Raise arms overhead (+45 deg above horizontal) so fbx_fk_elev triggers genuine upward elevation
        bn_a = f"mixamorig:{{side}}Arm"
        pb_a = arm.pose.bones[bn_a]
        R_arm_w = R_sp_delta @ Matrix.Rotation(math.radians(sgn * 45.0), 3, Vector((0.0, 1.0, 0.0))) @ R_src_rest[bn_a]
        bpy.context.view_layer.update()
        rest_rel_a = arm.data.bones[bn_c].matrix_local.inverted() @ arm.data.bones[bn_a].matrix_local
        basis_a = (pb_c.matrix @ rest_rel_a).to_3x3().normalized()
        pb_a.rotation_euler = (basis_a.transposed() @ R_arm_w).to_euler("XYZ")
        pb_a.keyframe_insert(data_path="rotation_euler", frame=fr)

scene.frame_set(1)
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.fbx(
    filepath=out_fbx,
    use_selection=True,
    object_types={{"ARMATURE"}},
    add_leaf_bones=True,
    bake_anim=True,
    bake_anim_use_nla_strips=False,
    bake_anim_use_all_actions=False,
    bake_anim_simplify_factor=0.0,
)
print("CM_MIXAMO_FBX_READY=1", flush=True)
""",
        encoding="utf-8",
    )
    proc_cm = _run_blender(blender_bin, ["--python", str(fbx_gen)])
    assert "CM_MIXAMO_FBX_READY=1" in proc_cm.stdout

    fbx_cfg = tmp_path / "clav_fbx_cfg.json"
    fbx_cfg.write_text(
        json.dumps(
            [
                {
                    "action": "fbx_fk_s2",
                    "fbx": str(synth_fbx),
                    "arm_mode": "fk",
                    "clavicle_mode": "source_2dof",
                    "clavicle_gain": 0.5,
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 10,
                    "quality_gate": "unarmed",
                },
                {
                    "action": "fbx_fk_s2_yaw90",
                    "fbx": str(synth_fbx),
                    "yaw_deg": 90.0,
                    "arm_mode": "fk",
                    "clavicle_mode": "source_2dof",
                    "clavicle_gain": 0.5,
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 10,
                    "quality_gate": "unarmed",
                },
                {
                    "action": "fbx_fk_elev",
                    "fbx": str(synth_fbx),
                    "arm_mode": "fk",
                    "clavicle_mode": "ik_elevate",
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 10,
                    "quality_gate": "unarmed",
                },
                {
                    "action": "fbx_2h_elev",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "anchor_mode": "wrist_midpoint",
                    "plane_z": 1.72,
                    "plane_z_blend": 1.0,
                    "clavicle_mode": "ik_elevate",
                    "front_hand": "R",
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 10,
                    "quality_gate": "linear_thrust",
                },
                {
                    "action": "fbx_2h_s2",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "polearm:linear_thrust",
                    "anchor_mode": "wrist_midpoint",
                    "plane_z": 1.05,
                    "plane_z_blend": 0.65,
                    "clavicle_mode": "source_2dof",
                    "clavicle_gain": 0.5,
                    "front_hand": "R",
                    "finger_mode": "preset",
                    "root_motion": "in-place",
                    "foot_ik": "ground",
                    "fps_out": 60,
                    "target_frames": 10,
                    "quality_gate": "linear_thrust",
                },
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    fbx_out = tmp_path / "fbx_clav_out.blend"
    eval_fbx = tmp_path / "eval_fbx_clav"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_fbx.py"),
            "--",
            "--config",
            str(fbx_cfg),
            "--blend-in",
            str(rig_auto_blend),
            "--blend-out",
            str(fbx_out),
            "--save",
            "--rig-profile",
            str(prof_auto_path),
            "--contract-pack",
            str(COMBAT_QUALITY_GATES_PACK),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--source-profile",
            str(source_profile),
            "--run-quality-gate",
            "--eval-dir",
            str(eval_fbx),
            "--tag",
            "fbx_clav",
        ],
    )
    for act_name in ("fbx_2h_elev", "fbx_2h_s2"):
        rep = json.loads((eval_fbx / f"fbx_clav_{act_name}_report.json").read_text(encoding="utf-8"))
        assert rep["quality_gate"]["weapon_lock"]["pass"] is True, (act_name, rep["quality_gate"]["weapon_lock"])

    fbx_check = tmp_path / "check_fbx_clav.py"
    fbx_check.write_text(
        f"""import math, sys, bpy
from mathutils import Matrix, Vector
sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base

arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
mw = arm.matrix_world
arm.animation_data.use_nla = False

def _eval_fbx_clav(action_name: str, frame: int = 5):
    arm.animation_data.action = bpy.data.actions[action_name]
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    R_sp_delta = (mw @ arm.pose.bones["CTRL-spine.003"].matrix).to_3x3() @ (mw @ arm.data.bones["CTRL-spine.003"].matrix_local).to_3x3().transposed()
    res = {{}}
    for side, sgn in (("L", +1.0), ("R", -1.0)):
        pb_a = arm.pose.bones[f"MCH-clavicle_auto.{{side}}"]
        assert not any(c.mute for c in pb_a.constraints), f"{{action_name}} MCH-clavicle_auto.{{side}} left muted!"
        R_c_rest = (mw @ arm.data.bones[f"DEF-clavicle.{{side}}"].matrix_local).to_3x3()
        R_sw = R_sp_delta.transposed() @ (mw @ arm.pose.bones[f"DEF-clavicle.{{side}}"].matrix).to_3x3() @ R_c_rest.transposed()
        u0 = Vector((sgn, 0.0, 0.0))
        u1 = (R_sw @ u0).normalized()
        elev = math.degrees(math.atan2(u1.z, math.hypot(max(sgn * u1.x, 1e-4), -u1.y)))
        prot = math.degrees(math.atan2(-u1.y, max(sgn * u1.x, 1e-4)))
        R_tw = u0.rotation_difference(u1).to_matrix().transposed() @ R_sw
        tr = max(-1.0, min(1.0, 0.5 * (R_tw[0][0] + R_tw[1][1] + R_tw[2][2] - 1.0)))
        twist = math.degrees(math.acos(tr))
        res[side] = {{"elev": elev, "prot": prot, "twist": twist}}
    return res

# REV-1 & REV-2 regression guards: cm-scaled Mixamo FBX under BOTH auto-yaw and yaw_deg=90°
for an in ("fbx_fk_s2", "fbx_fk_s2_yaw90", "fbx_2h_s2"):
    m = _eval_fbx_clav(an)
    for side in ("L", "R"):
        assert 12.0 <= m[side]["elev"] <= 16.0, (an, side, m[side])
        assert 10.0 <= m[side]["prot"] <= 14.0, (an, side, m[side])
        assert m[side]["twist"] < 1.0, (an, side, m[side])

# REV-6: ik_elevate verified under BOTH fk and weapon-2hand
for an in ("fbx_fk_elev", "fbx_2h_elev"):
    m = _eval_fbx_clav(an)
    for side in ("L", "R"):
        assert m[side]["elev"] > 2.0, (an, side, m[side])
        assert m[side]["twist"] < 1.0, (an, side, m[side])

# REV-5: validate_clavicle_target_bones fails closed when a required clavicle control bone is missing
try:
    base.validate_clavicle_target_bones(arm, base.cs.RigProfile(ctrl_bones={{"spine.003": "CTRL-spine.003", "clavicle.L": "MISSING-clav.L", "clavicle.R": "CTRL-clavicle.R"}}))
    raise AssertionError("Expected ValueError for missing target clavicle control bone")
except ValueError as exc:
    assert "MISSING-clav.L" in str(exc)

# REV-3: on a hierarchy where CTRL-upper_arm is a child of CTRL-clavicle -> MCH-clavicle_auto
# (auto-clavicle driven by an independent helper bone), restore_and_compensate_clavicle_auto
# must preserve BOTH DEF-clavicle and child CTRL-upper_arm world rotation without baking R_auto.
arm.animation_data.action = None
base.reset_all_ctrl_bones(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.data.edit_bones
drv = eb.new("MCH-rev3_driver")
drv.head = Vector((0.0, 0.0, 1.5))
drv.tail = Vector((0.0, 0.0, 1.7))
eb["CTRL-upper_arm.L"].parent = eb["CTRL-clavicle.L"]
bpy.ops.object.mode_set(mode="POSE")
pb_auto_l = arm.pose.bones["MCH-clavicle_auto.L"]
for c in list(pb_auto_l.constraints):
    pb_auto_l.constraints.remove(c)
c_drv = pb_auto_l.constraints.new("COPY_ROTATION")
c_drv.target = arm
c_drv.subtarget = "MCH-rev3_driver"
c_drv.target_space = "WORLD"
c_drv.owner_space = "WORLD"
c_drv.influence = 1.0
arm.pose.bones["MCH-rev3_driver"].rotation_mode = "XYZ"
arm.pose.bones["MCH-rev3_driver"].rotation_euler = (math.radians(25.0), 0.0, 0.0)
bpy.context.view_layer.update()

clav_auto_l = {{"L": "MCH-clavicle_auto.L"}}
clav_ctrl_l = {{"L": "CTRL-clavicle.L"}}
saved = base.mute_clavicle_auto_bones(arm, clav_auto_l)
R_clav_tgt = Matrix.Rotation(math.radians(12.0), 3, Vector((0.0, -1.0, 0.0))) @ (mw @ arm.data.bones["CTRL-clavicle.L"].matrix_local).to_3x3()
base.apply_clavicle_world_targets(arm, {{"L": R_clav_tgt}}, clav_ctrl_l)
# Simulate arm IK solving CTRL-upper_arm.L to a specific world rotation while auto-clavicle is muted
R_ua_solved = Matrix.Rotation(math.radians(30.0), 3, Vector((0.0, 0.0, 1.0))) @ (mw @ arm.data.bones["CTRL-upper_arm.L"].matrix_local).to_3x3()
base.set_pose_bone_world_rot(arm, arm.pose.bones["CTRL-upper_arm.L"], R_ua_solved)
bpy.context.view_layer.update()
base.restore_and_compensate_clavicle_auto(arm, saved, {{"L": R_clav_tgt}}, clav_ctrl_l)
R_clav_after = (mw @ arm.pose.bones["DEF-clavicle.L"].matrix).to_3x3()
R_ua_after = (mw @ arm.pose.bones["CTRL-upper_arm.L"].matrix).to_3x3()
for label, r_exp, r_got in (("clavicle", R_clav_tgt, R_clav_after), ("upper_arm", R_ua_solved, R_ua_after)):
    Rd = r_exp.transposed() @ r_got
    ang = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (Rd[0][0] + Rd[1][1] + Rd[2][2] - 1.0)))))
    assert ang < 0.05, f"REV-3 {{label}} drifted by {{ang:.3f}} deg after restore_and_compensate_clavicle_auto"

print("FBX_CLAV_CHECK_OK=1", flush=True)
""",
        encoding="utf-8",
    )
    proc_fbx_chk = _run_blender(blender_bin, [str(fbx_out), "--python", str(fbx_check)])
    assert "FBX_CLAV_CHECK_OK=1" in proc_fbx_chk.stdout


def test_headless_blender_pre_weapon_solve_and_polearm_combat_plugin(tmp_path: Path) -> None:
    """Issue #56 E2E: Leap Slam via standalone `polearm_combat_plugin.py` parity + FBX `pre_weapon_solve` hook."""
    blender_bin = _resolve_blender()
    rig_profile = REPO_ROOT / "configs" / "examples" / "rig_profiles" / "testrig54_staff.example.json"
    source_profile = REPO_ROOT / "configs" / "source_profiles" / "mixamo_humanoid.json"
    plugin_path = REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"
    leap_cfg = REPO_ROOT / "configs" / "examples" / "thrust_leap_slam.json"

    test_rig = tmp_path / "rig54_plugin.blend"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--rig-profile",
            str(rig_profile),
            "--out",
            str(test_rig),
        ],
    )

    # 1. Running showcase_leap_slam WITHOUT --plugin must fail closed (polearm:overhead_torso_align unknown)
    fail_proc = subprocess.run(
        [
            blender_bin,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(leap_cfg),
            "--action-filter",
            "showcase_leap_slam",
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(rig_profile),
            "--eval-dir",
            str(tmp_path / "eval_fail"),
            "--tag",
            "no_plugin",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert fail_proc.returncode != 0
    assert "polearm:sagittal_cleave" in (fail_proc.stdout + fail_proc.stderr)

    # 2. Running BOTH showcase_thrust (polearm:linear_thrust + strategy_params) and showcase_leap_slam
    #    WITH standalone --plugin matches pre-extraction gameplay/biomechanics/weapon-lock parity
    eval_leap = tmp_path / "eval_leap"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--config",
            str(leap_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(rig_profile),
            "--plugin",
            str(plugin_path),
            "--eval-dir",
            str(eval_leap),
            "--tag",
            "plugin_leap",
        ],
    )
    sc_thrust = json.loads((eval_leap / "plugin_leap_staff_light_thrust_scorecard.json").read_text(encoding="utf-8"))
    assert sc_thrust["gameplay_contract"]["pass"] is True
    assert sc_thrust["weapon_lock"]["pass"] is True
    assert sc_thrust["biomechanics"]["min_sole_cm"] >= 0.0
    sc_leap = json.loads((eval_leap / "plugin_leap_staff_skill_leap_slam_scorecard.json").read_text(encoding="utf-8"))
    assert sc_leap["gameplay_contract"]["pass"] is True
    assert sc_leap["gameplay_contract"]["max_active_elev_deg"] == pytest.approx(85.6, abs=0.5)
    assert sc_leap["gameplay_contract"]["max_tip_forward_m"] == pytest.approx(1.88, abs=0.03)
    assert sc_leap["weapon_lock"]["pass"] is True
    assert sc_leap["weapon_lock"]["max_ge_R_cm"] <= 0.1
    assert sc_leap["weapon_lock"]["max_ge_L_cm"] <= 1.0
    assert sc_leap["biomechanics"]["min_sole_cm"] >= 0.0
    # P1-2 parity lock: DEF-spine.003 upper-chest yaw lookup (69.3 / 102.0 deg wrist bend; min_chest_cm=16.9 cm after #140 leg-length fix)
    assert sc_leap["biomechanics"]["max_wb_R_deg"] == pytest.approx(69.3, abs=0.5)
    assert sc_leap["biomechanics"]["max_wb_L_deg"] == pytest.approx(102.0, abs=0.5)
    assert sc_leap["biomechanics"]["min_chest_cm"] == pytest.approx(16.9, abs=0.5)

    # 3. Verify generic `pre_weapon_solve` hook on retarget_fbx.py (both valid mutation & fail-closed rejection)
    synth_script = tmp_path / "make_synth_hook_fbx.py"
    synth_script.write_text(_SYNTH_MIXAMO_FBX_SCRIPT, encoding="utf-8")
    synth_fbx = tmp_path / "synth_hook.fbx"
    _run_blender(blender_bin, ["--python", str(synth_script), "--", str(synth_fbx)])
    assert synth_fbx.is_file() and synth_fbx.stat().st_size > 0
    hook_log = tmp_path / "fbx_hook_phases.json"
    hook_plugin = tmp_path / "fbx_pre_weapon_plugin.py"
    hook_plugin.write_text(
        f"""import json
from pathlib import Path
import retarget_strategies as strat

_LOG = Path({str(hook_log)!r})
_PHASES = []

def _nudge_modifier(arm, ctx):
    phase = ctx["phase"]
    _PHASES.append(phase)
    if phase == "pre_weapon_solve":
        solve = ctx["solve"]
        solve["sep"] = float(solve["sep"]) + 0.02
        # P1-4: plugin-supplied palm preference on FBX (where palm_bl is None) must engage non-zero palm weight
        solve["pref_r_p"] = (0.0, 0.0, 1.0)
        _LOG.write_text(json.dumps(_PHASES), encoding="utf-8")

def _bad_modifier(arm, ctx):
    if ctx["phase"] == "pre_weapon_solve":
        ctx["solve"]["sep"] = -1.0

def register(registry: strat.StrategyRegistry) -> None:
    registry.register_posture_modifier("test:nudge_sep", _nudge_modifier)
    registry.register_posture_modifier("test:bad_sep", _bad_modifier)
""",
        encoding="utf-8",
    )
    fbx_ok_cfg = tmp_path / "fbx_hook_ok.json"
    fbx_ok_cfg.write_text(
        json.dumps(
            [
                {
                    "action": "fbx_hook_ok",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "wrist_diff",
                    "finger_mode": "preset",
                    "target_frames": 8,
                    "posture_modifiers": ["test:nudge_sep", "weapon_floor_clamp"],
                    "quality_gate": "weapon_2hand",
                }
            ]
        ),
        encoding="utf-8",
    )
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_fbx.py"),
            "--",
            "--config",
            str(fbx_ok_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(rig_profile),
            "--source-profile",
            str(source_profile),
            "--plugin",
            str(hook_plugin),
            "--run-quality-gate",
            "--eval-dir",
            str(tmp_path / "eval_fbx_hook"),
            "--tag",
            "fbx_hook",
        ],
    )
    seen_phases = set(json.loads(hook_log.read_text(encoding="utf-8")))
    assert {"pre_arm", "pre_weapon_solve", "post_arm"} <= seen_phases

    fbx_bad_cfg = tmp_path / "fbx_hook_bad.json"
    fbx_bad_cfg.write_text(
        json.dumps(
            [
                {
                    "action": "fbx_hook_bad",
                    "fbx": str(synth_fbx),
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "wrist_diff",
                    "finger_mode": "preset",
                    "target_frames": 8,
                    "posture_modifiers": ["test:bad_sep"],
                }
            ]
        ),
        encoding="utf-8",
    )
    bad_hook_proc = subprocess.run(
        [
            blender_bin,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(SCRIPTS_LOCAL / "retarget_fbx.py"),
            "--",
            "--config",
            str(fbx_bad_cfg),
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(rig_profile),
            "--source-profile",
            str(source_profile),
            "--plugin",
            str(hook_plugin),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert bad_hook_proc.returncode != 0
    assert "test:bad_sep" in (bad_hook_proc.stdout + bad_hook_proc.stderr)


def test_unseeded_weapon_ik_refines_competing_palm_minima(tmp_path: Path) -> None:
    """A coarse runner-up has the lower fine-grid cost on this mirrored, single-pose solve."""
    blender = _resolve_blender()
    rig = tmp_path / "palm.blend"
    profile = REPO_ROOT / "configs" / "examples" / "rig_profiles" / "testrig54_staff.example.json"
    _run_blender(blender, [
        "--python", str(SCRIPTS_LOCAL / "generate_test_rig.py"), "--",
        "--rig-profile", str(profile), "--out", str(rig),
    ])
    probe = tmp_path / "palm.py"
    probe.write_text(f"""
import sys
from mathutils import Vector
sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as ik

profile = ik.load_rig_profile({str(profile)!r})
arm = ik.resolve_armature(profile)
for side, sign in [("L", 1), ("R", -1)]:
    grip = ik.measure_curled_grip_data(arm, side, grip_radius_m=profile.weapon_spec.grip_radius_m)
    shoulder = arm.matrix_world @ arm.pose.bones["DEF-upper_arm." + side].head
    palm, pole, bend, _ = ik.solve_arm_on_weapon_closed_loop(
        arm, side, shoulder + Vector((sign * 0.271, 0.096, -0.216)),
        Vector((0, -1, -0.026)), grip, Vector((-sign * 0.153, 0.973, 0.173)),
        pref_palm_w=Vector((-sign * 0.52, -0.366, -0.784)), max_swivel_deg=56,
        palm_weight=70, tw_free_deg=155, iters=1,
    )
    # Enumerating every fine window gives a minimum cost of 21.53 on both
    # sides. Check that branch (elevated elbow, inward palm) without pinning floats.
    # Both branches have <1 degree of bend, so a wrist limit cannot tell them apart.
    assert pole.z > 0 and sign * palm.x < 0 and bend < 1, (side, palm, pole, bend)
""", encoding="utf-8")
    _run_blender(blender, [str(rig), "--python", str(probe)])


def test_documented_strict_flowhmr_thrust_export_and_foot_contact_continuity(tmp_path: Path) -> None:
    """P1-1 & P1-4: Verify documented README Step 7 strict FlowHMR Thrust GLB export AND asymmetric foot contact C1 continuity."""
    blender_bin = _resolve_blender()
    test_rig = tmp_path / "test_rig_strict.blend"
    rig_profile = REPO_ROOT / "configs" / "examples" / "rig_profiles" / "testrig54_staff.example.json"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--rig-profile",
            str(rig_profile),
            "--out",
            str(test_rig),
        ],
    )

    # P1-1: Documented README Step 7 strict FlowHMR Thrust export (full 38 frames) must exit 0 and emit a valid GLB
    eval_dir = tmp_path / "strict_thrust_eval"
    out_glb = tmp_path / "anim_strict_thrust.glb"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(rig_profile),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--config",
            str(REPO_ROOT / "configs" / "examples" / "thrust_leap_slam.json"),
            "--action-filter",
            "staff_light_thrust",
            "--npz-override",
            str(REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"),
            "--eval-dir",
            str(eval_dir),
            "--strict-quality-gate",
            "--anims-out",
            str(out_glb),
        ],
    )
    sc_files = list(eval_dir.glob("*staff_light_thrust_scorecard.json"))
    assert len(sc_files) == 1, f"Expected thrust scorecard in {eval_dir}"
    sc = json.loads(sc_files[0].read_text(encoding="utf-8"))
    assert sc["overall_pass"] is True, f"Documented strict FlowHMR Thrust failed Motion Quality Gate: {sc}"
    assert sc["biomechanics"]["max_wb_L_deg"] <= 32.0
    assert sc["biomechanics"]["max_wb_R_deg"] <= 32.0
    _assert_anims_only_glb(out_glb, {"staff_light_thrust"})
    # P2-7: Verify exact binary GLB animation duration matches (38 - 1) / 60.0 = 0.616667 s
    k_cnt, k_span = _read_glb_anim_time_span(out_glb, "staff_light_thrust")
    assert k_cnt == 38
    assert k_span == pytest.approx(37.0 / 60.0, abs=1e-4)

    # Also verify non-default integer FPS (30 FPS via --policy) produces exact binary GLB span (37 / 30.0 s)
    pol_30 = tmp_path / "policy_30fps.json"
    pol_30.write_text(json.dumps({"solver": {"default_fps_out": 30}}), encoding="utf-8")
    out_glb_30 = tmp_path / "anim_strict_thrust_30fps.glb"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(rig_profile),
            "--policy",
            str(pol_30),
            "--plugin",
            str(POLEARM_PLUGIN),
            "--config",
            str(REPO_ROOT / "configs" / "examples" / "thrust_leap_slam.json"),
            "--action-filter",
            "staff_light_thrust",
            "--npz-override",
            str(REPO_ROOT / "showcase" / "data" / "thrust_flowhmr_wilor_fullbody.npz"),
            "--eval-dir",
            str(tmp_path / "strict_thrust_eval_30"),
            "--anims-out",
            str(out_glb_30),
        ],
    )
    k_cnt_30, k_span_30 = _read_glb_anim_time_span(out_glb_30, "staff_light_thrust")
    assert k_cnt_30 == 38
    assert k_span_30 == pytest.approx(37.0 / 30.0, abs=1e-4)

    # P1-4: Sweeping opposite foot weight across (0.0, 0.001, 0.1, 1.0) on BOTH sides must keep planted foot at floor_z
    foot_sweep_script = tmp_path / "probe_foot_continuity.py"
    foot_sweep_script.write_text(
        f"""
import math, sys
import bpy
from mathutils import Euler, Vector

sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base
import motion_contract as mc

profile = base.load_rig_profile({str(rig_profile)!r})
arm = base.resolve_armature(profile)
sole_offsets = base.measure_rest_sole_offsets(arm, profile.footwear_meshes, def_bones=profile.def_bones)
mw = arm.matrix_world
pb_h = arm.pose.bones["CTRL-hips"]

def _reset_pose():
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

rest_hp = (mw @ pb_h.head).copy()
rest_hR = (mw @ pb_h.matrix).to_3x3().copy()

for planted_side, tilt_sign in (("L", 1.0), ("R", -1.0)):
    heights_cm = []
    for w_opp in (0.0, 0.001, 0.1, 1.0):
        _reset_pose()
        tilt_R = Euler((0.0, math.radians(12.0 * tilt_sign), 0.0), "XYZ").to_matrix()
        base.set_pose_bone_world_transform(arm, pb_h, rest_hp + Vector((0.0, 0.0, 0.015)), tilt_R @ rest_hR)
        bpy.context.view_layer.update()
        s_l = (mw @ arm.pose.bones["DEF-foot.L"].head).z - sole_offsets["L"]
        s_r = (mw @ arm.pose.bones["DEF-foot.R"].head).z - sole_offsets["R"]
        raw_w_l, raw_w_r = (1.0, w_opp) if planted_side == "L" else (w_opp, 1.0)
        w_l, w_r = mc.gate_foot_contact_by_height(raw_w_l, raw_w_r, s_l, s_r, floor_z=0.002)
        base.ground_feet_weighted_2bone_ik(arm, sole_offsets, w_l, w_r, floor_z=0.002)
        planted_z = (mw @ arm.pose.bones[f"DEF-foot.{{planted_side}}"].head).z - sole_offsets[planted_side]
        heights_cm.append(planted_z * 100.0)
    assert max(heights_cm) - min(heights_cm) < 0.25, f"{{planted_side}} planted foot jumped: {{heights_cm}}"
    for h in heights_cm:
        assert abs(h - 0.20) < 0.25, f"{{planted_side}} planted sole drifted from 0.20 cm: {{heights_cm}}"
print("FOOT_CONTACT_C1_SWEEP_OK=1")
""",
        encoding="utf-8",
    )
    fproc = _run_blender(blender_bin, [str(test_rig), "--python", str(foot_sweep_script)])
    assert "FOOT_CONTACT_C1_SWEEP_OK=1" in fproc.stdout


def test_source_a_world_axis_360_spin_and_yaw_align_invariants(tmp_path: Path) -> None:
    """Issue #130 headless Blender verification on TestRig54 for world_axis [0,0,1] 360-deg spin and yaw_align_mode."""
    blender_bin = _resolve_blender()
    test_rig = tmp_path / "test_rig_world_axis.blend"
    rig_profile = REPO_ROOT / "configs" / "examples" / "rig_profiles" / "testrig54_staff.example.json"
    synth_npz = tmp_path / "synth_360_spin_canonical_v3.npz"
    out_blend = tmp_path / "retargeted_world_axis.blend"
    recipe_path = tmp_path / "world_axis_recipe.json"
    audit_script = tmp_path / "audit_world_axis_spin.py"

    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--out",
            str(test_rig),
            "--rig-profile",
            str(rig_profile),
        ],
    )

    # Build a synthetic 360-deg vertical-pole spin CanonicalMotion v3 NPZ (45 frames @ 30 fps)
    build_npz_script = tmp_path / "build_spin_npz.py"
    build_npz_script.write_text(
        f"""
import math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import contract_schemas as cs
import motion_contract as mc

T = 45
J = len(cs.CANONICAL_JOINT_NAMES)
names = list(cs.CANONICAL_JOINT_NAMES)
idx = {{n: i for i, n in enumerate(names)}}

def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

# Base rest skeleton positions in Y-up canonical space (+Y up, +Z forward, +X left)
rest = {{
    "hips":       np.array([0.00, 0.95, 0.00]),
    "spine.001":  np.array([0.00, 1.07, 0.00]),
    "spine.002":  np.array([0.00, 1.21, 0.00]),
    "spine.003":  np.array([0.00, 1.37, 0.00]),
    "neck":       np.array([0.00, 1.49, 0.00]),
    "head":       np.array([0.00, 1.58, 0.00]),
    "clavicle.L": np.array([0.04, 1.45, 0.00]),
    "upper_arm.L":np.array([0.18, 1.45, 0.00]),
    "forearm.L":  np.array([0.44, 1.45, 0.00]),
    "hand.L":     np.array([0.68, 1.45, 0.00]),
    "clavicle.R": np.array([-0.04, 1.45, 0.00]),
    "upper_arm.R":np.array([-0.18, 1.45, 0.00]),
    "forearm.R":  np.array([-0.44, 1.45, 0.00]),
    "hand.R":     np.array([-0.68, 1.45, 0.00]),
    "thigh.L":    np.array([0.10, 0.92, 0.00]),
    "shin.L":     np.array([0.10, 0.50, 0.00]),
    "foot.L":     np.array([0.10, 0.08, 0.00]),
    "toe.L":      np.array([0.10, 0.02, 0.14]),
    "thigh.R":    np.array([-0.10, 0.92, 0.00]),
    "shin.R":     np.array([-0.10, 0.50, 0.00]),
    "foot.R":     np.array([-0.10, 0.08, 0.00]),
    "toe.R":      np.array([-0.10, 0.02, 0.14]),
}}

rot_w = np.zeros((T, J, 3, 3), dtype=np.float32)
pos_w = np.zeros((T, J, 3), dtype=np.float32)
transl = np.zeros((T, 3), dtype=np.float32)

# Pole sits at (0, y, +0.36) in Y-up; actor starts facing +Z (0 deg), launches into 360-deg spin around pole
start_yaw = math.radians(25.0)
for t in range(T):
    u = float(t) / float(T - 1)
    if t < 6:
        yaw = start_yaw
        tilt = math.radians(10.0) * (t / 6.0)
    elif t < 39:
        su = float(t - 6) / 33.0
        yaw = start_yaw + 2.0 * math.pi * su
        tilt = math.radians(55.0) * math.sin(math.pi * su)
    else:
        yaw = start_yaw + 2.0 * math.pi
        tilt = 0.0
    # Slight monocular XY/Y/radial drift to stress world_axis pinning & body clearance
    drift_x = 0.05 * math.sin(2.0 * math.pi * u)
    drift_y = 0.06 * math.sin(math.pi * u)
    drift_z = 0.08 * math.sin(math.pi * u)
    # Lateral (sideways) spin tilt around forward axis (+Z) keeps spine tangent to the pole orbit
    R_body = rot_y(yaw) @ rot_z(tilt)
    pole_c = np.array([0.0, 0.95, 0.36])
    # Orbit body slightly behind pole along rotated -Z so arms reach forward to grip vertical pole
    body_c = pole_c + rot_y(yaw) @ np.array([drift_x, drift_y, -0.28 + drift_z])
    transl[t] = body_c.astype(np.float32)

    for jn, j_i in idx.items():
        R_j = R_body.copy()
        # Fold elbows so raw FK wrists sit ~0.10 m in front of chest; without clearance push-out
        # the torso/head penetrates < 0.18 m into the pinned pole, proving clearance is actively enforced.
        if jn == "upper_arm.L":
            R_j = R_body @ rot_y(math.radians(5.0)) @ rot_z(math.radians(-20.0))
        elif jn in ("forearm.L", "hand.L"):
            R_j = R_body @ rot_y(math.radians(-150.0)) @ rot_z(math.radians(-10.0))
        elif jn == "upper_arm.R":
            R_j = R_body @ rot_y(math.radians(-5.0)) @ rot_z(math.radians(20.0))
        elif jn in ("forearm.R", "hand.R"):
            R_j = R_body @ rot_y(math.radians(150.0)) @ rot_z(math.radians(10.0))
        rot_w[t, j_i] = R_j.astype(np.float32)
        p_rel = rest[jn] - rest["hips"]
        p_j = body_c + R_body @ p_rel
        # Place hands near vertical pole axis with slight noise to test locking & hand_sep
        if jn == "hand.R":
            p_j = pole_c + np.array([0.03 * math.cos(yaw), 0.12 + drift_y, 0.03 * math.sin(yaw)])
        elif jn == "hand.L":
            p_j = pole_c + np.array([0.03 * math.cos(yaw), -0.36 + drift_y, 0.03 * math.sin(yaw)])
        pos_w[t, j_i] = p_j.astype(np.float32)

motion = mc.CanonicalMotion(
    joint_names=tuple(names),
    joint_rot_world=rot_w,
    joint_pos_world=pos_w,
    root_transl=transl,
    fps=30.0,
    backend="synthetic_test",
    source_skeleton="canonical22",
    license_tier="commercial_clean",
)
mc.save_canonical_motion_v3(motion, Path({str(synth_npz)!r}))
""",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(build_npz_script)], check=True)

    recipe_path.write_text(
        json.dumps(
            [
                {
                    "action": "test_world_axis_spin_360_noclr",
                    "npz": str(synth_npz),
                    "target_frames": 45,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "world_axis",
                    "yaw_align_mode": "auto",
                    "front_hand": "R",
                    "hand_sep": 0.48,
                    "plant_both_feet": False,
                    "strategy_params": {
                        "axis_world": [0.0, 0.0, 1.0],
                        "anchor_xy_mode": "start_midpoint",
                        "anchor_z_mode": "floor_contact",
                        "min_body_clearance_m": 0.0,
                    },
                },
                {
                    "action": "test_world_axis_spin_360",
                    "npz": str(synth_npz),
                    "target_frames": 45,
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "world_axis",
                    "yaw_align_mode": "auto",
                    "front_hand": "R",
                    "hand_sep": 0.48,
                    "plant_both_feet": False,
                    "strategy_params": {
                        "axis_world": [0.0, 0.0, 1.0],
                        "anchor_xy_mode": "start_midpoint",
                        "anchor_z_mode": "floor_contact",
                        "min_body_clearance_m": 0.22,
                    },
                },
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "retarget_motion.py"),
            "--",
            "--blend-in",
            str(test_rig),
            "--rig-profile",
            str(rig_profile),
            "--config",
            str(recipe_path),
            "--blend-out",
            str(out_blend),
        ],
    )

    audit_script.write_text(
        f"""
import math, sys
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import ik_core as base

profile = base.load_rig_profile({str(rig_profile)!r})
arm = base.resolve_armature(profile)
mw = arm.matrix_world
grip_r = base.measure_curled_grip_data(arm, "R", grip_radius_m=profile.weapon_spec.grip_radius_m)
grip_l = base.measure_curled_grip_data(arm, "L", grip_radius_m=profile.weapon_spec.grip_radius_m)
act = bpy.data.actions["test_world_axis_spin_360"]
if arm.animation_data is None:
    arm.animation_data_create()
arm.animation_data.action = act

def seg_seg_dist(a0, a1, b0, b1):
    # Sample dense segment-to-segment distance cleanly via exact closest-point check
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b
    if denom < 1e-12:
        sc = 0.0
        tc = max(0.0, min(1.0, e / c)) if c > 1e-12 else 0.0
    else:
        sc = max(0.0, min(1.0, (b * e - c * d) / denom))
        tc = max(0.0, min(1.0, (a * e - b * d) / denom))
    # Refine endpoints
    best = float(np.linalg.norm((a0 + sc * u) - (b0 + tc * v)))
    for p in (a0, a1):
        t_p = max(0.0, min(1.0, float(np.dot(p - b0, v)) / c)) if c > 1e-12 else 0.0
        best = min(best, float(np.linalg.norm(p - (b0 + t_p * v))))
    for q in (b0, b1):
        s_q = max(0.0, min(1.0, float(np.dot(q - a0, u)) / a)) if a > 1e-12 else 0.0
        best = min(best, float(np.linalg.norm(q - (a0 + s_q * u))))
    return best

w_def = profile.weapon_spec.weapon_socket
half_len = profile.weapon_spec.half_length_m or 1.07
target_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

def measure_action_clearance(action_name):
    arm.animation_data.action = bpy.data.actions[action_name]
    min_clr = 999.0
    for fr in range(7, 40):
        bpy.context.scene.frame_set(fr)
        bpy.context.view_layer.update()
        wm = mw @ arm.pose.bones[w_def].matrix
        w_origin = np.array(wm.translation, dtype=np.float64)
        w_y = np.array(wm.to_3x3() @ Vector((0.0, 1.0, 0.0)), dtype=np.float64)
        w_y = w_y / np.linalg.norm(w_y)
        shaft_a = w_origin - half_len * w_y
        shaft_b = w_origin + half_len * w_y
        pb_hips = np.array(mw @ arm.pose.bones["DEF-hips"].head, dtype=np.float64)
        pb_sp1 = np.array(mw @ arm.pose.bones["DEF-spine.001"].head, dtype=np.float64)
        pb_sp2 = np.array(mw @ arm.pose.bones["DEF-spine.002"].head, dtype=np.float64)
        pb_neck = np.array(mw @ arm.pose.bones["DEF-neck"].head, dtype=np.float64)
        pb_hh = np.array(mw @ arm.pose.bones["DEF-head"].head, dtype=np.float64)
        pb_ht = np.array(mw @ arm.pose.bones["DEF-head"].tail, dtype=np.float64)
        for sa, sb in ((pb_hips, pb_sp1), (pb_sp1, pb_sp2), (pb_sp2, pb_neck), (pb_neck, pb_hh), (pb_hh, pb_ht)):
            min_clr = min(min_clr, seg_seg_dist(sa, sb, shaft_a, shaft_b))
    return min_clr

# Negative control: with min_body_clearance_m=0.0, fixture must genuinely penetrate < 0.18 m
noclr_min = measure_action_clearance("test_world_axis_spin_360_noclr")
assert noclr_min < 0.18, f"fixture did not stress body clearance: noclr_min={{noclr_min:.4f}} m >= 0.18"

arm.animation_data.action = bpy.data.actions["test_world_axis_spin_360"]

# Verify yaw_align_mode="auto" aligned opening frame (f01) facing toward -Y (instead of ~180-deg flip)
bpy.context.scene.frame_set(1)
bpy.context.view_layer.update()
s_l_0 = np.array(mw @ arm.pose.bones["DEF-upper_arm.L"].head, dtype=np.float64)
s_r_0 = np.array(mw @ arm.pose.bones["DEF-upper_arm.R"].head, dtype=np.float64)
lr_xy = np.array([s_l_0[0] - s_r_0[0], s_l_0[1] - s_r_0[1], 0.0], dtype=np.float64)
fwd_0 = np.cross(lr_xy, np.array([0.0, 0.0, 1.0], dtype=np.float64))
fwd_0_n = float(np.linalg.norm(fwd_0[:2]))
assert fwd_0_n > 1e-6, "degenerate opening shoulder line"
fwd_0_xy = fwd_0[:2] / fwd_0_n
open_yaw_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(fwd_0_xy, np.array([0.0, -1.0])))))))
assert open_yaw_err_deg <= 5.0, f"opening facing yaw error {{open_yaw_err_deg:.2f}} deg > 5.0"

ax_devs = []
anchor_xys = []
grip_r_zs = []
hand_seps = []
min_body_clr = 999.0

# Active spin frames [7..39] (1-based)
for fr in range(7, 40):
    bpy.context.scene.frame_set(fr)
    bpy.context.view_layer.update()
    wm = mw @ arm.pose.bones[w_def].matrix
    w_origin = np.array(wm.translation, dtype=np.float64)
    w_y = np.array(wm.to_3x3() @ Vector((0.0, 1.0, 0.0)), dtype=np.float64)
    w_y = w_y / np.linalg.norm(w_y)
    dev_deg = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(np.dot(w_y, target_axis)))))))
    ax_devs.append(dev_deg)
    anchor_xys.append(w_origin[:2])

    hr = np.array((mw @ arm.pose.bones["DEF-hand.R"].matrix) @ grip_r["grip_ctr_loc"], dtype=np.float64)
    hl = np.array((mw @ arm.pose.bones["DEF-hand.L"].matrix) @ grip_l["grip_ctr_loc"], dtype=np.float64)
    grip_r_zs.append(float(np.dot(hr - w_origin, target_axis)))
    hand_seps.append(float(np.linalg.norm(hr - hl)))

    shaft_a = w_origin - half_len * w_y
    shaft_b = w_origin + half_len * w_y
    pb_hips = np.array(mw @ arm.pose.bones["DEF-hips"].head, dtype=np.float64)
    pb_sp1 = np.array(mw @ arm.pose.bones["DEF-spine.001"].head, dtype=np.float64)
    pb_sp2 = np.array(mw @ arm.pose.bones["DEF-spine.002"].head, dtype=np.float64)
    pb_neck = np.array(mw @ arm.pose.bones["DEF-neck"].head, dtype=np.float64)
    pb_hh = np.array(mw @ arm.pose.bones["DEF-head"].head, dtype=np.float64)
    pb_ht = np.array(mw @ arm.pose.bones["DEF-head"].tail, dtype=np.float64)
    for sa, sb in ((pb_hips, pb_sp1), (pb_sp1, pb_sp2), (pb_sp2, pb_neck), (pb_neck, pb_hh), (pb_hh, pb_ht)):
        d_clr = seg_seg_dist(sa, sb, shaft_a, shaft_b)
        min_body_clr = min(min_body_clr, d_clr)

anchor_xys_arr = np.asarray(anchor_xys)
xy_drift_cm = float(np.max(np.linalg.norm(anchor_xys_arr - anchor_xys_arr[0], axis=1))) * 100.0
max_ax_dev = float(max(ax_devs))
axial_slide_cm = (float(max(grip_r_zs)) - float(min(grip_r_zs))) * 100.0
mean_sep_err_cm = abs(float(np.mean(hand_seps)) - 0.48) * 100.0

assert max_ax_dev <= 0.5, f"axis deviation {{max_ax_dev:.3f}} deg > 0.5"
assert xy_drift_cm <= 0.5, f"anchor XY drift {{xy_drift_cm:.3f}} cm > 0.5"
assert axial_slide_cm <= 1.0, f"axial grip slide {{axial_slide_cm:.3f}} cm > 1.0"
assert mean_sep_err_cm <= 0.5, f"mean hand_sep error {{mean_sep_err_cm:.3f}} cm > 0.5"
assert min_body_clr >= 0.22, f"torso/head clearance {{min_body_clr:.4f}} m < 0.22"
print(f"WORLD_AXIS_360_OK yaw={{open_yaw_err_deg:.2f}} ax={{max_ax_dev:.3f}} xy={{xy_drift_cm:.3f}} slide={{axial_slide_cm:.3f}} sep_err={{mean_sep_err_cm:.3f}} noclr={{noclr_min:.4f}} clr={{min_body_clr:.4f}}")
""",
        encoding="utf-8",
    )
    aproc = _run_blender(blender_bin, [str(out_blend), "--python", str(audit_script)])
    assert "WORLD_AXIS_360_OK" in aproc.stdout
    for line in aproc.stdout.splitlines():
        if "WORLD_AXIS_360_OK" in line:
            print(line)


def test_motion_quality_gate_toe_sole_clearance_and_fallback(tmp_path: Path) -> None:
    """Issue #137: verify toe bone head/tail sole clearance across validate_motion & retarget_fbx, plus fallbacks."""
    blender_bin = _resolve_blender()
    test_rig = tmp_path / "test_rig.blend"
    rig_profile_path = REPO_ROOT / "configs" / "examples" / "rig_profiles" / "testrig54_staff.example.json"
    arp_profile_path = REPO_ROOT / "configs" / "rig_profiles" / "biped_arp_native.json"
    _run_blender(
        blender_bin,
        [
            "--python",
            str(SCRIPTS_LOCAL / "generate_test_rig.py"),
            "--",
            "--out",
            str(test_rig),
            "--rig-profile",
            str(rig_profile_path),
        ],
    )

    verify_script = tmp_path / "verify_toe_sole_137.py"
    verify_script.write_text(
        f"""\
import math
import sys
import bpy
from mathutils import Matrix

sys.path.insert(0, {str(SCRIPTS_LOCAL)!r})
import contract_schemas as cs
import ik_core as base
import retarget_fbx as rfbx
import validate_motion as vm

profile = base.load_rig_profile({str(rig_profile_path)!r})
arm = base.resolve_armature(profile)
mw = arm.matrix_world

# 1. Rest-pose parity (AC #4): measure_rest_sole_offsets preserves {{"L", "R"}} contract and matches toe clearance within 0.1 cm
sole_off = base.measure_rest_sole_offsets(arm, profile.footwear_meshes, def_bones=profile.def_bones)
assert set(sole_off.keys()) == {{"L", "R"}}, f"Unexpected sole_off keys: {{sole_off}}"
toe_off = base.measure_rest_toe_sole_offsets(arm, profile, reset_pose=False)
assert set(toe_off.keys()) == {{"L", "R"}}, f"Unexpected toe_off keys: {{toe_off}}"

for side in ("L", "R"):
    ankle_z = (mw @ arm.pose.bones[profile.resolve_def_bone(f"foot.{{side}}")].head).z
    pb_toe = arm.pose.bones[profile.resolve_def_bone(f"toe.{{side}}")]
    toe_z = min((mw @ pb_toe.head).z, (mw @ pb_toe.tail).z)
    ankle_clr_cm = (ankle_z - sole_off[side]) * 100.0
    toe_clr_cm = (toe_z - toe_off[side]) * 100.0
    diff_cm = abs(toe_clr_cm - ankle_clr_cm)
    assert diff_cm <= 0.1, f"Rest-pose toe vs ankle clearance mismatch on .{{side}}: {{diff_cm:.4f}} cm > 0.1 cm"

# 2. Synthetic pitched-toe fixture (AC #1 & #5):
#    Lift CTRL-root so ankle clearance sits at +2.0 cm, then pitch CTRL-foot.R downward until
#    effective toe-sole height reaches -3.0 cm.
base.reset_all_ctrl_bones(arm)
ankle_rest_clr_m = (mw @ arm.pose.bones["DEF-foot.R"].head).z - sole_off["R"]
root_lift_m = 0.020 - ankle_rest_clr_m

pb_root = arm.pose.bones["CTRL-root"]
pb_foot_r = arm.pose.bones["CTRL-foot.R"]
pb_root.location = (0.0, 0.0, root_lift_m)
bpy.context.view_layer.update()

# Binary-search foot pitch around world +X so DEF-toe.R reaches effective sole height -3.0 cm
# while DEF-foot.R ankle head remains at +2.0 cm.
foot_rest_rot = (mw @ arm.data.bones["CTRL-foot.R"].matrix_local).to_3x3()
lo_deg, hi_deg = 0.0, 60.0
for _ in range(30):
    mid_deg = 0.5 * (lo_deg + hi_deg)
    rot_w = Matrix.Rotation(math.radians(mid_deg), 3, "X") @ foot_rest_rot
    base.set_pose_bone_world_rot(arm, pb_foot_r, rot_w)
    bpy.context.view_layer.update()
    pb_toe_r = arm.pose.bones["DEF-toe.R"]
    toe_clr_m = min((mw @ pb_toe_r.head).z, (mw @ pb_toe_r.tail).z) - toe_off["R"]
    if toe_clr_m > -0.030:
        lo_deg = mid_deg
    else:
        hi_deg = mid_deg

bpy.context.view_layer.update()
ankle_r_cm = ((mw @ arm.pose.bones["DEF-foot.R"].head).z - sole_off["R"]) * 100.0
ankle_l_cm = ((mw @ arm.pose.bones["DEF-foot.L"].head).z - sole_off["L"]) * 100.0
pb_toe_r = arm.pose.bones["DEF-toe.R"]
toe_r_cm = (min((mw @ pb_toe_r.head).z, (mw @ pb_toe_r.tail).z) - toe_off["R"]) * 100.0
assert abs(ankle_r_cm - 2.0) <= 0.1, f"Expected ankle R clearance ~+2.0 cm, got {{ankle_r_cm:.3f}} cm"
assert abs(ankle_l_cm - 2.0) <= 0.1, f"Expected ankle L clearance ~+2.0 cm, got {{ankle_l_cm:.3f}} cm"
assert abs(toe_r_cm - (-3.0)) <= 0.1, f"Expected toe R clearance ~-3.0 cm, got {{toe_r_cm:.3f}} cm"

# Bake into a 5-frame Action
act = bpy.data.actions.new(name="test_pitched_toe_clip")
if arm.animation_data is None:
    arm.animation_data_create()
arm.animation_data.action = act
for fr in range(1, 6):
    bpy.context.scene.frame_set(fr)
    pb_root.keyframe_insert(data_path="location", frame=fr)
    pb_foot_r.keyframe_insert(data_path="rotation_euler", frame=fr)

# 2a. validate_motion.evaluate_action must fail biomechanics with min_sole_cm <= -2.5 cm
vm_rep = vm.evaluate_action(arm, "test_pitched_toe_clip", contract="unarmed", profile=profile)
assert vm_rep["biomechanics"]["min_sole_cm"] <= -2.5, f"validate_motion missed pitched toe: {{vm_rep['biomechanics']}}"
assert vm_rep["biomechanics"]["pass"] is False, f"Expected biomechanics FAIL: {{vm_rep['biomechanics']}}"
assert vm_rep["overall_pass"] is False, f"Expected overall_pass False: {{vm_rep}}"

# 2b. retarget_fbx.evaluate_fbx_action must match (both explicit toe_sole_offsets and default None auto-measure)
fbx_cfg = {{
    "arm_mode": "fk",
    "carry_hand": "R",
    "finger_mode": "none",
    "root_motion": "in-place",
    "foot_ik": "off",
}}
fbx_rep_explicit = rfbx.evaluate_fbx_action(
    arm, "test_pitched_toe_clip", fbx_cfg, profile, sole_off, None, None, toe_sole_offsets=toe_off
)
assert fbx_rep_explicit["metrics"]["min_sole_cm"] <= -2.5, f"retarget_fbx explicit missed pitched toe: {{fbx_rep_explicit}}"
fbx_rep_auto = rfbx.evaluate_fbx_action(
    arm, "test_pitched_toe_clip", fbx_cfg, profile, sole_off, None, None
)
assert fbx_rep_auto["metrics"]["min_sole_cm"] <= -2.5, f"retarget_fbx auto missed pitched toe: {{fbx_rep_auto}}"

# 3. Missing toe-bone fallback (AC #3): profile without resolved toe bones on armature falls back cleanly to ankle (+2.0 cm)
no_toe_dict = profile.to_json_dict()
no_toe_dict["def_bones"] = dict(no_toe_dict["def_bones"])
no_toe_dict["def_bones"]["toe.L"] = "DEF-missing_toe.L"
no_toe_dict["def_bones"]["toe.R"] = "DEF-missing_toe.R"
no_toe_profile = cs.coerce_rig_profile(no_toe_dict)
assert base.measure_rest_toe_sole_offsets(arm, no_toe_profile) == {{}}, "Expected empty toe offsets for missing toe bones"

vm_fallback = vm.evaluate_action(arm, "test_pitched_toe_clip", contract="unarmed", profile=no_toe_profile)
assert abs(vm_fallback["biomechanics"]["min_sole_cm"] - 2.0) <= 0.1, f"Fallback validate_motion mismatch: {{vm_fallback['biomechanics']}}"
assert vm_fallback["biomechanics"]["pass"] is True, f"Expected fallback biomechanics PASS: {{vm_fallback['biomechanics']}}"

fbx_fallback = rfbx.evaluate_fbx_action(
    arm, "test_pitched_toe_clip", fbx_cfg, no_toe_profile, sole_off, None, None
)
assert abs(fbx_fallback["metrics"]["min_sole_cm"] - 2.0) <= 0.1, f"Fallback retarget_fbx mismatch: {{fbx_fallback['metrics']}}"

# 4. Fail-closed check: missing foot def_bones with wrong def_prefix must raise KeyError (no 999.0 false pass)
bad_foot_dict = profile.to_json_dict()
bad_foot_dict["def_bones"] = {{k: v for k, v in bad_foot_dict["def_bones"].items() if k not in ("foot.L", "foot.R")}}
bad_foot_dict["engine_contract"] = dict(bad_foot_dict["engine_contract"], def_prefix="BAD_")
bad_foot_profile = cs.coerce_rig_profile(bad_foot_dict)
try:
    vm.evaluate_action(arm, "test_pitched_toe_clip", contract="unarmed", profile=bad_foot_profile)
except KeyError:
    pass
else:
    raise AssertionError("Expected KeyError when foot bones do not resolve on armature")

# 5. End-to-end ARP profile fallback: rename bones on TestRig54 to biped_arp_native def_bones
#    and verify both validate_motion and retarget_fbx fall back cleanly to ankle (+2.0 cm).
arp_profile = base.load_rig_profile({str(arp_profile_path)!r})
assert base.measure_rest_toe_sole_offsets(arm, arp_profile) == {{}}, "Expected empty toe offsets for biped_arp_native on non-ARP rig"
arp_rename = {{
    "DEF-root": arp_profile.def_bones["root"],
    "DEF-hips": arp_profile.def_bones["hips"],
    "DEF-spine.002": arp_profile.def_bones["chest"],
    "DEF-forearm.L": arp_profile.def_bones["forearm.L"],
    "DEF-hand.L": arp_profile.def_bones["hand.L"],
    "DEF-forearm.R": arp_profile.def_bones["forearm.R"],
    "DEF-hand.R": arp_profile.def_bones["hand.R"],
    "DEF-foot.L": arp_profile.def_bones["foot.L"],
    "DEF-foot.R": arp_profile.def_bones["foot.R"],
}}
for old_name, new_name in arp_rename.items():
    if old_name in arm.data.bones:
        arm.data.bones[old_name].name = new_name
bpy.context.view_layer.update()
arp_sole_off = base.measure_rest_sole_offsets(arm, arp_profile.footwear_meshes, def_bones=arp_profile.def_bones)
assert base.measure_rest_toe_sole_offsets(arm, arp_profile, reset_pose=False) == {{}}
vm_arp = vm.evaluate_action(arm, "test_pitched_toe_clip", contract="unarmed", profile=arp_profile)
assert abs(vm_arp["biomechanics"]["min_sole_cm"] - 2.0) <= 0.1, f"ARP validate_motion fallback mismatch: {{vm_arp['biomechanics']}}"
assert vm_arp["biomechanics"]["pass"] is True
fbx_arp = rfbx.evaluate_fbx_action(arm, "test_pitched_toe_clip", fbx_cfg, arp_profile, arp_sole_off, None, None)
assert abs(fbx_arp["metrics"]["min_sole_cm"] - 2.0) <= 0.1, f"ARP retarget_fbx fallback mismatch: {{fbx_arp['metrics']}}"

print(
    f"TOE_SOLE_137_OK ankle_r={{ankle_r_cm:.2f}} toe_r={{toe_r_cm:.2f}} "
    f"vm={{vm_rep['biomechanics']['min_sole_cm']}} fbx={{fbx_rep_explicit['metrics']['min_sole_cm']}} "
    f"fallback={{vm_fallback['biomechanics']['min_sole_cm']}} arp={{vm_arp['biomechanics']['min_sole_cm']}}"
)
""",
        encoding="utf-8",
    )
    proc = _run_blender(blender_bin, [str(test_rig), "--python", str(verify_script)])
    assert "TOE_SOLE_137_OK" in proc.stdout
    for line in proc.stdout.splitlines():
        if "TOE_SOLE_137_OK" in line:
            print(line)





