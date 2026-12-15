#!/usr/bin/env python3
"""Generate a minimal, MIT-licensed articulated biped + data-driven weapon test rig (.blend).

Produces `TestRig54`, a fixed 1.78 m 45-degree A-pose smoke-test mannequin prototype that is a
contract-compatible subset of canonical 64-DEF-bone BYORig Pure-LBS humanoid rigs
(`BYORig64 ⊇ TestRig54`), driven by a required `--rig-profile` JSON (custom production
character proportions belong in BYORig):
  - `DEF-*` deformation tree: 54 Pure-`DEF-*` bones whose names and `(bone, parent)` edges
    match `BYORig64` 1:1 (including `DEF-weapon_root` under `DEF-spine.001`), omitting only
    `BYORig64`'s 10 production skinning twist/helper `DEF-*` bones (`shoulder_helper`,
    `upper_arm_twist.01`, `elbow_helper`, `forearm_twist.01/02`).
  - Control/mechanism layer: omits `BYORig64`'s auto-clavicle (`MCH-clavicle_auto.L/R`,
    `MCH-arm_dir.L/R`), Blender IK helpers (`CTRL-hand_IK.L/R`, `CTRL-elbow_pole.L/R`), and
    `CTRL-upper_arm` decoupling, while preserving rest-offset-compensated `LOCAL`
    `LIMIT_LOCATION` weapon-rail constraints on `MCH-grip.R` (`[min_m, max_m]`) and
    `MCH-grip.L` (`[min_m - grip_l_rest_offset_y, max_m - grip_l_rest_offset_y]`) sourced
    strictly from `RigProfile.weapon_spec`.
  - `BYORig64`-aligned limb local `+Z` axis orientation (`thigh/shin` -> `-Y`,
    `upper_arm/forearm/hand` -> `+Y`, `clavicle/foot/toe` -> `+Z`), explicit Pure-LBS Armature
    modifiers (`use_deform_preserve_volume = False`), low-poly proxy body mesh, and optional
    data-driven rigid weapon cylinder mesh for `retarget_coupled_ik.py`, `retarget_fbx.py`,
    and decoupled glTF 2.0 export.

Usage:
    blender -b --python-exit-code 1 --python scripts/local/generate_test_rig.py -- \
        --rig-profile path/to/rig_profile.json \
        --out /tmp/byomocap_test_rig.blend
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SCRIPT_DIR.parents[1]
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import contract_schemas as cs  # noqa: E402

DEFAULT_ARMATURE_NAME = "Character_Rig"
DEFAULT_CHARACTER_MESH_PREFIX = "Character_"
DEFAULT_WEAPON_MESH_NAME = "Weapon_Prop"

# Limb local +Z axis conventions matching BYORig `rig_biped_core.py` (`+X` left, `-Y` forward, `+Z` up).
_BYORIG_LIMB_Z_AXES: dict[str, tuple[float, float, float]] = {
    "thigh": (0.0, -1.0, 0.0),      # anterior (-Y)
    "shin": (0.0, -1.0, 0.0),       # anterior (-Y)
    "foot": (0.0, 0.0, 1.0),        # dorsal up (+Z)
    "toe": (0.0, 0.0, 1.0),         # dorsal up (+Z)
    "clavicle": (0.0, 0.0, 1.0),    # superior up (+Z)
    "upper_arm": (0.0, 1.0, 0.0),   # posterior elbow_out (+Y)
    "forearm": (0.0, 1.0, 0.0),     # posterior elbow_out (+Y)
    "hand": (0.0, 1.0, 0.0),        # posterior elbow_out (+Y)
}

# 45-deg A-pose arm rest parameters matching BYORig64 (35-45 deg A-pose + 5-10 deg posterior elbow micro-bend)
TEST_RIG_ARM_APOSE_DROP_DEG = 45.0  # Arm downward drop angle from horizontal (deg)
TEST_RIG_CLAVICLE_HEAD_L_M: tuple[float, float, float] = (0.03, 0.00, 1.45)
TEST_RIG_SHOULDER_HEAD_L_M: tuple[float, float, float] = (0.18, 0.00, 1.45)
TEST_RIG_UPPER_ARM_LEN_M = 0.28  # XZ-projected upper-arm span (m; 3D length ~0.2807 m with elbow Y offset)
TEST_RIG_FOREARM_LEN_M = 0.26  # XZ-projected forearm span (m; 3D length ~0.2608 m with elbow Y offset)
TEST_RIG_HAND_LEN_M = 0.09
TEST_RIG_ELBOW_POSTERIOR_OFFSET_Y_M = 0.02  # ~8.5 deg posterior elbow micro-bend (world +Y is posterior)
TEST_RIG_THUMB_AXIAL_OFFSET_M = 0.030  # Thumb metacarpal axial offset along hand local +Y (distal) from wrist (m)
TEST_RIG_FINGER_AXIAL_OFFSET_M = 0.085  # Fingers 2-5 MCP axial offset along hand local +Y (distal) from wrist (m)

_APOSE_COS = math.cos(math.radians(TEST_RIG_ARM_APOSE_DROP_DEG))
_APOSE_SIN = math.sin(math.radians(TEST_RIG_ARM_APOSE_DROP_DEG))
_ELBOW_L_M: tuple[float, float, float] = (
    TEST_RIG_SHOULDER_HEAD_L_M[0] + TEST_RIG_UPPER_ARM_LEN_M * _APOSE_COS,
    TEST_RIG_ELBOW_POSTERIOR_OFFSET_Y_M,
    TEST_RIG_SHOULDER_HEAD_L_M[2] - TEST_RIG_UPPER_ARM_LEN_M * _APOSE_SIN,
)
_WRIST_L_M: tuple[float, float, float] = (
    _ELBOW_L_M[0] + TEST_RIG_FOREARM_LEN_M * _APOSE_COS,
    TEST_RIG_SHOULDER_HEAD_L_M[1],
    _ELBOW_L_M[2] - TEST_RIG_FOREARM_LEN_M * _APOSE_SIN,
)
_HAND_TIP_L_M: tuple[float, float, float] = (
    _WRIST_L_M[0] + TEST_RIG_HAND_LEN_M * _APOSE_COS,
    TEST_RIG_SHOULDER_HEAD_L_M[1],
    _WRIST_L_M[2] - TEST_RIG_HAND_LEN_M * _APOSE_SIN,
)

# TestRig54 proxy mannequin anatomical bone layout (asset-independent smoke-test skeleton geometry, meters)
TEST_RIG_SPINE_BONES: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], str | None], ...] = (
    ("root",        (0.00, 0.00, 0.00), (0.00, 0.20, 0.00), None),
    ("hips",        (0.00, 0.00, 0.95), (0.00, 0.00, 1.07), "root"),
    ("spine.001",   (0.00, 0.00, 1.07), (0.00, 0.00, 1.21), "hips"),
    ("spine.002",   (0.00, 0.00, 1.21), (0.00, 0.00, 1.37), "spine.001"),
    ("spine.003",   (0.00, 0.00, 1.37), (0.00, 0.00, 1.49), "spine.002"),
    ("neck",        (0.00, 0.00, 1.49), (0.00, 0.00, 1.58), "spine.003"),
    ("head",        (0.00, 0.00, 1.58), (0.00, 0.00, 1.78), "neck"),
)
TEST_RIG_LIMB_BONES_L: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], str], ...] = (
    ("thigh",     (0.10,  0.00, 0.93), (0.10,  0.00, 0.51), "hips"),
    ("shin",      (0.10,  0.00, 0.51), (0.10,  0.01, 0.08), "thigh"),
    ("foot",      (0.10,  0.01, 0.08), (0.10, -0.14, 0.02), "shin"),
    ("toe",       (0.10, -0.14, 0.02), (0.10, -0.22, 0.02), "foot"),
    ("clavicle",  TEST_RIG_CLAVICLE_HEAD_L_M, TEST_RIG_SHOULDER_HEAD_L_M, "spine.003"),
    ("upper_arm", TEST_RIG_SHOULDER_HEAD_L_M, _ELBOW_L_M, "clavicle"),
    ("forearm",   _ELBOW_L_M, _WRIST_L_M, "upper_arm"),
    ("hand",      _WRIST_L_M, _HAND_TIP_L_M, "forearm"),
)
# 5 fingers x 3 phalanges in 45-deg A-pose hand-local frame (lat: world +Y posterior; dorsal: finger local +Z, palm-down)
TEST_RIG_FINGER_LAYOUT: tuple[tuple[str, float, float, tuple[float, float, float]], ...] = (
    ("thumb",  -0.035, -0.012, (0.030, 0.028, 0.024)),
    ("index",  -0.028,  0.000, (0.036, 0.026, 0.020)),
    ("middle", -0.008,  0.003, (0.040, 0.028, 0.021)),
    ("ring",    0.012,  0.000, (0.037, 0.026, 0.020)),
    ("pinky",   0.030, -0.004, (0.030, 0.021, 0.017)),
)

# Weapon rail & helper anchor viewport placement constants (asset-independent)
TEST_RIG_WEAPON_REST_Z_M = 1.00  # Neutral waist height (m) for TestRig54 weapon rail axis
TEST_RIG_GRIP_DISPLAY_LEN_M = 0.10  # Viewport display length (m) for MCH-grip.L/R helper bones

# Proxy mannequin mesh & material constants (asset-independent smoke-test visuals)
PROXY_MIN_BONE_LEN_M = 0.03  # Lower clamp (m) on proxy body limb cone depth
PROXY_BODY_CONE_VERTS = 12  # Radial segments for proxy mannequin limb cones
PROXY_WEAPON_CYL_VERTS = 16  # Radial segments for proxy weapon cylinder
PROXY_BODY_COLOR_RGBA: tuple[float, float, float, float] = (0.16, 0.20, 0.27, 1.0)
PROXY_BODY_ROUGHNESS = 0.65
PROXY_WEAPON_COLOR_RGBA: tuple[float, float, float, float] = (0.48, 0.24, 0.12, 1.0)
PROXY_WEAPON_ROUGHNESS = 0.50
PROXY_BODY_RADII_TORSO: tuple[tuple[str, float, float], ...] = (
    ("DEF-hips",      0.13,  0.13),
    ("DEF-spine.001", 0.13,  0.14),
    ("DEF-spine.002", 0.15,  0.16),
    ("DEF-spine.003", 0.14,  0.12),
    ("DEF-neck",      0.055, 0.055),
    ("DEF-head",      0.10,  0.10),
)
PROXY_BODY_RADII_LIMB: tuple[tuple[str, float, float], ...] = (
    ("thigh",     0.075, 0.060),
    ("shin",      0.055, 0.042),
    ("foot",      0.045, 0.040),
    ("upper_arm", 0.050, 0.042),
    ("forearm",   0.040, 0.032),
    ("hand",      0.032, 0.026),
)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _add_bone(
    eb,
    name: str,
    head,
    tail,
    parent=None,
    deform: bool = False,
    roll: float = 0.0,
    z_axis=None,
):
    b = eb.new(name)
    b.head = Vector(head)
    b.tail = Vector(tail)
    if z_axis is not None:
        b.align_roll(Vector(z_axis))
    else:
        b.roll = roll
    b.use_deform = deform
    b.use_connect = False
    if parent is not None:
        b.parent = parent
    return b


def _resolve_profile_path(raw_path: str) -> Path:
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        raise ValueError("RigProfile path is required; pass --rig-profile <path.json>.")
    p = Path(cleaned)
    if p.is_file():
        return p.resolve()
    alt = REPO_ROOT / p
    if alt.is_file():
        return alt.resolve()
    raise FileNotFoundError(f"RigProfile not found: {raw_path}")


def build_rig_and_meshes(rig_profile: cs.RigProfile) -> bpy.types.Object:
    """Build `TestRig54` armature, proxy body, and data-driven weapon rail from `rig_profile`."""
    arm_name = rig_profile.armature_name or DEFAULT_ARMATURE_NAME
    ws = rig_profile.weapon_spec

    # Standard facing -Y, +Z up, +X character's left (matches Blender humanoid convention)
    arm_data = bpy.data.armatures.new(arm_name)
    arm = bpy.data.objects.new(arm_name, arm_data)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    core_specs: list[
        tuple[
            str,
            tuple[float, float, float],
            tuple[float, float, float],
            str | None,
            tuple[float, float, float] | None,
        ]
    ] = [(bname, h, t, par, None) for bname, h, t, par in TEST_RIG_SPINE_BONES]

    # Legs, 45-deg A-pose arms, and articulated 5-finger hands (mirror X: +X is L, -X is R)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        for seg_name, h, t, par_base in TEST_RIG_LIMB_BONES_L:
            par_name = par_base if par_base in ("hips", "spine.003") else f"{par_base}.{side}"
            core_specs.append(
                (
                    f"{seg_name}.{side}",
                    (sx * h[0], h[1], h[2]),
                    (sx * t[0], t[1], t[2]),
                    par_name,
                    _BYORIG_LIMB_Z_AXES.get(seg_name),
                )
            )

        wrist_pos = Vector((sx * _WRIST_L_M[0], _WRIST_L_M[1], _WRIST_L_M[2]))
        hand_fwd = Vector((sx * _APOSE_COS, 0.0, -_APOSE_SIN))
        hand_lat = Vector((0.0, 1.0, 0.0))
        hand_dorsal = Vector((sx * _APOSE_SIN, 0.0, _APOSE_COS))
        dorsal_z = (hand_dorsal.x, hand_dorsal.y, hand_dorsal.z)

        for fname, fy, fz, lens in TEST_RIG_FINGER_LAYOUT:
            axial = TEST_RIG_THUMB_AXIAL_OFFSET_M if fname == "thumb" else TEST_RIG_FINGER_AXIAL_OFFSET_M
            p_name = f"hand.{side}"
            for seg_idx, seg_len in enumerate(lens, 1):
                seg = f"{seg_idx:02d}"
                h_vec = wrist_pos + hand_fwd * axial + hand_lat * fy + hand_dorsal * fz
                t_vec = h_vec + hand_fwd * seg_len
                bname = f"{fname}.{seg}.{side}"
                core_specs.append(
                    (
                        bname,
                        (h_vec.x, h_vec.y, h_vec.z),
                        (t_vec.x, t_vec.y, t_vec.z),
                        p_name,
                        dorsal_z,
                    )
                )
                p_name = bname
                axial += seg_len

    # Create CTRL hierarchy
    ctrl_map = {}
    for bname, h, t, par, z_ax in core_specs:
        par_b = ctrl_map[par] if par else None
        ctrl_map[bname] = _add_bone(
            eb, f"{cs.DEFAULT_BODY_CTRL_PREFIX}{bname}", h, t, parent=par_b, deform=False, roll=0.0, z_axis=z_ax
        )

    # Create parallel DEF hierarchy (only DEF-* bones deform & export to glTF; strict subset of BYORig64)
    def_map = {}
    for bname, h, t, par, _z_ax in core_specs:
        par_b = def_map[par] if par else None
        roll = ctrl_map[bname].roll
        def_map[bname] = _add_bone(
            eb, f"{cs.DEFAULT_DEF_PREFIX}{bname}", h, t, parent=par_b, deform=True, roll=roll
        )

    # Data-driven weapon rail & grip anchors under CTRL-root (and weapon_socket under parent_bone)
    if ws.enabled:
        assert ws.grip_l_rest_offset_y is not None
        assert ws.length_m is not None
        assert ws.grip_radius_m is not None
        grip_l_off = ws.grip_l_rest_offset_y
        ctrl_w = _add_bone(
            eb,
            ws.ctrl_weapon_bone,
            (0.0, 0.0, TEST_RIG_WEAPON_REST_Z_M),
            (0.0, 1.0, TEST_RIG_WEAPON_REST_Z_M),
            parent=ctrl_map["root"],
            deform=False,
        )
        _add_bone(
            eb,
            ws.mch_grip_r_bone,
            (0.0, 0.0, TEST_RIG_WEAPON_REST_Z_M),
            (0.0, TEST_RIG_GRIP_DISPLAY_LEN_M, TEST_RIG_WEAPON_REST_Z_M),
            parent=ctrl_w,
            deform=False,
        )
        _add_bone(
            eb,
            ws.mch_grip_l_bone,
            (0.0, grip_l_off, TEST_RIG_WEAPON_REST_Z_M),
            (0.0, grip_l_off + TEST_RIG_GRIP_DISPLAY_LEN_M, TEST_RIG_WEAPON_REST_Z_M),
            parent=ctrl_w,
            deform=False,
        )
        if ws.parent_bone not in eb:
            raise ValueError(
                f"weapon_spec.parent_bone={ws.parent_bone!r} not found in TestRig54 armature edit bones."
            )
        socket_parent_eb = eb[ws.parent_bone]
        _add_bone(
            eb,
            ws.weapon_socket,
            (0.0, 0.0, TEST_RIG_WEAPON_REST_Z_M),
            (0.0, 1.0, TEST_RIG_WEAPON_REST_Z_M),
            parent=socket_parent_eb,
            deform=True,
        )

    # Wire COPY_TRANSFORMS constraints (DEF-* -> CTRL-*) and data-driven weapon-rail LIMIT_LOCATION constraints
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
        ctrl_name: str | None = None
        if ws.enabled and pb.name == ws.weapon_socket:
            ctrl_name = ws.ctrl_weapon_bone
        elif pb.name.startswith(cs.DEFAULT_DEF_PREFIX):
            ctrl_name = f"{cs.DEFAULT_BODY_CTRL_PREFIX}{pb.name.removeprefix(cs.DEFAULT_DEF_PREFIX)}"
        if ctrl_name is not None and ctrl_name in arm.pose.bones:
            con = pb.constraints.new("COPY_TRANSFORMS")
            con.target = arm
            con.subtarget = ctrl_name

    if ws.enabled:
        assert ws.grip_l_rest_offset_y is not None
        grip_r_min_y, grip_r_max_y = ws.grip_local_y_bounds(0.0)
        grip_l_min_y, grip_l_max_y = ws.grip_local_y_bounds(ws.grip_l_rest_offset_y)
        for mch_bn, lo_y, hi_y in (
            (ws.mch_grip_r_bone, grip_r_min_y, grip_r_max_y),
            (ws.mch_grip_l_bone, grip_l_min_y, grip_l_max_y),
        ):
            c_lim = arm.pose.bones[mch_bn].constraints.new("LIMIT_LOCATION")
            c_lim.use_min_x = c_lim.use_max_x = True
            c_lim.min_x = c_lim.max_x = 0.0
            c_lim.use_min_z = c_lim.use_max_z = True
            c_lim.min_z = c_lim.max_z = 0.0
            c_lim.use_min_y = c_lim.use_max_y = True
            c_lim.min_y = lo_y
            c_lim.max_y = hi_y
            c_lim.owner_space = "LOCAL"

    bpy.ops.object.mode_set(mode="OBJECT")

    # Build lightweight articulated proxy body mesh skinned to DEF-* bones
    body_parts: list[tuple[str, float, float]] = list(PROXY_BODY_RADII_TORSO)
    for side in ("L", "R"):
        for seg_name, r1, r2 in PROXY_BODY_RADII_LIMB:
            body_parts.append((f"{cs.DEFAULT_DEF_PREFIX}{seg_name}.{side}", r1, r2))

    created_objs = []
    mat_body = bpy.data.materials.new("ProxyBodyMat")
    mat_body.use_nodes = True
    bsdf = mat_body.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = PROXY_BODY_COLOR_RGBA
        bsdf.inputs["Roughness"].default_value = PROXY_BODY_ROUGHNESS

    for def_name, r1, r2 in body_parts:
        b = arm.data.bones[def_name]
        h = b.head_local
        t = b.tail_local
        vec = t - h
        length = max(vec.length, PROXY_MIN_BONE_LEN_M)
        mid = (h + t) * 0.5
        bpy.ops.mesh.primitive_cone_add(
            vertices=PROXY_BODY_CONE_VERTS,
            radius1=r1,
            radius2=r2,
            depth=length,
            location=mid,
        )
        obj = bpy.context.active_object
        obj.name = f"Character_Part_{def_name}"
        rot_q = Vector((0.0, 0.0, 1.0)).rotation_difference(vec.normalized())
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = rot_q
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        vg = obj.vertex_groups.new(name=def_name)
        vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
        obj.data.materials.append(mat_body)
        created_objs.append(obj)

    bpy.ops.object.select_all(action="DESELECT")
    for o in created_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = created_objs[0]
    bpy.ops.object.join()
    body_obj = bpy.context.active_object
    body_prefix = rig_profile.character_mesh_prefix or DEFAULT_CHARACTER_MESH_PREFIX
    body_obj.name = f"{body_prefix}ProxyBody"
    body_obj.parent = arm
    mod = body_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    mod.use_deform_preserve_volume = False

    # Build data-driven rigid weapon cylinder mesh skinned to weapon_socket (aligned along +Y)
    if ws.enabled:
        assert ws.length_m is not None
        assert ws.grip_radius_m is not None
        assert ws.rail_bounds_y is not None
        rail_mid_y = (ws.rail_bounds_y[0] + ws.rail_bounds_y[1]) * 0.5
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=PROXY_WEAPON_CYL_VERTS,
            radius=ws.grip_radius_m,
            depth=ws.length_m,
            location=(0.0, rail_mid_y, TEST_RIG_WEAPON_REST_Z_M),
            rotation=(math.pi * 0.5, 0.0, 0.0),
        )
        weapon_obj = bpy.context.active_object
        weapon_obj.name = rig_profile.weapon_mesh_name or DEFAULT_WEAPON_MESH_NAME
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        vg_w = weapon_obj.vertex_groups.new(name=ws.weapon_socket)
        vg_w.add(list(range(len(weapon_obj.data.vertices))), 1.0, "REPLACE")
        mat_weapon = bpy.data.materials.new("WeaponProxyMat")
        mat_weapon.use_nodes = True
        bsdf_w = mat_weapon.node_tree.nodes.get("Principled BSDF")
        if bsdf_w:
            bsdf_w.inputs["Base Color"].default_value = PROXY_WEAPON_COLOR_RGBA
            bsdf_w.inputs["Roughness"].default_value = PROXY_WEAPON_ROUGHNESS
        weapon_obj.data.materials.append(mat_weapon)
        weapon_obj.parent = arm
        mod_w = weapon_obj.modifiers.new("Armature", "ARMATURE")
        mod_w.object = arm
        mod_w.use_deform_preserve_volume = False

    return arm


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Generate a minimal MIT-licensed BYOMocap test rig (.blend)")
    ap.add_argument("--out", required=True, help="Output .blend path")
    ap.add_argument(
        "--rig-profile",
        required=True,
        help="Required target RigProfile JSON supplying data-driven weapon_spec geometry & rail_bounds_y",
    )
    args = ap.parse_args(argv)

    profile_path = _resolve_profile_path(args.rig_profile)
    rig_profile = cs.RigProfile.from_json_file(profile_path)
    _clear_scene()
    build_rig_and_meshes(rig_profile)
    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_p))
    print(f"GENERATED_TEST_RIG={out_p}", flush=True)


if __name__ == "__main__":
    main()
