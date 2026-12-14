#!/usr/bin/env python3
"""Generate a minimal, MIT-licensed articulated biped + staff test rig (.blend).

Produces `TestRig54`, a contract-compatible subset of canonical 64-DEF-bone BYORig Pure-LBS
humanoid rigs (`BYORig64 ⊇ TestRig54`), matching `configs/rig_profiles/biped_arp_staff.json`:
  - `DEF-*` deformation tree: 54 Pure-`DEF-*` bones whose names and `(bone, parent)` edges
    match `BYORig64` 1:1 (including `DEF-weapon_root` under `DEF-spine.001`), omitting only
    `BYORig64`'s 10 production skinning twist/helper `DEF-*` bones (`shoulder_helper`,
    `upper_arm_twist.01`, `elbow_helper`, `forearm_twist.01/02`).
  - Control/mechanism layer: omits `BYORig64`'s auto-clavicle (`MCH-clavicle_auto.L/R`,
    `MCH-arm_dir.L/R`), Blender IK helpers (`CTRL-hand_IK.L/R`, `CTRL-elbow_pole.L/R`), and
    `CTRL-upper_arm` decoupling, while preserving `LOCAL` `LIMIT_LOCATION` weapon-rail
    constraints on `MCH-grip.L/R` (`X=0, Z=0, Y∈[-0.963, +0.963]`).
  - `BYORig64`-aligned limb local `+Z` axis orientation (`thigh/shin` -> `-Y`,
    `upper_arm/forearm/hand` -> `+Y`, `clavicle/foot/toe` -> `+Z`), explicit Pure-LBS Armature
    modifiers (`use_deform_preserve_volume = False`), low-poly proxy body mesh, and 2.14m staff
    mesh for `retarget_coupled_ik.py`, `retarget_fbx.py`, and decoupled glTF 2.0 export.

Usage:
    blender -b --python-exit-code 1 --python scripts/local/generate_test_rig.py -- \
        --out /tmp/byomocap_test_rig.blend
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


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

DEFAULT_WEAPON_LENGTH_M = 2.14
WEAPON_RAIL_SLIDE_LIMIT_M = round(max(0.15, DEFAULT_WEAPON_LENGTH_M * 0.45), 4)  # 0.963 m (matches BYORig)


def build_rig_and_meshes() -> bpy.types.Object:
    # Standard facing -Y, +Z up, +X character's left (matches Blender humanoid convention)
    arm_data = bpy.data.armatures.new("Character_Rig")
    arm = bpy.data.objects.new("Character_Rig", arm_data)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    # Core skeleton definition: (base_name, head, tail, parent_base_name)
    core_specs = [
        ("root",        (0.00, 0.00, 0.00), (0.00, 0.20, 0.00), None),
        ("hips",        (0.00, 0.00, 0.95), (0.00, 0.00, 1.07), "root"),
        ("spine.001",   (0.00, 0.00, 1.07), (0.00, 0.00, 1.21), "hips"),
        ("spine.002",   (0.00, 0.00, 1.21), (0.00, 0.00, 1.37), "spine.001"),
        ("spine.003",   (0.00, 0.00, 1.37), (0.00, 0.00, 1.49), "spine.002"),
        ("neck",        (0.00, 0.00, 1.49), (0.00, 0.00, 1.58), "spine.003"),
        ("head",        (0.00, 0.00, 1.58), (0.00, 0.00, 1.78), "neck"),
    ]

    # Legs & arms (mirror X: +X is L, -X is R)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        core_specs.extend([
            (f"thigh.{side}",     (sx * 0.10, 0.00, 0.93), (sx * 0.10, 0.00, 0.51), "hips"),
            (f"shin.{side}",      (sx * 0.10, 0.00, 0.51), (sx * 0.10, 0.01, 0.08), f"thigh.{side}"),
            (f"foot.{side}",      (sx * 0.10, 0.01, 0.08), (sx * 0.10, -0.14, 0.02), f"shin.{side}"),
            (f"toe.{side}",       (sx * 0.10, -0.14, 0.02), (sx * 0.10, -0.22, 0.02), f"foot.{side}"),
            (f"clavicle.{side}",  (sx * 0.03, 0.00, 1.45), (sx * 0.18, 0.00, 1.45), "spine.003"),
            (f"upper_arm.{side}", (sx * 0.18, 0.00, 1.45), (sx * 0.46, 0.01, 1.45), f"clavicle.{side}"),
            (f"forearm.{side}",   (sx * 0.46, 0.01, 1.45), (sx * 0.72, 0.00, 1.45), f"upper_arm.{side}"),
            (f"hand.{side}",      (sx * 0.72, 0.00, 1.45), (sx * 0.81, 0.00, 1.45), f"forearm.{side}"),
        ])

        # 5 fingers x 3 segments extending outward along +X (L) / -X (R) with palm facing -Z (down in T-pose)
        # and thumb/index toward -Y (anterior), matching palm-down BYORig64 humanoid rigs with DEF-hand
        # aligned to elbow_out (palm_n_loc ~= -X on L / +X on R, staff_ax_loc ~= -Z in hand-local space).
        finger_layout = [
            ("thumb",  -0.035, -0.012, (0.030, 0.028, 0.024)),
            ("index",  -0.028,  0.000, (0.036, 0.026, 0.020)),
            ("middle", -0.008,  0.003, (0.040, 0.028, 0.021)),
            ("ring",    0.012,  0.000, (0.037, 0.026, 0.020)),
            ("pinky",   0.030, -0.004, (0.030, 0.021, 0.017)),
        ]
        for fname, fy, fz, lens in finger_layout:
            base_x = 0.75 if fname == "thumb" else 0.805
            p_name = f"hand.{side}"
            cx = base_x
            for seg_idx, seg_len in enumerate(lens, 1):
                seg = f"{seg_idx:02d}"
                nx = cx + seg_len
                bname = f"{fname}.{seg}.{side}"
                core_specs.append((
                    bname,
                    (sx * cx, fy, 1.45 + fz),
                    (sx * nx, fy, 1.45 + fz),
                    p_name,
                ))
                p_name = bname
                cx = nx

    # Create CTRL hierarchy
    ctrl_map = {}
    for bname, h, t, par in core_specs:
        par_b = ctrl_map[par] if par else None
        base_seg = bname.rsplit(".", 1)[0] if bname.endswith((".L", ".R")) else bname
        # Align limb local +Z axes 1:1 with BYORig64; fingers keep roll=0.0 so local +Z is +Z (dorsal)
        # and negative local-X flexion curls fingers downward toward -Z (palm-down in T-pose,
        # matching ik_core.HAND_PRESETS and palm-down BYORig64 hand-local palm_n_loc = -X_L / +X_R).
        z_ax = _BYORIG_LIMB_Z_AXES.get(base_seg)
        ctrl_map[bname] = _add_bone(eb, f"CTRL-{bname}", h, t, parent=par_b, deform=False, roll=0.0, z_axis=z_ax)

    # Weapon rail & grip anchors under CTRL-root
    ctrl_w = _add_bone(eb, "CTRL-weapon", (0.0, 0.0, 1.00), (0.0, 1.00, 1.00), parent=ctrl_map["root"], deform=False)
    _add_bone(eb, "MCH-grip.R", (0.0, 0.00, 1.00), (0.0, 0.10, 1.00), parent=ctrl_w, deform=False)
    _add_bone(eb, "MCH-grip.L", (0.0, 0.28, 1.00), (0.0, 0.38, 1.00), parent=ctrl_w, deform=False)

    # Create parallel DEF hierarchy (only DEF-* bones deform & export to glTF; strict subset of BYORig64)
    def_map = {}
    for bname, h, t, par in core_specs:
        par_b = def_map[par] if par else None
        roll = ctrl_map[bname].roll
        def_map[bname] = _add_bone(eb, f"DEF-{bname}", h, t, parent=par_b, deform=True, roll=roll)
    _add_bone(eb, "DEF-weapon_root", (0.0, 0.0, 1.00), (0.0, 1.00, 1.00), parent=def_map["spine.001"], deform=True)

    # Wire COPY_TRANSFORMS constraints (DEF-* -> CTRL-*) and weapon-rail LIMIT_LOCATION constraints in Pose mode
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
        if pb.name.startswith("DEF-"):
            ctrl_name = "CTRL-weapon" if pb.name == "DEF-weapon_root" else ("CTRL-" + pb.name[4:])
            if ctrl_name in arm.pose.bones:
                con = pb.constraints.new("COPY_TRANSFORMS")
                con.target = arm
                con.subtarget = ctrl_name
    for mch_bn in ("MCH-grip.L", "MCH-grip.R"):
        c_lim = arm.pose.bones[mch_bn].constraints.new("LIMIT_LOCATION")
        c_lim.use_min_x = c_lim.use_max_x = True
        c_lim.min_x = c_lim.max_x = 0.0
        c_lim.use_min_z = c_lim.use_max_z = True
        c_lim.min_z = c_lim.max_z = 0.0
        c_lim.use_min_y = c_lim.use_max_y = True
        c_lim.min_y = -WEAPON_RAIL_SLIDE_LIMIT_M
        c_lim.max_y = +WEAPON_RAIL_SLIDE_LIMIT_M
        c_lim.owner_space = "LOCAL"

    bpy.ops.object.mode_set(mode="OBJECT")

    # Build lightweight articulated proxy body mesh skinned to DEF-* bones
    body_parts = [
        ("DEF-hips",        0.13, 0.13),
        ("DEF-spine.001",   0.13, 0.14),
        ("DEF-spine.002",   0.15, 0.16),
        ("DEF-spine.003",   0.14, 0.12),
        ("DEF-neck",        0.055, 0.055),
        ("DEF-head",        0.10, 0.10),
    ]
    for side in ("L", "R"):
        body_parts.extend([
            (f"DEF-thigh.{side}",     0.075, 0.060),
            (f"DEF-shin.{side}",      0.055, 0.042),
            (f"DEF-foot.{side}",      0.045, 0.040),
            (f"DEF-upper_arm.{side}", 0.050, 0.042),
            (f"DEF-forearm.{side}",   0.040, 0.032),
            (f"DEF-hand.{side}",      0.032, 0.026),
        ])

    created_objs = []
    mat_body = bpy.data.materials.new("ProxyBodyMat")
    mat_body.use_nodes = True
    bsdf = mat_body.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.16, 0.20, 0.27, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.65

    for def_name, r1, r2 in body_parts:
        b = arm.data.bones[def_name]
        h = b.head_local
        t = b.tail_local
        vec = t - h
        length = max(vec.length, 0.03)
        mid = (h + t) * 0.5
        bpy.ops.mesh.primitive_cone_add(
            vertices=12,
            radius1=r1,
            radius2=r2,
            depth=length,
            location=mid,
        )
        obj = bpy.context.active_object
        obj.name = f"Character_Part_{def_name}"
        rot_q = Vector((0, 0, 1)).rotation_difference(vec.normalized())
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
    body_obj.name = "Character_ProxyBody"
    body_obj.parent = arm
    mod = body_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    mod.use_deform_preserve_volume = False

    # Build 2.14m rigid bo staff mesh skinned to DEF-weapon_root (aligned along +Y from y=-1.07 to +1.07)
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=16,
        radius=0.019,
        depth=DEFAULT_WEAPON_LENGTH_M,
        location=(0.0, 0.0, 1.00),
        rotation=(math.pi / 2.0, 0.0, 0.0),
    )
    staff_obj = bpy.context.active_object
    staff_obj.name = "Weapon_Staff"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    vg_w = staff_obj.vertex_groups.new(name="DEF-weapon_root")
    vg_w.add(list(range(len(staff_obj.data.vertices))), 1.0, "REPLACE")
    mat_staff = bpy.data.materials.new("StaffWoodMat")
    mat_staff.use_nodes = True
    bsdf_s = mat_staff.node_tree.nodes.get("Principled BSDF")
    if bsdf_s:
        bsdf_s.inputs["Base Color"].default_value = (0.48, 0.24, 0.12, 1.0)
        bsdf_s.inputs["Roughness"].default_value = 0.5
    staff_obj.data.materials.append(mat_staff)
    staff_obj.parent = arm
    mod_w = staff_obj.modifiers.new("Armature", "ARMATURE")
    mod_w.object = arm
    mod_w.use_deform_preserve_volume = False

    return arm


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Generate a minimal MIT-licensed BYOMocap test rig (.blend)")
    ap.add_argument("--out", required=True, help="Output .blend path")
    args = ap.parse_args(argv)

    _clear_scene()
    build_rig_and_meshes()
    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_p))
    print(f"GENERATED_TEST_RIG={out_p}", flush=True)


if __name__ == "__main__":
    main()
