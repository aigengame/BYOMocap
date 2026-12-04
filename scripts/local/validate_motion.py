"""BYOMocap — Gate-4 Dual-Gate Motion Validator (`validate_motion.py`).

Enforces BOTH:
  - Hard Gate A (Biomechanical Integrity): wrist bend `wb`, forearm twist `tw`,
    torso clearance `ch`, hand-to-weapon grip error `ge`, sole floor grounding.
  - Hard Gate B (Gameplay Action Contract):
    Measures weapon sweep azimuth span, active-phase elevation |pitch|,
    peak weapon-tip angular velocity, and forward (-Y) attack reach.
  - Soft Gate (4-View Auto Contact Sheet):
    Renders Front / Side / Top / 3rd-Person GameCam across 4 automatically
    selected phase frames via headless Blender EEVEE.

Usage:
  blender --background character.blend --python scripts/local/validate_motion.py -- \
      --action staff_light_thrust --rig-profile configs/rig_profiles/biped_arp_staff.json \
      --out-dir /tmp/gate4_eval --tag thrust
"""
import argparse
import json
import math
import os
import sys
import bpy
from mathutils import Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ik_core as base

# Default Gameplay Action Contracts (G1 + G2 + G3 thresholds)
ACTION_CONTRACTS = {
    "staff_heavy_sweep": {
        "min_sweep_az_deg": 140.0,       # Minimum total horizontal sweep azimuth span
        "max_active_elev_deg": 20.0,     # Max |pitch| from horizontal plane during active strike window
        "min_peak_angvel_dps": 220.0,    # Minimum peak horizontal angular velocity (deg/s)
        "max_wb_deg": 32.0,              # Max anatomical wrist bend
        "max_ge_cm": 1.2,                # Max hand-to-staff grip cavity radial error
        "min_chest_cm": 22.0,            # Min forearm-to-chest horizontal clearance
        "min_sole_cm": -2.0,             # Max floor penetration tolerance
    },
    "staff_light_thrust": {
        "min_sweep_az_deg": 0.0,
        "max_active_elev_deg": 25.0,
        "min_peak_angvel_dps": 0.0,
        "max_wb_deg": 32.0,
        "max_ge_cm": 1.2,
        "min_chest_cm": 22.0,
        "min_sole_cm": -2.0,
    },
}


def unwrap_angles_deg(angles_deg):
    if not angles_deg:
        return []
    out = [angles_deg[0]]
    for a in angles_deg[1:]:
        prev = out[-1]
        d = (a - prev + 180.0) % 360.0 - 180.0
        out.append(prev + d)
    return out


def evaluate_action(arm, action_name, contract=None, obs_palm_bl=None, profile=None):
    act = bpy.data.actions.get(action_name)
    assert act is not None, f"Action '{action_name}' not found!"
    if contract is None:
        contract = ACTION_CONTRACTS.get(action_name, ACTION_CONTRACTS["staff_heavy_sweep"])

    mw = arm.matrix_world
    fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    grip_r = base.measure_curled_grip_data(arm, "R")
    grip_l = base.measure_curled_grip_data(arm, "L")
    sole_off = base.measure_rest_sole_offsets(arm, profile.get("footwear_meshes") if profile else None)

    arm.animation_data.use_nla = False
    arm.animation_data.action = act
    f0 = int(round(act.frame_range[0]))
    f1 = int(round(act.frame_range[1]))

    frames = list(range(f0, f1 + 1))
    az_raw = []
    elev_list = []
    tip_fwd_list = []
    max_wb_r = max_wb_l = max_tw_r = max_tw_l = 0.0
    max_ge_r = max_ge_l = 0.0
    min_ch = 999.0
    min_sole_cm = 999.0
    per_frame = []
    palm_z_r_list, palm_z_l_list = [], []
    palm_cos_r_list, palm_cos_l_list = [], []
    hand_sep_cm_list = []

    for fr in frames:
        bpy.context.scene.frame_set(fr)
        bpy.context.view_layer.update()

        C_chest = mw @ arm.pose.bones["DEF-spine.002"].head
        wm = mw @ arm.pose.bones["DEF-weapon_root"].matrix
        w0 = wm.translation
        s_ax = (wm.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
        tip_w = w0 + s_ax * 1.072

        # Azimuth relative to dead-forward -Y: 0° = -Y, +90° = +X (character left), -90° = -X (character right)
        az_deg = math.degrees(math.atan2(s_ax.x, -s_ax.y))
        elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, s_ax.z))))
        az_raw.append(az_deg)
        elev_list.append(elev_deg)
        tip_fwd_list.append(-(tip_w.y - C_chest.y))

        zl = ((mw @ arm.pose.bones["DEF-foot.L"].head).z - sole_off["L"]) * 100.0
        zr = ((mw @ arm.pose.bones["DEF-foot.R"].head).z - sole_off["R"]) * 100.0
        min_sole_cm = min(min_sole_cm, zl, zr)

        fr_rec = {"frame": fr, "az_deg": round(az_deg, 1), "elev_deg": round(elev_deg, 1)}
        for side, gd in (("R", grip_r), ("L", grip_l)):
            E = mw @ arm.pose.bones[f"DEF-forearm.{side}"].head
            W = mw @ arm.pose.bones[f"DEF-hand.{side}"].head
            Rf = (mw @ arm.pose.bones[f"DEF-forearm.{side}"].matrix).to_3x3()
            Rh = (mw @ arm.pose.bones[f"DEF-hand.{side}"].matrix).to_3x3()
            wb, tw = base.decompose_forearm_hand_angles(Rf, Rh, gd["R_hand_to_forearm_rest"])
            g_w = (mw @ arm.pose.bones[f"DEF-hand.{side}"].matrix) @ gd["grip_ctr_loc"]
            ge = ((g_w - w0) - s_ax * (g_w - w0).dot(s_ax)).length * 100.0
            mid_f = E.lerp(W, 0.5)
            if 0.72 <= mid_f.z <= 1.48:
                min_ch = min(min_ch, math.hypot(mid_f.x - C_chest.x, mid_f.y - C_chest.y) * 100.0)
            fr_rec[f"wb_{side}"] = round(wb, 1)
            fr_rec[f"ge_{side}"] = round(ge, 2)
            live_palm = (Rh @ gd.get("true_palm_n_loc", gd["palm_n_loc"])).normalized()
            if side == "R":
                max_wb_r = max(max_wb_r, wb); max_tw_r = max(max_tw_r, tw); max_ge_r = max(max_ge_r, ge)
                palm_z_r_list.append(live_palm.z)
                if obs_palm_bl is not None and (fr - f0) < len(obs_palm_bl):
                    palm_cos_r_list.append(live_palm.dot(Vector(obs_palm_bl[fr - f0, 1]).normalized()))
            else:
                max_wb_l = max(max_wb_l, wb); max_tw_l = max(max_tw_l, tw); max_ge_l = max(max_ge_l, ge)
                palm_z_l_list.append(live_palm.z)
                if obs_palm_bl is not None and (fr - f0) < len(obs_palm_bl):
                    palm_cos_l_list.append(live_palm.dot(Vector(obs_palm_bl[fr - f0, 0]).normalized()))
        g_wr = (mw @ arm.pose.bones["DEF-hand.R"].matrix) @ grip_r["grip_ctr_loc"]
        g_wl = (mw @ arm.pose.bones["DEF-hand.L"].matrix) @ grip_l["grip_ctr_loc"]
        hand_sep_cm_list.append((g_wl - g_wr).length * 100.0)
        per_frame.append(fr_rec)

    az_unw = unwrap_angles_deg(az_raw)
    sweep_az_span = max(az_unw) - min(az_unw) if az_unw else 0.0

    # Horizontal angular velocity (deg/s)
    angvel = [0.0]
    for i in range(1, len(az_unw)):
        angvel.append(abs(az_unw[i] - az_unw[i - 1]) * fps)
    peak_angvel = max(angvel) if angvel else 0.0
    apex_idx = int(max(range(len(angvel)), key=lambda i: angvel[i]))

    # Active strike window = frames with angvel >= 35% of peak (or middle 50% if flat)
    active_idxs = [i for i, v in enumerate(angvel) if v >= max(peak_angvel * 0.35, 30.0)]
    if len(active_idxs) < 3:
        n = len(frames)
        active_idxs = list(range(n // 4, max(n // 4 + 1, (3 * n) // 4)))
    max_active_elev = max(abs(elev_list[i]) for i in active_idxs)
    mean_active_elev = sum(abs(elev_list[i]) for i in active_idxs) / len(active_idxs)

    # Pick 4 representative phase frames automatically
    n = len(frames)
    f_windup = frames[max(0, min(n - 1, active_idxs[0] // 2))]
    f_pre = frames[max(0, min(n - 1, active_idxs[0]))]
    f_apex = frames[apex_idx]
    f_follow = frames[min(n - 1, max(active_idxs[-1], int(n * 0.88)))]
    # Deduplicate / spread if too close
    key_frames = sorted(set([f0, f_pre, f_apex, f_follow]))
    while len(key_frames) < 4:
        for cand in [frames[n // 3], frames[(2 * n) // 3], f1, f_windup]:
            if cand not in key_frames:
                key_frames.append(cand)
                if len(key_frames) == 4:
                    break
    key_frames = sorted(key_frames[:4])

    g1_pass = (
        sweep_az_span >= contract["min_sweep_az_deg"]
        and max_active_elev <= contract["max_active_elev_deg"]
        and peak_angvel >= contract["min_peak_angvel_dps"]
    )
    g2_pass = (
        max(max_wb_r, max_wb_l) <= contract["max_wb_deg"]
        and min_ch >= contract["min_chest_cm"]
        and min_sole_cm >= contract["min_sole_cm"]
    )
    g3_pass = max(max_ge_r, max_ge_l) <= contract["max_ge_cm"]

    report = {
        "action": action_name,
        "frames": [f0, f1],
        "fps": fps,
        "key_frames": key_frames,
        "G1_gameplay_contract": {
            "pass": g1_pass,
            "sweep_az_span_deg": round(sweep_az_span, 1),
            "min_req_az_deg": contract["min_sweep_az_deg"],
            "max_active_elev_deg": round(max_active_elev, 1),
            "mean_active_elev_deg": round(mean_active_elev, 1),
            "max_req_elev_deg": contract["max_active_elev_deg"],
            "peak_angvel_dps": round(peak_angvel, 1),
            "min_req_angvel_dps": contract["min_peak_angvel_dps"],
            "apex_frame": frames[apex_idx],
            "max_tip_forward_m": round(max(tip_fwd_list), 2),
        },
        "G2_biomechanics": {
            "pass": g2_pass,
            "max_wb_R_deg": round(max_wb_r, 1),
            "max_wb_L_deg": round(max_wb_l, 1),
            "max_tw_R_deg": round(max_tw_r, 1),
            "max_tw_L_deg": round(max_tw_l, 1),
            "min_chest_cm": round(min_ch, 1),
            "min_sole_cm": round(min_sole_cm, 1),
        },
        "G3_weapon_lock": {
            "pass": g3_pass,
            "max_ge_R_cm": round(max_ge_r, 2),
            "max_ge_L_cm": round(max_ge_l, 2),
            "mean_hand_sep_cm": round(sum(hand_sep_cm_list) / max(1, len(hand_sep_cm_list)), 1),
            "mean_palm_Z_R": round(sum(palm_z_r_list) / max(1, len(palm_z_r_list)), 2),
            "mean_palm_Z_L": round(sum(palm_z_l_list) / max(1, len(palm_z_l_list)), 2),
            "mean_palm_cos_R": round(sum(palm_cos_r_list) / len(palm_cos_r_list), 3) if palm_cos_r_list else None,
            "mean_palm_cos_L": round(sum(palm_cos_l_list) / len(palm_cos_l_list), 3) if palm_cos_l_list else None,
        },
        "OVERALL_HARD_PASS": bool(g1_pass and g2_pass and g3_pass),
    }
    return report


def render_4view_contact_sheet(arm, action_name, key_frames, out_dir, tag):
    """Render 4x4 grid: rows = [Front, Right-Side, Top-Down, Godot-3rd-Person-Behind], cols = 4 key frames."""
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE'
    scene.eevee.taa_render_samples = 12
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.25
    scene.render.resolution_x = 480
    scene.render.resolution_y = 480

    for obj in list(bpy.data.objects):
        if obj.type in ('CAMERA', 'LIGHT') or obj.name.startswith("G4_"):
            bpy.data.objects.remove(obj, do_unlink=True)

    world = scene.world or bpy.data.worlds.new("G4_World")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.11, 0.12, 0.14, 1.0)
        bg.inputs[1].default_value = 0.72

    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, 0.0))
    fl = bpy.context.active_object; fl.name = "G4_Floor"
    fm = bpy.data.materials.new("G4_FloorMat")
    nt = fm.node_tree; nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.inputs["Roughness"].default_value = 0.85
    chk = nt.nodes.new("ShaderNodeTexChecker"); chk.inputs["Scale"].default_value = 20.0
    chk.inputs["Color1"].default_value = (0.14, 0.15, 0.17, 1.0)
    chk.inputs["Color2"].default_value = (0.19, 0.20, 0.22, 1.0)
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    fl.data.materials.append(fm)

    def add_light(name, loc, rot_deg, energy, color, size=1.8):
        ld = bpy.data.lights.new(name=name, type='AREA')
        ld.energy = energy; ld.color = color; ld.size = size
        lo = bpy.data.objects.new(name=name, object_data=ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    add_light("G4_Key",  (2.2, -3.2, 3.0), (54, 0, 34), 240.0, (1.00, 0.96, 0.90), 1.8)
    add_light("G4_Fill", (-2.6, -2.2, 1.8), (68, 0, -48), 115.0, (0.82, 0.90, 1.00), 2.4)
    add_light("G4_Rim",  (-0.6, 3.2, 2.7), (122, 0, -14), 220.0, (1.00, 0.94, 0.85), 1.6)

    cam_d = bpy.data.cameras.new("G4_Cam")
    cam_o = bpy.data.objects.new("G4_Cam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    arm.animation_data.use_nla = False
    arm.animation_data.action = bpy.data.actions[action_name]
    for o in bpy.data.objects:
        if o.type == 'MESH':
            o.hide_viewport = False
            o.hide_render = False

    os.makedirs(out_dir, exist_ok=True)
    views = [
        ("Front34",  lambda p: (Vector((p.x + 1.35, p.y - 2.95, 1.48)), Vector((p.x, p.y - 0.15, 0.98)), 34.0)),
        ("Side",     lambda p: (Vector((p.x + 3.20, p.y - 0.10, 1.28)), Vector((p.x, p.y - 0.15, 0.98)), 35.0)),
        ("TopDown",  lambda p: (Vector((p.x,        p.y - 0.15, 4.25)), Vector((p.x, p.y - 0.15, 0.95)), 34.0)),
        ("GameCam",  lambda p: (Vector((p.x - 0.55, p.y + 3.25, 2.05)), Vector((p.x, p.y - 0.65, 1.00)), 34.0)),
    ]

    tiles = []
    for vname, cam_fn in views:
        for fr in key_frames:
            scene.frame_set(fr); bpy.context.view_layer.update()
            p = arm.matrix_world @ arm.pose.bones["DEF-spine.001"].head
            loc, tgt, lens = cam_fn(p)
            cam_o.location = loc
            if vname == "TopDown":
                cam_o.rotation_euler = (0.0, 0.0, 0.0)
            else:
                cam_o.rotation_euler = (tgt - loc).to_track_quat('-Z', 'Y').to_euler()
            cam_d.lens = lens
            fn = f"{tag}_{action_name}_{vname}_f{fr:02d}.png"
            scene.render.filepath = os.path.join(out_dir, fn)
            bpy.ops.render.render(write_still=True)
            tiles.append({"file": fn, "label": f"{tag} | {vname} f{fr:02d}"})

    man_path = os.path.join(out_dir, f"{tag}_{action_name}_manifest.json")
    with open(man_path, "w") as f:
        json.dump({"cols": 4, "rows": 4, "tiles": tiles}, f, indent=2)
    return man_path


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="BYOMocap Gate-4 Motion Validator")
    ap.add_argument("--action", default="staff_light_thrust")
    ap.add_argument("--rig-profile", default="", help="Optional JSON rig profile")
    ap.add_argument("--out-dir", default="/tmp/byomocap_gate4_eval")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args(argv)

    profile = base.load_rig_profile(args.rig_profile or None)
    arm = base.resolve_armature(profile)
    rep = evaluate_action(arm, args.action, profile=profile)
    os.makedirs(args.out_dir, exist_ok=True)
    rep_path = os.path.join(args.out_dir, f"{args.tag}_{args.action}_scorecard.json")
    with open(rep_path, "w") as f:
        json.dump(rep, f, indent=2)

    print("\n=== GATE 4 DUAL-GATE SCORECARD ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)

    if not args.no_render:
        man_path = render_4view_contact_sheet(arm, args.action, rep["key_frames"], args.out_dir, args.tag)
        print(f"GATE4_RENDER_MANIFEST={man_path}", flush=True)

    print(f"GATE4_SCORECARD_JSON={rep_path}", flush=True)
    print(f"GATE4_OVERALL_PASS={rep['OVERALL_HARD_PASS']}", flush=True)


if __name__ == "__main__":
    main()
