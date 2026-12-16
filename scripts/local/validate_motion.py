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
  blender -b --factory-startup --python-exit-code 1 character.blend --python scripts/local/validate_motion.py -- \
      --action my_action \
      --contract path/to/gate4_contracts.json#my_contract \
      --rig-profile configs/rig_profiles/biped_byorig.json \
      --out-dir /tmp/gate4_eval --tag clip
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import bpy
from mathutils import Matrix, Vector
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import contract_schemas as cs
import ik_core as base
import motion_contract as mc
import retarget_strategies as strat

# ---------------------------------------------------------------------------
# Gate-4 Biomechanics, Camera & EEVEE Studio Constants (Category 3)
# ---------------------------------------------------------------------------

HALF_TURN_DEG = 180.0
FULL_TURN_DEG = 360.0
METERS_TO_CM = 100.0
SENTINEL_CLEARANCE_CM = 999.0
CHEST_CLEARANCE_Z_MIN_M = 0.72
CHEST_CLEARANCE_Z_MAX_M = 1.48

ACTIVE_WINDOW_PEAK_RATIO = 0.35
ACTIVE_WINDOW_MIN_ANGVEL_DPS = 30.0
FOLLOW_THROUGH_FRACTION = 0.88

QA_RENDER_ENGINE = "BLENDER_EEVEE"
QA_ACTIVE_RENDER_MODES: tuple[str, ...] = ("all", "4view", "sourcecam")
QA_RENDER_MODES: tuple[str, ...] = (*QA_ACTIVE_RENDER_MODES, "none")
STUDIO_EEVEE_TAA_SAMPLES = 12
STUDIO_MIN_EEVEE_TAA_SAMPLES = 1
STUDIO_EXPOSURE_EV = 0.25
STUDIO_TILE_RES_PX = 480
STUDIO_MIN_TILE_RES_PX = 64
STUDIO_RESOLUTION_PCT = 100
STUDIO_BG_RGBA: tuple[float, float, float, float] = (0.11, 0.12, 0.14, 1.0)
STUDIO_BG_STRENGTH = 0.72
STUDIO_FLOOR_SIZE_M = 10.0
STUDIO_FLOOR_HALF_SIZE_M = STUDIO_FLOOR_SIZE_M * 0.5
STUDIO_FLOOR_ROUGHNESS = 0.85
STUDIO_FLOOR_CHECKER_SCALE = 20.0
STUDIO_FLOOR_COLOR1_RGBA: tuple[float, float, float, float] = (0.14, 0.15, 0.17, 1.0)
STUDIO_FLOOR_COLOR2_RGBA: tuple[float, float, float, float] = (0.19, 0.20, 0.22, 1.0)

STUDIO_LIGHT_DEFAULT_SIZE_M = 1.8
STUDIO_KEY_LIGHT_LOC: tuple[float, float, float] = (2.2, -3.2, 3.0)
STUDIO_KEY_LIGHT_ROT_DEG: tuple[float, float, float] = (54.0, 0.0, 34.0)
STUDIO_KEY_LIGHT_ENERGY = 240.0
STUDIO_KEY_LIGHT_COLOR: tuple[float, float, float] = (1.00, 0.96, 0.90)
STUDIO_FILL_LIGHT_LOC: tuple[float, float, float] = (-2.6, -2.2, 1.8)
STUDIO_FILL_LIGHT_ROT_DEG: tuple[float, float, float] = (68.0, 0.0, -48.0)
STUDIO_FILL_LIGHT_ENERGY = 115.0
STUDIO_FILL_LIGHT_COLOR: tuple[float, float, float] = (0.82, 0.90, 1.00)
STUDIO_FILL_LIGHT_SIZE_M = 2.4
STUDIO_RIM_LIGHT_LOC: tuple[float, float, float] = (-0.6, 3.2, 2.7)
STUDIO_RIM_LIGHT_ROT_DEG: tuple[float, float, float] = (122.0, 0.0, -14.0)
STUDIO_RIM_LIGHT_ENERGY = 220.0
STUDIO_RIM_LIGHT_COLOR: tuple[float, float, float] = (1.00, 0.94, 0.85)
STUDIO_RIM_LIGHT_SIZE_M = 1.6

# 4-view contact-sheet camera offsets: (dx, dy, z_loc, tgt_dy, tgt_z, lens_mm)
STUDIO_VIEW_SPECS: tuple[tuple[str, float, float, float, float, float, float], ...] = (
    ("Front34", 1.35, -2.95, 1.48, -0.15, 0.98, 34.0),
    ("Side", 3.20, -0.10, 1.28, -0.15, 0.98, 35.0),
    ("TopDown", 0.0, -0.15, 4.25, -0.15, 0.95, 34.0),
    ("GameCam", -0.55, 3.25, 2.05, -0.65, 1.00, 34.0),
)

SOURCECAM_FALLBACK_HIP_Z_M = 0.95
SOURCECAM_FALLBACK_ANKLE_Z_M = 0.08
MANIFEST_PIXEL_ASPECT_DIGITS = 6


def unwrap_angles_deg(angles_deg):
    if not angles_deg:
        return []
    out = [angles_deg[0]]
    for a in angles_deg[1:]:
        prev = out[-1]
        d = (a - prev + HALF_TURN_DEG) % FULL_TURN_DEG - HALF_TURN_DEG
        out.append(prev + d)
    return out


def evaluate_action(
    arm,
    action_name,
    contract=None,
    obs_palm_bl=None,
    profile=None,
    registry=None,
    default_contract=None,
    base_dir=None,
):
    act = bpy.data.actions.get(action_name)
    assert act is not None, f"Action '{action_name}' not found!"
    reg = registry if registry is not None else strat.create_default_registry()
    resolved_contract: cs.Gate4Contract = reg.resolve_gate4_contract(
        contract,
        default_name="weapon_2hand",
        default_contract=default_contract,
        base_dir=base_dir,
    )
    prof = cs.coerce_rig_profile(profile)
    weapon_spec = prof.weapon_spec
    chest_def = prof.resolve_def_bone("chest")
    foot_l_def = prof.resolve_def_bone("foot.L")
    foot_r_def = prof.resolve_def_bone("foot.R")
    weapon_def = weapon_spec.weapon_socket

    require_weapon = resolved_contract.require_weapon
    has_weapon = require_weapon and weapon_spec.enabled and (weapon_def in arm.pose.bones)
    if require_weapon and not has_weapon:
        raise KeyError(
            f"Gate-4 contract {resolved_contract.name!r} requires armed weapon bone {weapon_def!r} "
            f"on armature {arm.name!r} (weapon_spec.enabled={weapon_spec.enabled}); "
            "use gate4_contract='unarmed' for unarmed clips."
        )
    weapon_hands = resolved_contract.effective_weapon_hands(has_weapon)

    mw = arm.matrix_world
    fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    grip_r = grip_l = None
    if weapon_spec.enabled:
        assert weapon_spec.grip_radius_m is not None
        try:
            grip_r = base.measure_curled_grip_data(arm, "R", grip_radius_m=weapon_spec.grip_radius_m)
            grip_l = base.measure_curled_grip_data(arm, "L", grip_radius_m=weapon_spec.grip_radius_m)
        except KeyError:
            if has_weapon:
                raise
    hand_rest = {}
    for side, gd in (("R", grip_r), ("L", grip_l)):
        if gd is not None:
            hand_rest[side] = gd["R_hand_to_forearm_rest"]
        else:
            f_def = prof.resolve_def_bone(f"forearm.{side}")
            h_def = prof.resolve_def_bone(f"hand.{side}")
            if f_def in arm.data.bones and h_def in arm.data.bones:
                R_fa_r = (mw @ arm.data.bones[f_def].matrix_local).to_3x3()
                R_h_r = (mw @ arm.data.bones[h_def].matrix_local).to_3x3()
                hand_rest[side] = R_fa_r.transposed() @ R_h_r
            else:
                hand_rest[side] = None
    sole_off = base.measure_rest_sole_offsets(
        arm,
        prof.footwear_meshes,
        def_bones=prof.def_bones,
    )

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
    min_ch = SENTINEL_CLEARANCE_CM
    min_sole_cm = SENTINEL_CLEARANCE_CM
    per_frame = []
    palm_z_r_list, palm_z_l_list = [], []
    palm_cos_r_list, palm_cos_l_list = [], []
    hand_sep_cm_list = []

    for fr in frames:
        bpy.context.scene.frame_set(fr)
        bpy.context.view_layer.update()

        C_chest = mw @ arm.pose.bones[chest_def].head
        if has_weapon:
            wm = mw @ arm.pose.bones[weapon_def].matrix
            w0 = wm.translation
            s_ax = (wm.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
            tip_w = w0 + s_ax * weapon_spec.half_length_m

            # Azimuth relative to dead-forward -Y: 0° = -Y, +90° = +X (character left), -90° = -X (character right)
            az_deg = math.degrees(math.atan2(s_ax.x, -s_ax.y))
            elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, s_ax.z))))
            az_raw.append(az_deg)
            elev_list.append(elev_deg)
            tip_fwd_list.append(-(tip_w.y - C_chest.y))
        else:
            w0 = s_ax = None
            az_deg = elev_deg = 0.0
            az_raw.append(0.0)
            elev_list.append(0.0)
            tip_fwd_list.append(0.0)

        zl = ((mw @ arm.pose.bones[foot_l_def].head).z - sole_off["L"]) * METERS_TO_CM
        zr = ((mw @ arm.pose.bones[foot_r_def].head).z - sole_off["R"]) * METERS_TO_CM
        min_sole_cm = min(min_sole_cm, zl, zr)

        fr_rec = {"frame": fr, "az_deg": round(az_deg, 1), "elev_deg": round(elev_deg, 1)}
        for side, gd in (("R", grip_r), ("L", grip_l)):
            f_def = prof.resolve_def_bone(f"forearm.{side}")
            h_def = prof.resolve_def_bone(f"hand.{side}")
            E = mw @ arm.pose.bones[f_def].head
            W = mw @ arm.pose.bones[h_def].head
            Rf = (mw @ arm.pose.bones[f_def].matrix).to_3x3()
            Rh = (mw @ arm.pose.bones[h_def].matrix).to_3x3()
            r_h2f = hand_rest.get(side)
            wb, tw = base.decompose_forearm_hand_angles(Rf, Rh, r_h2f) if r_h2f is not None else (0.0, 0.0)
            check_side_ge = has_weapon and gd is not None and (weapon_hands == "both" or weapon_hands == side)
            if check_side_ge:
                g_w = (mw @ arm.pose.bones[h_def].matrix) @ gd["grip_ctr_loc"]
                ge = ((g_w - w0) - s_ax * (g_w - w0).dot(s_ax)).length * METERS_TO_CM
            else:
                ge = 0.0
            mid_f = E.lerp(W, 0.5)
            if CHEST_CLEARANCE_Z_MIN_M <= mid_f.z <= CHEST_CLEARANCE_Z_MAX_M:
                min_ch = min(min_ch, math.hypot(mid_f.x - C_chest.x, mid_f.y - C_chest.y) * METERS_TO_CM)
            fr_rec[f"wb_{side}"] = round(wb, 1)
            fr_rec[f"ge_{side}"] = round(ge, 2)
            live_palm = (Rh @ gd.get("true_palm_n_loc", gd["palm_n_loc"])).normalized() if gd is not None else Vector((0.0, 0.0, 1.0))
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
        hand_r_def = prof.resolve_def_bone("hand.R")
        hand_l_def = prof.resolve_def_bone("hand.L")
        if grip_r is not None and grip_l is not None:
            g_wr = (mw @ arm.pose.bones[hand_r_def].matrix) @ grip_r["grip_ctr_loc"]
            g_wl = (mw @ arm.pose.bones[hand_l_def].matrix) @ grip_l["grip_ctr_loc"]
        else:
            g_wr = mw @ arm.pose.bones[hand_r_def].head
            g_wl = mw @ arm.pose.bones[hand_l_def].head
        hand_sep_cm_list.append((g_wl - g_wr).length * METERS_TO_CM)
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
    active_idxs = [
        i for i, v in enumerate(angvel) if v >= max(peak_angvel * ACTIVE_WINDOW_PEAK_RATIO, ACTIVE_WINDOW_MIN_ANGVEL_DPS)
    ]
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
    f_follow = frames[min(n - 1, max(active_idxs[-1], int(n * FOLLOW_THROUGH_FRACTION)))]
    # Deduplicate / spread without infinite-looping on short (<4 frame) clips
    if n <= 4:
        key_frames = list(frames)
    else:
        key_frames = sorted(set([f0, f_pre, f_apex, f_follow]))
        for cand in [frames[n // 3], frames[(2 * n) // 3], f1, f_windup, *frames]:
            if len(key_frames) >= 4:
                break
            if cand not in key_frames:
                key_frames.append(cand)
        key_frames = sorted(key_frames[:4])

    g1_pass = (not has_weapon) or (
        sweep_az_span >= resolved_contract.min_sweep_az_deg
        and max_active_elev <= resolved_contract.max_active_elev_deg
        and peak_angvel >= resolved_contract.min_peak_angvel_dps
    )
    g2_pass = (
        max(max_wb_r, max_wb_l) <= resolved_contract.max_wb_deg
        and min_ch >= resolved_contract.min_chest_cm
        and min_sole_cm >= resolved_contract.min_sole_cm
    )
    if not has_weapon:
        g3_pass = True
    elif weapon_hands == "R":
        g3_pass = max_ge_r <= resolved_contract.max_ge_cm
    elif weapon_hands == "L":
        g3_pass = max_ge_l <= resolved_contract.max_ge_cm
    else:
        g3_pass = max(max_ge_r, max_ge_l) <= resolved_contract.max_ge_cm

    report = {
        "action": action_name,
        "contract": resolved_contract.name,
        "weapon_required": has_weapon,
        "weapon_hands": weapon_hands,
        "frames": [f0, f1],
        "fps": fps,
        "key_frames": key_frames,
        "G1_gameplay_contract": {
            "pass": g1_pass,
            "sweep_az_span_deg": round(sweep_az_span, 1),
            "min_req_az_deg": resolved_contract.min_sweep_az_deg,
            "max_active_elev_deg": round(max_active_elev, 1),
            "mean_active_elev_deg": round(mean_active_elev, 1),
            "max_req_elev_deg": resolved_contract.max_active_elev_deg,
            "peak_angvel_dps": round(peak_angvel, 1),
            "min_req_angvel_dps": resolved_contract.min_peak_angvel_dps,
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
            "max_ge_R_cm": round(max_ge_r, 2) if has_weapon and weapon_hands in ("both", "R") else None,
            "max_ge_L_cm": round(max_ge_l, 2) if has_weapon and weapon_hands in ("both", "L") else None,
            "mean_hand_sep_cm": round(sum(hand_sep_cm_list) / max(1, len(hand_sep_cm_list)), 1),
            "mean_palm_Z_R": round(sum(palm_z_r_list) / max(1, len(palm_z_r_list)), 2),
            "mean_palm_Z_L": round(sum(palm_z_l_list) / max(1, len(palm_z_l_list)), 2),
            "mean_palm_cos_R": round(sum(palm_cos_r_list) / len(palm_cos_r_list), 3) if palm_cos_r_list else None,
            "mean_palm_cos_L": round(sum(palm_cos_l_list) / len(palm_cos_l_list), 3) if palm_cos_l_list else None,
        },
        "OVERALL_HARD_PASS": bool(g1_pass and g2_pass and g3_pass),
    }
    return report


def resolve_qa_render_quality(tile_res: int, samples: int) -> tuple[int, int]:
    """Validate explicit QA tile resolution and EEVEE TAA sample count."""
    if isinstance(tile_res, bool) or not isinstance(tile_res, int):
        raise ValueError(f"QA tile resolution must be an int >= {STUDIO_MIN_TILE_RES_PX} px, got {tile_res!r}.")
    if isinstance(samples, bool) or not isinstance(samples, int):
        raise ValueError(f"QA render samples must be an int >= {STUDIO_MIN_EEVEE_TAA_SAMPLES}, got {samples!r}.")
    if tile_res < STUDIO_MIN_TILE_RES_PX:
        raise ValueError(
            f"QA tile resolution must be >= {STUDIO_MIN_TILE_RES_PX} px, got {tile_res}."
        )
    if samples < STUDIO_MIN_EEVEE_TAA_SAMPLES:
        raise ValueError(
            f"QA render samples must be >= {STUDIO_MIN_EEVEE_TAA_SAMPLES}, got {samples}."
        )
    return tile_res, samples


def _collect_target_meshes(arm, profile: cs.RigProfile) -> list:
    """Return only scene mesh objects belonging to the evaluated character rig or its weapon."""
    prefix = (profile.character_mesh_prefix or "").strip()
    footwear_names = {
        v.strip()
        for v in (profile.footwear_meshes.values() if isinstance(profile.footwear_meshes, dict) or hasattr(profile.footwear_meshes, "values") else ())
        if isinstance(v, str) and v.strip()
    }
    weapon_mesh = (profile.weapon_mesh_name or "").strip()
    targets: list = []
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        cur = o.parent
        is_descendant = False
        while cur is not None:
            if cur == arm:
                is_descendant = True
                break
            cur = cur.parent
        is_deformed = any(
            getattr(m, "type", None) == "ARMATURE" and getattr(m, "object", None) == arm
            for m in getattr(o, "modifiers", ())
        )
        is_named = (
            (bool(prefix) and o.name.startswith(prefix))
            or o.name in footwear_names
            or (bool(weapon_mesh) and o.name == weapon_mesh)
        )
        if is_descendant or is_deformed or is_named:
            targets.append(o)
    return targets


def render_4view_contact_sheet(
    arm,
    action_name,
    key_frames,
    out_dir,
    tag,
    profile=None,
    *,
    tile_res: int = STUDIO_TILE_RES_PX,
    samples: int = STUDIO_EEVEE_TAA_SAMPLES,
):
    """Render 4x4 grid: rows = [Front, Right-Side, Top-Down, Godot-3rd-Person-Behind], cols = 4 key frames.

    Non-destructive: creates temporary studio objects/world/camera by reference and restores all prior
    scene settings, user lights/cameras, mesh visibility, and armature animation state on exit.
    """
    res, taa = resolve_qa_render_quality(tile_res, samples)
    os.makedirs(out_dir, exist_ok=True)

    scene = bpy.context.scene
    prof_r = cs.coerce_rig_profile(profile)
    saved_render = {
        "engine": scene.render.engine,
        "taa_samples": getattr(scene.eevee, "taa_render_samples", STUDIO_EEVEE_TAA_SAMPLES),
        "file_format": scene.render.image_settings.file_format,
        "color_mode": scene.render.image_settings.color_mode,
        "view_transform": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "exposure": scene.view_settings.exposure,
        "res_x": scene.render.resolution_x,
        "res_y": scene.render.resolution_y,
        "res_pct": scene.render.resolution_percentage,
        "pa_x": scene.render.pixel_aspect_x,
        "pa_y": scene.render.pixel_aspect_y,
        "filepath": scene.render.filepath,
        "camera": scene.camera,
        "world": scene.world,
        "frame_current": scene.frame_current,
        "use_nla": arm.animation_data.use_nla,
        "action": arm.animation_data.action,
    }
    saved_light_vis = [(o, o.hide_viewport, o.hide_render) for o in bpy.data.objects if o.type == "LIGHT"]
    saved_mesh_vis = [(o, o.hide_viewport, o.hide_render) for o in _collect_target_meshes(arm, prof_r)]

    studio_world = None
    floor_obj = None
    floor_mesh = None
    floor_mat = None
    created_lights: list[tuple] = []
    cam_o = None
    cam_d = None

    try:
        scene.render.engine = QA_RENDER_ENGINE
        scene.eevee.taa_render_samples = taa
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'RGB'
        scene.view_settings.view_transform = 'AgX'
        scene.view_settings.look = 'None'
        scene.view_settings.exposure = STUDIO_EXPOSURE_EV
        scene.render.resolution_x = res
        scene.render.resolution_y = res
        scene.render.resolution_percentage = STUDIO_RESOLUTION_PCT
        scene.render.pixel_aspect_x = 1.0
        scene.render.pixel_aspect_y = 1.0

        for o, _, _ in saved_light_vis:
            o.hide_viewport = True
            o.hide_render = True

        studio_world = bpy.data.worlds.new("G4_World")
        studio_world.use_nodes = True
        scene.world = studio_world
        bg = studio_world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = STUDIO_BG_RGBA
            bg.inputs[1].default_value = STUDIO_BG_STRENGTH

        half_floor = STUDIO_FLOOR_HALF_SIZE_M
        floor_mesh = bpy.data.meshes.new("G4_Floor")
        floor_mesh.from_pydata(
            [
                (-half_floor, -half_floor, 0.0),
                (half_floor, -half_floor, 0.0),
                (half_floor, half_floor, 0.0),
                (-half_floor, half_floor, 0.0),
            ],
            [],
            [(0, 1, 2, 3)],
        )
        floor_mesh.update()
        floor_obj = bpy.data.objects.new("G4_Floor", floor_mesh)
        scene.collection.objects.link(floor_obj)
        floor_mat = bpy.data.materials.new("G4_FloorMat")
        floor_mat.use_nodes = True
        nt = floor_mat.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = STUDIO_FLOOR_ROUGHNESS
        chk = nt.nodes.new("ShaderNodeTexChecker")
        chk.inputs["Scale"].default_value = STUDIO_FLOOR_CHECKER_SCALE
        chk.inputs["Color1"].default_value = STUDIO_FLOOR_COLOR1_RGBA
        chk.inputs["Color2"].default_value = STUDIO_FLOOR_COLOR2_RGBA
        nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
        floor_mesh.materials.append(floor_mat)

        def add_light(name, loc, rot_deg, energy, color, size=STUDIO_LIGHT_DEFAULT_SIZE_M):
            ld = bpy.data.lights.new(name=name, type='AREA')
            ld.energy = energy
            ld.color = color
            ld.size = size
            lo = bpy.data.objects.new(name=name, object_data=ld)
            scene.collection.objects.link(lo)
            lo.location = loc
            lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
            created_lights.append((lo, ld))

        add_light("G4_Key",  STUDIO_KEY_LIGHT_LOC, STUDIO_KEY_LIGHT_ROT_DEG, STUDIO_KEY_LIGHT_ENERGY, STUDIO_KEY_LIGHT_COLOR, STUDIO_LIGHT_DEFAULT_SIZE_M)
        add_light("G4_Fill", STUDIO_FILL_LIGHT_LOC, STUDIO_FILL_LIGHT_ROT_DEG, STUDIO_FILL_LIGHT_ENERGY, STUDIO_FILL_LIGHT_COLOR, STUDIO_FILL_LIGHT_SIZE_M)
        add_light("G4_Rim",  STUDIO_RIM_LIGHT_LOC, STUDIO_RIM_LIGHT_ROT_DEG, STUDIO_RIM_LIGHT_ENERGY, STUDIO_RIM_LIGHT_COLOR, STUDIO_RIM_LIGHT_SIZE_M)

        cam_d = bpy.data.cameras.new("G4_Cam")
        cam_o = bpy.data.objects.new("G4_Cam", cam_d)
        scene.collection.objects.link(cam_o)
        scene.camera = cam_o

        arm.animation_data.use_nla = False
        arm.animation_data.action = bpy.data.actions[action_name]
        for o, _, _ in saved_mesh_vis:
            o.hide_viewport = False
            o.hide_render = False

        focus_bone = next(
            (
                bn
                for bn in (
                    prof_r.resolve_def_bone("spine.001"),
                    prof_r.resolve_def_bone("chest"),
                    prof_r.resolve_def_bone("hips"),
                )
                if bn and bn in arm.pose.bones
            ),
            arm.pose.bones[0].name,
        )
        tiles = []
        for vname, dx, dy, loc_z, tgt_dy, tgt_z, lens in STUDIO_VIEW_SPECS:
            for fr in key_frames:
                scene.frame_set(fr)
                bpy.context.view_layer.update()
                p = arm.matrix_world @ arm.pose.bones[focus_bone].head
                loc = Vector((p.x + dx, p.y + dy, loc_z))
                tgt = Vector((p.x, p.y + tgt_dy, tgt_z))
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
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump({"cols": 4, "rows": 4, "tiles": tiles}, f, indent=2)
        return man_path
    finally:
        if cam_o is not None and cam_o.name in bpy.data.objects:
            bpy.data.objects.remove(cam_o, do_unlink=True)
        if cam_d is not None and cam_d.name in bpy.data.cameras and cam_d.users == 0:
            bpy.data.cameras.remove(cam_d)
        for lo, ld in created_lights:
            if lo.name in bpy.data.objects:
                bpy.data.objects.remove(lo, do_unlink=True)
            if ld.name in bpy.data.lights and ld.users == 0:
                bpy.data.lights.remove(ld)
        if floor_obj is not None and floor_obj.name in bpy.data.objects:
            bpy.data.objects.remove(floor_obj, do_unlink=True)
        if floor_mesh is not None and floor_mesh.name in bpy.data.meshes and floor_mesh.users == 0:
            bpy.data.meshes.remove(floor_mesh)
        if floor_mat is not None and floor_mat.name in bpy.data.materials and floor_mat.users == 0:
            bpy.data.materials.remove(floor_mat)
        scene.world = saved_render["world"]
        if studio_world is not None and studio_world.name in bpy.data.worlds and studio_world.users == 0:
            bpy.data.worlds.remove(studio_world)
        scene.render.engine = saved_render["engine"]
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = saved_render["taa_samples"]
        scene.render.image_settings.file_format = saved_render["file_format"]
        scene.render.image_settings.color_mode = saved_render["color_mode"]
        scene.view_settings.view_transform = saved_render["view_transform"]
        scene.view_settings.look = saved_render["look"]
        scene.view_settings.exposure = saved_render["exposure"]
        scene.render.resolution_x = saved_render["res_x"]
        scene.render.resolution_y = saved_render["res_y"]
        scene.render.resolution_percentage = saved_render["res_pct"]
        scene.render.pixel_aspect_x = saved_render["pa_x"]
        scene.render.pixel_aspect_y = saved_render["pa_y"]
        scene.render.filepath = saved_render["filepath"]
        scene.camera = saved_render["camera"]
        scene.frame_set(saved_render["frame_current"])
        arm.animation_data.use_nla = saved_render["use_nla"]
        arm.animation_data.action = saved_render["action"]
        for o, hv, hr in saved_light_vis:
            if o.name in bpy.data.objects:
                o.hide_viewport = hv
                o.hide_render = hr
        for o, hv, hr in saved_mesh_vis:
            if o.name in bpy.data.objects:
                o.hide_viewport = hv
                o.hide_render = hr


def _load_rgba_image_blender(path: str) -> np.ndarray:
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        return px.reshape((h, w, 4))
    finally:
        bpy.data.images.remove(img, do_unlink=True)


def _save_rgba_image_blender(arr_rgba: np.ndarray, out_path: str) -> None:
    h, w = int(arr_rgba.shape[0]), int(arr_rgba.shape[1])
    img = bpy.data.images.new(name="G4_CompTmp", width=w, height=h, alpha=False)
    try:
        flat = np.clip(np.asarray(arr_rgba, dtype=np.float32), 0.0, 1.0).ravel()
        img.pixels.foreach_set(flat)
        img.filepath_raw = out_path
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img, do_unlink=True)


def _probe_video_frame_count(video_path: str, fallback: int) -> int:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return fallback
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_packets",
                "-show_entries",
                "stream=nb_read_packets",
                "-of",
                "csv=p=0",
                video_path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        n = int(proc.stdout.strip().splitlines()[0])
        return n if n >= 1 else fallback
    except Exception:
        return fallback


def _extract_video_frame_png_ffmpeg(video_path: str, frame_idx: int, width: int, height: int, out_png: str) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        video_path,
        "-vf",
        f"select=eq(n\\,{int(frame_idx)}),scale={int(width)}:{int(height)}",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "1",
        out_png,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err_msg = (proc.stderr or "").strip()
        if err_msg:
            print(f"[SOURCE-CAM] ffmpeg frame {frame_idx} error: {err_msg}", flush=True)
        return False
    return os.path.isfile(out_png) and os.path.getsize(out_png) > 0


def _extract_video_frames_blender_vse(
    video_path: str,
    frame_indices_fn,
    width: int,
    height: int,
) -> tuple[list[np.ndarray], list[int]] | None:
    """Decode matching video frames natively via Blender's built-in VSE (zero external ffmpeg required)."""
    win = getattr(bpy.context, "window", None)
    if win is None:
        return None
    old_scene = win.scene
    tmp_scene = bpy.data.scenes.new("__G4_SourceVidTmp")
    try:
        tmp_scene.sequence_editor_create()
        strip = tmp_scene.sequence_editor.strips.new_movie("src_vid", video_path, channel=1, frame_start=1)
        vid_n = int(getattr(strip, "content_duration", 0) or getattr(strip, "frame_duration", 0))
        orig_w = int(strip.elements[0].orig_width) if strip.elements else 0
        orig_h = int(strip.elements[0].orig_height) if strip.elements else 0
        if vid_n < 1 or orig_w < 1 or orig_h < 1:
            return None
        v_indices = [max(0, min(vid_n - 1, int(idx))) for idx in frame_indices_fn(vid_n)]
        strip.transform.scale_x = float(width) / float(orig_w)
        strip.transform.scale_y = float(height) / float(orig_h)
        tmp_scene.frame_start = 1
        tmp_scene.frame_end = vid_n
        tmp_scene.render.resolution_x = int(width)
        tmp_scene.render.resolution_y = int(height)
        tmp_scene.render.resolution_percentage = STUDIO_RESOLUTION_PCT
        tmp_scene.render.pixel_aspect_x = 1.0
        tmp_scene.render.pixel_aspect_y = 1.0
        tmp_scene.render.use_compositing = False
        tmp_scene.render.use_sequencer = True
        tmp_scene.render.image_settings.file_format = "PNG"
        tmp_scene.render.image_settings.color_mode = "RGB"
        tmp_scene.view_settings.view_transform = "Standard"
        tmp_scene.view_settings.look = "None"
        win.scene = tmp_scene
        frames: list[np.ndarray] = []
        with tempfile.TemporaryDirectory(prefix="byomocap_vsevid_") as tmp_dir:
            for k_i, v_idx in enumerate(v_indices):
                tmp_scene.frame_set(int(v_idx) + 1)
                out_png = os.path.join(tmp_dir, f"vid_{k_i:02d}.png")
                tmp_scene.render.filepath = out_png
                bpy.ops.render.render(write_still=True)
                if not (os.path.isfile(out_png) and os.path.getsize(out_png) > 0):
                    return None
                frames.append(_load_rgba_image_blender(out_png))
        return frames, v_indices
    except Exception as exc:
        print(f"[SOURCE-CAM] Blender VSE decode fallback ({exc}); trying ffmpeg...", flush=True)
        return None
    finally:
        win.scene = old_scene
        if tmp_scene.name in bpy.data.scenes:
            bpy.data.scenes.remove(tmp_scene)


def _sample_pos_at_frame(pos_seq: np.ndarray, f_idx: float) -> np.ndarray:
    n = len(pos_seq)
    f_clamped = max(0.0, min(float(n - 1), float(f_idx)))
    i0 = int(math.floor(f_clamped))
    i1 = min(n - 1, i0 + 1)
    alpha = f_clamped - float(i0)
    return (1.0 - alpha) * pos_seq[i0] + alpha * pos_seq[i1]


def render_sourcecam_comparison_sheet(
    arm,
    action_name: str,
    key_frames: list[int],
    out_dir: str,
    tag: str,
    *,
    motion_npz: str,
    source_video: str = "",
    yaw_deg: float | None = None,
    src_frame_indices: list[float] | None = None,
    profile: cs.RigProfile | None = None,
    mode: str = "both",
    tile_width: int = STUDIO_TILE_RES_PX,
    samples: int = STUDIO_EEVEE_TAA_SAMPLES,
) -> dict | None:
    """Render matched `SourceCam` Blender view and optional side-by-side / overlay sheets vs. source video.

    Degrades cleanly (returns `None`) when `motion_npz` contains no virtual camera metadata.
    Restores Blender scene render state and removes temporary `SourceCam` datablocks on exit.
    """
    if mode not in ("both", "side_by_side", "overlay"):
        raise ValueError(f"source_cam_mode must be 'both', 'side_by_side', or 'overlay', got {mode!r}.")
    tw, taa = resolve_qa_render_quality(tile_width, samples)
    motion = mc.load_canonical_motion(motion_npz)
    if not motion.has_camera:
        print(f"[SOURCE-CAM] No virtual camera metadata in {motion_npz}; skipping SourceCam QA.", flush=True)
        return None
    os.makedirs(out_dir, exist_ok=True)

    act = bpy.data.actions[action_name]
    resolved_yaw = (
        float(yaw_deg)
        if yaw_deg is not None
        else float(act.get("byomocap_yaw_deg", 0.0))
    )
    resolved_src_indices: list[float] | None = src_frame_indices
    if resolved_src_indices is None:
        raw_idx = act.get("byomocap_src_frame_indices")
        if isinstance(raw_idx, str):
            try:
                parsed = json.loads(raw_idx)
                if isinstance(parsed, list) and parsed:
                    resolved_src_indices = [float(x) for x in parsed]
            except Exception:
                resolved_src_indices = None
    xy_motion_scale = act.get("byomocap_xy_motion_scale")

    scene = bpy.context.scene
    saved_render = {
        "engine": scene.render.engine,
        "taa_samples": getattr(scene.eevee, "taa_render_samples", STUDIO_EEVEE_TAA_SAMPLES),
        "file_format": scene.render.image_settings.file_format,
        "color_mode": scene.render.image_settings.color_mode,
        "view_transform": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "exposure": scene.view_settings.exposure,
        "res_x": scene.render.resolution_x,
        "res_y": scene.render.resolution_y,
        "res_pct": scene.render.resolution_percentage,
        "pa_x": scene.render.pixel_aspect_x,
        "pa_y": scene.render.pixel_aspect_y,
        "filepath": scene.render.filepath,
        "camera": scene.camera,
        "frame_current": scene.frame_current,
        "use_nla": arm.animation_data.use_nla,
        "action": arm.animation_data.action,
    }
    prof_sc = cs.coerce_rig_profile(profile)
    saved_mesh_vis = [(o, o.hide_viewport, o.hide_render) for o in _collect_target_meshes(arm, prof_sc)]
    created_light_obj = None
    created_light_data = None
    cam_o = None
    cam_d = None

    try:
        scene.render.engine = QA_RENDER_ENGINE
        scene.eevee.taa_render_samples = taa
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = STUDIO_EXPOSURE_EV

        W, H = motion.cam_wh
        th = max(STUDIO_MIN_TILE_RES_PX, int(round(tw * float(H) / float(W)) // 2 * 2))
        scene.render.resolution_x = tw
        scene.render.resolution_y = th
        scene.render.resolution_percentage = STUDIO_RESOLUTION_PCT

        # Ensure lighting exists if called independently of render_4view_contact_sheet
        if not any(o.type == "LIGHT" for o in bpy.data.objects):
            created_light_data = bpy.data.lights.new(name="G4_SC_Key", type="AREA")
            created_light_data.energy = STUDIO_KEY_LIGHT_ENERGY
            created_light_obj = bpy.data.objects.new(name="G4_SC_Key", object_data=created_light_data)
            scene.collection.objects.link(created_light_obj)
            created_light_obj.location = STUDIO_KEY_LIGHT_LOC
            created_light_obj.rotation_euler = tuple(math.radians(a) for a in STUDIO_KEY_LIGHT_ROT_DEG)

        arm.animation_data.use_nla = False
        arm.animation_data.action = act
        for o, _, _ in saved_mesh_vis:
            o.hide_viewport = False
            o.hide_render = False

        f_start = int(round(act.frame_range[0]))
        f_end = max(f_start + 1, int(round(act.frame_range[1])))

        hips_def = prof_sc.resolve_def_bone("hips")
        foot_l_def = prof_sc.resolve_def_bone("foot.L")
        mw = arm.matrix_world
        scene.frame_set(f_start)
        bpy.context.view_layer.update()
        anchor_bl = np.array(
            (mw @ arm.pose.bones[hips_def].head)
            if hips_def in arm.pose.bones
            else Vector((0.0, 0.0, SOURCECAM_FALLBACK_HIP_Z_M)),
            dtype=np.float64,
        )
        ws_hip_z = (
            float((mw @ arm.data.bones[hips_def].head_local).z)
            if hips_def in arm.data.bones
            else SOURCECAM_FALLBACK_HIP_Z_M
        )
        ws_ank_z = (
            float((mw @ arm.data.bones[foot_l_def].head_local).z)
            if foot_l_def in arm.data.bones
            else SOURCECAM_FALLBACK_ANKLE_Z_M
        )
        idx_h = motion.joint_index("hips")
        leg_ratio = (ws_hip_z - ws_ank_z) / mc.compute_motion_leg_span_m(motion)

        # Anchor on canonical pelvis joint_pos_world at the recipe's actual first source frame
        # (avoids SMPL transl vs. pelvis J0_rest bias and honors f_start > 0).
        src_f0 = float(resolved_src_indices[0]) if resolved_src_indices else 0.0
        anchor_yup = _sample_pos_at_frame(motion.joint_pos_world[:, idx_h, :], src_f0)

        cam_pose = mc.canonical_camera_to_blender_pose(
            motion.cam_K,
            motion.cam_R_w2c,
            motion.cam_t_w2c,
            motion.cam_wh,
            yaw_deg=resolved_yaw,
            anchor_yup=anchor_yup,
            anchor_bl=anchor_bl,
            scale=leg_ratio,
        )

        # Fold any even-integer tile rounding (th vs tw*H/W) into pixel_aspect ratio.
        # Blender clamps pixel_aspect_x/y >= 1.0, so normalize both components to preserve pa_y / pa_x == tile_pa_y.
        tile_pa_y = cam_pose.pixel_aspect_y * (float(H) * float(tw)) / (float(W) * float(th))

        cam_d = bpy.data.cameras.new("G4_SourceCam")
        cam_d.sensor_fit = "HORIZONTAL"
        cam_d.sensor_width = cam_pose.sensor_width_mm
        cam_d.lens = cam_pose.lens_mm
        cam_d.shift_x = cam_pose.shift_x
        cam_d.shift_y = cam_pose.shift_y
        if tile_pa_y >= 1.0:
            scene.render.pixel_aspect_x = 1.0
            scene.render.pixel_aspect_y = tile_pa_y
        else:
            scene.render.pixel_aspect_x = 1.0 / tile_pa_y
            scene.render.pixel_aspect_y = 1.0

        cam_o = bpy.data.objects.new("G4_SourceCam", cam_d)
        scene.collection.objects.link(cam_o)
        R_c = cam_pose.rotation_matrix
        loc_c = cam_pose.location
        cam_o.matrix_world = Matrix((
            (float(R_c[0, 0]), float(R_c[0, 1]), float(R_c[0, 2]), float(loc_c[0])),
            (float(R_c[1, 0]), float(R_c[1, 1]), float(R_c[1, 2]), float(loc_c[1])),
            (float(R_c[2, 0]), float(R_c[2, 1]), float(R_c[2, 2]), float(loc_c[2])),
            (0.0, 0.0, 0.0, 1.0),
        ))
        scene.camera = cam_o

        os.makedirs(out_dir, exist_ok=True)
        render_files: list[str] = []
        render_arrays: list[np.ndarray] = []
        for fr in key_frames:
            scene.frame_set(int(fr))
            bpy.context.view_layer.update()
            fn = f"{tag}_{action_name}_SourceCam_f{int(fr):02d}.png"
            fpath = os.path.join(out_dir, fn)
            scene.render.filepath = fpath
            bpy.ops.render.render(write_still=True)
            render_files.append(fn)
            render_arrays.append(_load_rgba_image_blender(fpath))

        def _map_keyframes_to_video(vid_n: int) -> list[int]:
            out_idx: list[int] = []
            denom_motion = float(max(motion.num_frames - 1, 1))
            for fr in key_frames:
                if resolved_src_indices:
                    pos = max(0, min(len(resolved_src_indices) - 1, int(fr) - f_start))
                    u = max(0.0, min(1.0, float(resolved_src_indices[pos]) / denom_motion))
                else:
                    u = max(0.0, min(1.0, (float(fr) - f_start) / float(max(f_end - f_start, 1))))
                out_idx.append(int(round(u * max(vid_n - 1, 0))))
            return out_idx

        sheets: dict[str, str] = {}
        vid_frames_used: list[int] = []
        video_used_path = ""
        if source_video:
            if not os.path.isfile(source_video):
                print(
                    f"[SOURCE-CAM] Warning: --source-video file not found: {source_video}; "
                    "saved SourceCam renders only.",
                    flush=True,
                )
            else:
                video_used_path = str(source_video)
                vid_arrays: list[np.ndarray] = []
                vse_res = _extract_video_frames_blender_vse(source_video, _map_keyframes_to_video, tw, th)
                if vse_res is not None:
                    vid_arrays, vid_frames_used = vse_res
                else:
                    vid_n = _probe_video_frame_count(source_video, fallback=motion.num_frames)
                    cand_indices = _map_keyframes_to_video(vid_n)
                    with tempfile.TemporaryDirectory(prefix="byomocap_srcvid_") as tmp_dir:
                        for k_i, v_idx in enumerate(cand_indices):
                            tmp_png = os.path.join(tmp_dir, f"vid_{k_i:02d}.png")
                            if _extract_video_frame_png_ffmpeg(source_video, v_idx, tw, th, tmp_png):
                                vid_arrays.append(_load_rgba_image_blender(tmp_png))
                                vid_frames_used.append(v_idx)
                if len(vid_arrays) == len(render_arrays) and len(vid_arrays) > 0:
                    ren_strip = np.concatenate(render_arrays, axis=1)  # (th, N*tw, 4)
                    vid_strip = np.concatenate(vid_arrays, axis=1)  # (th, N*tw, 4)
                    if mode in ("both", "side_by_side"):
                        # Blender pixel rows are bottom-to-top: row[0:th]=render (bottom), row[th:2*th]=video (top)
                        sbs = np.concatenate([ren_strip, vid_strip], axis=0)
                        sbs_path = os.path.join(out_dir, f"{tag}_{action_name}_SourceCam_sidebyside.png")
                        _save_rgba_image_blender(sbs, sbs_path)
                        sheets["side_by_side"] = sbs_path
                    if mode in ("both", "overlay"):
                        ov = 0.5 * vid_strip + 0.5 * ren_strip
                        ov[..., 3] = 1.0
                        ov_path = os.path.join(out_dir, f"{tag}_{action_name}_SourceCam_overlay.png")
                        _save_rgba_image_blender(ov, ov_path)
                        sheets["overlay"] = ov_path
                else:
                    print(
                        f"[SOURCE-CAM] Warning: could not extract matching frames from {source_video}; "
                        "saved SourceCam renders only.",
                        flush=True,
                    )

        manifest = {
            "action": action_name,
            "key_frames": [int(f) for f in key_frames],
            "source_video": video_used_path,
            "video_frame_indices": vid_frames_used,
            "resolution": [tw, th],
            "camera_pose": {
                "location": [round(float(x), 4) for x in cam_pose.location],
                "lens_mm": round(float(cam_pose.lens_mm), 2),
                "shift_x": round(float(cam_pose.shift_x), 4),
                "shift_y": round(float(cam_pose.shift_y), 4),
                "pixel_aspect_y": round(float(tile_pa_y), MANIFEST_PIXEL_ASPECT_DIGITS),
                "yaw_deg": resolved_yaw,
            },
            "xy_motion_scale": float(xy_motion_scale) if xy_motion_scale is not None else None,
            "render_tiles": render_files,
            "sheets": sheets,
        }
        man_path = os.path.join(out_dir, f"{tag}_{action_name}_SourceCam_manifest.json")
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        manifest["manifest_path"] = man_path
        return manifest
    finally:
        # Clean up temporary camera/light datablocks and restore scene render settings
        if cam_o is not None and cam_o.name in bpy.data.objects:
            bpy.data.objects.remove(cam_o, do_unlink=True)
        if cam_d is not None and cam_d.name in bpy.data.cameras and cam_d.users == 0:
            bpy.data.cameras.remove(cam_d)
        if created_light_obj is not None and created_light_obj.name in bpy.data.objects:
            bpy.data.objects.remove(created_light_obj, do_unlink=True)
        if created_light_data is not None and created_light_data.name in bpy.data.lights and created_light_data.users == 0:
            bpy.data.lights.remove(created_light_data)
        scene.render.engine = saved_render["engine"]
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = saved_render["taa_samples"]
        scene.render.image_settings.file_format = saved_render["file_format"]
        scene.render.image_settings.color_mode = saved_render["color_mode"]
        scene.view_settings.view_transform = saved_render["view_transform"]
        scene.view_settings.look = saved_render["look"]
        scene.view_settings.exposure = saved_render["exposure"]
        scene.render.resolution_x = saved_render["res_x"]
        scene.render.resolution_y = saved_render["res_y"]
        scene.render.resolution_percentage = saved_render["res_pct"]
        scene.render.pixel_aspect_x = saved_render["pa_x"]
        scene.render.pixel_aspect_y = saved_render["pa_y"]
        scene.render.filepath = saved_render["filepath"]
        scene.camera = saved_render["camera"]
        scene.frame_set(saved_render["frame_current"])
        arm.animation_data.use_nla = saved_render["use_nla"]
        arm.animation_data.action = saved_render["action"]
        for o, hv, hr in saved_mesh_vis:
            if o.name in bpy.data.objects:
                o.hide_viewport = hv
                o.hide_render = hr


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="BYOMocap Gate-4 Motion Validator")
    ap.add_argument("--action", required=True, help="Blender Action name to evaluate")
    ap.add_argument(
        "--contract",
        default="weapon_2hand",
        help="Gate-4 contract preset name (unarmed, weapon_carry, weapon_2hand, or loaded pack/plugin name) or external JSON path ('contract.json' / 'pack.json#name')",
    )
    ap.add_argument(
        "--contract-pack",
        action="append",
        default=[],
        help="Optional Gate-4 contract JSON file(s) (single contract or named pack) to register before resolving --contract",
    )
    ap.add_argument("--plugin", action="append", default=[], help="Optional StrategyPlugin .py path registering custom Gate-4 contracts")
    ap.add_argument("--rig-profile", required=True, help="Required JSON RigProfile (configs/rig_profiles/*.json or configs/examples/rig_profiles/*.example.json)")
    ap.add_argument("--out-dir", default=os.path.join(tempfile.gettempdir(), "byomocap_gate4_eval"))
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--motion-npz", default="", help="Optional CanonicalMotion v3 .npz with virtual camera metadata for SourceCam QA")
    ap.add_argument("--source-video", default="", help="Optional source video (.mp4) for matched SourceCam side-by-side / overlay QA sheets")
    ap.add_argument(
        "--yaw-deg",
        type=float,
        default=None,
        help="Optional yaw_deg override for SourceCam alignment (defaults to Action metadata or 0.0)",
    )
    ap.add_argument("--source-cam-mode", default="both", choices=("both", "side_by_side", "overlay"), help="SourceCam comparison sheet mode")
    ap.add_argument(
        "--render-mode",
        default=None,
        choices=QA_RENDER_MODES,
        help="QA render scope: all (4-view + SourceCam), 4view, sourcecam, or none (default: all)",
    )
    ap.add_argument(
        "--tile-res",
        type=int,
        default=STUDIO_TILE_RES_PX,
        help=f"QA tile width/size in pixels (>= {STUDIO_MIN_TILE_RES_PX}; default: {STUDIO_TILE_RES_PX})",
    )
    ap.add_argument(
        "--render-samples",
        type=int,
        default=STUDIO_EEVEE_TAA_SAMPLES,
        help=f"EEVEE TAA sample count for QA renders (>= {STUDIO_MIN_EEVEE_TAA_SAMPLES}; default: {STUDIO_EEVEE_TAA_SAMPLES})",
    )
    ap.add_argument("--no-render", action="store_true", help="Shorthand for --render-mode none")
    ap.add_argument(
        "--no-strict",
        action="store_true",
        help="Exit 0 even if Gate-4 OVERALL_HARD_PASS is False (default: fail closed with exit code 1)",
    )
    args = ap.parse_args(argv)
    if args.no_render and args.render_mode is not None:
        ap.error("--no-render cannot be combined with --render-mode.")
    render_mode = "none" if args.no_render else (args.render_mode or "all")
    if render_mode == "sourcecam" and not args.motion_npz:
        ap.error("--render-mode sourcecam requires --motion-npz.")
    try:
        resolve_qa_render_quality(args.tile_res, args.render_samples)
    except ValueError as exc:
        ap.error(str(exc))

    registry = strat.create_default_registry(plugins=args.plugin, contract_packs=args.contract_pack)
    profile = base.load_rig_profile(args.rig_profile)
    arm = base.resolve_armature(profile)
    rep = evaluate_action(arm, args.action, contract=args.contract, profile=profile, registry=registry)
    os.makedirs(args.out_dir, exist_ok=True)
    rep_path = os.path.join(args.out_dir, f"{args.tag}_{args.action}_scorecard.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)

    print("\n=== GATE 4 DUAL-GATE SCORECARD ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)

    if render_mode in ("all", "4view"):
        man_path = render_4view_contact_sheet(
            arm,
            args.action,
            rep["key_frames"],
            args.out_dir,
            args.tag,
            profile=profile,
            tile_res=args.tile_res,
            samples=args.render_samples,
        )
        print(f"GATE4_RENDER_MANIFEST={man_path}", flush=True)
    if render_mode in ("all", "sourcecam") and args.motion_npz:
        sc_man = render_sourcecam_comparison_sheet(
            arm,
            args.action,
            rep["key_frames"],
            args.out_dir,
            args.tag,
            motion_npz=args.motion_npz,
            source_video=args.source_video,
            yaw_deg=args.yaw_deg,
            profile=profile,
            mode=args.source_cam_mode,
            tile_width=args.tile_res,
            samples=args.render_samples,
        )
        if sc_man is not None:
            print(f"GATE4_SOURCECAM_MANIFEST={sc_man['manifest_path']}", flush=True)
            for skey, spath in sc_man.get("sheets", {}).items():
                print(f"GATE4_SOURCECAM_{skey.upper()}={spath}", flush=True)

    print(f"GATE4_SCORECARD_JSON={rep_path}", flush=True)
    print(f"GATE4_OVERALL_PASS={rep['OVERALL_HARD_PASS']}", flush=True)
    if not rep.get("OVERALL_HARD_PASS", False):
        strat.enforce_gate4_strict([args.action], strict=not args.no_strict)


if __name__ == "__main__":
    main()
