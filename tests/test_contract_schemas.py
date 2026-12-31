"""Unit tests for pure-stdlib `scripts/local/contract_schemas.py` SSOT (BYOMocap #49 Slices 1 & 2)."""
from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
if str(SCRIPTS_LOCAL) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_LOCAL))

import contract_schemas as cs  # noqa: E402


def test_contract_schemas_imports_cleanly_under_stdlib_only_python() -> None:
    """`contract_schemas.py` must import with `-S` (zero site-packages / bpy / numpy / yaml)."""
    code = (
        f"import sys; sys.path.insert(0, {str(SCRIPTS_LOCAL)!r}); "
        "import contract_schemas as cs; "
        "assert len(cs.CANONICAL_JOINT_NAMES) == 22; "
        "print('STDLIB_ONLY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "STDLIB_ONLY_OK" in proc.stdout


def test_bundled_rig_profiles_load_and_roundtrip_without_drift() -> None:
    """Enforce generic-template vs concrete-example taxonomy and 1:1 round-trip parity (#51)."""
    templates_dir = REPO_ROOT / "configs" / "rig_profiles"
    examples_dir = REPO_ROOT / "configs" / "examples" / "rig_profiles"
    template_paths = sorted(templates_dir.glob("*.json"))
    example_paths = sorted(examples_dir.glob("*.json"))

    assert [p.name for p in template_paths] == [
        "biped_arp_native.json",
        "biped_byorig.json",
        "biped_mixamo.json",
    ]
    assert [p.name for p in example_paths] == [
        "biped_byorig_staff.example.json",
        "testrig54_staff.example.json",
    ]

    # Taxonomy invariant: generic templates under configs/rig_profiles/ MUST be strictly unarmed
    for path in template_paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        prof = cs.RigProfile.from_json_file(path)
        assert prof.to_json_dict() == raw, f"Round-trip drift in template {path.name}"
        assert prof.name == path.stem, f"Template name {prof.name!r} != filename stem {path.stem!r}"
        assert prof.archetype == "biped_unarmed", f"Generic template {path.name} must be unarmed"
        assert raw["weapon_spec"] == {"enabled": False}, f"Generic template {path.name} must have minimal unarmed weapon_spec"
        assert prof.weapon_spec.enabled is False, f"Generic template {path.name} must not embed weapon_spec instance data"
        assert prof.weapon_mesh_name == "", f"Generic template {path.name} must not hardcode weapon_mesh_name"
        assert prof.engine_contract.weapon_socket == "", f"Generic template {path.name} must leave engine_contract.weapon_socket empty"
        assert prof.weapon_spec.length_m is None
        assert prof.weapon_spec.grip_radius_m is None
        assert prof.weapon_spec.grip_l_rest_offset_y is None
        assert prof.weapon_spec.rail_bounds_y is None

    # Concrete examples under configs/examples/rig_profiles/ use .example.json & validate armed bounds
    for path in example_paths:
        assert path.name.endswith(".example.json"), f"Example instance must use .example.json suffix: {path.name}"
        raw = json.loads(path.read_text(encoding="utf-8"))
        prof = cs.RigProfile.from_json_file(path)
        assert prof.to_json_dict() == raw, f"Round-trip drift in example {path.name}"
        expected_name = path.name.removesuffix(".example.json")
        assert prof.name == expected_name, f"Example name {prof.name!r} != filename prefix {expected_name!r}"
        assert prof.archetype == "biped_weapon", f"Weapon example {path.name} must declare archetype='biped_weapon'"
        assert prof.weapon_mesh_name != "", f"Weapon example {path.name} must declare weapon_mesh_name"
        assert prof.weapon_spec.enabled is True
        assert prof.engine_contract.weapon_socket == prof.weapon_spec.weapon_socket
        assert prof.weapon_spec.rail_bounds_y is not None
        r_lo, r_hi = prof.weapon_spec.grip_local_y_bounds(0.0)
        l_lo, l_hi = prof.weapon_spec.grip_local_y_bounds(prof.weapon_spec.grip_l_rest_offset_y)
        assert math.isclose(r_lo, prof.weapon_spec.rail_bounds_y[0], abs_tol=1e-6)
        assert math.isclose(r_hi, prof.weapon_spec.rail_bounds_y[1], abs_tol=1e-6)
        assert math.isclose(l_lo + prof.weapon_spec.grip_l_rest_offset_y, prof.weapon_spec.rail_bounds_y[0], abs_tol=1e-6)
        assert math.isclose(l_hi + prof.weapon_spec.grip_l_rest_offset_y, prof.weapon_spec.rail_bounds_y[1], abs_tol=1e-6)

    # REV-1: generic biped_byorig.json must match biped_byorig_staff.example.json on all shared BYORig64 keys
    byorig_tpl = json.loads((templates_dir / "biped_byorig.json").read_text(encoding="utf-8"))
    byorig_staff = json.loads((examples_dir / "biped_byorig_staff.example.json").read_text(encoding="utf-8"))
    for k in (
        "armature_name",
        "character_mesh_prefix",
        "root_ctrl",
        "footwear_meshes",
        "ctrl_prefixes",
        "ctrl_bones",
        "def_bones",
        "clavicle_auto_bones",
    ):
        assert byorig_tpl[k] == byorig_staff[k], f"biped_byorig.json vs biped_byorig_staff.example.json drift on {k!r}"
    ec_tpl = {k: v for k, v in byorig_tpl["engine_contract"].items() if k != "weapon_socket"}
    ec_staff = {k: v for k, v in byorig_staff["engine_contract"].items() if k != "weapon_socket"}
    assert ec_tpl == ec_staff, "biped_byorig.json vs biped_byorig_staff.example.json engine_contract drift"
    assert byorig_tpl["engine_contract"]["weapon_socket"] == ""
    assert byorig_staff["engine_contract"]["weapon_socket"] == byorig_staff["weapon_spec"]["weapon_socket"]

    # Immutability: frozen dataclass + MappingProxyType maps reject mutation
    sample_prof = cs.RigProfile.from_json_file(template_paths[0])
    with pytest.raises(AttributeError):
        sample_prof.name = "mutated"  # type: ignore[misc]
    assert sample_prof.ctrl_bones is not None
    with pytest.raises(TypeError):
        sample_prof.ctrl_bones["hips"] = "MUTATED"  # type: ignore[index]


def test_shipped_default_and_workflow_rig_profile_paths_resolve_and_load() -> None:
    """REV-2: Every configured default/workflow `rig_profile` path must exist on disk and parse via `RigProfile`."""
    import yaml

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from comfyui_nodes.nodes import BYOMocapBlenderIKRetarget

    # 1. Core ComfyUI node INPUT_TYPES default stays empty generic (zero hardcoded example rig path)
    assert BYOMocapBlenderIKRetarget.INPUT_TYPES()["required"]["rig_profile"][1]["default"] == ""

    # 2. All shipped ComfyUI workflow JSONs (including byomocap_gem_soma_extract.json)
    wf_paths = sorted((REPO_ROOT / "workflows" / "comfyui").glob("*.json"))
    assert len(wf_paths) >= 4
    checked_wf = 0
    for wf_p in wf_paths:
        wf = json.loads(wf_p.read_text(encoding="utf-8"))
        for spec in wf.values():
            if isinstance(spec, dict) and spec.get("class_type") == "BYOMocapBlenderIKRetarget":
                rp = spec["inputs"]["rig_profile"]
                cs.RigProfile.from_json_file(REPO_ROOT / rp)
                checked_wf += 1
    assert checked_wf >= 4

    # 3. Colab E2E verifier graph builder
    from unittest import mock

    from comfyui_nodes.nodes import NODE_CLASS_MAPPINGS

    scripts_colab = str(REPO_ROOT / "scripts" / "colab")
    if scripts_colab not in sys.path:
        sys.path.insert(0, scripts_colab)
    import run_comfyui_e2e_verify as e2e_mod

    fake_info = {k: {} for k in NODE_CLASS_MAPPINGS}
    with mock.patch.object(e2e_mod, "http_json", return_value=fake_info):
        graph = e2e_mod.build_full_e2e_graph(
            "http://localhost:8188",
            mode="i2v",
            models=None,
            comfy_dir=Path("/tmp/comfy"),
            span_model_name="span.pth",
            start_img_name="start.png",
            prompt_text="test",
            width=640,
            height=360,
            length=41,
            steps=4,
            seed=42,
            tag="ci",
            out_root=Path("/tmp/out"),
            work_dir=Path("/tmp/work"),
            drive_root=Path("/tmp/drive"),
            smplh_npz="/tmp/smplh.npz",
            blender_exe=Path("/usr/bin/blender"),
            blend_in="AUTO_TEST_RIG",
            action_filter="staff_light_thrust",
            skip_h3_video="/tmp/in.mp4",
        )
    cs.RigProfile.from_json_file(REPO_ROOT / graph["24"]["inputs"]["rig_profile"])

    # 4. configs/pipeline.example.yaml
    pipe_cfg = yaml.safe_load((REPO_ROOT / "configs" / "pipeline.example.yaml").read_text(encoding="utf-8"))
    cs.RigProfile.from_json_file(REPO_ROOT / pipe_cfg["retarget"]["rig_profile"])


def test_weapon_spec_rail_bounds_derivation_asymmetry_and_fail_closed_validation() -> None:
    # 1. Explicit asymmetric rail_bounds_y (e.g., polearm / halberd)
    polearm = cs.WeaponSpec.from_dict(
        {
            "enabled": True,
            "length_m": 2.00,
            "grip_radius_m": 0.017,
            "grip_l_rest_offset_y": 0.45,
            "rail_bounds_y": [-0.35, 1.55],
        }
    )
    assert polearm.rail_bounds_y == (-0.35, 1.55)
    assert polearm.grip_local_y_bounds(0.0) == (-0.35, 1.55)
    assert polearm.grip_local_y_bounds(polearm.grip_l_rest_offset_y) == (-0.80, 1.10)

    # 2. Ratio derivation uses Decimal ROUND_DOWN (0.1 mm floor) — never rounds up past length_m
    derived_default = cs.WeaponSpec.from_dict(
        {
            "enabled": True,
            "length_m": 1.111,
            "grip_radius_m": 0.018,
            "grip_l_rest_offset_y": 0.20,
        }
    )
    # 1.111 * 0.45 = 0.49995 -> ROUND_DOWN at 0.0001 -> 0.4999
    assert derived_default.rail_bounds_y == (-0.4999, 0.4999)

    derived_custom = cs.WeaponSpec.from_dict(
        {
            "enabled": True,
            "length_m": 1.50,
            "grip_radius_m": 0.018,
            "grip_l_rest_offset_y": 0.20,
            "rail_slide_ratio": 0.40,
        }
    )
    assert derived_custom.rail_bounds_y == (-0.6, 0.6)

    # 3. Fail-closed rejections
    base_armed = {
        "enabled": True,
        "length_m": 1.80,
        "grip_radius_m": 0.018,
        "grip_l_rest_offset_y": 0.25,
    }
    bad_cases = [
        # Mutual exclusion
        ({**base_armed, "rail_bounds_y": [-0.7, 0.7], "rail_slide_ratio": 0.45}, "both"),
        # Span exceeds length_m
        ({**base_armed, "rail_bounds_y": [-1.0, 1.0]}, "exceeds"),
        # Inverted / degenerate bounds
        ({**base_armed, "rail_bounds_y": [0.5, 0.5]}, "min_m < max_m"),
        ({**base_armed, "rail_bounds_y": [0.5, -0.5]}, "min_m < max_m"),
        # Origin 0.0 outside rail_bounds_y
        ({**base_armed, "rail_bounds_y": [0.10, 0.90]}, "0.0"),
        # grip_l_rest_offset_y outside rail_bounds_y
        ({**base_armed, "rail_bounds_y": [-0.50, 0.20]}, "grip_l_rest_offset_y"),
        # rail_slide_ratio out of (0, 0.5]
        ({**base_armed, "rail_slide_ratio": 0.51}, "rail_slide_ratio"),
        ({**base_armed, "rail_slide_ratio": 0.0}, "rail_slide_ratio"),
        ({**base_armed, "rail_slide_ratio": True}, "rail_slide_ratio"),
        # Unknown key
        ({**base_armed, "typo_key": 1}, "Unknown"),
        # Non-bool enabled
        ({**base_armed, "enabled": 1}, "boolean"),
        # REV-3: omitting 'enabled' while providing weapon fields fails closed (no silent unarmed downgrade)
        ({"length_m": 1.80, "grip_radius_m": 0.018, "grip_l_rest_offset_y": 0.25}, "omits 'enabled'"),
        ({"weapon_socket": "DEF-axe"}, "omits 'enabled'"),
        # REV-3: enabled=False with armed geometry fields fails closed
        ({"enabled": False, "length_m": 1.80}, "enabled=false"),
        ({"enabled": False, "rail_bounds_y": [-0.5, 0.5]}, "enabled=false"),
    ]
    for payload, match in bad_cases:
        with pytest.raises(ValueError, match=match):
            cs.WeaponSpec.from_dict(payload)

    # 4. Unarmed WeaponSpec rejects half_length_m and grip_local_y_bounds access
    unarmed = cs.WeaponSpec(enabled=False)
    assert unarmed.to_json_dict() == {"enabled": False}
    with pytest.raises(ValueError, match="disabled"):
        _ = unarmed.half_length_m
    with pytest.raises(ValueError, match="disabled"):
        unarmed.grip_local_y_bounds(0.0)


def test_engine_contract_and_rig_profile_fail_closed_validation() -> None:
    ec = cs.EngineContract.from_dict(
        {
            "def_prefix": "DEF-",
            "pure_lbs_preserve_volume": False,
            "pure_lbs_max_weights": 4,
            "weapon_socket": "DEF-weapon_root",
            "animations_importer": "animation_library",
            "godot_humanoid_retarget": False,
        }
    )
    assert ec.to_json_dict()["godot_humanoid_retarget"] is False

    for bad_ec in (
        "not_a_dict",
        {"pure_lbs_max_weights": True},
        {"pure_lbs_max_weights": 0},
        {"pure_lbs_preserve_volume": "false"},
        {"godot_humanoid_retarget": 1},
        {"unknown_key": 1},
    ):
        with pytest.raises(ValueError):
            cs.EngineContract.from_dict(bad_ec)

    # Unknown top-level RigProfile key fails closed
    with pytest.raises(ValueError, match="Unknown"):
        cs.RigProfile.from_dict({"name": "x", "bogus_key": 123})

    # Non-mapping top-level fails closed
    with pytest.raises(ValueError, match="JSON object"):
        cs.RigProfile.from_dict(["not", "a", "dict"])


def test_compute_grip_local_y_bounds_validation() -> None:
    assert cs.compute_grip_local_y_bounds((-0.963, 0.963), 0.28) == (-1.243, 0.683)
    assert cs.compute_grip_local_y_bounds((-0.963, 0.963), 0.0) == (-0.963, 0.963)
    for bad_bounds, off in (
        ((0.5, 0.5), 0.0),
        ((0.5, -0.5), 0.0),
        ((-0.5, float("nan")), 0.0),
        ((-0.5, 0.5), float("inf")),
        ((-0.5, 0.5), True),
        ((0.0,), 0.0),
    ):
        with pytest.raises(ValueError):
            cs.compute_grip_local_y_bounds(bad_bounds, off)


def test_shared_primitive_validators_and_def_bone_prefix_resolution() -> None:
    # validate_non_negative_float
    assert cs.validate_non_negative_float(0, "x") == 0.0
    assert cs.validate_non_negative_float(1.25, "x") == 1.25
    for bad in (-0.01, True, float("nan"), float("inf"), "0.5"):
        with pytest.raises(ValueError, match="x"):
            cs.validate_non_negative_float(bad, "x")

    # validate_unit_interval
    assert cs.validate_unit_interval(0.0, "u") == 0.0
    assert cs.validate_unit_interval(0.5, "u") == 0.5
    assert cs.validate_unit_interval(1.0, "u") == 1.0
    for bad in (-0.01, 1.01, False, float("nan"), float("inf"), "0.5"):
        with pytest.raises(ValueError, match="u"):
            cs.validate_unit_interval(bad, "u")

    # validate_vec3_finite
    assert cs.validate_vec3_finite([1, -2.5, 0], "v") == (1.0, -2.5, 0.0)
    for bad in ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [1.0, True, 0.0], [1.0, float("nan"), 0.0], "123"):
        with pytest.raises(ValueError, match="v"):
            cs.validate_vec3_finite(bad, "v")

    # validate_single_segment_filename (REV-8: allows double-dots inside names, blocks '.' / '..' / paths)
    assert cs.validate_single_segment_filename(" hero..v2.glb ", "fn") == "hero..v2.glb"
    for bad in ("", "   ", ".", "..", "../escape.glb", "sub/a.glb", r"sub\a.glb", "/tmp/a.glb", "C:a.glb", 123):
        with pytest.raises(ValueError, match="fn"):
            cs.validate_single_segment_filename(bad, "fn")

    # REV-4: resolve_def_bone honors engine_contract.def_prefix & canonical chest->spine.002 stem
    p_def = cs.RigProfile()
    assert p_def.resolve_def_bone("head") == "DEF-head"
    assert p_def.resolve_def_bone("chest") == "DEF-spine.002"
    p_empty = cs.RigProfile.from_json_file(REPO_ROOT / "configs" / "rig_profiles" / "biped_arp_native.json")
    assert p_empty.resolve_def_bone("head") == "head"
    assert p_empty.resolve_def_bone("chest") == p_empty.def_bones["chest"]
    p_mix = cs.RigProfile.from_json_file(REPO_ROOT / "configs" / "rig_profiles" / "biped_mixamo.json")
    assert p_mix.resolve_def_bone("head") == "mixamorig:head"

    # coerce_rig_profile helper
    assert cs.coerce_rig_profile(p_def) is p_def
    assert cs.coerce_rig_profile(None) == cs.RigProfile()
    assert cs.coerce_rig_profile({"name": "coerced"}).name == "coerced"


def test_recovery_configs_match_pipeline_example_yaml_ssot() -> None:
    """ExtractionConfig, WiLoRHandsConfig, and VideoGenerationConfig stay locked to `configs/pipeline.example.yaml`."""
    from dataclasses import replace
    import yaml

    pipeline_yaml = yaml.safe_load((REPO_ROOT / "configs" / "pipeline.example.yaml").read_text(encoding="utf-8"))
    assert isinstance(pipeline_yaml, dict)

    vg_yaml = pipeline_yaml["video_generation"]
    vg_parsed = cs.VideoGenerationConfig.from_dict(vg_yaml)
    assert vg_parsed.to_yaml_dict() == vg_yaml
    # Core default leaves actor_reference_dir empty (zero showcase literals in core code) while matching all other fields.
    assert cs.VideoGenerationConfig().actor_reference_dir == ""
    assert replace(vg_parsed, actor_reference_dir="") == cs.VideoGenerationConfig()
    assert vg_parsed.options_for_backend("comfyui_minimax_h3")["length"] == 73
    assert vg_parsed.options_for_backend("tela_minimax_h3")["preset"] == cs.DEFAULT_TELA_I2V_PRESET_PATH

    sr_yaml = pipeline_yaml["super_resolution"]
    sr_parsed = cs.SuperResolutionConfig.from_dict(sr_yaml)
    assert sr_parsed == cs.SuperResolutionConfig()
    assert sr_parsed.to_yaml_dict() == sr_yaml
    assert sr_parsed.target_dimensions() == (1920, 1080)

    rt_yaml = pipeline_yaml["runtime"]
    rt_parsed = cs.RuntimeConfig.from_dict(rt_yaml)
    assert rt_parsed == cs.RuntimeConfig()
    assert rt_parsed.to_yaml_dict() == rt_yaml
    assert set(pipeline_yaml.keys()).issubset(cs.PIPELINE_CONFIG_SECTIONS)
    # Downstream WiLoR parser stays green even when `wilor_hands:` is omitted alongside `runtime:`.
    no_wilor_pipeline = {k: v for k, v in pipeline_yaml.items() if k != "wilor_hands"}
    assert cs.WiLoRHandsConfig.from_pipeline_dict(no_wilor_pipeline) == cs.WiLoRHandsConfig()

    ext_yaml = pipeline_yaml["extraction"]
    ext_parsed = cs.ExtractionConfig.from_dict(ext_yaml)
    assert ext_parsed == cs.ExtractionConfig()
    assert ext_parsed.to_yaml_dict() == ext_yaml
    assert ext_parsed.options_for_backend("flowhmr_wilor") == {"checkpoint": "base"}
    assert ext_parsed.options_for_backend("gem_soma") == {"postprocess": True, "device": "cuda"}

    wilor_yaml = pipeline_yaml["wilor_hands"]
    wilor_parsed = cs.WiLoRHandsConfig.from_dict(wilor_yaml)
    assert wilor_parsed == cs.WiLoRHandsConfig()
    assert wilor_parsed.to_dict() == wilor_yaml


def test_recovery_configs_fail_closed_validation() -> None:
    # ExtractionConfig accepts custom third-party plugin backends cleanly
    custom = cs.ExtractionConfig.from_dict(
        {
            "backend": "custom_mhr",
            "camera_mode": "dynamic",
            "backends": {
                "flowhmr_wilor": {
                    "checkpoint": "rl_smooth",
                    "det_imgsz": 1920,
                    "det_imgsz_max": 1920,
                    "wrist_roi": "always",
                    "smplh_npz": "/models/smplh.npz",
                },
                "gem_soma": {"postprocess": False, "device": "cpu", "soma_assets": "/models/soma"},
                "custom_mhr": {"checkpoint": "/models/mhr.pt"},
            },
        }
    )
    assert custom.backend == "custom_mhr"
    assert custom.camera_mode == "dynamic"
    assert custom.options_for_backend("flowhmr_wilor")["det_imgsz_max"] == 1920
    assert custom.options_for_backend("gem_soma")["soma_assets"] == "/models/soma"
    assert custom.options_for_backend("custom_mhr") == {"checkpoint": "/models/mhr.pt"}
    assert custom.options_for_backend("unlisted") == {}

    for bad_ext in (
        "not_a_dict",
        {"unknown_key": 1},
        {"backend": 123},
        {"backend": ""},
        {"backend": None},
        {"camera_mode": "orbit"},
        {"camera_mode": ""},
        {"camera_mode": None},
        {"backends": "not_a_dict"},
        {"backends": None},
        {"backends": {"flowhmr_wilor": None}},
        {"backends": {"flowhmr_wilor": {"checkpoint": None}}},
        {"backends": {"flowhmr_wilor": {"checkpoint": "latest"}}},
        {"backends": {"flowhmr_wilor": {"checkpoint": ""}}},
        {"backends": {"flowhmr_wilor": {"also_latest": True}}},
        {"backends": {"flowhmr_wilor": {"use_latest": True}}},
        {"backends": {"flowhmr_wilor": {"det_imgsz_max": 0}}},
        {"backends": {"flowhmr_wilor": {"wrist_roi": "never"}}},
        {"backends": {"flowhmr_wilor": {"bogus": 1}}},
        {"backends": {"gem_soma": None}},
        {"backends": {"gem_soma": {"postprocess": "false"}}},
        {"backends": {"gem_soma": {"postprocess": None}}},
        {"backends": {"gem_soma": {"device": ""}}},
        {"backends": {"gem_soma": {"device": None}}},
        {"backends": {"gem_soma": {"bogus": 1}}},
        {"backends": {"custom_mhr": "not_a_dict"}},
        {"backends": {"custom_mhr": None}},
    ):
        with pytest.raises(ValueError):
            cs.ExtractionConfig.from_dict(bad_ext)

    # WiLoRHandsConfig accepts explicit int det_imgsz and fails closed on invalid fields / explicit nulls
    w_explicit = cs.WiLoRHandsConfig.from_dict({"det_imgsz": 1920, "det_imgsz_max": 1920, "wrist_roi": "always"})
    assert w_explicit.det_imgsz == 1920
    assert w_explicit.wrist_roi == "always"

    # REV-1: WiLoRHandsConfig.from_pipeline_dict() supports extraction-only YAML & flat JSON, fails closed on bad roots
    assert cs.WiLoRHandsConfig.from_pipeline_dict({"extraction": {"backend": "flowhmr_wilor"}}) == cs.WiLoRHandsConfig()
    assert cs.WiLoRHandsConfig.from_pipeline_dict({}) == cs.WiLoRHandsConfig()
    assert cs.WiLoRHandsConfig.from_pipeline_dict({"det_imgsz_max": 1600}).det_imgsz_max == 1600
    assert cs.WiLoRHandsConfig.from_pipeline_dict({"wilor_hands": {"wrist_roi": "off"}}).wrist_roi == "off"
    for bad_pipe in (
        ["not_a_dict"],
        123,
        False,
        {"wilor_hands": None},
        {"wilor_hands": "not_a_dict"},
        {"typo_section": 1},
    ):
        with pytest.raises(ValueError):
            cs.WiLoRHandsConfig.from_pipeline_dict(bad_pipe)

    for bad_wilor in (
        "not_a_dict",
        {"unknown_key": 1},
        {"det_imgsz": "bogus"},
        {"det_imgsz": None},
        {"det_imgsz": True},
        {"det_imgsz": 0},
        {"det_imgsz_min": 1600, "det_imgsz_max": 1280},
        {"det_imgsz_scale": 0.0},
        {"det_conf": 1.5},
        {"det_conf": None},
        {"valid_conf": -0.1},
        {"pnp_conf_min": float("nan")},
        {"pnp_err_ratio": 0.0},
        {"wrist_roi": "never"},
        {"roi_min_px": 512, "roi_max_px": 256},
        {"roi_allow_handedness_override": "yes"},
        {"roi_direct_vit_fallback": 1},
    ):
        with pytest.raises(ValueError):
            cs.WiLoRHandsConfig.from_dict(bad_wilor)

    # WeaponPriorConfig round-trip & fail-closed checks
    wp = cs.WeaponPriorConfig.from_dict({"facing": "right", "init_sign": "backward", "seed": 7})
    assert wp.facing == "right" and wp.init_sign == "backward" and wp.seed == 7
    assert cs.WeaponPriorConfig.from_dict(wp.to_dict()) == wp

    for bad_wp in (
        "not_a_dict",
        {"unknown_key": 1},
        {"tracker": ""},
        {"facing": "up"},
        {"init_sign": "sideways"},
        {"fps": 0.0},
        {"fps": None},
        {"smooth_tau_s": -0.1},
        {"smooth_tau_s": 5.0},
        {"pitch_offset_deg": float("inf")},
        {"downsample": 0},
        {"min_conf": 1.2},
        {"min_detect_ratio": 0.0},
        {"seed": True},
        {"seed": 1.5},
    ):
        with pytest.raises(ValueError):
            cs.WeaponPriorConfig.from_dict(bad_wp)


def test_humanoid_policy_and_combat_quality_gate_json_taxonomy_and_boundaries() -> None:
    """Issue #55: `configs/defaults/` is retired; generic `humanoid_base.json` stays 1:1 with SSOT and zero weapon/combat keys."""
    assert not (REPO_ROOT / "configs" / "defaults").exists(), "Retired configs/defaults/ directory must not exist."

    policy_path = REPO_ROOT / "configs" / "retarget_policies" / "humanoid_base.json"
    combat_pack_path = REPO_ROOT / "configs" / "examples" / "action_presets" / "combat_quality_gates.example.json"
    assert policy_path.is_file(), f"Missing generic humanoid policy: {policy_path}"
    assert combat_pack_path.is_file(), f"Missing combat Motion Quality Gate example pack: {combat_pack_path}"

    policy_json = json.loads(policy_path.read_text(encoding="utf-8"))
    assert policy_json == cs.DEFAULT_HUMANOID_POLICY.to_json_dict()
    assert cs.HumanoidRetargetPolicy.from_json_file(policy_path) == cs.DEFAULT_HUMANOID_POLICY
    assert cs.DEFAULT_HUMANOID_POLICY.solver.jump_scale == 1.0

    # Strict boundary guard: generic humanoid_base.json contains ZERO weapon/combat/showcase-clip keys
    forbidden_substrings = (
        "weapon",
        "staff",
        "polearm",
        "rail",
        "carry",
        "grip",
        "thrust",
        "whip",
        "cleave",
        "sweep",
        "guard",
        "arc",
        "target_frames",
    )

    def _collect_keys(obj: object) -> list[str]:
        keys: list[str] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                keys.append(str(k))
                keys.extend(_collect_keys(v))
        elif isinstance(obj, list):
            for item in obj:
                keys.extend(_collect_keys(item))
        return keys

    all_policy_keys = _collect_keys(policy_json)
    leaked = [k for k in all_policy_keys if any(tok in k.lower() for tok in forbidden_substrings)]
    assert leaked == [], f"Generic humanoid_base.json leaked weapon/combat/clip keys: {leaked}"

    # Core built-in Motion Quality Gate contracts are strictly the 3 physical contact topologies
    assert cs.BUILTIN_QUALITY_GATE_CONTRACTS == ("unarmed", "weapon_carry", "weapon_2hand")
    assert set(cs.CORE_QUALITY_GATE_CONTRACTS.keys()) == {"unarmed", "weapon_carry", "weapon_2hand"}
    assert cs.default_quality_gate_contract_for_arm_mode("fk") == "unarmed"
    assert cs.default_quality_gate_contract_for_arm_mode("ik-hand") == "unarmed"
    assert cs.default_quality_gate_contract_for_arm_mode("weapon-carry", carry_hand="L") == {
        "preset": "weapon_carry",
        "weapon_hands": "L",
    }
    assert cs.default_quality_gate_contract_for_arm_mode("weapon-2hand") == "weapon_2hand"

    # Concrete combat Motion Quality Gate contracts live in configs/examples/action_presets/ and load cleanly at runtime
    combat_contracts = cs.load_quality_gate_contracts_json(combat_pack_path)
    assert set(combat_contracts.keys()) == {"horizontal_sweep", "linear_thrust", "vertical_cleave", "guard_stance"}
    assert combat_contracts["horizontal_sweep"].min_sweep_az_deg == 140.0
    assert combat_contracts["horizontal_sweep"].min_peak_angvel_dps == 220.0
    assert combat_contracts["linear_thrust"].max_active_elev_deg == 25.0
    assert combat_contracts["vertical_cleave"].max_ge_cm == 1.5
    assert combat_contracts["guard_stance"].max_active_elev_deg == 60.0


def test_retargeting_source_profile_quality_gate_and_policy_contracts(tmp_path: Path) -> None:
    """Validate frozen Retargeting Domain `SourceProfile`, `QualityGateContract`, rail ratios, and policy layering."""
    # SourceProfile round-trip against mixamo_humanoid.json + fail-closed checks
    sp_path = REPO_ROOT / "configs" / "source_profiles" / "mixamo_humanoid.json"
    sp = cs.SourceProfile.from_json_file(sp_path)
    assert sp.name == "mixamo_humanoid"
    assert len(sp.finger_map) == 30
    assert cs.SourceProfile.from_dict(sp.to_json_dict()) == sp
    assert cs.coerce_source_profile(sp) is sp
    assert cs.coerce_source_profile(sp.to_json_dict()) == sp

    for bad_sp in (
        "not_a_dict",
        {"name": "x"},
        {"name": "", "body_map": {"hips": "Hips"}},
        {"name": "x", "body_map": {}},
        {"name": "x", "body_map": {"hips": "Hips"}, "prefix_regex": "[unclosed"},
        {"name": "x", "body_map": {"hips": "Hips"}, "unknown_key": 1},
    ):
        with pytest.raises(ValueError):
            cs.SourceProfile.from_dict(bad_sp)

    # Core QualityGateContract topology baselines, overrides, effective_weapon_hands, and fail-closed validation
    w2h = cs.CORE_QUALITY_GATE_CONTRACTS["weapon_2hand"]
    assert w2h.require_weapon is True
    assert w2h.effective_weapon_hands(True) == "both"
    assert cs.QualityGateContract(name="auto_hands").effective_weapon_hands(False) == "none"
    overridden = w2h.with_overrides({"min_sweep_az_deg": 110.0, "max_wb_deg": 35.0, "min_peak_angvel_dps": 220.0})
    assert overridden.min_sweep_az_deg == 110.0
    assert overridden.max_wb_deg == 35.0
    assert overridden.min_peak_angvel_dps == 220.0
    assert cs.QualityGateContract.from_dict(overridden.to_json_dict()) == overridden

    for bad_qg, err_pat in (
        ("not_a_dict", "mapping"),
        ({"name": ""}, "name"),
        ({"name": "x", "require_weapon": "yes"}, "require_weapon"),
        ({"name": "x", "weapon_hands": "invalid"}, "weapon_hands"),
        ({"name": "x", "min_sweep_az_deg": -1.0}, "min_sweep_az_deg"),
        ({"name": "x", "max_active_elev_deg": 120.0}, "max_active_elev_deg"),
        ({"name": "x", "max_wb_deg": 0.0}, "max_wb_deg"),
        ({"name": "x", "max_ge_cm": -0.5}, "max_ge_cm"),
        ({"name": "x", "unknown_key": 1}, "unknown_key"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            cs.QualityGateContract.from_dict(bad_qg)
    with pytest.raises(ValueError, match="max_active_elev_deg"):
        cs.QualityGateContract(name="x", max_active_elev_deg=90.1)

    # Legacy "gate4_contract" recipe key fails closed via standard unknown-key rejection (zero compat shims)
    with pytest.raises(ValueError, match="Unknown"):
        cs.MotionActionRecipe.from_dict({"action": "a", "npz": "x.npz", "gate4_contract": "unarmed"})
    with pytest.raises(ValueError, match="Unknown"):
        cs.FbxActionRecipe.from_dict({"action": "a", "fbx": "x.fbx", "gate4_contract": "unarmed"})

    # Dimensionless rail ratio resolution on WeaponSpec scales across weapon lengths
    staff_spec = cs.RigProfile.from_json_file(
        REPO_ROOT / "configs" / "examples" / "rig_profiles" / "biped_byorig_staff.example.json"
    ).weapon_spec
    sword_spec = cs.WeaponSpec(
        enabled=True,
        weapon_socket="DEF-weapon_root",
        length_m=1.0,
        grip_radius_m=0.018,
        grip_l_rest_offset_y=0.12,
        rail_bounds_y=(-0.4, 0.4),
    )
    assert abs(staff_spec.resolve_rail_pos(cs.DEFAULT_S_R_RAIL_RATIO_LEFT_FRONT) - (-0.52002)) < 1e-6
    assert abs(staff_spec.resolve_rail_pos(cs.DEFAULT_CARRY_RAIL_RATIO) - (-0.34668)) < 1e-6
    assert abs(sword_spec.resolve_rail_pos(cs.DEFAULT_CARRY_RAIL_RATIO) - (-0.144)) < 1e-6
    with pytest.raises(ValueError, match="rail_ratio"):
        sword_spec.resolve_rail_pos(1.5)
    with pytest.raises(ValueError, match="disabled"):
        cs.WeaponSpec(enabled=False).resolve_rail_pos(0.0)

    # Policy layering precedence (SSOT -> policy_0 -> policy_1) + fail-closed unknown key check
    p1 = tmp_path / "p1.json"
    p2 = tmp_path / "p2.json"
    p1.write_text(
        json.dumps({"clavicle": {"mode": "source_2dof", "gain": 0.65}, "solver": {"jump_scale": 1.4, "default_fps_out": 30.0}}),
        encoding="utf-8",
    )
    p2.write_text(json.dumps({"solver": {"jump_scale": 1.8}}), encoding="utf-8")
    layered = cs.load_humanoid_policy_json([p1, p2])
    assert layered.clavicle.mode == "source_2dof"
    assert layered.clavicle.gain == 0.65
    assert layered.solver.default_fps_out == 30.0
    assert layered.solver.jump_scale == 1.8
    assert layered.denoise == cs.DEFAULT_HUMANOID_POLICY.denoise
    with pytest.raises(ValueError, match="unknown_section"):
        cs.DEFAULT_HUMANOID_POLICY.with_overrides({"unknown_section": {}})
    with pytest.raises(ValueError, match="unknown_solver_key"):
        cs.DEFAULT_HUMANOID_POLICY.with_overrides({"solver": {"unknown_solver_key": 1}})

    # Generic move-agnostic Retargeting Domain weapon strategy defaults (Issue #57, amended by #129/#130 to add world_axis)
    ws_pol = cs.DEFAULT_WEAPON_STRATEGY_POLICY
    assert cs.BUILTIN_WEAPON_STRATEGIES == ("wrist_diff", "planar_fit", "world_axis")
    assert ws_pol.arc_radius == 0.41
    assert ws_pol.min_sep == 0.28
    assert ws_pol.dir_smooth_planar_fit == 2.2
    assert ws_pol.dir_smooth_wrist_diff == 1.8
    assert ws_pol.default_s_r_rail_ratio("L") == -0.54
    assert ws_pol.default_s_r_rail_ratio("R") == 0.15
    for removed_attr in (
        "thrust_pitch_deg",
        "whip_gain",
        "dir_smooth_torso_whip",
        "l_reach_ratio_hand_faithful",
        "plane_z_blend_parametric_arc",
    ):
        assert not hasattr(ws_pol, removed_attr)
    assert cs.DEFAULT_HUMANOID_POLICY.solver.default_palm_weight(True) == 180.0
    assert cs.DEFAULT_HUMANOID_POLICY.solver.default_palm_weight(False) == 4.0
    assert cs.DEFAULT_HUMANOID_POLICY.solver.default_tw_free_deg(True) == 148.0
    assert cs.DEFAULT_HUMANOID_POLICY.solver.default_tw_free_deg(False) == 95.0

    # Policy fail-closed checks
    with pytest.raises(ValueError, match="clavicle"):
        cs.ClaviclePolicy(mode="invalid_mode")
    with pytest.raises(ValueError, match="yaw_align_mode"):
        cs.HumanoidSolverPolicy(yaw_align_mode="bad_mode")
    assert cs.DEFAULT_HUMANOID_POLICY.solver.yaw_align_mode == "auto"

    # Issue #130 recipe fail-closed checks: world_axis cannot combine with top-level anchor_mode, and FBX rejects world_axis
    rec_wa = cs.MotionActionRecipe.from_dict(
        {
            "action": "test_world_axis",
            "npz": "clip.npz",
            "arm_mode": "weapon-2hand",
            "weapon_strategy": "world_axis",
            "yaw_align_mode": "start_pose",
        }
    )
    assert rec_wa.yaw_align_mode == "start_pose"
    assert rec_wa.to_dict()["yaw_align_mode"] == "start_pose"
    with pytest.raises(ValueError, match="anchor_mode"):
        cs.MotionActionRecipe.from_dict(
            {
                "action": "bad_world_axis_anchor",
                "npz": "clip.npz",
                "arm_mode": "weapon-2hand",
                "weapon_strategy": "world_axis",
                "anchor_mode": "wrist_r",
            }
        )
    for bad_rail in ({"s_r_rail": -0.3}, {"s_l_rail_fixed": -0.6}):
        with pytest.raises(ValueError, match="s_r_rail|s_l_rail_fixed"):
            cs.MotionActionRecipe.from_dict(
                {
                    "action": "bad_world_axis_rail",
                    "npz": "clip.npz",
                    "arm_mode": "weapon-2hand",
                    "weapon_strategy": "world_axis",
                    **bad_rail,
                }
            )
    assert cs.VALID_WORLD_AXIS_ANCHOR_XY_MODES == ("start_midpoint", "mean_midpoint")
    assert cs.VALID_WORLD_AXIS_ANCHOR_Z_MODES == ("floor_contact", "mean_midpoint")
    assert cs.DEFAULT_WORLD_AXIS_VEC == (0.0, 0.0, 1.0)
    assert cs.DEFAULT_WORLD_AXIS_MIN_BODY_CLEARANCE_M == 0.22
    assert cs.AUTO_YAW_SPIN_SPAN_DEG == 120.0
    assert cs.AUTO_YAW_START_FRAMES == 3
    with pytest.raises(ValueError, match="retarget_fbx"):
        cs.FbxActionRecipe.from_dict(
            {
                "action": "bad_fbx_world_axis",
                "fbx": "clip.fbx",
                "arm_mode": "weapon-2hand",
                "weapon_strategy": "world_axis",
            }
        )
    with pytest.raises(ValueError, match="elev_limits_deg"):
        cs.ClaviclePolicy(elev_limits_deg=(20.0, -5.0))
    with pytest.raises(ValueError, match="tau_fast_s"):
        cs.DenoisePolicy(tau_still_s=0.02, tau_fast_s=0.05)
    with pytest.raises(ValueError, match="foot_contact_high"):
        cs.FootContactPolicy(foot_contact_low=0.7, foot_contact_high=0.3)


def test_retargeting_typed_action_recipes_preserve_context_dependent_none_and_plugin_abi() -> None:
    """MotionActionRecipe & FbxActionRecipe preserve context-dependent `None`, inherit policy layers, and preserve plugin ABI."""
    staff_spec = cs.RigProfile.from_json_file(
        REPO_ROOT / "configs" / "examples" / "rig_profiles" / "biped_byorig_staff.example.json"
    ).weapon_spec
    motion_rec = cs.MotionActionRecipe.from_dict(
        {
            "action": "staff_thrust",
            "npz": "clip.npz",
            "tag": "combat",
            "plugin_params": {"custom_gain": 1.25},
        }
    )
    # Context-dependent fields stay None rather than fabricating hidden values
    assert motion_rec.target_frames is None
    assert motion_rec.resolve_target_frames(source_frames=31, src_fps=30.0, fps_out=60.0) == 61
    assert motion_rec.jump_scale == 1.0
    assert motion_rec.s_r_rail is None
    assert abs(motion_rec.resolve_s_r_rail(staff_spec) - (-0.52002)) < 1e-6
    assert motion_rec.carry_rail_pos is None
    assert abs(motion_rec.resolve_carry_rail_pos(staff_spec) - (-0.34668)) < 1e-6
    assert motion_rec.r_grip_sign is None
    assert motion_rec.l_grip_sign is None
    assert motion_rec.palm_weight is None
    assert motion_rec.resolve_palm_weight(True) == 180.0
    assert motion_rec.resolve_palm_weight(False) == 4.0
    assert motion_rec.tw_free_deg is None
    assert motion_rec.resolve_tw_free_deg(True) == 148.0
    assert motion_rec.resolve_tw_free_deg(False) == 95.0
    assert motion_rec.resolve_arc_radius({}) == 0.41
    assert motion_rec.resolve_arc_radius({"arc_radius": 0.44}) == 0.44
    assert motion_rec.resolve_guard_z_m(1.21) == 1.21
    assert motion_rec.resolve_guard_z_m(1.21, {"guard_z_m": 1.35}) == 1.35
    assert motion_rec.resolve_guard_x_offset_m({"guard_x_offset_m": -0.05}) == -0.05
    assert motion_rec.resolve_arc_z(1.21, {"arc_z": 1.12}) == 1.12
    assert motion_rec.resolve_pelvis_share({"pelvis_share": 0.55}) == 0.55
    assert motion_rec.strategy_params == {}
    # P1-2: resolve_* helpers and validate_plan_defaults fail closed on invalid plan.defaults values
    for bad_defaults in (
        {"arc_radius": float("nan")},
        {"arc_radius": -0.5},
        {"guard_dist_m": 0.0},
        {"pelvis_share": 1.5},
        {"plane_z_blend": -0.1},
        {"guard_z_m": True},
        {"l_reach_ratio": False},
    ):
        with pytest.raises(ValueError):
            cs.validate_plan_defaults(bad_defaults, strategy_name="test:s")
    with pytest.raises(ValueError):
        cs.validate_plan_defaults(None, strategy_name="test:s")
    with pytest.raises(ValueError):
        motion_rec.resolve_arc_radius({"arc_radius": float("nan")})
    with pytest.raises(ValueError):
        motion_rec.resolve_guard_dist_m({"guard_dist_m": -5.0})
    with pytest.raises(ValueError):
        motion_rec.resolve_pelvis_share({"pelvis_share": 9.0})
    with pytest.raises(ValueError):
        motion_rec.resolve_guard_z_m(1.2, {"guard_z_m": True})
    assert motion_rec.s_l_rail_fixed is None
    assert motion_rec.smooth_sigma_explicit is None

    # Policy inheritance (SSOT -> base_policy -> ActionRecipe)
    custom_pol = cs.DEFAULT_HUMANOID_POLICY.with_overrides(
        {
            "clavicle": {"mode": "source_2dof", "gain": 0.7},
            "denoise": {"tau_still_s": 0.12},
            "solver": {"jump_scale": 1.5, "default_fps_out": 30.0, "palm_weight_with_obs": 120.0},
        }
    )
    motion_pol = cs.MotionActionRecipe.from_dict({"action": "a", "npz": "c.npz"}, base_policy=custom_pol)
    assert motion_pol.clavicle.mode == "source_2dof" and motion_pol.clavicle.gain == 0.7
    assert motion_pol.denoise.tau_still_s == 0.12
    assert motion_pol.jump_scale == 1.5
    assert motion_pol.resolve_palm_weight(True, policy=custom_pol) == 120.0
    assert motion_pol.to_dict()["denoise_tau_still_s"] == 0.12
    motion_override = cs.MotionActionRecipe.from_dict(
        {"action": "a", "npz": "c.npz", "jump_scale": 2.1, "clavicle_mode": "ik_elevate"},
        base_policy=custom_pol,
    )
    assert motion_override.jump_scale == 2.1
    assert motion_override.clavicle.mode == "ik_elevate"

    # Tier-2 --plugin dict ABI preserves metadata, plugin_params, and omits presence-gated keys
    motion_dict = motion_rec.to_dict()
    assert motion_dict["tag"] == "combat"
    assert motion_dict["plugin_params"] == {"custom_gain": 1.25}
    assert "smooth_sigma" not in motion_dict
    assert "clavicle_gain" not in motion_dict
    assert "s_l_rail_fixed" not in motion_dict
    assert "r_grip_sign" not in motion_dict
    assert "s_r_rail" not in motion_dict
    assert "carry_rail_pos" not in motion_dict

    # FBX recipe reconciled min_sep=0.28 + mode-aware posture_modifiers + context-dependent None preservation
    fbx_unarmed = cs.FbxActionRecipe.from_dict({"fbx": "idle.fbx"}, base_policy=custom_pol)
    assert fbx_unarmed.posture_modifiers == ()
    assert fbx_unarmed.fps_out == 30.0
    assert fbx_unarmed.clavicle.mode == "source_2dof"
    fbx = cs.FbxActionRecipe.from_dict({"fbx": "walk.fbx", "arm_mode": "weapon-2hand"})
    assert fbx.action == "walk"
    assert fbx.posture_modifiers == ("weapon_floor_clamp",)
    assert fbx.min_sep == 0.28
    assert fbx.r_preset == "Grip_Tight"
    assert fbx.l_preset == "Grip_ThumbSupport"
    assert fbx.s_r_rail is None
    assert abs(fbx.resolve_s_r_rail(staff_spec) - (-0.52002)) < 1e-6
    assert fbx.to_dict()["min_sep"] == 0.28

    # Deep immutability of nested dicts on frozen recipes + plain JSON-serializable to_dict() copies
    cik_nested = cs.MotionActionRecipe.from_dict(
        {
            "action": "staff_arc",
            "npz": "clip.npz",
            "strategy_params": {"arc_radius": 0.42, "pelvis_share": 0.5, "nested": {"x": 1}},
            "quality_gate": {"preset": "weapon_2hand", "max_wb_deg": 35.0},
            "plugin_params": {"nested": {"k": 1}},
        }
    )
    with pytest.raises(TypeError):
        cik_nested.metadata["plugin_params"]["nested"]["k"] = 999  # type: ignore[index]
    with pytest.raises(TypeError):
        cik_nested.quality_gate["max_wb_deg"] = 999.0  # type: ignore[index]
    with pytest.raises(TypeError):
        cik_nested.strategy_params["arc_radius"] = 9.0  # type: ignore[index]
    with pytest.raises(TypeError):
        cik_nested.strategy_params["nested"]["x"] = 9  # type: ignore[index]
    dumped = json.loads(json.dumps(cik_nested.to_dict()))
    assert dumped["plugin_params"] == {"nested": {"k": 1}}
    assert dumped["strategy_params"] == {"arc_radius": 0.42, "pelvis_share": 0.5, "nested": {"x": 1}}

    # Direct constructor fail-closed invariants (__post_init__)
    with pytest.raises(ValueError, match="npz"):
        cs.MotionActionRecipe(action="a", npz="")
    with pytest.raises(ValueError, match="arm_mode"):
        cs.MotionActionRecipe(action="a", npz="a.npz", arm_mode="INVALID")
    with pytest.raises(ValueError, match="fbx"):
        cs.FbxActionRecipe(action="a", fbx="")
    with pytest.raises(ValueError, match="min_sep"):
        cs.FbxActionRecipe(action="a", fbx="a.fbx", min_sep=0.9, max_sep=0.2)

    # Fail-closed checks: explicit None, legacy keys, removed strategy-private top-level keys, strategy_params, bounds
    for bad_cik in (
        {"action": "a", "npz": "a.npz", "arm_mode": None},
        {"action": "a", "npz": "a.npz", "r_preset": None},
        {"action": "a", "npz": "a.npz", "posture_modifiers": None},
        {"action": "a", "npz": "a.npz", "weapon_mode": "planar_fit"},
        {"action": "a", "npz": "a.npz", "min_sep": 0.6, "max_sep": 0.3},
        {"action": "a", "npz": "a.npz", "min_sep": 0.80},
        {"action": "a", "npz": "a.npz", "max_sep": 0.10},
        {"action": "a", "npz": "a.npz", "f_start": 50, "f_end": 10},
        {"action": "a", "npz": "a.npz", "t_start": 3.0, "t_end": 1.0},
        {"action": "a", "npz": "a.npz", "plane_z_blend": 1.5},
        {"action": "a", "npz": "a.npz", "thrust_pitch_deg": -1.5},
        {"action": "a", "npz": "a.npz", "whip_gain": 0.5},
        {"action": "a", "npz": "a.npz", "weapon_arc": {"arc_radius": 0.42}},
        {"action": "a", "npz": "a.npz", "guard_dist_m": 0.33},
        {"action": "a", "npz": "a.npz", "arc_radius": 0.41},
        {"action": "a", "npz": "a.npz", "strategy_params": None},
        {"action": "a", "npz": "a.npz", "strategy_params": ["bad"]},
        {"action": "a", "npz": "a.npz", "strategy_params": {"k": 1, " k ": 2}},
        {"action": "a", "npz": "a.npz", "arm_mode": "fk", "strategy_params": {"k": 1}},
        {"action": "a", "npz": "a.npz", "quality_gate": ""},
        {"action": "a", "npz": "a.npz", "quality_gate": 12345},
        {"action": "a", "npz": "a.npz", "timing_knots": "not_a_list"},
        {"action": "a", "npz": "a.npz", "clavicle_mode": "rig_auto", "clavicle_gain": 0.5},
        {"action": "a", "npz": "a.npz", "denoise_mode": "adaptive", "smooth_sigma": 1.2},
    ):
        with pytest.raises(ValueError):
            cs.MotionActionRecipe.from_dict(bad_cik)

    for bad_fbx in (
        {"fbx": "a.fbx", "action": None},
        {"fbx": "a.fbx", "arm_mode": None},
        {"fbx": "a.fbx", "finger_mode": None},
        {"fbx": "a.fbx", "posture_modifiers": None},
        {"fbx": "a.fbx", "min_sep": 0.6, "max_sep": 0.3},
        {"fbx": "a.fbx", "f_start": 20, "f_end": 5},
        {"fbx": "a.fbx", "t_start": 2.0, "t_end": 0.5},
        {"fbx": "a.fbx", "plane_z_blend": 2.0},
        {"fbx": "a.fbx", "weapon_arc": {"arc_radius": 0.41}},
        {"fbx": "a.fbx", "guard_x_offset_m": 0.05},
        {"fbx": "a.fbx", "strategy_params": None},
        {"fbx": "a.fbx", "arm_mode": "fk", "strategy_params": {"k": 1}},
        {"fbx": "a.fbx", "quality_gate": ""},
        {"fbx": "a.fbx", "staff_elev_deg": 5.0},
    ):
        with pytest.raises(ValueError):
            cs.FbxActionRecipe.from_dict(bad_fbx)


def test_validate_config_cli_validates_all_repo_configs_and_fails_closed(tmp_path: Path) -> None:
    """Blender-free `scripts/local/validate_config.py` validates bundled configs and downstream policy/contract packs."""
    cli = REPO_ROOT / "scripts" / "local" / "validate_config.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(cli),
            "--rig-profile",
            str(REPO_ROOT / "configs" / "rig_profiles" / "biped_byorig.json"),
            "--rig-profile",
            str(REPO_ROOT / "configs" / "examples" / "rig_profiles" / "biped_byorig_staff.example.json"),
            "--source-profile",
            str(REPO_ROOT / "configs" / "source_profiles" / "mixamo_humanoid.json"),
            "--policy",
            str(REPO_ROOT / "configs" / "retarget_policies" / "humanoid_base.json"),
            "--contract-pack",
            str(REPO_ROOT / "configs" / "examples" / "action_presets" / "combat_quality_gates.example.json"),
            "--plugin",
            str(REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"),
            "--recipe",
            str(REPO_ROOT / "configs" / "examples" / "thrust_leap_slam.json"),
            "--recipe",
            str(REPO_ROOT / "configs" / "examples" / "thrust_leap_slam_gem_soma.json"),
            "--solver",
            "motion",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["ok"] is True
    assert len(summary["rig_profiles"]) == 2
    assert len(summary["recipes"]) == 2
    assert "linear_thrust" in summary["registered_quality_gates"]

    # Validate bundled FBX example recipes via CLI (polearm_combat_plugin provides polearm:torso_whip)
    proc_fbx = subprocess.run(
        [
            sys.executable,
            str(cli),
            "--policy",
            str(REPO_ROOT / "configs" / "retarget_policies" / "humanoid_base.json"),
            "--plugin",
            str(REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"),
            "--recipe",
            str(REPO_ROOT / "configs" / "examples" / "fbx_locomotion_combat.example.json"),
            "--recipe",
            str(REPO_ROOT / "configs" / "examples" / "fbx_locomotion_showcase.json"),
            "--solver",
            "fbx",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CONFIG_VALIDATION_OK" in proc_fbx.stdout

    # Issue #57: validate_config.py fails closed on unknown strategy_params key for plugin & core strategies
    bad_sp_rec = tmp_path / "bad_strategy_params.json"
    bad_sp_rec.write_text(
        json.dumps(
            {
                "action": "bad_thrust",
                "npz": "clip.npz",
                "weapon_strategy": "polearm:linear_thrust",
                "strategy_params": {"unknown_typo_param": 1.0},
            }
        ),
        encoding="utf-8",
    )
    proc_bad_sp = subprocess.run(
        [
            sys.executable,
            str(cli),
            "--plugin",
            str(REPO_ROOT / "scripts" / "examples" / "polearm_combat_plugin.py"),
            "--recipe",
            str(bad_sp_rec),
            "--solver",
            "motion",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_bad_sp.returncode == 1
    assert "unknown_typo_param" in proc_bad_sp.stderr

    # Fail-closed on invalid policy override
    bad_pol = tmp_path / "bad_policy.json"
    bad_pol.write_text(json.dumps({"solver": {"bogus_key": 1}}), encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, str(cli), "--policy", str(bad_pol)],
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode == 1
    assert "CONFIG_VALIDATION_FAILED" in proc_bad.stderr

    # P1-3: fail closed on unknown denoise.mode in --policy (even without --recipe) and empty path flags
    bad_denoise = tmp_path / "bad_denoise_policy.json"
    bad_denoise.write_text(json.dumps({"denoise": {"mode": "nonexistent_filter_typo"}}), encoding="utf-8")
    proc_bad_denoise = subprocess.run(
        [sys.executable, str(cli), "--policy", str(bad_denoise)],
        capture_output=True,
        text=True,
    )
    assert proc_bad_denoise.returncode == 1
    assert "nonexistent_filter_typo" in proc_bad_denoise.stderr

    for blank_flag in ("--policy", "--contract-pack", "--plugin"):
        proc_blank = subprocess.run(
            [sys.executable, str(cli), blank_flag, ""],
            capture_output=True,
            text=True,
        )
        assert proc_blank.returncode == 1
        assert "CONFIG_VALIDATION_FAILED" in proc_blank.stderr

    # P2-1: minimal single-contract JSON {"name": "..."} parses cleanly as a single contract
    minimal_qg = tmp_path / "minimal_contract.json"
    minimal_qg.write_text(json.dumps({"name": "default_only"}), encoding="utf-8")
    parsed_min = cs.load_quality_gate_contracts_json(minimal_qg)
    assert set(parsed_min.keys()) == {"default_only"}
    assert parsed_min["default_only"].name == "default_only"

    # P2-3: custom --plugin denoise strategy preserves policy-overridden smooth_sigma
    plug_pol = cs.DEFAULT_HUMANOID_POLICY.with_overrides(
        {"denoise": {"mode": "mygame:custom_denoise", "smooth_sigma": 2.5}}
    )
    cik_plug = cs.MotionActionRecipe.from_dict({"action": "a", "npz": "c.npz"}, base_policy=plug_pol)
    assert cik_plug.to_dict()["smooth_sigma"] == 2.5


def _is_static_widget_metadata_input_types(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True iff `INPUT_TYPES` body is purely an optional docstring + single static dict-literal return."""
    body = list(fn_node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance(body[0].value, ast.Dict):
        return False

    def _is_static_literal(expr: ast.AST | None) -> bool:
        if expr is None:
            return False
        if isinstance(expr, ast.Constant):
            return True
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
            return (
                isinstance(expr.operand, ast.Constant)
                and isinstance(expr.operand.value, (int, float))
                and not isinstance(expr.operand.value, bool)
            )
        if isinstance(expr, ast.Dict):
            return all(_is_static_literal(k) and _is_static_literal(v) for k, v in zip(expr.keys, expr.values))
        if isinstance(expr, (ast.List, ast.Tuple)):
            return all(_is_static_literal(elt) for elt in expr.elts)
        return False

    return _is_static_literal(body[0].value)


def _scan_module_for_bare_magic_numbers(source: str, rel: str) -> list[tuple[int, str, float | int]]:
    """Scan Python source AST for bare inline numeric literals outside documented constants and static INPUT_TYPES."""
    # Explicit signed trivial set: {0,1,2,3,4,-1,0.0,0.5,1.0,2.0,-1.0} plus tensor-axis `-2` and Gaussian `-0.5`.
    trivial_signed = {0, 1, 2, 3, 4, -1, -2, 0.0, 0.5, -0.5, 1.0, -1.0, 2.0}
    tree = ast.parse(source, filename=rel)
    seen: set[tuple[int, int]] = set()
    offenders: list[tuple[int, str, float | int]] = []

    def _scan_expr(expr: ast.AST, scope_name: str) -> None:
        negated_const_ids: set[int] = set()
        for sub in ast.walk(expr):
            if (
                isinstance(sub, ast.UnaryOp)
                and isinstance(sub.op, ast.USub)
                and isinstance(sub.operand, ast.Constant)
                and isinstance(sub.operand.value, (int, float))
                and not isinstance(sub.operand.value, bool)
            ):
                negated_const_ids.add(id(sub.operand))
                val = -sub.operand.value
                pos = (sub.lineno, sub.col_offset)
                if val not in trivial_signed and pos not in seen:
                    seen.add(pos)
                    offenders.append((sub.lineno, scope_name, val))
        for sub in ast.walk(expr):
            if id(sub) in negated_const_ids:
                continue
            if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
                pos = (sub.lineno, sub.col_offset)
                if sub.value not in trivial_signed and pos not in seen:
                    seen.add(pos)
                    offenders.append((sub.lineno, scope_name, sub.value))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Strictly exempt only structurally pure static dict-literal ComfyUI INPUT_TYPES metadata (Issue #49 AC #6)
            if rel == "comfyui_nodes/nodes.py" and node.name == "INPUT_TYPES":
                if _is_static_widget_metadata_input_types(node):
                    continue
            _scan_expr(node, node.name)
        elif isinstance(node, ast.Lambda):
            _scan_expr(node, "<lambda>")
        elif isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    tgt_name = stmt.target.id if isinstance(stmt.target, ast.Name) else ""
                    if not tgt_name.isupper():
                        _scan_expr(stmt.value, f"{node.name}.{tgt_name}")
                elif isinstance(stmt, ast.Assign):
                    if all(isinstance(t, ast.Name) and t.id.isupper() for t in stmt.targets):
                        continue
                    _scan_expr(stmt.value, node.name)
    return offenders


def test_all_production_modules_have_zero_bare_magic_numbers() -> None:
    """AST guard (Issue #49 AC #6): auto-discover all production scripts/ & comfyui_nodes/ modules and enforce zero bare literals."""
    # Negative self-tests (PR #65 P1-2): executable logic or calls inside INPUT_TYPES must NOT be exempted
    bypass_stmt = 'class N:\n    @classmethod\n    def INPUT_TYPES(cls):\n        timeout = 999\n        return {"required": {"x": ("INT", {"default": 15})}}\n'
    bypass_call = 'class N:\n    @classmethod\n    def INPUT_TYPES(cls):\n        return {"required": {"x": ("INT", {"default": compute(42)})}}\n'
    pure_static = 'class N:\n    @classmethod\n    def INPUT_TYPES(cls):\n        return {"required": {"x": ("INT", {"default": 15, "min": -10, "max": 35})}}\n'
    assert _scan_module_for_bare_magic_numbers(bypass_stmt, "comfyui_nodes/nodes.py")
    assert _scan_module_for_bare_magic_numbers(bypass_call, "comfyui_nodes/nodes.py")
    assert _scan_module_for_bare_magic_numbers(pure_static, "comfyui_nodes/nodes.py") == []

    checked_paths = sorted(
        p
        for root_dir in ("scripts", "comfyui_nodes")
        for p in (REPO_ROOT / root_dir).rglob("*.py")
        if "__pycache__" not in p.parts
    )
    checked_rels = {p.relative_to(REPO_ROOT).as_posix() for p in checked_paths}
    for required_root in ("scripts/local/", "scripts/colab/", "scripts/ci/", "scripts/examples/", "comfyui_nodes/"):
        assert any(r.startswith(required_root) for r in checked_rels), (
            f"Expected production AST scan to cover {required_root}, got {sorted(checked_rels)}"
        )

    for src_path in checked_paths:
        rel = src_path.relative_to(REPO_ROOT).as_posix()
        offenders = _scan_module_for_bare_magic_numbers(src_path.read_text(encoding="utf-8"), rel)
        assert offenders == [], f"Bare inline numeric literals found in {rel}: {offenders}"


def test_core_modules_and_generic_policies_contain_zero_combat_move_identifiers() -> None:
    """Issue #57 CI boundary guard: core scripts/local/ and configs/retarget_policies/ stay free of concrete combat moves."""
    import re

    # Issue #57 CI boundary guard (amended by #129/#130 to add generic geometric primitive `world_axis`)
    assert cs.BUILTIN_WEAPON_STRATEGIES == ("wrist_diff", "planar_fit", "world_axis")
    assert cs.BUILTIN_POSTURE_MODIFIERS == ("head_forward_gaze", "weapon_floor_clamp")
    assert set(cs.CORE_QUALITY_GATE_CONTRACTS.keys()) == {"unarmed", "weapon_carry", "weapon_2hand"}

    removed_recipe_keys = {
        "thrust_pitch_deg",
        "whip_gain",
        "whip_max_deg",
        "weapon_chest_angle_deg",
        "weapon_elev_deg",
        "weapon_arc",
        "sep_scale",
        "guard_dist_m",
        "guard_x_offset_m",
        "guard_z_m",
        "arc_radius",
        "arc_z",
    }
    assert removed_recipe_keys.isdisjoint(cs.MOTION_RECIPE_KEYS)
    assert removed_recipe_keys.isdisjoint(cs.FBX_RECIPE_KEYS)
    assert "strategy_params" in cs.MOTION_RECIPE_KEYS
    assert "strategy_params" in cs.FBX_RECIPE_KEYS

    # P1-4 + Issue #61: substring/case-insensitive scan catches combat moves, removed keys, and retired staff defaults
    forbidden_pattern = re.compile(
        r"(?:"
        r"linear_thrust|linearthrust|torso_whip|torsowhip|body_radial_sweep|bodyradialsweep|"
        r"diagonal_guard|diagonalguard|sagittal_cleave|sagittalcleave|parametric_arc|parametricarc|"
        r"hand_faithful|handfaithful|overhead_torso_align|overheadtorsoalign|"
        r"horizontal_sweep|horizontalsweep|vertical_cleave|verticalcleave|guard_stance|guardstance|"
        r"polearm|thrust_pitch_deg|whip_gain|whip_max_deg|weapon_chest_angle_deg|"
        r"weapon_elev_deg|weapon_arc|sep_scale|"
        r"weapon_staff|weaponwoodmat|solve_arm_on_staff_closed_loop|staff_ax_loc|"
        r"staff_up_ref_z_thresh|staff_dir_w|r_staff_w|c_staff|default_test_rig_profile"
        r")",
        re.IGNORECASE,
    )

    offenders: list[tuple[str, int, str]] = []
    scan_paths = (
        sorted(p for p in (REPO_ROOT / "scripts" / "local").rglob("*.py") if "__pycache__" not in p.parts)
        + sorted((REPO_ROOT / "configs" / "retarget_policies").rglob("*.json"))
        + sorted((REPO_ROOT / "configs" / "rig_profiles").rglob("*.json"))
    )
    assert scan_paths, "Expected core modules, policy JSONs, and generic rig profiles to scan"
    for p in scan_paths:
        rel = p.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            m = forbidden_pattern.search(line)
            if m:
                offenders.append((rel, lineno, m.group(0)))
    assert offenders == [], f"Concrete combat-move / polearm / staff identifiers leaked into core: {offenders}"

    # Reference polearm preset JSON carries all 7 extracted combat strategies
    presets_path = REPO_ROOT / "configs" / "examples" / "action_presets" / "polearm_weapon_strategies.example.json"
    presets = json.loads(presets_path.read_text(encoding="utf-8"))
    assert set(presets.keys()) == {
        "polearm:hand_faithful",
        "polearm:linear_thrust",
        "polearm:torso_whip",
        "polearm:body_radial_sweep",
        "polearm:diagonal_guard",
        "polearm:sagittal_cleave",
        "polearm:parametric_arc",
    }


def _scan_ast_for_example_references(source: str, rel: str) -> list[tuple[str, int, str]]:
    """Scan Python AST for executable core -> example/showcase imports or path references (Issue #61)."""
    import re

    forbidden_import_re = re.compile(
        r"(?:^|\.)(?:scripts\.examples|configs\.examples|showcase)(?:\.|$)",
        re.IGNORECASE,
    )
    forbidden_str_re = re.compile(
        r"(?:configs/examples|scripts/examples|configs\.examples|scripts\.examples|showcase/|(?:^|\.)showcase\.)",
        re.IGNORECASE,
    )
    argparse_targets = {
        "ArgumentParser",
        "add_argument",
        "add_argument_group",
        "add_subparsers",
        "add_parser",
    }
    path_join_targets = {"join", "Path", "PurePath", "PurePosixPath", "PureWindowsPath"}

    def _call_target_name(call: ast.Call) -> str | None:
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return None

    def _is_pure_prose_expr(expr: ast.AST) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, (ast.Call, ast.Subscript)):
                return False
            if isinstance(sub, ast.BinOp) and not isinstance(sub.op, ast.Add):
                return False
        return True

    tree = ast.parse(source, filename=rel)

    # Collect simple constant string bindings (e.g. `sub = "examples"`) to catch split f-strings / joins
    str_vars: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                str_vars[node.targets[0].id] = node.value.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                str_vars[node.target.id] = node.value.value

    def _resolve_str(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.Name) and expr.id in str_vars:
            return str_vars[expr.id]
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            left = _resolve_str(expr.left)
            right = _resolve_str(expr.right)
            if left is not None and right is not None:
                return left + right
            if left is not None or right is not None:
                return (left or "\x00") + (right or "\x00")
            return None
        if isinstance(expr, ast.JoinedStr):
            parts: list[str] = []
            for v in expr.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    parts.append(v.value)
                elif isinstance(v, ast.FormattedValue):
                    resolved = _resolve_str(v.value)
                    parts.append(resolved if resolved is not None else "\x00")
                else:
                    parts.append("\x00")
            return "".join(parts)
        return None

    def _extract_segments(raw_parts: list[str]) -> list[str]:
        segs: list[str] = []
        for raw in raw_parts:
            for seg in raw.replace("\\", "/").split("/"):
                cleaned = seg.strip().lower()
                if cleaned:
                    segs.append(cleaned)
        return segs

    def _check_path_segments(raw_parts: list[str]) -> str | None:
        segs = _extract_segments(raw_parts)
        for seg in segs:
            if seg in {"examples", "showcase"}:
                return "/".join(segs)
        return None

    # Strictly exempt only docstrings and pure-prose argparse help/description/epilog expressions
    ignored_node_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ignored_node_ids.add(id(first.value))
        if isinstance(node, ast.Call) and _call_target_name(node) in argparse_targets:
            for kw in node.keywords:
                if kw.arg in {"help", "description", "epilog"} and _is_pure_prose_expr(kw.value):
                    for sub in ast.walk(kw.value):
                        ignored_node_ids.add(id(sub))

    # Track parent Div nodes so each `a / b / c` chain is flattened once at its root
    div_child_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Div):
                div_child_ids.add(id(node.left))
            if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, ast.Div):
                div_child_ids.add(id(node.right))

    def _flatten_div_parts(expr: ast.AST) -> list[str]:
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
            return _flatten_div_parts(expr.left) + _flatten_div_parts(expr.right)
        resolved = _resolve_str(expr)
        return [resolved] if resolved is not None else []

    offenders: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int, str]] = set()

    def _record(lineno: int, detail: str) -> None:
        item = (rel, lineno, detail)
        if item not in seen:
            seen.add(item)
            offenders.append(item)

    for node in ast.walk(tree):
        if id(node) in ignored_node_ids:
            continue

        # 1. Direct Python imports (`import scripts.examples...`, `from scripts.examples import ...`, `from scripts import examples`)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if forbidden_import_re.search(alias.name):
                    _record(node.lineno, f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if forbidden_import_re.search(mod):
                _record(node.lineno, f"from {mod} import ...")
            for alias in node.names:
                qualified = f"{mod}.{alias.name}" if mod else alias.name
                if forbidden_import_re.search(qualified):
                    _record(node.lineno, f"from {mod} import {alias.name}")

        # 2. Normalized string literals, folded `+` concatenations, and f-strings (catches `/` & `\` & dotted dynamic imports)
        if isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr)):
            if isinstance(node, ast.BinOp) and not isinstance(node.op, ast.Add):
                pass
            else:
                folded = _resolve_str(node)
                if folded is not None:
                    normalized = folded.replace("\\", "/")
                    if forbidden_str_re.search(normalized):
                        _record(node.lineno, normalized)

        # 3. Flattened Path `/` chains (catches case-variant, multi-segment, and `Path / "showcase"`)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and id(node) not in div_child_ids:
            bad = _check_path_segments(_flatten_div_parts(node))
            if bad is not None:
                _record(node.lineno, f"path-div:{bad}")

        # 4. Multi-arg path constructors (`os.path.join`, `Path`, `PurePath`, `PurePosixPath`, `PureWindowsPath`)
        if isinstance(node, ast.Call) and _call_target_name(node) in path_join_targets:
            arg_parts: list[str] = []
            for arg in node.args:
                resolved = _resolve_str(arg)
                if resolved is not None:
                    arg_parts.append(resolved)
            bad = _check_path_segments(arg_parts)
            if bad is not None:
                _record(node.lineno, f"path-join:{bad}")

    return offenders


def test_core_executable_code_contains_zero_example_or_showcase_references() -> None:
    """Issue #61 AST guard: executable code in scripts/local/ never imports or references examples/ or showcase/."""
    # Negative self-tests: every known bypass and over-exemption probe must be caught
    synthetic_bypasses = {
        "import_from_examples": "from scripts.examples import custom_plugin\n",
        "import_examples": "import scripts.examples.custom_plugin\n",
        "from_scripts_import_examples": "from scripts import examples\n",
        "dynamic_import_module": 'import importlib\nimportlib.import_module("scripts.examples.custom_plugin")\n',
        "os_path_join_examples": 'import os\np = os.path.join("configs", "examples", "rig_profiles", "test.json")\n',
        "path_multi_arg_examples": 'from pathlib import Path\np = Path("configs", "examples", "rig_profiles")\n',
        "path_div_showcase": 'from pathlib import Path\np = Path(REPO_ROOT) / "showcase" / "data"\n',
        "windows_backslash_literal": 'p = "configs\\\\examples\\\\rig_profiles\\\\foo.json"\n',
        "case_variant_div": 'p = REPO_ROOT / "configs" / "EXAMPLES"\n',
        "multi_segment_div": 'p = REPO_ROOT / "configs" / "examples/rig_profiles"\n',
        "string_concat_split": 'p = "configs/" + "examples/foo.json"\n',
        "fstring_var_split": 'sub = "examples"\np = f"configs/{sub}/foo.json"\n',
        "non_argparse_help_kw": 'load_profile(help="configs/examples/rig_profiles/foo.json")\n',
        "argparse_nested_exec_call": 'ap.add_argument("--x", help=open("configs/examples/x.json").read())\n',
    }
    for name, snippet in synthetic_bypasses.items():
        hits = _scan_ast_for_example_references(snippet, f"<synthetic:{name}>")
        assert hits, f"AST core-to-example guard failed to catch synthetic bypass {name!r}"

    # Positive control: module docstrings and pure-prose argparse help remain allowed
    allowed_prose = (
        '"""Example CLI usage: --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json"""\n'
        "import argparse\n"
        "ap = argparse.ArgumentParser(description='e.g. configs/examples/rig_profiles/foo.json')\n"
        "ap.add_argument('--p', help='Example: configs/examples/rig_profiles/foo.json')\n"
    )
    assert _scan_ast_for_example_references(allowed_prose, "<synthetic:allowed_prose>") == []

    # Real scan across every core Python module under scripts/local/ and comfyui_nodes/ (Issue #61 + #49 Slice 4 P1-3)
    exec_example_offenders: list[tuple[str, int, str]] = []
    py_paths = sorted(
        p
        for root_dir in (REPO_ROOT / "scripts" / "local", REPO_ROOT / "comfyui_nodes")
        for p in root_dir.rglob("*.py")
        if "__pycache__" not in p.parts
    )
    core_rels = {p.relative_to(REPO_ROOT).as_posix() for p in py_paths}
    for required_root in ("scripts/local/", "comfyui_nodes/"):
        assert any(r.startswith(required_root) for r in core_rels), (
            f"Expected core boundary AST scan to cover {required_root}, got {sorted(core_rels)}"
        )
    for py_path in py_paths:
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        exec_example_offenders.extend(
            _scan_ast_for_example_references(py_path.read_text(encoding="utf-8"), rel)
        )
    assert exec_example_offenders == [], (
        f"Executable core code under scripts/local/ or comfyui_nodes/ references example/showcase paths or imports: {exec_example_offenders}"
    )
