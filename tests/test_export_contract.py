from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
if str(SCRIPTS_LOCAL) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_LOCAL))
IK_CORE_PATH = SCRIPTS_LOCAL / "ik_core.py"
RETARGET_PATH = SCRIPTS_LOCAL / "retarget_motion.py"

import contract_schemas as cs  # noqa: E402


class _FakeArmature:
    def __init__(self, name: str = "Hero_Rig", *, has_anim_data: bool = True, nla_tracks=None) -> None:
        self.name = name
        self.type = "ARMATURE"
        self.hide_viewport = True
        self.hide_render = True
        self.selected = False
        if has_anim_data:
            self.animation_data = types.SimpleNamespace(
                use_nla=False,
                action="stale_active_action",
                nla_tracks=list(nla_tracks) if nla_tracks is not None else ["track_1"],
            )
        else:
            self.animation_data = None
        self.pose = types.SimpleNamespace(bones=[])

    def select_set(self, val: bool) -> None:
        self.selected = val


class _FakeMesh:
    def __init__(self, name: str) -> None:
        self.name = name
        self.type = "MESH"
        self.hide_viewport = True
        self.hide_render = True
        self.selected = False

    def select_set(self, val: bool) -> None:
        self.selected = val


def _make_fake_bpy(objects: list, export_calls: list[dict], update_calls: list[int], saved_blends: list[str] | None = None):
    fake_bpy = types.ModuleType("bpy")

    def _deselect_all(action: str = "DESELECT"):
        for o in objects:
            o.select_set(False)

    def _export_gltf(**kwargs):
        # Mirror Blender 5.2's real GLB exporter: auto-append `.glb` when missing.
        fp = str(kwargs["filepath"])
        if kwargs.get("export_format") == "GLB" and not fp.lower().endswith(".glb"):
            fp = f"{fp}.glb"
        Path(fp).parent.mkdir(parents=True, exist_ok=True)
        Path(fp).write_bytes(b"glTF\x02\x00\x00\x00")
        selected = [o.name for o in objects if o.selected]
        export_calls.append({"selected": selected, "written_path": fp, "kwargs": kwargs})

    def _view_update():
        update_calls.append(1)

    view_layer = types.SimpleNamespace(
        objects=types.SimpleNamespace(active=None),
        update=_view_update,
    )
    fake_bpy.app = types.SimpleNamespace(version=(5, 2, 1), version_string="5.2.1 LTS")
    fake_bpy.ops = types.SimpleNamespace(
        object=types.SimpleNamespace(select_all=_deselect_all),
        export_scene=types.SimpleNamespace(gltf=_export_gltf),
        wm=types.SimpleNamespace(
            open_mainfile=lambda filepath="": None,
            save_as_mainfile=lambda filepath="": saved_blends.append(filepath) if saved_blends is not None else None,
        ),
    )
    fake_bpy.data = types.SimpleNamespace(
        objects=objects,
        actions={"staff_light_thrust": types.SimpleNamespace(name="staff_light_thrust")},
    )
    fake_bpy.context = types.SimpleNamespace(
        view_layer=view_layer,
        scene=types.SimpleNamespace(render=types.SimpleNamespace(fps=60, fps_base=1.0)),
    )
    return fake_bpy


def _make_fake_mathutils():
    class _DummyMath:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def transposed(self):
            return self

    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = _DummyMath
    fake_mathutils.Matrix = _DummyMath
    fake_mathutils.Euler = _DummyMath
    fake_mathutils.Quaternion = _DummyMath
    return fake_mathutils


def _load_ik_core_with_mock_bpy(objects: list, export_calls: list[dict], update_calls: list[int] | None = None):
    updates = update_calls if update_calls is not None else []
    fake_bpy = _make_fake_bpy(objects, export_calls, updates)
    fake_mathutils = _make_fake_mathutils()

    spec = importlib.util.spec_from_file_location("ik_core_test_mod", IK_CORE_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils}):
        spec.loader.exec_module(mod)
    return mod, fake_bpy


def test_export_anims_only_glb_selects_only_armature_and_clears_active_action(tmp_path: Path) -> None:
    arm = _FakeArmature("Hero_Rig")
    body = _FakeMesh("Hero_Body")
    staff = _FakeMesh("Weapon_Staff")
    calls: list[dict] = []
    updates: list[int] = []
    ik_core, fake_bpy = _load_ik_core_with_mock_bpy([arm, body, staff], calls, updates)

    target = tmp_path / "nested" / "anim_hero_combat"  # extensionless -> normalized to .glb
    out = ik_core.export_anims_only_glb(arm, str(target))

    expected = (tmp_path / "nested" / "anim_hero_combat.glb").resolve()
    assert Path(out) == expected
    assert expected.is_file()
    assert arm.hide_viewport is False
    assert arm.hide_render is False
    assert arm.animation_data.action is None
    assert arm.animation_data.use_nla is True
    assert fake_bpy.context.view_layer.objects.active is arm
    assert len(updates) >= 1
    assert len(calls) == 1
    assert calls[0]["selected"] == ["Hero_Rig"]
    kw = calls[0]["kwargs"]
    assert kw["export_def_bones"] is True
    assert kw["export_animations"] is True
    assert kw["export_animation_mode"] == "NLA_TRACKS"
    assert kw["export_frame_step"] == 1
    assert kw["export_optimize_animation_size"] is False


def test_export_anims_only_glb_rejects_bad_paths_and_missing_animation_data(tmp_path: Path) -> None:
    arm = _FakeArmature("Hero_Rig")
    calls: list[dict] = []
    ik_core, _ = _load_ik_core_with_mock_bpy([arm], calls)

    # Empty, whitespace, trailing slash/backslash, and existing directory must fail closed
    for bad in ("", "   ", str(tmp_path) + "/", str(tmp_path) + "\\", str(tmp_path)):
        with pytest.raises(ValueError):
            ik_core.export_anims_only_glb(arm, bad)

    # Missing animation_data or empty NLA tracks must fail fast
    arm_no_anim = _FakeArmature("Empty_Rig", has_anim_data=False)
    with pytest.raises(ValueError, match="no animation_data"):
        ik_core.export_anims_only_glb(arm_no_anim, str(tmp_path / "out.glb"))

    arm_no_nla = _FakeArmature("NoNLA_Rig", has_anim_data=True, nla_tracks=[])
    with pytest.raises(ValueError, match="no animation_data"):
        ik_core.export_anims_only_glb(arm_no_nla, str(tmp_path / "out.glb"))
    assert calls == []


def test_export_decoupled_gltf_files_defaults_overrides_and_security(tmp_path: Path) -> None:
    arm = _FakeArmature("Hero_Rig")
    body = _FakeMesh("Hero_Body")
    staff = _FakeMesh("Weapon_Staff")
    calls: list[dict] = []
    ik_core, _ = _load_ik_core_with_mock_bpy([arm, body, staff], calls)

    # 1. Default filenames return absolute paths
    m_default, a_default = ik_core.export_decoupled_gltf_files(
        arm,
        str(tmp_path / "default"),
        profile=cs.RigProfile(character_mesh_prefix="Hero_", weapon_mesh_name="Weapon_Staff"),
    )
    assert Path(m_default).is_absolute() and Path(a_default).is_absolute()
    assert Path(m_default).name == "character_model.glb"
    assert Path(a_default).name == "character_anims.glb"
    assert calls[0]["selected"] == ["Hero_Rig", "Hero_Body"]
    assert calls[0]["kwargs"]["export_animations"] is False
    assert calls[1]["selected"] == ["Hero_Rig"]
    assert calls[1]["kwargs"]["export_animations"] is True

    # 2. Optional profile export_names override normalizes missing .glb suffix
    calls.clear()
    m_custom, a_custom = ik_core.export_decoupled_gltf_files(
        arm,
        str(tmp_path / "custom"),
        profile=cs.RigProfile(
            character_mesh_prefix="Hero_",
            weapon_mesh_name="Weapon_Staff",
            export_names={"model": "chr_hero_base", "anims": "anim_hero_combat.glb"},
        ),
    )
    assert Path(m_custom).name == "chr_hero_base.glb"
    assert Path(a_custom).name == "anim_hero_combat.glb"
    assert Path(m_custom).is_file() and Path(a_custom).is_file()

    # 3. Path traversal, absolute paths, and malformed types must be rejected fail-closed at schema boundary
    for bad_export_names in (
        ["not", "a", "dict"],
        {"model": "../escape.glb"},
        {"anims": "/tmp/evil.glb"},
        {"anims": r"C:\temp\evil.glb"},
        {"anims": "C:evil.glb"},
        {"anims": "sub/dir.glb"},
        {"anims": r"sub\dir.glb"},
        {"model": ".."},
        {"model": 123},
    ):
        with pytest.raises(ValueError):
            cs.RigProfile.from_dict({"export_names": bad_export_names})

    # 4. Raw dict is rejected (typed RigProfile required)
    with pytest.raises(TypeError, match="RigProfile"):
        ik_core.export_decoupled_gltf_files(
            arm,
            str(tmp_path / "raw_dict"),
            profile={"character_mesh_prefix": "Hero_"},
        )


def test_retarget_cli_anims_out_dispatch_and_mutual_exclusivity(tmp_path: Path, capsys) -> None:
    arm = _FakeArmature("Hero_Rig")
    body = _FakeMesh("Hero_Body")
    calls: list[dict] = []
    updates: list[int] = []
    saved_blends: list[str] = []
    fake_bpy = _make_fake_bpy([arm, body], calls, updates, saved_blends)
    class _FakeActions:
        def __iter__(self):
            return iter([types.SimpleNamespace(name="staff_light_thrust")])

        def __getitem__(self, k):
            return types.SimpleNamespace(name=k)

    fake_bpy.data.actions = _FakeActions()
    fake_mathutils = _make_fake_mathutils()

    fake_ik = types.ModuleType("ik_core")
    fake_ik.EPS_NORM = 1e-8
    fake_ik.configure_scene_fps = lambda sc, fps: (setattr(sc.render, "fps", max(1, int(round(fps)))) or setattr(sc.render, "fps_base", 1.0) or float(fps))
    fake_ik.load_rig_profile = lambda p: cs.RigProfile(character_mesh_prefix="Hero_")
    fake_ik.resolve_armature = lambda p: arm
    grip_measured: list[str] = []
    fake_ik.measure_curled_grip_data = lambda a, s, **kw: (grip_measured.append(s) or {})
    fake_ik.measure_rest_sole_offsets = lambda a, f, **kw: {}
    fake_ik.compute_rest_alignment = lambda a, **kw: None
    fake_ik.push_all_actions_to_nla = lambda a, acts: None
    anims_exported: list[str] = []
    decoupled_exported: list[str] = []
    fake_ik.export_anims_only_glb = lambda a, p: (anims_exported.append(p) or str(Path(p).resolve()))
    fake_ik.export_decoupled_gltf_files = lambda a, d, profile=None: decoupled_exported.append(d)

    fake_vm = types.ModuleType("validate_motion")
    fake_vm.QA_ACTIVE_RENDER_MODES = ("all", "4view", "sourcecam")
    fake_vm.evaluate_action = lambda a, name, **kw: {"action": name, "key_frames": []}

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps([{"action": "staff_light_thrust", "npz": "dummy.npz"}]), encoding="utf-8")
    prof_arg = str(tmp_path / "hero_prof.json")

    spec = importlib.util.spec_from_file_location("retarget_cli_test_mod", RETARGET_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules,
        {"bpy": fake_bpy, "mathutils": fake_mathutils, "ik_core": fake_ik, "validate_motion": fake_vm},
    ):
        spec.loader.exec_module(mod)
        mod.retarget_decoupled_action = lambda *a, **kw: None

        # 0. Omitting --rig-profile fails closed with argparse exit code 2
        with mock.patch.object(
            sys,
            "argv",
            ["blender", "--", "--config", str(cfg_path), "--blend-in", str(tmp_path / "rig.blend")],
        ), pytest.raises(SystemExit) as exc:
            mod.main()
        assert exc.value.code == 2

        # 1. --anims-out alone exports ONLY animations, skips .blend save, skips grip measurement for unarmed profile
        out_glb = tmp_path / "anim_hero_combat.glb"
        argv = [
            "blender", "--",
            "--config", str(cfg_path),
            "--blend-in", str(tmp_path / "rig.blend"),
            "--rig-profile", prof_arg,
            "--eval-dir", str(tmp_path / "eval"),
            "--anims-out", str(out_glb),
        ]
        with mock.patch.object(sys, "argv", argv):
            mod.main()
        captured = capsys.readouterr().out
        assert f"EXPORTED_ANIMS_GLB={out_glb.resolve()}" in captured
        assert anims_exported == [str(out_glb)]
        assert decoupled_exported == []
        assert saved_blends == []
        assert grip_measured == []

        # 2. Combining --anims-out and --export-glb-dir is rejected cleanly
        argv_both = argv + ["--export-glb-dir", str(tmp_path / "both")]
        with mock.patch.object(sys, "argv", argv_both), pytest.raises(SystemExit) as exc:
            mod.main()
        assert exc.value.code == 2

        # 3. --strict-quality-gate aborts with exit 1 BEFORE exporting .glb or saving .blend, while preserving scorecard JSON
        anims_exported.clear()
        decoupled_exported.clear()
        saved_blends.clear()
        strict_eval = tmp_path / "strict_eval"
        strict_glb = tmp_path / "should_not_export.glb"
        strict_blend = tmp_path / "should_not_save.blend"
        fake_vm.evaluate_action = lambda a, name, **kw: {
            "action": name,
            "key_frames": [1],
            "overall_pass": False,
        }
        argv_strict = [
            "blender", "--",
            "--config", str(cfg_path),
            "--blend-in", str(tmp_path / "rig.blend"),
            "--rig-profile", prof_arg,
            "--blend-out", str(strict_blend),
            "--save",
            "--eval-dir", str(strict_eval),
            "--anims-out", str(strict_glb),
            "--strict-quality-gate",
        ]
        with mock.patch.object(sys, "argv", argv_strict), pytest.raises(SystemExit) as exc:
            mod.main()
        assert exc.value.code == 1
        strict_out = capsys.readouterr().out
        assert "QUALITY_GATE_STRICT_FAILED=staff_light_thrust" in strict_out
        assert (strict_eval / "byomocap_staff_light_thrust_scorecard.json").is_file()
        assert anims_exported == []
        assert decoupled_exported == []
        assert saved_blends == []

        # 4. Legacy --strict-gate4 CLI flag fails closed via argparse (exit code 2, zero compat shims)
        argv_legacy = [
            "blender", "--",
            "--config", str(cfg_path),
            "--blend-in", str(tmp_path / "rig.blend"),
            "--rig-profile", prof_arg,
            "--strict-gate4",
        ]
        with mock.patch.object(sys, "argv", argv_legacy), pytest.raises(SystemExit) as exc_legacy:
            mod.main()
        assert exc_legacy.value.code == 2


def test_retarget_fbx_strict_quality_gate_aborts_before_export_and_preserves_telemetry(tmp_path: Path) -> None:
    arm = _FakeArmature("Hero_Rig")
    calls: list[dict] = []
    updates: list[int] = []
    saved_blends: list[str] = []
    fake_bpy = _make_fake_bpy([arm], calls, updates, saved_blends)
    fake_mathutils = _make_fake_mathutils()

    fake_ik = types.ModuleType("ik_core")
    fake_ik.EPS_NORM = 1e-8
    fake_ik.configure_scene_fps = lambda sc, fps: (setattr(sc.render, "fps", max(1, int(round(fps)))) or setattr(sc.render, "fps_base", 1.0) or float(fps))
    fake_ik.load_rig_profile = lambda p: cs.RigProfile(name="hero", character_mesh_prefix="Hero_")
    fake_ik.resolve_armature = lambda p: arm
    fake_ik.measure_rest_sole_offsets = lambda a, f, **kw: {}
    fake_ik.measure_rest_toe_sole_offsets = lambda a, p, **kw: {}
    grip_measured: list[str] = []
    fake_ik.measure_curled_grip_data = lambda a, s, **kw: (grip_measured.append(s) or {})
    fake_ik.push_all_actions_to_nla = lambda a, acts: None
    anims_exported: list[str] = []
    fake_ik.export_anims_only_glb = lambda a, p: (anims_exported.append(p) or p)
    fake_ik.export_decoupled_gltf_files = lambda a, d, profile=None: anims_exported.append(d)

    fake_vm = types.ModuleType("validate_motion")
    quality_gate_called: list[str] = []

    def _fail_eval(a, name, **kw):
        quality_gate_called.append(name)
        return {"action": name, "overall_pass": False}

    fake_vm.evaluate_action = _fail_eval

    import retarget_fbx as rfbx

    eval_dir = tmp_path / "fbx_eval"
    out_glb = tmp_path / "fbx_blocked.glb"
    out_blend = tmp_path / "fbx_blocked.blend"
    hero_prof = tmp_path / "hero_prof.json"
    hero_prof.write_text(json.dumps({"name": "hero"}), encoding="utf-8")
    argv = [
        "blender", "--",
        "--blend-in", str(tmp_path / "rig.blend"),
        "--rig-profile", str(hero_prof),
        "--fbx", str(tmp_path / "clip.fbx"),
        "--action-name", "walk_bad",
        "--eval-dir", str(eval_dir),
        "--anims-out", str(out_glb),
        "--blend-out", str(out_blend),
        "--save",
        "--strict-quality-gate",
    ]
    with (
        mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils, "ik_core": fake_ik, "validate_motion": fake_vm}),
        mock.patch.object(rfbx, "_import_blender_deps", return_value=(fake_bpy, None, None, None, None, fake_ik)),
        mock.patch.object(rfbx, "retarget_fbx_action", return_value=(None, {"action": "walk_bad", "metrics": {}})),
        mock.patch.object(sys, "argv", argv),
        pytest.raises(SystemExit) as exc,
    ):
        rfbx.main()

    assert exc.value.code == 1
    assert quality_gate_called == ["walk_bad"]
    assert (eval_dir / "fbx_walk_bad_report.json").is_file()
    assert anims_exported == []
    assert saved_blends == []
    assert grip_measured == []


def test_validate_motion_main_fail_closed_no_strict_and_profile_render_passthrough(tmp_path: Path, capsys) -> None:
    arm = _FakeArmature("Hero_Rig")
    fake_bpy = _make_fake_bpy([arm], [], [])
    fake_mathutils = _make_fake_mathutils()

    expected_profile = cs.RigProfile(name="custom_hero", def_bones={"chest": "DEF-custom_chest"})
    fake_ik = types.ModuleType("ik_core")
    fake_ik.load_rig_profile = lambda p: expected_profile
    fake_ik.resolve_armature = lambda p: arm

    vm_path = REPO_ROOT / "scripts" / "local" / "validate_motion.py"
    spec = importlib.util.spec_from_file_location("validate_motion_cli_test_mod", vm_path)
    assert spec and spec.loader
    vm_mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils, "ik_core": fake_ik}):
        spec.loader.exec_module(vm_mod)
        render_profiles: list[cs.RigProfile | None] = []
        vm_mod.evaluate_action = lambda a, act, **kw: {
            "action": act,
            "key_frames": [1, 10],
            "overall_pass": False,
        }
        vm_mod.render_4view_contact_sheet = lambda a, act, kf, od, tag, profile=None, **kw: (
            render_profiles.append(profile) or str(tmp_path / "manifest.json")
        )

        # 0. Omitting --rig-profile fails closed with argparse exit code 2
        with mock.patch.object(
            sys,
            "argv",
            ["blender", "--", "--action", "bad_clip", "--contract", "weapon_2hand", "--out-dir", str(tmp_path / "x")],
        ), pytest.raises(SystemExit) as exc:
            vm_mod.main()
        assert exc.value.code == 2

        # 1. Default fail-closed exits 1 AND passes loaded typed RigProfile to render_4view_contact_sheet
        argv_strict = [
            "blender", "--",
            "--action", "bad_clip",
            "--contract", "weapon_2hand",
            "--rig-profile", str(tmp_path / "hero_prof.json"),
            "--out-dir", str(tmp_path / "vm_strict"),
            "--tag", "t1",
        ]
        with mock.patch.object(sys, "argv", argv_strict), pytest.raises(SystemExit) as exc:
            vm_mod.main()
        assert exc.value.code == 1
        vm_out = capsys.readouterr().out
        assert "=== MOTION QUALITY GATE SCORECARD ===" in vm_out
        assert "QUALITY_GATE_RENDER_MANIFEST=" in vm_out
        assert "QUALITY_GATE_SCORECARD_JSON=" in vm_out
        assert "QUALITY_GATE_OVERALL_PASS=False" in vm_out
        assert "QUALITY_GATE_STRICT_FAILED=bad_clip" in vm_out
        assert render_profiles == [expected_profile]
        assert (tmp_path / "vm_strict" / "t1_bad_clip_scorecard.json").is_file()

        # 2. --no-strict exits 0 on the same failing clip
        argv_nostrict = argv_strict + ["--no-strict", "--no-render"]
        with mock.patch.object(sys, "argv", argv_nostrict):
            vm_mod.main()


def test_validate_motion_render_mode_and_quality_cli(tmp_path: Path) -> None:
    arm = _FakeArmature("Hero_Rig")
    fake_bpy = _make_fake_bpy([arm], [], [])
    fake_mathutils = _make_fake_mathutils()
    expected_profile = cs.RigProfile(name="custom_hero", def_bones={"chest": "DEF-custom_chest"})
    fake_ik = types.ModuleType("ik_core")
    fake_ik.load_rig_profile = lambda p: expected_profile
    fake_ik.resolve_armature = lambda p: arm

    vm_path = REPO_ROOT / "scripts" / "local" / "validate_motion.py"
    spec = importlib.util.spec_from_file_location("validate_motion_quality_test_mod", vm_path)
    assert spec and spec.loader
    vm_mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils, "ik_core": fake_ik}):
        spec.loader.exec_module(vm_mod)

        # Quality validation helper bounds (including bool rejection)
        assert vm_mod.resolve_qa_render_quality(480, 12) == (480, 12)
        assert vm_mod.resolve_qa_render_quality(64, 1) == (64, 1)
        with pytest.raises(ValueError, match="tile resolution"):
            vm_mod.resolve_qa_render_quality(63, 1)
        with pytest.raises(ValueError, match="tile resolution"):
            vm_mod.resolve_qa_render_quality(True, 1)
        with pytest.raises(ValueError, match="samples"):
            vm_mod.resolve_qa_render_quality(64, 0)
        with pytest.raises(ValueError, match="samples"):
            vm_mod.resolve_qa_render_quality(64, False)

        calls_4v: list[dict] = []
        calls_sc: list[dict] = []
        vm_mod.evaluate_action = lambda a, act, **kw: {
            "action": act,
            "key_frames": [1, 10],
            "overall_pass": True,
        }
        vm_mod.render_4view_contact_sheet = lambda a, act, kf, od, tag, **kw: (
            calls_4v.append(kw) or str(tmp_path / "m4.json")
        )
        vm_mod.render_sourcecam_comparison_sheet = lambda a, act, kf, od, tag, **kw: (
            calls_sc.append(kw) or {"manifest_path": str(tmp_path / "sc.json"), "sheets": {}}
        )

        base_argv = [
            "blender", "--",
            "--action", "ok_clip",
            "--contract", "weapon_2hand",
            "--rig-profile", str(tmp_path / "hero_prof.json"),
            "--motion-npz", str(tmp_path / "clip.npz"),
            "--out-dir", str(tmp_path / "out_q"),
            "--tag", "tq",
        ]

        # --render-mode sourcecam skips 4-view and forwards tile-res & render-samples
        with mock.patch.object(
            sys, "argv", base_argv + ["--render-mode", "sourcecam", "--tile-res", "128", "--render-samples", "2"]
        ):
            vm_mod.main()
        assert calls_4v == []
        assert len(calls_sc) == 1
        assert calls_sc[0]["tile_width"] == 128
        assert calls_sc[0]["samples"] == 2

        # --render-mode 4view skips SourceCam and forwards tile-res & render-samples
        calls_4v.clear()
        calls_sc.clear()
        with mock.patch.object(
            sys, "argv", base_argv + ["--render-mode", "4view", "--tile-res", "160", "--render-samples", "3"]
        ):
            vm_mod.main()
        assert len(calls_4v) == 1
        assert calls_4v[0]["tile_res"] == 160
        assert calls_4v[0]["samples"] == 3
        assert calls_sc == []

        # --render-mode none skips both
        calls_4v.clear()
        calls_sc.clear()
        with mock.patch.object(sys, "argv", base_argv + ["--render-mode", "none"]):
            vm_mod.main()
        assert calls_4v == [] and calls_sc == []

        # --no-render + ANY explicit --render-mode (including "all") fails closed with exit code 2
        for explicit_mode in ("all", "sourcecam"):
            with mock.patch.object(
                sys, "argv", base_argv + ["--no-render", "--render-mode", explicit_mode]
            ), pytest.raises(SystemExit) as exc:
                vm_mod.main()
            assert exc.value.code == 2

        # --render-mode sourcecam without --motion-npz fails closed with exit code 2
        argv_no_npz = [
            "blender", "--",
            "--action", "ok_clip",
            "--contract", "weapon_2hand",
            "--rig-profile", str(tmp_path / "hero_prof.json"),
            "--out-dir", str(tmp_path / "out_q"),
            "--tag", "tq",
            "--render-mode", "sourcecam",
        ]
        with mock.patch.object(sys, "argv", argv_no_npz), pytest.raises(SystemExit) as exc:
            vm_mod.main()
        assert exc.value.code == 2

        # Out-of-bounds --tile-res / --render-samples fail closed even under --render-mode none
        for bad_flags in (["--tile-res", "32"], ["--render-samples", "0"], ["--render-mode", "none", "--tile-res", "0"]):
            with mock.patch.object(sys, "argv", base_argv + bad_flags), pytest.raises(SystemExit) as exc:
                vm_mod.main()
            assert exc.value.code == 2


def test_retarget_cli_render_mode_and_quality_flags(tmp_path: Path) -> None:
    arm = _FakeArmature("Hero_Rig")
    body = _FakeMesh("Hero_Body")
    fake_bpy = _make_fake_bpy([arm, body], [], [], [])

    class _FakeAction:
        def __init__(self, name: str):
            self.name = name

        def get(self, _k: str, default=None):
            return default

    class _FakeActions:
        def __iter__(self):
            return iter([_FakeAction("staff_light_thrust")])

        def __getitem__(self, k: str):
            return _FakeAction(k)

    fake_bpy.data.actions = _FakeActions()
    fake_mathutils = _make_fake_mathutils()

    fake_ik = types.ModuleType("ik_core")
    fake_ik.EPS_NORM = 1e-8
    fake_ik.configure_scene_fps = lambda sc, fps: (setattr(sc.render, "fps", max(1, int(round(fps)))) or setattr(sc.render, "fps_base", 1.0) or float(fps))
    fake_ik.load_rig_profile = lambda p: cs.RigProfile(character_mesh_prefix="Hero_")
    fake_ik.resolve_armature = lambda p: arm
    fake_ik.measure_curled_grip_data = lambda a, s, **kw: {}
    fake_ik.measure_rest_sole_offsets = lambda a, f, **kw: {}
    fake_ik.compute_rest_alignment = lambda a, **kw: None
    fake_ik.push_all_actions_to_nla = lambda a, acts: None

    # Load real validate_motion quality helper and constants so SSOT is tested end-to-end
    vm_path = REPO_ROOT / "scripts" / "local" / "validate_motion.py"
    vm_spec = importlib.util.spec_from_file_location("vm_for_retarget_render_test", vm_path)
    assert vm_spec and vm_spec.loader
    real_vm = importlib.util.module_from_spec(vm_spec)

    calls_4v: list[dict] = []
    calls_sc: list[dict] = []
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps([{"action": "staff_light_thrust", "npz": "dummy.npz"}]), encoding="utf-8")
    prof_arg = str(tmp_path / "hero_prof.json")

    rt_spec = importlib.util.spec_from_file_location("retarget_render_cli_test_mod", RETARGET_PATH)
    assert rt_spec and rt_spec.loader
    mod = importlib.util.module_from_spec(rt_spec)

    with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils, "ik_core": fake_ik}):
        vm_spec.loader.exec_module(real_vm)
        real_vm.evaluate_action = lambda a, name, **kw: {"action": name, "key_frames": [1, 10], "overall_pass": True}
        real_vm.render_4view_contact_sheet = lambda a, act, kf, od, tag, **kw: (
            calls_4v.append(kw) or str(tmp_path / "m4.json")
        )
        real_vm.render_sourcecam_comparison_sheet = lambda a, act, kf, od, tag, **kw: (
            calls_sc.append(kw) or {"manifest_path": str(tmp_path / "sc.json"), "sheets": {}}
        )
        with mock.patch.dict(sys.modules, {"validate_motion": real_vm}):
            rt_spec.loader.exec_module(mod)
            mod.retarget_decoupled_action = lambda *a, **kw: _FakeAction("staff_light_thrust")

            base_argv = [
                "blender", "--",
                "--config", str(cfg_path),
                "--blend-in", str(tmp_path / "rig.blend"),
                "--rig-profile", prof_arg,
                "--eval-dir", str(tmp_path / "eval_rt"),
            ]

            # 1. Render flags without --render fail closed with exit code 2
            for stray in (
                ["--render-mode", "4view"],
                ["--tile-res", "128"],
                ["--tile-res", "0"],
                ["--render-samples", "1"],
                ["--render-samples", "-1"],
            ):
                with mock.patch.object(sys, "argv", base_argv + stray), pytest.raises(SystemExit) as exc:
                    mod.main()
                assert exc.value.code == 2

            # 2. Invalid quality bounds with --render fail closed with exit code 2
            for bad in (["--render", "--tile-res", "32"], ["--render", "--render-samples", "0"]):
                with mock.patch.object(sys, "argv", base_argv + bad), pytest.raises(SystemExit) as exc:
                    mod.main()
                assert exc.value.code == 2

            # 3. --render default dispatches both 4view and sourcecam at SSOT defaults (480, 12)
            with mock.patch.object(sys, "argv", base_argv + ["--render"]):
                mod.main()
            assert len(calls_4v) == 1 and calls_4v[0]["tile_res"] == 480 and calls_4v[0]["samples"] == 12
            assert len(calls_sc) == 1 and calls_sc[0]["tile_width"] == 480 and calls_sc[0]["samples"] == 12

            # 4. --render --render-mode 4view dispatches only 4-view with forwarded quality
            calls_4v.clear()
            calls_sc.clear()
            with mock.patch.object(
                sys, "argv", base_argv + ["--render", "--render-mode", "4view", "--tile-res", "160", "--render-samples", "2"]
            ):
                mod.main()
            assert len(calls_4v) == 1 and calls_4v[0]["tile_res"] == 160 and calls_4v[0]["samples"] == 2
            assert calls_sc == []

            # 5. --render --render-mode sourcecam dispatches only SourceCam with forwarded quality
            calls_4v.clear()
            calls_sc.clear()
            with mock.patch.object(
                sys, "argv", base_argv + ["--render", "--render-mode", "sourcecam", "--tile-res", "128", "--render-samples", "1"]
            ):
                mod.main()
            assert calls_4v == []
            assert len(calls_sc) == 1 and calls_sc[0]["tile_width"] == 128 and calls_sc[0]["samples"] == 1


def test_configure_scene_fps_fractional_and_fbx_mixed_fps_guard(tmp_path: Path) -> None:
    fake_bpy = _make_fake_bpy([], [], [], [])
    fake_mathutils = _make_fake_mathutils()
    ik_path = REPO_ROOT / "scripts" / "local" / "ik_core.py"
    spec = importlib.util.spec_from_file_location("ik_core_fps_test_mod", ik_path)
    assert spec and spec.loader
    ik_mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils}):
        spec.loader.exec_module(ik_mod)
        sc = types.SimpleNamespace(render=types.SimpleNamespace(fps=24, fps_base=1.0))

        # Positive whole-number FPS sets exact integer fps with fps_base == 1.0
        for rate in (1, 24, 30.0, 60.0, 32767):
            eff = ik_mod.configure_scene_fps(sc, rate)
            assert sc.render.fps == int(rate)
            assert sc.render.fps_base == pytest.approx(1.0)
            assert eff == pytest.approx(float(rate))

        # Fractional rates (23.5, 29.97) and invalid rates fail closed before export
        for bad_fps in (23.5, 29.97, 23.9999999, 32768, 40000, 0.0, -24.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="fps"):
                ik_mod.configure_scene_fps(sc, bad_fps)
            with pytest.raises(ValueError, match="default_fps_out"):
                cs.HumanoidSolverPolicy(default_fps_out=bad_fps)

        # Never report success if Blender stores a different scene rate.
        class ClampedRender:
            fps = property(lambda self: 24, lambda self, value: None)

        with pytest.raises(ValueError, match="fps"):
            ik_mod.configure_scene_fps(types.SimpleNamespace(render=ClampedRender()), 60)

        # Mixed fps_out in one FBX batch fails closed in BOTH validate_config.py and retarget_fbx.py
        import retarget_fbx as rfbx
        import validate_config as vcfg

        cfg = tmp_path / "fbx_mixed_fps.json"
        cfg.write_text(
            json.dumps(
                [
                    {"action": "clip_a", "fbx": str(tmp_path / "a.fbx"), "fps_out": 24.0},
                    {"action": "clip_b", "fbx": str(tmp_path / "b.fbx"), "fps_out": 60.0},
                ]
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="same fps_out"):
            vcfg.validate_configs(recipes=[str(cfg)], solver="fbx")

        # Fractional fps_out in policy or FBX recipe also fails closed in validate_config.py
        cfg_frac = tmp_path / "fbx_frac_fps.json"
        cfg_frac.write_text(
            json.dumps([{"action": "clip_a", "fbx": str(tmp_path / "a.fbx"), "fps_out": 23.5}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="whole-number"):
            vcfg.validate_configs(recipes=[str(cfg_frac)], solver="fbx")

        prof = tmp_path / "prof.json"
        prof.write_text(json.dumps({"name": "hero"}), encoding="utf-8")
        argv = [
            "blender", "--",
            "--blend-in", str(tmp_path / "rig.blend"),
            "--rig-profile", str(prof),
            "--config", str(cfg),
        ]
        with (
            mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils, "ik_core": ik_mod}),
            mock.patch.object(rfbx, "_import_blender_deps", return_value=(fake_bpy, None, None, None, None, ik_mod)),
            mock.patch.object(sys, "argv", argv),
            pytest.raises(SystemExit) as exc,
        ):
            rfbx.main()
        assert exc.value.code == 2


def test_comfyui_node_resolves_profile_export_names(tmp_path: Path) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from comfyui_nodes import nodes as nmod

    prof_p = tmp_path / "hero_profile.json"
    prof_p.write_text(
        json.dumps({"export_names": {"model": "chr_hero_base", "anims": "anim_hero_combat.glb"}}),
        encoding="utf-8",
    )
    assert nmod._resolve_profile_export_names(str(prof_p)) == ("chr_hero_base.glb", "anim_hero_combat.glb")

    for bad_anims in ("../escape.glb", "C:evil.glb", r"sub\dir.glb"):
        bad_prof_p = tmp_path / "bad_profile.json"
        bad_prof_p.write_text(json.dumps({"export_names": {"anims": bad_anims}}), encoding="utf-8")
        with pytest.raises(ValueError):
            nmod._resolve_profile_export_names(str(bad_prof_p))


def test_ik_core_load_rig_profile_validates_fail_closed_and_strips_ctrl_bones(tmp_path: Path) -> None:
    ik_mod, _ = _load_ik_core_with_mock_bpy([], [])

    # Mutable global CANONICAL_BODY_MAP and hardcoded DEFAULT_GRIP_RADIUS_M are removed pre-v1.0
    assert not hasattr(ik_mod, "CANONICAL_BODY_MAP")
    assert not hasattr(ik_mod, "DEFAULT_GRIP_RADIUS_M")

    # Missing / empty path fails closed (no fabricated 2.14 m staff profile)
    for bad_path in (None, "", "   "):
        with pytest.raises(ValueError, match="RigProfile path is required"):
            ik_mod.load_rig_profile(bad_path)
    with pytest.raises(FileNotFoundError):
        ik_mod.load_rig_profile(tmp_path / "nonexistent_profile.json")

    # Valid profile returns frozen RigProfile, strips bone names, and preserves topological parent-before-child order
    good_p = tmp_path / "good_prof.json"
    good_p.write_text(
        json.dumps(
            {
                "name": "good",
                "ctrl_bones": {"upper_arm.L": " CTRL-upper_arm.L ", "clavicle.L": " CTRL-clavicle.L ", "hips": " CTRL-hips "},
            }
        ),
        encoding="utf-8",
    )
    prof = ik_mod.load_rig_profile(str(good_p))
    assert isinstance(prof, cs.RigProfile)
    assert prof.resolve_body_map() == [
        ("hips", "CTRL-hips"),
        ("clavicle.L", "CTRL-clavicle.L"),
        ("upper_arm.L", "CTRL-upper_arm.L"),
    ]
    # Mapping fields are immutable (MappingProxyType)
    assert prof.ctrl_bones is not None
    with pytest.raises(TypeError):
        prof.ctrl_bones["hips"] = "MUTATED"  # type: ignore[index]

    # Fail-closed rejections: legacy smpl_to_ctrl, partial clavicle_auto_bones, non-string/empty ctrl_bones
    for idx, bad_payload in enumerate(
        (
            {"smpl_to_ctrl": {"0": "CTRL-hips"}},
            {"clavicle_auto_bones": {"L": "MCH-clavicle_auto.L"}},
            {"ctrl_bones": {"hips": None}},
            {"ctrl_bones": {"hips": "   "}},
            {"ctrl_prefixes": {"body_ctrl": 42}},
        )
    ):
        bad_p = tmp_path / f"bad_prof_{idx}.json"
        bad_p.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError):
            ik_mod.load_rig_profile(str(bad_p))

    # REV-7: required keyword-only grip_radius_m & grip_l_rest_offset_y guards fail closed
    arm = _FakeArmature("Hero_Rig")
    with pytest.raises(TypeError):
        ik_mod.measure_curled_grip_data(arm, "R")  # type: ignore[call-arg]
    for bad_rad in (None, True, 0.0, -0.02, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="grip_radius_m"):
            ik_mod.measure_curled_grip_data(arm, "R", grip_radius_m=bad_rad)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        ik_mod.place_weapon_and_solve_hands(
            arm, None, None, 0.3, None, None, None, None, None, None  # type: ignore[call-arg]
        )
    for bad_off in (None, False, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="grip_l_rest_offset_y"):
            ik_mod.place_weapon_and_solve_hands(
                arm, None, None, 0.3, None, None, None, None, None, None, grip_l_rest_offset_y=bad_off  # type: ignore[arg-type]
            )
