from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
IK_CORE_PATH = REPO_ROOT / "scripts" / "local" / "ik_core.py"
RETARGET_PATH = REPO_ROOT / "scripts" / "local" / "retarget_coupled_ik.py"


class _FakeArmature:
    def __init__(self, name: str = "Hero_Rig") -> None:
        self.name = name
        self.type = "ARMATURE"
        self.hide_viewport = True
        self.hide_render = True
        self.selected = False
        self.animation_data = types.SimpleNamespace(use_nla=False, action=None)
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


def _load_ik_core_with_mock_bpy(objects: list, export_calls: list[dict]):
    fake_bpy = types.ModuleType("bpy")

    def _deselect_all(action: str = "DESELECT"):
        for o in objects:
            o.select_set(False)

    def _export_gltf(**kwargs):
        Path(kwargs["filepath"]).write_bytes(b"glTF\x02\x00\x00\x00")
        selected = [o.name for o in objects if o.selected]
        export_calls.append({"selected": selected, "kwargs": kwargs})

    fake_bpy.ops = types.SimpleNamespace(
        object=types.SimpleNamespace(select_all=_deselect_all),
        export_scene=types.SimpleNamespace(gltf=_export_gltf),
    )
    fake_bpy.data = types.SimpleNamespace(objects=objects)
    fake_bpy.context = types.SimpleNamespace(
        view_layer=types.SimpleNamespace(
            objects=types.SimpleNamespace(active=None),
            update=lambda: None,
        )
    )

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

    spec = importlib.util.spec_from_file_location("ik_core_test_mod", IK_CORE_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils}):
        spec.loader.exec_module(mod)
    return mod


def test_export_anims_only_glb_selects_only_armature(tmp_path: Path) -> None:
    arm = _FakeArmature("Hero_Rig")
    body = _FakeMesh("Hero_Body")
    staff = _FakeMesh("Weapon_Staff")
    calls: list[dict] = []
    ik_core = _load_ik_core_with_mock_bpy([arm, body, staff], calls)

    target = tmp_path / "nested" / "anim_hero_combat.glb"
    out = ik_core.export_anims_only_glb(arm, str(target))

    assert Path(out) == target.resolve()
    assert target.is_file()
    assert arm.animation_data.use_nla is True
    assert len(calls) == 1
    assert calls[0]["selected"] == ["Hero_Rig"]
    kw = calls[0]["kwargs"]
    assert kw["export_def_bones"] is True
    assert kw["export_animations"] is True
    assert kw["export_animation_mode"] == "NLA_TRACKS"
    assert kw["export_frame_step"] == 1
    assert kw["export_optimize_animation_size"] is False


def test_export_decoupled_gltf_files_defaults_and_profile_overrides(tmp_path: Path) -> None:
    arm = _FakeArmature("Hero_Rig")
    body = _FakeMesh("Hero_Body")
    staff = _FakeMesh("Weapon_Staff")
    calls: list[dict] = []
    ik_core = _load_ik_core_with_mock_bpy([arm, body, staff], calls)

    # 1. Default filenames remain backward-compatible
    m_default, a_default = ik_core.export_decoupled_gltf_files(
        arm,
        str(tmp_path / "default"),
        profile={"character_mesh_prefix": "Hero_", "weapon_mesh_name": "Weapon_Staff"},
    )
    assert Path(m_default).name == "character_model.glb"
    assert Path(a_default).name == "character_anims.glb"
    assert calls[0]["selected"] == ["Hero_Rig", "Hero_Body"]
    assert calls[0]["kwargs"]["export_animations"] is False
    assert calls[1]["selected"] == ["Hero_Rig"]
    assert calls[1]["kwargs"]["export_animations"] is True

    # 2. Optional profile export_names override produces canonical snake_case filenames
    calls.clear()
    m_custom, a_custom = ik_core.export_decoupled_gltf_files(
        arm,
        str(tmp_path / "custom"),
        profile={
            "character_mesh_prefix": "Hero_",
            "weapon_mesh_name": "Weapon_Staff",
            "export_names": {"model": "chr_hero_base.glb", "anims": "anim_hero_combat.glb"},
        },
    )
    assert Path(m_custom).name == "chr_hero_base.glb"
    assert Path(a_custom).name == "anim_hero_combat.glb"
    assert Path(m_custom).is_file() and Path(a_custom).is_file()


def test_retarget_cli_exposes_anims_out_flag() -> None:
    src = RETARGET_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "--anims-out" in src
    assert "export_anims_only_glb" in src
    fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "main" in fn_names
