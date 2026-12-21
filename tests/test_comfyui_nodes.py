"""Unit tests for BYOMocap dual-mode ComfyUI Custom Nodes."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from comfyui_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402
from comfyui_nodes.nodes import (  # noqa: E402
    BYOMocapBlenderCoupledIK,
    BYOMocapExtract3D,
    BYOMocapFlowHMR,
    BYOMocapFuseBodyHands,
    BYOMocapSpanSR,
    BYOMocapSpliceVideos,
    BYOMocapWiLoRHands,
)


class TestComfyUINodeRegistry(unittest.TestCase):
    def test_expected_nodes_registered(self):
        expected = {
            "BYOMocapSaveVideo",
            "BYOMocapSpliceVideos",
            "BYOMocapSpanSR",
            "BYOMocapExtract3D",
            "BYOMocapFlowHMR",
            "BYOMocapWiLoRHands",
            "BYOMocapFuseBodyHands",
            "BYOMocapBlenderCoupledIK",
        }
        self.assertEqual(set(NODE_CLASS_MAPPINGS.keys()), expected)
        self.assertEqual(set(NODE_DISPLAY_NAME_MAPPINGS.keys()), expected)

    def test_root_init_comfyui_and_direct_discovery(self):
        import importlib.util

        init_path = REPO_ROOT / "__init__.py"
        # 1. ComfyUI package discovery (`ComfyUI/custom_nodes/BYOMocap`)
        pkg_spec = importlib.util.spec_from_file_location(
            "BYOMocap_test_pkg", init_path, submodule_search_locations=[str(REPO_ROOT)]
        )
        assert pkg_spec and pkg_spec.loader
        pkg_mod = importlib.util.module_from_spec(pkg_spec)
        sys.modules["BYOMocap_test_pkg"] = pkg_mod
        try:
            pkg_spec.loader.exec_module(pkg_mod)
            self.assertEqual(len(pkg_mod.NODE_CLASS_MAPPINGS), 8)
            self.assertTrue(pkg_mod.__version__ and pkg_mod.__version__ != "0.0.0+unknown")
        finally:
            for k in [m for m in sys.modules if m == "BYOMocap_test_pkg" or m.startswith("BYOMocap_test_pkg.")]:
                sys.modules.pop(k, None)

        # 2. Direct module import (no parent package)
        direct_spec = importlib.util.spec_from_file_location("byomocap_root_direct", init_path)
        assert direct_spec and direct_spec.loader
        direct_mod = importlib.util.module_from_spec(direct_spec)
        direct_spec.loader.exec_module(direct_mod)
        self.assertEqual(len(direct_mod.NODE_CLASS_MAPPINGS), 8)
        self.assertEqual(direct_mod.__version__, pkg_mod.__version__)

    def test_comfyui_node_schema_attributes(self):
        for name, cls in NODE_CLASS_MAPPINGS.items():
            inp = cls.INPUT_TYPES()
            self.assertIn("required", inp, f"{name} missing required INPUT_TYPES")
            self.assertTrue(hasattr(cls, "RETURN_TYPES"))
            self.assertTrue(hasattr(cls, "RETURN_NAMES"))
            self.assertEqual(len(cls.RETURN_TYPES), len(cls.RETURN_NAMES), name)
            self.assertTrue(hasattr(cls, cls.FUNCTION), f"{name} missing FUNCTION {cls.FUNCTION}")
            self.assertTrue(cls.CATEGORY.startswith("BYOMocap/"), name)

    def test_comfyui_node_defaults_contain_zero_example_paths(self):
        """Issue #49 Slice 4 / #61 boundary: ComfyUI node widget & method defaults never hardcode examples/ or showcase/."""
        import inspect

        forbidden_tokens = ("configs/examples", "scripts/examples", "pipeline.example.yaml", "showcase", "staff_light_thrust")
        for name, cls in NODE_CLASS_MAPPINGS.items():
            inp = cls.INPUT_TYPES()
            for section in ("required", "optional"):
                for field, spec in inp.get(section, {}).items():
                    if len(spec) >= 2 and isinstance(spec[1], dict):
                        default_val = spec[1].get("default")
                        if isinstance(default_val, str):
                            for tok in forbidden_tokens:
                                self.assertNotIn(
                                    tok,
                                    default_val,
                                    f"{name}.{section}.{field} default must not embed example token {tok!r}: {default_val!r}",
                                )
            sig = inspect.signature(getattr(cls, cls.FUNCTION))
            for pname, param in sig.parameters.items():
                if isinstance(param.default, str):
                    for tok in forbidden_tokens:
                        self.assertNotIn(
                            tok,
                            param.default,
                            f"{name}.{cls.FUNCTION}({pname}=...) default must not embed example token {tok!r}: {param.default!r}",
                        )


class TestThinWrapperDelegation(unittest.TestCase):
    def test_flowhmr_node_releases_vram_and_calls_cli(self):
        with tempfile.TemporaryDirectory() as td:
            od = Path(td)
            (od / "demo_flowhmr_meta.json").write_text('{"T": 73}\n', encoding="utf-8")
            (od / "demo_flowhmr_rl_smooth_static_fk.npz").write_bytes(b"")
            with (
                mock.patch("comfyui_nodes.nodes.release_comfy_vram") as m_vram,
                mock.patch("comfyui_nodes.nodes.run_cli", return_value="OK") as m_cli,
            ):
                node = BYOMocapFlowHMR()
                fk, rl_smooth, meta = node.run_flowhmr(
                    video_path="showcase/videos/input_thrust_1080p.mp4",
                    tag="demo",
                    checkpoint="both",
                    out_dir=str(od),
                    smplh_npz="/tmp/model.npz",
                    python_exe="/custom/python",
                    free_comfy_vram=True,
                )
                m_vram.assert_called_once()
                cmd = m_cli.call_args[0][0]
                self.assertEqual(cmd[0], "/custom/python")
                self.assertTrue(Path(cmd[1]).as_posix().endswith("scripts/colab/run_flowhmr_extract.py"))
                self.assertIn("--checkpoint", cmd)
                self.assertEqual(cmd[cmd.index("--checkpoint") + 1], "both")
                self.assertIn("--smplh-npz", cmd)
                self.assertTrue(fk.endswith("demo_flowhmr_base_static_fk.npz"))
                self.assertTrue(rl_smooth.endswith("demo_flowhmr_rl_smooth_static_fk.npz"))
                self.assertEqual(json.loads(meta), {"T": 73})

                # Standalone rl_smooth routes rl_smooth FK as primary output 0 as well
                fk_rl, rl_out, _ = node.run_flowhmr(
                    video_path="showcase/videos/input_thrust_1080p.mp4",
                    tag="demo",
                    checkpoint="rl_smooth",
                    out_dir=str(od),
                    free_comfy_vram=False,
                )
                self.assertTrue(fk_rl.endswith("demo_flowhmr_rl_smooth_static_fk.npz"))
                self.assertTrue(rl_out.endswith("demo_flowhmr_rl_smooth_static_fk.npz"))

                with self.assertRaises(ValueError):
                    node.run_flowhmr(
                        video_path="showcase/videos/input_thrust_1080p.mp4",
                        tag="demo",
                        checkpoint="latest",
                        out_dir=str(od),
                    )

    def test_wilor_node_calls_cli_and_loads_qc_image(self):
        with tempfile.TemporaryDirectory() as td:
            od = Path(td)
            fake_tensor = object()
            with (
                mock.patch("comfyui_nodes.nodes.release_comfy_vram") as m_vram,
                mock.patch("comfyui_nodes.nodes.run_cli", return_value="OK") as m_cli,
                mock.patch("comfyui_nodes.nodes.load_image_tensor", return_value=fake_tensor) as m_img,
            ):
                node = BYOMocapWiLoRHands()
                npz, img, qc_p = node.run_wilor(
                    video_path="showcase/videos/input_thrust_1080p.mp4",
                    body_fk_npz="/tmp/body_fk.npz",
                    tag="demo",
                    out_dir=str(od),
                    det_imgsz_max=1280,
                    wrist_roi="fallback",
                )
                m_vram.assert_called_once()
                cmd = m_cli.call_args[0][0]
                self.assertTrue(Path(cmd[1]).as_posix().endswith("scripts/local/extract_wilor_hands.py"))
                self.assertIn("--out-qc", cmd)
                self.assertIn("--wrist-roi", cmd)
                self.assertIs(img, fake_tensor)
                self.assertTrue(npz.endswith("demo_wilor.npz"))
                self.assertTrue(qc_p.endswith("demo_wilor_qc.png"))
                m_img.assert_called_once()

    def test_fuse_node_calls_cli(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("comfyui_nodes.nodes.run_cli", return_value="FUSED OK\n") as m_cli:
                node = BYOMocapFuseBodyHands()
                out_npz, log = node.run_fuse("/tmp/fh.npz", "/tmp/wl.npz", "demo", td)
                cmd = m_cli.call_args[0][0]
                self.assertTrue(Path(cmd[1]).as_posix().endswith("scripts/local/fuse_body_hands.py"))
                self.assertIn("--body-npz", cmd)
                self.assertIn("--hands-npz", cmd)
                self.assertNotIn("--flowhmr-fk", cmd)
                self.assertNotIn("--wilor-fullbody", cmd)
                self.assertTrue(out_npz.endswith("demo_fullbody.npz"))
                self.assertEqual(log, "FUSED OK")

    def test_blender_node_auto_rig_and_npz_override(self):
        with tempfile.TemporaryDirectory() as td:
            od = Path(td)
            eval_dir = od / "eval"
            eval_dir.mkdir(parents=True)
            # Pre-existing stale scorecard from another action must not pollute results
            (eval_dir / "demo_stale_action_scorecard.json").write_text('{"stale": true}', encoding="utf-8")

            def _fake_cli(cmd, label=""):
                if label == "BYOMocapBlenderCoupledIK":
                    (eval_dir / "demo_staff_light_thrust_scorecard.json").write_text(
                        '{"overall_pass": true}', encoding="utf-8"
                    )
                return "OK"

            with mock.patch("comfyui_nodes.nodes.run_cli", side_effect=_fake_cli) as m_cli:
                node = BYOMocapBlenderCoupledIK()
                m_glb, a_glb, b_out, qa = node.run_retarget(
                    fullbody_npz="/tmp/demo_fullbody.npz",
                    rig_profile="configs/examples/rig_profiles/testrig54_staff.example.json",
                    action_config="configs/examples/thrust_leap_slam.json",
                    action_filter="staff_light_thrust",
                    tag="demo",
                    out_dir=str(od),
                    blend_in="AUTO_TEST_RIG",
                    blender_exe="/usr/bin/blender",
                )
                # Two calls: generate_test_rig.py then retarget_coupled_ik.py
                self.assertEqual(m_cli.call_count, 2)
                cmd_gen = m_cli.call_args_list[0][0][0]
                cmd_ret = m_cli.call_args_list[1][0][0]
                self.assertTrue(any(x.endswith("generate_test_rig.py") for x in cmd_gen))
                self.assertIn("--rig-profile", cmd_gen)
                self.assertTrue(
                    cmd_gen[cmd_gen.index("--rig-profile") + 1].endswith("testrig54_staff.example.json")
                )
                self.assertTrue(any(x.endswith("retarget_coupled_ik.py") for x in cmd_ret))
                self.assertIn("--npz-override", cmd_ret)
                self.assertIn("--action-filter", cmd_ret)
                self.assertNotIn("--plugin", cmd_ret)
                self.assertTrue(m_glb.endswith("character_model.glb"))
                self.assertTrue(a_glb.endswith("character_anims.glb"))
                self.assertTrue(b_out.endswith("demo_animated.blend"))
                self.assertEqual(json.loads(qa), {"overall_pass": True})

                # PR #65 P1-1: fail fast before any CLI spawn or scorecard unlink when required paths are empty
                sentinel_sc = eval_dir / "demo_keep_scorecard.json"
                sentinel_sc.write_text('{"keep": true}', encoding="utf-8")
                m_cli.reset_mock()
                for kwargs in (
                    {"fullbody_npz": "", "rig_profile": "configs/rig_profiles/biped_byorig.json", "action_config": "a.json"},
                    {"fullbody_npz": "/tmp/in.npz", "rig_profile": "   ", "action_config": "a.json"},
                    {"fullbody_npz": "/tmp/in.npz", "rig_profile": "configs/rig_profiles/biped_byorig.json", "action_config": ""},
                ):
                    with self.assertRaises(ValueError):
                        node.run_retarget(
                            action_filter="",
                            tag="demo",
                            out_dir=str(od),
                            **kwargs,
                        )
                m_cli.assert_not_called()
                self.assertTrue(sentinel_sc.is_file())

                # P2-3: AUTO_TEST_RIG regenerates even when an old auto-rig file exists or rig_profile changes
                stale_rig = od / "byomocap_auto_test_rig.blend"
                stale_rig.write_bytes(b"OLD_TPOSE_RIG")
                m_cli.reset_mock()
                node.run_retarget(
                    fullbody_npz="/tmp/demo_fullbody.npz",
                    rig_profile="configs/examples/rig_profiles/biped_byorig_staff.example.json",
                    action_config="configs/examples/thrust_leap_slam.json",
                    action_filter="staff_light_thrust",
                    tag="demo",
                    out_dir=str(od),
                    blend_in="AUTO_TEST_RIG",
                    blender_exe="/usr/bin/blender",
                )
                self.assertEqual(m_cli.call_count, 2)
                cmd_regen = m_cli.call_args_list[0][0][0]
                self.assertTrue(any(x.endswith("generate_test_rig.py") for x in cmd_regen))
                self.assertTrue(
                    cmd_regen[cmd_regen.index("--rig-profile") + 1].endswith("biped_byorig_staff.example.json")
                )

                # P0-1: plugin_path forwards one or multiple --plugin flags resolved against REPO_ROOT
                m_cli.reset_mock()
                extra_plugin = (od / "extra_plugin.py").resolve()
                node.run_retarget(
                    fullbody_npz="/tmp/demo_fullbody.npz",
                    rig_profile="configs/examples/rig_profiles/testrig54_staff.example.json",
                    action_config="configs/examples/thrust_leap_slam.json",
                    action_filter="staff_skill_leap_slam",
                    tag="demo",
                    out_dir=str(od),
                    blend_in="AUTO_TEST_RIG",
                    blender_exe="/usr/bin/blender",
                    plugin_path=f"scripts/examples/polearm_combat_plugin.py, {extra_plugin}",
                )
                cmd_ret_plugin = m_cli.call_args_list[-1][0][0]
                plugin_flags = [
                    cmd_ret_plugin[i + 1]
                    for i, tok in enumerate(cmd_ret_plugin)
                    if tok == "--plugin"
                ]
                self.assertEqual(len(plugin_flags), 2)
                self.assertEqual(
                    Path(plugin_flags[0]),
                    (REPO_ROOT / "scripts/examples/polearm_combat_plugin.py").resolve(),
                )
                self.assertEqual(plugin_flags[1], str(extra_plugin))

    def test_span_sr_node_calls_cli(self):
        with tempfile.TemporaryDirectory() as td:
            with (
                mock.patch("comfyui_nodes.nodes.release_comfy_vram") as m_vram,
                mock.patch("comfyui_nodes.nodes.run_cli", return_value="OK") as m_cli,
            ):
                node = BYOMocapSpanSR()
                out = node.run_span_sr("/tmp/in.mp4", td, "demo", 1920, 1080, 15)
                m_vram.assert_called_once()
                cmd = m_cli.call_args[0][0]
                self.assertTrue(Path(cmd[1]).as_posix().endswith("scripts/colab/run_span_sr_1080p.py"))
                self.assertTrue(out[0].endswith("demo_1080p.mp4"))

    def test_save_video_node_crops_even_flushes_vram_and_validates_shape(self):
        import io
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed in bare stdlib python")

        with tempfile.TemporaryDirectory() as td:
            out_mp4 = Path(td) / "clip.mp4"

            class _FakeProc:
                def __init__(self, cmd, **kwargs):
                    self.cmd = cmd
                    self.stdin = io.BytesIO()
                    self.stderr = io.BytesIO(b"")

                def wait(self):
                    out_mp4.write_bytes(b"fake-mp4")
                    return 0

            with (
                mock.patch("comfyui_nodes.nodes.shutil.which", return_value="/usr/bin/ffmpeg"),
                mock.patch("comfyui_nodes.nodes.subprocess.Popen", side_effect=_FakeProc) as m_pop,
                mock.patch("comfyui_nodes.nodes.release_comfy_vram") as m_vram,
            ):
                node = NODE_CLASS_MAPPINGS["BYOMocapSaveVideo"]()
                # Odd dimensions (9x11) should be cropped to even (8x10)
                imgs = np.zeros((3, 9, 11, 3), dtype=np.float32)
                mp4, nf = node.save_video(imgs, td, "clip", 24.0, 15, free_comfy_vram=True)
                self.assertEqual(nf, 3)
                self.assertEqual(Path(mp4), out_mp4.resolve())
                m_vram.assert_called_once()
                cmd = m_pop.call_args[0][0]
                self.assertIn("-loglevel", cmd)
                self.assertIn("10x8", cmd)

                with self.assertRaises(ValueError):
                    node.save_video(np.zeros((1, 1, 1, 3), dtype=np.float32), td, "bad", 24.0, 15)

    def test_shipped_api_workflows_match_node_schemas(self):
        wf_dir = REPO_ROOT / "workflows" / "comfyui"
        for name in (
            "byomocap_full_e2e_minimax_h3_api.json",
            "byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json",
            "byomocap_gem_soma_extract.json",
            "byomocap_steps3_to_7_api.json",
        ):
            wf = json.loads((wf_dir / name).read_text(encoding="utf-8"))
            for nid, spec in wf.items():
                # Every [src_id, slot_idx] link across the entire graph must point to an existing node
                for key, val in spec.get("inputs", {}).items():
                    if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], int):
                        self.assertIn(val[0], wf, f"{name} node {nid}.{key} has dangling link {val}")
                        src_cls = wf[val[0]]["class_type"]
                        if src_cls in NODE_CLASS_MAPPINGS:
                            n_out = len(NODE_CLASS_MAPPINGS[src_cls].RETURN_TYPES)
                            self.assertLess(val[1], n_out, f"{name} link {val} exceeds outputs of {src_cls}")
                cls_name = spec["class_type"]
                if cls_name not in NODE_CLASS_MAPPINGS:
                    continue
                cls = NODE_CLASS_MAPPINGS[cls_name]
                it = cls.INPUT_TYPES()
                req_keys = set(it.get("required", {}).keys())
                all_keys = req_keys | set(it.get("optional", {}).keys())
                given_keys = set(spec["inputs"].keys())
                self.assertTrue(req_keys.issubset(given_keys), f"{name} node {nid} ({cls_name}) missing {req_keys - given_keys}")
                self.assertTrue(given_keys.issubset(all_keys), f"{name} node {nid} ({cls_name}) unknown {given_keys - all_keys}")

    def test_shipped_workflows_and_colab_verifier_validate_recipes_with_declared_plugins(self):
        """P0-1 regression: every BYOMocapBlenderCoupledIK workflow & Colab E2E mode must pass recipe validation."""
        import importlib.util
        import re

        sys.path.insert(0, str(REPO_ROOT / "scripts" / "local"))
        import retarget_strategies as strat

        def _validate_node_inputs(label: str, inputs: dict) -> None:
            cfg_path = REPO_ROOT / str(inputs["action_config"])
            self.assertTrue(cfg_path.is_file(), f"{label}: missing action_config {cfg_path}")
            action_filter = str(inputs.get("action_filter", "")).strip()
            plugin_raw = str(inputs.get("plugin_path", ""))
            plugins = [
                REPO_ROOT / p.strip()
                for p in re.split(r"[\n,]+", plugin_raw)
                if p.strip()
            ]
            reg = strat.create_default_registry(plugins=plugins)
            raw_list = json.loads(cfg_path.read_text(encoding="utf-8"))
            selected = [
                r for r in raw_list
                if not action_filter or r.get("action") == action_filter or r.get("tag") == action_filter
            ]
            self.assertTrue(selected, f"{label}: action_filter={action_filter!r} matched no recipes")
            for rec in selected:
                parsed = strat.parse_action_recipe(
                    rec,
                    solver="coupled_ik",
                    registry=reg,
                    recipe_dir=cfg_path.parent,
                )
                self.assertTrue(parsed.action)

        wf_dir = REPO_ROOT / "workflows" / "comfyui"
        for name in (
            "byomocap_full_e2e_minimax_h3_api.json",
            "byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json",
            "byomocap_gem_soma_extract.json",
            "byomocap_steps3_to_7_api.json",
        ):
            wf = json.loads((wf_dir / name).read_text(encoding="utf-8"))
            for nid, spec in wf.items():
                if spec.get("class_type") == "BYOMocapBlenderCoupledIK":
                    _validate_node_inputs(f"{name}#node{nid}", spec["inputs"])

        # Issue #49 Slice 4 / #61: core ComfyUI node INPUT_TYPES() keep empty generic defaults (workflows pass examples explicitly)
        it_bl = BYOMocapBlenderCoupledIK.INPUT_TYPES()
        self.assertEqual(it_bl["required"]["rig_profile"][1]["default"], "")
        self.assertEqual(it_bl["required"]["action_config"][1]["default"], "")
        self.assertEqual(it_bl["required"]["action_filter"][1]["default"], "")
        self.assertEqual(it_bl["optional"]["plugin_path"][1]["default"], "")

        spec = importlib.util.spec_from_file_location(
            "run_comfyui_e2e_verify", REPO_ROOT / "scripts/colab/run_comfyui_e2e_verify.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fake_obj_info = {name: {} for name in NODE_CLASS_MAPPINGS}
        with mock.patch.object(mod, "http_json", return_value=fake_obj_info):
            for mode in ("single_i2v", "flf2v_2stage"):
                af, length, tag = mod.resolve_mode_defaults(mode, None, None, None)
                wf = mod.build_full_e2e_graph(
                    "http://127.0.0.1:8188",
                    mode=mode,
                    models=None,
                    comfy_dir=Path("/tmp/comfy"),
                    span_model_name="span.safetensors",
                    start_img_name="a.png",
                    prompt_text="p1",
                    width=1280,
                    height=720,
                    length=length,
                    steps=4,
                    seed=42,
                    tag=tag,
                    out_root=Path("/tmp/byomocap_test"),
                    work_dir=Path("/tmp/work"),
                    drive_root=Path("/tmp/drive"),
                    smplh_npz="",
                    blender_exe=Path("/usr/bin/blender"),
                    blend_in="AUTO_TEST_RIG",
                    action_filter=af,
                    skip_h3_video="/tmp/input.mp4",
                )
                _validate_node_inputs(f"run_comfyui_e2e_verify:{mode}", wf["24"]["inputs"])

    def test_flowhmr_tar_archiving_excludes_self_and_tars(self):
        import importlib.util
        import tarfile

        spec = importlib.util.spec_from_file_location(
            "run_flowhmr_extract_tar_test_mod",
            REPO_ROOT / "scripts/colab/run_flowhmr_extract.py",
        )
        assert spec and spec.loader
        rf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rf)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            current_npz = out_dir / "a_base_static.npz"
            current_npz.write_bytes(b"npz-payload")
            (out_dir / "stale_other.npz").write_bytes(b"stale-npz")
            old_tar = out_dir / "old_export.tar"
            old_tar.write_bytes(b"stale-tar")
            out_tar = out_dir / "b_export.tar"
            rf.pack_flowhmr_archive(out_tar, out_dir, [current_npz, old_tar, out_tar])
            with tarfile.open(out_tar, "r") as tf:
                self.assertEqual(tf.getnames(), ["a_base_static.npz"])

    def test_splice_videos_node_delegates_to_cli(self):
        with tempfile.TemporaryDirectory() as td:
            od = Path(td)

            def _fake_cli(cmd, label=""):
                meta_idx = cmd.index("--out-meta") + 1
                Path(cmd[meta_idx]).write_text('{"actual_frames": 97, "seam_frame_indices": [57]}\n', encoding="utf-8")
                return "OK"

            with (
                mock.patch("comfyui_nodes.nodes.release_comfy_vram") as m_vram,
                mock.patch("comfyui_nodes.nodes.run_cli", side_effect=_fake_cli) as m_cli,
            ):
                node = BYOMocapSpliceVideos()
                out_mp4, n_frames, meta_json = node.splice_videos(
                    "/tmp/s1.mp4", "/tmp/s2.mp4", str(od), "leap", 1, 15, video_3="/tmp/s3.mp4"
                )
                m_vram.assert_called_once()
                cmd = m_cli.call_args[0][0]
                self.assertTrue(Path(cmd[1]).as_posix().endswith("scripts/local/splice_video_segments.py"))
                self.assertTrue(any(x.endswith("s3.mp4") for x in cmd))
                self.assertIn("--drop-seam-frames", cmd)
                self.assertTrue(out_mp4.endswith("leap_720p_spliced.mp4"))
                self.assertEqual(n_frames, 97)
                self.assertEqual(json.loads(meta_json)["seam_frame_indices"], [57])

    def test_splice_video_segments_real_ffmpeg_frame_accuracy(self):
        import importlib.util
        try:
            import numpy as np
            import imageio.v3 as iio
        except ImportError:
            self.skipTest("numpy/imageio not installed in bare python")

        spec = importlib.util.spec_from_file_location(
            "splice_video_segments", REPO_ROOT / "scripts/local/splice_video_segments.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        try:
            mod.resolve_ffmpeg_binaries()
        except RuntimeError:
            self.skipTest("ffmpeg unavailable")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # S1: 10 frames (last frame color = 100); S2: 8 frames (first frame duplicate = 100, rest = 200)
            s1_frames = np.full((10, 64, 64, 3), 50, dtype=np.uint8)
            s1_frames[-1] = 100
            s2_frames = np.full((8, 64, 64, 3), 200, dtype=np.uint8)
            s2_frames[0] = 100
            s1 = td_p / "s1.mp4"
            s2 = td_p / "s2.mp4"
            out = td_p / "spliced.mp4"
            iio.imwrite(str(s1), s1_frames, fps=24)
            iio.imwrite(str(s2), s2_frames, fps=24)

            meta = mod.splice_videos([s1, s2], out, drop_seam_frames=1, crf=15)
            self.assertEqual(meta["input_frames"], [10, 8])
            self.assertEqual(meta["expected_frames"], 17)
            self.assertEqual(meta["actual_frames"], 17)
            self.assertEqual(meta["seam_frame_indices"], [10])
            decoded = list(iio.imiter(str(out)))
            self.assertEqual(len(decoded), 17)
            # Frame 9 is seam boundary (~100); frame 10 must jump immediately to S2 (~200), NOT duplicate ~100!
            self.assertLess(abs(float(decoded[9].mean()) - 100.0), 15.0)
            self.assertLess(abs(float(decoded[10].mean()) - 200.0), 15.0)

    def test_splice_video_segments_stdlib_filtergraph_and_edge_cases(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "splice_video_segments", REPO_ROOT / "scripts/local/splice_video_segments.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # ffprobe parser edge cases ("0/0", "N/A")
        self.assertAlmostEqual(mod._parse_ffprobe_fps("0/0", "24000/1000"), 24.0)
        self.assertAlmostEqual(mod._parse_ffprobe_fps("N/A", "0/0", default=16.0), 16.0)
        self.assertEqual(mod._parse_positive_int("N/A", "73"), 73)
        self.assertEqual(mod._parse_positive_int("N/A", None), 0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            s1 = td_p / "s1.mp4"
            s2 = td_p / "s2.mp4"
            out = td_p / "out.mp4"
            s1.write_bytes(b"fake1")
            s2.write_bytes(b"fake2")

            # Validation errors
            with self.assertRaises(ValueError):
                mod.splice_videos([s1], out)
            with self.assertRaises(ValueError):
                mod.splice_videos([s1, s2], out, drop_seam_frames=-1)
            with self.assertRaises(FileNotFoundError):
                mod.splice_videos([s1, td_p / "missing.mp4"], out)

            # Mismatched resolution adds scale + setsar=1; drop_seam_frames=0 omits trim
            captured_cmds: list[list[str]] = []

            def _fake_run(cmd, **_kw):
                captured_cmds.append(cmd)
                out.write_bytes(b"spliced")
                return mock.Mock(returncode=0, stderr="")

            probe_seq = [
                {"width": 1280, "height": 704, "fps": 24.0, "frames": 57},
                {"width": 1280, "height": 720, "fps": 24.0, "frames": 41},
                {"width": 1280, "height": 704, "fps": 24.0, "frames": 98},
            ]
            with (
                mock.patch.object(mod, "resolve_ffmpeg_binaries", return_value=("/usr/bin/ffmpeg", "/usr/bin/ffprobe")),
                mock.patch.object(mod, "probe_video_info", side_effect=probe_seq),
                mock.patch.object(mod.subprocess, "run", side_effect=_fake_run),
            ):
                meta = mod.splice_videos([s1, s2], out, drop_seam_frames=0)
                self.assertEqual(meta["expected_frames"], 98)
                self.assertEqual(meta["actual_frames"], 98)
                fc = captured_cmds[-1][captured_cmds[-1].index("-filter_complex") + 1]
                self.assertNotIn("trim=start_frame=", fc)
                self.assertIn("scale=1280:704:flags=lanczos", fc)
                self.assertEqual(fc.count("setsar=1"), 2)

            # FPS mismatch without --fps raises ValueError
            with (
                mock.patch.object(mod, "resolve_ffmpeg_binaries", return_value=("/usr/bin/ffmpeg", "/usr/bin/ffprobe")),
                mock.patch.object(
                    mod,
                    "probe_video_info",
                    side_effect=[
                        {"width": 1280, "height": 704, "fps": 24.0, "frames": 57},
                        {"width": 1280, "height": 704, "fps": 16.0, "frames": 41},
                    ],
                ),
            ):
                with self.assertRaises(ValueError):
                    mod.splice_videos([s1, s2], out, drop_seam_frames=1)

            # Segment too short to drop seam frames raises ValueError
            with (
                mock.patch.object(mod, "resolve_ffmpeg_binaries", return_value=("/usr/bin/ffmpeg", "/usr/bin/ffprobe")),
                mock.patch.object(
                    mod,
                    "probe_video_info",
                    side_effect=[
                        {"width": 1280, "height": 704, "fps": 24.0, "frames": 10},
                        {"width": 1280, "height": 704, "fps": 24.0, "frames": 1},
                    ],
                ),
            ):
                with self.assertRaises(ValueError):
                    mod.splice_videos([s1, s2], out, drop_seam_frames=1)

            # Non-zero ffmpeg exit raises RuntimeError
            with (
                mock.patch.object(mod, "resolve_ffmpeg_binaries", return_value=("/usr/bin/ffmpeg", "/usr/bin/ffprobe")),
                mock.patch.object(
                    mod,
                    "probe_video_info",
                    side_effect=[
                        {"width": 1280, "height": 704, "fps": 24.0, "frames": 10},
                        {"width": 1280, "height": 704, "fps": 24.0, "frames": 8},
                    ],
                ),
                mock.patch.object(mod.subprocess, "run", return_value=mock.Mock(returncode=1, stderr="boom")),
            ):
                with self.assertRaises(RuntimeError):
                    mod.splice_videos([s1, s2], out, drop_seam_frames=1)

            # BYOMocapSpliceVideos rejects <2 non-empty segments
            with mock.patch("comfyui_nodes.nodes.release_comfy_vram"):
                with self.assertRaises(ValueError):
                    BYOMocapSpliceVideos().splice_videos("/tmp/s1.mp4", "", str(td_p), "bad", 1, 15)

    def test_e2e_verify_mode_defaults(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "run_comfyui_e2e_verify", REPO_ROOT / "scripts/colab/run_comfyui_e2e_verify.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.assertEqual(
            mod.resolve_mode_defaults("single_i2v", None, None, None),
            ("staff_light_thrust", 73, "e2e_thrust"),
        )
        self.assertEqual(
            mod.resolve_mode_defaults("flf2v_2stage", None, None, None),
            ("staff_skill_leap_slam", 57, "e2e_leap_slam"),
        )
        self.assertEqual(
            mod.resolve_mode_defaults("flf2v_2stage", "custom_act", 49, "my_tag"),
            ("custom_act", 49, "my_tag"),
        )

    def test_retarget_npz_override_clears_clip_frame_bounds(self):
        src = (REPO_ROOT / "scripts/local/retarget_coupled_ik.py").read_text(encoding="utf-8")
        self.assertIn('for key in ("f_start", "f_end", "t_start", "t_end"):', src)
        self.assertIn("c.pop(key, None)", src)

    def test_minimax_h3_ensure_comfy_server_uses_comfy_python(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "run_minimax_h3_video", REPO_ROOT / "scripts/colab/run_minimax_h3_video.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        fake_proc = mock.Mock()
        fake_proc.poll.return_value = None
        calls = {"n": 0}

        def _fake_http(_url, timeout=3):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("not running yet")
            return {"system": "ok"}

        test_port = 18188
        log_p = Path(tempfile.gettempdir()) / f"comfy_h3_{test_port}.log"
        try:
            with (
                tempfile.TemporaryDirectory() as td,
                mock.patch.object(mod, "http_json", side_effect=_fake_http),
                mock.patch.object(mod.subprocess, "Popen", return_value=fake_proc) as m_pop,
                mock.patch.object(mod.time, "sleep"),
            ):
                proc = mod.ensure_comfy_server(Path(td), test_port, 24000, comfy_python="./comfy-venv/bin/python")
                self.assertIs(proc, fake_proc)
                cmd = m_pop.call_args[0][0]
                self.assertEqual(cmd[0], str(Path("./comfy-venv/bin/python").resolve()))
                self.assertIn("--fast-disk", cmd)
                self.assertIn("--cache-none", cmd)
        finally:
            log_p.unlink(missing_ok=True)

    def test_run_cli_sanitizes_colab_mplbackend(self):
        import io
        from comfyui_nodes.common import run_cli

        captured_env: dict[str, str] = {}

        class _FakeProc:
            def __init__(self, _cmd, **kwargs):
                captured_env.update(kwargs.get("env", {}))
                self.stdout = io.StringIO("ok\n")

            def wait(self):
                return 0

        with (
            mock.patch.dict("os.environ", {"MPLBACKEND": "module://matplotlib_inline.backend_inline"}),
            mock.patch("comfyui_nodes.common.subprocess.Popen", side_effect=_FakeProc),
        ):
            run_cli(["echo", "hi"], label="test")
            self.assertEqual(captured_env.get("MPLBACKEND"), "Agg")

        captured_env.clear()
        with (
            mock.patch.dict("os.environ", {"MPLBACKEND": "TkAgg"}),
            mock.patch("comfyui_nodes.common.subprocess.Popen", side_effect=_FakeProc),
        ):
            run_cli(["echo", "hi"], label="test")
            self.assertEqual(captured_env.get("MPLBACKEND"), "TkAgg")

    def test_cache_models_ensure_huggingface_hub_uses_uv_and_skips_when_present(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "cache_models_to_drive", REPO_ROOT / "scripts/colab/cache_models_to_drive.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Already installed -> no subprocess call
        with (
            mock.patch.object(mod.importlib.util, "find_spec", return_value=object()),
            mock.patch.object(mod, "run") as m_run,
        ):
            mod.ensure_huggingface_hub()
            m_run.assert_not_called()

        # Missing + uv present -> uses `uv pip install --python <sys.executable>`
        with (
            mock.patch.object(mod.importlib.util, "find_spec", return_value=None),
            mock.patch.object(mod.shutil, "which", return_value="/usr/local/bin/uv"),
            mock.patch.object(mod, "run") as m_run,
        ):
            mod.ensure_huggingface_hub()
            cmd = m_run.call_args[0][0]
            self.assertEqual(cmd[:5], ["/usr/local/bin/uv", "pip", "install", "--python", sys.executable])

    def test_resolve_blender_exe_supports_env_and_windows_default_paths(self):
        from comfyui_nodes import common as cmod

        with tempfile.TemporaryDirectory() as td:
            fake_prog = Path(td)
            win_bl_52 = fake_prog / "Blender Foundation" / "Blender 5.2" / "blender.exe"
            win_bl_510 = fake_prog / "Blender Foundation" / "Blender 5.10" / "blender.exe"
            win_bl_52.parent.mkdir(parents=True)
            win_bl_510.parent.mkdir(parents=True)
            win_bl_52.write_bytes(b"")
            win_bl_510.write_bytes(b"")

            with (
                mock.patch.dict(
                    "os.environ",
                    {"BLENDER_BIN": "", "ProgramFiles": str(fake_prog), "ProgramW6432": str(fake_prog)},
                    clear=False,
                ),
                mock.patch.object(cmod.shutil, "which", return_value=None),
                mock.patch.object(cmod.sys, "platform", "win32"),
            ):
                # Avoid matching macOS /Applications/Blender.app on developer hosts
                real_is_file = Path.is_file

                def _is_file_win(p: Path) -> bool:
                    if str(p).startswith(("/content/", "/Applications/")):
                        return False
                    return real_is_file(p)

                with mock.patch.object(Path, "is_file", autospec=True, side_effect=_is_file_win):
                    # Numeric version sorting must prefer 5.10 over 5.2 (and deduplicate ProgramFiles/ProgramW6432)
                    cands = cmod._windows_blender_candidates()
                    self.assertEqual(cands, [win_bl_510, win_bl_52])
                    self.assertEqual(Path(cmod.resolve_blender_exe("")), win_bl_510)

            with mock.patch.dict("os.environ", {"BLENDER_BIN": str(win_bl_52)}, clear=False):
                self.assertEqual(Path(cmod.resolve_blender_exe("")), win_bl_52)
            with mock.patch.dict("os.environ", {"BLENDER_BIN": "~/custom_blender"}, clear=False):
                self.assertEqual(Path(cmod.resolve_blender_exe("")), Path("~/custom_blender").expanduser())

    def test_extract3d_node_delegates_to_run_extract_cli_and_workflow_valid(self):
        wf_path = REPO_ROOT / "workflows/comfyui/byomocap_gem_soma_extract.json"
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        self.assertEqual(wf["110"]["class_type"], "BYOMocapExtract3D")
        self.assertEqual(wf["110"]["inputs"]["backend"], "gem_soma")
        self.assertTrue(wf["110"]["inputs"]["commercial_only"])
        self.assertEqual(wf["110"]["inputs"]["postprocess"], "on")
        self.assertEqual(wf["120"]["class_type"], "BYOMocapBlenderCoupledIK")

        with tempfile.TemporaryDirectory() as td:
            od = Path(td)
            meta_file = od / "demo_gem_soma_meta.json"
            meta_file.write_text('{"T": 91, "fps": 30.0}\n', encoding="utf-8")
            result_payload = {
                "backend": "gem_soma",
                "license_tier": "commercial_clean",
                "canonical_npz": str(od / "demo_gem_soma_canonical_v3.npz"),
                "native_sidecar_path": str(od / "demo_gem_soma_raw.npz"),
                "meta_json_path": str(meta_file),
            }
            # REV-1 regression: realistic merged stdout+stderr containing multiple earlier JSON objects
            noisy_stdout = (
                '[SOMA-COORD-CHECK] {"hips_xyz": [0.0, 0.0, 0.0]}\n'
                '[GEM-SOMA-OK] demo.npz | {"T": 91}\n'
                + json.dumps(result_payload, indent=2)
                + "\n"
            )

            def _fake_cli_with_result_json(cmd, label=""):
                rj = Path(cmd[cmd.index("--result-json") + 1])
                rj.write_text(json.dumps(result_payload), encoding="utf-8")
                return noisy_stdout

            with (
                mock.patch("comfyui_nodes.nodes.release_comfy_vram") as m_vram,
                mock.patch("comfyui_nodes.nodes.run_cli", side_effect=_fake_cli_with_result_json) as m_cli,
            ):
                node = BYOMocapExtract3D()
                canon, sidecar, tier, tele = node.run_extract(
                    video_path="showcase/videos/input_thrust_1080p.mp4",
                    tag="demo",
                    backend="gem_soma",
                    commercial_only=True,
                    camera_mode="static",
                    postprocess="auto",
                    out_dir=str(od),
                    python_exe="/custom/py",
                    dry_run=False,
                    free_comfy_vram=True,
                )
                m_vram.assert_called_once()
                cmd = m_cli.call_args[0][0]
                self.assertEqual(cmd[0], "/custom/py")
                self.assertTrue(Path(cmd[1]).as_posix().endswith("scripts/local/run_extract.py"))
                self.assertIn("--commercial-only", cmd)
                self.assertIn("--result-json", cmd)
                # REV-5: postprocess="auto" must NOT emit --postprocess/--no-postprocess
                self.assertNotIn("--postprocess", cmd)
                self.assertNotIn("--no-postprocess", cmd)
                self.assertTrue(canon.endswith("demo_gem_soma_canonical_v3.npz"))
                self.assertTrue(sidecar.endswith("demo_gem_soma_raw.npz"))
                self.assertEqual(tier, "commercial_clean")
                self.assertEqual(json.loads(tele)["meta"]["T"], 91)

            # REV-1 fallback: trailing JSON scanner still succeeds on multi-JSON noisy output if file absent
            with (
                mock.patch("comfyui_nodes.nodes.release_comfy_vram"),
                mock.patch("comfyui_nodes.nodes.run_cli", return_value=noisy_stdout),
            ):
                canon2, _, tier2, _ = BYOMocapExtract3D().run_extract(
                    video_path="showcase/videos/input_thrust_1080p.mp4",
                    tag="demo2",
                    backend="gem_soma",
                    commercial_only=True,
                    camera_mode="static",
                    postprocess="on",
                    out_dir=str(od),
                    dry_run=True,
                )
                self.assertTrue(canon2.endswith("demo_gem_soma_canonical_v3.npz"))
                self.assertEqual(tier2, "commercial_clean")

            # REV-1 fail-closed: unparseable output without result JSON must raise RuntimeError
            with (
                mock.patch("comfyui_nodes.nodes.release_comfy_vram"),
                mock.patch("comfyui_nodes.nodes.run_cli", return_value='[SOMA-COORD-CHECK] {"hips": [0,0,0]}\n'),
            ):
                with self.assertRaises(RuntimeError):
                    BYOMocapExtract3D().run_extract(
                        video_path="showcase/videos/input_thrust_1080p.mp4",
                        tag="demo_fail",
                        backend="gem_soma",
                        commercial_only=True,
                        camera_mode="static",
                        postprocess="auto",
                        out_dir=str(od),
                        dry_run=True,
                    )

    def test_cache_models_to_drive_backend_cli_options(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "cache_models_to_drive_cli", REPO_ROOT / "scripts/colab/cache_models_to_drive.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        ap = mod.build_arg_parser()
        self.assertEqual(ap.parse_args([]).backend, "flowhmr")
        self.assertEqual(ap.parse_args(["--backend", "gem_soma"]).backend, "gem_soma")
        self.assertEqual(ap.parse_args(["--backend", "all"]).backend, "all")
        # Persistent user ~/.hf_token must NEVER be treated as ephemeral
        self.assertFalse(mod._is_ephemeral_secret_path(Path.home() / ".hf_token", Path("/tmp/stage")))
        self.assertTrue(mod._is_ephemeral_secret_path(Path("/content/.hf_token"), Path("/tmp/stage")))
        self.assertNotIn("rclone_remote", BYOMocapFlowHMR.INPUT_TYPES()["optional"])


if __name__ == "__main__":
    unittest.main()
