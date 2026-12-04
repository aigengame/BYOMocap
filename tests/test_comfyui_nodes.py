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

import comfyui_nodes  # noqa: E402
from comfyui_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402
from comfyui_nodes.nodes import (  # noqa: E402
    BYOMocapBlenderCoupledIK,
    BYOMocapFlowHMR,
    BYOMocapFuseBodyHands,
    BYOMocapSaveVideo,
    BYOMocapSpanSR,
    BYOMocapWiLoRHands,
)


class TestComfyUINodeRegistry(unittest.TestCase):
    def test_expected_nodes_registered(self):
        expected = {
            "BYOMocapSaveVideo",
            "BYOMocapSpanSR",
            "BYOMocapFlowHMR",
            "BYOMocapWiLoRHands",
            "BYOMocapFuseBodyHands",
            "BYOMocapBlenderCoupledIK",
        }
        self.assertEqual(set(NODE_CLASS_MAPPINGS.keys()), expected)
        self.assertEqual(set(NODE_DISPLAY_NAME_MAPPINGS.keys()), expected)

    def test_comfyui_node_schema_attributes(self):
        for name, cls in NODE_CLASS_MAPPINGS.items():
            inp = cls.INPUT_TYPES()
            self.assertIn("required", inp, f"{name} missing required INPUT_TYPES")
            self.assertTrue(hasattr(cls, "RETURN_TYPES"))
            self.assertTrue(hasattr(cls, "RETURN_NAMES"))
            self.assertEqual(len(cls.RETURN_TYPES), len(cls.RETURN_NAMES), name)
            self.assertTrue(hasattr(cls, cls.FUNCTION), f"{name} missing FUNCTION {cls.FUNCTION}")
            self.assertTrue(cls.CATEGORY.startswith("BYOMocap/"), name)


class TestThinWrapperDelegation(unittest.TestCase):
    def test_flowhmr_node_releases_vram_and_calls_cli(self):
        with tempfile.TemporaryDirectory() as td:
            od = Path(td)
            (od / "demo_flowhmr_meta.json").write_text('{"T": 73}\n')
            (od / "demo_flowhmr_latest_static_fk.npz").write_bytes(b"")
            with (
                mock.patch("comfyui_nodes.nodes.release_comfy_vram") as m_vram,
                mock.patch("comfyui_nodes.nodes.run_cli", return_value="OK") as m_cli,
            ):
                node = BYOMocapFlowHMR()
                fk, latest, meta = node.run_flowhmr(
                    video_path="showcase/videos/input_thrust_1080p.mp4",
                    tag="demo",
                    also_latest=True,
                    out_dir=str(od),
                    smplh_npz="/tmp/model.npz",
                    python_exe="/custom/python",
                    free_comfy_vram=True,
                )
                m_vram.assert_called_once()
                cmd = m_cli.call_args[0][0]
                self.assertEqual(cmd[0], "/custom/python")
                self.assertTrue(cmd[1].endswith("scripts/colab/run_flowhmr_extract.py"))
                self.assertIn("--also-latest", cmd)
                self.assertIn("--smplh-npz", cmd)
                self.assertTrue(fk.endswith("demo_flowhmr_base_static_fk.npz"))
                self.assertTrue(latest.endswith("demo_flowhmr_latest_static_fk.npz"))
                self.assertEqual(json.loads(meta), {"T": 73})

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
                self.assertTrue(cmd[1].endswith("scripts/local/extract_wilor_hands.py"))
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
                self.assertTrue(cmd[1].endswith("scripts/local/fuse_body_hands.py"))
                self.assertTrue(out_npz.endswith("demo_fullbody.npz"))
                self.assertEqual(log, "FUSED OK")

    def test_blender_node_auto_rig_and_npz_override(self):
        with tempfile.TemporaryDirectory() as td:
            od = Path(td)
            eval_dir = od / "eval"
            eval_dir.mkdir(parents=True)
            (eval_dir / "demo_staff_light_thrust_scorecard.json").write_text('{"OVERALL_HARD_PASS": true}')
            with mock.patch("comfyui_nodes.nodes.run_cli", return_value="OK") as m_cli:
                node = BYOMocapBlenderCoupledIK()
                m_glb, a_glb, b_out, qa = node.run_retarget(
                    fullbody_npz="/tmp/demo_fullbody.npz",
                    rig_profile="configs/rig_profiles/biped_arp_staff.json",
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
                self.assertTrue(any(x.endswith("retarget_coupled_ik.py") for x in cmd_ret))
                self.assertIn("--npz-override", cmd_ret)
                self.assertIn("--action-filter", cmd_ret)
                self.assertTrue(m_glb.endswith("character_model.glb"))
                self.assertTrue(a_glb.endswith("character_anims.glb"))
                self.assertTrue(b_out.endswith("demo_animated.blend"))
                self.assertEqual(json.loads(qa), {"OVERALL_HARD_PASS": True})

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
                self.assertTrue(cmd[1].endswith("scripts/colab/run_span_sr_1080p.py"))
                self.assertTrue(out[0].endswith("demo_1080p.mp4"))


if __name__ == "__main__":
    unittest.main()
