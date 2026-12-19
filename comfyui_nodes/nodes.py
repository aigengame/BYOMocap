"""ComfyUI Custom Nodes wrapping BYOMocap's standalone CLI scripts.

Architecture:
  - Thin subprocess wrappers around `scripts/colab/*.py` and `scripts/local/*.py`
    (zero duplicated CV/IK logic — CLI remains the single source of truth).
  - Automatic `release_comfy_vram()` before GPU-heavy extraction stages so a single
    24 GB L4 (or 16 GB GPU) can run 33B MiniMax-H3 -> SPAN -> FlowHMR -> WiLoR -> Blender.
  - Optional `python_exe` / `blender_exe` inputs allow isolated virtual environments.
"""
from __future__ import annotations

import json
import ntpath
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .common import (
    REPO_ROOT,
    UINT8_MAX_F,
    load_image_tensor,
    release_comfy_vram,
    resolve_blender_exe,
    resolve_python_exe,
    resolve_repo_path,
    run_cli,
)

_SCRIPTS_LOCAL_DIR = str(REPO_ROOT / "scripts" / "local")
if _SCRIPTS_LOCAL_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_LOCAL_DIR)

import contract_schemas as cs  # noqa: E402

UINT8_MAX_I = 255
FFMPEG_STDERR_TAIL_CHARS = 1000
CLI_OUTPUT_TAIL_CHARS = 1200


class BYOMocapSaveVideo:
    """Encode a ComfyUI IMAGE batch (e.g. from VAEDecode before BYOMocapSpanSR) to H.264 MP4 and flush ComfyUI RAM/VRAM."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "output_dir": ("STRING", {"default": "outputs/byomocap_comfy"}),
                "filename_prefix": ("STRING", {"default": "clip_720p"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5}),
                "crf": ("INT", {"default": 15, "min": 0, "max": 35}),
            },
            "optional": {
                "free_comfy_vram": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("video_path", "frame_count")
    FUNCTION = "save_video"
    OUTPUT_NODE = True
    CATEGORY = "BYOMocap/Video"

    def save_video(
        self,
        images,
        output_dir: str,
        filename_prefix: str,
        fps: float,
        crf: int,
        free_comfy_vram: bool = True,
    ):
        import numpy as np

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required in PATH to encode MP4")

        out_dir = Path(output_dir).expanduser()
        if not out_dir.is_absolute():
            out_dir = REPO_ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = (out_dir / f"{filename_prefix}.mp4").resolve()

        arr = images.detach().cpu().numpy() if hasattr(images, "detach") else np.asarray(images)
        if arr.ndim == 3:
            arr = arr[None, ...]
        arr_u8 = np.clip(np.round(arr * UINT8_MAX_F), 0, UINT8_MAX_I).astype(np.uint8)
        n_frames, h, w = arr_u8.shape[:3]
        # Ensure even dimensions for yuv420p
        if w % 2 != 0:
            arr_u8 = arr_u8[:, :, : w - 1, :]
            w -= 1
        if h % 2 != 0:
            arr_u8 = arr_u8[:, : h - 1, :, :]
            h -= 1
        if n_frames <= 0 or w < 2 or h < 2:
            raise ValueError(f"Invalid video tensor shape after even-dimension crop: ({n_frames}, {h}, {w})")

        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
            "-r", f"{float(fps):.6f}", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", str(int(crf)), "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(n_frames):
                proc.stdin.write(arr_u8[i, :, :, :3].tobytes())
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0 or not out_mp4.exists():
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {err[-FFMPEG_STDERR_TAIL_CHARS:]}")
        del arr, arr_u8
        if free_comfy_vram:
            release_comfy_vram()
        print(f"[BYOMocapSaveVideo] Wrote {out_mp4} ({n_frames}f {w}x{h} @ {fps:.2f}fps)", flush=True)
        return (str(out_mp4), int(n_frames))


class BYOMocapSpliceVideos:
    """Pattern B bridge: Frame-accurately splice 2–4 FLF2V video segments with seam deduplication."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_1": ("STRING", {"default": ""}),
                "video_2": ("STRING", {"default": ""}),
                "out_dir": ("STRING", {"default": "outputs/byomocap_comfy/video"}),
                "tag": ("STRING", {"default": "clip_spliced"}),
                "drop_seam_frames": ("INT", {"default": 1, "min": 0, "max": 16}),
                "crf": ("INT", {"default": 15, "min": 0, "max": 35}),
            },
            "optional": {
                "video_3": ("STRING", {"default": ""}),
                "video_4": ("STRING", {"default": ""}),
                "python_exe": ("STRING", {"default": ""}),
                "free_comfy_vram": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("spliced_video_path", "total_frames", "splice_meta_json")
    FUNCTION = "splice_videos"
    OUTPUT_NODE = True
    CATEGORY = "BYOMocap/Video"

    def splice_videos(
        self,
        video_1: str,
        video_2: str,
        out_dir: str,
        tag: str,
        drop_seam_frames: int,
        crf: int,
        video_3: str = "",
        video_4: str = "",
        python_exe: str = "",
        free_comfy_vram: bool = True,
    ):
        if free_comfy_vram:
            release_comfy_vram()

        segs = [resolve_repo_path(v) for v in (video_1, video_2, video_3, video_4) if v and v.strip()]
        if len(segs) < 2:
            raise ValueError("BYOMocapSpliceVideos requires at least video_1 and video_2.")

        od = Path(out_dir).expanduser()
        if not od.is_absolute():
            od = REPO_ROOT / od
        od.mkdir(parents=True, exist_ok=True)
        out_mp4 = (od / f"{tag}_720p_spliced.mp4").resolve()
        meta_path = (od / f"{tag}_splice_meta.json").resolve()

        script = str(REPO_ROOT / "scripts/local/splice_video_segments.py")
        cmd = [
            resolve_python_exe(python_exe),
            script,
            "--videos", *segs,
            "--out", str(out_mp4),
            "--drop-seam-frames", str(int(drop_seam_frames)),
            "--crf", str(int(crf)),
            "--out-meta", str(meta_path),
        ]
        run_cli(cmd, label="BYOMocapSpliceVideos")

        meta_text = meta_path.read_text(encoding="utf-8") if meta_path.exists() else "{}"
        meta_obj = json.loads(meta_text) if meta_text.strip() else {}
        total_frames = int(meta_obj.get("actual_frames", 0))
        return (str(out_mp4), total_frames, meta_text)


class BYOMocapSpanSR:
    """Step 3 (CLI-parity): Zero-hallucination 1080p 2xNomosUni SPAN super-resolution on an MP4 path."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"default": ""}),
                "out_dir": ("STRING", {"default": "outputs/byomocap_comfy"}),
                "tag": ("STRING", {"default": "clip"}),
                "target_width": ("INT", {"default": 1920, "min": 256, "max": 3840}),
                "target_height": ("INT", {"default": 1080, "min": 256, "max": 2160}),
                "crf": ("INT", {"default": 15, "min": 0, "max": 35}),
            },
            "optional": {
                "model_path": ("STRING", {"default": ""}),
                "python_exe": ("STRING", {"default": ""}),
                "free_comfy_vram": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_1080p_path",)
    FUNCTION = "run_span_sr"
    CATEGORY = "BYOMocap/Video"

    def run_span_sr(
        self,
        video_path: str,
        out_dir: str,
        tag: str,
        target_width: int,
        target_height: int,
        crf: int,
        model_path: str = "",
        python_exe: str = "",
        free_comfy_vram: bool = True,
    ):
        if free_comfy_vram:
            release_comfy_vram()
        vid = resolve_repo_path(video_path)
        od = Path(out_dir).expanduser()
        if not od.is_absolute():
            od = REPO_ROOT / od
        od.mkdir(parents=True, exist_ok=True)
        out_mp4 = (od / f"{tag}_1080p.mp4").resolve()

        script = str(REPO_ROOT / "scripts/colab/run_span_sr_1080p.py")
        cmd = [
            resolve_python_exe(python_exe),
            script,
            "--video", vid,
            "--out", str(out_mp4),
            "--target-width", str(int(target_width)),
            "--target-height", str(int(target_height)),
            "--crf", str(int(crf)),
        ]
        if model_path.strip():
            cmd.extend(["--model", resolve_repo_path(model_path)])
        else:
            comfy_span = REPO_ROOT.parent.parent / "models/upscale_models/2xNomosUni_span_multijpg_ldl.safetensors"
            if comfy_span.exists():
                cmd.extend(["--model", str(comfy_span.resolve())])

        run_cli(cmd, label="BYOMocapSpanSR")
        return (str(out_mp4),)


class BYOMocapFlowHMR:
    """Step 4: Full-body 3D motion recovery via FlowHMR (`--checkpoint base|rl_smooth|both`)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"default": ""}),
                "tag": ("STRING", {"default": "clip"}),
                "checkpoint": (list(cs.VALID_FLOWHMR_CHECKPOINTS), {"default": cs.DEFAULT_FLOWHMR_CHECKPOINT}),
                "out_dir": ("STRING", {"default": "outputs/byomocap_comfy/flowhmr"}),
            },
            "optional": {
                "work_dir": ("STRING", {"default": ""}),
                "smplh_npz": ("STRING", {"default": ""}),
                "drive_root": ("STRING", {"default": ""}),
                "rclone_remote": ("STRING", {"default": ""}),
                "python_exe": ("STRING", {"default": ""}),
                "free_comfy_vram": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("flowhmr_fk_npz", "flowhmr_rl_smooth_fk_npz", "meta_json")
    FUNCTION = "run_flowhmr"
    CATEGORY = "BYOMocap/3D Recovery"

    def run_flowhmr(
        self,
        video_path: str,
        tag: str,
        checkpoint: str,
        out_dir: str,
        work_dir: str = "",
        smplh_npz: str = "",
        drive_root: str = "",
        rclone_remote: str = "",
        python_exe: str = "",
        free_comfy_vram: bool = True,
    ):
        primary_variant = cs.resolve_flowhmr_primary_variant(checkpoint)
        if free_comfy_vram:
            release_comfy_vram()

        vid = resolve_repo_path(video_path)
        od = Path(out_dir).expanduser()
        if not od.is_absolute():
            od = REPO_ROOT / od
        od.mkdir(parents=True, exist_ok=True)
        out_tar = (od / f"{tag}_flowhmr_export.tar").resolve()

        script = str(REPO_ROOT / "scripts/colab/run_flowhmr_extract.py")
        cmd = [
            resolve_python_exe(python_exe),
            script,
            "--video", vid,
            "--tag", tag,
            "--checkpoint", checkpoint,
            "--out-dir", str(od.resolve()),
            "--out-tar", str(out_tar),
        ]
        if work_dir.strip():
            cmd.extend(["--work-dir", resolve_repo_path(work_dir)])
        if smplh_npz.strip():
            cmd.extend(["--smplh-npz", resolve_repo_path(smplh_npz)])
        if drive_root.strip():
            cmd.extend(["--drive-root", resolve_repo_path(drive_root)])
        if rclone_remote.strip():
            cmd.extend(["--remote", rclone_remote.strip()])

        run_cli(cmd, label="BYOMocapFlowHMR")

        primary_fk = (od / f"{tag}_flowhmr_{primary_variant}_static_fk.npz").resolve()
        rl_smooth_fk = (od / f"{tag}_flowhmr_rl_smooth_static_fk.npz").resolve()
        meta_path = (od / f"{tag}_flowhmr_meta.json").resolve()
        meta_text = meta_path.read_text(encoding="utf-8") if meta_path.exists() else "{}"
        return (
            str(primary_fk),
            str(rl_smooth_fk) if (checkpoint in ("rl_smooth", "both") and rl_smooth_fk.exists()) else "",
            meta_text,
        )


class BYOMocapWiLoRHands:
    """Step 5: High-recall hand pose extraction via WiLoR-mini (1280 + 3D Wrist ROI)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"default": ""}),
                "body_fk_npz": ("STRING", {"default": ""}),
                "tag": ("STRING", {"default": "clip"}),
                "out_dir": ("STRING", {"default": "outputs/byomocap_comfy/wilor"}),
                "det_imgsz_max": ("INT", {"default": 1280, "min": 640, "max": 1920}),
                "wrist_roi": (["fallback", "always", "off"], {"default": "fallback"}),
            },
            "optional": {
                "config_path": ("STRING", {"default": ""}),
                "python_exe": ("STRING", {"default": ""}),
                "free_comfy_vram": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("wilor_npz", "qc_image", "qc_path")
    FUNCTION = "run_wilor"
    CATEGORY = "BYOMocap/3D Recovery"

    def run_wilor(
        self,
        video_path: str,
        body_fk_npz: str,
        tag: str,
        out_dir: str,
        det_imgsz_max: int,
        wrist_roi: str,
        config_path: str = "",
        python_exe: str = "",
        free_comfy_vram: bool = True,
    ):
        if free_comfy_vram:
            release_comfy_vram()

        vid = resolve_repo_path(video_path)
        fk = resolve_repo_path(body_fk_npz)
        od = Path(out_dir).expanduser()
        if not od.is_absolute():
            od = REPO_ROOT / od
        od.mkdir(parents=True, exist_ok=True)
        out_npz = (od / f"{tag}_wilor.npz").resolve()
        out_qc = (od / f"{tag}_wilor_qc.png").resolve()

        script = str(REPO_ROOT / "scripts/local/extract_wilor_hands.py")
        cmd = [
            resolve_python_exe(python_exe),
            script,
            "--video", vid,
            "--gvhmr-npz", fk,
            "--out-npz", str(out_npz),
            "--out-qc", str(out_qc),
            "--det-imgsz", "auto",
            "--det-imgsz-max", str(int(det_imgsz_max)),
            "--wrist-roi", wrist_roi,
        ]
        if config_path.strip():
            cmd.extend(["--config", resolve_repo_path(config_path)])

        run_cli(cmd, label="BYOMocapWiLoRHands")
        qc_tensor = load_image_tensor(out_qc)
        return (str(out_npz), qc_tensor, str(out_qc))


class BYOMocapFuseBodyHands:
    """Step 6: Fuse FlowHMR body + WiLoR hands via circular-mean world-yaw alignment."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "flowhmr_fk_npz": ("STRING", {"default": ""}),
                "wilor_npz": ("STRING", {"default": ""}),
                "tag": ("STRING", {"default": "clip"}),
                "out_dir": ("STRING", {"default": "outputs/byomocap_comfy/fused"}),
            },
            "optional": {
                "python_exe": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("fullbody_npz", "fusion_log")
    FUNCTION = "run_fuse"
    CATEGORY = "BYOMocap/3D Recovery"

    def run_fuse(
        self,
        flowhmr_fk_npz: str,
        wilor_npz: str,
        tag: str,
        out_dir: str,
        python_exe: str = "",
    ):
        fk = resolve_repo_path(flowhmr_fk_npz)
        wl = resolve_repo_path(wilor_npz)
        od = Path(out_dir).expanduser()
        if not od.is_absolute():
            od = REPO_ROOT / od
        od.mkdir(parents=True, exist_ok=True)
        out_npz = (od / f"{tag}_fullbody.npz").resolve()

        script = str(REPO_ROOT / "scripts/local/fuse_body_hands.py")
        cmd = [
            resolve_python_exe(python_exe),
            script,
            "--body-npz", fk,
            "--hands-npz", wl,
            "--out-npz", str(out_npz),
        ]
        log_txt = run_cli(cmd, label="BYOMocapFuseBodyHands")
        return (str(out_npz), log_txt.strip())


def _validate_single_glb_name(export_names, key: str, default: str) -> str:
    if export_names is None:
        return default
    if not isinstance(export_names, dict):
        raise ValueError(f"rig_profile['export_names'] must be a dict, got {type(export_names).__name__}")
    raw = export_names.get(key)
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise ValueError(f"rig_profile['export_names'][{key!r}] must be a string, got {type(raw).__name__}")
    name = raw.strip()
    if not name:
        return default
    if Path(name).is_absolute() or ntpath.splitdrive(name)[0] or ":" in name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(
            f"rig_profile['export_names'][{key!r}] must be a single filename without path separators: {raw!r}"
        )
    if not name.lower().endswith(".glb"):
        name = f"{name}.glb"
    return name


def _resolve_profile_export_names(rig_profile_path: str) -> tuple[str, str]:
    p = Path(rig_profile_path)
    if not rig_profile_path or not p.is_file():
        return ("character_model.glb", "character_anims.glb")
    prof = json.loads(p.read_text(encoding="utf-8"))
    export_names = prof.get("export_names")
    return (
        _validate_single_glb_name(export_names, "model", "character_model.glb"),
        _validate_single_glb_name(export_names, "anims", "character_anims.glb"),
    )


class BYOMocapBlenderCoupledIK:
    """Step 7: Headless Blender coupled weapon-hand IK, Motion Quality Gate, and decoupled glTF 2.0 export."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "fullbody_npz": ("STRING", {"default": ""}),
                "rig_profile": ("STRING", {"default": ""}),
                "action_config": ("STRING", {"default": ""}),
                "action_filter": ("STRING", {"default": ""}),
                "tag": ("STRING", {"default": "clip"}),
                "out_dir": ("STRING", {"default": "outputs/byomocap_comfy/export"}),
            },
            "optional": {
                "blend_in": ("STRING", {"default": "AUTO_TEST_RIG"}),
                "blender_exe": ("STRING", {"default": ""}),
                "render_qc": ("BOOLEAN", {"default": False}),
                "plugin_path": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("model_glb_path", "anims_glb_path", "blend_out_path", "qa_scorecard_json")
    FUNCTION = "run_retarget"
    OUTPUT_NODE = True
    CATEGORY = "BYOMocap/Retarget & Export"

    def run_retarget(
        self,
        fullbody_npz: str,
        rig_profile: str,
        action_config: str,
        action_filter: str,
        tag: str,
        out_dir: str,
        blend_in: str = "AUTO_TEST_RIG",
        blender_exe: str = "",
        render_qc: bool = False,
        plugin_path: str = "",
    ):
        resolved_fullbody_npz = resolve_repo_path(fullbody_npz)
        if not resolved_fullbody_npz:
            raise ValueError("BYOMocapBlenderCoupledIK requires a non-empty `fullbody_npz` path.")
        resolved_rig_profile = resolve_repo_path(rig_profile)
        if not resolved_rig_profile:
            raise ValueError("BYOMocapBlenderCoupledIK requires a non-empty `rig_profile` path.")
        resolved_action_config = resolve_repo_path(action_config)
        if not resolved_action_config:
            raise ValueError("BYOMocapBlenderCoupledIK requires a non-empty `action_config` path.")

        blender = resolve_blender_exe(blender_exe)
        od = Path(out_dir).expanduser()
        if not od.is_absolute():
            od = REPO_ROOT / od
        od.mkdir(parents=True, exist_ok=True)

        glb_dir = (od / "glbs").resolve()
        eval_dir = (od / "eval").resolve()
        blend_out = (od / f"{tag}_animated.blend").resolve()

        raw_blend_in = (blend_in or "").strip()
        if not raw_blend_in or raw_blend_in.upper() == "AUTO_TEST_RIG":
            auto_rig = (od / "byomocap_auto_test_rig.blend").resolve()
            gen_script = str(REPO_ROOT / "scripts/local/generate_test_rig.py")
            run_cli(
                [
                    blender,
                    "-b",
                    "--python-exit-code",
                    "1",
                    "--python",
                    gen_script,
                    "--",
                    "--rig-profile",
                    resolved_rig_profile,
                    "--out",
                    str(auto_rig),
                ],
                label="BYOMocapAutoRig",
            )
            resolved_blend_in = str(auto_rig)
        else:
            resolved_blend_in = resolve_repo_path(raw_blend_in)

        retarget_script = str(REPO_ROOT / "scripts/local/retarget_coupled_ik.py")
        cmd = [
            blender, "-b", "--python-exit-code", "1",
            "--python", retarget_script, "--",
            "--blend-in", resolved_blend_in,
            "--rig-profile", resolved_rig_profile,
            "--config", resolved_action_config,
            "--npz-override", resolved_fullbody_npz,
            "--blend-out", str(blend_out),
            "--export-glb-dir", str(glb_dir),
            "--eval-dir", str(eval_dir),
            "--tag", tag,
        ]
        if action_filter.strip():
            af = action_filter.strip()
            cmd.extend(["--action-filter", af])
            for old_sc in eval_dir.glob(f"{tag}_{af}_scorecard.json"):
                old_sc.unlink(missing_ok=True)
        else:
            for old_sc in eval_dir.glob(f"{tag}_*_scorecard.json"):
                old_sc.unlink(missing_ok=True)
        if render_qc:
            cmd.append("--render")
        for raw_plugin in re.split(r"[\n,]+", plugin_path or ""):
            p_clean = raw_plugin.strip()
            if p_clean:
                cmd.extend(["--plugin", resolve_repo_path(p_clean)])

        run_cli(cmd, label="BYOMocapBlenderCoupledIK")

        model_name, anims_name = _resolve_profile_export_names(resolved_rig_profile)
        model_glb = (glb_dir / model_name).resolve()
        anims_glb = (glb_dir / anims_name).resolve()

        sc_pattern = f"{tag}_{action_filter.strip()}_scorecard.json" if action_filter.strip() else f"{tag}_*_scorecard.json"
        scorecards = sorted(eval_dir.glob(sc_pattern))
        qa_payload: dict | list = {}
        if len(scorecards) == 1:
            qa_payload = json.loads(scorecards[0].read_text(encoding="utf-8"))
        elif scorecards:
            qa_payload = [json.loads(p.read_text(encoding="utf-8")) for p in scorecards]
        return (
            str(model_glb),
            str(anims_glb),
            str(blend_out),
            json.dumps(qa_payload, indent=2),
        )


class BYOMocapExtract3D:
    """Unified pluggable Motion Recovery extractor wrapping `scripts/local/run_extract.py`.

    Supports both commercial-clean SMPL-free extraction (`gem_soma`) and research baseline
    (`flowhmr_wilor`) as well as third-party `--plugin` extractors, isolated from ComfyUI's
    Python environment via subprocess + optional `python_exe`.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"default": ""}),
                "tag": ("STRING", {"default": "clip"}),
                "backend": (["gem_soma", "flowhmr_wilor"], {"default": "gem_soma"}),
                "commercial_only": ("BOOLEAN", {"default": True}),
                "camera_mode": (["static", "dynamic"], {"default": "static"}),
                "postprocess": (["auto", "on", "off"], {"default": "auto"}),
                "out_dir": ("STRING", {"default": "outputs/byomocap_comfy/extract"}),
            },
            "optional": {
                "config_path": ("STRING", {"default": ""}),
                "plugin_path": ("STRING", {"default": ""}),
                "custom_backend": ("STRING", {"default": ""}),
                "work_dir": ("STRING", {"default": ""}),
                "python_exe": ("STRING", {"default": ""}),
                "dry_run": ("BOOLEAN", {"default": False}),
                "free_comfy_vram": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("canonical_npz", "native_sidecar_npz", "license_tier", "telemetry_json")
    FUNCTION = "run_extract"
    OUTPUT_NODE = True
    CATEGORY = "BYOMocap/3D Recovery"

    @staticmethod
    def _parse_trailing_json_object(raw_out: str) -> dict | None:
        """Scan backwards for the last valid JSON dict in merged stdout/stderr logs."""
        decoder = json.JSONDecoder()
        pos = len(raw_out)
        while pos > 0:
            idx = raw_out.rfind("{", 0, pos)
            if idx == -1:
                return None
            try:
                obj, _ = decoder.raw_decode(raw_out[idx:])
                if isinstance(obj, dict) and "canonical_npz" in obj:
                    return obj
            except json.JSONDecodeError:
                pass
            pos = idx
        return None

    def run_extract(
        self,
        video_path: str,
        tag: str,
        backend: str,
        commercial_only: bool,
        camera_mode: str,
        postprocess: str,
        out_dir: str,
        config_path: str = "",
        plugin_path: str = "",
        custom_backend: str = "",
        work_dir: str = "",
        python_exe: str = "",
        dry_run: bool = False,
        free_comfy_vram: bool = True,
    ):
        if free_comfy_vram and not dry_run:
            release_comfy_vram()

        od = Path(out_dir).expanduser()
        if not od.is_absolute():
            od = REPO_ROOT / od
        od.mkdir(parents=True, exist_ok=True)

        selected_backend = custom_backend.strip() or backend
        result_json_path = (od / f"{tag}_extract_result.json").resolve()
        result_json_path.unlink(missing_ok=True)

        py = resolve_python_exe(python_exe)
        script = str(REPO_ROOT / "scripts/local/run_extract.py")
        cmd = [
            py,
            script,
            "--video", resolve_repo_path(video_path),
            "--out-dir", str(od.resolve()),
            "--tag", tag,
            "--backend", selected_backend,
            "--camera-mode", camera_mode,
            "--result-json", str(result_json_path),
        ]
        pp_mode = str(postprocess).strip().lower()
        if pp_mode == "on":
            cmd.append("--postprocess")
        elif pp_mode == "off":
            cmd.append("--no-postprocess")
        elif pp_mode != "auto":
            raise ValueError(f"Invalid postprocess={postprocess!r}; expected 'auto', 'on', or 'off'.")
        if commercial_only:
            cmd.append("--commercial-only")
        if config_path.strip():
            cmd.extend(["--config", resolve_repo_path(config_path)])
        if plugin_path.strip():
            cmd.extend(["--plugin", resolve_repo_path(plugin_path)])
        if work_dir.strip():
            cmd.extend(["--work-dir", resolve_repo_path(work_dir)])
        if python_exe.strip():
            cmd.extend(["--python-exe", py])
        if dry_run:
            cmd.append("--dry-run")

        raw_out = run_cli(cmd, label="BYOMocapExtract3D")
        parsed: dict | None = None
        if result_json_path.is_file():
            try:
                loaded = json.loads(result_json_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    parsed = loaded
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"BYOMocapExtract3D result JSON at {result_json_path} is malformed: {exc}") from exc
        if parsed is None:
            parsed = self._parse_trailing_json_object(raw_out)
        if not parsed or not str(parsed.get("canonical_npz", "")).strip():
            raise RuntimeError(
                "BYOMocapExtract3D failed to obtain a valid `canonical_npz` path from `run_extract.py`.\n"
                f"Output tail:\n{raw_out[-CLI_OUTPUT_TAIL_CHARS:]}"
            )

        canonical_npz = str(parsed["canonical_npz"])
        sidecar_npz = str(parsed.get("native_sidecar_path", ""))
        license_tier = str(parsed.get("license_tier", "unknown"))

        telemetry_payload: dict = dict(parsed)
        meta_p = str(parsed.get("meta_json_path", "")).strip()
        if meta_p and Path(meta_p).is_file():
            try:
                telemetry_payload["meta"] = json.loads(Path(meta_p).read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass

        return (
            canonical_npz,
            sidecar_npz,
            license_tier,
            json.dumps(telemetry_payload, indent=2),
        )


NODE_CLASS_MAPPINGS = {
    "BYOMocapSaveVideo": BYOMocapSaveVideo,
    "BYOMocapSpliceVideos": BYOMocapSpliceVideos,
    "BYOMocapSpanSR": BYOMocapSpanSR,
    "BYOMocapExtract3D": BYOMocapExtract3D,
    "BYOMocapFlowHMR": BYOMocapFlowHMR,
    "BYOMocapWiLoRHands": BYOMocapWiLoRHands,
    "BYOMocapFuseBodyHands": BYOMocapFuseBodyHands,
    "BYOMocapBlenderCoupledIK": BYOMocapBlenderCoupledIK,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BYOMocapSaveVideo": "BYOMocap · Save Video (MP4)",
    "BYOMocapSpliceVideos": "BYOMocap · Splice Video Segments (FLF2V)",
    "BYOMocapSpanSR": "BYOMocap · 1080p SPAN SR (CLI)",
    "BYOMocapExtract3D": "BYOMocap · Extract 3D Motion (Pluggable)",
    "BYOMocapFlowHMR": "BYOMocap · FlowHMR Body 3D",
    "BYOMocapWiLoRHands": "BYOMocap · WiLoR-mini Hands 3D",
    "BYOMocapFuseBodyHands": "BYOMocap · Fuse Body + Hands",
    "BYOMocapBlenderCoupledIK": "BYOMocap · Blender Coupled IK & glTF",
}
