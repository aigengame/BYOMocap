#!/usr/bin/env python3
"""Declarative 4-stage Mode B (Standalone Modular CLI) pipeline orchestrator for BYOMocap.

Composes all three BYOMocap domains end-to-end across isolated OS subprocesses:
  1. `video_gen`: Pluggable `VideoBackend` (including internal multi-segment FLF2V splicing) -> finalized MP4
  2. `span_sr`: Deterministic `2xNomosUni SPAN` 1080p super-resolution (`mode: span`) or clean bypass (`mode: off`)
  3. `extract`: Pluggable `ExtractionBackend` (e.g. `gem_soma` or `flowhmr_wilor`) -> `CanonicalMotion v3` NPZ
  4. `retarget`: Headless Blender Coupled IK (`AUTO_TEST_RIG` or explicit `.blend`) -> scorecard & `.glb`
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import contract_schemas as cs  # noqa: E402
import prompt_formatters as pf  # noqa: E402
import run_video_gen as rvg  # noqa: E402
import video_backends as vb  # noqa: E402

PIPELINE_STAGES = cs.PIPELINE_STAGES
SPAN_CACHE_SUBDIR = Path("01_models") / "upscale_models"
WINDOWS_DRIVE_PREFIX_LEN = 2


@dataclass(frozen=True)
class PipelinePlan:
    """Resolved 4-stage execution plan separating JSON summary data from internal temp-file writes."""

    summary: dict[str, Any]
    temp_files: tuple[tuple[Path, dict[str, Any]], ...] = ()


def load_pipeline_recipe(recipe_path: str | Path) -> cs.PipelineRecipe:
    p = Path(recipe_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"PipelineRecipe file not found: {p}")
    parsed = yaml.safe_load(p.read_text(encoding="utf-8"))
    return cs.PipelineRecipe.from_dict(parsed, source=str(p))


def _resolve_path(raw: str, *, base_dir: Path | None = None) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    if base_dir is not None:
        rel_base = (base_dir / p).resolve()
        if rel_base.exists():
            return rel_base
    repo_cand = (REPO_ROOT / p).resolve()
    if repo_cand.exists():
        return repo_cand
    return (base_dir / p).resolve() if base_dir is not None else repo_cand


def _resolve_ref_spec(spec: str, *, base_dir: Path | None = None) -> str:
    """Resolve the path portion of a `<path>[:modifiers...]` ref spec while preserving `:modifiers` and Windows drives."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("video_gen.refs entries must be non-empty.")
    last_sep = max(cleaned.rfind("/"), cleaned.rfind("\\"))
    search_start = last_sep + 1 if last_sep >= 0 else 0
    if (
        search_start == 0
        and len(cleaned) >= WINDOWS_DRIVE_PREFIX_LEN
        and cleaned[0].isalpha()
        and cleaned[1] == ":"
    ):
        search_start = WINDOWS_DRIVE_PREFIX_LEN
    colon_idx = cleaned.find(":", search_start)
    if colon_idx == -1:
        return str(_resolve_path(cleaned, base_dir=base_dir))
    path_part = cleaned[:colon_idx].strip()
    suffix = cleaned[colon_idx:]
    if not path_part or suffix == ":":
        raise ValueError(f"Malformed video_gen ref spec: {spec!r}")
    return f"{_resolve_path(path_part, base_dir=base_dir)}{suffix}"


def _resolve_output_path(raw: str, *, default_base: Path) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (default_base / p).resolve()


def _resolve_span_model_arg(model_spec: str, model_cache_root: str, *, base_dir: Path | None = None) -> str:
    """Resolve SPAN `--model`: bare names map under `<model_cache_root>/01_models/upscale_models/<model>`."""
    cleaned = model_spec.strip()
    is_bare_filename = "/" not in cleaned and "\\" not in cleaned and Path(cleaned).name == cleaned
    if is_bare_filename:
        if model_cache_root:
            return str((Path(model_cache_root).expanduser().resolve() / SPAN_CACHE_SUBDIR / cleaned))
        if cleaned == cs.DEFAULT_SUPER_RESOLUTION_MODEL:
            return ""
        raise ValueError(
            f"super_resolution.model={cleaned!r} is a custom bare filename, which requires "
            "`runtime.model_cache_root` (or an explicit path to the weights file)."
        )
    return str(_resolve_path(cleaned, base_dir=base_dir))


def _expand_executable(raw: str) -> str:
    cleaned = raw.strip()
    return os.path.expanduser(cleaned) if cleaned.startswith("~") else cleaned


def _resolve_blender_binary(blender_bin: str) -> str:
    if blender_bin and blender_bin.strip():
        return _expand_executable(blender_bin)
    env_bin = os.environ.get("BLENDER_BIN", "").strip()
    if env_bin:
        return _expand_executable(env_bin)
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    return "blender"


def _resolve_gpu_python(gpu_python: str) -> str:
    if gpu_python and gpu_python.strip():
        return _expand_executable(gpu_python)
    return sys.executable


def _video_gen_supported_flags() -> frozenset[str]:
    parser = rvg.build_arg_parser()
    flags: set[str] = set()
    for action in parser._actions:
        flags.update(action.option_strings)
    return frozenset(flags)


def _expected_extract_npz(extract_out_dir: Path, tag: str, backend: str) -> Path:
    if backend == "gem_soma":
        return extract_out_dir / f"{tag}_gem_soma_canonical_v3.npz"
    if backend == "flowhmr_wilor":
        return extract_out_dir / f"{tag}_flowhmr_wilor_fullbody.npz"
    return extract_out_dir / f"{tag}_{backend}_canonical_v3.npz"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _run_subprocess(cmd: list[str], *, label: str, env_overrides: dict[str, str] | None = None) -> None:
    print(f"[{label}] $ {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(cmd, check=False, env=env)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def resolve_stage_slice(from_stage: str, to_stage: str) -> tuple[str, ...]:
    if from_stage not in PIPELINE_STAGES:
        raise ValueError(f"Unknown --from-stage {from_stage!r}; expected one of {list(PIPELINE_STAGES)}.")
    if to_stage not in PIPELINE_STAGES:
        raise ValueError(f"Unknown --to-stage {to_stage!r}; expected one of {list(PIPELINE_STAGES)}.")
    i0 = PIPELINE_STAGES.index(from_stage)
    i1 = PIPELINE_STAGES.index(to_stage)
    if i0 > i1:
        raise ValueError(f"--from-stage {from_stage!r} cannot come after --to-stage {to_stage!r}.")
    return PIPELINE_STAGES[i0 : i1 + 1]


def build_pipeline_plan(
    recipe: cs.PipelineRecipe,
    *,
    recipe_dir: Path | None = None,
    from_stage: str = "video_gen",
    to_stage: str = "retarget",
    out_dir_override: str = "",
    input_video_override: str = "",
    input_npz_override: str = "",
    runtime_overrides: dict[str, str] | None = None,
    dry_run: bool = False,
) -> PipelinePlan:
    """Resolve the ordered 4-stage execution plan, commands, env overrides, and artifact handoffs."""
    active_stages = resolve_stage_slice(from_stage, to_stage)
    rt = recipe.runtime
    if runtime_overrides:
        rt_updates = {k: v.strip() for k, v in runtime_overrides.items() if v is not None and v.strip()}
        if rt_updates:
            rt = replace(rt, **rt_updates)

    out_dir = _resolve_output_path(out_dir_override or recipe.out_dir, default_base=REPO_ROOT)
    work_dir = (
        Path(rt.work_dir).expanduser().resolve() if rt.work_dir else (out_dir / "_work").resolve()
    )
    gpu_py = _resolve_gpu_python(rt.gpu_python)
    blender_bin = _resolve_blender_binary(rt.blender_bin)
    model_cache_root = str(Path(rt.model_cache_root).expanduser().resolve()) if rt.model_cache_root else ""

    tag = recipe.tag
    raw_video_mp4 = out_dir / "video" / f"{tag}_raw.mp4"
    sr_video_mp4 = out_dir / "video" / f"{tag}_1080p.mp4"
    extract_out_dir = out_dir / "extract"
    retarget_out_dir = out_dir / "retarget"
    video_result_json = work_dir / f"{tag}_video_gen_result.json"
    video_cfg_json = work_dir / f".{tag}_video_config.json"
    extract_result_json = work_dir / f"{tag}_extract_result.json"
    extract_cfg_json = work_dir / f".{tag}_extract_config.json"
    segments_tmp_json = work_dir / f".{tag}_video_segments.json"
    prompt_spec_tmp_json = work_dir / f".{tag}_prompt_spec.json"

    # Determine initial upstream inputs when resuming mid-pipeline
    current_video: Path | None = None
    current_npz: Path | None = None
    if "video_gen" not in active_stages:
        if "span_sr" in active_stages or "extract" in active_stages:
            raw_in_vid = (input_video_override or recipe.input_video).strip()
            if not raw_in_vid:
                raise ValueError(
                    f"Resuming at --from-stage {from_stage!r} requires --input-video (or recipe.input_video)."
                )
            current_video = _resolve_path(raw_in_vid, base_dir=recipe_dir)
            if not dry_run and not current_video.is_file():
                raise FileNotFoundError(f"Upstream input video not found: {current_video}")
        elif "retarget" in active_stages:
            raw_in_npz = (input_npz_override or recipe.input_npz).strip()
            if not raw_in_npz:
                raise ValueError("Resuming at --from-stage 'retarget' requires --input-npz (or recipe.input_npz).")
            current_npz = _resolve_path(raw_in_npz, base_dir=recipe_dir)
            if not dry_run and not current_npz.is_file():
                raise FileNotFoundError(f"Upstream CanonicalMotion NPZ not found: {current_npz}")
            raw_in_vid = (input_video_override or recipe.input_video).strip()
            if raw_in_vid:
                current_video = _resolve_path(raw_in_vid, base_dir=recipe_dir)

    stages_plan: list[dict[str, Any]] = []
    temp_files: list[tuple[Path, dict[str, Any]]] = []

    # Stage 1: video_gen (sole owner of multi-segment FLF2V splicing)
    if "video_gen" in active_stages:
        vg = recipe.video_gen
        vg_flags = _video_gen_supported_flags()

        def _require_vg_flag(flag: str, field_name: str) -> None:
            if flag not in vg_flags:
                raise ValueError(
                    f"video_gen.{field_name} requires `{flag}` support in scripts/local/run_video_gen.py "
                    "(available once Slice 2 / #98 is merged)."
                )

        cmd_vg: list[str] = [
            sys.executable,
            str(REPO_ROOT / "scripts/local/run_video_gen.py"),
            "--backend",
            vg.backend,
            "--out-mp4",
            str(raw_video_mp4),
            "--work-dir",
            str(work_dir / "video_gen"),
            "--result-json",
            str(video_result_json),
        ]
        if vg.extra_options:
            unfrozen_extra = cs.unfreeze_json_value(vg.extra_options)
            temp_files.append(
                (
                    video_cfg_json,
                    {
                        "video_generation": {
                            "backend": vg.backend,
                            "backends": {vg.backend: unfrozen_extra},
                        }
                    },
                )
            )
            cmd_vg.extend(["--config", str(video_cfg_json)])
        if vg.mode:
            cmd_vg.extend(["--mode", vg.mode])
        if vg.preset:
            cmd_vg.extend(["--preset", str(_resolve_path(vg.preset, base_dir=recipe_dir))])
        if vg.start_image:
            cmd_vg.extend(["--start-image", str(_resolve_path(vg.start_image, base_dir=recipe_dir))])
        if vg.end_image:
            cmd_vg.extend(["--end-image", str(_resolve_path(vg.end_image, base_dir=recipe_dir))])
        if vg.refs:
            _require_vg_flag("--ref", "refs")
            for ref in vg.refs:
                cmd_vg.extend(["--ref", _resolve_ref_spec(ref, base_dir=recipe_dir)])
        if vg.pins:
            _require_vg_flag("--pins", "pins")
            cmd_vg.extend(["--pins", vg.pins])
        if vg.segments:
            _require_vg_flag("--segments-json", "segments")
            resolved_segs: list[dict[str, Any]] = []
            for raw_seg in vg.segments:
                seg_dict = cs.unfreeze_json_value(raw_seg)
                for path_key in ("start_image", "end_image"):
                    if isinstance(seg_dict.get(path_key), str) and seg_dict[path_key].strip():
                        seg_dict[path_key] = str(_resolve_path(seg_dict[path_key].strip(), base_dir=recipe_dir))
                resolved_segs.append(seg_dict)
            temp_files.append((segments_tmp_json, {"segments": resolved_segs}))
            cmd_vg.extend(["--segments-json", str(segments_tmp_json)])
        if vg.prompt:
            cmd_vg.extend(["--prompt", vg.prompt])
        if vg.prompt_file:
            cmd_vg.extend(["--prompt-file", str(_resolve_path(vg.prompt_file, base_dir=recipe_dir))])
        prompt_spec_source = ""
        resolved_prompt_format: str | list[str] = ""
        compiled_prompt_preview = ""
        compiled_prompts_preview: list[str | None] | None = None
        if vg.prompt_spec is not None:
            _require_vg_flag("--prompt-spec", "prompt_spec")
            if isinstance(vg.prompt_spec, cs.PromptSpec):
                temp_files.append((prompt_spec_tmp_json, vg.prompt_spec.to_dict()))
                cmd_vg.extend(["--prompt-spec", str(prompt_spec_tmp_json)])
                prompt_spec_source = "inline"
                spec_obj = vg.prompt_spec
            else:
                resolved_spec_path = _resolve_path(vg.prompt_spec, base_dir=recipe_dir)
                spec_obj = rvg.load_prompt_spec_file(str(resolved_spec_path))
                cmd_vg.extend(["--prompt-spec", str(resolved_spec_path)])
                prompt_spec_source = str(resolved_spec_path)

            video_reg = vb.create_default_video_registry()
            prompt_reg = pf.create_default_prompt_formatter_registry()
            for plug in vg.plugin:
                plug_path = _resolve_path(plug, base_dir=recipe_dir)
                if plug_path.is_file():
                    vb.load_video_plugin(plug_path, video_reg, prompt_registry=prompt_reg)
            probe_backend = video_reg.get(vg.backend)
            probe_segments: tuple[dict[str, Any], ...] = ()
            if vg.segments:
                probe_segs_list: list[dict[str, Any]] = []
                for raw_seg in vg.segments:
                    seg_dict = cs.unfreeze_json_value(raw_seg)
                    for path_key in ("start_image", "end_image"):
                        if isinstance(seg_dict.get(path_key), str) and seg_dict[path_key].strip():
                            seg_dict[path_key] = str(_resolve_path(seg_dict[path_key].strip(), base_dir=recipe_dir))
                    probe_segs_list.append(seg_dict)
                probe_segments = tuple(probe_segs_list)
            probe_req = vb.VideoGenRequest(
                out_mp4=raw_video_mp4,
                prompt="",
                mode=vg.mode,
                start_image=_resolve_path(vg.start_image, base_dir=recipe_dir) if vg.start_image else None,
                end_image=_resolve_path(vg.end_image, base_dir=recipe_dir) if vg.end_image else None,
                refs=tuple(_resolve_ref_spec(r, base_dir=recipe_dir) for r in vg.refs),
                pins=vg.pins,
                segments=probe_segments,
                preset_path=str(_resolve_path(vg.preset, base_dir=recipe_dir)) if vg.preset else "",
                prompt_spec=spec_obj,
                prompt_format=vg.prompt_format,
                prompt_registry=prompt_reg,
                width=vg.width,
                height=vg.height,
                frames=vg.frames,
                steps=vg.steps,
                seed=vg.seed,
                audio=vg.audio,
                spectral=vg.spectral,
                keyframe_until=vg.keyframe_until,
                drop_seam_frames=vg.drop_seam_frames,
                vram_budget=vg.vram_budget,
                ram_budget=vg.ram_budget,
                work_dir=str(work_dir / "video_gen"),
                extra_options=cs.unfreeze_json_value(vg.extra_options),
            )
            if probe_segments:
                probe_res = probe_backend.generate(probe_req, dry_run=True)
                resolved_prompt_format = probe_res.metadata.get("prompt_format", "")
                compiled_prompts_preview = probe_res.metadata.get("compiled_prompts")
            else:
                _, compiled_probe = vb.compile_video_request_prompt(
                    probe_backend, probe_req, prompt_registry=prompt_reg
                )
                assert compiled_probe is not None
                resolved_prompt_format = compiled_probe.formatter
                compiled_prompt_preview = compiled_probe.prompt_text
        if vg.prompt_format:
            _require_vg_flag("--prompt-format", "prompt_format")
            cmd_vg.extend(["--prompt-format", vg.prompt_format])
        if vg.width is not None:
            cmd_vg.extend(["--width", str(vg.width)])
        if vg.height is not None:
            cmd_vg.extend(["--height", str(vg.height)])
        if vg.frames is not None:
            cmd_vg.extend(["--frames", str(vg.frames)])
        if vg.steps is not None:
            cmd_vg.extend(["--steps", str(vg.steps)])
        if vg.seed is not None:
            cmd_vg.extend(["--seed", str(vg.seed)])
        if vg.audio is not None:
            cmd_vg.extend(["--audio", vg.audio])
        if vg.spectral is not None:
            _require_vg_flag("--spectral", "spectral")
            cmd_vg.extend(["--spectral", vg.spectral])
        if vg.keyframe_until is not None:
            _require_vg_flag("--keyframe-until", "keyframe_until")
            cmd_vg.extend(["--keyframe-until", str(vg.keyframe_until)])
        if vg.drop_seam_frames is not None:
            _require_vg_flag("--drop-seam-frames", "drop_seam_frames")
            cmd_vg.extend(["--drop-seam-frames", str(vg.drop_seam_frames)])
        if vg.vram_budget is not None:
            cmd_vg.extend(["--vram-budget", vg.vram_budget])
        if vg.ram_budget is not None:
            cmd_vg.extend(["--ram-budget", vg.ram_budget])
        for plug in vg.plugin:
            cmd_vg.extend(["--plugin", str(_resolve_path(plug, base_dir=recipe_dir))])
        if rt.tela_bin:
            cmd_vg.extend(["--tela-bin", rt.tela_bin])
        if rt.tela_models_dir:
            cmd_vg.extend(["--tela-models", rt.tela_models_dir])
        if rt.gpu_python:
            cmd_vg.extend(["--python-exe", gpu_py])

        current_video = raw_video_mp4
        vg_stage_entry: dict[str, Any] = {
            "stage": "video_gen",
            "status": "planned",
            "backend": vg.backend,
            "output_video": str(raw_video_mp4),
            "result_json": str(video_result_json),
            "commands": [cmd_vg],
            "env_overrides": {},
        }
        if prompt_spec_source:
            vg_stage_entry["prompt_spec_source"] = prompt_spec_source
            vg_stage_entry["prompt_format"] = resolved_prompt_format
            if compiled_prompt_preview:
                vg_stage_entry["compiled_prompt"] = compiled_prompt_preview
            if compiled_prompts_preview is not None:
                vg_stage_entry["compiled_prompts"] = compiled_prompts_preview
        stages_plan.append(vg_stage_entry)

    # Stage 2: span_sr (deterministic 2xNomosUni SPAN or clean bypass)
    if "span_sr" in active_stages:
        assert current_video is not None
        sr = recipe.super_resolution
        if sr.mode == "off":
            stages_plan.append(
                {
                    "stage": "span_sr",
                    "status": "bypassed",
                    "mode": "off",
                    "input_video": str(current_video),
                    "output_video": str(current_video),
                    "commands": [],
                    "env_overrides": {},
                }
            )
        else:
            if not dry_run and shutil.which("ffmpeg") is None:
                raise RuntimeError(
                    "ffmpeg is required on PATH when super_resolution.mode='span'; "
                    "install ffmpeg or set super_resolution.mode='off'."
                )
            tw, th = sr.target_dimensions()
            resolved_model = _resolve_span_model_arg(sr.model, model_cache_root, base_dir=recipe_dir)
            cmd_sr: list[str] = [
                gpu_py,
                str(REPO_ROOT / "scripts/colab/run_span_sr_1080p.py"),
                "--video",
                str(current_video),
                "--out",
                str(sr_video_mp4),
                "--target-width",
                str(tw),
                "--target-height",
                str(th),
                "--crf",
                str(sr.crf),
            ]
            if resolved_model:
                cmd_sr.extend(["--model", resolved_model])
            stages_plan.append(
                {
                    "stage": "span_sr",
                    "status": "planned",
                    "mode": "span",
                    "input_video": str(current_video),
                    "output_video": str(sr_video_mp4),
                    "resolved_model": resolved_model,
                    "commands": [cmd_sr],
                    "env_overrides": {},
                }
            )
            current_video = sr_video_mp4

    # Stage 3: extract (pluggable ExtractionBackend with filtered extraction-only temp config)
    if "extract" in active_stages:
        assert current_video is not None
        ext = recipe.extract
        filtered_extract_cfg = ext.to_extraction_config_dict()
        temp_files.append((extract_cfg_json, filtered_extract_cfg))
        extract_work_dir = work_dir / "extract"
        cmd_ext: list[str] = [
            sys.executable,
            str(REPO_ROOT / "scripts/local/run_extract.py"),
            "--video",
            str(current_video),
            "--out-dir",
            str(extract_out_dir),
            "--tag",
            tag,
            "--backend",
            ext.backend,
            "--camera-mode",
            ext.camera_mode,
            "--config",
            str(extract_cfg_json),
            "--python-exe",
            gpu_py,
            "--work-dir",
            str(extract_work_dir),
            "--result-json",
            str(extract_result_json),
        ]
        if ext.commercial_only:
            cmd_ext.append("--commercial-only")
        if ext.postprocess is True:
            cmd_ext.append("--postprocess")
        elif ext.postprocess is False:
            cmd_ext.append("--no-postprocess")
        for plug in ext.plugin:
            cmd_ext.extend(["--plugin", str(_resolve_path(plug, base_dir=recipe_dir))])

        ext_env: dict[str, str] = {}
        if model_cache_root:
            ext_env["BYOMOCAP_DRIVE_ROOT"] = model_cache_root

        current_npz = _expected_extract_npz(extract_out_dir, tag, ext.backend)
        stages_plan.append(
            {
                "stage": "extract",
                "status": "planned",
                "backend": ext.backend,
                "input_video": str(current_video),
                "canonical_npz": str(current_npz),
                "filtered_config_json": str(extract_cfg_json),
                "result_json": str(extract_result_json),
                "commands": [cmd_ext],
                "env_overrides": ext_env,
            }
        )

    # Stage 4: retarget (headless Blender Coupled IK with optional AUTO_TEST_RIG generation)
    if "retarget" in active_stages:
        assert current_npz is not None
        ret = recipe.retarget
        if not ret.rig_profile:
            raise ValueError("retarget.rig_profile is required when executing the 'retarget' stage.")
        if not ret.action_config:
            raise ValueError("retarget.action_config is required when executing the 'retarget' stage.")

        resolved_rig_profile = _resolve_path(ret.rig_profile, base_dir=recipe_dir)
        resolved_action_config = _resolve_path(ret.action_config, base_dir=recipe_dir)
        if not dry_run:
            if not resolved_rig_profile.is_file():
                raise FileNotFoundError(f"Retarget rig_profile not found: {resolved_rig_profile}")
            if not resolved_action_config.is_file():
                raise FileNotFoundError(f"Retarget action_config not found: {resolved_action_config}")
        eval_dir = (
            _resolve_output_path(ret.eval_dir, default_base=out_dir) if ret.eval_dir else (retarget_out_dir / "eval")
        )

        retarget_cmds: list[list[str]] = []
        raw_blend_in = ret.blend_in.strip()
        if not raw_blend_in or raw_blend_in.upper() == cs.AUTO_TEST_RIG_SENTINEL:
            auto_rig_blend = retarget_out_dir / "byomocap_auto_test_rig.blend"
            retarget_cmds.append(
                [
                    blender_bin,
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(REPO_ROOT / "scripts/local/generate_test_rig.py"),
                    "--",
                    "--rig-profile",
                    str(resolved_rig_profile),
                    "--out",
                    str(auto_rig_blend),
                ]
            )
            resolved_blend_in = auto_rig_blend
        else:
            resolved_blend_in = _resolve_path(raw_blend_in, base_dir=recipe_dir)
            if not dry_run and not resolved_blend_in.is_file():
                raise FileNotFoundError(f"Retarget input .blend not found: {resolved_blend_in}")

        cmd_ret: list[str] = [
            blender_bin,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(REPO_ROOT / "scripts/local/retarget_coupled_ik.py"),
            "--",
            "--blend-in",
            str(resolved_blend_in),
            "--rig-profile",
            str(resolved_rig_profile),
            "--config",
            str(resolved_action_config),
            "--npz-override",
            str(current_npz),
            "--eval-dir",
            str(eval_dir),
            "--tag",
            tag,
        ]
        if ret.action_filter:
            cmd_ret.extend(["--action-filter", ret.action_filter])
        for pol in ret.policy:
            cmd_ret.extend(["--policy", str(_resolve_path(pol, base_dir=recipe_dir))])
        for cp in ret.contract_pack:
            cmd_ret.extend(["--contract-pack", str(_resolve_path(cp, base_dir=recipe_dir))])
        for plug in ret.plugin:
            cmd_ret.extend(["--plugin", str(_resolve_path(plug, base_dir=recipe_dir))])

        anims_out_path: Path | None = None
        export_glb_dir_path: Path | None = None
        if ret.export_glb_dir:
            export_glb_dir_path = _resolve_output_path(ret.export_glb_dir, default_base=out_dir)
            cmd_ret.extend(["--export-glb-dir", str(export_glb_dir_path)])
        else:
            anims_out_path = (
                _resolve_output_path(ret.anims_out, default_base=out_dir)
                if ret.anims_out
                else (retarget_out_dir / f"anim_{tag}.glb")
            )
            cmd_ret.extend(["--anims-out", str(anims_out_path)])

        if ret.blend_out:
            blend_out_path = _resolve_output_path(ret.blend_out, default_base=out_dir)
            cmd_ret.extend(["--blend-out", str(blend_out_path), "--save"])
        if ret.render_qa:
            cmd_ret.append("--render")
            src_vid = _resolve_path(ret.source_video, base_dir=recipe_dir) if ret.source_video else current_video
            if ret.source_video and not dry_run and src_vid is not None and not src_vid.is_file():
                raise FileNotFoundError(f"Retarget source_video not found: {src_vid}")
            if src_vid is not None:
                cmd_ret.extend(["--source-video", str(src_vid)])
        if ret.strict_quality_gate:
            cmd_ret.append("--strict-quality-gate")

        retarget_cmds.append(cmd_ret)
        stages_plan.append(
            {
                "stage": "retarget",
                "status": "planned",
                "input_npz": str(current_npz),
                "blend_in": str(resolved_blend_in),
                "auto_test_rig": not raw_blend_in or raw_blend_in.upper() == cs.AUTO_TEST_RIG_SENTINEL,
                "eval_dir": str(eval_dir),
                "anims_out": str(anims_out_path) if anims_out_path else "",
                "export_glb_dir": str(export_glb_dir_path) if export_glb_dir_path else "",
                "strict_quality_gate": ret.strict_quality_gate,
                "commands": retarget_cmds,
                "env_overrides": {},
            }
        )

    summary = {
        "recipe_name": recipe.name,
        "tag": tag,
        "from_stage": from_stage,
        "to_stage": to_stage,
        "active_stages": list(active_stages),
        "dry_run": dry_run,
        "out_dir": str(out_dir),
        "work_dir": str(work_dir),
        "runtime": {
            "tela_bin": rt.tela_bin,
            "tela_models_dir": rt.tela_models_dir,
            "gpu_python": gpu_py,
            "blender_bin": blender_bin,
            "model_cache_root": model_cache_root,
            "work_dir": str(work_dir),
        },
        "stages": stages_plan,
    }
    return PipelinePlan(summary=summary, temp_files=tuple(temp_files))


def execute_pipeline(plan: PipelinePlan) -> dict[str, Any]:
    """Execute a resolved pipeline plan across isolated subprocesses (or return dry-run summary)."""
    summary = plan.summary
    if summary["dry_run"]:
        return summary

    Path(summary["out_dir"]).mkdir(parents=True, exist_ok=True)
    Path(summary["work_dir"]).mkdir(parents=True, exist_ok=True)
    for tpath, payload in plan.temp_files:
        _write_json_atomic(tpath, payload)

    resolved_npz: str = ""
    try:
        for stage_entry in summary["stages"]:
            stage_name = stage_entry["stage"]
            cmds = stage_entry["commands"]
            if not cmds:
                continue
            env_ov = stage_entry.get("env_overrides") or {}
            # Propagate actual emitted canonical_npz from Stage 3 result JSON into Stage 4
            if stage_name == "retarget" and resolved_npz:
                for cmd in cmds:
                    if "--npz-override" in cmd:
                        cmd[cmd.index("--npz-override") + 1] = resolved_npz
                stage_entry["input_npz"] = resolved_npz
            for idx, cmd in enumerate(cmds, start=1):
                _run_subprocess(cmd, label=f"{stage_name}:{idx}/{len(cmds)}", env_overrides=env_ov)
            if stage_name == "extract":
                res_path = Path(stage_entry["result_json"])
                if res_path.is_file():
                    res_data = json.loads(res_path.read_text(encoding="utf-8"))
                    if res_data.get("canonical_npz"):
                        resolved_npz = str(res_data["canonical_npz"])
                        stage_entry["canonical_npz"] = resolved_npz
            stage_entry["status"] = "completed"
    finally:
        for tpath, _ in plan.temp_files:
            tpath.unlink(missing_ok=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="BYOMocap — Declarative 4-Stage Mode B CLI Composition Pipeline Orchestrator"
    )
    ap.add_argument("--recipe", required=True, help="PipelineRecipe YAML or JSON file")
    ap.add_argument(
        "--from-stage",
        default=PIPELINE_STAGES[0],
        choices=PIPELINE_STAGES,
        help="First stage to execute (default: video_gen)",
    )
    ap.add_argument(
        "--to-stage",
        default=PIPELINE_STAGES[-1],
        choices=PIPELINE_STAGES,
        help="Last stage to execute (default: retarget)",
    )
    ap.add_argument("--out-dir", default="", help="Optional output root directory override")
    ap.add_argument("--input-video", default="", help="Optional existing MP4 input when resuming at span_sr or extract")
    ap.add_argument("--input-npz", default="", help="Optional existing CanonicalMotion NPZ when resuming at retarget")
    ap.add_argument("--tela-bin", default="", help="Optional RuntimeConfig.tela_bin override")
    ap.add_argument("--tela-models", default="", help="Optional RuntimeConfig.tela_models_dir override")
    ap.add_argument("--gpu-python", default="", help="Optional RuntimeConfig.gpu_python override")
    ap.add_argument("--blender-bin", default="", help="Optional RuntimeConfig.blender_bin override")
    ap.add_argument("--model-cache-root", default="", help="Optional RuntimeConfig.model_cache_root override")
    ap.add_argument("--work-dir", default="", help="Optional RuntimeConfig.work_dir override")
    ap.add_argument("--dry-run", action="store_true", help="Resolve commands and artifacts without running stages")
    ap.add_argument(
        "--summary-json",
        default="",
        help="Optional path to atomically write the structured pipeline execution summary JSON",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    recipe_path = Path(args.recipe).expanduser().resolve()
    recipe = load_pipeline_recipe(recipe_path)

    plan = build_pipeline_plan(
        recipe,
        recipe_dir=recipe_path.parent,
        from_stage=args.from_stage,
        to_stage=args.to_stage,
        out_dir_override=args.out_dir,
        input_video_override=args.input_video,
        input_npz_override=args.input_npz,
        runtime_overrides={
            "tela_bin": args.tela_bin,
            "tela_models_dir": args.tela_models,
            "gpu_python": args.gpu_python,
            "blender_bin": args.blender_bin,
            "model_cache_root": args.model_cache_root,
            "work_dir": args.work_dir,
        },
        dry_run=args.dry_run,
    )
    summary = execute_pipeline(plan)
    if args.summary_json:
        _write_json_atomic(Path(args.summary_json).expanduser(), summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
