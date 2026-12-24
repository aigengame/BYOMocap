#!/usr/bin/env python3
"""Unified config-driven Video Production generation CLI for BYOMocap.

Dispatches generative video creation through the pluggable `VideoBackendRegistry`:
  - `--backend comfyui_minimax_h3` (backward-compatible ComfyUI HTTP MiniMax-H3 adapter)
  - `--backend tela_minimax_h3` (standalone `tela` native CUDA CLI backend: i2v, flf2v + splice, ref2va, viggle_swap)
  - `--plugin path/to/custom_video_backend.py` (register third-party backends)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import contract_schemas as cs  # noqa: E402
from prompt_formatters import create_default_prompt_formatter_registry  # noqa: E402
from video_backends import (  # noqa: E402
    VideoGenRequest,
    attach_compiled_prompt_metadata,
    compile_prompt_for_request,
    create_default_video_registry,
    load_video_plugin,
    split_ref_spec,
)


def load_video_generation_config(config_path: str | None) -> cs.VideoGenerationConfig:
    if not config_path:
        return cs.VideoGenerationConfig()
    p = Path(config_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Pipeline config not found: {p}")
    parsed = yaml.safe_load(p.read_text(encoding="utf-8"))
    raw = {} if parsed is None else parsed
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {p}, got {type(raw).__name__}")
    if "video_generation" not in raw:
        return cs.VideoGenerationConfig()
    section = raw["video_generation"]
    if not isinstance(section, dict):
        raise ValueError(f"Expected YAML mapping under `video_generation:` in {p}, got {type(section).__name__}")
    return cs.VideoGenerationConfig.from_dict(section, source=str(p))


def load_segments_json(segments_path: str) -> tuple[dict[str, Any], ...]:
    if not segments_path:
        return ()
    p = Path(segments_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Segments JSON not found: {p}")
    parsed = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(parsed, dict) and "segments" in parsed:
        raw_list = parsed["segments"]
    else:
        raw_list = parsed
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(f"Segments JSON {p} must be a non-empty JSON list (or object with 'segments' list).")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            raise ValueError(f"segments[{idx}] in {p} must be a JSON object.")
        out.append(dict(item))
    return tuple(out)


def load_prompt_spec_file(spec_path: str) -> cs.PromptSpec:
    p = Path(spec_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"PromptSpec file not found: {p}")
    text = p.read_text(encoding="utf-8")
    parsed = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    return cs.PromptSpec.from_dict(parsed, source=str(p))


def _write_result_json(result_path: str, payload: dict[str, Any]) -> None:
    if not result_path:
        return
    dst = Path(result_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="BYOMocap — Pluggable Video Production Generator CLI")
    ap.add_argument("--backend", default=None, help="Video backend name (overrides config `video_generation.backend`)")
    ap.add_argument("--config", default=None, help="Optional pipeline YAML config (reads `video_generation:` section)")
    ap.add_argument(
        "--plugin",
        action="append",
        default=[],
        help="Optional Python video plugin (`register(registry)` and/or `register_prompt_formatter(prompt_registry)`)",
    )
    ap.add_argument("--preset", default="", help="Optional VideoPreset JSON path (for preset-driven backends like tela)")
    ap.add_argument(
        "--mode",
        default=None,
        choices=tuple(sorted(cs.VALID_VIDEO_MODES)),
        help="Video generation operating mode override (inherits backend config or VideoPreset mode when omitted)",
    )
    ap.add_argument("--start-image", default="", help="Start anchor image path (I2V / FLF2V)")
    ap.add_argument("--end-image", default="", help="End anchor image path (FLF2V)")
    ap.add_argument(
        "--ref",
        action="append",
        default=[],
        help="Repeatable reference image/video/audio spec for ref2va / viggle_swap (supports `:size` / `:0.23mp`)",
    )
    ap.add_argument(
        "--pins",
        default="",
        help="Optional comma-separated keyframe pin indices matching raw --ref images (use `none` for unpinned refs)",
    )
    ap.add_argument(
        "--segments-json",
        default="",
        help="Optional JSON file defining ordered multi-stage FLF2V segments (auto-spliced with drop_seam_frames)",
    )
    ap.add_argument("--prompt", default="", help="Positive video generation prompt text")
    ap.add_argument("--prompt-file", default="", help="Optional UTF-8 text file containing the prompt")
    ap.add_argument(
        "--prompt-spec",
        default="",
        help="Optional YAML/JSON PromptSpec file compiled via PromptFormatterRegistry (mutually exclusive with --prompt/--prompt-file)",
    )
    ap.add_argument(
        "--prompt-format",
        default="",
        help="Optional prompt formatter override (e.g. plain_timeline, minimax_h3_fl2va, minimax_h3_ref2va)",
    )
    ap.add_argument("--out-mp4", default="", help="Output MP4 path")
    ap.add_argument("--width", type=int, default=None, help="Optional output video width override")
    ap.add_argument("--height", type=int, default=None, help="Optional output video height override")
    ap.add_argument("--frames", type=int, default=None, help="Optional frame count override")
    ap.add_argument("--steps", type=int, default=None, help="Optional diffusion step count override")
    ap.add_argument("--seed", type=int, default=None, help="Optional RNG seed override")
    ap.add_argument(
        "--audio",
        default=None,
        choices=tuple(sorted(cs.VALID_TELA_AUDIO_MODES)),
        help="Optional audio synthesis mode override for tela backends (default from preset: none)",
    )
    ap.add_argument(
        "--spectral",
        default=None,
        choices=tuple(sorted(cs.VALID_TELA_SPECTRAL_MODES)),
        help="Optional spectral tracing mode override (`off`, `on`, `speed`)",
    )
    ap.add_argument("--keyframe-until", type=float, default=None, help="Optional keyframe release sigma threshold")
    ap.add_argument(
        "--drop-seam-frames",
        type=int,
        default=None,
        help="Optional leading frames dropped per segment after the first during multi-stage FLF2V splicing",
    )
    ap.add_argument("--vram-budget", default=None, help="Optional VRAM budget override (e.g. 6.5gb, auto)")
    ap.add_argument("--ram-budget", default=None, help="Optional host RAM ceiling override (e.g. 32gb)")
    ap.add_argument("--tela-bin", default="", help="Optional explicit `tela` executable path")
    ap.add_argument("--tela-models", default="", help="Optional explicit `tela` model root directory")
    ap.add_argument("--python-exe", default="", help="Optional isolated Python executable for Python-based backends")
    ap.add_argument("--work-dir", default="", help="Optional working directory for prompt/intermediate files")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved commands and artifact paths without running")
    ap.add_argument(
        "--result-json",
        default="",
        help="Optional output path to atomically write structured video generation result JSON",
    )
    ap.add_argument("--list-backends", action="store_true", help="List available video backends as JSON and exit")
    ap.add_argument(
        "--list-prompt-formatters",
        action="store_true",
        help="List available prompt formatters as JSON and exit",
    )
    return ap


def _resolve_prompt(prompt: str, prompt_file: str, prompt_spec: str = "") -> tuple[str, cs.PromptSpec | None]:
    active = [
        name
        for name, val in (("--prompt", prompt), ("--prompt-file", prompt_file), ("--prompt-spec", prompt_spec))
        if val
    ]
    if len(active) > 1:
        raise ValueError(f"Pass at most one of --prompt, --prompt-file, or --prompt-spec; got {active}.")
    if prompt_file:
        p = Path(prompt_file).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Prompt file not found: {p}")
        return p.read_text(encoding="utf-8"), None
    if prompt_spec:
        return "", load_prompt_spec_file(prompt_spec)
    return prompt, None


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    registry = create_default_video_registry()
    prompt_registry = create_default_prompt_formatter_registry()
    for plugin in args.plugin:
        load_video_plugin(plugin, registry, prompt_registry=prompt_registry)

    if args.list_backends:
        caps = [
            {
                "name": c.name,
                "display_name": c.display_name,
                "supported_modes": list(c.supported_modes),
                "supports_multi_segment": c.supports_multi_segment,
                "min_vram_gb": c.min_vram_gb,
                "summary": c.summary,
                "runtime_notes": c.runtime_notes,
            }
            for c in registry.list_backends()
        ]
        print(json.dumps(caps, indent=2))
        return 0

    if args.list_prompt_formatters:
        fmts = [
            {
                "name": f.name,
                "display_name": f.display_name,
                "supported_modes": list(f.supported_modes),
                "summary": f.summary,
            }
            for f in prompt_registry.list_formatters()
        ]
        print(json.dumps(fmts, indent=2))
        return 0

    if not args.out_mp4:
        ap.error("--out-mp4 is required unless --list-backends or --list-prompt-formatters is specified.")

    prompt_text, prompt_spec_obj = _resolve_prompt(args.prompt, args.prompt_file, args.prompt_spec)
    if prompt_spec_obj is None and args.prompt_format.strip():
        raise ValueError(
            f"--prompt-format={args.prompt_format!r} requires --prompt-spec "
            "(raw prompts are passed verbatim without reformatting)."
        )
    segments = load_segments_json(args.segments_json)
    cfg_vg = load_video_generation_config(args.config)
    backend_name = args.backend.strip() if args.backend is not None else cfg_vg.backend
    backend_opts = cfg_vg.options_for_backend(backend_name)
    backend = registry.get(backend_name)

    req = VideoGenRequest(
        out_mp4=Path(args.out_mp4).expanduser(),
        prompt=prompt_text,
        mode=args.mode or "",
        start_image=Path(args.start_image).expanduser() if args.start_image else None,
        end_image=Path(args.end_image).expanduser() if args.end_image else None,
        refs=tuple(args.ref),
        pins=args.pins,
        segments=segments,
        preset_path=args.preset,
        width=args.width,
        height=args.height,
        frames=args.frames,
        steps=args.steps,
        seed=args.seed,
        audio=args.audio,
        spectral=args.spectral,
        keyframe_until=args.keyframe_until,
        drop_seam_frames=args.drop_seam_frames,
        vram_budget=args.vram_budget,
        ram_budget=args.ram_budget,
        python_exe=args.python_exe,
        tela_bin=args.tela_bin,
        tela_models_dir=args.tela_models,
        work_dir=args.work_dir,
        extra_options=backend_opts,
    )

    compiled_prompt = None
    if prompt_spec_obj is not None:
        req, compiled_prompt = compile_prompt_for_request(
            backend,
            req,
            prompt_spec_obj,
            prompt_format=args.prompt_format,
            prompt_registry=prompt_registry,
        )

    if not args.dry_run:
        if req.start_image is not None and not req.start_image.is_file():
            raise FileNotFoundError(f"Start image not found: {req.start_image}")
        if req.end_image is not None and not req.end_image.is_file():
            raise FileNotFoundError(f"End image not found: {req.end_image}")
        for r_spec in req.refs:
            r_path, _ = split_ref_spec(r_spec)
            if not Path(r_path).expanduser().is_file():
                raise FileNotFoundError(f"Reference file not found: {r_path}")
        for idx, seg in enumerate(req.segments):
            for fk in ("start_image", "end_image"):
                val = seg.get(fk)
                if isinstance(val, str) and val.strip() and not Path(val.strip()).expanduser().is_file():
                    raise FileNotFoundError(f"segments[{idx}].{fk} not found: {val}")

    res = backend.generate(req, dry_run=args.dry_run)
    attach_compiled_prompt_metadata(res.metadata, compiled_prompt)
    payload = {
        "backend": res.backend,
        "mode": res.mode,
        "out_mp4": str(res.out_mp4),
        "prompt_file": str(res.prompt_file) if res.prompt_file else "",
        "resolved_frames": res.resolved_frames,
        "env_overrides": res.env_overrides,
        "commands": res.commands,
        "metadata": res.metadata,
    }
    _write_result_json(args.result_json, payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
