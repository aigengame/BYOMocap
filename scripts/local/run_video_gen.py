#!/usr/bin/env python3
"""Unified config-driven Video Production generation CLI for BYOMocap.

Dispatches generative video creation through the pluggable `VideoBackendRegistry`:
  - `--backend comfyui_minimax_h3` (backward-compatible ComfyUI HTTP MiniMax-H3 adapter)
  - `--backend tela_minimax_h3` (standalone `tela` native CUDA CLI backend)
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
from video_backends import (  # noqa: E402
    VideoGenRequest,
    create_default_video_registry,
    load_video_plugin,
)


def load_video_generation_config(config_path: str | None) -> cs.VideoGenerationConfig:
    if not config_path:
        return cs.VideoGenerationConfig()
    p = Path(config_path)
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
    ap.add_argument("--plugin", action="append", default=[], help="Optional Python video plugin (`register(registry)`)")
    ap.add_argument("--preset", default="", help="Optional VideoPreset JSON path (for preset-driven backends like tela)")
    ap.add_argument(
        "--mode",
        default=None,
        choices=tuple(sorted(cs.VALID_VIDEO_MODES)),
        help="Video generation operating mode override (inherits backend config or VideoPreset mode when omitted)",
    )
    ap.add_argument("--start-image", default="", help="Start anchor image path (I2V / FLF2V)")
    ap.add_argument("--end-image", default="", help="End anchor image path (FLF2V)")
    ap.add_argument("--prompt", default="", help="Positive video generation prompt text")
    ap.add_argument("--prompt-file", default="", help="Optional UTF-8 text file containing the prompt")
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
    return ap


def _resolve_prompt(prompt: str, prompt_file: str) -> str:
    if prompt and prompt_file:
        raise ValueError("Pass either --prompt or --prompt-file, not both.")
    if prompt_file:
        p = Path(prompt_file)
        if not p.is_file():
            raise FileNotFoundError(f"Prompt file not found: {p}")
        return p.read_text(encoding="utf-8")
    return prompt


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    registry = create_default_video_registry()
    for plugin in args.plugin:
        load_video_plugin(plugin, registry)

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

    if not args.out_mp4:
        ap.error("--out-mp4 is required unless --list-backends is specified.")

    prompt_text = _resolve_prompt(args.prompt, args.prompt_file)
    cfg_vg = load_video_generation_config(args.config)
    backend_name = args.backend.strip() if args.backend is not None else cfg_vg.backend
    backend_opts = cfg_vg.options_for_backend(backend_name)
    backend = registry.get(backend_name)

    req = VideoGenRequest(
        out_mp4=Path(args.out_mp4),
        prompt=prompt_text,
        mode=args.mode or "",
        start_image=Path(args.start_image) if args.start_image else None,
        end_image=Path(args.end_image) if args.end_image else None,
        preset_path=args.preset,
        width=args.width,
        height=args.height,
        frames=args.frames,
        steps=args.steps,
        seed=args.seed,
        audio=args.audio,
        vram_budget=args.vram_budget,
        ram_budget=args.ram_budget,
        python_exe=args.python_exe,
        tela_bin=args.tela_bin,
        tela_models_dir=args.tela_models,
        work_dir=args.work_dir,
        extra_options=backend_opts,
    )

    if not args.dry_run:
        if req.start_image is not None and not req.start_image.is_file():
            raise FileNotFoundError(f"Start image not found: {req.start_image}")
        if req.end_image is not None and not req.end_image.is_file():
            raise FileNotFoundError(f"End image not found: {req.end_image}")

    res = backend.generate(req, dry_run=args.dry_run)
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
