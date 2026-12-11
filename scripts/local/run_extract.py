#!/usr/bin/env python3
"""Unified config-driven Domain 2 3D motion extraction CLI for BYOMocap.

Dispatches video -> 3D motion extraction through the pluggable `ExtractionBackendRegistry`:
  - `--backend flowhmr_wilor` (research default; SMPL-H + WiLoR-mini/MANO)
  - `--backend gem_soma` (commercial-clean; NVIDIA GEM-X SOMA-77 whole-body)
  - `--plugin path/to/custom_extractor.py` (register third-party backends)
  - `--commercial-only` (hard compliance guard blocking non-commercial backends)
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

from extraction_backends import (  # noqa: E402
    VALID_CAMERA_MODES,
    ExtractionRequest,
    create_default_registry,
    load_extractor_plugin,
)


def load_extraction_config(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Pipeline config not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {p}, got {type(raw).__name__}")
    section = raw.get("extraction")
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError(f"Expected YAML mapping under `extraction:` in {p}, got {type(section).__name__}")
    backends = section.get("backends")
    if backends is not None and not isinstance(backends, dict):
        raise ValueError(
            f"Expected YAML mapping under `extraction.backends:` in {p}, got {type(backends).__name__}"
        )
    return section


def _probe_video_fps(video_path: Path) -> float | None:
    """Lightweight video-stream FPS probe via `imageio_ffmpeg` (header-only; never loads full file into RAM)."""
    if not video_path.is_file():
        return None
    try:
        import imageio_ffmpeg

        gen = imageio_ffmpeg.read_frames(str(video_path))
        try:
            meta = next(gen)
        finally:
            gen.close()
        fps = meta.get("fps")
        if fps is not None and 1.0 <= float(fps) <= 240.0:
            return round(float(fps), 3)
    except Exception:
        return None
    return None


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
    ap = argparse.ArgumentParser(description="BYOMocap — Pluggable Domain 2 3D Motion Extractor CLI")
    ap.add_argument("--video", default="", help="Input 1080p slow-motion video path (.mp4)")
    ap.add_argument("--out-dir", default="outputs/extract", help="Output directory for canonical NPZ & metadata")
    ap.add_argument("--tag", default="clip", help="Clip identifier prefix for output artifacts")
    ap.add_argument("--backend", default=None, help="Extraction backend name (overrides config `extraction.backend`)")
    ap.add_argument("--config", default=None, help="Optional pipeline YAML config (reads `extraction:` section)")
    ap.add_argument("--plugin", action="append", default=[], help="Optional Python extractor plugin (`register(registry)`)")
    ap.add_argument(
        "--camera-mode",
        default=None,
        choices=tuple(sorted(VALID_CAMERA_MODES)),
        help="Camera motion mode ('static' for fixed tripod/Jet studio rig, 'dynamic' for moving camera)",
    )
    ap.add_argument("--work-dir", default="", help="Optional backend working directory")
    ap.add_argument("--python-exe", default="", help="Optional isolated Python executable for backend subprocesses")
    ap.add_argument(
        "--postprocess",
        dest="postprocess",
        action="store_true",
        default=None,
        help="Override backend postprocessing option on (for backends supporting postprocess such as gem_soma)",
    )
    ap.add_argument(
        "--no-postprocess",
        dest="postprocess",
        action="store_false",
        help="Override backend postprocessing option off",
    )
    ap.add_argument(
        "--commercial-only",
        action="store_true",
        help="Refuse to run any backend whose license_tier is not 'commercial_clean'",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print resolved commands and output paths without executing")
    ap.add_argument(
        "--result-json",
        default="",
        help="Optional output path to atomically write the structured extraction result JSON (avoids stdout log scraping)",
    )
    ap.add_argument("--list-backends", action="store_true", help="List available extraction backends as JSON and exit")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    registry = create_default_registry()
    for plugin in args.plugin:
        load_extractor_plugin(plugin, registry)

    if args.list_backends:
        caps = [
            {
                "name": c.name,
                "display_name": c.display_name,
                "license_tier": c.license_tier,
                "source_skeleton": c.source_skeleton,
                "includes_native_hands": c.includes_native_hands,
                "supports_static_camera": c.supports_static_camera,
                "native_fps": c.native_fps,
                "summary": c.summary,
                "upstream_license_notes": c.upstream_license_notes,
            }
            for c in registry.list_backends(commercial_only=args.commercial_only)
        ]
        print(json.dumps(caps, indent=2))
        return 0

    if not args.video:
        ap.error("--video is required unless --list-backends is specified.")

    cfg_ext = load_extraction_config(args.config)
    raw_backend = args.backend if args.backend is not None else cfg_ext.get("backend")
    if raw_backend is None or (isinstance(raw_backend, str) and not raw_backend.strip()):
        backend_name = "flowhmr_wilor"
    elif isinstance(raw_backend, str):
        backend_name = raw_backend.strip()
    else:
        raise ValueError(f"`extraction.backend` must be a string, got {type(raw_backend).__name__}")

    raw_cam = args.camera_mode if args.camera_mode is not None else cfg_ext.get("camera_mode")
    if raw_cam is None or (isinstance(raw_cam, str) and not raw_cam.strip()):
        camera_mode = "static"
    elif isinstance(raw_cam, str):
        camera_mode = raw_cam.strip()
    else:
        raise ValueError(f"`extraction.camera_mode` must be a string, got {type(raw_cam).__name__}")
    if camera_mode not in VALID_CAMERA_MODES:
        raise ValueError(
            f"Unsupported camera_mode={camera_mode!r}; expected one of {sorted(VALID_CAMERA_MODES)}."
        )

    backends_cfg = cfg_ext.get("backends") or {}
    raw_backend_opts = backends_cfg.get(backend_name)
    if raw_backend_opts is None:
        backend_opts: dict[str, Any] = {}
    elif isinstance(raw_backend_opts, dict):
        backend_opts = dict(raw_backend_opts)
    else:
        raise ValueError(
            f"Expected YAML mapping under `extraction.backends.{backend_name}:`, "
            f"got {type(raw_backend_opts).__name__}"
        )

    if args.postprocess is not None:
        if backend_name == "flowhmr_wilor":
            print(
                "[WARN] `--postprocess`/`--no-postprocess` is not used by backend `flowhmr_wilor` and will be ignored.",
                file=sys.stderr,
                flush=True,
            )
        else:
            backend_opts["postprocess"] = bool(args.postprocess)

    backend = registry.get(backend_name, commercial_only=args.commercial_only)
    req = ExtractionRequest(
        video_path=Path(args.video),
        out_dir=Path(args.out_dir),
        tag=args.tag,
        camera_mode=camera_mode,
        python_exe=args.python_exe,
        work_dir=args.work_dir,
        config_path=args.config or "",
        extra_options=backend_opts,
    )

    if backend.capabilities.native_fps is not None:
        in_fps = _probe_video_fps(req.video_path)
        if in_fps is not None and abs(in_fps - backend.capabilities.native_fps) >= 0.5:
            print(
                f"[FPS-ADVISORY] Input video is ~{in_fps:.2f} fps while backend `{backend.capabilities.name}` "
                f"operates natively at {backend.capabilities.native_fps:.1f} fps; upstream will internally resample "
                "(prefer native 30 fps generation when supported by your video model; avoid pixel-space optical-flow "
                "interpolation before 3D extraction).",
                file=sys.stderr,
                flush=True,
            )

    if args.dry_run:
        cmds = backend.build_commands(req)
        res = backend.extract(req, dry_run=True)
        payload = {
            "backend": backend.capabilities.name,
            "license_tier": backend.capabilities.license_tier,
            "source_skeleton": backend.capabilities.source_skeleton,
            "canonical_npz": str(res.canonical_npz),
            "native_sidecar_path": str(res.native_sidecar_path) if res.native_sidecar_path else "",
            "commands": cmds,
        }
        _write_result_json(args.result_json, payload)
        print(json.dumps(payload, indent=2))
        return 0

    if not req.video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {req.video_path}")

    res = backend.extract(req, dry_run=False)
    payload = {
        "backend": res.backend,
        "license_tier": res.license_tier,
        "canonical_npz": str(res.canonical_npz),
        "native_sidecar_path": str(res.native_sidecar_path) if res.native_sidecar_path else "",
        "meta_json_path": str(res.meta_json_path) if res.meta_json_path else "",
    }
    _write_result_json(args.result_json, payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
