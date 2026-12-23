"""Pluggable Video Production Domain Backend Registry for BYOMocap.

Mirrors `ExtractionBackendRegistry` in `extraction_backends.py`:
  - Tier 1 (Config): Select `video_generation.backend` in YAML or `--backend <name>` on CLI.
  - Tier 2 (Plugin): Pass `--plugin path/to/my_video_backend.py` exposing `register(registry)`.
  - Built-in Backends:
      * `comfyui_minimax_h3`: backward-compatible ComfyUI HTTP MiniMax-H3 adapter (`i2v`/`flf2v`, raw prompt, `4n+1`).
      * `tela_minimax_h3`: native `tela` CUDA CLI backend (`17k+5` cadence, UTF-8 `@prompt_file`, isolated subprocess).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable, Protocol, runtime_checkable

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import contract_schemas as cs  # noqa: E402

PLUGIN_HASH_HEX_LEN = cs.PLUGIN_HASH_HEX_LEN
COMFYUI_H3_MIN_VRAM_GB = 20  # Minimum GPU VRAM enforced by `run_minimax_h3_video.py`
TELA_H3_MIN_VRAM_GB = 8  # Minimum consumer CUDA VRAM supported by `tela` INT8 streaming
COMFYUI_SUPPORTED_MODES: tuple[str, ...] = ("i2v", "flf2v")
TELA_SLICE1_SUPPORTED_MODES: tuple[str, ...] = ("i2v",)


@dataclass(frozen=True)
class VideoBackendCapabilities:
    """Declarative metadata describing a VideoBackend's modes and runtime characteristics."""

    name: str
    display_name: str
    supported_modes: tuple[str, ...]
    supports_multi_segment: bool
    min_vram_gb: int
    summary: str
    runtime_notes: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("VideoBackendCapabilities.name must be non-empty.")
        if not self.supported_modes:
            raise ValueError(f"VideoBackend {self.name!r} must declare at least one supported mode.")
        bad_modes = [m for m in self.supported_modes if m not in cs.VALID_VIDEO_MODES]
        if bad_modes:
            raise ValueError(
                f"VideoBackend {self.name!r} declares unknown mode(s) {bad_modes}; "
                f"expected subset of {sorted(cs.VALID_VIDEO_MODES)}."
            )
        if self.min_vram_gb < 1:
            raise ValueError(f"VideoBackend {self.name!r} min_vram_gb must be >= 1, got {self.min_vram_gb}.")


@dataclass
class VideoGenRequest:
    """Normalized request passed into any `VideoGenerationBackend` implementation."""

    out_mp4: Path
    prompt: str
    mode: str = ""
    start_image: Path | None = None
    end_image: Path | None = None
    refs: tuple[str, ...] = ()
    pins: str = ""
    segments: tuple[dict[str, Any], ...] = ()
    preset_path: str = ""
    width: int | None = None
    height: int | None = None
    frames: int | None = None
    steps: int | None = None
    seed: int | None = None
    audio: str | None = None
    vram_budget: str | None = None
    ram_budget: str | None = None
    python_exe: str = ""
    tela_bin: str = ""
    tela_models_dir: str = ""
    work_dir: str = ""
    extra_options: dict[str, Any] = field(default_factory=dict)


@dataclass
class VideoGenResult:
    """Standardized output artifact bundle produced by every `VideoGenerationBackend`."""

    backend: str
    mode: str
    out_mp4: Path
    prompt_file: Path | None = None
    resolved_frames: int | None = None
    commands: list[list[str]] = field(default_factory=list)
    env_overrides: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class VideoGenerationBackend(Protocol):
    """Protocol implemented by all built-in and third-party Video Production backends."""

    capabilities: VideoBackendCapabilities

    def build_commands(self, request: VideoGenRequest) -> list[list[str]]:
        """Return the ordered CLI commands required to execute video generation."""
        ...

    def generate(self, request: VideoGenRequest, *, dry_run: bool = False) -> VideoGenResult:
        """Execute video generation (or resolve dry-run plan) and emit the finalized MP4."""
        ...


def _resolve_python(python_exe: str) -> str:
    return python_exe.strip() if python_exe and python_exe.strip() else sys.executable


def _expand_user_bin(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("~"):
        return os.path.expanduser(cleaned)
    return cleaned


def resolve_tela_binary(tela_bin: str = "") -> str:
    """Resolve the `tela` executable from explicit flag -> `$TELA_BIN` -> `PATH` -> Windows `%LOCALAPPDATA%`."""
    if tela_bin and tela_bin.strip():
        return _expand_user_bin(tela_bin)
    env_bin = os.environ.get("TELA_BIN", "").strip()
    if env_bin:
        return _expand_user_bin(env_bin)
    on_path = shutil.which("tela")
    if on_path:
        return on_path
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            candidate = Path(local_app_data) / "tela" / "bin" / "tela.exe"
            if candidate.is_file():
                return str(candidate)
    return "tela"


def _resolve_preset_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p.resolve()
    repo_rel = (REPO_ROOT / raw_path).resolve()
    if repo_rel.is_file():
        return repo_rel
    return p


def _run_subprocess(cmd: list[str], *, label: str, env_overrides: dict[str, str] | None = None) -> None:
    print(f"[{label}] $ {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(cmd, check=False, env=env)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


class ComfyUIMiniMaxH3Backend:
    """Backward-compatible ComfyUI HTTP MiniMax-H3 adapter (`scripts/colab/run_minimax_h3_video.py`)."""

    capabilities = VideoBackendCapabilities(
        name="comfyui_minimax_h3",
        display_name="ComfyUI MiniMax-H3 (HTTP Graph Runner)",
        supported_modes=COMFYUI_SUPPORTED_MODES,
        supports_multi_segment=False,
        min_vram_gb=COMFYUI_H3_MIN_VRAM_GB,
        summary="Backward-compatible ComfyUI MiniMax-H3 runner supporting single-segment i2v and flf2v (4n+1 frames).",
        runtime_notes="Delegates directly to scripts/colab/run_minimax_h3_video.py; requires 20 GB+ CUDA GPU and ComfyUI.",
    )

    def _validate_request(self, request: VideoGenRequest) -> tuple[str, cs.ComfyUIVideoOptions]:
        mode = (request.mode.strip() or "i2v").lower()
        if request.segments:
            raise ValueError(
                "Backend 'comfyui_minimax_h3' does not support multi-segment requests; "
                "invoke single-segment i2v/flf2v runs or use 'tela_minimax_h3'."
            )
        if mode not in self.capabilities.supported_modes:
            raise ValueError(
                f"Backend 'comfyui_minimax_h3' does not support mode={mode!r}; "
                f"supported modes: {list(self.capabilities.supported_modes)}."
            )
        if request.start_image is None:
            raise ValueError(f"Backend 'comfyui_minimax_h3' mode={mode!r} requires --start-image.")
        if mode == "i2v" and request.end_image is not None:
            raise ValueError(
                "Backend 'comfyui_minimax_h3' received --end-image in mode='i2v'; pass --mode flf2v for FLF2V."
            )
        if mode == "flf2v" and request.end_image is None:
            raise ValueError("Backend 'comfyui_minimax_h3' mode='flf2v' requires --end-image.")
        if request.refs or request.pins.strip():
            raise ValueError("Backend 'comfyui_minimax_h3' does not support --ref or --pins inputs.")
        if not request.prompt or not request.prompt.strip():
            raise ValueError("Backend 'comfyui_minimax_h3' requires a non-empty prompt.")
        opts = cs.ComfyUIVideoOptions.from_dict(request.extra_options)
        return mode, opts

    def build_commands(self, request: VideoGenRequest) -> list[list[str]]:
        mode, opts = self._validate_request(request)
        py = _resolve_python(request.python_exe)
        width = request.width if request.width is not None else opts.width
        height = request.height if request.height is not None else opts.height
        length = request.frames if request.frames is not None else opts.length
        steps = request.steps if request.steps is not None else opts.steps
        seed = request.seed if request.seed is not None else opts.seed
        cs.validate_int(width, "width", min_value=1)
        cs.validate_int(height, "height", min_value=1)
        cs.validate_int(length, "length", min_value=1)
        cs.validate_int(steps, "steps", min_value=1)
        cs.validate_int(seed, "seed")

        assert request.start_image is not None
        cmd = [
            py,
            str(REPO_ROOT / "scripts/colab/run_minimax_h3_video.py"),
            "--start-image",
            str(request.start_image.resolve()),
        ]
        if mode == "flf2v" and request.end_image is not None:
            cmd.extend(["--end-image", str(request.end_image.resolve())])
        # Preserve raw prompt text and exact 4n+1 --length untouched for 100% ComfyUI/Colab compatibility.
        cmd.extend(
            [
                "--prompt",
                request.prompt,
                "--out-mp4",
                str(request.out_mp4.resolve()),
                "--width",
                str(width),
                "--height",
                str(height),
                "--length",
                str(length),
                "--steps",
                str(steps),
                "--seed",
                str(seed),
                "--port",
                str(opts.port),
                "--timeout",
                str(opts.timeout),
            ]
        )
        if opts.comfy_dir is not None:
            cmd.extend(["--comfy-dir", opts.comfy_dir])
        if opts.comfy_python is not None:
            cmd.extend(["--comfy-python", opts.comfy_python])
        if opts.model_cache_dir is not None:
            cmd.extend(["--model-cache-dir", opts.model_cache_dir])
        return [cmd]

    def generate(self, request: VideoGenRequest, *, dry_run: bool = False) -> VideoGenResult:
        mode, opts = self._validate_request(request)
        cmds = self.build_commands(request)
        length = request.frames if request.frames is not None else opts.length
        out_mp4 = request.out_mp4.resolve()
        if not dry_run:
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            for cmd in cmds:
                _run_subprocess(cmd, label="comfyui_minimax_h3")
        return VideoGenResult(
            backend=self.capabilities.name,
            mode=mode,
            out_mp4=out_mp4,
            prompt_file=None,
            resolved_frames=length,
            commands=cmds,
            env_overrides={},
            metadata={"length": length},
        )


class TelaMiniMaxH3Backend:
    """Native `tela` CUDA CLI MiniMax-H3 backend (Slice 1: single-stage `i2v`)."""

    capabilities = VideoBackendCapabilities(
        name="tela_minimax_h3",
        display_name="tela MiniMax-H3 (Native CUDA CLI)",
        supported_modes=TELA_SLICE1_SUPPORTED_MODES,
        supports_multi_segment=False,
        min_vram_gb=TELA_H3_MIN_VRAM_GB,
        summary="Standalone tela MiniMax-H3 backend with 17k+5 frame snapping, UTF-8 prompt files, and VRAM isolation.",
        runtime_notes=(
            "Runs `tela render` as an isolated subprocess with TELA_OVERWRITE=1, NO_COLOR=1, and --preview off "
            "so 100% of GPU VRAM is reclaimed on process exit (8 GB+ CUDA)."
        ),
    )

    def _resolve_plan(
        self, request: VideoGenRequest
    ) -> tuple[str, cs.TelaVideoOptions, cs.VideoPreset, Path, int, dict[str, str], list[str]]:
        opts = cs.TelaVideoOptions.from_dict(request.extra_options)
        preset_ref = request.preset_path.strip() or opts.preset
        preset = cs.VideoPreset.from_json_file(_resolve_preset_path(preset_ref))

        explicit_mode = (request.mode.strip() or (opts.mode or "").strip()).lower()
        mode = explicit_mode or preset.mode
        if request.segments:
            raise ValueError(
                "Multi-segment video generation is not yet enabled in `tela_minimax_h3` single-stage I2V mode."
            )
        if explicit_mode and explicit_mode != preset.mode:
            raise ValueError(
                f"Requested mode={explicit_mode!r} conflicts with VideoPreset {preset.name!r} mode={preset.mode!r}."
            )
        if mode not in self.capabilities.supported_modes:
            raise ValueError(
                f"Backend 'tela_minimax_h3' does not support mode={mode!r} in this slice; "
                f"supported modes: {list(self.capabilities.supported_modes)}."
            )
        if request.end_image is not None:
            raise ValueError("Backend 'tela_minimax_h3' mode='i2v' does not accept --end-image.")
        if request.refs or request.pins.strip():
            raise ValueError("Backend 'tela_minimax_h3' mode='i2v' does not accept --ref or --pins inputs.")
        if preset.window_frames > 0 or preset.guide_max_mp is not None or preset.keyframe_until is not None:
            raise ValueError(
                f"VideoPreset {preset.name!r} specifies Slice-2 fields "
                "(window_frames/guide_max_mp/keyframe_until) unsupported in single-stage i2v."
            )
        if request.start_image is None:
            raise ValueError("Backend 'tela_minimax_h3' mode='i2v' requires --start-image.")
        if not request.prompt or not request.prompt.strip():
            raise ValueError("Backend 'tela_minimax_h3' requires a non-empty prompt.")

        raw_frames = (
            request.frames
            if request.frames is not None
            else (opts.frames if opts.frames is not None else preset.frames)
        )
        if raw_frames is None:
            raise ValueError("Backend 'tela_minimax_h3' mode='i2v' requires a frame count >= 5.")
        snapped_frames = cs.snap_h3_frame_count(raw_frames)

        width = request.width if request.width is not None else (opts.width if opts.width is not None else preset.width)
        height = (
            request.height if request.height is not None else (opts.height if opts.height is not None else preset.height)
        )
        if (width is None) != (height is None):
            raise ValueError("width and height must be specified together or both omitted.")
        if width is not None and height is not None:
            w_val = cs.validate_int(width, "width", min_value=cs.H3_TELA_DIMENSION_MULTIPLE)
            h_val = cs.validate_int(height, "height", min_value=cs.H3_TELA_DIMENSION_MULTIPLE)
            if w_val % cs.H3_TELA_DIMENSION_MULTIPLE != 0 or h_val % cs.H3_TELA_DIMENSION_MULTIPLE != 0:
                raise ValueError(
                    f"width and height must be multiples of {cs.H3_TELA_DIMENSION_MULTIPLE}, got {w_val}x{h_val}."
                )
            width, height = w_val, h_val

        audio = (request.audio or opts.audio or preset.audio).strip().lower()
        if audio not in cs.VALID_TELA_AUDIO_MODES:
            raise ValueError(
                f"Invalid tela audio mode {audio!r}; expected one of {sorted(cs.VALID_TELA_AUDIO_MODES)}."
            )

        seed = request.seed if request.seed is not None else opts.seed
        cs.validate_int(seed, "seed", min_value=cs.TELA_SEED_MIN)

        steps_override = request.steps if request.steps is not None else opts.steps
        if steps_override is not None:
            cs.validate_int(steps_override, "steps", min_value=1)

        vram_budget = (
            request.vram_budget
            if request.vram_budget is not None
            else (opts.vram_budget if opts.vram_budget is not None else preset.vram_budget)
        )
        ram_budget = (
            request.ram_budget
            if request.ram_budget is not None
            else (opts.ram_budget if opts.ram_budget is not None else preset.ram_budget)
        )

        tela_bin = resolve_tela_binary(request.tela_bin or (opts.tela_bin or ""))
        tela_models_dir = (request.tela_models_dir or (opts.tela_models_dir or "")).strip()

        out_mp4 = request.out_mp4.resolve()
        prompt_dir = Path(request.work_dir).resolve() if request.work_dir.strip() else out_mp4.parent
        prompt_file = prompt_dir / f".{out_mp4.stem}_tela_prompt.txt"

        env_overrides: dict[str, str] = {
            "TELA_OVERWRITE": "1",
            "NO_COLOR": "1",
        }
        if tela_models_dir:
            env_overrides["TELA_MODELS"] = str(Path(tela_models_dir).expanduser())

        cmd: list[str] = [tela_bin, "render"]
        if tela_models_dir:
            cmd.extend(["--models", str(Path(tela_models_dir).expanduser())])
        if preset.tela_preset:
            cmd.extend(["--preset", preset.tela_preset])
        if preset.checkpoint:
            cmd.extend(["--checkpoint", preset.checkpoint])
        for q_spec in preset.quant:
            cmd.extend(["--quant", q_spec])
        if preset.spark != "auto":
            cmd.extend(["--spark", preset.spark])
        if preset.spectral != "off":
            cmd.extend(["--spectral", preset.spectral])
        for lora_spec in preset.loras:
            cmd.extend(["--lora", lora_spec])
        cmd.extend(["--sampler", preset.sampler, "--cfg", str(preset.cfg)])
        if preset.shift:
            cmd.extend(["--shift", preset.shift])
        if steps_override is not None:
            cmd.extend(["--steps", str(steps_override)])
        elif preset.knots:
            cmd.extend(["--knots", preset.knots])
        elif preset.steps is not None:
            cmd.extend(["--steps", str(preset.steps)])
        if vram_budget and vram_budget.strip().lower() != "auto":
            cmd.extend(["--vram-budget", vram_budget.strip()])
        if ram_budget and ram_budget.strip():
            cmd.extend(["--ram-budget", ram_budget.strip()])
        cmd.extend(
            [
                "--preview",
                cs.DEFAULT_TELA_PREVIEW_MODE,
                "--first-frame",
                str(request.start_image.resolve()),
            ]
        )
        if width is not None and height is not None:
            cmd.extend(["--size", f"{width}x{height}"])
        cmd.extend(
            [
                "--frames",
                str(snapped_frames),
                "--audio",
                audio,
                "--seed",
                str(seed),
                "--prompt",
                f"@{prompt_file}",
                "-o",
                str(out_mp4),
            ]
        )
        cmd.extend(preset.extra_args)
        return mode, opts, preset, prompt_file, snapped_frames, env_overrides, cmd

    def build_commands(self, request: VideoGenRequest) -> list[list[str]]:
        _, _, _, _, _, _, cmd = self._resolve_plan(request)
        return [cmd]

    def generate(self, request: VideoGenRequest, *, dry_run: bool = False) -> VideoGenResult:
        mode, _, preset, prompt_file, snapped_frames, env_overrides, cmd = self._resolve_plan(request)
        out_mp4 = request.out_mp4.resolve()
        if not dry_run:
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            prompt_file.parent.mkdir(parents=True, exist_ok=True)
            prompt_file.write_text(request.prompt, encoding="utf-8")
            try:
                _run_subprocess(cmd, label="tela_minimax_h3", env_overrides=env_overrides)
            finally:
                prompt_file.unlink(missing_ok=True)
        return VideoGenResult(
            backend=self.capabilities.name,
            mode=mode,
            out_mp4=out_mp4,
            prompt_file=prompt_file,
            resolved_frames=snapped_frames,
            commands=[cmd],
            env_overrides=env_overrides,
            metadata={"preset": preset.name},
        )


class VideoBackendRegistry:
    """Registry for built-in and `--plugin` Video Production backends."""

    def __init__(self) -> None:
        self._backends: dict[str, VideoGenerationBackend] = {}
        self._loaded_plugins: set[Path] = set()

    def register_backend(self, backend: VideoGenerationBackend, *, overwrite: bool = False) -> None:
        if not isinstance(backend, VideoGenerationBackend):
            raise TypeError(f"Expected a VideoGenerationBackend instance, got {type(backend).__name__}.")
        name = backend.capabilities.name.strip()
        if not name:
            raise ValueError("Video backend name must be non-empty.")
        if name in self._backends and not overwrite:
            raise ValueError(f"Video backend {name!r} is already registered.")
        self._backends[name] = backend

    def get(self, name: str) -> VideoGenerationBackend:
        key = name.strip()
        if key not in self._backends:
            avail = ", ".join(sorted(self._backends))
            raise KeyError(f"Unknown video backend {name!r}. Available backends: [{avail}]")
        return self._backends[key]

    def list_backends(self) -> list[VideoBackendCapabilities]:
        return sorted((b.capabilities for b in self._backends.values()), key=lambda c: c.name)

    def load_plugin(self, plugin_path: str | Path) -> Path:
        """Load a third-party video backend plugin `.py` exposing `register(registry)` safely and idempotently."""
        p = Path(plugin_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Video backend plugin not found: {p}")
        if p in self._loaded_plugins:
            return p
        local_dir = str(SCRIPT_DIR)
        if local_dir not in sys.path:
            sys.path.insert(0, local_dir)
        digest = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:PLUGIN_HASH_HEX_LEN]
        mod_name = f"byomocap_video_plugin_{p.stem}_{digest}"
        spec = importlib.util.spec_from_file_location(mod_name, str(p))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load video plugin spec from {p}")
        mod = importlib.util.module_from_spec(spec)
        # Register before exec_module so @dataclass + `from __future__ import annotations` resolves cleanly.
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
            register_fn: Callable[[VideoBackendRegistry], Any] | None = getattr(mod, "register", None)
            if not callable(register_fn):
                raise AttributeError(f"Video plugin {p} must define a callable `register(registry)` function.")
            register_fn(self)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
        self._loaded_plugins.add(p)
        return p


def create_default_video_registry() -> VideoBackendRegistry:
    """Create the default registry containing built-in Video Production backends."""
    reg = VideoBackendRegistry()
    reg.register_backend(ComfyUIMiniMaxH3Backend())
    reg.register_backend(TelaMiniMaxH3Backend())
    return reg


def load_video_plugin(plugin_path: str | Path, registry: VideoBackendRegistry) -> Path:
    """Convenience wrapper delegating to `registry.load_plugin(plugin_path)`."""
    return registry.load_plugin(plugin_path)
