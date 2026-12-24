"""Pluggable Video Production Domain Backend Registry for BYOMocap.

Mirrors `ExtractionBackendRegistry` in `extraction_backends.py`:
  - Tier 1 (Config): Select `video_generation.backend` in YAML or `--backend <name>` on CLI.
  - Tier 2 (Plugin): Pass `--plugin path/to/my_video_backend.py` exposing `register(registry)`.
  - Built-in Backends:
      * `comfyui_minimax_h3`: backward-compatible ComfyUI HTTP MiniMax-H3 adapter (`i2v`/`flf2v`, raw prompt, `4n+1`).
      * `tela_minimax_h3`: native `tela` CUDA CLI backend (`i2v`, multi-stage `flf2v` + splice, `ref2va`, `viggle_swap`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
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
import prompt_formatters as pf  # noqa: E402

PLUGIN_HASH_HEX_LEN = cs.PLUGIN_HASH_HEX_LEN
COMFYUI_H3_MIN_VRAM_GB = 20  # Minimum GPU VRAM enforced by `run_minimax_h3_video.py`
TELA_H3_MIN_VRAM_GB = 8  # Minimum consumer CUDA VRAM supported by `tela` INT8 streaming
COMFYUI_SUPPORTED_MODES: tuple[str, ...] = ("i2v", "flf2v")
TELA_SUPPORTED_MODES: tuple[str, ...] = ("i2v", "flf2v", "ref2va", "viggle_swap")

# Default generic VideoPreset JSON path per `tela_minimax_h3` operating mode
DEFAULT_TELA_MODE_PRESETS: dict[str, str] = {
    "i2v": cs.DEFAULT_TELA_I2V_PRESET_PATH,
    "flf2v": "configs/video_presets/tela_fl2va_flf2v_int8.json",
    "ref2va": "configs/video_presets/tela_ref2va_spectral_int8.json",
    "viggle_swap": "configs/video_presets/tela_viggle_swap_int8.json",
}

# `tela` upfront compatibility rules (verified against upstream `models/h3/options.cpp`, `geometry.cpp`, `render_spec.cpp`)
SPECTRAL_SUPPORTED_SAMPLERS: frozenset[str] = frozenset({"lcm", "euler", "piflow", "res_multistep", "dpmpp_2m"})
SPECTRAL_CONFLICTING_EXTRA_FLAGS: frozenset[str] = frozenset(
    {
        "--window-frames",
        "--extend",
        "--guidance",
        "--slg",
        "--dub",
        "--canvas",
        "--mask",
        "--facefix",
        "--controlnet",
        "--latent-upscaler",
        "--stop-after-step",
        "--resume-step",
        "--diff-diffusion",
        "--denoise",
    }
)
TELA_OFF_VALUES: frozenset[str] = frozenset({"off", "none", "false", "0"})
TELA_ON_VALUES: frozenset[str] = frozenset({"on", "true", "1"})
LOW_BIT_DIT_QUANTS: frozenset[str] = frozenset({"w4a4", "w4a8", "nvfp4", "nvfp4a8"})
LOW_BIT_ALLOWED_LORA_MODES: frozenset[str] = frozenset({"branch", "ref"})
UNPINNED_PIN_TOKENS: frozenset[str] = frozenset({"none", "off", "-", "x"})
# Exact media extensions accepted by upstream `tela` `render_spec.cpp:366-375`
VIDEO_REF_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi"})
IMAGE_REF_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
AUDIO_REF_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"})
VALID_SEGMENT_KEYS: frozenset[str] = frozenset({"start_image", "end_image", "prompt", "frames", "seed"})
MIN_SPLICE_SEGMENTS = 2  # Multi-segment splice activates when >= 2 FLF2V segments are rendered
WINDOWS_DRIVE_PREFIX_LEN = 2  # Length of `C:` Windows drive prefix when splitting `:modifier` suffixes
LORA_MODE_FIELD_COUNT = 3  # `file:strength:mode` LoRA spec token count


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
    prompt: str = ""
    mode: str = ""
    start_image: Path | None = None
    end_image: Path | None = None
    refs: tuple[str, ...] = ()
    pins: str = ""
    segments: tuple[dict[str, Any], ...] = ()
    preset_path: str = ""
    prompt_spec: cs.PromptSpec | None = None
    prompt_format: str = ""
    prompt_registry: pf.PromptFormatterRegistry | None = None
    negative_prompt: str = ""
    width: int | None = None
    height: int | None = None
    frames: int | None = None
    steps: int | None = None
    seed: int | None = None
    audio: str | None = None
    spectral: str | None = None
    keyframe_until: float | None = None
    drop_seam_frames: int | None = None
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


def split_ref_spec(spec: str) -> tuple[str, str]:
    """Split `<path>[:modifiers...]` after the last path separator (matching upstream `render_spec.cpp:383`)."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Reference spec must be non-empty.")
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
        return cleaned, ""
    path_part = cleaned[:colon_idx].strip()
    suffix = cleaned[colon_idx:]
    if not path_part or suffix == ":" or any(not tok for tok in suffix[1:].split(":")):
        raise ValueError(f"Malformed reference spec {spec!r}; empty path or trailing colon modifier.")
    return path_part, suffix


def _classify_refs(refs: tuple[str, ...]) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return `(resolved_ref_args, image_refs, video_refs, audio_refs)` from normalized `--ref` specs."""
    resolved_args: list[str] = []
    image_refs: list[str] = []
    video_refs: list[str] = []
    audio_refs: list[str] = []
    for raw_spec in refs:
        path_part, suffix = split_ref_spec(raw_spec)
        resolved_path = str(Path(path_part).expanduser().resolve())
        resolved_spec = f"{resolved_path}{suffix}"
        ext = Path(path_part).suffix.lower()
        resolved_args.append(resolved_spec)
        if ext in VIDEO_REF_EXTENSIONS:
            video_refs.append(resolved_spec)
        elif ext in IMAGE_REF_EXTENSIONS:
            image_refs.append(resolved_spec)
        elif ext in AUDIO_REF_EXTENSIONS:
            audio_refs.append(resolved_spec)
        else:
            raise ValueError(
                f"Unsupported reference file extension {ext!r} in --ref {raw_spec!r}; "
                "expected a tela-supported image, video, or audio extension."
            )
    return resolved_args, image_refs, video_refs, audio_refs


def _extra_args_flag_map(extra_args: tuple[str, ...]) -> dict[str, list[str]]:
    """Extract normalized `--flag-name` keys (underscores mapped to hyphens) and immediate values."""
    flags: dict[str, list[str]] = {}
    idx = 0
    while idx < len(extra_args):
        tok = extra_args[idx].strip()
        if tok.startswith("--"):
            if "=" in tok:
                flag, val = tok.split("=", 1)
                norm_flag = "--" + flag[2:].lower().replace("_", "-")
                flags.setdefault(norm_flag, []).append(val.strip().lower())
            else:
                norm_flag = "--" + tok[2:].lower().replace("_", "-")
                val = ""
                if idx + 1 < len(extra_args) and not extra_args[idx + 1].strip().startswith("--"):
                    val = extra_args[idx + 1].strip().lower()
                    idx += 1
                flags.setdefault(norm_flag, []).append(val)
        idx += 1
    return flags


def _is_low_bit_dit(preset: cs.VideoPreset, extra_flags: dict[str, list[str]]) -> bool:
    for q_spec in preset.quant:
        part, qtype = q_spec.split("=", 1)
        if part == "dit" and qtype in LOW_BIT_DIT_QUANTS:
            return True
    for q_extra in extra_flags.get("--quant", []):
        if "=" in q_extra:
            part, qtype = q_extra.split("=", 1)
            if part.strip() == "dit" and qtype.strip() in LOW_BIT_DIT_QUANTS:
                return True
    ckpt_low = preset.checkpoint.lower()
    return "int4" in ckpt_low or "nvfp4" in ckpt_low or "w4a4" in ckpt_low


def _lora_apply_mode(lora_spec: str) -> str:
    """Return effective `tela` LoRA apply mode (omitted 3rd field defaults to `fold` per `lora/lora.h:33`)."""
    cleaned = lora_spec.strip()
    last_sep = max(cleaned.rfind("/"), cleaned.rfind("\\"))
    search_start = last_sep + 1 if last_sep >= 0 else 0
    if (
        search_start == 0
        and len(cleaned) >= WINDOWS_DRIVE_PREFIX_LEN
        and cleaned[0].isalpha()
        and cleaned[1] == ":"
    ):
        search_start = WINDOWS_DRIVE_PREFIX_LEN
    tail = cleaned[search_start:]
    parts = tail.split(":")
    if len(parts) >= LORA_MODE_FIELD_COUNT:
        return parts[LORA_MODE_FIELD_COUNT - 1].strip().lower()
    return "fold"


def _is_positive_float_str(val: str) -> bool:
    try:
        return float(val) > 0.0
    except ValueError:
        return False


def _is_less_than_one_float_str(val: str) -> bool:
    try:
        return float(val) < 1.0
    except ValueError:
        return False


def _validate_pins(
    pins_raw: str,
    *,
    num_image_refs: int,
    has_first_frame: bool,
    has_last_frame: bool,
    snapped_frames: int | None,
) -> str:
    """Validate `tela` `--pins` upfront (matching upstream `models/h3/geometry.cpp:291-310`)."""
    cleaned = pins_raw.strip()
    if not cleaned:
        return ""
    tokens = [tok.strip() for tok in cleaned.split(",")]
    if len(tokens) != num_image_refs:
        raise ValueError(
            f"--pins must specify one entry per raw --ref image ({len(tokens)} pins for {num_image_refs} image refs)."
        )
    seen_pinned: set[int] = set()
    normalized: list[str] = []
    for raw_tok in tokens:
        if not raw_tok:
            raise ValueError(f"Empty entry in --pins={pins_raw!r}; use 'none' to leave an image unpinned.")
        low = raw_tok.lower()
        if low in UNPINNED_PIN_TOKENS:
            normalized.append("none")
            continue
        try:
            idx = int(raw_tok)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --pins token {raw_tok!r}; expected a non-negative frame index or 'none'."
            ) from exc
        if idx < 0:
            raise ValueError(f"--pins index must be >= 0 (or 'none'), got {idx}.")
        if has_first_frame and idx == 0:
            raise ValueError("--pins index 0 collides with --first-frame.")
        if snapped_frames is not None:
            if idx >= snapped_frames:
                raise ValueError(f"--pins index {idx} must be < snapped frame count ({snapped_frames}).")
            if has_last_frame and idx == snapped_frames - 1:
                raise ValueError(f"--pins index {idx} collides with --last-frame (frame {snapped_frames - 1}).")
        if idx in seen_pinned:
            raise ValueError(f"Duplicate keyframe index {idx} in --pins={pins_raw!r}.")
        seen_pinned.add(idx)
        normalized.append(str(idx))
    if not seen_pinned:
        raise ValueError("--pins leaves every reference image unpinned; omit --pins instead.")
    return ",".join(normalized)


def _resolve_preset_path(raw_path: str) -> Path:
    p = Path(raw_path).expanduser()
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


def _compile_request_prompt(
    *,
    raw_prompt: str,
    prompt_spec: cs.PromptSpec | None,
    explicit_format: str,
    preset_format: str,
    context: pf.PromptFormatContext,
    prompt_registry: pf.PromptFormatterRegistry | None,
    label: str,
) -> tuple[str, pf.CompiledPrompt | None]:
    """Enforce prompt vs. prompt_spec mutual exclusivity and compile PromptSpec when supplied."""
    has_raw = bool(raw_prompt and raw_prompt.strip())
    if has_raw and prompt_spec is not None:
        raise ValueError(f"{label} cannot specify both raw `prompt` and `prompt_spec` (mutually exclusive).")
    if prompt_spec is None:
        if explicit_format and explicit_format.strip():
            raise ValueError(
                f"{label} received `prompt_format={explicit_format!r}` without `prompt_spec` "
                "(raw prompts are passed verbatim without reformatting)."
            )
        if not has_raw:
            raise ValueError(f"{label} requires a non-empty prompt or prompt_spec.")
        return raw_prompt, None
    reg = prompt_registry if prompt_registry is not None else pf.create_default_prompt_formatter_registry()
    compiled = reg.compile(
        prompt_spec,
        context,
        explicit_format=explicit_format,
        preset_format=preset_format,
    )
    return compiled.prompt_text, compiled


def attach_compiled_prompt_metadata(metadata: dict[str, Any], compiled: pf.CompiledPrompt | None) -> None:
    if compiled is None:
        return
    metadata["prompt_format"] = compiled.formatter
    metadata["compiled_prompt"] = compiled.prompt_text
    if compiled.negative_prompt:
        metadata["negative_prompt"] = compiled.negative_prompt
    if compiled.metadata:
        metadata["prompt_metadata"] = dict(compiled.metadata)


def compile_video_request_prompt(
    backend: VideoGenerationBackend,
    request: VideoGenRequest,
    *,
    prompt_registry: pf.PromptFormatterRegistry | None = None,
) -> tuple[VideoGenRequest, pf.CompiledPrompt | None]:
    """Compile `request.prompt_spec` once at the CLI/orchestrator boundary so all backends receive plain text."""
    has_raw = bool(request.prompt and request.prompt.strip())
    if has_raw and request.prompt_spec is not None:
        raise ValueError(
            f"Backend {backend.capabilities.name!r} cannot specify both raw `prompt` and `prompt_spec` "
            "(mutually exclusive)."
        )
    if request.prompt_spec is None:
        if request.prompt_format and request.prompt_format.strip():
            raise ValueError(
                f"Backend {backend.capabilities.name!r} received `prompt_format={request.prompt_format!r}` "
                "without `prompt_spec` (raw prompts are passed verbatim without reformatting)."
            )
        return request, None

    # Multi-segment FLF2V on TelaMiniMaxH3Backend compiles top-level prompt_spec per segment using each segment's frames.
    if request.segments and isinstance(backend, TelaMiniMaxH3Backend):
        return request, None

    reg = prompt_registry or request.prompt_registry or pf.create_default_prompt_formatter_registry()
    resolve_ctx = getattr(backend, "resolve_prompt_context", None)
    if callable(resolve_ctx):
        ctx, preset_fmt = resolve_ctx(request)
    else:
        eff_mode = request.mode.strip().lower() or backend.capabilities.supported_modes[0]
        if request.refs:
            _, img_refs, vid_refs, aud_refs = _classify_refs(request.refs)
        else:
            img_refs, vid_refs, aud_refs = [], [], []
        ctx = pf.PromptFormatContext(
            backend=backend.capabilities.name,
            mode=eff_mode,
            frames=request.frames,
            has_start_image=request.start_image is not None,
            has_end_image=request.end_image is not None,
            num_image_refs=len(img_refs),
            num_video_refs=len(vid_refs),
            num_audio_refs=len(aud_refs),
        )
        preset_fmt = ""

    compiled = reg.compile(
        request.prompt_spec,
        ctx,
        explicit_format=request.prompt_format,
        preset_format=preset_fmt,
    )
    compiled_req = replace(
        request,
        prompt=compiled.prompt_text,
        prompt_spec=None,
        prompt_format="",
        negative_prompt=compiled.negative_prompt,
    )
    return compiled_req, compiled


@dataclass(frozen=True)
class _ComfyExecPlan:
    mode: str
    length: int
    commands: list[list[str]]
    metadata: dict[str, Any]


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

    def _validate_inputs(self, request: VideoGenRequest) -> tuple[str, cs.ComfyUIVideoOptions, int]:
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
        opts = cs.ComfyUIVideoOptions.from_dict(request.extra_options)
        length = request.frames if request.frames is not None else opts.length
        cs.validate_int(length, "length", min_value=1)
        return mode, opts, length

    def resolve_prompt_context(self, request: VideoGenRequest) -> tuple[pf.PromptFormatContext, str]:
        mode, _opts, length = self._validate_inputs(request)
        return (
            pf.PromptFormatContext(
                backend=self.capabilities.name,
                mode=mode,
                frames=length,
                has_start_image=True,
                has_end_image=(mode == "flf2v" and request.end_image is not None),
            ),
            "",
        )

    def _resolve_plan(self, request: VideoGenRequest) -> _ComfyExecPlan:
        mode, opts, length = self._validate_inputs(request)
        prompt_ctx = pf.PromptFormatContext(
            backend=self.capabilities.name,
            mode=mode,
            frames=length,
            has_start_image=True,
            has_end_image=(mode == "flf2v" and request.end_image is not None),
        )
        prompt_text, compiled = _compile_request_prompt(
            raw_prompt=request.prompt,
            prompt_spec=request.prompt_spec,
            explicit_format=request.prompt_format,
            preset_format="",
            context=prompt_ctx,
            prompt_registry=request.prompt_registry,
            label="Backend 'comfyui_minimax_h3'",
        )
        py = _resolve_python(request.python_exe)
        width = request.width if request.width is not None else opts.width
        height = request.height if request.height is not None else opts.height
        steps = request.steps if request.steps is not None else opts.steps
        seed = request.seed if request.seed is not None else opts.seed
        cs.validate_int(width, "width", min_value=1)
        cs.validate_int(height, "height", min_value=1)
        cs.validate_int(steps, "steps", min_value=1)
        cs.validate_int(seed, "seed")

        assert request.start_image is not None
        cmd = [
            py,
            str(REPO_ROOT / "scripts/colab/run_minimax_h3_video.py"),
            "--start-image",
            str(request.start_image.expanduser().resolve()),
        ]
        if mode == "flf2v" and request.end_image is not None:
            cmd.extend(["--end-image", str(request.end_image.expanduser().resolve())])
        # Preserve raw prompt text and exact 4n+1 --length untouched for 100% ComfyUI/Colab compatibility.
        cmd.extend(
            [
                "--prompt",
                prompt_text,
                "--out-mp4",
                str(request.out_mp4.expanduser().resolve()),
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

        meta: dict[str, Any] = {"length": length}
        attach_compiled_prompt_metadata(meta, compiled)
        eff_neg = compiled.negative_prompt if compiled is not None else request.negative_prompt.strip()
        if eff_neg:
            meta["warnings"] = [
                "Backend 'comfyui_minimax_h3' does not accept a separate negative_prompt; kept in metadata only."
            ]
        return _ComfyExecPlan(mode=mode, length=length, commands=[cmd], metadata=meta)

    def build_commands(self, request: VideoGenRequest) -> list[list[str]]:
        return self._resolve_plan(request).commands

    def generate(self, request: VideoGenRequest, *, dry_run: bool = False) -> VideoGenResult:
        plan = self._resolve_plan(request)
        out_mp4 = request.out_mp4.expanduser().resolve()
        if not dry_run:
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            for cmd in plan.commands:
                _run_subprocess(cmd, label="comfyui_minimax_h3")
        return VideoGenResult(
            backend=self.capabilities.name,
            mode=plan.mode,
            out_mp4=out_mp4,
            prompt_file=None,
            resolved_frames=plan.length,
            commands=plan.commands,
            env_overrides={},
            metadata=plan.metadata,
        )


@dataclass(frozen=True)
class _TelaExecPlan:
    mode: str
    preset: cs.VideoPreset
    commands: list[list[str]]
    prompt_writes: list[tuple[Path, str]]
    temp_segment_mp4s: list[Path]
    env_overrides: dict[str, str]
    resolved_frames: int | None
    primary_prompt_file: Path | None
    metadata: dict[str, Any]


class TelaMiniMaxH3Backend:
    """Native `tela` CUDA CLI MiniMax-H3 backend (`i2v`, multi-stage `flf2v` + splice, `ref2va`, `viggle_swap`)."""

    capabilities = VideoBackendCapabilities(
        name="tela_minimax_h3",
        display_name="tela MiniMax-H3 (Native CUDA CLI)",
        supported_modes=TELA_SUPPORTED_MODES,
        supports_multi_segment=True,
        min_vram_gb=TELA_H3_MIN_VRAM_GB,
        summary=(
            "Standalone tela MiniMax-H3 backend supporting single-stage i2v, multi-stage flf2v with "
            "seam-deduplicated splicing, single-pass ref2va, and viggle_swap."
        ),
        runtime_notes=(
            "Runs `tela render` (and optional `splice_video_segments.py`) as isolated subprocesses with "
            "TELA_OVERWRITE=1, NO_COLOR=1, and --preview off so 100% of GPU VRAM is reclaimed on exit (8 GB+ CUDA)."
        ),
    )

    def _select_preset(self, request: VideoGenRequest, opts: cs.TelaVideoOptions) -> tuple[str, cs.VideoPreset]:
        req_mode = request.mode.strip().lower()
        opts_mode = (opts.mode or "").strip().lower()
        has_explicit_preset = bool(request.preset_path.strip())

        if has_explicit_preset:
            preset_ref = request.preset_path.strip()
            # Explicit CLI --preset overrides YAML opts.mode unless CLI --mode was also explicitly passed.
            explicit_mode = req_mode
        else:
            explicit_mode = req_mode or opts_mode
            if (
                explicit_mode
                and explicit_mode in DEFAULT_TELA_MODE_PRESETS
                and opts.preset == cs.DEFAULT_TELA_I2V_PRESET_PATH
            ):
                preset_ref = DEFAULT_TELA_MODE_PRESETS[explicit_mode]
            else:
                preset_ref = opts.preset

        preset = cs.VideoPreset.from_json_file(_resolve_preset_path(preset_ref))
        mode = explicit_mode or preset.mode
        if explicit_mode and explicit_mode != preset.mode:
            raise ValueError(
                f"Requested mode={explicit_mode!r} conflicts with VideoPreset {preset.name!r} mode={preset.mode!r}."
            )
        if mode not in self.capabilities.supported_modes:
            raise ValueError(
                f"Backend 'tela_minimax_h3' does not support mode={mode!r}; "
                f"supported modes: {list(self.capabilities.supported_modes)}."
            )
        return mode, preset

    def _validate_compatibility(
        self,
        *,
        mode: str,
        preset: cs.VideoPreset,
        spectral: str,
        keyframe_until: float | None,
        steps_override: int | None,
        extra_flags: dict[str, list[str]],
    ) -> None:
        # 1. --steps vs --knots mutual exclusion (including extra_args & preset.steps)
        has_steps_extra = "--steps" in extra_flags
        has_knots_extra = "--knots" in extra_flags
        if has_steps_extra and has_knots_extra:
            raise ValueError("Cannot pass both --steps and --knots in extra_args (mutually exclusive in tela).")
        if steps_override is not None and has_knots_extra:
            raise ValueError("Cannot combine --steps override with --knots in extra_args (mutually exclusive in tela).")
        if preset.steps is not None and has_knots_extra:
            raise ValueError("Cannot combine preset `steps` with --knots in extra_args (mutually exclusive in tela).")
        if preset.knots and has_steps_extra and steps_override is None:
            raise ValueError("Cannot combine preset `knots` with --steps in extra_args (mutually exclusive in tela).")

        # 2. INT4 / NVFP4 DiT requires explicit `:branch` (or `:ref`) LoRAs — omitted apply mode defaults to `:fold`
        if _is_low_bit_dit(preset, extra_flags):
            all_loras = list(preset.loras) + [
                val for val in extra_flags.get("--lora", []) if val and val not in ("none", "off")
            ]
            for lora_spec in all_loras:
                apply_mode = _lora_apply_mode(lora_spec)
                if apply_mode not in LOW_BIT_ALLOWED_LORA_MODES:
                    raise ValueError(
                        f"INT4/NVFP4 DiT checkpoint/quant in preset {preset.name!r} rejects `{apply_mode}` LoRA "
                        f"{lora_spec!r}; use `:branch` instead."
                    )

        # 3. Complete upfront --spectral compatibility matrix (upstream models/h3/options.cpp:1009-1037)
        remake_vals = extra_flags.get("--remake", [])
        if mode == "viggle_swap" and remake_vals and remake_vals[-1] in TELA_OFF_VALUES:
            raise ValueError("Cannot disable --remake via extra_args in mode='viggle_swap'.")
        remake_enabled_in_extra = bool(remake_vals) and remake_vals[-1] not in TELA_OFF_VALUES
        is_remake = (
            mode == "viggle_swap"
            or preset.tela_preset.lower() == "viggle-remake"
            or remake_enabled_in_extra
        )
        effective_spectral = extra_flags["--spectral"][-1] if extra_flags.get("--spectral") else spectral
        effective_sampler = extra_flags["--sampler"][-1] if extra_flags.get("--sampler") else preset.sampler
        kf_extra_vals = extra_flags.get("--keyframe-until", [])
        if kf_extra_vals:
            effective_kf_active = _is_positive_float_str(kf_extra_vals[-1])
        else:
            effective_kf_active = keyframe_until is not None and keyframe_until > 0.0

        if effective_spectral not in TELA_OFF_VALUES:
            if is_remake:
                raise ValueError("--spectral cannot be combined with --remake / viggle_swap.")
            if effective_kf_active:
                raise ValueError("--spectral cannot be combined with --keyframe-until > 0.")
            if preset.window_frames > 0:
                raise ValueError("--spectral cannot be combined with --window-frames > 0.")
            for bad_flag in sorted(SPECTRAL_CONFLICTING_EXTRA_FLAGS):
                if bad_flag not in extra_flags:
                    continue
                vals = extra_flags[bad_flag]
                last_val = vals[-1]
                if bad_flag == "--diff-diffusion":
                    if last_val not in TELA_ON_VALUES:
                        continue
                elif bad_flag == "--denoise":
                    if not _is_less_than_one_float_str(last_val):
                        continue
                elif bad_flag == "--guidance":
                    if last_val in ("off", "linear", "none"):
                        continue
                elif bad_flag == "--slg":
                    if last_val in ("off", "none"):
                        continue
                elif bad_flag in ("--window-frames", "--stop-after-step", "--resume-step"):
                    if not _is_positive_float_str(last_val):
                        continue
                else:
                    if last_val in TELA_OFF_VALUES:
                        continue
                raise ValueError(f"--spectral cannot be combined with {bad_flag}.")
            if effective_sampler not in SPECTRAL_SUPPORTED_SAMPLERS:
                raise ValueError(
                    f"--spectral requires a supported sampler {sorted(SPECTRAL_SUPPORTED_SAMPLERS)}, "
                    f"got sampler={effective_sampler!r}."
                )

    def _build_render_cmd(
        self,
        *,
        mode: str,
        tela_bin: str,
        tela_models_dir: str,
        preset: cs.VideoPreset,
        extra_flags: dict[str, list[str]],
        spectral: str,
        keyframe_until: float | None,
        steps_override: int | None,
        vram_budget: str,
        ram_budget: str,
        width: int | None,
        height: int | None,
        snapped_frames: int | None,
        audio: str,
        seed: int,
        start_image: Path | None,
        end_image: Path | None,
        ref_args: list[str],
        pins_csv: str,
        prompt_file: Path,
        negative_prompt: str,
        out_mp4: Path,
    ) -> list[str]:
        cmd: list[str] = [tela_bin, "render"]
        if tela_models_dir:
            cmd.extend(["--models", str(Path(tela_models_dir).expanduser())])
        if preset.tela_preset:
            cmd.extend(["--preset", preset.tela_preset])
        elif mode == "viggle_swap" and "--remake" not in extra_flags:
            cmd.extend(["--remake", "on"])
        if preset.checkpoint:
            cmd.extend(["--checkpoint", preset.checkpoint])
        for q_spec in preset.quant:
            cmd.extend(["--quant", q_spec])
        if preset.spark != "auto":
            cmd.extend(["--spark", preset.spark])
        if spectral != "off":
            cmd.extend(["--spectral", spectral])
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
        if preset.window_frames > 0:
            cmd.extend(["--window-frames", str(preset.window_frames)])
        if preset.guide_max_mp is not None:
            cmd.extend(["--guide-megapixels", str(preset.guide_max_mp)])
        if keyframe_until is not None:
            cmd.extend(["--keyframe-until", str(keyframe_until)])
        if vram_budget and vram_budget.strip().lower() != "auto":
            cmd.extend(["--vram-budget", vram_budget.strip()])
        if ram_budget and ram_budget.strip():
            cmd.extend(["--ram-budget", ram_budget.strip()])
        cmd.extend(["--preview", cs.DEFAULT_TELA_PREVIEW_MODE])
        if start_image is not None:
            cmd.extend(["--first-frame", str(start_image.expanduser().resolve())])
        if end_image is not None:
            cmd.extend(["--last-frame", str(end_image.expanduser().resolve())])
        for r_arg in ref_args:
            cmd.extend(["--ref", r_arg])
        if pins_csv:
            cmd.extend(["--pins", pins_csv])
        if width is not None and height is not None:
            cmd.extend(["--size", f"{width}x{height}"])
        if snapped_frames is not None:
            cmd.extend(["--frames", str(snapped_frames)])
        cmd.extend(
            [
                "--audio",
                audio,
                "--seed",
                str(seed),
                "--prompt",
                f"@{prompt_file}",
            ]
        )
        if negative_prompt and preset.cfg > 1.0:
            cmd.extend(["--prompt-neg", negative_prompt])
        cmd.extend(["-o", str(out_mp4)])
        cmd.extend(preset.extra_args)
        return cmd

    def resolve_prompt_context(self, request: VideoGenRequest) -> tuple[pf.PromptFormatContext, str]:
        """Resolve exact `tela` mode, snapped frame count, ref slot counts, and `preset.prompt_format`."""
        opts = cs.TelaVideoOptions.from_dict(request.extra_options)
        mode, preset = self._select_preset(request, opts)
        _ref_args, image_refs, video_refs, audio_refs = _classify_refs(request.refs)
        raw_frames = (
            request.frames
            if request.frames is not None
            else (opts.frames if opts.frames is not None else preset.frames)
        )
        if mode in ("i2v", "flf2v"):
            if raw_frames is None:
                raise ValueError(
                    f"Backend 'tela_minimax_h3' mode={mode!r} requires a frame count >= {cs.H3_TELA_FRAME_MIN}."
                )
            snapped_frames: int | None = cs.snap_h3_frame_count(raw_frames)
        else:
            snapped_frames = cs.snap_h3_frame_count(raw_frames) if raw_frames is not None else None
        return (
            pf.PromptFormatContext(
                backend=self.capabilities.name,
                mode=mode,
                frames=snapped_frames,
                has_start_image=request.start_image is not None,
                has_end_image=request.end_image is not None,
                num_image_refs=len(image_refs),
                num_video_refs=len(video_refs),
                num_audio_refs=len(audio_refs),
            ),
            preset.prompt_format,
        )

    def _resolve_plan(self, request: VideoGenRequest) -> _TelaExecPlan:
        opts = cs.TelaVideoOptions.from_dict(request.extra_options)
        mode, preset = self._select_preset(request, opts)
        extra_flags = _extra_args_flag_map(preset.extra_args)

        if request.segments and mode != "flf2v":
            raise ValueError(f"Multi-segment requests are only supported in mode='flf2v', got mode={mode!r}.")

        spectral = (request.spectral if request.spectral is not None else preset.spectral).strip().lower()
        if spectral not in cs.VALID_TELA_SPECTRAL_MODES:
            raise ValueError(
                f"Invalid tela spectral mode {spectral!r}; expected one of {sorted(cs.VALID_TELA_SPECTRAL_MODES)}."
            )
        keyframe_until = request.keyframe_until if request.keyframe_until is not None else preset.keyframe_until
        if keyframe_until is not None:
            keyframe_until = cs.validate_unit_interval(keyframe_until, "keyframe_until")

        steps_override = request.steps if request.steps is not None else opts.steps
        if steps_override is not None:
            cs.validate_int(steps_override, "steps", min_value=1)

        self._validate_compatibility(
            mode=mode,
            preset=preset,
            spectral=spectral,
            keyframe_until=keyframe_until,
            steps_override=steps_override,
            extra_flags=extra_flags,
        )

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

        base_seed = request.seed if request.seed is not None else opts.seed
        cs.validate_int(base_seed, "seed", min_value=cs.TELA_SEED_MIN)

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
        out_mp4 = request.out_mp4.expanduser().resolve()
        has_explicit_work_dir = bool(request.work_dir.strip())
        work_root = Path(request.work_dir).expanduser().resolve() if has_explicit_work_dir else out_mp4.parent

        env_overrides: dict[str, str] = {
            "TELA_OVERWRITE": "1",
            "NO_COLOR": "1",
        }
        if tela_models_dir:
            env_overrides["TELA_MODELS"] = str(Path(tela_models_dir).expanduser())

        # Multi-segment FLF2V (sole owner of seam-deduplicated splicing)
        if mode == "flf2v" and request.segments:
            if request.prompt.strip() and request.prompt_spec is not None:
                raise ValueError(
                    "Backend 'tela_minimax_h3' cannot specify both raw `prompt` and `prompt_spec` (mutually exclusive)."
                )
            if request.start_image is not None or request.end_image is not None:
                raise ValueError(
                    "Multi-segment flf2v does not accept top-level --start-image or --end-image alongside --segments-json."
                )
            if request.refs or request.pins.strip():
                raise ValueError("Multi-segment flf2v does not accept top-level --ref or --pins.")
            drop_seam = (
                cs.validate_int(request.drop_seam_frames, "drop_seam_frames", min_value=0)
                if request.drop_seam_frames is not None
                else preset.drop_seam_frames
            )
            commands: list[list[str]] = []
            prompt_writes: list[tuple[Path, str]] = []
            seg_mp4s: list[Path] = []
            seg_frames_list: list[int] = []
            seg_compiled_formats: list[str] = []
            seg_compiled_prompts: list[str | None] = []
            seg_neg_prompt = ""
            single_seg = len(request.segments) == 1

            for idx, seg in enumerate(request.segments):
                if not isinstance(seg, dict):
                    raise ValueError(f"segments[{idx}] must be a mapping, got {type(seg).__name__}.")
                unknown_seg_keys = sorted(set(seg.keys()) - VALID_SEGMENT_KEYS)
                if unknown_seg_keys:
                    raise ValueError(
                        f"Unknown key(s) in segments[{idx}]: {unknown_seg_keys}; "
                        f"expected subset of {sorted(VALID_SEGMENT_KEYS)}."
                    )
                s_start = seg.get("start_image")
                s_end = seg.get("end_image")
                if not isinstance(s_start, str) or not s_start.strip():
                    raise ValueError(f"segments[{idx}] missing required non-empty 'start_image'.")
                if not isinstance(s_end, str) or not s_end.strip():
                    raise ValueError(f"segments[{idx}] missing required non-empty 'end_image'.")

                raw_seg_frames = (
                    seg["frames"]
                    if "frames" in seg and seg["frames"] is not None
                    else (
                        request.frames
                        if request.frames is not None
                        else (opts.frames if opts.frames is not None else preset.frames)
                    )
                )
                if raw_seg_frames is None:
                    raise ValueError(f"segments[{idx}] requires a frame count >= {cs.H3_TELA_FRAME_MIN}.")
                seg_snapped = cs.snap_h3_frame_count(raw_seg_frames)
                if idx > 0 and drop_seam >= seg_snapped:
                    raise ValueError(
                        f"drop_seam_frames ({drop_seam}) must be < segments[{idx}] snapped frame count ({seg_snapped})."
                    )
                seg_frames_list.append(seg_snapped)

                has_seg_raw = "prompt" in seg and seg["prompt"] is not None
                if has_seg_raw and not isinstance(seg["prompt"], str):
                    raise ValueError(f"segments[{idx}].prompt must be a string, got {type(seg['prompt']).__name__}.")
                seg_spec_obj = None if has_seg_raw else request.prompt_spec
                seg_raw_text = seg["prompt"] if has_seg_raw else request.prompt
                seg_fmt_raw = "" if has_seg_raw else request.prompt_format

                seg_ctx = pf.PromptFormatContext(
                    backend=self.capabilities.name,
                    mode=mode,
                    frames=seg_snapped,
                    has_start_image=True,
                    has_end_image=True,
                )
                s_prompt, s_compiled = _compile_request_prompt(
                    raw_prompt=seg_raw_text,
                    prompt_spec=seg_spec_obj,
                    explicit_format=seg_fmt_raw,
                    preset_format=preset.prompt_format,
                    context=seg_ctx,
                    prompt_registry=request.prompt_registry,
                    label=f"segments[{idx}]",
                )
                if s_compiled is not None:
                    seg_compiled_formats.append(s_compiled.formatter)
                    seg_compiled_prompts.append(s_compiled.prompt_text)
                    if s_compiled.negative_prompt and not seg_neg_prompt:
                        seg_neg_prompt = s_compiled.negative_prompt
                else:
                    seg_compiled_prompts.append(None)

                if "seed" in seg and seg["seed"] is not None:
                    seg_seed = cs.validate_int(seg["seed"], f"segments[{idx}].seed", min_value=cs.TELA_SEED_MIN)
                else:
                    seg_seed = base_seed + idx if base_seed > 0 else base_seed

                seg_out = out_mp4 if single_seg else (work_root / f"{out_mp4.stem}_seg{idx + 1:02d}.mp4")
                seg_prompt_file = work_root / f".{out_mp4.stem}_seg{idx + 1:02d}_tela_prompt.txt"
                seg_mp4s.append(seg_out)
                prompt_writes.append((seg_prompt_file, s_prompt))
                eff_seg_neg = s_compiled.negative_prompt if s_compiled is not None else request.negative_prompt.strip()
                commands.append(
                    self._build_render_cmd(
                        mode=mode,
                        tela_bin=tela_bin,
                        tela_models_dir=tela_models_dir,
                        preset=preset,
                        extra_flags=extra_flags,
                        spectral=spectral,
                        keyframe_until=keyframe_until,
                        steps_override=steps_override,
                        vram_budget=vram_budget,
                        ram_budget=ram_budget,
                        width=width,
                        height=height,
                        snapped_frames=seg_snapped,
                        audio=audio,
                        seed=seg_seed,
                        start_image=Path(s_start.strip()).expanduser(),
                        end_image=Path(s_end.strip()).expanduser(),
                        ref_args=[],
                        pins_csv="",
                        prompt_file=seg_prompt_file,
                        negative_prompt=eff_seg_neg,
                        out_mp4=seg_out,
                    )
                )

            temp_seg_mp4s: list[Path] = []
            if len(seg_mp4s) >= MIN_SPLICE_SEGMENTS:
                py = _resolve_python(request.python_exe)
                splice_cmd = [
                    py,
                    str(REPO_ROOT / "scripts/local/splice_video_segments.py"),
                    "--videos",
                    *[str(p) for p in seg_mp4s],
                    "--out",
                    str(out_mp4),
                    "--drop-seam-frames",
                    str(drop_seam),
                ]
                commands.append(splice_cmd)
                total_frames = sum(seg_frames_list) - drop_seam * (len(seg_frames_list) - 1)
                if not has_explicit_work_dir:
                    temp_seg_mp4s = list(seg_mp4s)
            else:
                total_frames = seg_frames_list[0]

            multi_meta: dict[str, Any] = {
                "preset": preset.name,
                "segments": len(seg_mp4s),
                "segment_frames": seg_frames_list,
                "drop_seam_frames": drop_seam,
            }
            if seg_compiled_formats:
                multi_meta["prompt_format"] = (
                    seg_compiled_formats[0] if len(set(seg_compiled_formats)) == 1 else seg_compiled_formats
                )
                multi_meta["compiled_prompts"] = seg_compiled_prompts
            if seg_neg_prompt:
                multi_meta["negative_prompt"] = seg_neg_prompt
                if preset.cfg <= 1.0:
                    multi_meta["warnings"] = [
                        f"tela preset {preset.name!r} uses cfg={preset.cfg:g}; negative_prompt is not forwarded "
                        "(--prompt-neg requires cfg > 1.0)."
                    ]

            return _TelaExecPlan(
                mode=mode,
                preset=preset,
                commands=commands,
                prompt_writes=prompt_writes,
                temp_segment_mp4s=temp_seg_mp4s,
                env_overrides=env_overrides,
                resolved_frames=total_frames,
                primary_prompt_file=prompt_writes[0][0],
                metadata=multi_meta,
            )

        # Single-invocation modes: i2v, single-segment flf2v, ref2va, viggle_swap
        ref_args, image_refs, video_refs, audio_refs = _classify_refs(request.refs)
        has_refmod = "--refmod" in extra_flags

        if mode == "i2v":
            if request.start_image is None:
                raise ValueError("Backend 'tela_minimax_h3' mode='i2v' requires --start-image.")
            if request.end_image is not None:
                raise ValueError("Backend 'tela_minimax_h3' mode='i2v' does not accept --end-image.")
            if request.refs or request.pins.strip():
                raise ValueError("Backend 'tela_minimax_h3' mode='i2v' does not accept --ref or --pins inputs.")
        elif mode == "flf2v":
            if request.start_image is None or request.end_image is None:
                raise ValueError("Backend 'tela_minimax_h3' mode='flf2v' requires both --start-image and --end-image.")
            if request.refs or request.pins.strip():
                raise ValueError("Backend 'tela_minimax_h3' mode='flf2v' does not accept --ref or --pins inputs.")
        elif mode == "ref2va":
            if not ref_args and not has_refmod:
                raise ValueError("Backend 'tela_minimax_h3' mode='ref2va' requires at least one --ref image or video.")
        elif mode == "viggle_swap":
            if not preset.checkpoint:
                raise ValueError("Backend 'tela_minimax_h3' mode='viggle_swap' requires an explicit checkpoint.")
            if len(video_refs) != 1:
                raise ValueError(
                    f"Backend 'tela_minimax_h3' mode='viggle_swap' requires exactly 1 guide video in --ref "
                    f"(got {len(video_refs)})."
                )
            if not image_refs and not has_refmod:
                raise ValueError(
                    "Backend 'tela_minimax_h3' mode='viggle_swap' requires at least 1 reference image in --ref "
                    "(or --refmod)."
                )

        raw_frames = (
            request.frames
            if request.frames is not None
            else (opts.frames if opts.frames is not None else preset.frames)
        )
        if mode in ("i2v", "flf2v"):
            if raw_frames is None:
                raise ValueError(
                    f"Backend 'tela_minimax_h3' mode={mode!r} requires a frame count >= {cs.H3_TELA_FRAME_MIN}."
                )
            snapped_frames: int | None = cs.snap_h3_frame_count(raw_frames)
        else:
            # ref2va & viggle_swap allow frames=None passthrough so tela auto-clips down to <Video 1> length.
            snapped_frames = cs.snap_h3_frame_count(raw_frames) if raw_frames is not None else None

        pins_csv = _validate_pins(
            request.pins,
            num_image_refs=len(image_refs),
            has_first_frame=request.start_image is not None,
            has_last_frame=request.end_image is not None,
            snapped_frames=snapped_frames,
        )

        prompt_ctx = pf.PromptFormatContext(
            backend=self.capabilities.name,
            mode=mode,
            frames=snapped_frames,
            has_start_image=request.start_image is not None,
            has_end_image=request.end_image is not None,
            num_image_refs=len(image_refs),
            num_video_refs=len(video_refs),
            num_audio_refs=len(audio_refs),
        )
        resolved_prompt_text, compiled_prompt = _compile_request_prompt(
            raw_prompt=request.prompt,
            prompt_spec=request.prompt_spec,
            explicit_format=request.prompt_format,
            preset_format=preset.prompt_format,
            context=prompt_ctx,
            prompt_registry=request.prompt_registry,
            label=f"Backend 'tela_minimax_h3' mode={mode!r}",
        )

        eff_neg = compiled_prompt.negative_prompt if compiled_prompt is not None else request.negative_prompt.strip()
        prompt_file = work_root / f".{out_mp4.stem}_tela_prompt.txt"
        cmd = self._build_render_cmd(
            mode=mode,
            tela_bin=tela_bin,
            tela_models_dir=tela_models_dir,
            preset=preset,
            extra_flags=extra_flags,
            spectral=spectral,
            keyframe_until=keyframe_until,
            steps_override=steps_override,
            vram_budget=vram_budget,
            ram_budget=ram_budget,
            width=width,
            height=height,
            snapped_frames=snapped_frames,
            audio=audio,
            seed=base_seed,
            start_image=request.start_image,
            end_image=request.end_image,
            ref_args=ref_args,
            pins_csv=pins_csv,
            prompt_file=prompt_file,
            negative_prompt=eff_neg,
            out_mp4=out_mp4,
        )
        single_meta: dict[str, Any] = {"preset": preset.name}
        attach_compiled_prompt_metadata(single_meta, compiled_prompt)
        if eff_neg and preset.cfg <= 1.0:
            single_meta["warnings"] = [
                f"tela preset {preset.name!r} uses cfg={preset.cfg:g}; negative_prompt is not forwarded "
                "(--prompt-neg requires cfg > 1.0)."
            ]
        return _TelaExecPlan(
            mode=mode,
            preset=preset,
            commands=[cmd],
            prompt_writes=[(prompt_file, resolved_prompt_text)],
            temp_segment_mp4s=[],
            env_overrides=env_overrides,
            resolved_frames=snapped_frames,
            primary_prompt_file=prompt_file,
            metadata=single_meta,
        )

    def build_commands(self, request: VideoGenRequest) -> list[list[str]]:
        return self._resolve_plan(request).commands

    def generate(self, request: VideoGenRequest, *, dry_run: bool = False) -> VideoGenResult:
        plan = self._resolve_plan(request)
        out_mp4 = request.out_mp4.expanduser().resolve()
        if not dry_run:
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            for pfile, _ in plan.prompt_writes:
                pfile.parent.mkdir(parents=True, exist_ok=True)
            try:
                num_render_cmds = len(plan.prompt_writes)
                for idx, cmd in enumerate(plan.commands):
                    if idx < num_render_cmds:
                        pfile, ptext = plan.prompt_writes[idx]
                        pfile.write_text(ptext, encoding="utf-8")
                        _run_subprocess(
                            cmd,
                            label=f"tela_minimax_h3:{idx + 1}/{len(plan.commands)}",
                            env_overrides=plan.env_overrides,
                        )
                    else:
                        _run_subprocess(cmd, label="tela_minimax_h3:splice")
            finally:
                for pfile, _ in plan.prompt_writes:
                    pfile.unlink(missing_ok=True)
                for tmp_seg in plan.temp_segment_mp4s:
                    tmp_seg.unlink(missing_ok=True)

        return VideoGenResult(
            backend=self.capabilities.name,
            mode=plan.mode,
            out_mp4=out_mp4,
            prompt_file=plan.primary_prompt_file,
            resolved_frames=plan.resolved_frames,
            commands=plan.commands,
            env_overrides=plan.env_overrides,
            metadata=plan.metadata,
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

    def load_plugin(
        self,
        plugin_path: str | Path,
        *,
        prompt_registry: pf.PromptFormatterRegistry | None = None,
    ) -> Path:
        """Load a third-party video plugin `.py` exposing `register(registry)` and/or `register_prompt_formatter(reg)`."""
        p = Path(plugin_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Video backend plugin not found: {p}")
        backend_done = p in self._loaded_plugins
        fmt_done = prompt_registry is None or p in prompt_registry._loaded_plugins
        if backend_done and fmt_done:
            return p

        local_dir = str(SCRIPT_DIR)
        if local_dir not in sys.path:
            sys.path.insert(0, local_dir)
        digest = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:PLUGIN_HASH_HEX_LEN]
        mod_name = f"byomocap_video_plugin_{p.stem}_{digest}"
        mod = sys.modules.get(mod_name)
        newly_loaded = mod is None
        if mod is None:
            spec = importlib.util.spec_from_file_location(mod_name, str(p))
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load video plugin spec from {p}")
            mod = importlib.util.module_from_spec(spec)
            # Register before exec_module so @dataclass + `from __future__ import annotations` resolves cleanly.
            sys.modules[mod_name] = mod
            try:
                spec.loader.exec_module(mod)
            except Exception:
                sys.modules.pop(mod_name, None)
                raise

        register_fn: Callable[[VideoBackendRegistry], Any] | None = getattr(mod, "register", None)
        has_backend_hook = callable(register_fn)
        has_fmt_hook = prompt_registry is not None and callable(getattr(mod, "register_prompt_formatter", None))

        if not has_backend_hook and not has_fmt_hook:
            if newly_loaded:
                sys.modules.pop(mod_name, None)
            if prompt_registry is None:
                raise AttributeError(f"Video plugin {p} must define a callable `register(registry)` function.")
            raise AttributeError(
                f"Video plugin {p} must define a callable `register(registry)` and/or "
                "`register_prompt_formatter(prompt_registry)` function."
            )

        try:
            if has_backend_hook and not backend_done:
                assert register_fn is not None
                register_fn(self)
                self._loaded_plugins.add(p)
            if has_fmt_hook and not fmt_done and prompt_registry is not None:
                prompt_registry.register_plugin_module(p, mod)
        except Exception:
            if newly_loaded:
                sys.modules.pop(mod_name, None)
            raise
        return p


def create_default_video_registry() -> VideoBackendRegistry:
    """Create the default registry containing built-in Video Production backends."""
    reg = VideoBackendRegistry()
    reg.register_backend(ComfyUIMiniMaxH3Backend())
    reg.register_backend(TelaMiniMaxH3Backend())
    return reg


def load_video_plugin(
    plugin_path: str | Path,
    registry: VideoBackendRegistry,
    *,
    prompt_registry: pf.PromptFormatterRegistry | None = None,
) -> Path:
    """Convenience wrapper delegating to `registry.load_plugin(plugin_path, prompt_registry=prompt_registry)`."""
    return registry.load_plugin(plugin_path, prompt_registry=prompt_registry)
