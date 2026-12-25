"""Pluggable Model-Aware Prompt Formatter Registry for BYOMocap Video Production.

Pure-Python stdlib implementation (imports cleanly under `python -S`, zero Jinja2 or third-party
template engines) that validates and compiles `contract_schemas.PromptSpec` into target-model text
once at the CLI/orchestrator boundary so every `VideoGenerationBackend` receives compiled plain text.

Built-in formatters (aligned with pinned upstream MiniMax-H3 & `tela` prompt guides):
  - `plain_timeline`: Model-agnostic cinematic timeline prompt (+ optional separate negative prompt)
  - `minimax_h3_fl2va`: MiniMax-H3 I2VA/FL2VA alignment header + 3-field multimodal contract
    (`MiniMax-AI/MiniMax-H3` `skills/h3-prompt-writing/references/base-en.txt`)
  - `minimax_h3_ref2va`: MiniMax-H3 6-section Ref2VA contract with upfront ref-slot & retention checks
    (`MiniMax-AI/MiniMax-H3` `skills/h3-prompt-writing/references/ref-en.txt` &
    `sfumato-ai/tela` `skills/tela/models/minimax-h3.md`)

Third-party formatters register via `--plugin` exposing `register_prompt_formatter(registry)`
loaded through `video_backends.load_video_plugin()`.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from types import MappingProxyType
from typing import Any, Callable, Protocol, runtime_checkable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import contract_schemas as cs  # noqa: E402

DEFAULT_PROMPT_FORMAT = "plain_timeline"
H3_FL2VA_FORMAT = "minimax_h3_fl2va"
H3_REF2VA_FORMAT = "minimax_h3_ref2va"
TIMESTAMP_DECIMALS = 2  # Format timestamps as S.SS seconds (matches MiniMax-H3 alignment header)
SECONDS_PER_MINUTE = 60  # Convert shot start seconds to MM:SS.mmm
MILLISECONDS_PER_SECOND = 1000  # Convert fractional shot start seconds to integer milliseconds

MINIMAX_H3_BACKENDS: frozenset[str] = frozenset({"tela_minimax_h3", "comfyui_minimax_h3"})
FL2VA_MODES: frozenset[str] = frozenset({"i2v", "flf2v"})
REF2VA_MODES: frozenset[str] = frozenset({"ref2va", "viggle_swap"})
ALL_VIDEO_MODES: tuple[str, ...] = tuple(sorted(cs.VALID_VIDEO_MODES))

_SUBJECT_TAG_RE = re.compile(r"^<Subject ([1-9][0-9]*)>$")
_SUBJECT_NAME_RE = re.compile(r"^Subject ([1-9][0-9]*)$")


@dataclass(frozen=True, slots=True)
class PromptFormatContext:
    """Resolved runtime context passed to a `PromptFormatter` during upfront validation & compilation."""

    backend: str = ""
    mode: str = ""
    frames: int | None = None
    fps: float = cs.DEFAULT_VIDEO_FPS_F
    has_start_image: bool = False
    has_end_image: bool = False
    num_image_refs: int = 0
    num_video_refs: int = 0
    num_audio_refs: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str):
            raise ValueError(f"PromptFormatContext.backend must be a string, got {type(self.backend).__name__}")
        if not isinstance(self.mode, str):
            raise ValueError(f"PromptFormatContext.mode must be a string, got {type(self.mode).__name__}")
        norm_mode = self.mode.strip().lower()
        if norm_mode and norm_mode not in cs.VALID_VIDEO_MODES:
            raise ValueError(
                f"PromptFormatContext.mode must be one of {sorted(cs.VALID_VIDEO_MODES)}, got {self.mode!r}"
            )
        object.__setattr__(self, "backend", self.backend.strip().lower())
        object.__setattr__(self, "mode", norm_mode)
        if self.frames is not None:
            object.__setattr__(self, "frames", cs.validate_int(self.frames, "PromptFormatContext.frames", min_value=1))
        object.__setattr__(self, "fps", cs.validate_finite_float(self.fps, "PromptFormatContext.fps", positive=True))
        for flag_name in ("has_start_image", "has_end_image"):
            val = getattr(self, flag_name)
            if not isinstance(val, bool):
                raise ValueError(f"PromptFormatContext.{flag_name} must be a bool, got {val!r}")
        for count_name in ("num_image_refs", "num_video_refs", "num_audio_refs"):
            object.__setattr__(
                self,
                count_name,
                cs.validate_int(getattr(self, count_name), f"PromptFormatContext.{count_name}", min_value=0),
            )

    @property
    def total_picture_slots(self) -> int:
        """Total 1-based `<Picture N>` slots emitted to Qwen3-VL (`--ref` images + start/end anchors)."""
        return self.num_image_refs + int(self.has_start_image) + int(self.has_end_image)

    @property
    def total_audio_slots(self) -> int:
        """Upper bound of 1-based `<Audio M>` slots (standalone audio `--ref`s + guide video soundtracks)."""
        return self.num_audio_refs + self.num_video_refs

    @property
    def clip_duration_s(self) -> float | None:
        """Target clip duration in seconds computed from resolved frame count and FPS, or `None` when auto."""
        if self.frames is None:
            return None
        return self.frames / self.fps


@dataclass(frozen=True, slots=True)
class CompiledPrompt:
    """Compiled target-model prompt payload produced by a `PromptFormatter`."""

    formatter: str
    prompt_text: str
    negative_prompt: str = ""
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.formatter, str) or not self.formatter.strip():
            raise ValueError(f"CompiledPrompt.formatter must be a non-empty string, got {self.formatter!r}")
        if not isinstance(self.prompt_text, str) or not self.prompt_text.strip():
            raise ValueError("CompiledPrompt.prompt_text must be a non-empty string.")
        if not isinstance(self.negative_prompt, str):
            raise ValueError(
                f"CompiledPrompt.negative_prompt must be a string, got {type(self.negative_prompt).__name__}"
            )
        if not isinstance(self.metadata, Mapping):
            raise ValueError(f"CompiledPrompt.metadata must be a mapping, got {type(self.metadata).__name__}")
        object.__setattr__(self, "formatter", self.formatter.strip().lower())
        object.__setattr__(self, "negative_prompt", self.negative_prompt.strip())
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class PromptFormatterInfo:
    """Declarative metadata describing a built-in or plugin `PromptFormatter`."""

    name: str
    display_name: str
    supported_modes: tuple[str, ...]
    summary: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("PromptFormatterInfo.name must be non-empty.")
        if not self.supported_modes:
            raise ValueError(f"PromptFormatter {self.name!r} must declare at least one supported mode.")
        bad_modes = [m for m in self.supported_modes if m not in cs.VALID_VIDEO_MODES]
        if bad_modes:
            raise ValueError(
                f"PromptFormatter {self.name!r} declares unknown mode(s) {bad_modes}; "
                f"expected subset of {sorted(cs.VALID_VIDEO_MODES)}."
            )
        object.__setattr__(self, "name", self.name.strip().lower())


@runtime_checkable
class PromptFormatter(Protocol):
    """Protocol implemented by all built-in and `--plugin` video prompt formatters."""

    info: PromptFormatterInfo

    def format(self, spec: cs.PromptSpec, context: PromptFormatContext) -> CompiledPrompt:
        """Validate model-specific semantics upfront and compile `spec` into target-model text."""
        ...


def resolve_prompt_format(
    *,
    explicit_format: str = "",
    backend_name: str = "",
    mode: str = "",
) -> str:
    """Deterministically route a `PromptSpec` to its target formatter name.

    Precedence:
      1. Explicit `explicit_format` (CLI `--prompt-format` / recipe `video_gen.prompt_format`)
      2. `(backend_name, mode)` built-in capability default
      3. Generic fallback `plain_timeline`
    """
    if explicit_format and explicit_format.strip():
        return explicit_format.strip().lower()
    norm_backend = backend_name.strip().lower()
    norm_mode = mode.strip().lower()
    if norm_backend in MINIMAX_H3_BACKENDS:
        if norm_mode in FL2VA_MODES:
            return H3_FL2VA_FORMAT
        if norm_mode in REF2VA_MODES:
            return H3_REF2VA_FORMAT
    return DEFAULT_PROMPT_FORMAT


def _validate_timeline_against_duration(spec: cs.PromptSpec, context: PromptFormatContext) -> None:
    """Fail closed when timeline misses 0.00s start, overruns, or has total beat duration < 80% of clip duration."""
    if spec.timeline[0].start_s > cs.PROMPT_DURATION_TOLERANCE_S:
        raise ValueError(
            f"PromptSpec.timeline must start at 0.00s (got {spec.timeline[0].start_s:.{TIMESTAMP_DECIMALS}f}s)."
        )
    if context.clip_duration_s is None:
        return
    end_s = spec.timeline[-1].end_s
    max_end = context.clip_duration_s + cs.PROMPT_DURATION_TOLERANCE_S
    if end_s > max_end:
        raise ValueError(
            f"PromptSpec.timeline ends at {end_s:.{TIMESTAMP_DECIMALS}f}s, exceeding target clip duration "
            f"{context.clip_duration_s:.{TIMESTAMP_DECIMALS}f}s ({context.frames} frames @ {context.fps:g} fps)."
        )
    total_covered_s = sum(b.end_s - b.start_s for b in spec.timeline)
    min_covered_s = context.clip_duration_s * cs.MIN_TIMELINE_COVERAGE_RATIO
    if total_covered_s + cs.PROMPT_DURATION_TOLERANCE_S < min_covered_s:
        raise ValueError(
            f"PromptSpec.timeline total beat duration is {total_covered_s:.{TIMESTAMP_DECIMALS}f}s, "
            f"under-covering target clip duration {context.clip_duration_s:.{TIMESTAMP_DECIMALS}f}s "
            f"({context.frames} frames @ {context.fps:g} fps; minimum {min_covered_s:.{TIMESTAMP_DECIMALS}f}s)."
        )


def _extract_canonical_refs(text: str) -> set[str]:
    found: set[str] = set()
    for match in cs.PROMPT_ANY_REF_RE.finditer(text):
        strict = cs.PROMPT_REF_TAG_RE.match(match.group(0))
        if strict is not None:
            found.add(f"<{strict.group(1)} {int(strict.group(2))}>")
    return found


def _iter_spec_texts(spec: cs.PromptSpec) -> list[tuple[str, str]]:
    """Collect `(field_label, text)` pairs across a `PromptSpec` for inline reference-tag scanning."""
    items: list[tuple[str, str]] = []
    for idx, subj in enumerate(spec.subjects):
        if subj.ref:
            items.append((f"subjects[{idx}].ref", subj.ref))
        items.append((f"subjects[{idx}].description", subj.description))
        if subj.retention_note:
            items.append((f"subjects[{idx}].retention_note", subj.retention_note))
    for k, v in spec.camera.items():
        items.append((f"camera.{k}", v))
    if spec.scene:
        items.append(("scene", spec.scene))
    if spec.summary:
        items.append(("summary", spec.summary))
    for idx, beat in enumerate(spec.timeline):
        items.append((f"timeline[{idx}].action", beat.action))
    for idx, constraint in enumerate(spec.constraints):
        items.append((f"constraints[{idx}]", constraint))
    if spec.soundscape:
        items.append(("soundscape", spec.soundscape))
    if spec.music:
        items.append(("music", spec.music))
    return items


def _validate_ref_slots(spec: cs.PromptSpec, context: PromptFormatContext) -> set[str]:
    """Validate all reference tags upfront (syntax + slot bounds) and return all canonical tags cited."""
    limits = {
        "Picture": context.total_picture_slots,
        "Video": context.num_video_refs,
        "Audio": context.total_audio_slots,
    }
    cited_refs: set[str] = set()
    for label, text in _iter_spec_texts(spec):
        for match in cs.PROMPT_ANY_REF_RE.finditer(text):
            raw_tag = match.group(0)
            strict = cs.PROMPT_REF_TAG_RE.match(raw_tag)
            if strict is None:
                raise ValueError(
                    f"PromptSpec {label} contains malformed reference tag {raw_tag!r}; "
                    "expected canonical 1-based '<Picture N>', '<Video K>', or '<Audio M>'."
                )
            kind = strict.group(1)
            index = int(strict.group(2))
            available = limits[kind]
            if index > available:
                raise ValueError(
                    f"PromptSpec {label} references <{kind} {index}>, but only {available} "
                    f"{kind.lower()} slot(s) are provided for mode={context.mode or 'unknown'!r}."
                )
            cited_refs.add(f"<{kind} {index}>")
    return cited_refs


def _format_camera(camera: Mapping[str, str]) -> str:
    if len(camera) == 1 and "description" in camera:
        return camera["description"]
    return "; ".join(f"{k}: {v}" for k, v in camera.items())


def _ensure_sentence(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    if cleaned[-1] in ".!?":
        return cleaned
    return f"{cleaned}."


def _collect_cited_refs(spec: cs.PromptSpec) -> set[str]:
    cited: set[str] = set()
    for _label, text in _iter_spec_texts(spec):
        cited.update(_extract_canonical_refs(text))
    return cited


def _format_mmss_mmm(seconds: float) -> str:
    total_ms = round(seconds * MILLISECONDS_PER_SECOND)
    mins, rem_ms = divmod(total_ms, SECONDS_PER_MINUTE * MILLISECONDS_PER_SECOND)
    secs, ms = divmod(rem_ms, MILLISECONDS_PER_SECOND)
    return f"{mins:02d}:{secs:02d}.{ms:03d}"


def _format_shot_beats(
    timeline: tuple[cs.PromptBeat, ...],
    *,
    opening_context: str = "",
) -> list[str]:
    """Format chronological beats using upstream MiniMax-H3 shot headers (`[Shot 1]` without timestamp, `[Shot N] At MM:SS.mmm,`)."""
    grouped: list[tuple[int, list[cs.PromptBeat]]] = []
    for beat in timeline:
        if grouped and grouped[-1][0] == beat.shot:
            grouped[-1][1].append(beat)
        else:
            grouped.append((beat.shot, [beat]))

    lines: list[str] = []
    for shot_idx, (shot_num, beats) in enumerate(grouped):
        if shot_idx == 0:
            header = f"[Shot {shot_num}]"
            prefix = f"{opening_context} " if opening_context else ""
            if len(beats) == 1:
                lines.append(f"{header} {prefix}{beats[0].action}")
            else:
                beat_parts = [beats[0].action] + [
                    f"From {b.start_s:.{TIMESTAMP_DECIMALS}f}s to {b.end_s:.{TIMESTAMP_DECIMALS}f}s, {b.action}"
                    for b in beats[1:]
                ]
                lines.append(f"{header} {prefix}" + " ".join(beat_parts))
        else:
            header = f"[Shot {shot_num}] At {_format_mmss_mmm(beats[0].start_s)},"
            if len(beats) == 1:
                lines.append(f"{header} {beats[0].action}")
            else:
                beat_parts = [beats[0].action] + [
                    f"From {b.start_s:.{TIMESTAMP_DECIMALS}f}s to {b.end_s:.{TIMESTAMP_DECIMALS}f}s, {b.action}"
                    for b in beats[1:]
                ]
                lines.append(f"{header} " + " ".join(beat_parts))
    return lines


def _assign_subject_labels(subjects: tuple[cs.PromptSubject, ...]) -> list[str]:
    """Assign collision-free labels, always preserving explicit `Subject N` / `<Subject N>` IDs."""
    explicit_nums: set[int] = set()
    parsed: list[tuple[str, int | None]] = []
    for subj in subjects:
        m_tag = _SUBJECT_TAG_RE.match(subj.id)
        if m_tag is not None:
            num = int(m_tag.group(1))
            explicit_nums.add(num)
            parsed.append(("explicit", num))
            continue
        m_name = _SUBJECT_NAME_RE.match(subj.id)
        if m_name is not None:
            num = int(m_name.group(1))
            explicit_nums.add(num)
            parsed.append(("explicit", num))
            continue
        if subj.ref.startswith(("<Audio ", "<Video ")):
            parsed.append(("media", None))
            continue
        parsed.append(("auto", None))

    labels: list[str] = []
    seen_labels: set[str] = set()
    next_num = 1
    for subj, (kind, explicit_num) in zip(subjects, parsed):
        if kind == "explicit":
            assert explicit_num is not None
            label = f"<Subject {explicit_num}>"
        elif kind == "media":
            label = subj.ref
        else:
            while next_num in explicit_nums:
                next_num += 1
            label = f"<Subject {next_num}> ({subj.id})"
            explicit_nums.add(next_num)
            next_num += 1
        if label in seen_labels:
            raise ValueError(
                f"Duplicate Ref2VA label {label!r} produced by PromptSpec.subjects (subject id={subj.id!r}); "
                "assign distinct subject IDs or combine references under one subject."
            )
        seen_labels.add(label)
        labels.append(label)
    return labels


def _infer_ref2va_task_prefix(spec: cs.PromptSpec, context: PromptFormatContext) -> str:
    """Derive MiniMax-H3 Ref2VA `[task prefix]` strictly from mode and declared audio retention verbs.

    Per `MiniMax-AI/MiniMax-H3` `ref-en.txt` §3, video/audio presence alone never implies editing or
    verbatim audio reuse:
      - Visual: `viggle_swap` -> `video editing + reference generation`; `ref2va` defaults to
        `reference generation` (authors directly editing a source video write `[video editing + ...]`
        explicitly in `summary`).
      - Audio (when an audio subject declares retention): `fully_copy` / `partially_copy` -> `audio reuse`;
        `reference` / `weak_reference` -> `audio reference`.
    """
    tasks: list[str] = []
    if context.mode == "viggle_swap":
        tasks.append("video editing")
    tasks.append("reference generation")

    has_audio_reuse = False
    has_audio_reference = False
    for subj in spec.subjects:
        if not subj.retention:
            continue
        subj_refs = _extract_canonical_refs(subj.description) | _extract_canonical_refs(subj.retention_note)
        if subj.ref:
            subj_refs.add(subj.ref)
        is_audio = subj.ref.startswith("<Audio ") or (
            not subj.ref and any(r.startswith("<Audio ") for r in subj_refs)
        )
        if not is_audio:
            continue
        if subj.retention in ("fully_copy", "partially_copy"):
            has_audio_reuse = True
        elif subj.retention in ("reference", "weak_reference"):
            has_audio_reference = True

    if has_audio_reuse:
        tasks.append("audio reuse")
    if has_audio_reference:
        tasks.append("audio reference")
    return "[" + " + ".join(tasks) + "]"


class PlainTimelineFormatter:
    """Generic model-agnostic cinematic timeline formatter (`plain_timeline`)."""

    info = PromptFormatterInfo(
        name=DEFAULT_PROMPT_FORMAT,
        display_name="Plain Cinematic Timeline",
        supported_modes=ALL_VIDEO_MODES,
        summary="Model-agnostic cinematic prose + timestamped timeline (+ separate negative_prompt).",
    )

    def format(self, spec: cs.PromptSpec, context: PromptFormatContext) -> CompiledPrompt:
        _ = context
        paragraphs: list[str] = []

        subj_lines = [f"{s.id}: {s.description}" for s in spec.subjects]
        paragraphs.append("Subjects:\n" + "\n".join(subj_lines))

        if spec.summary:
            paragraphs.append(spec.summary)

        paragraphs.append(f"Camera: {_format_camera(spec.camera)}")
        if spec.scene:
            paragraphs.append(f"Scene: {spec.scene}")

        beat_lines = [
            f"{b.start_s:.{TIMESTAMP_DECIMALS}f}s-{b.end_s:.{TIMESTAMP_DECIMALS}f}s: {b.action}"
            for b in spec.timeline
        ]
        paragraphs.append("Timeline:\n" + "\n".join(beat_lines))

        if spec.constraints:
            paragraphs.append("Constraints: " + " ".join(spec.constraints))

        audio_parts: list[str] = []
        if spec.soundscape != cs.DEFAULT_PROMPT_SOUNDSCAPE:
            audio_parts.append(f"Soundscape: {spec.soundscape}")
        if spec.music != cs.DEFAULT_PROMPT_MUSIC:
            audio_parts.append(f"Music: {spec.music}")
        if audio_parts:
            paragraphs.append(" ".join(audio_parts))

        return CompiledPrompt(
            formatter=self.info.name,
            prompt_text="\n\n".join(paragraphs),
            negative_prompt=spec.negative_prompt,
            metadata={"beat_count": len(spec.timeline), "subject_count": len(spec.subjects)},
        )


class MiniMaxH3FL2VAFormatter:
    """MiniMax-H3 I2VA/FL2VA formatter (`base-en.txt` alignment header + 3-field multimodal contract)."""

    info = PromptFormatterInfo(
        name=H3_FL2VA_FORMAT,
        display_name="MiniMax-H3 FL2VA (3-Field Alignment Contract)",
        supported_modes=tuple(sorted(FL2VA_MODES)),
        summary=(
            "Compiles PromptSpec into MiniMax-H3 I2VA/FL2VA alignment header + "
            "integrated_multimodal_description / overall_soundscape / non_diegetic_music."
        ),
    )

    def format(self, spec: cs.PromptSpec, context: PromptFormatContext) -> CompiledPrompt:
        if context.mode and context.mode not in FL2VA_MODES:
            raise ValueError(
                f"Formatter {self.info.name!r} supports modes {sorted(FL2VA_MODES)}, got mode={context.mode!r}."
            )

        last_shot = spec.timeline[-1].shot
        include_end = context.has_end_image or context.mode == "flf2v"
        meta: dict[str, Any] = {"beat_count": len(spec.timeline), "subject_count": len(spec.subjects)}
        if include_end:
            if context.clip_duration_s is None:
                raise ValueError(
                    "Formatter 'minimax_h3_fl2va' requires a known frame count to compute the FLF2V Picture 2 "
                    "alignment timestamp."
                )
            end_ts = f"{context.clip_duration_s:.{TIMESTAMP_DECIMALS}f}"
            header = (
                "How the reference pictures align with the target video — "
                "Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
                f"Picture 2 (from Shot {last_shot}) aligns with the {end_ts}-second mark of the target video."
            )
            meta["alignment_end_s"] = round(context.clip_duration_s, TIMESTAMP_DECIMALS)
        else:
            header = (
                "For the target video, at 0.00 seconds into the target video, "
                "<Picture 1> (from [Shot 1]) is fully referenced."
            )

        body_parts: list[str] = []
        subj_lines = [
            f"{s.id} ({s.ref}): {s.description}" if (s.ref and s.ref not in s.description) else f"{s.id}: {s.description}"
            for s in spec.subjects
        ]
        body_parts.append("\n".join(subj_lines))

        if spec.summary:
            body_parts.append(spec.summary)

        opening_parts = [_ensure_sentence(_format_camera(spec.camera))]
        if spec.scene:
            opening_parts.append(_ensure_sentence(spec.scene))
        body_parts.append("\n".join(_format_shot_beats(spec.timeline, opening_context=" ".join(opening_parts))))

        if spec.constraints:
            body_parts.append(" ".join(spec.constraints))

        description_block = "\n\n".join(body_parts)
        prompt_text = (
            f"{header}\n\n"
            f"integrated_multimodal_description:\n{description_block}\n\n"
            f"overall_soundscape:\n{spec.soundscape}\n\n"
            f"non_diegetic_music:\n{spec.music}"
        )
        return CompiledPrompt(
            formatter=self.info.name,
            prompt_text=prompt_text,
            negative_prompt=spec.negative_prompt,
            metadata=meta,
        )


class MiniMaxH3Ref2VAFormatter:
    """MiniMax-H3 6-section Ref2VA formatter with upfront ref-slot and per-label retention validation."""

    info = PromptFormatterInfo(
        name=H3_REF2VA_FORMAT,
        display_name="MiniMax-H3 Ref2VA (6-Section Contract)",
        supported_modes=tuple(sorted(REF2VA_MODES)),
        summary=(
            "Compiles PromptSpec into MiniMax-H3 6-section Ref2VA format "
            "(subject_definitions, summary, retention_analysis, detailed_description, "
            "overall_soundscape, non_diegetic_music) with upfront ref-slot & retention checks."
        ),
    )

    def format(self, spec: cs.PromptSpec, context: PromptFormatContext) -> CompiledPrompt:
        if context.mode and context.mode not in REF2VA_MODES:
            raise ValueError(
                f"Formatter {self.info.name!r} supports modes {sorted(REF2VA_MODES)}, got mode={context.mode!r}."
            )
        cited_refs = _collect_cited_refs(spec)

        shot_nums = sorted({b.shot for b in spec.timeline})
        shot_scope = ", ".join(f"[Shot {n}]" for n in shot_nums)

        labels = _assign_subject_labels(spec.subjects)
        subject_lines: list[str] = []
        retention_lines: list[str] = []
        covered_refs: set[str] = set()

        for idx, (subj, label) in enumerate(zip(spec.subjects, labels)):
            subj_refs = _extract_canonical_refs(subj.description) | _extract_canonical_refs(subj.retention_note)
            if subj.ref:
                subj_refs.add(subj.ref)
            if subj_refs and not subj.retention:
                raise ValueError(
                    f"PromptSpec.subjects[{idx}] ({subj.id!r}) references {sorted(subj_refs)} without a "
                    "`retention` tag required by 'minimax_h3_ref2va'."
                )

            if subj.ref and subj.ref not in subj.description and subj.ref != label:
                subject_lines.append(f"{label} (from {subj.ref}): {subj.description}")
            else:
                subject_lines.append(f"{label}: {subj.description}")

            if subj.retention:
                covered_refs.update(subj_refs)
                ref_part = f" from {subj.ref}" if (subj.ref and subj.ref != label) else ""
                note_part = f" — {subj.retention_note}" if subj.retention_note else ""
                retention_lines.append(f"{label} (throughout {shot_scope}): {subj.retention}{ref_part}{note_part}")

        if not retention_lines:
            raise ValueError(
                "Formatter 'minimax_h3_ref2va' requires at least one subject with a valid `retention` tag "
                "to populate `retention_analysis:`."
            )

        missing_ret_refs = sorted(cited_refs - covered_refs)
        if missing_ret_refs:
            raise ValueError(
                f"Formatter 'minimax_h3_ref2va' requires every cited reference to be covered by a subject "
                f"with a `retention` tag; uncovered reference(s): {missing_ret_refs}."
            )

        task_prefix = _infer_ref2va_task_prefix(spec, context)
        summary_body = spec.summary if spec.summary else spec.timeline[0].action
        summary_line = summary_body if summary_body.startswith("[") else f"{task_prefix} {summary_body}"

        opening_parts = [_ensure_sentence(_format_camera(spec.camera))]
        if spec.scene:
            opening_parts.append(_ensure_sentence(spec.scene))
        detail_parts = ["\n".join(_format_shot_beats(spec.timeline, opening_context=" ".join(opening_parts)))]
        if spec.constraints:
            detail_parts.append(" ".join(spec.constraints))

        prompt_text = (
            "subject_definitions:\n"
            + "\n\n".join(subject_lines)
            + "\n\nsummary:\n"
            + summary_line
            + "\n\nretention_analysis:\n"
            + "\n".join(retention_lines)
            + "\n\ndetailed_description:\n"
            + "\n\n".join(detail_parts)
            + "\n\noverall_soundscape:\n"
            + spec.soundscape
            + "\n\nnon_diegetic_music:\n"
            + spec.music
        )
        return CompiledPrompt(
            formatter=self.info.name,
            prompt_text=prompt_text,
            negative_prompt=spec.negative_prompt,
            metadata={
                "beat_count": len(spec.timeline),
                "subject_count": len(spec.subjects),
                "retention_count": len(retention_lines),
            },
        )


class PromptFormatterRegistry:
    """Registry for built-in and `--plugin` video prompt formatters."""

    def __init__(self) -> None:
        self._formatters: dict[str, PromptFormatter] = {}
        self._loaded_plugins: set[Path] = set()

    def register_formatter(self, formatter: PromptFormatter, *, overwrite: bool = False) -> None:
        if not isinstance(formatter, PromptFormatter):
            raise TypeError(f"Expected a PromptFormatter instance, got {type(formatter).__name__}.")
        name = formatter.info.name.strip().lower()
        if not name:
            raise ValueError("Prompt formatter name must be non-empty.")
        if name in self._formatters and not overwrite:
            raise ValueError(f"Prompt formatter {name!r} is already registered.")
        self._formatters[name] = formatter

    def get(self, name: str) -> PromptFormatter:
        key = name.strip().lower()
        if key not in self._formatters:
            avail = ", ".join(sorted(self._formatters))
            raise KeyError(f"Unknown prompt formatter {name!r}. Available formatters: [{avail}]")
        return self._formatters[key]

    def list_formatters(self) -> list[PromptFormatterInfo]:
        return sorted((f.info for f in self._formatters.values()), key=lambda info: info.name)

    def compile(
        self,
        spec: cs.PromptSpec,
        context: PromptFormatContext,
        *,
        explicit_format: str = "",
    ) -> CompiledPrompt:
        formatter_name = resolve_prompt_format(
            explicit_format=explicit_format,
            backend_name=context.backend,
            mode=context.mode,
        )
        formatter = self.get(formatter_name)
        if context.mode and context.mode not in formatter.info.supported_modes:
            raise ValueError(
                f"Formatter {formatter.info.name!r} supports modes {list(formatter.info.supported_modes)}, "
                f"got mode={context.mode!r}."
            )
        _validate_timeline_against_duration(spec, context)
        _validate_ref_slots(spec, context)
        return formatter.format(spec, context)

    def register_plugin_module(self, plugin_path: Path, mod: Any) -> bool:
        """Invoke `register_prompt_formatter(self)` on an already-loaded plugin module idempotently."""
        resolved = plugin_path.expanduser().resolve()
        if resolved in self._loaded_plugins:
            return True
        register_fn: Callable[[PromptFormatterRegistry], Any] | None = getattr(
            mod, "register_prompt_formatter", None
        )
        if not callable(register_fn):
            return False
        register_fn(self)
        self._loaded_plugins.add(resolved)
        return True


def create_default_prompt_formatter_registry() -> PromptFormatterRegistry:
    """Create the default registry containing all built-in prompt formatters."""
    reg = PromptFormatterRegistry()
    reg.register_formatter(PlainTimelineFormatter())
    reg.register_formatter(MiniMaxH3FL2VAFormatter())
    reg.register_formatter(MiniMaxH3Ref2VAFormatter())
    return reg
