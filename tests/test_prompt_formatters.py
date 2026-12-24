"""Unit & integration tests for model-agnostic PromptSpec contract and pluggable PromptFormatterRegistry (#108)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
if str(SCRIPTS_LOCAL) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_LOCAL))

import contract_schemas as cs  # noqa: E402
import prompt_formatters as pf  # noqa: E402
import run_pipeline as rp  # noqa: E402
import run_video_gen as rvg  # noqa: E402
import video_backends as vb  # noqa: E402


def _make_fl2va_spec() -> cs.PromptSpec:
    return cs.PromptSpec(
        subjects=(
            cs.PromptSubject(
                id="actor",
                description="Adult athlete in dark fitted training suit with bright cyan joint markers",
            ),
            cs.PromptSubject(
                id="prop",
                description="Rigid wooden training bar with orange tip markers",
            ),
        ),
        summary="Single continuous 0.5x slow-motion studio take of a balanced forward reach.",
        studio_camera={
            "angle": "35-degree oblique front",
            "motion": "static locked tripod",
            "backdrop": "empty light-grey cyclorama with floor perspective grid",
        },
        timeline=(
            cs.PromptBeat(start_s=0.0, end_s=0.8, action="Athlete holds coiled ready stance on floor grid."),
            cs.PromptBeat(start_s=0.8, end_s=1.9, action="Athlete steps forward smoothly extending the prop straight ahead."),
            cs.PromptBeat(start_s=1.9, end_s=3.0, action="Athlete settles into a grounded balanced finish stance."),
        ),
        constraints=(
            "Full body from head to shoes stays inside the frame.",
            "No camera pan, zoom, tilt, or motion blur.",
        ),
        negative_prompt="blurry limbs, camera shake, extra people",
    )


def _make_ref2va_spec(*, include_audio: bool = False) -> cs.PromptSpec:
    subjects: list[cs.PromptSubject] = [
        cs.PromptSubject(
            id="Subject 1",
            description="Athlete wearing fitted black compression suit with cyan markers",
            ref="<Picture 1>",
            retention="fully_preserved",
            retention_note="preserve identity, proportions, and suit markers from <Picture 1>",
        ),
        cs.PromptSubject(
            id="Subject 2",
            description="Guide motion performance and timing from <Video 1>",
            ref="<Video 1>",
            retention="attribute_transfer",
            retention_note="transfer camera framing and body timing from <Video 1>",
        ),
    ]
    if include_audio:
        subjects.append(
            cs.PromptSubject(
                id="Subject 3",
                description="Rhythmic studio footstep track from <Audio 1>",
                ref="<Audio 1>",
                retention="fully_copy",
                retention_note="keep exact beat timing from <Audio 1>",
            )
        )
    return cs.PromptSpec(
        subjects=tuple(subjects),
        summary="Single continuous studio take replacing the performer in <Video 1> with <Subject 1>.",
        studio_camera="Locked 35-degree oblique studio camera with zero pan or zoom.",
        timeline=(
            cs.PromptBeat(start_s=0.0, end_s=1.2, action="<Subject 1> starts in a balanced stance on the grid.", shot=1),
            cs.PromptBeat(start_s=1.2, end_s=2.8, action="<Subject 1> executes the full motion arc and holds finish.", shot=1),
        ),
        constraints=("Keep both hands clearly visible.", "No text overlays."),
    )


def test_prompt_spec_and_formatters_import_cleanly_under_stdlib_only_python() -> None:
    """Both `contract_schemas.py` and `prompt_formatters.py` must import and run under `python -S`."""
    code = (
        f"import sys; sys.path.insert(0, {str(SCRIPTS_LOCAL)!r}); "
        "import contract_schemas as cs; "
        "import prompt_formatters as pf; "
        "spec = cs.PromptSpec("
        "subjects=(cs.PromptSubject(id='actor', description='Performer', ref='<Picture 1>', retention='fully_preserved'),), "
        "summary='Studio test take.', "
        "timeline=(cs.PromptBeat(start_s=0.0, end_s=2.0, action='Performs controlled step.'),)"
        "); "
        "reg = pf.create_default_prompt_formatter_registry(); "
        "c1 = reg.compile(spec, pf.PromptFormatContext(backend='custom', mode='i2v', frames=73)); "
        "assert c1.formatter == 'plain_timeline'; "
        "c2 = reg.compile(spec, pf.PromptFormatContext(backend='tela_minimax_h3', mode='flf2v', frames=73, has_start_image=True, has_end_image=True)); "
        "assert c2.formatter == 'minimax_h3_fl2va' and '3.04-second mark' in c2.prompt_text; "
        "c3 = reg.compile(spec, pf.PromptFormatContext(backend='tela_minimax_h3', mode='ref2va', frames=73, num_image_refs=1)); "
        "assert c3.formatter == 'minimax_h3_ref2va' and 'retention_analysis:' in c3.prompt_text; "
        "print('PROMPT_STDLIB_OK')"
    )
    proc = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, check=True)
    assert "PROMPT_STDLIB_OK" in proc.stdout


def test_prompt_spec_immutability_roundtrip_and_category_b_defaults(tmp_path: Path) -> None:
    # Category B neutral defaults when omitted or blank
    minimal = cs.PromptSpec.from_dict(
        {
            "subjects": [{"id": "actor", "description": "Studio performer"}],
            "summary": "Balanced neutral walk cycle.",
            "soundscape": "",
            "music": None,
            "constraints": None,
            "studio_camera": None,
            "negative_prompt": None,
        }
    )
    assert minimal.soundscape == "N/A"
    assert minimal.music == "N/A"
    assert minimal.negative_prompt == ""
    assert minimal.constraints == ()
    assert dict(minimal.studio_camera) == {}
    assert cs.PromptSpec.from_dict(minimal.to_dict()) == minimal

    # String studio_camera normalizes cleanly into frozen MappingProxyType
    str_cam = cs.PromptSpec.from_dict(
        {
            "subjects": [{"id": "actor", "description": "Performer"}],
            "timeline": [{"start_s": 0.0, "end_s": 1.5, "action": "Steps forward."}],
            "studio_camera": "Locked front tripod",
        }
    )
    assert str_cam.studio_camera["description"] == "Locked front tripod"
    assert str_cam.summary == ""
    with pytest.raises(TypeError):
        str_cam.studio_camera["angle"] = "mutated"  # type: ignore[index]
    with pytest.raises(AttributeError):
        str_cam.summary = "mutated"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        str_cam.subjects[0].id = "mutated"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        str_cam.timeline[0].action = "mutated"  # type: ignore[misc]

    # JSON file round-trip
    full_spec = _make_fl2va_spec()
    spec_json = tmp_path / "prompt_spec.json"
    spec_json.write_text(json.dumps(full_spec.to_dict(), indent=2), encoding="utf-8")
    assert cs.PromptSpec.from_json_file(spec_json) == full_spec

    # Optional VideoPreset.prompt_format preserves existing preset parity when empty
    p_default = cs.VideoPreset(name="p_default")
    assert "prompt_format" not in p_default.to_json_dict()
    p_fmt = cs.VideoPreset(name="p_fmt", prompt_format=" Plain_Timeline ")
    assert p_fmt.prompt_format == "plain_timeline"
    assert p_fmt.to_json_dict()["prompt_format"] == "plain_timeline"
    assert cs.VideoPreset.from_dict(p_fmt.to_json_dict()) == p_fmt


def test_prompt_spec_category_a_fail_closed_validation() -> None:
    bad_specs = [
        ({"subjects": [], "summary": "Has summary"}, "at least one subject"),
        (
            {
                "subjects": [
                    {"id": "Actor", "description": "First"},
                    {"id": " actor ", "description": "Duplicate"},
                ],
                "summary": "Dup ids",
            },
            "Duplicate",
        ),
        (
            {"subjects": [{"id": "actor", "description": "Performer"}], "summary": "   ", "timeline": []},
            "summary.*timeline",
        ),
        (
            {
                "subjects": [{"id": "actor", "description": "Performer"}],
                "timeline": [
                    {"start_s": 0.0, "end_s": 1.5, "action": "First"},
                    {"start_s": 1.2, "end_s": 2.0, "action": "Overlaps"},
                ],
            },
            "overlaps",
        ),
        (
            {
                "subjects": [{"id": "actor", "description": "Performer"}],
                "timeline": [
                    {"start_s": 0.0, "end_s": 1.0, "action": "Shot 2", "shot": 2},
                    {"start_s": 1.0, "end_s": 2.0, "action": "Shot 1", "shot": 1},
                ],
            },
            "shot",
        ),
        (
            {
                "subjects": [{"id": "actor", "description": "Performer"}],
                "timeline": [{"start_s": 1.0, "end_s": 1.0, "action": "Zero length"}],
            },
            "strictly greater",
        ),
        (
            {
                "subjects": [{"id": "actor", "description": "Performer", "ref": "<Picture 0>"}],
                "summary": "Zero-indexed ref",
            },
            "PromptSubject.ref",
        ),
        (
            {
                "subjects": [
                    {"id": "actor", "description": "Performer", "ref": "<Picture 1>", "retention": "bogus_tag"}
                ],
                "summary": "Invalid retention",
            },
            "PromptSubject.retention",
        ),
        (
            {
                "subjects": [
                    {"id": "actor", "description": "Performer", "ref": "<Picture 1>", "retention": "fully_copy"}
                ],
                "summary": "Audio retention on visual ref",
            },
            "invalid for visual ref",
        ),
        (
            {
                "subjects": [
                    {"id": "track", "description": "Audio track", "ref": "<Audio 1>", "retention": "fully_preserved"}
                ],
                "summary": "Visual retention on audio ref",
            },
            "invalid for audio ref",
        ),
        (
            {
                "subjects": [{"id": "actor", "description": "Performer"}],
                "summary": "Unknown top-level key",
                "unexpected": True,
            },
            "Unknown PromptSpec",
        ),
    ]
    for payload, pat in bad_specs:
        with pytest.raises(ValueError, match=pat):
            cs.PromptSpec.from_dict(payload)


def test_plain_timeline_formatter_and_duration_bounds() -> None:
    spec = _make_fl2va_spec()
    reg = pf.create_default_prompt_formatter_registry()
    compiled = reg.compile(
        spec,
        pf.PromptFormatContext(backend="wan_custom", mode="i2v", frames=73, has_start_image=True),
    )
    assert compiled.formatter == "plain_timeline"
    assert "actor:" in compiled.prompt_text
    assert "0.00s-0.80s:" in compiled.prompt_text
    assert "1.90s-3.00s:" in compiled.prompt_text
    assert "Camera and studio:" in compiled.prompt_text
    assert "Constraints:" in compiled.prompt_text
    assert "Soundscape:" not in compiled.prompt_text
    assert compiled.negative_prompt == "blurry limbs, camera shake, extra people"

    # Out-of-duration timeline fails closed (3.00s exceeds 39 frames / 24 fps = 1.625s + 0.25s)
    with pytest.raises(ValueError, match="exceeding target clip duration"):
        reg.compile(
            spec,
            pf.PromptFormatContext(backend="wan_custom", mode="i2v", frames=39, has_start_image=True),
        )


def test_minimax_h3_fl2va_formatter_i2v_and_flf2v_alignment() -> None:
    spec = _make_fl2va_spec()
    reg = pf.create_default_prompt_formatter_registry()

    # I2V single alignment header + 3-field order
    c_i2v = reg.compile(
        spec,
        pf.PromptFormatContext(backend="tela_minimax_h3", mode="i2v", frames=73, has_start_image=True),
    )
    assert c_i2v.formatter == "minimax_h3_fl2va"
    assert "Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video." in c_i2v.prompt_text
    assert "Picture 2" not in c_i2v.prompt_text
    assert "[Shot 1] 0.00 to 0.80 seconds:" in c_i2v.prompt_text
    assert "[Shot 1, continued] 0.80 to 1.90 seconds:" in c_i2v.prompt_text
    idx_desc = c_i2v.prompt_text.index("integrated_multimodal_description:")
    idx_snd = c_i2v.prompt_text.index("overall_soundscape:")
    idx_mus = c_i2v.prompt_text.index("non_diegetic_music:")
    assert idx_desc < idx_snd < idx_mus

    # FLF2V exact frames / 24.0 timestamp alignment (73 / 24 = 3.04s, 56 / 24 = 2.33s)
    c_flf73 = reg.compile(
        spec,
        pf.PromptFormatContext(
            backend="tela_minimax_h3", mode="flf2v", frames=73, has_start_image=True, has_end_image=True
        ),
    )
    assert "Picture 2 (from Shot 1) aligns with the 3.04-second mark of the target video." in c_flf73.prompt_text
    assert c_flf73.metadata["alignment_end_s"] == 3.04

    short_spec = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Performer"),),
        timeline=(cs.PromptBeat(start_s=0.0, end_s=2.3, action="Completes single turn.", shot=2),),
    )
    c_flf56 = reg.compile(
        short_spec,
        pf.PromptFormatContext(
            backend="tela_minimax_h3", mode="flf2v", frames=56, has_start_image=True, has_end_image=True
        ),
    )
    assert "Picture 2 (from Shot 2) aligns with the 2.33-second mark of the target video." in c_flf56.prompt_text

    # Fail closed on missing frames in FLF2V, wrong mode, or out-of-bounds <Picture 2> in I2V
    with pytest.raises(ValueError, match="known frame count"):
        reg.compile(
            short_spec,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="flf2v", frames=None, has_start_image=True, has_end_image=True),
        )
    with pytest.raises(ValueError, match="supports modes"):
        reg.compile(
            short_spec,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1),
            explicit_format="minimax_h3_fl2va",
        )
    bad_pic_ref = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Uses <Picture 2> erroneously"),),
        summary="Invalid slot reference in I2V.",
    )
    with pytest.raises(ValueError, match="<Picture 2>"):
        reg.compile(
            bad_pic_ref,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="i2v", frames=73, has_start_image=True),
        )


def test_minimax_h3_ref2va_formatter_six_sections_and_upfront_validation() -> None:
    reg = pf.create_default_prompt_formatter_registry()
    spec = _make_ref2va_spec(include_audio=True)
    compiled = reg.compile(
        spec,
        pf.PromptFormatContext(
            backend="tela_minimax_h3",
            mode="ref2va",
            frames=73,
            num_image_refs=1,
            num_video_refs=1,
            num_audio_refs=1,
        ),
    )
    assert compiled.formatter == "minimax_h3_ref2va"
    section_names = [
        "subject_definitions:",
        "summary:",
        "retention_analysis:",
        "detailed_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    ]
    positions = [compiled.prompt_text.index(sec) for sec in section_names]
    assert positions == sorted(positions)
    assert "<Subject 1> (<Picture 1>): fully_preserved" in compiled.prompt_text
    assert "<Subject 2> (<Video 1>): attribute_transfer" in compiled.prompt_text
    assert "<Subject 3> (<Audio 1>): fully_copy" in compiled.prompt_text
    assert compiled.metadata["retention_count"] == 3

    # Out-of-bounds <Audio 1>, <Video 1>, and <Picture 2> fail closed upfront
    with pytest.raises(ValueError, match="<Audio 1>"):
        reg.compile(
            spec,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1, num_video_refs=1, num_audio_refs=0),
        )
    with pytest.raises(ValueError, match="<Video 1>"):
        reg.compile(
            _make_ref2va_spec(include_audio=False),
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1, num_video_refs=0),
        )
    inline_oob = cs.PromptSpec(
        subjects=(
            cs.PromptSubject(id="actor", description="Performer", ref="<Picture 1>", retention="fully_preserved"),
        ),
        summary="References non-existent <Picture 2> inline.",
    )
    with pytest.raises(ValueError, match="<Picture 2>"):
        reg.compile(
            inline_oob,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1),
        )

    # Missing retention on a ref-backed subject or zero retention entries fails closed (Category A)
    missing_ret = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Performer", ref="<Picture 1>"),),
        summary="Missing retention tag.",
    )
    with pytest.raises(ValueError, match="retention"):
        reg.compile(
            missing_ret,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1),
        )
    zero_ret = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Performer"),),
        summary="No retention anywhere.",
    )
    with pytest.raises(ValueError, match="retention_analysis"):
        reg.compile(
            zero_ret,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1),
        )


def test_routing_precedence_and_third_party_plugin_formatter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Deterministic routing precedence: explicit > preset > (backend, mode) > plain_timeline
    assert (
        pf.resolve_prompt_format(
            explicit_format="plain_timeline",
            preset_format="minimax_h3_ref2va",
            backend_name="tela_minimax_h3",
            mode="i2v",
        )
        == "plain_timeline"
    )
    assert (
        pf.resolve_prompt_format(
            explicit_format="",
            preset_format="plain_timeline",
            backend_name="tela_minimax_h3",
            mode="i2v",
        )
        == "plain_timeline"
    )
    assert pf.resolve_prompt_format(backend_name="tela_minimax_h3", mode="i2v") == "minimax_h3_fl2va"
    assert pf.resolve_prompt_format(backend_name="tela_minimax_h3", mode="flf2v") == "minimax_h3_fl2va"
    assert pf.resolve_prompt_format(backend_name="comfyui_minimax_h3", mode="i2v") == "minimax_h3_fl2va"
    assert pf.resolve_prompt_format(backend_name="tela_minimax_h3", mode="ref2va") == "minimax_h3_ref2va"
    assert pf.resolve_prompt_format(backend_name="tela_minimax_h3", mode="viggle_swap") == "minimax_h3_ref2va"
    assert pf.resolve_prompt_format(backend_name="third_party_gen", mode="i2v") == "plain_timeline"

    # Third-party formatter-only plugin registered via existing `--plugin`
    plugin_py = tmp_path / "custom_prompt_plugin.py"
    plugin_py.write_text(
        "import contract_schemas as cs\n"
        "import prompt_formatters as pf\n"
        "class CustomStudioFormatter:\n"
        "    info = pf.PromptFormatterInfo(\n"
        "        name='custom_xml_fmt',\n"
        "        display_name='Custom XML Formatter',\n"
        "        supported_modes=('i2v', 'flf2v'),\n"
        "        summary='Test plugin formatter',\n"
        "    )\n"
        "    def format(self, spec: cs.PromptSpec, context: pf.PromptFormatContext) -> pf.CompiledPrompt:\n"
        "        return pf.CompiledPrompt(\n"
        "            formatter=self.info.name,\n"
        "            prompt_text=f'<custom>{spec.summary}</custom>',\n"
        "            negative_prompt=spec.negative_prompt,\n"
        "        )\n"
        "def register_prompt_formatter(registry: pf.PromptFormatterRegistry) -> None:\n"
        "    registry.register_formatter(CustomStudioFormatter())\n",
        encoding="utf-8",
    )

    rc = rvg.main(["--plugin", str(plugin_py), "--list-prompt-formatters"])
    assert rc == 0
    fmts = json.loads(capsys.readouterr().out)
    names = [f["name"] for f in fmts]
    assert names == ["custom_xml_fmt", "minimax_h3_fl2va", "minimax_h3_ref2va", "plain_timeline"]

    # Direct PromptFormatterRegistry.load_plugin + idempotent reload
    preg = pf.create_default_prompt_formatter_registry()
    preg.load_plugin(plugin_py)
    preg.load_plugin(plugin_py)
    compiled = preg.compile(
        _make_fl2va_spec(),
        pf.PromptFormatContext(backend="tela_minimax_h3", mode="i2v", frames=73),
        explicit_format="custom_xml_fmt",
    )
    assert compiled.prompt_text.startswith("<custom>")

    # Plugin with neither hook fails closed
    bad_plugin = tmp_path / "empty_plugin.py"
    bad_plugin.write_text("X = 1\n", encoding="utf-8")
    vreg = vb.create_default_video_registry()
    with pytest.raises(AttributeError, match="register_prompt_formatter"):
        vb.load_video_plugin(bad_plugin, vreg, prompt_registry=preg)


def test_cli_and_backends_prompt_spec_dry_run_and_mutual_exclusivity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    start_img = tmp_path / "start.png"
    end_img = tmp_path / "end.png"
    guide_vid = tmp_path / "guide.mp4"
    start_img.write_bytes(b"png")
    end_img.write_bytes(b"png")
    guide_vid.write_bytes(b"mp4")

    fl2va_yaml = tmp_path / "fl2va_spec.yaml"
    fl2va_yaml.write_text(yaml.safe_dump(_make_fl2va_spec().to_dict(), sort_keys=False), encoding="utf-8")
    ref2va_yaml = tmp_path / "ref2va_spec.yaml"
    ref2va_yaml.write_text(yaml.safe_dump(_make_ref2va_spec().to_dict(), sort_keys=False), encoding="utf-8")

    # 1. tela_minimax_h3 i2v dry-run auto-routes to minimax_h3_fl2va
    out_i2v = tmp_path / "out_i2v.mp4"
    res_json = tmp_path / "res_i2v.json"
    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--mode",
            "i2v",
            "--start-image",
            str(start_img),
            "--prompt-spec",
            str(fl2va_yaml),
            "--out-mp4",
            str(out_i2v),
            "--result-json",
            str(res_json),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["metadata"]["prompt_format"] == "minimax_h3_fl2va"
    assert "integrated_multimodal_description:" in payload["metadata"]["compiled_prompt"]
    assert payload["metadata"]["negative_prompt"] == "blurry limbs, camera shake, extra people"
    assert json.loads(res_json.read_text(encoding="utf-8")) == payload

    # 2. tela_minimax_h3 ref2va dry-run auto-routes to minimax_h3_ref2va
    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--mode",
            "ref2va",
            "--ref",
            str(start_img),
            "--ref",
            str(guide_vid),
            "--prompt-spec",
            str(ref2va_yaml),
            "--out-mp4",
            str(tmp_path / "out_ref2va.mp4"),
            "--dry-run",
        ]
    )
    assert rc == 0
    ref_payload = json.loads(capsys.readouterr().out)
    assert ref_payload["metadata"]["prompt_format"] == "minimax_h3_ref2va"
    assert "retention_analysis:" in ref_payload["metadata"]["compiled_prompt"]

    # 3. VideoPreset.prompt_format routing override (and explicit CLI override)
    custom_preset = tmp_path / "custom_i2v_preset.json"
    base_preset = json.loads((REPO_ROOT / "configs/video_presets/tela_fl2va_i2v_int8.json").read_text(encoding="utf-8"))
    base_preset["name"] = "custom_i2v_preset"
    base_preset["prompt_format"] = "plain_timeline"
    custom_preset.write_text(json.dumps(base_preset, indent=2), encoding="utf-8")

    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--preset",
            str(custom_preset),
            "--start-image",
            str(start_img),
            "--prompt-spec",
            str(fl2va_yaml),
            "--out-mp4",
            str(tmp_path / "out_preset_fmt.mp4"),
            "--dry-run",
        ]
    )
    assert rc == 0
    preset_payload = json.loads(capsys.readouterr().out)
    assert preset_payload["metadata"]["prompt_format"] == "plain_timeline"

    # Explicit --prompt-format overrides VideoPreset.prompt_format
    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--preset",
            str(custom_preset),
            "--start-image",
            str(start_img),
            "--prompt-spec",
            str(fl2va_yaml),
            "--prompt-format",
            "minimax_h3_fl2va",
            "--out-mp4",
            str(tmp_path / "out_explicit_fmt.mp4"),
            "--dry-run",
        ]
    )
    assert rc == 0
    explicit_payload = json.loads(capsys.readouterr().out)
    assert explicit_payload["metadata"]["prompt_format"] == "minimax_h3_fl2va"

    # 4. comfyui_minimax_h3 flf2v dry-run compiles FL2VA alignment timestamp
    rc = rvg.main(
        [
            "--backend",
            "comfyui_minimax_h3",
            "--mode",
            "flf2v",
            "--start-image",
            str(start_img),
            "--end-image",
            str(end_img),
            "--frames",
            "73",
            "--prompt-spec",
            str(fl2va_yaml),
            "--out-mp4",
            str(tmp_path / "out_comfy.mp4"),
            "--dry-run",
        ]
    )
    assert rc == 0
    comfy_payload = json.loads(capsys.readouterr().out)
    assert comfy_payload["metadata"]["prompt_format"] == "minimax_h3_fl2va"
    assert "3.04-second mark" in comfy_payload["metadata"]["compiled_prompt"]

    # 5. Multi-segment FLF2V with per-segment & top-level prompt_spec
    segs_json = tmp_path / "segs.json"
    segs_json.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start_image": str(start_img),
                        "end_image": str(end_img),
                        "frames": 56,
                        "prompt_spec": {
                            "subjects": [{"id": "actor", "description": "Performer"}],
                            "timeline": [{"start_s": 0.0, "end_s": 2.2, "action": "Segment 1 motion."}],
                        },
                    },
                    {
                        "start_image": str(end_img),
                        "end_image": str(start_img),
                        "frames": 73,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--mode",
            "flf2v",
            "--segments-json",
            str(segs_json),
            "--prompt-spec",
            str(fl2va_yaml),
            "--out-mp4",
            str(tmp_path / "out_multi.mp4"),
            "--dry-run",
        ]
    )
    assert rc == 0
    multi_payload = json.loads(capsys.readouterr().out)
    assert multi_payload["metadata"]["prompt_format"] == "minimax_h3_fl2va"
    assert "2.33-second mark" in multi_payload["metadata"]["compiled_prompts"][0]
    assert "3.04-second mark" in multi_payload["metadata"]["compiled_prompts"][1]

    # 6. Backward compatibility: raw prompt omits prompt_format metadata
    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--mode",
            "i2v",
            "--start-image",
            str(start_img),
            "--prompt",
            "raw verbatim prompt",
            "--out-mp4",
            str(tmp_path / "out_raw.mp4"),
            "--dry-run",
        ]
    )
    assert rc == 0
    raw_payload = json.loads(capsys.readouterr().out)
    assert "prompt_format" not in raw_payload["metadata"]

    # 7. Fail-closed mutual exclusivity & prompt_format without prompt_spec
    with pytest.raises(ValueError, match="at most one"):
        rvg.main(
            [
                "--backend",
                "tela_minimax_h3",
                "--start-image",
                str(start_img),
                "--prompt",
                "raw",
                "--prompt-spec",
                str(fl2va_yaml),
                "--out-mp4",
                str(tmp_path / "bad.mp4"),
                "--dry-run",
            ]
        )
    with pytest.raises(ValueError, match="prompt_format"):
        rvg.main(
            [
                "--backend",
                "tela_minimax_h3",
                "--start-image",
                str(start_img),
                "--prompt",
                "raw",
                "--prompt-format",
                "minimax_h3_fl2va",
                "--out-mp4",
                str(tmp_path / "bad2.mp4"),
                "--dry-run",
            ]
        )


def test_pipeline_orchestrator_inline_and_file_prompt_spec(tmp_path: Path) -> None:
    start_img = tmp_path / "start.png"
    start_img.write_bytes(b"png")

    # 1. Inline prompt_spec in PipelineRecipe
    inline_recipe = cs.PipelineRecipe.from_dict(
        {
            "name": "inline_prompt_spec_test",
            "tag": "inline_ps",
            "out_dir": str(tmp_path / "out_inline"),
            "video_gen": {
                "backend": "tela_minimax_h3",
                "mode": "i2v",
                "start_image": str(start_img),
                "prompt_spec": _make_fl2va_spec().to_dict(),
                "frames": 73,
                "seed": 42,
            },
        }
    )
    plan = rp.build_pipeline_plan(inline_recipe, from_stage="video_gen", to_stage="video_gen", dry_run=True)
    vg_stage = plan.summary["stages"][0]
    assert vg_stage["prompt_spec_source"] == "inline"
    assert vg_stage["prompt_format"] == "minimax_h3_fl2va"
    cmd = vg_stage["commands"][0]
    assert "--prompt-spec" in cmd
    spec_tmp_path = Path(cmd[cmd.index("--prompt-spec") + 1])
    assert any(tp == spec_tmp_path for tp, _ in plan.temp_files)

    # Non-dry-run execute_pipeline writes temp prompt_spec JSON and cleans it up in finally:
    exec_plan = rp.build_pipeline_plan(inline_recipe, from_stage="video_gen", to_stage="video_gen", dry_run=False)
    seen_exists: list[bool] = []

    def _fake_run(sub_cmd: list[str], *, label: str, env_overrides: dict[str, str] | None = None) -> None:
        _ = label, env_overrides
        p_idx = sub_cmd.index("--prompt-spec") + 1
        seen_exists.append(Path(sub_cmd[p_idx]).is_file())

    with mock.patch.object(rp, "_run_subprocess", side_effect=_fake_run):
        rp.execute_pipeline(exec_plan)
    assert seen_exists == [True]
    assert not spec_tmp_path.exists()

    # 2. External file prompt_spec + explicit prompt_format, executed through real run_video_gen --dry-run
    ext_spec = tmp_path / "ext_spec.yaml"
    ext_spec.write_text(yaml.safe_dump(_make_fl2va_spec().to_dict(), sort_keys=False), encoding="utf-8")
    file_recipe = cs.PipelineRecipe.from_dict(
        {
            "name": "file_prompt_spec_test",
            "tag": "file_ps",
            "out_dir": str(tmp_path / "out_file"),
            "video_gen": {
                "backend": "tela_minimax_h3",
                "mode": "i2v",
                "start_image": str(start_img),
                "prompt_spec": "ext_spec.yaml",
                "prompt_format": "plain_timeline",
                "frames": 73,
            },
        }
    )
    file_plan = rp.build_pipeline_plan(
        file_recipe, recipe_dir=tmp_path, from_stage="video_gen", to_stage="video_gen", dry_run=True
    )
    vg_file_stage = file_plan.summary["stages"][0]
    assert vg_file_stage["prompt_spec_source"] == str(ext_spec.resolve())
    assert vg_file_stage["prompt_format"] == "plain_timeline"
    file_cmd = vg_file_stage["commands"][0]
    assert "--prompt-format" in file_cmd
    assert file_cmd[file_cmd.index("--prompt-format") + 1] == "plain_timeline"
    # Verify Stage 1 command executes cleanly through real run_video_gen.py --dry-run
    proc = subprocess.run([*file_cmd, "--dry-run"], capture_output=True, text=True, check=True)
    stage1_out = json.loads(proc.stdout)
    assert stage1_out["metadata"]["prompt_format"] == "plain_timeline"

    # 3. Fail-closed mutual exclusivity & prompt_format without prompt_spec on PipelineVideoStageConfig
    with pytest.raises(ValueError, match="mutually exclusive"):
        cs.PipelineVideoStageConfig.from_dict({"prompt": "raw", "prompt_spec": _make_fl2va_spec().to_dict()})
    with pytest.raises(ValueError, match="mutually exclusive"):
        cs.PipelineVideoStageConfig.from_dict({"prompt_file": "p.txt", "prompt_spec": "spec.yaml"})
    with pytest.raises(ValueError, match="prompt_format"):
        cs.PipelineVideoStageConfig.from_dict({"prompt": "raw", "prompt_format": "minimax_h3_fl2va"})
