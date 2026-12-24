"""Unit & integration tests for model-agnostic PromptSpec contract and pluggable PromptFormatterRegistry (#108)."""
from __future__ import annotations

import gc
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
        camera={
            "angle": "35-degree oblique front",
            "motion": "static locked tripod",
            "framing": "full body from head to shoes stays inside frame",
        },
        scene="Empty light-grey cyclorama room with crisp diagonal floor perspective grid.",
        summary="Single continuous 0.5x slow-motion take of a balanced forward reach.",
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
            id="motion_guide",
            description="Guide motion performance and timing from <Video 1>",
            ref="<Video 1>",
            retention="attribute_transfer",
            retention_note="transfer camera framing and body timing from <Video 1>",
        ),
    ]
    if include_audio:
        subjects.append(
            cs.PromptSubject(
                id="soundtrack",
                description="Rhythmic footstep track from <Audio 1>",
                ref="<Audio 1>",
                retention="fully_copy",
                retention_note="keep exact beat timing from <Audio 1>",
            )
        )
    return cs.PromptSpec(
        subjects=tuple(subjects),
        camera="Inherits locked framing and camera trajectory from <Video 1>.",
        summary="Single continuous take replacing the performer in <Video 1> with <Subject 1>.",
        timeline=(
            cs.PromptBeat(start_s=0.0, end_s=1.2, action="<Subject 1> starts in a balanced stance.", shot=1),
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
        "camera='Static locked 35-degree front tripod.', "
        "timeline=(cs.PromptBeat(start_s=0.0, end_s=3.0, action='Performs controlled step.'),)"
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


def test_bundled_prompt_templates_load_roundtrip_and_compile() -> None:
    """Starter templates under `configs/prompt_templates/` load cleanly and compile against their target modes."""
    tpl_dir = REPO_ROOT / "configs" / "prompt_templates"
    tpl_paths = sorted(tpl_dir.glob("*.template.yaml"))
    assert [p.name for p in tpl_paths] == [
        "ref2va_inherit_camera.template.yaml",
        "static_35deg_mocap.template.yaml",
    ]
    reg = pf.create_default_prompt_formatter_registry()

    static_spec = rvg.load_prompt_spec_file(str(tpl_dir / "static_35deg_mocap.template.yaml"))
    assert cs.PromptSpec.from_dict(static_spec.to_dict()) == static_spec
    c_fl2va = reg.compile(
        static_spec,
        pf.PromptFormatContext(backend="tela_minimax_h3", mode="i2v", frames=73, has_start_image=True),
    )
    assert c_fl2va.formatter == "minimax_h3_fl2va"
    assert "integrated_multimodal_description:" in c_fl2va.prompt_text

    ref_spec = rvg.load_prompt_spec_file(str(tpl_dir / "ref2va_inherit_camera.template.yaml"))
    assert cs.PromptSpec.from_dict(ref_spec.to_dict()) == ref_spec
    c_ref = reg.compile(
        ref_spec,
        pf.PromptFormatContext(
            backend="tela_minimax_h3", mode="ref2va", frames=73, num_image_refs=1, num_video_refs=1
        ),
    )
    assert c_ref.formatter == "minimax_h3_ref2va"
    assert "retention_analysis:" in c_ref.prompt_text


def test_prompt_spec_immutability_roundtrip_and_neutral_defaults(tmp_path: Path) -> None:
    # Neutral defaults when optional fields are omitted or blank
    minimal = cs.PromptSpec.from_dict(
        {
            "subjects": [{"id": "actor", "description": "Performer"}],
            "camera": "Locked front tripod",
            "timeline": [{"start_s": 0.0, "end_s": 3.0, "action": "Balanced neutral walk cycle."}],
            "scene": None,
            "summary": None,
            "soundscape": "",
            "music": None,
            "constraints": None,
            "negative_prompt": None,
        }
    )
    assert minimal.camera["description"] == "Locked front tripod"
    assert minimal.scene == ""
    assert minimal.summary == ""
    assert minimal.soundscape == "N/A"
    assert minimal.music == "N/A"
    assert minimal.negative_prompt == ""
    assert minimal.constraints == ()
    assert cs.PromptSpec.from_dict(minimal.to_dict()) == minimal

    # Valid upstream visual (`newly_generated`) and audio (`weak_reference`) retention verbs
    s_vis = cs.PromptSubject(id="bg", description="Backdrop", ref="<Picture 1>", retention="newly_generated")
    s_aud = cs.PromptSubject(id="vox", description="Reference voice", ref="<Audio 1>", retention="weak_reference")
    assert s_vis.retention == "newly_generated"
    assert s_aud.retention == "weak_reference"

    # Deep immutability
    with pytest.raises(TypeError):
        minimal.camera["angle"] = "mutated"  # type: ignore[index]
    with pytest.raises(AttributeError):
        minimal.summary = "mutated"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        minimal.subjects[0].id = "mutated"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        minimal.timeline[0].action = "mutated"  # type: ignore[misc]

    # JSON file round-trip
    full_spec = _make_fl2va_spec()
    spec_json = tmp_path / "prompt_spec.json"
    spec_json.write_text(json.dumps(full_spec.to_dict(), indent=2), encoding="utf-8")
    assert cs.PromptSpec.from_json_file(spec_json) == full_spec


def test_prompt_spec_required_intent_fail_closed_validation() -> None:
    valid_tl = [{"start_s": 0.0, "end_s": 3.0, "action": "Steps forward."}]
    valid_cam = "Locked 35-degree front tripod."
    bad_specs = [
        ({"subjects": [], "camera": valid_cam, "timeline": valid_tl}, "at least one subject"),
        (
            {
                "subjects": [
                    {"id": "Actor", "description": "First"},
                    {"id": " actor ", "description": "Duplicate"},
                ],
                "camera": valid_cam,
                "timeline": valid_tl,
            },
            "Duplicate",
        ),
        (
            {"subjects": [{"id": "actor", "description": "Performer"}], "timeline": valid_tl},
            "PromptSpec.camera is required",
        ),
        (
            {"subjects": [{"id": "actor", "description": "Performer"}], "camera": "   ", "timeline": valid_tl},
            "PromptSpec.camera is required",
        ),
        (
            {"subjects": [{"id": "actor", "description": "Performer"}], "camera": valid_cam, "summary": "Only summary"},
            "at least one motion beat",
        ),
        (
            {"subjects": [{"id": "actor", "description": "Performer"}], "camera": valid_cam, "timeline": []},
            "at least one motion beat",
        ),
        (
            {
                "subjects": [{"id": "actor", "description": "Performer"}],
                "camera": valid_cam,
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
                "camera": valid_cam,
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
                "camera": valid_cam,
                "timeline": [{"start_s": 1.0, "end_s": 1.0, "action": "Zero length"}],
            },
            "strictly greater",
        ),
        (
            {
                "subjects": [{"id": "actor", "description": "Performer", "ref": "<Picture 0>"}],
                "camera": valid_cam,
                "timeline": valid_tl,
            },
            "PromptSubject.ref",
        ),
        (
            {
                "subjects": [
                    {"id": "actor", "description": "Performer", "ref": "<Picture 1>", "retention": "bogus_tag"}
                ],
                "camera": valid_cam,
                "timeline": valid_tl,
            },
            "PromptSubject.retention",
        ),
        (
            {
                "subjects": [
                    {"id": "actor", "description": "Performer", "ref": "<Picture 1>", "retention": "fully_copy"}
                ],
                "camera": valid_cam,
                "timeline": valid_tl,
            },
            "invalid for visual ref",
        ),
        (
            {
                "subjects": [
                    {"id": "track", "description": "Audio track", "ref": "<Audio 1>", "retention": "fully_preserved"}
                ],
                "camera": valid_cam,
                "timeline": valid_tl,
            },
            "invalid for audio ref",
        ),
        (
            {
                "subjects": [{"id": "actor", "description": "Performer"}],
                "camera": valid_cam,
                "timeline": valid_tl,
                "studio_camera": "legacy key",
            },
            "Unknown PromptSpec",
        ),
    ]
    for payload, pat in bad_specs:
        with pytest.raises(ValueError, match=pat):
            cs.PromptSpec.from_dict(payload)


def test_plain_timeline_formatter_and_duration_coverage_bounds() -> None:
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
    assert "Camera:" in compiled.prompt_text
    assert "Scene:" in compiled.prompt_text
    assert "Constraints:" in compiled.prompt_text
    assert "Soundscape:" not in compiled.prompt_text
    assert compiled.negative_prompt == "blurry limbs, camera shake, extra people"

    # 1. Strict overrun guard rejects 3.29s on a 73-frame (3.04s) clip
    overrun_spec = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Performer"),),
        camera="Static front tripod.",
        timeline=(cs.PromptBeat(start_s=0.0, end_s=3.29, action="Overruns clip length."),),
    )
    with pytest.raises(ValueError, match="exceeding target clip duration"):
        reg.compile(
            overrun_spec,
            pf.PromptFormatContext(backend="wan_custom", mode="i2v", frames=73, has_start_image=True),
        )

    # 2. Missing 0.0s start fails closed (e.g. 2.0s-3.0s leaves intro unprompted)
    late_start = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Performer"),),
        camera="Static front tripod.",
        timeline=(cs.PromptBeat(start_s=2.0, end_s=3.0, action="Starts too late."),),
    )
    with pytest.raises(ValueError, match="must start at 0.00s"):
        reg.compile(
            late_start,
            pf.PromptFormatContext(backend="wan_custom", mode="i2v", frames=73, has_start_image=True),
        )

    # 3. Under-coverage (< 80% of clip duration) fails closed (e.g. 0.0s-1.8s on 3.04s clip)
    under_fill = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Performer"),),
        camera="Static front tripod.",
        timeline=(cs.PromptBeat(start_s=0.0, end_s=1.8, action="Ends way too early."),),
    )
    with pytest.raises(ValueError, match="under-covering target clip duration"):
        reg.compile(
            under_fill,
            pf.PromptFormatContext(backend="wan_custom", mode="i2v", frames=73, has_start_image=True),
        )


def test_minimax_h3_fl2va_formatter_i2v_flf2v_and_multishot_alignment() -> None:
    spec = _make_fl2va_spec()
    reg = pf.create_default_prompt_formatter_registry()

    # I2V uses exact upstream `base-en.txt` alignment header + 3-field order
    c_i2v = reg.compile(
        spec,
        pf.PromptFormatContext(backend="tela_minimax_h3", mode="i2v", frames=73, has_start_image=True),
    )
    assert c_i2v.formatter == "minimax_h3_fl2va"
    assert (
        "For the target video, at 0.00 seconds into the target video, "
        "<Picture 1> (from [Shot 1]) is fully referenced."
    ) in c_i2v.prompt_text
    assert "Picture 2" not in c_i2v.prompt_text
    assert "[Shot 1] 0.00s-0.80s:" in c_i2v.prompt_text
    assert "[Shot 1, continued]" not in c_i2v.prompt_text
    idx_desc = c_i2v.prompt_text.index("integrated_multimodal_description:")
    idx_snd = c_i2v.prompt_text.index("overall_soundscape:")
    idx_mus = c_i2v.prompt_text.index("non_diegetic_music:")
    assert idx_desc < idx_snd < idx_mus

    # Multi-shot uses `[Shot 1]` (no timestamp) and `[Shot 2] At MM:SS.mmm,`
    multi_shot = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Performer"),),
        camera="Locked oblique camera.",
        timeline=(
            cs.PromptBeat(start_s=0.0, end_s=1.25, action="Opens in ready stance.", shot=1),
            cs.PromptBeat(start_s=1.25, end_s=2.33, action="Cuts to medium follow-through.", shot=2),
        ),
    )
    c_flf56 = reg.compile(
        multi_shot,
        pf.PromptFormatContext(
            backend="tela_minimax_h3", mode="flf2v", frames=56, has_start_image=True, has_end_image=True
        ),
    )
    assert "Picture 2 (from Shot 2) aligns with the 2.33-second mark of the target video." in c_flf56.prompt_text
    assert "[Shot 1] Opens in ready stance." in c_flf56.prompt_text
    assert "[Shot 2] At 00:01.250, Cuts to medium follow-through." in c_flf56.prompt_text
    assert c_flf56.metadata["alignment_end_s"] == 2.33

    # FLF2V 73 frames -> 3.04s exact alignment
    c_flf73 = reg.compile(
        spec,
        pf.PromptFormatContext(
            backend="tela_minimax_h3", mode="flf2v", frames=73, has_start_image=True, has_end_image=True
        ),
    )
    assert "Picture 2 (from Shot 1) aligns with the 3.04-second mark of the target video." in c_flf73.prompt_text
    assert c_flf73.metadata["alignment_end_s"] == 3.04

    # Fail closed on missing frames in FLF2V, wrong mode, or out-of-bounds <Picture 2> in I2V
    with pytest.raises(ValueError, match="known frame count"):
        reg.compile(
            multi_shot,
            pf.PromptFormatContext(
                backend="tela_minimax_h3", mode="flf2v", frames=None, has_start_image=True, has_end_image=True
            ),
        )
    with pytest.raises(ValueError, match="supports modes"):
        reg.compile(
            multi_shot,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1),
            explicit_format="minimax_h3_fl2va",
        )
    bad_pic_ref = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Uses <Picture 2> erroneously"),),
        camera="Static tripod.",
        timeline=(cs.PromptBeat(start_s=0.0, end_s=3.0, action="Invalid slot reference in I2V."),),
    )
    with pytest.raises(ValueError, match="<Picture 2>"):
        reg.compile(
            bad_pic_ref,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="i2v", frames=73, has_start_image=True),
        )


def test_minimax_h3_ref2va_formatter_six_sections_and_upfront_validation() -> None:
    reg = pf.create_default_prompt_formatter_registry()
    spec = _make_ref2va_spec(include_audio=True)

    # Guide video embedded soundtrack supplies <Audio 1> even when num_audio_refs == 0
    compiled = reg.compile(
        spec,
        pf.PromptFormatContext(
            backend="tela_minimax_h3",
            mode="ref2va",
            frames=73,
            num_image_refs=1,
            num_video_refs=1,
            num_audio_refs=0,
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
    assert "<Subject 1> (throughout [Shot 1]): fully_preserved from <Picture 1>" in compiled.prompt_text
    assert "<Video 1> (throughout [Shot 1]): attribute_transfer" in compiled.prompt_text
    assert "<Audio 1> (throughout [Shot 1]): fully_copy" in compiled.prompt_text
    subj_block = compiled.prompt_text[positions[0] : positions[1]]
    assert "<Audio 1>" not in subj_block
    assert compiled.metadata["retention_count"] == 3

    tl_3s = (cs.PromptBeat(start_s=0.0, end_s=3.0, action="Performs motion."),)

    # Out-of-bounds <Audio 1> (0 videos + 0 audios) and <Video 1> fail closed upfront
    with pytest.raises(ValueError, match="<Audio 1>"):
        reg.compile(
            cs.PromptSpec(
                subjects=(
                    cs.PromptSubject(id="actor", description="Performer", ref="<Picture 1>", retention="fully_preserved"),
                    cs.PromptSubject(id="vox", description="Audio", ref="<Audio 1>", retention="fully_copy"),
                ),
                camera="Static tripod.",
                timeline=tl_3s,
            ),
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1, num_video_refs=0, num_audio_refs=0),
        )
    with pytest.raises(ValueError, match="<Video 1>"):
        reg.compile(
            _make_ref2va_spec(include_audio=False),
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1, num_video_refs=0),
        )

    # Inline-cited <Picture 2> without a matching retention entry fails closed
    inline_missing_ret = cs.PromptSpec(
        subjects=(
            cs.PromptSubject(
                id="actor",
                description="Performer from <Picture 1> in <Picture 2>",
                ref="<Picture 1>",
                retention="fully_preserved",
            ),
        ),
        camera="Static tripod.",
        timeline=tl_3s,
    )
    with pytest.raises(ValueError, match="missing retention.*<Picture 2>"):
        reg.compile(
            inline_missing_ret,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=2),
        )

    # Malformed inline tags (<Picture 0>, lowercase <picture 9>) fail closed upfront
    for bad_tag in ("<Picture 0>", "<picture 9>", "<Video 0>"):
        bad_inline = cs.PromptSpec(
            subjects=(
                cs.PromptSubject(id="actor", description="Performer", ref="<Picture 1>", retention="fully_preserved"),
            ),
            camera="Static tripod.",
            summary=f"Contains malformed tag {bad_tag}.",
            timeline=tl_3s,
        )
        with pytest.raises(ValueError, match="malformed reference tag"):
            reg.compile(
                bad_inline,
                pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=2),
            )

    # Label collision check: first subject named `Subject 2` + second auto-numbered subject -> distinct tags
    no_collision = cs.PromptSpec(
        subjects=(
            cs.PromptSubject(id="Subject 2", description="Secondary actor", ref="<Picture 1>", retention="fully_preserved"),
            cs.PromptSubject(id="prop", description="Handheld prop", ref="<Picture 2>", retention="partially_preserved"),
        ),
        camera="Static tripod.",
        timeline=tl_3s,
    )
    c_nocol = reg.compile(
        no_collision,
        pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=2),
    )
    assert "<Subject 2> (from <Picture 1>)" in c_nocol.prompt_text
    assert "<Subject 1> (prop) (from <Picture 2>)" in c_nocol.prompt_text

    # Missing retention on a ref-backed subject or zero retention entries fails closed
    missing_ret = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Performer", ref="<Picture 1>"),),
        camera="Static tripod.",
        timeline=tl_3s,
    )
    with pytest.raises(ValueError, match="retention"):
        reg.compile(
            missing_ret,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1),
        )
    zero_ret = cs.PromptSpec(
        subjects=(cs.PromptSubject(id="actor", description="Performer"),),
        camera="Static tripod.",
        timeline=tl_3s,
    )
    with pytest.raises(ValueError, match="retention_analysis"):
        reg.compile(
            zero_ret,
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", num_image_refs=1),
        )


def test_routing_precedence_plugin_dedup_and_supported_modes_enforcement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Deterministic 3-tier routing: explicit > (backend, mode) > plain_timeline
    assert (
        pf.resolve_prompt_format(explicit_format="plain_timeline", backend_name="tela_minimax_h3", mode="i2v")
        == "plain_timeline"
    )
    assert pf.resolve_prompt_format(backend_name="tela_minimax_h3", mode="i2v") == "minimax_h3_fl2va"
    assert pf.resolve_prompt_format(backend_name="tela_minimax_h3", mode="flf2v") == "minimax_h3_fl2va"
    assert pf.resolve_prompt_format(backend_name="comfyui_minimax_h3", mode="i2v") == "minimax_h3_fl2va"
    assert pf.resolve_prompt_format(backend_name="tela_minimax_h3", mode="ref2va") == "minimax_h3_ref2va"
    assert pf.resolve_prompt_format(backend_name="tela_minimax_h3", mode="viggle_swap") == "minimax_h3_ref2va"
    assert pf.resolve_prompt_format(backend_name="third_party_gen", mode="i2v") == "plain_timeline"

    # Third-party formatter-only plugin declaring ONLY `i2v`
    plugin_py = tmp_path / "custom_prompt_plugin.py"
    plugin_py.write_text(
        "import contract_schemas as cs\n"
        "import prompt_formatters as pf\n"
        "class CustomXmlFormatter:\n"
        "    info = pf.PromptFormatterInfo(\n"
        "        name='custom_xml_fmt',\n"
        "        display_name='Custom XML Formatter',\n"
        "        supported_modes=('i2v',),\n"
        "        summary='Test plugin formatter',\n"
        "    )\n"
        "    def format(self, spec: cs.PromptSpec, context: pf.PromptFormatContext) -> pf.CompiledPrompt:\n"
        "        return pf.CompiledPrompt(\n"
        "            formatter=self.info.name,\n"
        "            prompt_text=f'<custom>{spec.summary}</custom>',\n"
        "            negative_prompt=spec.negative_prompt,\n"
        "        )\n"
        "def register_prompt_formatter(registry: pf.PromptFormatterRegistry) -> None:\n"
        "    registry.register_formatter(CustomXmlFormatter())\n",
        encoding="utf-8",
    )

    rc = rvg.main(["--plugin", str(plugin_py), "--list-prompt-formatters"])
    assert rc == 0
    fmts = json.loads(capsys.readouterr().out)
    assert [f["name"] for f in fmts] == ["custom_xml_fmt", "minimax_h3_fl2va", "minimax_h3_ref2va", "plain_timeline"]

    # Idempotent plugin loading through single load_video_plugin entrypoint
    preg = pf.create_default_prompt_formatter_registry()
    vreg = vb.create_default_video_registry()
    vb.load_video_plugin(plugin_py, vreg, prompt_registry=preg)
    vb.load_video_plugin(plugin_py, vreg, prompt_registry=preg)
    compiled = preg.compile(
        _make_fl2va_spec(),
        pf.PromptFormatContext(backend="tela_minimax_h3", mode="i2v", frames=73),
        explicit_format="custom_xml_fmt",
    )
    assert compiled.prompt_text.startswith("<custom>")

    # Registry.compile() enforces formatter.info.supported_modes even for plugin formatters
    with pytest.raises(ValueError, match="supports modes"):
        preg.compile(
            _make_fl2va_spec(),
            pf.PromptFormatContext(backend="tela_minimax_h3", mode="ref2va", frames=73),
            explicit_format="custom_xml_fmt",
        )

    # Short-lived PromptFormatterRegistry instances never suffer id()-reuse cache collisions
    for _ in range(50):
        fresh_preg = pf.create_default_prompt_formatter_registry()
        vb.load_video_plugin(plugin_py, vreg, prompt_registry=fresh_preg)
        assert fresh_preg.get("custom_xml_fmt").info.name == "custom_xml_fmt"
        del fresh_preg
        gc.collect()

    # Plugin with neither hook fails closed
    bad_plugin = tmp_path / "empty_plugin.py"
    bad_plugin.write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(AttributeError, match="register_prompt_formatter"):
        vb.load_video_plugin(bad_plugin, vreg, prompt_registry=preg)


def test_third_party_plugin_backend_receives_compiled_prompt_and_rejects_bad_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Third-party backends receive compiled plain text via `plain_timeline` fallback and fail closed on unknown formats."""
    start_img = tmp_path / "start.png"
    start_img.write_bytes(b"png")
    spec_yaml = tmp_path / "spec.yaml"
    spec_yaml.write_text(yaml.safe_dump(_make_fl2va_spec().to_dict(), sort_keys=False), encoding="utf-8")

    plugin_backend = tmp_path / "wan_plugin.py"
    plugin_backend.write_text(
        "import video_backends as vb\n"
        "class WanMockBackend:\n"
        "    capabilities = vb.VideoBackendCapabilities(\n"
        "        name='wan_mock',\n"
        "        display_name='Wan Mock',\n"
        "        supported_modes=('i2v',),\n"
        "        supports_multi_segment=False,\n"
        "        min_vram_gb=12,\n"
        "        summary='Mock third-party backend consuming plain prompt text only',\n"
        "        runtime_notes='test',\n"
        "    )\n"
        "    def build_commands(self, request: vb.VideoGenRequest) -> list[list[str]]:\n"
        "        return [['wan', '--prompt', request.prompt, '--neg', request.negative_prompt]]\n"
        "    def generate(self, request: vb.VideoGenRequest, *, dry_run: bool = False) -> vb.VideoGenResult:\n"
        "        return vb.VideoGenResult(\n"
        "            backend=self.capabilities.name,\n"
        "            mode=request.mode or 'i2v',\n"
        "            out_mp4=request.out_mp4,\n"
        "            commands=self.build_commands(request),\n"
        "        )\n"
        "def register(registry: vb.VideoBackendRegistry) -> None:\n"
        "    registry.register_backend(WanMockBackend())\n",
        encoding="utf-8",
    )

    rc = rvg.main(
        [
            "--plugin",
            str(plugin_backend),
            "--backend",
            "wan_mock",
            "--start-image",
            str(start_img),
            "--frames",
            "73",
            "--prompt-spec",
            str(spec_yaml),
            "--out-mp4",
            str(tmp_path / "wan_out.mp4"),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["metadata"]["prompt_format"] == "plain_timeline"
    assert payload["commands"][0][2] == payload["metadata"]["compiled_prompt"]
    assert "0.00s-0.80s:" in payload["commands"][0][2]
    assert payload["commands"][0][4] == "blurry limbs, camera shake, extra people"

    # Unknown --prompt-format fails closed before reaching the third-party backend
    with pytest.raises(KeyError, match="Unknown prompt formatter"):
        rvg.main(
            [
                "--plugin",
                str(plugin_backend),
                "--backend",
                "wan_mock",
                "--start-image",
                str(start_img),
                "--prompt-spec",
                str(spec_yaml),
                "--prompt-format",
                "nope",
                "--out-mp4",
                str(tmp_path / "wan_bad.mp4"),
                "--dry-run",
            ]
        )


def test_cli_and_backends_prompt_spec_dry_run_and_mutual_exclusivity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    start_img = tmp_path / "start.png"
    end_img = tmp_path / "end.png"
    guide_vid = tmp_path / "guide.mp4"
    start_img.write_bytes(b"png")
    end_img.write_bytes(b"png")
    guide_vid.write_bytes(b"mp4")

    # Tab-indented JSON spec must parse cleanly via json.loads (RFC 8259)
    fl2va_json = tmp_path / "fl2va_spec.json"
    fl2va_json.write_text(json.dumps(_make_fl2va_spec().to_dict(), indent="\t"), encoding="utf-8")
    ref2va_yaml = tmp_path / "ref2va_spec.yaml"
    ref2va_yaml.write_text(yaml.safe_dump(_make_ref2va_spec().to_dict(), sort_keys=False), encoding="utf-8")

    # 1. tela_minimax_h3 i2v dry-run auto-routes to minimax_h3_fl2va & warns about cfg=1.0 negative_prompt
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
            str(fl2va_json),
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
    assert payload["metadata"]["warnings"]
    assert "--prompt-neg" not in payload["commands"][0]
    assert json.loads(res_json.read_text(encoding="utf-8")) == payload

    # 2. tela preset with cfg > 1.0 forwards --prompt-neg without warning; explicit --prompt-format overrides default
    cfg_preset = tmp_path / "cfg_preset.json"
    base_preset = json.loads((REPO_ROOT / "configs/video_presets/tela_fl2va_i2v_int8.json").read_text(encoding="utf-8"))
    base_preset["name"] = "cfg_preset"
    base_preset["cfg"] = 4.5
    cfg_preset.write_text(json.dumps(base_preset, indent=2), encoding="utf-8")

    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--preset",
            str(cfg_preset),
            "--start-image",
            str(start_img),
            "--prompt-spec",
            str(fl2va_json),
            "--prompt-format",
            "plain_timeline",
            "--out-mp4",
            str(tmp_path / "out_cfg.mp4"),
            "--dry-run",
        ]
    )
    assert rc == 0
    cfg_payload = json.loads(capsys.readouterr().out)
    assert cfg_payload["metadata"]["prompt_format"] == "plain_timeline"
    assert "--prompt-neg" in cfg_payload["commands"][0]
    assert "warnings" not in cfg_payload["metadata"]

    # 3. tela_minimax_h3 ref2va dry-run auto-routes to minimax_h3_ref2va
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

    # 4. comfyui_minimax_h3 flf2v dry-run compiles FL2VA alignment timestamp & warns on negative_prompt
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
            str(fl2va_json),
            "--out-mp4",
            str(tmp_path / "out_comfy.mp4"),
            "--dry-run",
        ]
    )
    assert rc == 0
    comfy_payload = json.loads(capsys.readouterr().out)
    assert comfy_payload["metadata"]["prompt_format"] == "minimax_h3_fl2va"
    assert "3.04-second mark" in comfy_payload["metadata"]["compiled_prompt"]
    assert comfy_payload["metadata"]["warnings"]

    # 5. Multi-segment FLF2V with top-level prompt_spec + mixed raw segment aligns compiled_prompts 1:1
    segs_json = tmp_path / "segs.json"
    segs_json.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start_image": str(start_img),
                        "end_image": str(end_img),
                        "frames": 56,
                        "prompt": "raw override for segment 1",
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
            str(fl2va_json),
            "--out-mp4",
            str(tmp_path / "out_multi.mp4"),
            "--dry-run",
        ]
    )
    assert rc == 0
    multi_payload = json.loads(capsys.readouterr().out)
    assert multi_payload["metadata"]["prompt_format"] == "minimax_h3_fl2va"
    assert multi_payload["metadata"]["compiled_prompts"][0] is None
    assert "3.04-second mark" in multi_payload["metadata"]["compiled_prompts"][1]
    assert multi_payload["metadata"]["negative_prompt"] == "blurry limbs, camera shake, extra people"

    # Retracted per-segment `prompt_spec` key fails closed as unknown segment key
    bad_segs = tmp_path / "bad_segs.json"
    bad_segs.write_text(
        json.dumps(
            {
                "segments": [
                    {"start_image": str(start_img), "end_image": str(end_img), "frames": 56, "prompt_spec": {}}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown key"):
        rvg.main(
            [
                "--backend",
                "tela_minimax_h3",
                "--mode",
                "flf2v",
                "--segments-json",
                str(bad_segs),
                "--out-mp4",
                str(tmp_path / "bad_multi.mp4"),
                "--dry-run",
            ]
        )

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
                str(fl2va_json),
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


def test_pipeline_orchestrator_inline_file_validation_and_formatter_parity(tmp_path: Path) -> None:
    start_img = tmp_path / "start.png"
    start_img.write_bytes(b"png")

    # 1. Inline prompt_spec in PipelineRecipe validates & surfaces compiled_prompt in --dry-run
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
    assert "integrated_multimodal_description:" in vg_stage["compiled_prompt"]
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

    # 2. External file prompt_spec + explicit prompt_format executes cleanly via real run_video_gen --dry-run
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
    assert "0.00s-0.80s:" in vg_file_stage["compiled_prompt"]
    file_cmd = vg_file_stage["commands"][0]
    proc = subprocess.run([*file_cmd, "--dry-run"], capture_output=True, text=True, check=True)
    stage1_out = json.loads(proc.stdout)
    assert stage1_out["metadata"]["prompt_format"] == "plain_timeline"
    assert stage1_out["metadata"]["compiled_prompt"] == vg_file_stage["compiled_prompt"]

    # 3. Pipeline --dry-run fails closed on unknown format, 99s timeline, and <Picture 7>
    bad_fmt_rec = cs.PipelineRecipe.from_dict(
        {
            "name": "bad_fmt",
            "video_gen": {
                "backend": "tela_minimax_h3",
                "mode": "i2v",
                "start_image": str(start_img),
                "prompt_spec": _make_fl2va_spec().to_dict(),
                "prompt_format": "nonexistent_fmt",
                "frames": 73,
            },
        }
    )
    with pytest.raises(KeyError, match="Unknown prompt formatter"):
        rp.build_pipeline_plan(bad_fmt_rec, from_stage="video_gen", to_stage="video_gen", dry_run=True)

    bad_time_rec = cs.PipelineRecipe.from_dict(
        {
            "name": "bad_time",
            "video_gen": {
                "backend": "tela_minimax_h3",
                "mode": "i2v",
                "start_image": str(start_img),
                "prompt_spec": {
                    "subjects": [{"id": "actor", "description": "Performer"}],
                    "camera": "Locked tripod.",
                    "timeline": [{"start_s": 0.0, "end_s": 99.0, "action": "Way too long."}],
                },
                "frames": 73,
            },
        }
    )
    with pytest.raises(ValueError, match="exceeding target clip duration"):
        rp.build_pipeline_plan(bad_time_rec, from_stage="video_gen", to_stage="video_gen", dry_run=True)

    bad_pic_rec = cs.PipelineRecipe.from_dict(
        {
            "name": "bad_pic",
            "video_gen": {
                "backend": "tela_minimax_h3",
                "mode": "ref2va",
                "refs": [str(start_img)],
                "prompt_spec": {
                    "subjects": [
                        {"id": "actor", "description": "Uses <Picture 7>", "ref": "<Picture 1>", "retention": "fully_preserved"}
                    ],
                    "camera": "Locked tripod.",
                    "timeline": [{"start_s": 0.0, "end_s": 3.0, "action": "Out of bounds ref."}],
                },
            },
        }
    )
    with pytest.raises(ValueError, match="<Picture 7>"):
        rp.build_pipeline_plan(bad_pic_rec, from_stage="video_gen", to_stage="video_gen", dry_run=True)

    # 4. Exact formatter parity between pipeline summary and Stage 1 backend
    i2v_preset = REPO_ROOT / "configs/video_presets/tela_fl2va_i2v_int8.json"
    tela_parity_rec = cs.PipelineRecipe.from_dict(
        {
            "name": "tela_parity",
            "video_gen": {
                "backend": "tela_minimax_h3",
                "preset": str(i2v_preset),
                "start_image": str(start_img),
                "prompt_spec": _make_fl2va_spec().to_dict(),
                "extra_options": {"mode": "ref2va"},
            },
        }
    )
    tela_plan = rp.build_pipeline_plan(tela_parity_rec, from_stage="video_gen", to_stage="video_gen", dry_run=True)
    assert tela_plan.summary["stages"][0]["prompt_format"] == "minimax_h3_fl2va"

    # 5. Fail-closed mutual exclusivity & prompt_format without prompt_spec on PipelineVideoStageConfig
    with pytest.raises(ValueError, match="mutually exclusive"):
        cs.PipelineVideoStageConfig.from_dict({"prompt": "raw", "prompt_spec": _make_fl2va_spec().to_dict()})
    with pytest.raises(ValueError, match="mutually exclusive"):
        cs.PipelineVideoStageConfig.from_dict({"prompt_file": "p.txt", "prompt_spec": "spec.yaml"})
    with pytest.raises(ValueError, match="prompt_format"):
        cs.PipelineVideoStageConfig.from_dict({"prompt": "raw", "prompt_format": "minimax_h3_fl2va"})
