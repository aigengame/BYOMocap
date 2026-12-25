"""Unit tests for pluggable Video Production Domain backends, VideoPreset contracts, and run_video_gen CLI (#97, #98)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
if str(SCRIPTS_LOCAL) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_LOCAL))

import contract_schemas as cs  # noqa: E402
import run_video_gen as rvg  # noqa: E402
import video_backends as vb  # noqa: E402


def test_snap_h3_frame_count_cadence_and_fail_closed() -> None:
    assert cs.snap_h3_frame_count(5) == 5
    assert cs.snap_h3_frame_count(6) == 22
    assert cs.snap_h3_frame_count(22) == 22
    assert cs.snap_h3_frame_count(41) == 56
    assert cs.snap_h3_frame_count(57) == 73
    assert cs.snap_h3_frame_count(73) == 73
    assert cs.snap_h3_frame_count(74) == 90
    assert cs.snap_h3_frame_count(124) == 124

    for bad in (0, 1, 4, -5, True, False, 73.0, "73"):
        with pytest.raises(ValueError, match="frames"):
            cs.snap_h3_frame_count(bad)  # type: ignore[arg-type]


def test_bundled_tela_presets_roundtrip_and_fail_closed() -> None:
    presets_dir = REPO_ROOT / "configs" / "video_presets"
    preset_paths = sorted(presets_dir.glob("*.json"))
    assert [p.name for p in preset_paths] == [
        "tela_fl2va_flf2v_int8.json",
        "tela_fl2va_i2v_int8.json",
        "tela_ref2va_spectral_int8.json",
        "tela_viggle_swap_int8.json",
    ]
    for path in preset_paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        preset = cs.VideoPreset.from_json_file(path)
        assert preset.to_json_dict() == raw, f"Round-trip drift in {path.name}"
        assert preset.name == path.stem
        assert preset.audio == "none"
        assert preset.quant == ("dit=int8", "text=w4a8", "vae-video-dec=fp16")
        assert preset.vram_budget == "auto"
        assert preset.ram_budget == ""

    preset = cs.VideoPreset.from_json_file(presets_dir / "tela_fl2va_i2v_int8.json")
    assert preset.mode == "i2v"
    assert preset.frames == 73
    assert preset.width == 1280 and preset.height == 704

    viggle_preset = cs.VideoPreset.from_json_file(presets_dir / "tela_viggle_swap_int8.json")
    assert viggle_preset.mode == "viggle_swap"
    assert viggle_preset.frames is None
    assert viggle_preset.tela_preset == "viggle-remake"
    assert viggle_preset.spectral == "off"

    # Lossless round-trip for None geometry/frames and empty vram_budget
    passthrough_preset = cs.VideoPreset(name="passthrough", width=None, height=None, frames=None, vram_budget="")
    assert cs.VideoPreset.from_dict(passthrough_preset.to_json_dict()) == passthrough_preset

    # Frozen immutability
    with pytest.raises(AttributeError):
        preset.mode = "flf2v"  # type: ignore[misc]

    # Fail-closed validation cases (including invalid --audio auto)
    bad_payloads = [
        ("not_a_dict", "object"),
        ({"mode": "i2v"}, "name"),
        ({"name": "p", "mode": "bogus"}, "mode"),
        ({"name": "p", "unknown_key": 1}, "Unknown"),
        ({"name": "p", "steps": 8, "knots": "1.0,0.0"}, "mutually exclusive"),
        ({"name": "p", "frames": 4}, "frames"),
        ({"name": "p", "width": 1280, "height": 700}, "multiple of 32"),
        ({"name": "p", "width": 1280, "height": None}, "together"),
        ({"name": "p", "audio": "auto"}, "audio"),
        ({"name": "p", "audio": "invalid"}, "audio"),
        ({"name": "p", "quant": ["badpart=int8"]}, "quant"),
        ({"name": "p", "quant": ["no_equals"]}, "quant"),
        ({"name": "p", "sampler": "nonexistent"}, "sampler"),
    ]
    for payload, pat in bad_payloads:
        with pytest.raises(ValueError, match=pat):
            cs.VideoPreset.from_dict(payload)


def test_video_generation_config_deep_immutability_and_seed_bounds() -> None:
    cfg = cs.VideoGenerationConfig.from_dict(
        {
            "backend": "custom_vid",
            "backends": {
                "custom_vid": {"nested": {"flag": True}, "items": [1, 2]},
            },
        }
    )
    nested = cfg.plugin_backends["custom_vid"]["nested"]
    with pytest.raises(TypeError):
        nested["flag"] = False  # type: ignore[index]
    assert isinstance(cfg.plugin_backends["custom_vid"]["items"], tuple)
    assert cfg.options_for_backend("custom_vid") == {"nested": {"flag": True}, "items": [1, 2]}

    with pytest.raises(ValueError, match="Duplicate"):
        cs.VideoGenerationConfig(plugin_backends={"dup": {}, " dup ": {}})

    # tela seed accepts -1 (random) and >= 0, rejects < -1
    assert cs.TelaVideoOptions(seed=-1).seed == -1
    assert cs.TelaVideoOptions(seed=0).seed == 0
    with pytest.raises(ValueError, match="seed"):
        cs.TelaVideoOptions(seed=-2)
    with pytest.raises(ValueError, match="audio"):
        cs.TelaVideoOptions(audio="auto")


def test_video_schemas_import_cleanly_under_stdlib_only_python() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(SCRIPTS_LOCAL)!r}); "
        "import contract_schemas as cs; "
        "assert cs.snap_h3_frame_count(57) == 73; "
        "p = cs.VideoPreset(name='smoke'); "
        "assert p.audio == 'none'; "
        "assert cs.VideoGenerationConfig().actor_reference_dir == ''; "
        "print('VIDEO_STDLIB_OK')"
    )
    proc = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, check=True)
    assert "VIDEO_STDLIB_OK" in proc.stdout


def test_resolve_tela_binary_fallback_chain_and_tilde_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Explicit flag wins and expands leading ~
    monkeypatch.setenv("TELA_BIN", "/env/tela")
    with mock.patch.object(vb.os.path, "expanduser", side_effect=lambda p: p.replace("~", "/home/tester")):
        assert vb.resolve_tela_binary("~/.local/bin/tela") == "/home/tester/.local/bin/tela"
        assert vb.resolve_tela_binary("/explicit/tela") == "/explicit/tela"

        # 2. TELA_BIN env fallback expands leading ~
        monkeypatch.setenv("TELA_BIN", "~/bin/tela")
        assert vb.resolve_tela_binary("") == "/home/tester/bin/tela"

    # 3. PATH lookup via shutil.which
    monkeypatch.delenv("TELA_BIN", raising=False)
    with mock.patch.object(vb.shutil, "which", return_value="/usr/local/bin/tela"):
        assert vb.resolve_tela_binary("") == "/usr/local/bin/tela"

    # 4. Windows %LOCALAPPDATA%\tela\bin\tela.exe probe (patch sys.platform so pathlib.Path stays native on Linux)
    fake_local = tmp_path / "LocalAppData"
    fake_exe = fake_local / "tela" / "bin" / "tela.exe"
    fake_exe.parent.mkdir(parents=True)
    fake_exe.write_bytes(b"exe")
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local))
    with mock.patch.object(vb.shutil, "which", return_value=None), mock.patch.object(vb.sys, "platform", "win32"):
        assert vb.resolve_tela_binary("") == str(fake_exe)

    # 5. Bare "tela" fallback when nothing found
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    with mock.patch.object(vb.shutil, "which", return_value=None):
        assert vb.resolve_tela_binary("") == "tela"


def test_run_video_gen_list_backends_and_plugin_registration(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = rvg.main(["--list-backends"])
    assert rc == 0
    caps = json.loads(capsys.readouterr().out)
    names = [c["name"] for c in caps]
    assert names == ["comfyui_minimax_h3", "tela_minimax_h3"]
    by_name = {c["name"]: c for c in caps}
    assert by_name["comfyui_minimax_h3"]["supported_modes"] == ["i2v", "flf2v"]
    assert by_name["comfyui_minimax_h3"]["supports_multi_segment"] is False
    assert by_name["tela_minimax_h3"]["min_vram_gb"] == 8

    # Third-party --plugin registration
    plugin_file = tmp_path / "custom_video_plugin.py"
    plugin_file.write_text(
        "from pathlib import Path\n"
        "from video_backends import VideoBackendCapabilities, VideoGenRequest, VideoGenResult\n"
        "\n"
        "class DummyVideoBackend:\n"
        "    capabilities = VideoBackendCapabilities(\n"
        "        name='dummy_cloud_vid',\n"
        "        display_name='Dummy Cloud Video',\n"
        "        supported_modes=('i2v',),\n"
        "        supports_multi_segment=False,\n"
        "        min_vram_gb=1,\n"
        "        summary='Test plugin backend',\n"
        "        runtime_notes='None',\n"
        "    )\n"
        "    def build_commands(self, request: VideoGenRequest) -> list[list[str]]:\n"
        "        return [['dummy-cli', '--out', str(request.out_mp4)]]\n"
        "    def generate(self, request: VideoGenRequest, *, dry_run: bool = False) -> VideoGenResult:\n"
        "        return VideoGenResult(\n"
        "            backend='dummy_cloud_vid',\n"
        "            mode=request.mode or 'i2v',\n"
        "            out_mp4=request.out_mp4.resolve(),\n"
        "            commands=self.build_commands(request),\n"
        "        )\n"
        "\n"
        "def register(registry):\n"
        "    registry.register_backend(DummyVideoBackend())\n",
        encoding="utf-8",
    )

    rc = rvg.main(["--plugin", str(plugin_file), "--list-backends"])
    assert rc == 0
    caps_plug = json.loads(capsys.readouterr().out)
    assert "dummy_cloud_vid" in [c["name"] for c in caps_plug]

    result_json = tmp_path / "plug_result.json"
    out_mp4 = tmp_path / "plug_out.mp4"
    rc = rvg.main(
        [
            "--plugin",
            str(plugin_file),
            "--backend",
            "dummy_cloud_vid",
            "--prompt",
            "test",
            "--out-mp4",
            str(out_mp4),
            "--dry-run",
            "--result-json",
            str(result_json),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    payload = json.loads(result_json.read_text(encoding="utf-8"))
    assert payload["backend"] == "dummy_cloud_vid"
    assert payload["commands"] == [["dummy-cli", "--out", str(out_mp4)]]


def test_tela_i2v_dry_run_result_json_and_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    start_img = tmp_path / "start.png"
    start_img.write_bytes(b"png")
    out_mp4 = tmp_path / "out_clip.mp4"
    result_json = tmp_path / "video_result.json"
    work_dir = tmp_path / "work"

    # 1. Explicit --tela-bin / --tela-models + generic preset defaults (vram_budget=auto omitted)
    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--start-image",
            str(start_img),
            "--prompt",
            "0.5x slow motion studio capture",
            "--frames",
            "57",
            "--tela-bin",
            "/custom/bin/tela",
            "--tela-models",
            str(tmp_path / "tela_models"),
            "--work-dir",
            str(work_dir),
            "--out-mp4",
            str(out_mp4),
            "--dry-run",
            "--result-json",
            str(result_json),
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(result_json.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload

    assert file_payload["backend"] == "tela_minimax_h3"
    assert file_payload["mode"] == "i2v"
    assert file_payload["resolved_frames"] == 73
    assert file_payload["env_overrides"]["TELA_OVERWRITE"] == "1"
    assert file_payload["env_overrides"]["NO_COLOR"] == "1"
    assert file_payload["env_overrides"]["TELA_MODELS"] == str(tmp_path / "tela_models")
    assert len(file_payload["commands"]) == 1

    cmd = file_payload["commands"][0]
    assert cmd[0] == "/custom/bin/tela"
    assert cmd[1] == "render"
    assert "--models" in cmd and cmd[cmd.index("--models") + 1] == str(tmp_path / "tela_models")
    assert "--checkpoint" in cmd and "minimax_h3_fl2va_pruned_int8_convrot.safetensors" in cmd
    quant_vals = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--quant"]
    assert quant_vals == ["dit=int8", "text=w4a8", "vae-video-dec=fp16"]
    assert "--audio" in cmd and cmd[cmd.index("--audio") + 1] == "none"
    assert "--preview" in cmd and cmd[cmd.index("--preview") + 1] == "off"
    assert "--vram-budget" not in cmd and "--ram-budget" not in cmd
    assert "--size" in cmd and cmd[cmd.index("--size") + 1] == "1280x704"
    assert "--frames" in cmd and cmd[cmd.index("--frames") + 1] == "73"
    assert "--first-frame" in cmd and cmd[cmd.index("--first-frame") + 1] == str(start_img.resolve())
    assert "--knots" in cmd and "--steps" not in cmd
    assert "--prompt" in cmd and cmd[cmd.index("--prompt") + 1] == f"@{file_payload['prompt_file']}"
    assert Path(file_payload["prompt_file"]).parent == work_dir.resolve()

    # 2. Inherited TELA_MODELS env omits --models (preserving tela fallback roots) and supports budget/steps/audio overrides
    monkeypatch.setenv("TELA_MODELS", str(tmp_path / "env_models"))
    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--start-image",
            str(start_img),
            "--prompt",
            "override test",
            "--steps",
            "12",
            "--audio",
            "generate",
            "--vram-budget",
            "6.5gb",
            "--ram-budget",
            "32gb",
            "--out-mp4",
            str(out_mp4),
            "--dry-run",
        ]
    )
    assert rc == 0
    ov_payload = json.loads(capsys.readouterr().out)
    ov_cmd = ov_payload["commands"][0]
    assert "--models" not in ov_cmd
    assert "TELA_MODELS" not in ov_payload["env_overrides"]
    assert "--steps" in ov_cmd and ov_cmd[ov_cmd.index("--steps") + 1] == "12"
    assert "--knots" not in ov_cmd
    assert ov_cmd[ov_cmd.index("--audio") + 1] == "generate"
    assert ov_cmd[ov_cmd.index("--vram-budget") + 1] == "6.5gb"
    assert ov_cmd[ov_cmd.index("--ram-budget") + 1] == "32gb"


def test_tela_i2v_writes_and_cleans_up_utf8_prompt_file_at_subprocess_boundary(tmp_path: Path) -> None:
    start_img = tmp_path / "start.png"
    start_img.write_bytes(b"png")
    out_mp4 = tmp_path / "clip.mp4"
    multilingual_prompt = "0.5x slow motion — 慢动作测试\nLine 2: crisp hands & studio grid"

    observed: dict[str, object] = {}

    def _fake_run(
        cmd: list[str], *, check: bool = False, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        prompt_arg = cmd[cmd.index("--prompt") + 1]
        assert prompt_arg.startswith("@")
        pfile = Path(prompt_arg[1:])
        observed["prompt_exists_during_run"] = pfile.is_file()
        observed["prompt_text_during_run"] = pfile.read_text(encoding="utf-8")
        observed["env"] = env or {}
        return subprocess.CompletedProcess(cmd, 0)

    backend = vb.TelaMiniMaxH3Backend()
    req = vb.VideoGenRequest(
        out_mp4=out_mp4,
        prompt=multilingual_prompt,
        start_image=start_img,
        tela_bin="/fake/tela",
        tela_models_dir=str(tmp_path / "models"),
        work_dir=str(tmp_path / "work"),
    )
    with mock.patch.object(vb.subprocess, "run", side_effect=_fake_run):
        res = backend.generate(req, dry_run=False)

    assert observed["prompt_exists_during_run"] is True
    assert observed["prompt_text_during_run"] == multilingual_prompt
    # Temporary prompt file is cleaned up after subprocess exit
    assert res.prompt_file is not None and not res.prompt_file.exists()
    env_passed = observed["env"]
    assert isinstance(env_passed, dict)
    assert env_passed["TELA_OVERWRITE"] == "1"
    assert env_passed["NO_COLOR"] == "1"
    assert env_passed["TELA_MODELS"] == str(tmp_path / "models")


def test_mode_precedence_and_fail_closed_guards(tmp_path: Path) -> None:
    start_img = tmp_path / "start.png"
    end_img = tmp_path / "end.png"
    start_img.write_bytes(b"png")
    end_img.write_bytes(b"png")
    backend = vb.TelaMiniMaxH3Backend()

    # Config/preset mode is not shadowed when CLI --mode is omitted (flf2v preset resolves to flf2v and requires --end-image)
    flf2v_preset = tmp_path / "flf2v_preset.json"
    flf2v_preset.write_text(json.dumps({"name": "p_flf2v", "mode": "flf2v", "frames": 73}), encoding="utf-8")
    with pytest.raises(ValueError, match="requires both --start-image and --end-image"):
        rvg.main(
            [
                "--backend",
                "tela_minimax_h3",
                "--preset",
                str(flf2v_preset),
                "--start-image",
                str(start_img),
                "--prompt",
                "hi",
                "--out-mp4",
                str(tmp_path / "o.mp4"),
                "--dry-run",
            ]
        )

    # Explicit mode conflicting with preset.mode fails closed
    with pytest.raises(ValueError, match="conflicts with VideoPreset"):
        backend.build_commands(
            vb.VideoGenRequest(
                out_mp4=tmp_path / "o.mp4",
                prompt="hi",
                mode="i2v",
                preset_path=str(flf2v_preset),
                start_image=start_img,
            )
        )

    # frames < 5, seed < -1, missing start_image, empty prompt, and invalid i2v inputs fail closed
    with pytest.raises(ValueError, match="frames"):
        backend.build_commands(
            vb.VideoGenRequest(out_mp4=tmp_path / "o.mp4", prompt="hi", start_image=start_img, frames=4)
        )
    with pytest.raises(ValueError, match="seed"):
        backend.build_commands(
            vb.VideoGenRequest(out_mp4=tmp_path / "o.mp4", prompt="hi", start_image=start_img, seed=-2)
        )
    with pytest.raises(ValueError, match="start-image"):
        backend.build_commands(vb.VideoGenRequest(out_mp4=tmp_path / "o.mp4", prompt="hi"))
    with pytest.raises(ValueError, match="prompt"):
        backend.build_commands(vb.VideoGenRequest(out_mp4=tmp_path / "o.mp4", prompt="   ", start_image=start_img))
    with pytest.raises(ValueError, match="end-image"):
        backend.build_commands(
            vb.VideoGenRequest(out_mp4=tmp_path / "o.mp4", prompt="hi", start_image=start_img, end_image=end_img)
        )
    with pytest.raises(ValueError, match="--ref or --pins"):
        backend.build_commands(
            vb.VideoGenRequest(out_mp4=tmp_path / "o.mp4", prompt="hi", start_image=start_img, refs=("a.png",))
        )

    # CLI rejects invalid --audio auto via argparse choices
    with pytest.raises(SystemExit) as exc_info:
        rvg.main(["--audio", "auto", "--out-mp4", str(tmp_path / "o.mp4")])
    assert exc_info.value.code != 0
    assert "auto" not in cs.VALID_TELA_AUDIO_MODES
    assert os.fspath(start_img)


def test_comfyui_minimax_h3_backend_compat_and_boundaries(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    start_img = tmp_path / "start.png"
    end_img = tmp_path / "end.png"
    start_img.write_bytes(b"png")
    end_img.write_bytes(b"png")
    out_mp4 = tmp_path / "comfy_out.mp4"
    raw_prompt = "Raw prompt text with 4n+1 frame length preserved untouched"

    # 1. Preserves raw prompt & 4n+1 --length=49 untouched + exact 1800s timeout parity
    rc = rvg.main(
        [
            "--backend",
            "comfyui_minimax_h3",
            "--config",
            str(REPO_ROOT / "configs" / "pipeline.example.yaml"),
            "--mode",
            "flf2v",
            "--start-image",
            str(start_img),
            "--end-image",
            str(end_img),
            "--prompt",
            raw_prompt,
            "--frames",
            "49",
            "--out-mp4",
            str(out_mp4),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "comfyui_minimax_h3"
    assert payload["resolved_frames"] == 49
    cmd = payload["commands"][0]
    assert cmd[1].endswith("run_minimax_h3_video.py")
    assert cmd[cmd.index("--prompt") + 1] == raw_prompt
    assert cmd[cmd.index("--length") + 1] == "49"
    assert cmd[cmd.index("--end-image") + 1] == str(end_img.resolve())
    assert cmd[cmd.index("--steps") + 1] == "20"
    assert cmd[cmd.index("--port") + 1] == "8188"
    assert cmd[cmd.index("--timeout") + 1] == "1800"

    # 2. Fail-closed capability boundaries (including end_image in i2v mode)
    backend = vb.ComfyUIMiniMaxH3Backend()
    assert backend.capabilities.supported_modes == ("i2v", "flf2v")
    with pytest.raises(ValueError, match="--end-image"):
        backend.build_commands(
            vb.VideoGenRequest(
                out_mp4=out_mp4, prompt="p", mode="i2v", start_image=start_img, end_image=end_img
            )
        )
    for unsupported in ("ref2va", "viggle_swap"):
        with pytest.raises(ValueError, match="does not support mode"):
            backend.build_commands(
                vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode=unsupported, start_image=start_img)
            )
    with pytest.raises(ValueError, match="multi-segment"):
        backend.build_commands(
            vb.VideoGenRequest(
                out_mp4=out_mp4,
                prompt="p",
                mode="flf2v",
                start_image=start_img,
                end_image=end_img,
                segments=({"start_image": str(start_img), "end_image": str(end_img)},),
            )
        )
    with pytest.raises(ValueError, match="end-image"):
        backend.build_commands(
            vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode="flf2v", start_image=start_img)
        )


def test_tela_multi_stage_flf2v_splice_dry_run_and_subprocess_boundary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    key_a = tmp_path / "key_a.png"
    key_b = tmp_path / "key_b.png"
    key_c = tmp_path / "key_c.png"
    for p in (key_a, key_b, key_c):
        p.write_bytes(b"png")

    segments_json = tmp_path / "segments.json"
    segments_json.write_text(
        json.dumps(
            {
                "segments": [
                    {"start_image": str(key_a), "end_image": str(key_b), "prompt": "Stage 1 launch", "frames": 73},
                    {"start_image": str(key_b), "end_image": str(key_c), "prompt": "Stage 2 impact", "frames": 41},
                ]
            }
        ),
        encoding="utf-8",
    )
    out_mp4 = tmp_path / "airborne_spliced.mp4"
    result_json = tmp_path / "flf2v_result.json"
    work_dir = tmp_path / "work"

    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--mode",
            "flf2v",
            "--segments-json",
            str(segments_json),
            "--tela-bin",
            "/fake/tela",
            "--work-dir",
            str(work_dir),
            "--out-mp4",
            str(out_mp4),
            "--dry-run",
            "--result-json",
            str(result_json),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    payload = json.loads(result_json.read_text(encoding="utf-8"))
    assert payload["backend"] == "tela_minimax_h3"
    assert payload["mode"] == "flf2v"
    assert payload["out_mp4"] == str(out_mp4.resolve())
    # 73 + snap(41 -> 56) - 1 dropped seam frame = 128
    assert payload["resolved_frames"] == 128
    assert len(payload["commands"]) == 3

    seg1_cmd, seg2_cmd, splice_cmd = payload["commands"]
    assert seg1_cmd[:2] == ["/fake/tela", "render"]
    assert seg1_cmd[seg1_cmd.index("--first-frame") + 1] == str(key_a.resolve())
    assert seg1_cmd[seg1_cmd.index("--last-frame") + 1] == str(key_b.resolve())
    assert seg1_cmd[seg1_cmd.index("--frames") + 1] == "73"
    assert seg2_cmd[seg2_cmd.index("--first-frame") + 1] == str(key_b.resolve())
    assert seg2_cmd[seg2_cmd.index("--last-frame") + 1] == str(key_c.resolve())
    assert seg2_cmd[seg2_cmd.index("--frames") + 1] == "56"

    assert splice_cmd[1].endswith("splice_video_segments.py")
    assert splice_cmd[splice_cmd.index("--drop-seam-frames") + 1] == "1"
    assert splice_cmd[splice_cmd.index("--out") + 1] == str(out_mp4.resolve())

    # Subprocess execution writes & cleans up both segment prompt files and runs splice last
    seen_prompts: list[str] = []

    def _fake_run(
        cmd: list[str], *, check: bool = False, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        if "--prompt" in cmd:
            pf = Path(cmd[cmd.index("--prompt") + 1][1:])
            assert pf.is_file()
            seen_prompts.append(pf.read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 0)

    backend = vb.TelaMiniMaxH3Backend()
    req = vb.VideoGenRequest(
        out_mp4=out_mp4,
        prompt="",
        mode="flf2v",
        segments=rvg.load_segments_json(str(segments_json)),
        tela_bin="/fake/tela",
        work_dir=str(work_dir),
    )
    with mock.patch.object(vb.subprocess, "run", side_effect=_fake_run):
        backend.generate(req, dry_run=False)
    assert seen_prompts == ["Stage 1 launch", "Stage 2 impact"]
    assert list(work_dir.glob(".*_tela_prompt.txt")) == []


def test_tela_ref2va_and_viggle_swap_dry_run_and_windows_ref_splitting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # split_ref_spec preserves Windows drive letters and POSIX colon-bearing dirs while splitting :modifiers
    assert vb.split_ref_spec(r"D:\clips\guide.mp4:0.23mp") == (r"D:\clips\guide.mp4", ":0.23mp")
    assert vb.split_ref_spec("/tmp/run_12:30/face.png:0.92mp") == ("/tmp/run_12:30/face.png", ":0.92mp")
    assert vb.split_ref_spec("/tmp/run_12:30/face.png") == ("/tmp/run_12:30/face.png", "")
    assert vb.split_ref_spec("plain.png") == ("plain.png", "")
    for bad_ref in ("face.png:", "face.png::0.92mp", "   "):
        with pytest.raises(ValueError, match="Malformed reference spec|empty"):
            vb.split_ref_spec(bad_ref)

    face_img = tmp_path / "face.png"
    kf0_img = tmp_path / "kf0.png"
    guide_vid = tmp_path / "guide.mp4"
    for p in (face_img, kf0_img, guide_vid):
        p.write_bytes(b"data")

    # 1. Ref2VA single-pass with spectral speed + guide_max_mp=0.23 + --audio none
    ref2va_json = tmp_path / "ref2va_res.json"
    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--mode",
            "ref2va",
            "--ref",
            f"{face_img}:0.92mp",
            "--ref",
            str(guide_vid),
            "--prompt",
            "Transfer motion from <Video 1> onto <Picture 1>",
            "--tela-bin",
            "/fake/tela",
            "--out-mp4",
            str(tmp_path / "ref2va.mp4"),
            "--dry-run",
            "--result-json",
            str(ref2va_json),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    r_payload = json.loads(ref2va_json.read_text(encoding="utf-8"))
    r_cmd = r_payload["commands"][0]
    assert r_payload["mode"] == "ref2va"
    assert r_cmd[r_cmd.index("--checkpoint") + 1] == "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    assert r_cmd[r_cmd.index("--spark") + 1] == "on"
    assert r_cmd[r_cmd.index("--spectral") + 1] == "speed"
    assert r_cmd[r_cmd.index("--guide-megapixels") + 1] == "0.23"
    assert r_cmd[r_cmd.index("--audio") + 1] == "none"
    refs_emitted = [r_cmd[i + 1] for i, tok in enumerate(r_cmd) if tok == "--ref"]
    assert refs_emitted == [f"{face_img.resolve()}:0.92mp", str(guide_vid.resolve())]

    # 2. Viggle Swap with frames=None passthrough (omits --frames) and --pins none,0
    viggle_json = tmp_path / "viggle_res.json"
    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--mode",
            "viggle_swap",
            "--ref",
            str(guide_vid),
            "--ref",
            str(face_img),
            "--ref",
            str(kf0_img),
            "--pins",
            "none,0",
            "--prompt",
            "Replace performer in <Video 1> with <Picture 1>",
            "--tela-bin",
            "/fake/tela",
            "--out-mp4",
            str(tmp_path / "viggle.mp4"),
            "--dry-run",
            "--result-json",
            str(viggle_json),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    v_payload = json.loads(viggle_json.read_text(encoding="utf-8"))
    v_cmd = v_payload["commands"][0]
    assert v_payload["mode"] == "viggle_swap"
    assert v_payload["resolved_frames"] is None
    assert "--frames" not in v_cmd
    assert v_cmd[v_cmd.index("--preset") + 1] == "viggle-remake"
    assert v_cmd[v_cmd.index("--checkpoint") + 1] == "viggle_remake_swap_pruned_int8_convrot.safetensors"
    # Generic viggle_swap preset preserves tela's native viggle-remake 1:1 guide sizing (omits --guide-megapixels)
    assert "--guide-megapixels" not in v_cmd
    assert v_cmd[v_cmd.index("--keyframe-until") + 1] == "0.9"
    assert v_cmd[v_cmd.index("--pins") + 1] == "none,0"
    assert "--spectral" not in v_cmd


def test_tela_upfront_fail_closed_compatibility_matrix(tmp_path: Path) -> None:
    face_img = tmp_path / "face.png"
    kf_img = tmp_path / "kf.png"
    guide_vid = tmp_path / "guide.mp4"
    for p in (face_img, kf_img, guide_vid):
        p.write_bytes(b"data")

    backend = vb.TelaMiniMaxH3Backend()
    out_mp4 = tmp_path / "bad.mp4"

    # 1. --spectral rejected with viggle_swap / --remake (even when --keyframe-until 0.0)
    with pytest.raises(ValueError, match="--spectral cannot be combined with --remake"):
        backend.build_commands(
            vb.VideoGenRequest(
                out_mp4=out_mp4,
                prompt="p",
                mode="viggle_swap",
                refs=(str(guide_vid), str(face_img)),
                spectral="speed",
                keyframe_until=0.0,
            )
        )

    # 2. --spectral rejected with --keyframe-until > 0
    with pytest.raises(ValueError, match="--keyframe-until"):
        backend.build_commands(
            vb.VideoGenRequest(
                out_mp4=out_mp4,
                prompt="p",
                mode="ref2va",
                refs=(str(face_img), str(guide_vid)),
                spectral="speed",
                keyframe_until=0.5,
            )
        )

    # 3. --spectral rejected with --window-frames > 0, --extend, --guidance, --slg, and unsupported samplers
    spectral_bad_presets = [
        ({"name": "p1", "mode": "ref2va", "spectral": "speed", "window_frames": 56}, "--window-frames"),
        ({"name": "p2", "mode": "ref2va", "spectral": "speed", "extra_args": ["--extend", "intro.mp4:39"]}, "--extend"),
        ({"name": "p3", "mode": "ref2va", "spectral": "speed", "extra_args": ["--guidance", "zero-star"]}, "--guidance"),
        ({"name": "p4", "mode": "ref2va", "spectral": "speed", "extra_args": ["--slg", "7..9"]}, "--slg"),
        ({"name": "p5", "mode": "ref2va", "spectral": "speed", "sampler": "res_2s"}, "supported sampler"),
        ({"name": "p6", "mode": "ref2va", "spectral": "speed", "sampler": "euler_ancestral"}, "supported sampler"),
        ({"name": "p7", "mode": "ref2va", "spectral": "speed", "sampler": "dpmpp_2m_sde"}, "supported sampler"),
    ]
    for raw_p, pat in spectral_bad_presets:
        pfile = tmp_path / f"{raw_p['name']}.json"
        pfile.write_text(json.dumps(raw_p), encoding="utf-8")
        with pytest.raises(ValueError, match=pat):
            backend.build_commands(
                vb.VideoGenRequest(
                    out_mp4=out_mp4,
                    prompt="p",
                    mode="ref2va",
                    preset_path=str(pfile),
                    refs=(str(face_img), str(guide_vid)),
                )
            )

    # 4. INT4 / NVFP4 DiT rejects :fold LoRA (requires :branch)
    int4_fold = tmp_path / "int4_fold.json"
    int4_fold.write_text(
        json.dumps(
            {
                "name": "int4_fold",
                "mode": "i2v",
                "checkpoint": "minimax-h3-fl2va-int4.safetensors",
                "quant": ["dit=w4a8", "text=w4a8", "vae-video-dec=fp16"],
                "loras": ["turbo.safetensors:1.0:fold"],
                "frames": 73,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=":branch"):
        backend.build_commands(
            vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode="i2v", preset_path=str(int4_fold), start_image=face_img)
        )
    # Same INT4 preset with :branch succeeds
    int4_branch = tmp_path / "int4_branch.json"
    int4_branch.write_text(
        json.dumps(
            {
                "name": "int4_branch",
                "mode": "i2v",
                "checkpoint": "minimax-h3-fl2va-int4.safetensors",
                "quant": ["dit=w4a8", "text=w4a8", "vae-video-dec=fp16"],
                "loras": ["turbo.safetensors:1.0:branch"],
                "frames": 73,
            }
        ),
        encoding="utf-8",
    )
    assert backend.build_commands(
        vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode="i2v", preset_path=str(int4_branch), start_image=face_img)
    )

    # 5. --pins validation (count mismatch, negative, duplicate, all-none, --first-frame & --last-frame & upper bound)
    pin_bad_cases = [
        ("0", (str(guide_vid), str(face_img), str(kf_img)), None, None, None, "one entry per raw --ref image"),
        ("none,none", (str(guide_vid), str(face_img), str(kf_img)), None, None, None, "every reference image unpinned"),
        ("-1,0", (str(guide_vid), str(face_img), str(kf_img)), None, None, None, ">= 0"),
        ("12,12", (str(guide_vid), str(face_img), str(kf_img)), None, None, None, "Duplicate"),
        ("0,12", (str(guide_vid), str(face_img), str(kf_img)), face_img, None, None, "collides with --first-frame"),
        ("none,73", (str(guide_vid), str(face_img), str(kf_img)), None, None, 73, "snapped frame count"),
        ("none,72", (str(guide_vid), str(face_img), str(kf_img)), None, kf_img, 73, "collides with --last-frame"),
    ]
    for pins_val, refs_val, s_img, e_img, fr_val, pat in pin_bad_cases:
        with pytest.raises(ValueError, match=pat):
            backend.build_commands(
                vb.VideoGenRequest(
                    out_mp4=out_mp4,
                    prompt="p",
                    mode="viggle_swap",
                    refs=refs_val,
                    pins=pins_val,
                    start_image=s_img,
                    end_image=e_img,
                    frames=fr_val,
                )
            )

    # 6. Missing mode-required inputs fail closed
    with pytest.raises(ValueError, match="exactly 1 guide video"):
        backend.build_commands(
            vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode="viggle_swap", refs=(str(face_img),))
        )
    with pytest.raises(ValueError, match="at least 1 reference image"):
        backend.build_commands(
            vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode="viggle_swap", refs=(str(guide_vid),))
        )
    with pytest.raises(ValueError, match="at least one --ref"):
        backend.build_commands(vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode="ref2va"))


def test_tela_review_hardening_guards_and_edge_cases(tmp_path: Path) -> None:
    key_a = tmp_path / "key_a.png"
    key_b = tmp_path / "key_b.png"
    key_c = tmp_path / "key_c.png"
    guide_vid = tmp_path / "guide.mp4"
    for p in (key_a, key_b, key_c, guide_vid):
        p.write_bytes(b"data")

    backend = vb.TelaMiniMaxH3Backend()
    out_mp4 = tmp_path / "out.mp4"

    # 1. Single-segment flf2v happy path (--start-image + --end-image)
    single_cmds = backend.build_commands(
        vb.VideoGenRequest(
            out_mp4=out_mp4,
            prompt="Single-stage flf2v",
            mode="flf2v",
            start_image=key_a,
            end_image=key_b,
            frames=41,
            tela_bin="/fake/tela",
        )
    )
    assert len(single_cmds) == 1
    assert single_cmds[0][single_cmds[0].index("--first-frame") + 1] == str(key_a.resolve())
    assert single_cmds[0][single_cmds[0].index("--last-frame") + 1] == str(key_b.resolve())
    assert single_cmds[0][single_cmds[0].index("--frames") + 1] == "56"

    # 2. Multi-segment with len(segments) == 1 renders directly to out_mp4 (no splice), falls back to request.prompt
    one_seg_res = backend.generate(
        vb.VideoGenRequest(
            out_mp4=out_mp4,
            prompt="Fallback top-level prompt",
            mode="flf2v",
            segments=({"start_image": f" {key_a} ", "end_image": f" {key_b} ", "frames": 41},),
            seed=100,
            tela_bin="/fake/tela",
        ),
        dry_run=True,
    )
    assert len(one_seg_res.commands) == 1
    assert one_seg_res.commands[0][one_seg_res.commands[0].index("-o") + 1] == str(out_mp4.resolve())
    assert one_seg_res.commands[0][one_seg_res.commands[0].index("--seed") + 1] == "100"
    assert one_seg_res.resolved_frames == 56

    # 3. Multi-segment seed progression (positive auto-increments, explicit seed overrides, 0 / -1 preserved)
    prog_cmds = backend.build_commands(
        vb.VideoGenRequest(
            out_mp4=out_mp4,
            prompt="Top prompt",
            mode="flf2v",
            segments=(
                {"start_image": str(key_a), "end_image": str(key_b), "frames": 22},
                {"start_image": str(key_b), "end_image": str(key_c), "frames": 22, "seed": 777},
                {"start_image": str(key_a), "end_image": str(key_c), "frames": 22},
            ),
            seed=42,
            tela_bin="/fake/tela",
        )
    )
    assert [c[c.index("--seed") + 1] for c in prog_cmds[:3]] == ["42", "777", "44"]
    rand_cmds = backend.build_commands(
        vb.VideoGenRequest(
            out_mp4=out_mp4,
            prompt="Top prompt",
            mode="flf2v",
            segments=(
                {"start_image": str(key_a), "end_image": str(key_b), "frames": 22},
                {"start_image": str(key_b), "end_image": str(key_c), "frames": 22},
            ),
            seed=-1,
            tela_bin="/fake/tela",
        )
    )
    assert [c[c.index("--seed") + 1] for c in rand_cmds[:2]] == ["-1", "-1"]

    # 4. Multi-segment fail-closed guards: top-level start/end, unknown segment key, drop_seam >= seg_snapped
    with pytest.raises(ValueError, match="top-level --start-image or --end-image"):
        backend.build_commands(
            vb.VideoGenRequest(
                out_mp4=out_mp4,
                prompt="p",
                mode="flf2v",
                start_image=key_a,
                segments=({"start_image": str(key_a), "end_image": str(key_b)},),
            )
        )
    with pytest.raises(ValueError, match="Unknown key"):
        backend.build_commands(
            vb.VideoGenRequest(
                out_mp4=out_mp4,
                prompt="p",
                mode="flf2v",
                segments=({"start_image": str(key_a), "end_image": str(key_b), "frame": 56},),
            )
        )
    with pytest.raises(ValueError, match="drop_seam_frames"):
        backend.build_commands(
            vb.VideoGenRequest(
                out_mp4=out_mp4,
                prompt="p",
                mode="flf2v",
                drop_seam_frames=5,
                segments=(
                    {"start_image": str(key_a), "end_image": str(key_b), "frames": 22},
                    {"start_image": str(key_b), "end_image": str(key_c), "frames": 5},
                ),
            )
        )

    # 5. Subprocess cleanup: intermediate segment MP4s removed when work_dir omitted (success AND failure), prompt files always cleaned
    no_work_out = tmp_path / "clean_dir" / "final.mp4"
    no_work_out.parent.mkdir(parents=True)

    def _fake_success_run(
        cmd: list[str], *, check: bool = False, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        if "-o" in cmd:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"seg")
        elif "--out" in cmd:
            Path(cmd[cmd.index("--out") + 1]).write_bytes(b"final")
        return subprocess.CompletedProcess(cmd, 0)

    with mock.patch.object(vb.subprocess, "run", side_effect=_fake_success_run):
        backend.generate(
            vb.VideoGenRequest(
                out_mp4=no_work_out,
                prompt="p",
                mode="flf2v",
                segments=(
                    {"start_image": str(key_a), "end_image": str(key_b), "frames": 22},
                    {"start_image": str(key_b), "end_image": str(key_c), "frames": 22},
                ),
                tela_bin="/fake/tela",
            ),
            dry_run=False,
        )
    assert sorted(p.name for p in no_work_out.parent.iterdir()) == ["final.mp4"]

    fail_dir = tmp_path / "fail_dir"
    fail_dir.mkdir()
    fail_out = fail_dir / "broken.mp4"
    call_count = 0

    def _fake_fail_second(
        cmd: list[str], *, check: bool = False, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"seg1")
            return subprocess.CompletedProcess(cmd, 0)
        raise subprocess.CalledProcessError(1, cmd)

    with mock.patch.object(vb.subprocess, "run", side_effect=_fake_fail_second):
        with pytest.raises(subprocess.CalledProcessError):
            backend.generate(
                vb.VideoGenRequest(
                    out_mp4=fail_out,
                    prompt="p",
                    mode="flf2v",
                    segments=(
                        {"start_image": str(key_a), "end_image": str(key_b), "frames": 22},
                        {"start_image": str(key_b), "end_image": str(key_c), "frames": 22},
                    ),
                    tela_bin="/fake/tela",
                ),
                dry_run=False,
            )
    assert list(fail_dir.iterdir()) == []

    # 6. INT4/NVFP4/W4A4 default-fold LoRA (omitted `:fold`), extra_args `--lora` / `--quant`, and `:ref` allow
    for idx, payload in enumerate(
        (
            {
                "name": "int4_default_fold_1",
                "mode": "i2v",
                "checkpoint": "minimax-h3-fl2va-int4.safetensors",
                "loras": ["turbo.safetensors"],
                "frames": 22,
            },
            {
                "name": "int4_default_fold_2",
                "mode": "i2v",
                "checkpoint": "minimax-h3-fl2va-nvfp4.safetensors",
                "loras": ["turbo.safetensors:1.0"],
                "frames": 22,
            },
            {
                "name": "w4a4_extra_lora",
                "mode": "i2v",
                "checkpoint": "minimax-h3-w4a4.safetensors",
                "extra_args": ["--lora", "fast.safetensors:0.8"],
                "frames": 22,
            },
            {
                "name": "extra_quant_int4",
                "mode": "i2v",
                "checkpoint": "minimax-h3.safetensors",
                "loras": ["fast.safetensors:1.0"],
                "extra_args": ["--quant", "dit=nvfp4"],
                "frames": 22,
            },
        )
    ):
        pf = tmp_path / f"lowbit_{idx}.json"
        pf.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match=":branch"):
            backend.build_commands(
                vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode="i2v", preset_path=str(pf), start_image=key_a)
            )
    ref_ok = tmp_path / "lowbit_ref_ok.json"
    ref_ok.write_text(
        json.dumps(
            {
                "name": "lowbit_ref_ok",
                "mode": "i2v",
                "checkpoint": "minimax-h3-nvfp4.safetensors",
                "loras": ["fast.safetensors:1.0:ref"],
                "frames": 22,
            }
        ),
        encoding="utf-8",
    )
    assert backend.build_commands(
        vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode="i2v", preset_path=str(ref_ok), start_image=key_a)
    )

    # 7. preset.steps + extra_args --knots fails closed
    steps_knots_pf = tmp_path / "steps_knots.json"
    steps_knots_pf.write_text(
        json.dumps({"name": "sk", "mode": "i2v", "steps": 8, "extra_args": ["--knots", "1.0,0.0"], "frames": 22}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        backend.build_commands(
            vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode="i2v", preset_path=str(steps_knots_pf), start_image=key_a)
        )

    # 8. --spectral matrix: new rejects (--denoise < 1, --diff-diffusion true, bare --guidance/--slg, underscore alias, extra_args overrides) & valid off/disable allows
    for idx, (extra_args, pat) in enumerate(
        (
            (["--denoise", "0.7"], "--denoise"),
            (["--diff-diffusion", "true"], "--diff-diffusion"),
            (["--guidance"], "--guidance"),
            (["--slg"], "--slg"),
            (["--window_frames", "56"], "--window-frames"),
            (["--sampler", "res_2s"], "supported sampler"),
            (["--keyframe_until", "0.5"], "--keyframe-until"),
        )
    ):
        pf = tmp_path / f"spec_bad_{idx}.json"
        pf.write_text(
            json.dumps({"name": f"sb{idx}", "mode": "ref2va", "spectral": "speed", "extra_args": extra_args}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=pat):
            backend.build_commands(
                vb.VideoGenRequest(
                    out_mp4=out_mp4, prompt="p", mode="ref2va", preset_path=str(pf), refs=(str(key_a), str(guide_vid))
                )
            )
    spec_ok_pf = tmp_path / "spec_ok_off_flags.json"
    spec_ok_pf.write_text(
        json.dumps(
            {
                "name": "spec_ok",
                "mode": "ref2va",
                "spectral": "speed",
                "extra_args": [
                    "--remake",
                    "off",
                    "--window-frames",
                    "0",
                    "--guidance",
                    "linear",
                    "--slg",
                    "off",
                    "--facefix",
                    "false",
                    "--denoise",
                    "1.0",
                ],
            }
        ),
        encoding="utf-8",
    )
    assert backend.build_commands(
        vb.VideoGenRequest(
            out_mp4=out_mp4, prompt="p", mode="ref2va", preset_path=str(spec_ok_pf), refs=(str(key_a), str(guide_vid))
        )
    )

    # 9. Unsupported tela ref extensions (.m4v, .tiff) fail closed; explicit --preset overrides YAML opts.mode; custom viggle_swap emits --remake on
    for bad_ext in ("clip.m4v", "photo.tiff"):
        with pytest.raises(ValueError, match="Unsupported reference file extension"):
            backend.build_commands(
                vb.VideoGenRequest(out_mp4=out_mp4, prompt="p", mode="ref2va", refs=(str(tmp_path / bad_ext),))
            )

    override_cmds = backend.build_commands(
        vb.VideoGenRequest(
            out_mp4=out_mp4,
            prompt="p",
            preset_path=str(REPO_ROOT / "configs" / "video_presets" / "tela_ref2va_spectral_int8.json"),
            refs=(str(key_a), str(guide_vid)),
            extra_options={"mode": "flf2v"},
            tela_bin="/fake/tela",
        )
    )
    assert "--spectral" in override_cmds[0]

    custom_viggle_pf = tmp_path / "custom_viggle.json"
    custom_viggle_pf.write_text(
        json.dumps({"name": "cv", "mode": "viggle_swap", "checkpoint": "viggle_custom.safetensors"}),
        encoding="utf-8",
    )
    cv_cmds = backend.build_commands(
        vb.VideoGenRequest(
            out_mp4=out_mp4,
            prompt="p",
            mode="viggle_swap",
            preset_path=str(custom_viggle_pf),
            refs=(str(guide_vid), str(key_a)),
            tela_bin="/fake/tela",
        )
    )
    assert "--remake" in cv_cmds[0] and cv_cmds[0][cv_cmds[0].index("--remake") + 1] == "on"

    # 10. Non-dry-run CLI preflight rejects missing --ref (with :modifier) and missing segment image
    with pytest.raises(FileNotFoundError, match="Reference file not found"):
        rvg.main(
            [
                "--backend",
                "tela_minimax_h3",
                "--mode",
                "ref2va",
                "--ref",
                f"{tmp_path / 'missing_face.png'}:0.92mp",
                "--prompt",
                "p",
                "--out-mp4",
                str(out_mp4),
            ]
        )
    bad_segs = tmp_path / "bad_segs.json"
    bad_segs.write_text(
        json.dumps([{"start_image": str(tmp_path / "missing_a.png"), "end_image": str(key_b)}]),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="segments\\[0\\]\\.start_image"):
        rvg.main(
            [
                "--backend",
                "tela_minimax_h3",
                "--mode",
                "flf2v",
                "--segments-json",
                str(bad_segs),
                "--prompt",
                "p",
                "--out-mp4",
                str(out_mp4),
            ]
        )

