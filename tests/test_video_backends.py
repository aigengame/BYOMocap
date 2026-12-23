"""Unit tests for pluggable Video Production Domain backends, VideoPreset contracts, and run_video_gen CLI (#97)."""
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


def test_bundled_tela_i2v_preset_roundtrip_and_fail_closed() -> None:
    preset_path = REPO_ROOT / "configs" / "video_presets" / "tela_fl2va_i2v_int8.json"
    raw = json.loads(preset_path.read_text(encoding="utf-8"))
    preset = cs.VideoPreset.from_json_file(preset_path)

    assert preset.to_json_dict() == raw
    assert preset.name == "tela_fl2va_i2v_int8"
    assert preset.mode == "i2v"
    assert preset.audio == "none"
    assert preset.quant == ("dit=int8", "text=w4a8", "vae-video-dec=fp16")
    assert preset.frames == 73
    assert preset.width == 1280 and preset.height == 704
    assert preset.vram_budget == "auto"
    assert preset.ram_budget == ""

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

    # Config/preset mode is not shadowed when CLI --mode is omitted
    flf2v_preset = tmp_path / "flf2v_preset.json"
    flf2v_preset.write_text(json.dumps({"name": "p_flf2v", "mode": "flf2v", "frames": 73}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not support mode='flf2v'"):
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

    # frames < 5, seed < -1, missing start_image, empty prompt, and Slice-2 fields all fail closed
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
    bad_slice2_preset = tmp_path / "windowed_preset.json"
    bad_slice2_preset.write_text(
        json.dumps({"name": "p_win", "mode": "i2v", "frames": 73, "window_frames": 56}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Slice-2 fields"):
        backend.build_commands(
            vb.VideoGenRequest(
                out_mp4=tmp_path / "o.mp4",
                prompt="hi",
                preset_path=str(bad_slice2_preset),
                start_image=start_img,
            )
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
