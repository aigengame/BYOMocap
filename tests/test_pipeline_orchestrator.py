"""Unit tests for the 4-stage Mode B CLI pipeline orchestrator (`run_pipeline.py`) and RuntimeConfig (#99)."""
from __future__ import annotations

import builtins
import json
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_LOCAL = REPO_ROOT / "scripts" / "local"
SCRIPTS_COLAB = REPO_ROOT / "scripts" / "colab"
for _d in (SCRIPTS_LOCAL, SCRIPTS_COLAB):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import contract_schemas as cs  # noqa: E402
import run_pipeline as rp  # noqa: E402


def _write_sample_recipe(tmp_path: Path, **overrides: object) -> Path:
    start_img = tmp_path / "start.png"
    start_img.write_bytes(b"png")
    rig_prof = tmp_path / "rig.json"
    rig_prof.write_text("{}", encoding="utf-8")
    act_cfg = tmp_path / "actions.json"
    act_cfg.write_text("[]", encoding="utf-8")
    pol_cfg = tmp_path / "policy.json"
    pol_cfg.write_text("{}", encoding="utf-8")
    cp_cfg = tmp_path / "contracts.json"
    cp_cfg.write_text("{}", encoding="utf-8")
    plug_py = tmp_path / "plugin.py"
    plug_py.write_text("", encoding="utf-8")

    recipe_dict: dict[str, object] = {
        "name": "smoke_4stage_cli",
        "tag": "smoke",
        "out_dir": str(tmp_path / "out"),
        "video_gen": {
            "backend": "tela_minimax_h3",
            "mode": "i2v",
            "start_image": str(start_img),
            "prompt": "0.5x slow-motion studio test",
            "frames": 73,
            "seed": 42,
        },
        "super_resolution": {
            "mode": "span",
            "model": "2xNomosUni_span_multijpg_ldl.safetensors",
            "target_resolution": "1920x1080",
            "crf": 15,
        },
        "extract": {
            "backend": "gem_soma",
            "camera_mode": "static",
            "commercial_only": True,
            "postprocess": True,
        },
        "retarget": {
            "rig_profile": str(rig_prof),
            "action_config": str(act_cfg),
            "blend_in": "AUTO_TEST_RIG",
            "action_filter": "clip_a",
            "policy": [str(pol_cfg)],
            "contract_pack": [str(cp_cfg)],
            "plugin": [str(plug_py)],
            "render_qa": True,
            "strict_quality_gate": False,
        },
        "runtime": {
            "tela_bin": "",
            "tela_models_dir": "",
            "gpu_python": "",
            "blender_bin": "",
            "model_cache_root": "",
            "work_dir": "",
        },
    }
    recipe_dict.update(overrides)
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe_dict, sort_keys=False), encoding="utf-8")
    return recipe_path


def test_pipeline_schemas_import_cleanly_under_stdlib_only_python() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(SCRIPTS_LOCAL)!r}); "
        "import contract_schemas as cs; "
        "assert 'runtime' in cs.PIPELINE_CONFIG_SECTIONS; "
        "sr = cs.SuperResolutionConfig(); assert sr.target_dimensions() == (1920, 1080); "
        "rt = cs.RuntimeConfig(); assert rt.tela_models_dir == ''; "
        "rec = cs.PipelineRecipe(name='std_smoke'); assert rec.retarget.strict_quality_gate is False; "
        "print('PIPELINE_STDLIB_OK')"
    )
    proc = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, check=True)
    assert "PIPELINE_STDLIB_OK" in proc.stdout


def test_four_stage_dry_run_summary_json_and_runtime_forwarding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe_path = _write_sample_recipe(tmp_path)
    summary_json = tmp_path / "summary.json"
    cache_root = tmp_path / "model_cache"
    work_dir = tmp_path / "persistent_work"
    tela_models = tmp_path / "tela_models"

    rc = rp.main(
        [
            "--recipe",
            str(recipe_path),
            "--tela-bin",
            "/custom/bin/tela",
            "--tela-models",
            str(tela_models),
            "--gpu-python",
            "/custom/venv-gpu/python",
            "--blender-bin",
            "/custom/blender/blender",
            "--model-cache-root",
            str(cache_root),
            "--work-dir",
            str(work_dir),
            "--dry-run",
            "--summary-json",
            str(summary_json),
        ]
    )
    assert rc == 0
    stdout_data = json.loads(capsys.readouterr().out)
    file_data = json.loads(summary_json.read_text(encoding="utf-8"))
    assert stdout_data == file_data

    assert file_data["active_stages"] == ["video_gen", "span_sr", "extract", "retarget"]
    assert file_data["runtime"]["tela_bin"] == "/custom/bin/tela"
    assert file_data["runtime"]["tela_models_dir"] == str(tela_models)
    assert file_data["runtime"]["gpu_python"] == "/custom/venv-gpu/python"
    assert file_data["runtime"]["blender_bin"] == "/custom/blender/blender"
    assert file_data["runtime"]["model_cache_root"] == str(cache_root.resolve())

    s1, s2, s3, s4 = file_data["stages"]

    # Stage 1: video_gen forwards --tela-bin / --tela-models
    vg_cmd = s1["commands"][0]
    assert vg_cmd[1].endswith("run_video_gen.py")
    assert vg_cmd[vg_cmd.index("--tela-bin") + 1] == "/custom/bin/tela"
    assert vg_cmd[vg_cmd.index("--tela-models") + 1] == str(tela_models)

    # Stage 2: span_sr parses WxH and resolves bare filename under <model_cache_root>/01_models/upscale_models/
    sr_cmd = s2["commands"][0]
    assert sr_cmd[0] == "/custom/venv-gpu/python"
    assert sr_cmd[1].endswith("run_span_sr_1080p.py")
    assert sr_cmd[sr_cmd.index("--video") + 1] == s1["output_video"]
    assert sr_cmd[sr_cmd.index("--target-width") + 1] == "1920"
    assert sr_cmd[sr_cmd.index("--target-height") + 1] == "1080"
    assert sr_cmd[sr_cmd.index("--crf") + 1] == "15"
    expected_span = str(cache_root.resolve() / "01_models" / "upscale_models" / "2xNomosUni_span_multijpg_ldl.safetensors")
    assert sr_cmd[sr_cmd.index("--model") + 1] == expected_span

    # Stage 3: extract forwards BYOMOCAP_DRIVE_ROOT, persistent work_dir, gpu_python, and filtered config
    ext_cmd = s3["commands"][0]
    assert ext_cmd[1].endswith("run_extract.py")
    assert ext_cmd[ext_cmd.index("--video") + 1] == s2["output_video"]
    assert ext_cmd[ext_cmd.index("--backend") + 1] == "gem_soma"
    assert "--commercial-only" in ext_cmd
    assert "--postprocess" in ext_cmd
    assert ext_cmd[ext_cmd.index("--python-exe") + 1] == "/custom/venv-gpu/python"
    assert ext_cmd[ext_cmd.index("--work-dir") + 1] == str(work_dir.resolve() / "extract")
    assert s3["env_overrides"]["BYOMOCAP_DRIVE_ROOT"] == str(cache_root.resolve())

    # Stage 4: AUTO_TEST_RIG emits generate_test_rig.py before retarget_coupled_ik.py with full wiring
    assert s4["auto_test_rig"] is True
    assert s4["strict_quality_gate"] is False
    assert len(s4["commands"]) == 2
    gen_rig_cmd, ret_cmd = s4["commands"]
    assert gen_rig_cmd[0] == "/custom/blender/blender"
    assert gen_rig_cmd[gen_rig_cmd.index("--python") + 1].endswith("generate_test_rig.py")
    assert ret_cmd[0] == "/custom/blender/blender"
    assert ret_cmd[ret_cmd.index("--python") + 1].endswith("retarget_coupled_ik.py")
    assert ret_cmd[ret_cmd.index("--npz-override") + 1] == s3["canonical_npz"]
    assert ret_cmd[ret_cmd.index("--action-filter") + 1] == "clip_a"
    assert "--policy" in ret_cmd and "--contract-pack" in ret_cmd and "--plugin" in ret_cmd
    assert "--render" in ret_cmd and ret_cmd[ret_cmd.index("--source-video") + 1] == s2["output_video"]
    assert "--anims-out" in ret_cmd
    assert "--strict-quality-gate" not in ret_cmd


def test_flowhmr_wilor_recipe_without_wilor_block_passes_filtered_config_parsing(tmp_path: Path) -> None:
    """M2 regression guard: PipelineRecipe metadata keys never break WiLoRHandsConfig.from_pipeline_dict()."""
    recipe_path = _write_sample_recipe(
        tmp_path,
        extract={"backend": "flowhmr_wilor", "camera_mode": "static"},
    )
    recipe = rp.load_pipeline_recipe(recipe_path)
    filtered = recipe.extract.to_extraction_config_dict()
    assert set(filtered.keys()) == {"extraction"}
    assert set(filtered.keys()).issubset(cs.PIPELINE_CONFIG_SECTIONS)
    assert cs.WiLoRHandsConfig.from_pipeline_dict(filtered) == cs.WiLoRHandsConfig()


def test_span_bypass_stage_slicing_and_fail_closed_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. SPAN mode="off" cleanly bypasses Stage 2 and wires Stage 1 MP4 directly into Stage 3
    recipe_off = _write_sample_recipe(
        tmp_path,
        super_resolution={
            "mode": "off",
            "model": "2xNomosUni_span_multijpg_ldl.safetensors",
            "target_resolution": "1920x1080",
            "crf": 15,
        },
    )
    rc = rp.main(["--recipe", str(recipe_off), "--from-stage", "video_gen", "--to-stage", "extract", "--dry-run"])
    assert rc == 0
    summary_off = json.loads(capsys.readouterr().out)
    assert summary_off["active_stages"] == ["video_gen", "span_sr", "extract"]
    s1, s2, s3 = summary_off["stages"]
    assert s2["status"] == "bypassed" and s2["commands"] == []
    assert s2["output_video"] == s1["output_video"]
    assert s3["input_video"] == s1["output_video"]

    # 2. Resuming at extract or retarget with existing artifacts works; omitting required input fails closed
    existing_mp4 = tmp_path / "existing_1080p.mp4"
    existing_mp4.write_bytes(b"mp4")
    existing_npz = tmp_path / "existing_v3.npz"
    existing_npz.write_bytes(b"npz")

    recipe_path = _write_sample_recipe(tmp_path)
    rc = rp.main(
        [
            "--recipe",
            str(recipe_path),
            "--from-stage",
            "extract",
            "--to-stage",
            "retarget",
            "--input-video",
            str(existing_mp4),
            "--dry-run",
        ]
    )
    assert rc == 0
    resumed_ext = json.loads(capsys.readouterr().out)
    assert resumed_ext["active_stages"] == ["extract", "retarget"]
    assert resumed_ext["stages"][0]["input_video"] == str(existing_mp4.resolve())

    rc = rp.main(
        [
            "--recipe",
            str(recipe_path),
            "--from-stage",
            "retarget",
            "--to-stage",
            "retarget",
            "--input-npz",
            str(existing_npz),
            "--dry-run",
        ]
    )
    assert rc == 0
    resumed_ret = json.loads(capsys.readouterr().out)
    assert resumed_ret["active_stages"] == ["retarget"]
    assert resumed_ret["stages"][0]["input_npz"] == str(existing_npz.resolve())

    # Fail-closed checks
    with pytest.raises(ValueError, match="requires --input-video"):
        rp.main(["--recipe", str(recipe_path), "--from-stage", "extract", "--dry-run"])
    with pytest.raises(ValueError, match="requires --input-npz"):
        rp.main(["--recipe", str(recipe_path), "--from-stage", "retarget", "--dry-run"])
    with pytest.raises(ValueError, match="cannot come after"):
        rp.main(["--recipe", str(recipe_path), "--from-stage", "retarget", "--to-stage", "video_gen", "--dry-run"])

    # Missing ffmpeg on PATH fails closed when SPAN is enabled (non-dry-run)
    with mock.patch.object(rp.shutil, "which", return_value=None):
        with pytest.raises(RuntimeError, match="ffmpeg is required on PATH"):
            rp.build_pipeline_plan(
                rp.load_pipeline_recipe(recipe_path),
                from_stage="span_sr",
                to_stage="span_sr",
                input_video_override=str(existing_mp4),
                dry_run=False,
            )


def test_execute_pipeline_subprocess_boundary_and_temp_config_cleanup(tmp_path: Path) -> None:
    existing_mp4 = tmp_path / "clip_1080p.mp4"
    existing_mp4.write_bytes(b"mp4")
    recipe_path = _write_sample_recipe(tmp_path)
    cache_root = tmp_path / "cache"
    observed: list[tuple[list[str], dict[str, str]]] = []
    emitted_npz = tmp_path / "actual_emitted_v3.npz"

    def _fake_run(
        cmd: list[str], *, check: bool = False, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        observed.append((cmd, env or {}))
        if len(cmd) > 1 and cmd[1].endswith("run_extract.py"):
            cfg_path = Path(cmd[cmd.index("--config") + 1])
            assert cfg_path.is_file()
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            assert set(cfg_data.keys()).issubset(cs.PIPELINE_CONFIG_SECTIONS)
            res_json = Path(cmd[cmd.index("--result-json") + 1])
            res_json.parent.mkdir(parents=True, exist_ok=True)
            res_json.write_text(json.dumps({"canonical_npz": str(emitted_npz)}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    plan = rp.build_pipeline_plan(
        rp.load_pipeline_recipe(recipe_path),
        from_stage="extract",
        to_stage="retarget",
        input_video_override=str(existing_mp4),
        runtime_overrides={"model_cache_root": str(cache_root)},
        dry_run=False,
    )
    filtered_cfg_path = Path(plan["stages"][0]["filtered_config_json"])
    with mock.patch.object(rp.subprocess, "run", side_effect=_fake_run):
        summary = rp.execute_pipeline(plan)

    assert len(observed) == 3  # run_extract + generate_test_rig + retarget_coupled_ik
    assert observed[0][1]["BYOMOCAP_DRIVE_ROOT"] == str(cache_root.resolve())
    retarget_cmd = observed[2][0]
    assert retarget_cmd[retarget_cmd.index("--npz-override") + 1] == str(emitted_npz)
    assert summary["stages"][0]["status"] == "completed"
    assert summary["stages"][1]["status"] == "completed"
    # Temporary filtered extraction config is cleaned up after run
    assert not filtered_cfg_path.exists()


def test_gem_soma_offline_cache_requires_zero_huggingface_hub_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify minimal runner hardening: cached GEM-SOMA weights never import huggingface_hub."""
    import run_gem_soma_extract as rgse

    drive_root = tmp_path / "drive"
    cache_weights = drive_root / "01_models" / "gem_soma" / "weights"
    cache_soma = drive_root / "01_models" / "gem_soma" / "soma_v0.3.3"
    cache_weights.mkdir(parents=True)
    cache_soma.mkdir(parents=True)
    for fname in rgse.GEM_WEIGHT_FILES + ("yolox_humanart.onnx",):
        (cache_weights / fname).write_bytes(b"cached")
    for fname in rgse.SOMA_ASSET_FILES:
        (cache_soma / fname).write_bytes(b"soma")

    gem_repo = tmp_path / "work" / "GEM-X"
    gem_repo.mkdir(parents=True)

    real_import = builtins.__import__

    def _forbid_hf(name: str, *args: object, **kwargs: object) -> object:
        if name == "huggingface_hub" or name.startswith("huggingface_hub."):
            raise AssertionError("huggingface_hub must not be imported when all weights are cached locally")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_hf)
    weights_dir, soma_dir, _ = rgse._ensure_weights_and_soma_assets(
        gem_repo, soma_assets_override=None, drive_root=drive_root
    )
    assert (weights_dir / "yolox_humanart.onnx").is_file()
    for fname in rgse.SOMA_ASSET_FILES:
        assert (soma_dir / fname).is_file()
