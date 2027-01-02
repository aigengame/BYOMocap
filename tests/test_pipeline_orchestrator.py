"""Unit tests for the 4-stage Mode B CLI pipeline orchestrator (`run_pipeline.py`), RuntimeConfig (#99), and example recipes (#100)."""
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
import run_extract as rext  # noqa: E402
import run_pipeline as rp  # noqa: E402
import run_video_gen as rvg  # noqa: E402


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


def test_four_stage_dry_run_summary_json_parser_parity_and_runtime_forwarding(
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
    assert "_temp_files" not in file_data

    assert file_data["active_stages"] == ["video_gen", "span_sr", "extract", "retarget"]
    assert file_data["runtime"]["tela_bin"] == "/custom/bin/tela"
    assert file_data["runtime"]["tela_models_dir"] == str(tela_models)
    assert file_data["runtime"]["gpu_python"] == "/custom/venv-gpu/python"
    assert file_data["runtime"]["blender_bin"] == "/custom/blender/blender"
    assert file_data["runtime"]["model_cache_root"] == str(cache_root.resolve())

    s1, s2, s3, s4 = file_data["stages"]

    # Stage 1: video_gen forwards --tela-bin / --tela-models & parses cleanly via run_video_gen.build_arg_parser()
    vg_cmd = s1["commands"][0]
    assert vg_cmd[1].endswith("run_video_gen.py")
    assert vg_cmd[vg_cmd.index("--tela-bin") + 1] == "/custom/bin/tela"
    assert vg_cmd[vg_cmd.index("--tela-models") + 1] == str(tela_models)
    parsed_vg = rvg.build_arg_parser().parse_args(vg_cmd[2:])
    assert parsed_vg.backend == "tela_minimax_h3"
    assert parsed_vg.tela_bin == "/custom/bin/tela"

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

    # Stage 3: extract forwards BYOMOCAP_DRIVE_ROOT, persistent work_dir, gpu_python & parses cleanly via run_extract
    ext_cmd = s3["commands"][0]
    assert ext_cmd[1].endswith("run_extract.py")
    assert ext_cmd[ext_cmd.index("--video") + 1] == s2["output_video"]
    assert ext_cmd[ext_cmd.index("--backend") + 1] == "gem_soma"
    assert "--commercial-only" in ext_cmd
    assert "--postprocess" in ext_cmd
    assert ext_cmd[ext_cmd.index("--python-exe") + 1] == "/custom/venv-gpu/python"
    assert ext_cmd[ext_cmd.index("--work-dir") + 1] == str(work_dir.resolve() / "extract")
    assert s3["env_overrides"]["BYOMOCAP_DRIVE_ROOT"] == str(cache_root.resolve())
    parsed_ext = rext.build_arg_parser().parse_args(ext_cmd[2:])
    assert parsed_ext.backend == "gem_soma"
    assert parsed_ext.commercial_only is True

    # Stage 4: AUTO_TEST_RIG emits generate_test_rig.py before retarget_motion.py with full wiring
    assert s4["auto_test_rig"] is True
    assert s4["strict_quality_gate"] is False
    assert len(s4["commands"]) == 2
    gen_rig_cmd, ret_cmd = s4["commands"]
    assert gen_rig_cmd[0] == "/custom/blender/blender"
    assert gen_rig_cmd[gen_rig_cmd.index("--python") + 1].endswith("generate_test_rig.py")
    assert ret_cmd[0] == "/custom/blender/blender"
    assert ret_cmd[ret_cmd.index("--python") + 1].endswith("retarget_motion.py")
    assert ret_cmd[ret_cmd.index("--npz-override") + 1] == s3["canonical_npz"]
    assert ret_cmd[ret_cmd.index("--action-filter") + 1] == "clip_a"
    assert "--policy" in ret_cmd and "--contract-pack" in ret_cmd and "--plugin" in ret_cmd
    assert "--render" in ret_cmd and ret_cmd[ret_cmd.index("--source-video") + 1] == s2["output_video"]
    assert "--anims-out" in ret_cmd
    assert "--strict-quality-gate" not in ret_cmd


def test_video_extra_options_forwarding_and_slice2_flag_guard_and_segments_unfreeze(tmp_path: Path) -> None:
    # 1. video_gen.extra_options emits a filtered temp --config JSON for run_video_gen.py
    recipe_extra = _write_sample_recipe(
        tmp_path,
        video_gen={
            "backend": "comfyui_minimax_h3",
            "mode": "i2v",
            "start_image": str(tmp_path / "start.png"),
            "prompt": "test",
            "extra_options": {"port": 8199, "comfy_dir": "/opt/comfy"},
        },
    )
    plan = rp.build_pipeline_plan(
        rp.load_pipeline_recipe(recipe_extra),
        recipe_dir=tmp_path,
        from_stage="video_gen",
        to_stage="video_gen",
        dry_run=True,
    )
    vg_cmd = plan.summary["stages"][0]["commands"][0]
    assert "--config" in vg_cmd
    rvg.build_arg_parser().parse_args(vg_cmd[2:])
    assert len(plan.temp_files) == 1
    cfg_payload = plan.temp_files[0][1]
    assert cfg_payload["video_generation"]["backends"]["comfyui_minimax_h3"] == {
        "port": 8199,
        "comfy_dir": "/opt/comfy",
    }

    # 2. Nested segments unfreeze cleanly and resolve relative paths; Slice-2 flags fail closed if unsupported by run_video_gen
    (tmp_path / "key_a.png").write_bytes(b"png")
    (tmp_path / "key_b.png").write_bytes(b"png")
    recipe_seg = _write_sample_recipe(
        tmp_path,
        video_gen={
            "backend": "tela_minimax_h3",
            "mode": "flf2v",
            "segments": [
                {
                    "start_image": "key_a.png",
                    "end_image": "key_b.png",
                    "prompt": "seg1",
                    "nested_meta": {"k": [1, 2]},
                }
            ],
        },
    )
    if "--segments-json" not in rp._video_gen_supported_flags():
        with pytest.raises(ValueError, match="requires `--segments-json`"):
            rp.build_pipeline_plan(
                rp.load_pipeline_recipe(recipe_seg),
                recipe_dir=tmp_path,
                from_stage="video_gen",
                to_stage="video_gen",
                dry_run=True,
            )
    # When --segments-json IS supported, nested dicts serialize cleanly via json.dumps and paths resolve against recipe_dir
    with mock.patch.object(rp, "_video_gen_supported_flags", return_value=frozenset({"--segments-json", "--ref"})):
        plan_seg = rp.build_pipeline_plan(
            rp.load_pipeline_recipe(recipe_seg),
            recipe_dir=tmp_path,
            from_stage="video_gen",
            to_stage="video_gen",
            dry_run=True,
        )
        seg_payload = plan_seg.temp_files[0][1]
        assert json.dumps(seg_payload)  # proves recursive unfreeze (no MappingProxyType)
        assert seg_payload["segments"][0]["start_image"] == str((tmp_path / "key_a.png").resolve())

    # 3. _resolve_ref_spec handles relative paths, :modifiers, and POSIX colon parent dirs (without OS mkdir restriction)
    sub = tmp_path / "media"
    sub.mkdir()
    (sub / "guide.mp4").write_bytes(b"mp4")
    resolved_ref = rp._resolve_ref_spec("media/guide.mp4:0.23mp", base_dir=tmp_path)
    assert resolved_ref == f"{(sub / 'guide.mp4').resolve()}:0.23mp"
    colon_resolved = rp._resolve_ref_spec("dir:colon/guide.mp4:0.23mp", base_dir=tmp_path)
    assert colon_resolved.endswith(":0.23mp") and "dir:colon" in colon_resolved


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


def test_span_model_resolution_bypass_stage_slicing_and_fail_closed_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Custom bare SPAN model filename without model_cache_root fails closed; relative path resolves against recipe_dir
    custom_span = tmp_path / "models" / "custom_span.safetensors"
    custom_span.parent.mkdir()
    custom_span.write_bytes(b"w")
    with pytest.raises(ValueError, match="custom bare filename"):
        rp._resolve_span_model_arg("custom_span.safetensors", "", base_dir=tmp_path)
    assert rp._resolve_span_model_arg(cs.DEFAULT_SUPER_RESOLUTION_MODEL, "", base_dir=tmp_path) == ""
    assert rp._resolve_span_model_arg("models/custom_span.safetensors", "", base_dir=tmp_path) == str(
        custom_span.resolve()
    )

    # 2. SPAN mode="off" cleanly bypasses Stage 2 and wires Stage 1 MP4 directly into Stage 3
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

    # 3. Resuming at extract or retarget with existing artifacts works; omitting required input fails closed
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

    # Fail-closed checks (including tag traversal, prompt+prompt_file, Stage 4 missing rig_profile upfront)
    with pytest.raises(ValueError, match="PipelineRecipe.tag"):
        cs.PipelineRecipe(name="bad_tag", tag="../escape")
    with pytest.raises(ValueError, match="mutually exclusive"):
        cs.PipelineVideoStageConfig(prompt="a", prompt_file="b.txt")
    with pytest.raises(ValueError, match="requires --input-video"):
        rp.main(["--recipe", str(recipe_path), "--from-stage", "extract", "--dry-run"])
    with pytest.raises(ValueError, match="requires --input-npz"):
        rp.main(["--recipe", str(recipe_path), "--from-stage", "retarget", "--dry-run"])
    with pytest.raises(ValueError, match="cannot come after"):
        rp.main(["--recipe", str(recipe_path), "--from-stage", "retarget", "--to-stage", "video_gen", "--dry-run"])
    recipe_missing_rig = _write_sample_recipe(
        tmp_path,
        retarget={"rig_profile": str(tmp_path / "does_not_exist.json"), "action_config": str(tmp_path / "actions.json")},
    )
    with pytest.raises(FileNotFoundError, match="Retarget rig_profile not found"):
        rp.build_pipeline_plan(
            rp.load_pipeline_recipe(recipe_missing_rig),
            from_stage="retarget",
            to_stage="retarget",
            input_npz_override=str(existing_npz),
            dry_run=False,
        )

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
    filtered_cfg_path = Path(plan.summary["stages"][0]["filtered_config_json"])
    with mock.patch.object(rp.subprocess, "run", side_effect=_fake_run):
        summary = rp.execute_pipeline(plan)

    assert len(observed) == 3  # run_extract + generate_test_rig + retarget_motion
    assert observed[0][1]["BYOMOCAP_DRIVE_ROOT"] == str(cache_root.resolve())
    retarget_cmd = observed[2][0]
    assert retarget_cmd[retarget_cmd.index("--npz-override") + 1] == str(emitted_npz)
    assert summary["stages"][0]["status"] == "completed"
    assert summary["stages"][1]["status"] == "completed"
    assert not filtered_cfg_path.exists()


def test_gem_soma_offline_cache_requires_zero_huggingface_hub_install_or_import_and_link_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify minimal runner hardening: cached GEM-SOMA runs skip pip/import of huggingface_hub and link idempotently."""
    import importlib.util as ilu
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

    work_dir = tmp_path / "work"
    gem_repo = work_dir / "GEM-X"
    gem_repo.mkdir(parents=True)

    # 1. _ensure_gem_installed does NOT pip-install huggingface_hub when gem & soma exist
    real_find_spec = ilu.find_spec

    def _fake_find_spec(name: str, *args: object, **kwargs: object) -> object:
        if name in ("gem", "soma"):
            return object()
        if name == "huggingface_hub":
            return None
        return real_find_spec(name, *args, **kwargs)

    with mock.patch.object(rgse.importlib.util, "find_spec", side_effect=_fake_find_spec), mock.patch.object(
        rgse, "_pip_install", side_effect=AssertionError("_pip_install must not run when offline cached")
    ):
        assert rgse._ensure_gem_installed(work_dir) == gem_repo

    # 2. _ensure_weights_and_soma_assets does NOT import huggingface_hub when all weights are cached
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

    # 3. _link_or_copy is idempotent when dst is already linked to src
    src_f = tmp_path / "src.bin"
    dst_f = tmp_path / "dst.bin"
    src_f.write_bytes(b"payload")
    rgse._link_or_copy(src_f, dst_f)
    rgse._link_or_copy(src_f, dst_f)
    assert dst_f.read_bytes() == b"payload"


def test_jet_staff_thrust_tela_gemsoma_example_recipe_dry_run_and_stage1_parity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify Slice 4A (#100): bundled tela+GEM-SOMA Jet Staff Thrust PipelineRecipe loads cleanly and dry-runs end-to-end."""
    example_path = REPO_ROOT / "configs" / "examples" / "tela_thrust_gemsoma.example.yaml"
    assert example_path.is_file()

    # 1. Pure-stdlib PipelineRecipe schema contract & zero hardcoded runtime/personal/hardware-tier paths
    recipe = rp.load_pipeline_recipe(example_path)
    assert recipe.name == "tela_thrust_gemsoma"
    assert recipe.video_gen.backend == "tela_minimax_h3"
    assert recipe.video_gen.mode == "i2v"
    assert isinstance(recipe.video_gen.prompt_spec, cs.PromptSpec)
    assert recipe.video_gen.prompt == ""
    assert recipe.video_gen.prompt_file == ""
    assert recipe.video_gen.vram_budget is None
    assert recipe.video_gen.ram_budget is None
    assert recipe.super_resolution.mode == "span"
    assert recipe.extract.backend == "gem_soma"
    assert recipe.extract.commercial_only is True
    assert recipe.retarget.blend_in == "AUTO_TEST_RIG"
    assert recipe.retarget.action_filter == "gemsoma_thrust"
    assert recipe.retarget.render_qa is True
    assert recipe.retarget.strict_quality_gate is False
    assert recipe.runtime == cs.RuntimeConfig()

    # All repository-relative example inputs exist on disk
    for rel_path in (
        recipe.video_gen.preset,
        recipe.video_gen.start_image,
        recipe.retarget.rig_profile,
        recipe.retarget.action_config,
        *recipe.retarget.plugin,
    ):
        assert (REPO_ROOT / rel_path).is_file(), f"Missing referenced example file: {rel_path}"

    # 2. Full 4-stage run_pipeline.py --dry-run --summary-json with default empty RuntimeConfig
    summary_json = tmp_path / "thrust_dry_run.json"
    out_dir = tmp_path / "run_out"
    rc = rp.main(
        [
            "--recipe",
            str(example_path),
            "--out-dir",
            str(out_dir),
            "--dry-run",
            "--summary-json",
            str(summary_json),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["active_stages"] == ["video_gen", "span_sr", "extract", "retarget"]

    st_vg, st_sr, st_ext, st_ret = summary["stages"]
    assert st_vg["prompt_spec_source"] == "inline"
    assert st_vg["prompt_format"] == "minimax_h3_fl2va"
    assert "integrated_multimodal_description:" in st_vg["compiled_prompt"]
    assert "<Picture 1> (from [Shot 1]) is fully referenced." in st_vg["compiled_prompt"]
    vg_cmd = st_vg["commands"][0]
    assert vg_cmd[1].endswith("run_video_gen.py")
    assert vg_cmd[vg_cmd.index("--backend") + 1] == "tela_minimax_h3"
    assert vg_cmd[vg_cmd.index("--mode") + 1] == "i2v"
    assert "--prompt-spec" in vg_cmd
    assert vg_cmd[vg_cmd.index("--preset") + 1] == str(
        (REPO_ROOT / "configs/video_presets/tela_fl2va_i2v_int8.json").resolve()
    )
    assert vg_cmd[vg_cmd.index("--start-image") + 1] == str(
        (REPO_ROOT / "showcase/keyframes/thrust_start_anchor_v2.png").resolve()
    )

    sr_cmd = st_sr["commands"][0]
    assert sr_cmd[1].endswith("run_span_sr_1080p.py")
    assert sr_cmd[sr_cmd.index("--target-width") + 1] == "1920"
    assert sr_cmd[sr_cmd.index("--target-height") + 1] == "1080"
    assert sr_cmd[sr_cmd.index("--crf") + 1] == "15"

    ext_cmd = st_ext["commands"][0]
    assert ext_cmd[1].endswith("run_extract.py")
    assert ext_cmd[ext_cmd.index("--backend") + 1] == "gem_soma"
    assert ext_cmd[ext_cmd.index("--camera-mode") + 1] == "static"
    assert "--commercial-only" in ext_cmd
    assert "--postprocess" in ext_cmd

    assert st_ret["auto_test_rig"] is True
    assert st_ret["strict_quality_gate"] is False
    assert len(st_ret["commands"]) == 2
    gen_rig_cmd, retarget_cmd = st_ret["commands"]
    assert "generate_test_rig.py" in " ".join(gen_rig_cmd)
    assert "retarget_motion.py" in " ".join(retarget_cmd)
    assert retarget_cmd[retarget_cmd.index("--action-filter") + 1] == "gemsoma_thrust"
    assert retarget_cmd[retarget_cmd.index("--plugin") + 1] == str(
        (REPO_ROOT / "scripts/examples/polearm_combat_plugin.py").resolve()
    )
    assert "--render" in retarget_cmd
    assert retarget_cmd[retarget_cmd.index("--source-video") + 1] == st_sr["output_video"]
    assert "--strict-quality-gate" not in retarget_cmd

    # 3. Secondary Stage 1 dry-run: materialize inline prompt_spec temp JSON and pass through run_video_gen.py
    plan = rp.build_pipeline_plan(recipe, recipe_dir=example_path.parent, out_dir_override=str(out_dir), dry_run=True)
    for tpath, tpayload in plan.temp_files:
        tpath.parent.mkdir(parents=True, exist_ok=True)
        tpath.write_text(json.dumps(tpayload, indent=2), encoding="utf-8")
    vg_cli_args = vg_cmd[2:] + ["--tela-bin", "/fake/tela", "--dry-run"]
    rc_vg = rvg.main(vg_cli_args)
    assert rc_vg == 0
    vg_payload = json.loads(capsys.readouterr().out)
    assert vg_payload["backend"] == "tela_minimax_h3"
    assert vg_payload["mode"] == "i2v"
    assert vg_payload["resolved_frames"] == 73
    assert vg_payload["metadata"]["prompt_format"] == "minimax_h3_fl2va"
    assert vg_payload["metadata"]["compiled_prompt"] == st_vg["compiled_prompt"]
    tela_cmd = vg_payload["commands"][0]
    assert tela_cmd[:2] == ["/fake/tela", "render"]
    assert tela_cmd[tela_cmd.index("--audio") + 1] == "none"
    assert tela_cmd[tela_cmd.index("--first-frame") + 1] == str(
        (REPO_ROOT / "showcase/keyframes/thrust_start_anchor_v2.png").resolve()
    )

    # 4. Custom RuntimeConfig overrides wire cleanly without editing the committed example recipe
    custom_cache = tmp_path / "byomocap_cache_parent"
    custom_work = tmp_path / "persistent_work"
    custom_plan = rp.build_pipeline_plan(
        recipe,
        recipe_dir=example_path.parent,
        out_dir_override=str(out_dir),
        runtime_overrides={
            "tela_bin": "/opt/tela/bin/tela",
            "tela_models_dir": str(tmp_path / "tela_models"),
            "gpu_python": "/opt/venv-gpu/bin/python",
            "blender_bin": "/opt/blender/blender",
            "model_cache_root": str(custom_cache),
            "work_dir": str(custom_work),
        },
        dry_run=True,
    )
    c_vg, c_sr, c_ext, c_ret = custom_plan.summary["stages"]
    assert "--tela-bin" in c_vg["commands"][0]
    assert "--tela-models" in c_vg["commands"][0]
    assert c_sr["commands"][0][0] == "/opt/venv-gpu/bin/python"
    assert c_sr["resolved_model"] == str(
        custom_cache.resolve() / "01_models" / "upscale_models" / "2xNomosUni_span_multijpg_ldl.safetensors"
    )
    assert c_ext["env_overrides"]["BYOMOCAP_DRIVE_ROOT"] == str(custom_cache.resolve())
    assert c_ret["commands"][0][0] == "/opt/blender/blender"


def test_companion_ref2va_prompt_spec_example_compiles_with_turnaround_ref(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify #109 companion Ref2VA 6-section PromptSpec example compiles cleanly with the turnaround sheet."""
    spec_path = REPO_ROOT / "configs" / "examples" / "jet_ref2va_motion_transfer.prompt.example.yaml"
    pic1 = REPO_ROOT / "showcase" / "actor_ref" / "proxy_actor_v2_turnaround_3view.png"
    preset = REPO_ROOT / "configs" / "video_presets" / "tela_ref2va_spectral_int8.json"
    for asset in (spec_path, pic1, preset):
        assert asset.is_file(), f"Missing Ref2VA example asset: {asset}"

    # External user-supplied guide video placeholder (performer must look different from Jet)
    vid1 = tmp_path / "external_motion_guide.mp4"
    vid1.write_bytes(b"mp4")

    out_mp4 = tmp_path / "jet_ref2va_motion_transfer.mp4"
    rc = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--mode",
            "ref2va",
            "--preset",
            str(preset),
            "--ref",
            str(pic1),
            "--ref",
            str(vid1),
            "--prompt-spec",
            str(spec_path),
            "--frames",
            "73",
            "--seed",
            "42",
            "--tela-bin",
            "/fake/tela",
            "--out-mp4",
            str(out_mp4),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "tela_minimax_h3"
    assert payload["mode"] == "ref2va"
    assert payload["resolved_frames"] == 73
    assert payload["metadata"]["prompt_format"] == "minimax_h3_ref2va"
    compiled = payload["metadata"]["compiled_prompt"]
    sections = [
        "subject_definitions:",
        "summary:",
        "retention_analysis:",
        "detailed_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    ]
    positions = [compiled.index(sec) for sec in sections]
    assert positions == sorted(positions)
    assert "\nsummary:\n[reference generation] " in compiled
    assert "<Subject 1> (throughout [Shot 1]): fully_preserved from <Picture 1>" in compiled
    assert "<Video 1> (throughout [Shot 1]): attribute_transfer" in compiled
    assert "light-silver-gray vertical center-sternum seam" in compiled
    assert "bright white rubber outsole rims" in compiled
    assert "[Shot 1] 0.00s-" not in compiled


def test_pattern_d_previs_example_recipe_dry_run_and_pins_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify #136 Pattern D (3D Previs) example PipelineRecipe passes run_pipeline.py --dry-run and _validate_pins."""
    import video_backends as vb

    example_path = REPO_ROOT / "configs" / "examples" / "tela_pattern_d_previs.example.yaml"
    assert example_path.is_file(), f"Missing Pattern D example recipe: {example_path}"

    raw_text = example_path.read_text(encoding="utf-8")
    assert "speed_factor" not in raw_text, "Pattern D example must not cite unused speed_factor"

    recipe = rp.load_pipeline_recipe(example_path)
    assert recipe.video_gen.backend == "tela_minimax_h3"
    assert recipe.video_gen.mode == "ref2va"
    assert recipe.video_gen.frames == 107
    assert recipe.video_gen.pins == "none,0,106"

    # Verify image-ref count equals pins token count and passes _validate_pins directly
    resolved_refs = tuple(
        rp._resolve_ref_spec(r, base_dir=example_path.parent) for r in recipe.video_gen.refs
    )
    _, image_refs, video_refs, audio_refs = vb._classify_refs(resolved_refs)
    assert len(image_refs) == 3
    assert len(video_refs) == 1
    assert len(audio_refs) == 0
    pin_tokens = [tok.strip() for tok in recipe.video_gen.pins.split(",")]
    assert len(pin_tokens) == len(image_refs)
    snapped_frames = cs.snap_h3_frame_count(recipe.video_gen.frames)
    assert snapped_frames == 107
    validated_pins = vb._validate_pins(
        recipe.video_gen.pins,
        num_image_refs=len(image_refs),
        has_first_frame=bool(recipe.video_gen.start_image),
        has_last_frame=bool(recipe.video_gen.end_image),
        snapped_frames=snapped_frames,
    )
    assert validated_pins == "none,0,106"

    # Verify all bundled refs (images and 3D Previs video) exist on disk
    for ref_path in (*image_refs, *video_refs):
        assert Path(ref_path).is_file(), f"Missing bundled ref in Pattern D example: {ref_path}"

    # Verify Stage 4 ActionRecipe validates fail-closed and matches action_filter + bundled NPZ
    import validate_config as vc

    assert recipe.retarget is not None
    rig_profile_path = rp._resolve_path(recipe.retarget.rig_profile, base_dir=example_path.parent)
    action_config_path = rp._resolve_path(recipe.retarget.action_config, base_dir=example_path.parent)
    assert Path(action_config_path).is_file(), f"Missing Pattern D Stage 4 action_config: {action_config_path}"
    vc_summary = vc.validate_configs(
        rig_profiles=[rig_profile_path],
        recipes=[action_config_path],
        solver="motion",
    )
    assert vc_summary["ok"] is True
    raw_actions = json.loads(Path(action_config_path).read_text(encoding="utf-8"))
    if isinstance(raw_actions, dict):
        raw_actions = [raw_actions]
    matching_actions = [
        a for a in raw_actions
        if recipe.retarget.action_filter in (a.get("tag"), a.get("action"))
    ]
    assert len(matching_actions) == 1, (
        f"Expected action_filter {recipe.retarget.action_filter!r} to match exactly 1 action in {action_config_path}"
    )
    matched_action = matching_actions[0]
    assert matched_action["weapon_strategy"] == "world_axis"
    assert matched_action["yaw_align_mode"] == "auto"
    bundled_npz = rp._resolve_path(matched_action["npz"], base_dir=Path(action_config_path).parent)
    assert Path(bundled_npz).is_file(), f"Missing bundled Stage 3 NPZ for Pattern D example: {bundled_npz}"

    # Verify full 4-stage run_pipeline.py --dry-run succeeds and compiles PromptSpec + Stage 1 flags cleanly
    out_dir = tmp_path / "pattern_d_out"
    summary_json = tmp_path / "pattern_d_summary.json"
    rc = rp.main(
        [
            "--recipe",
            str(example_path),
            "--out-dir",
            str(out_dir),
            "--tela-bin",
            "/fake/tela",
            "--dry-run",
            "--summary-json",
            str(summary_json),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == json.loads(summary_json.read_text(encoding="utf-8"))
    assert payload["active_stages"] == ["video_gen", "span_sr", "extract", "retarget"]

    st_vg = payload["stages"][0]
    assert st_vg["prompt_format"] == "minimax_h3_ref2va"
    compiled = st_vg["compiled_prompt"]
    assert "<Picture 1>" in compiled
    assert "<Picture 2>" in compiled
    assert "<Picture 3>" in compiled
    assert "<Video 1>" in compiled
    assert "0.5x slow motion" in compiled or "0.5x slow-motion" in compiled

    vg_cmd = st_vg["commands"][0]
    parsed_vg = rvg.build_arg_parser().parse_args(vg_cmd[2:])
    assert parsed_vg.mode == "ref2va"
    assert parsed_vg.frames == 107
    assert parsed_vg.pins == "none,0,106"
    assert len(parsed_vg.ref) == 4

    # Verify Stage 1 run_video_gen.py --dry-run also passes end-to-end with compiled prompt
    rc_vg = rvg.main(
        [
            "--backend",
            "tela_minimax_h3",
            "--mode",
            "ref2va",
            "--preset",
            str(REPO_ROOT / recipe.video_gen.preset),
            *[arg for r in resolved_refs for arg in ("--ref", r)],
            "--pins",
            recipe.video_gen.pins,
            "--prompt",
            compiled,
            "--frames",
            str(recipe.video_gen.frames),
            "--seed",
            str(recipe.video_gen.seed),
            "--tela-bin",
            "/fake/tela",
            "--out-mp4",
            str(tmp_path / "pattern_d_raw.mp4"),
            "--dry-run",
        ]
    )
    assert rc_vg == 0
    vg_out = json.loads(capsys.readouterr().out)
    assert vg_out["mode"] == "ref2va"
    assert vg_out["resolved_frames"] == 107
    tela_cmd = vg_out["commands"][0]
    assert tela_cmd[tela_cmd.index("--pins") + 1] == "none,0,106"


