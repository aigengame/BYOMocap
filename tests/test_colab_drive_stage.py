"""Unit tests for Issue #89: keyless SA impersonation Drive cache staging and explicit HITL switch."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import secrets
import subprocess
import sys
import types
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_SCRIPT = REPO_ROOT / "scripts" / "colab" / "stage_colab_drive_cache.py"


def _load_stage_module():
    spec = importlib.util.spec_from_file_location("stage_colab_drive_cache_test", STAGE_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_resolve_backend_cache_specs_allowlist_and_options() -> None:
    mod = _load_stage_module()

    base_specs = mod.resolve_backend_cache_specs("flowhmr", checkpoint="base")
    base_paths = [s.rel_under_models for s in base_specs]
    assert "body_models/smplh/neutral/model.npz" in base_paths
    assert "flowhmr/torch_hub/facebookresearch_dinov3_main.zip" in base_paths
    assert "flowhmr/ckpts/sam-3d-body-dinov3/model.ckpt" in base_paths
    assert "flowhmr/ckpts/sam-3d-body-dinov3/assets/mhr_model.pt" in base_paths
    assert "flowhmr/checkpoints/flowhmr_base/flowhmr_base.ckpt" in base_paths
    assert "flowhmr/checkpoints/flowhmr_latest/flowhmr_latest.ckpt" not in base_paths
    assert "upscale_models/2xNomosUni_span_multijpg_ldl.safetensors" in base_paths

    # --skip-smplh and --skip-span-sr omit those optional entries
    minimal = mod.resolve_backend_cache_specs(
        "flowhmr", checkpoint="rl_smooth", include_smplh=False, include_span_sr=False
    )
    min_paths = [s.rel_under_models for s in minimal]
    assert "body_models/smplh/neutral/model.npz" not in min_paths
    assert "upscale_models/2xNomosUni_span_multijpg_ldl.safetensors" not in min_paths
    assert "flowhmr/checkpoints/flowhmr_latest/flowhmr_latest.ckpt" in min_paths
    assert "flowhmr/checkpoints/flowhmr_base/flowhmr_base.ckpt" not in min_paths

    # gem_soma and all deduplicate shared SPAN SR entry
    gem_paths = [s.rel_under_models for s in mod.resolve_backend_cache_specs("gem_soma")]
    assert "gem_soma/weights/body_s240000.ckpt" in gem_paths
    assert "gem_soma/weights/yolox_humanart.onnx" in gem_paths
    assert "gem_soma/soma_v0.3.3/SOMA_neutral.npz" in gem_paths
    all_paths = [s.rel_under_models for s in mod.resolve_backend_cache_specs("all", checkpoint="both")]
    assert len(all_paths) == len(set(all_paths))
    assert all(".hf_token" not in p for p in all_paths)


def test_pre_transfer_scope_expiry_and_unshared_boundary_checks() -> None:
    mod = _load_stage_module()
    fake_tok = "ya29.synthetic_" + secrets.token_hex(16)

    # 1. Exact drive.readonly scope + valid TTL passes, repr redacts raw token
    ok = mod.verify_readonly_token_before_transfer(
        fake_tok,
        expected_ttl_s=3599,
        http_get_fn=lambda url, tok: (200, {"scope": mod.DRIVE_READONLY_SCOPE, "expires_in": "3599"}),
        monotonic_fn=lambda: 1000.0,
    )
    assert ok.token == fake_tok
    assert ok.expires_in_s == 3599
    assert ok.expires_at_monotonic == pytest.approx(4599.0)
    assert fake_tok not in repr(ok)

    # 2. Write-capable or excessive scope fails closed
    with pytest.raises(mod.PrivilegeViolationError, match="drive.readonly"):
        mod.verify_readonly_token_before_transfer(
            fake_tok,
            http_get_fn=lambda url, tok: (
                200,
                {"scope": "https://www.googleapis.com/auth/drive", "expires_in": "3599"},
            ),
        )

    # 3. Invalid or too-short expires_in fails closed
    with pytest.raises(mod.DriveAuthError, match="expires_in"):
        mod.verify_readonly_token_before_transfer(
            fake_tok,
            http_get_fn=lambda url, tok: (200, {"scope": mod.DRIVE_READONLY_SCOPE, "expires_in": "10"}),
        )

    # 4. Non-200 tokeninfo or URLError raises DriveAuthError
    with pytest.raises(mod.DriveAuthError, match="HTTP 400"):
        mod.verify_readonly_token_before_transfer(
            fake_tok,
            http_get_fn=lambda url, tok: (400, {"error": "invalid_token"}),
        )
    with pytest.raises(mod.DriveAuthError, match="network error"):
        mod.verify_readonly_token_before_transfer(
            fake_tok,
            http_get_fn=lambda url, tok: (_ for _ in ()).throw(urllib.error.URLError("offline")),
        )

    # 5. Setup unshared-file read-boundary check:
    #    404 passes; 200 raises PrivilegeViolationError; 429/503/URLError raise DriveTransferError (P2-3)
    mod.verify_unshared_file_denied(ok, "unshared_id", http_get_fn=lambda url, tok: (404, {}))
    with pytest.raises(mod.PrivilegeViolationError, match="read-boundary"):
        mod.verify_unshared_file_denied(ok, "shared_by_mistake", http_get_fn=lambda url, tok: (200, {"id": "x"}))
    for transient_code in (429, 503):
        with pytest.raises(mod.DriveTransferError, match=f"HTTP {transient_code}"):
            mod.verify_unshared_file_denied(ok, "unshared_id", http_get_fn=lambda url, tok, c=transient_code: (c, {}))
    with pytest.raises(mod.DriveTransferError, match="URLError"):
        mod.verify_unshared_file_denied(
            ok,
            "unshared_id",
            http_get_fn=lambda url, tok: (_ for _ in ()).throw(urllib.error.URLError("dns fail")),
        )


def test_auth_error_never_discloses_raw_token_from_exception_body(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-0: RefreshError containing raw IAM accessToken JSON must never leak to stdout or stderr."""
    mod = _load_stage_module()
    leaked_marker = "ya29.SYNTHETIC_SECRET_MARKER_" + secrets.token_hex(12)

    def _raising_mint(_sa: str, _life: int):
        raise RuntimeError(f'{{"accessToken": "{leaked_marker}", "expireTime": "2026-12-22T00:00:00.123456Z"}}')

    cfg = mod.StageConfig(
        session="sess-p10",
        service_account="byomocap-drive-ro@example.iam.gserviceaccount.com",
        models_folder_id="folder123",
    )
    with pytest.raises(mod.DriveAuthError) as exc_info:
        mod.prepare_colab_drive_cache(
            cfg,
            mint_token_fn=_raising_mint,
            stage_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("stage must not run")),
        )
    assert leaked_marker not in str(exc_info.value)
    assert "RuntimeError" in str(exc_info.value)
    assert "--auth-mode hitl_drivemount" in str(exc_info.value)

    # S-5: Exercise inner refresh boundary inside mint_readonly_drive_token() directly
    fake_google = types.ModuleType("google")
    fake_auth = types.ModuleType("google.auth")
    fake_imp = types.ModuleType("google.auth.impersonated_credentials")
    fake_transport = types.ModuleType("google.auth.transport")
    fake_requests = types.ModuleType("google.auth.transport.requests")

    class _FakeCreds:
        def __init__(self, **_kw) -> None:
            self.token = None
            self.expiry = None

        def refresh(self, _req) -> None:
            raise RuntimeError(f'{{"accessToken": "{leaked_marker}", "expireTime": "2026-12-22T00:00:00.123456Z"}}')

    fake_auth.default = lambda **_kw: (object(), "proj")
    fake_auth.impersonated_credentials = fake_imp
    fake_imp.Credentials = _FakeCreds
    fake_requests.Request = lambda: object()
    fake_google.auth = fake_auth
    fake_transport.requests = fake_requests
    for name, module in (
        ("google", fake_google),
        ("google.auth", fake_auth),
        ("google.auth.impersonated_credentials", fake_imp),
        ("google.auth.transport", fake_transport),
        ("google.auth.transport.requests", fake_requests),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    with pytest.raises(mod.DriveAuthError) as inner_exc:
        mod.mint_readonly_drive_token("byomocap-drive-ro@example.iam.gserviceaccount.com")
    assert leaked_marker not in str(inner_exc.value)
    assert "RuntimeError" in str(inner_exc.value)

    # Also verify CLI main() redaction end-to-end
    monkeypatch.setattr(
        mod,
        "mint_readonly_drive_token",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError(f'{{"accessToken": "{leaked_marker}"}}')),
    )
    rc = mod.main([
        "--session", "sess-p10",
        "--service-account", "byomocap-drive-ro@example.iam.gserviceaccount.com",
        "--models-folder-id", "folder123",
    ])
    captured = capsys.readouterr()
    assert rc == 1
    assert leaked_marker not in captured.out
    assert leaked_marker not in captured.err
    assert "--auth-mode hitl_drivemount" in captured.err


def test_auth_failure_reports_hitl_switch_and_never_switches_mid_flight() -> None:
    mod = _load_stage_module()
    stage_called = False
    hitl_called = False

    def _boom_stage(*_a, **_kw):
        nonlocal stage_called
        stage_called = True
        raise AssertionError("stage_fn must not run when local auth fails")

    def _boom_hitl(*_a, **_kw):
        nonlocal hitl_called
        hitl_called = True
        raise AssertionError("hitl_mount_fn must not auto-run in sa_impersonation mode")

    # Missing SA / folder ID fails before transfer and points to --auth-mode hitl_drivemount
    cfg_missing = mod.StageConfig(session="sess-1", auth_mode="sa_impersonation")
    with pytest.raises(mod.DriveAuthError, match="--auth-mode hitl_drivemount"):
        mod.prepare_colab_drive_cache(cfg_missing, stage_fn=_boom_stage, hitl_mount_fn=_boom_hitl)
    assert not stage_called and not hitl_called

    # Local impersonation failure stops before transfer and points to --auth-mode hitl_drivemount
    cfg_sa = mod.StageConfig(
        session="sess-1",
        auth_mode="sa_impersonation",
        service_account="byomocap-drive-ro@example.iam.gserviceaccount.com",
        models_folder_id="folder123",
    )
    with pytest.raises(mod.DriveAuthError, match="--auth-mode hitl_drivemount"):
        mod.prepare_colab_drive_cache(
            cfg_sa,
            mint_token_fn=lambda sa, life: (_ for _ in ()).throw(mod.DriveAuthError("ADC expired")),
            stage_fn=_boom_stage,
            hitl_mount_fn=_boom_hitl,
        )
    assert not stage_called and not hitl_called

    # Explicit --auth-mode hitl_drivemount bypasses SA auth completely
    cfg_hitl = mod.StageConfig(session="sess-1", auth_mode="hitl_drivemount")
    expected = mod.CachePrepareResult(
        status="ok",
        auth_mode="hitl_drivemount",
        manual_approvals_required=1,
        effective_drive_root="/content/drive/MyDrive/byomocap",
        bytes_transferred=0,
        elapsed_s=1.2,
        files_downloaded=0,
    )
    res = mod.prepare_colab_drive_cache(
        cfg_hitl,
        mint_token_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("must not mint token in hitl mode")),
        stage_fn=_boom_stage,
        hitl_mount_fn=lambda cfg: expected,
    )
    assert res == expected


def test_colab_ssh_transport_marker_isolation_expiry_recheck_and_timeout() -> None:
    mod = _load_stage_module()
    marker = "BYOMOCAP_SYNTH_MARKER_" + secrets.token_hex(16)
    tok = mod.ShortLivedToken(
        token=marker,
        expires_in_s=3500,
        scopes=frozenset({mod.DRIVE_READONLY_SCOPE}),
        expires_at_monotonic=5000.0,
    )
    cfg = mod.StageConfig(
        session="sess-ssh",
        colab_config="/tmp/fake-colab.json",
        service_account="sa@example.iam.gserviceaccount.com",
        models_folder_id="folder_root",
    )
    specs = (mod.CacheFileSpec("flowhmr/checkpoints/config.json", 1),)

    # P2-2: Expired token is rejected right before SSH handoff without invoking subprocess
    with pytest.raises(mod.DriveAuthError, match="remaining validity"):
        mod.stage_files_via_colab_ssh(
            cfg,
            tok,
            specs,
            subprocess_run=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ssh must not run on expired token")),
            monotonic_fn=lambda: 4990.0,
        )

    seen_cmds: list[list[str]] = []
    seen_stdin: list[bytes] = []
    key_paths: list[Path] = []

    def _fake_run(cmd, **kw):
        seen_cmds.append(list(cmd))
        if cmd[0] == "ssh-keygen":
            idx = cmd.index("-f")
            kp = Path(cmd[idx + 1])
            kp.write_text("fake-priv", encoding="utf-8")
            Path(f"{kp}.pub").write_text("fake-pub", encoding="utf-8")
            key_paths.append(kp)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        seen_stdin.append(kw.get("input", b""))
        summary = {"bytes_transferred": 42, "elapsed_s": 0.5, "files_downloaded": 1, "files": []}
        out = (f"[STAGE-OK] ok\n{mod.STAGE_RESULT_PREFIX}{json.dumps(summary)}\n").encode("utf-8")
        return subprocess.CompletedProcess(cmd, 0, out, b"")

    res = mod.stage_files_via_colab_ssh(cfg, tok, specs, subprocess_run=_fake_run, monotonic_fn=lambda: 1000.0)
    assert res.manual_approvals_required == 0
    assert res.bytes_transferred == 42
    assert res.effective_drive_root == cfg.remote_drive_root
    # Marker must appear ONLY in stdin, never in argv/remote script
    assert len(seen_stdin) == 1 and seen_stdin[0] == (marker + "\n").encode("ascii")
    for cmd in seen_cmds:
        assert all(marker not in arg for arg in cmd)
    # Ephemeral SSH key directory must be removed after exit
    assert len(key_paths) == 1 and not key_paths[0].exists() and not key_paths[0].parent.exists()

    # Echoing the bearer token in stdout must fail closed
    def _leaking_run(cmd, **kw):
        if cmd[0] == "ssh-keygen":
            kp = Path(cmd[cmd.index("-f") + 1])
            kp.write_text("k", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, f"leaked {marker}".encode("utf-8"), b"")

    with pytest.raises(mod.DriveTransferError, match="SECURITY FAILURE"):
        mod.stage_files_via_colab_ssh(cfg, tok, specs, subprocess_run=_leaking_run, monotonic_fn=lambda: 1000.0)

    # P2-3: TimeoutExpired is caught and emits a short actionable error (no huge remote script dump)
    def _timeout_run(cmd, **kw):
        if cmd[0] == "ssh-keygen":
            kp = Path(cmd[cmd.index("-f") + 1])
            kp.write_text("k", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=cfg.ssh_timeout_s)

    with pytest.raises(mod.DriveTransferError, match="timed out") as timeout_exc:
        mod.stage_files_via_colab_ssh(cfg, tok, specs, subprocess_run=_timeout_run, monotonic_fn=lambda: 1000.0)
    assert len(str(timeout_exc.value)) < 300

    # P2-3-R: Non-zero staging exit includes consistent fresh --remote-drive-root recovery guidance
    def _nonzero_run(cmd, **kw):
        if cmd[0] == "ssh-keygen":
            kp = Path(cmd[cmd.index("-f") + 1])
            kp.write_text("k", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, b"", b"RuntimeError: Network/transport error downloading b.bin.")

    with pytest.raises(mod.DriveTransferError) as fail_exc:
        mod.stage_files_via_colab_ssh(cfg, tok, specs, subprocess_run=_nonzero_run, monotonic_fn=lambda: 1000.0)
    assert "rerun with a fresh `--remote-drive-root`" in str(fail_exc.value)
    assert "Previously completed files have been preserved." in str(fail_exc.value)


def test_remote_drive_pull_script_e2e_semantics_and_error_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute the generated remote pure-stdlib Drive v3 puller against an in-process stub Drive transport."""
    mod = _load_stage_module()
    expected_token = "ya29.local_mock_" + secrets.token_hex(16)
    file_a_bytes = b"A" * 64
    file_b_bytes = b"B" * 128

    state: dict[str, object] = {
        "mode": "ok",
        "seen_auth_headers": [],
    }

    # Folder tree: root_id -> flowhmr -> config.json (id_a) & ckpt.bin (id_b)
    folders = {
        ("root_id", "flowhmr"): [{"id": "dir_flowhmr", "name": "flowhmr", "mimeType": "application/vnd.google-apps.folder"}],
        ("dir_flowhmr", "config.json"): [{"id": "id_a", "name": "config.json", "mimeType": "application/json", "size": str(len(file_a_bytes))}],
        ("dir_flowhmr", "ckpt.bin"): [{"id": "id_b", "name": "ckpt.bin", "mimeType": "application/octet-stream", "size": str(len(file_b_bytes))}],
    }
    blobs = {"id_a": file_a_bytes, "id_b": file_b_bytes}

    class _FakeResp:
        def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
            self._buf = io.BytesIO(body)
            self.headers = headers or {}

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args) -> None:
            return None

    def _fake_urlopen(req, timeout=30):  # noqa: ARG001
        auth = req.get_header("Authorization") or ""
        state["seen_auth_headers"].append(auth)
        url = req.full_url
        if auth != f"Bearer {expected_token}":
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b'{"error": {"message": "Unauthorized"}}'))

        mode = state["mode"]
        if mode == "quota_429":
            raise urllib.error.HTTPError(
                url, 429, "Too Many Requests", {},
                io.BytesIO(b'{"error": {"errors": [{"reason": "userRateLimitExceeded"}]}}'),
            )
        if mode == "quota_403_daily":
            # Put padding before reason so naive truncated substring checks would miss it (P2-3)
            pad = "x" * 400
            body = json.dumps({"error": {"message": pad, "errors": [{"reason": "dailyLimitExceeded"}]}}).encode("utf-8")
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO(body))
        if mode == "quota_403_download":
            body = json.dumps({"error": {"errors": [{"reason": "downloadQuotaExceeded"}]}}).encode("utf-8")
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO(body))
        if mode == "revoked":
            body = json.dumps({"error": {"errors": [{"reason": "insufficientPermissions"}]}}).encode("utf-8")
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO(body))
        if mode == "forbidden_generic":
            body = json.dumps({"error": {"errors": [{"reason": "appNotAuthorizedToFile"}]}}).encode("utf-8")
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO(body))
        if mode == "not_found":
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b'{"error": {"message": "File not found"}}'))
        if mode == "network_err":
            raise urllib.error.URLError("connection reset")
        if mode == "partial_401" and "/drive/v3/files/id_b" in url:
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b'{"error": {"message": "Expired"}}'))

        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        if parsed.path.endswith("/drive/v3/files") and "q" in qs:
            q_str = qs["q"][0]
            parent = q_str.split("'")[1]
            name = q_str.split("name = '")[1].split("'")[0]
            matches = list(folders.get((parent, name), []))
            if mode == "duplicate_page2" and name == "config.json":
                # P2-1: page 1 returns 1 match + nextPageToken, page 2 returns a duplicate match
                if qs.get("pageToken") == ["tok_p2"]:
                    return _FakeResp(json.dumps({"files": [{**matches[0], "id": "id_dup_p2"}]}).encode("utf-8"))
                return _FakeResp(json.dumps({"files": [matches[0]], "nextPageToken": "tok_p2"}).encode("utf-8"))
            if mode == "duplicate" and name == "config.json":
                matches = [matches[0], {**matches[0], "id": "id_dup"}]
            return _FakeResp(json.dumps({"files": matches}).encode("utf-8"))

        if "/drive/v3/files/" in parsed.path and qs.get("alt") == ["media"]:
            fid = parsed.path.rsplit("/", 1)[-1]
            payload = blobs[fid]
            cl_val = str(len(payload))
            if mode == "truncated_below_min" and fid == "id_b":
                payload = b"B" * 10
            elif mode == "truncated_above_min" and fid == "id_b":
                # P1-2: 110 bytes > min_bytes (100), but < declared 128 bytes
                payload = b"B" * 110
            return _FakeResp(payload, headers={"Content-Length": cl_val})

        raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    drive_root = tmp_path / "drive_cache"
    unrelated_caller_file = drive_root / "caller_owned_keep.txt"
    unrelated_caller_file.parent.mkdir(parents=True, exist_ok=True)
    unrelated_caller_file.write_text("keep-me", encoding="utf-8")

    specs = (
        mod.CacheFileSpec("flowhmr/config.json", 32),
        mod.CacheFileSpec("flowhmr/ckpt.bin", 100),
    )

    def _run_remote(target_root: Path, tok: str) -> tuple[str, str, BaseException | None]:
        script = mod.build_remote_drive_pull_script(
            models_folder_id="root_id",
            remote_drive_root=str(target_root),
            specs=specs,
        )
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        monkeypatch.setattr(sys, "stdin", io.StringIO(tok + "\n"))
        monkeypatch.setattr(sys, "stdout", out_buf)
        monkeypatch.setattr(sys, "stderr", err_buf)
        exc_out: BaseException | None = None
        try:
            exec(compile(script, "<remote_drive_pull>", "exec"), {"__name__": "__main__"})
        except BaseException as exc:  # noqa: BLE001
            exc_out = exc
        return out_buf.getvalue(), err_buf.getvalue(), exc_out

    # 1. Clean download into fresh target: writes files atomically, preserves unrelated caller file, never echoes token
    out1, err1, exc1 = _run_remote(drive_root, expected_token)
    assert exc1 is None, f"Unexpected failure: {exc1}"
    assert expected_token not in out1 and expected_token not in err1
    assert (drive_root / "01_models/flowhmr/config.json").read_bytes() == file_a_bytes
    assert (drive_root / "01_models/flowhmr/ckpt.bin").read_bytes() == file_b_bytes
    assert unrelated_caller_file.read_text(encoding="utf-8") == "keep-me"
    summary_line = [ln for ln in out1.splitlines() if ln.startswith(mod.STAGE_RESULT_PREFIX)][-1]
    summary = json.loads(summary_line[len(mod.STAGE_RESULT_PREFIX):])
    assert summary["bytes_transferred"] == len(file_a_bytes) + len(file_b_bytes)
    assert summary["files_downloaded"] == 2
    assert summary["files"][0]["sha256_prefix"] == hashlib.sha256(file_a_bytes).hexdigest()[:12]

    # 2. P1-1: Pre-existing caller-owned file at an allowlisted target (even < min_bytes) is NEVER overwritten
    conflict_root = tmp_path / "conflict_cache"
    existing_target = conflict_root / "01_models/flowhmr/ckpt.bin"
    existing_target.parent.mkdir(parents=True, exist_ok=True)
    existing_target.write_bytes(b"keep-me")
    out_c, err_c, exc_c = _run_remote(conflict_root, expected_token)
    assert exc_c is not None and "already exists" in str(exc_c)
    assert existing_target.read_bytes() == b"keep-me"
    assert not (conflict_root / "01_models/flowhmr/config.json").exists()

    # 3. Error cases on fresh target directories (including P1-2, P2-1, P2-3)
    for err_mode, expected_substr in (
        ("duplicate", "Ambiguous duplicate"),
        ("duplicate_page2", "Ambiguous duplicate"),
        ("not_found", "missing or inaccessible"),
        ("revoked", "authorization denied or revoked"),
        ("forbidden_generic", "request forbidden"),
        ("quota_429", "quota/rate limit"),
        ("quota_403_daily", "quota/rate limit"),
        ("quota_403_download", "quota/rate limit"),
        ("network_err", "Network/transport error"),
        ("truncated_below_min", "Truncated download"),
        ("truncated_above_min", "Truncated download"),
    ):
        state["mode"] = err_mode
        fresh_root = tmp_path / f"err_{err_mode}"
        out_e, err_e, exc_e = _run_remote(fresh_root, expected_token)
        assert exc_e is not None, f"Expected error for mode={err_mode}"
        assert expected_substr in str(exc_e), f"mode={err_mode}: {exc_e}"
        if err_mode == "forbidden_generic":
            assert "revoked" not in str(exc_e)
        assert expected_token not in out_e and expected_token not in err_e and expected_token not in str(exc_e)
        if err_mode.startswith("truncated"):
            assert not (fresh_root / "01_models/flowhmr/ckpt.bin").exists()
            assert list((fresh_root / "01_models/flowhmr").glob("*.tmp")) == []

    # 4. P2-3-R: Partial run preserves first file and avoids conflicting same-root retry advice
    state["mode"] = "partial_401"
    partial_root = tmp_path / "partial_401"
    _out_p, _err_p, exc_p = _run_remote(partial_root, expected_token)
    assert exc_p is not None and "HTTP 401" in str(exc_p)
    assert "Re-run to mint" not in str(exc_p)
    assert (partial_root / "01_models/flowhmr/config.json").read_bytes() == file_a_bytes
    assert not (partial_root / "01_models/flowhmr/ckpt.bin").exists()

    # 5. P2-3-R: Local filesystem ENOSPC at os.replace() reports local filesystem error (never network error)
    state["mode"] = "ok"
    enospc_root = tmp_path / "enospc_cache"
    monkeypatch.setattr(os, "replace", lambda *_a: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    _out_fs, _err_fs, exc_fs = _run_remote(enospc_root, expected_token)
    assert exc_fs is not None
    assert "Local filesystem error writing/publishing" in str(exc_fs)
    assert "Network/transport" not in str(exc_fs)
    assert list((enospc_root / "01_models/flowhmr").glob("*.tmp")) == []


def test_downstream_runners_and_contracts_remain_free_of_drive_credentials() -> None:
    """Issue #89 architectural invariant: zero Drive auth/API code inside model runners, schemas, or ComfyUI."""
    protected_files = [
        REPO_ROOT / "scripts/local/contract_schemas.py",
        REPO_ROOT / "scripts/local/extraction_backends.py",
        REPO_ROOT / "scripts/colab/run_flowhmr_extract.py",
        REPO_ROOT / "scripts/colab/run_gem_soma_extract.py",
        REPO_ROOT / "scripts/colab/run_comfyui_e2e_verify.py",
        REPO_ROOT / "comfyui_nodes/nodes.py",
        *sorted((REPO_ROOT / "workflows/comfyui").glob("*.json")),
    ]
    forbidden_tokens = ("impersonated_credentials", "googleapis.com/drive/v3", "BYOMOCAP_DRIVE_SA_EMAIL")
    for p in protected_files:
        text = p.read_text(encoding="utf-8")
        for needle in forbidden_tokens:
            assert needle not in text, f"Unexpected Drive credential/API symbol {needle!r} in {p}"
