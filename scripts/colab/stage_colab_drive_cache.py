#!/usr/bin/env python3
"""Prepare BYOMocap Google Drive model caches on a Colab runtime into `--drive-root`.

Supports two explicit, mutually exclusive authentication modes selected via `--auth-mode`
(or `BYOMOCAP_DRIVE_AUTH_MODE`):

1. `sa_impersonation` (default — zero repeated browser approvals, zero static SA JSON keys):
   Uses local Application Default Credentials (`gcloud auth application-default login` once)
   and official `google-auth` Service Account Impersonation to mint a short-lived read-only
   token (`drive.readonly`) for a dedicated personal Service Account granted Viewer access
   only to the `01_models/` folder at setup. Verifies actual granted scope and expiry locally
   before transfer, pipes the short-lived token strictly over `colab ssh` stdin (never
   `colab exec --env`, argv, env, or disk), and downloads only the selected backend's
   allowlisted files via pure-stdlib Google Drive v3 HTTPS into a fresh `--remote-drive-root`.
   If local authentication fails before transfer starts, exits immediately with actionable
   recovery guidance and the explicit `--auth-mode hitl_drivemount` switch command.

2. `hitl_drivemount` (explicit interactive fallback):
   Invokes native `colab drivemount` directly (browser consent required per fresh runtime)
   and verifies `--mount-drive-root` on the Colab VM.

Downstream model runners (`run_flowhmr_extract.py`, `run_gem_soma_extract.py`,
`run_comfyui_e2e_verify.py`), backend schemas, and ComfyUI workflows remain completely free
of Drive credentials and Drive API code; they consume only `effective_drive_root` via
`--drive-root`.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

_SCRIPTS_COLAB_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_COLAB_DIR))

from cache_models_to_drive import (  # noqa: E402
    FLOWHMR_CKPT_MIN_BYTES,
    FLOWHMR_URL_ITEMS,
    GEM_WEIGHT_SPECS,
    SAM3D_MIN_BYTES,
    SMPLH_MIN_BYTES,
    SOMA_ASSET_SPECS,
    SPAN_SR_SPEC,
    YOLO26M_MIN_BYTES,
    YOLOX_MIN_BYTES,
)

# --- Constants (zero bare magic numbers) ---
AUTH_MODE_SA_IMPERSONATION = "sa_impersonation"
AUTH_MODE_HITL_DRIVEMOUNT = "hitl_drivemount"
VALID_AUTH_MODES: tuple[str, ...] = (AUTH_MODE_SA_IMPERSONATION, AUTH_MODE_HITL_DRIVEMOUNT)

VALID_BACKENDS: tuple[str, ...] = ("flowhmr", "gem_soma", "all")
VALID_CHECKPOINTS: tuple[str, ...] = ("base", "rl_smooth", "both")

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
DRIVE_READONLY_SCOPE = "https://www.googleapis.com/auth/drive.readonly"
GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
DRIVE_FILES_API_BASE = "https://www.googleapis.com/drive/v3/files"

DEFAULT_REMOTE_DRIVE_ROOT = "/content/byomocap_drive_cache"
DEFAULT_MOUNT_DRIVE_ROOT = "/content/drive/MyDrive/byomocap"
DEFAULT_TOKEN_LIFETIME_S = 3600
MIN_CONFIG_TOKEN_LIFETIME_S = 300
MAX_CONFIG_TOKEN_LIFETIME_S = 3600
MIN_LIVE_TOKEN_TTL_S = 60
MAX_LIVE_TOKEN_TTL_S = 3660
MIN_TOKEN_LENGTH = 20

DEFAULT_SSH_TIMEOUT_S = 1800
DEFAULT_HTTP_TIMEOUT_S = 30
REMOTE_DOWNLOAD_TIMEOUT_S = 120
DEFAULT_MOUNT_CHECK_TIMEOUT_S = 60
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MHR_MODEL_MIN_BYTES = 100_000_000
SMALL_CONFIG_MIN_BYTES = 1
DIR_MODE_PRIVATE = 0o700
SHA256_PREFIX_LEN = 12
BYTES_PER_MIB = 1024 * 1024
MAX_ERROR_SNIPPET_CHARS = 300

HTTP_OK = 200
HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403
HTTP_NOT_FOUND = 404
HTTP_TOO_MANY_REQUESTS = 429

DRIVE_QUOTA_REASONS: tuple[str, ...] = (
    "rateLimitExceeded",
    "userRateLimitExceeded",
    "dailyLimitExceeded",
    "downloadQuotaExceeded",
    "quotaExceeded",
)
DRIVE_AUTH_DENIED_REASONS: tuple[str, ...] = (
    "insufficientPermissions",
    "insufficientFilePermissions",
    "forbidden",
    "accessDenied",
    "authError",
)

MODELS_PREFIX = "01_models/"
STAGE_RESULT_PREFIX = "BYOMOCAP_STAGE_RESULT_JSON="
RETRY_FRESH_ROOT_GUIDANCE = (
    "Cache preparation did not complete. Resolve the reported error and rerun with a fresh "
    "`--remote-drive-root`. Previously completed files have been preserved."
)


class DriveAuthError(RuntimeError):
    """Raised when local authentication/impersonation cannot start or fails before transfer."""


class PrivilegeViolationError(RuntimeError):
    """Raised fail-closed when a minted token or Drive sharing boundary violates read-only isolation."""


class DriveTransferError(RuntimeError):
    """Raised when remote Drive v3 lookup, download, destination conflict, or staging fails."""


@dataclass(frozen=True, slots=True)
class CacheFileSpec:
    """One allowlisted model-cache file relative to `<drive_root>/01_models/`."""

    rel_under_models: str
    min_bytes: int


@dataclass(frozen=True, slots=True)
class ShortLivedToken:
    """Short-lived read-only bearer token with redacted repr and monotonic expiry deadline."""

    token: str
    expires_in_s: int
    scopes: frozenset[str]
    expires_at_monotonic: float = 0.0

    def __repr__(self) -> str:
        return (
            f"ShortLivedToken(redacted, expires_in_s={self.expires_in_s}, "
            f"scopes={sorted(self.scopes)})"
        )


@dataclass(frozen=True, slots=True)
class StageConfig:
    """Explicit, orthogonal configuration for preparing a Colab `--drive-root` cache."""

    session: str
    auth_mode: str = AUTH_MODE_SA_IMPERSONATION
    backend: str = "flowhmr"
    checkpoint: str = "base"
    include_smplh: bool = True
    include_span_sr: bool = True
    service_account: str = ""
    models_folder_id: str = ""
    colab_config: str | None = None
    remote_drive_root: str = DEFAULT_REMOTE_DRIVE_ROOT
    mount_drive_root: str = DEFAULT_MOUNT_DRIVE_ROOT
    token_lifetime_s: int = DEFAULT_TOKEN_LIFETIME_S
    ssh_timeout_s: int = DEFAULT_SSH_TIMEOUT_S
    verify_unshared_file_id: str = ""

    def __post_init__(self) -> None:
        if not self.session or not self.session.strip():
            raise ValueError("--session must be a non-empty Colab session name")
        if self.auth_mode not in VALID_AUTH_MODES:
            raise ValueError(f"--auth-mode must be one of {VALID_AUTH_MODES}, got {self.auth_mode!r}")
        if self.backend not in VALID_BACKENDS:
            raise ValueError(f"--backend must be one of {VALID_BACKENDS}, got {self.backend!r}")
        if self.checkpoint not in VALID_CHECKPOINTS:
            raise ValueError(f"--checkpoint must be one of {VALID_CHECKPOINTS}, got {self.checkpoint!r}")
        if not (MIN_CONFIG_TOKEN_LIFETIME_S <= self.token_lifetime_s <= MAX_CONFIG_TOKEN_LIFETIME_S):
            raise ValueError(
                f"--token-lifetime-s must be between {MIN_CONFIG_TOKEN_LIFETIME_S} and "
                f"{MAX_CONFIG_TOKEN_LIFETIME_S}, got {self.token_lifetime_s}"
            )
        if self.ssh_timeout_s < MIN_LIVE_TOKEN_TTL_S:
            raise ValueError(f"--ssh-timeout-s must be >= {MIN_LIVE_TOKEN_TTL_S}, got {self.ssh_timeout_s}")


@dataclass(frozen=True, slots=True)
class CachePrepareResult:
    """Unified, secret-free handoff summary consumed by callers passing `--drive-root`."""

    status: str
    auth_mode: str
    manual_approvals_required: int
    effective_drive_root: str
    bytes_transferred: int
    elapsed_s: float
    files_downloaded: int
    files: tuple[dict[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "auth_mode": self.auth_mode,
            "manual_approvals_required": self.manual_approvals_required,
            "effective_drive_root": self.effective_drive_root,
            "bytes_transferred": self.bytes_transferred,
            "elapsed_s": round(self.elapsed_s, 2),
            "files_downloaded": self.files_downloaded,
            "files": list(self.files),
        }


# ---------------------------------------------------------------------------
# Component 1: Declarative Model Manifest SSOT (reuses cache_models_to_drive)
# ---------------------------------------------------------------------------
def _strip_models_prefix(rel_path: str) -> str:
    if not rel_path.startswith(MODELS_PREFIX):
        raise ValueError(f"Expected cache path under {MODELS_PREFIX!r}, got {rel_path!r}")
    return rel_path[len(MODELS_PREFIX):]


def resolve_backend_cache_specs(
    backend: str,
    *,
    checkpoint: str = "base",
    include_smplh: bool = True,
    include_span_sr: bool = True,
) -> tuple[CacheFileSpec, ...]:
    """Resolve the closed allowlist of `01_models/` files required for a backend."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}")
    if checkpoint not in VALID_CHECKPOINTS:
        raise ValueError(f"Unsupported checkpoint {checkpoint!r}; expected one of {VALID_CHECKPOINTS}")

    specs: list[CacheFileSpec] = []
    seen: set[str] = set()

    def _add(rel_under_models: str, min_bytes: int) -> None:
        if rel_under_models in seen:
            return
        seen.add(rel_under_models)
        specs.append(CacheFileSpec(rel_under_models=rel_under_models, min_bytes=min_bytes))

    if include_span_sr:
        _, span_rel, span_min = SPAN_SR_SPEC
        _add(_strip_models_prefix(span_rel), span_min)

    if backend in ("flowhmr", "all"):
        if include_smplh:
            _add("body_models/smplh/neutral/model.npz", SMPLH_MIN_BYTES)
        for _url, rel, min_b in FLOWHMR_URL_ITEMS:
            stripped = _strip_models_prefix(rel)
            if not include_span_sr and stripped == _strip_models_prefix(SPAN_SR_SPEC[1]):
                continue
            _add(stripped, min_b)
        _add("flowhmr/ckpts/yolo26m/yolo26m.pt", YOLO26M_MIN_BYTES)
        _add("flowhmr/ckpts/sam-3d-body-dinov3/model.ckpt", SAM3D_MIN_BYTES)
        _add("flowhmr/ckpts/sam-3d-body-dinov3/model_config.yaml", SMALL_CONFIG_MIN_BYTES)
        _add("flowhmr/ckpts/sam-3d-body-dinov3/assets/mhr_model.pt", MHR_MODEL_MIN_BYTES)
        _add("flowhmr/checkpoints/config.json", SMALL_CONFIG_MIN_BYTES)

        variants: list[str] = []
        if checkpoint in ("base", "both"):
            variants.append("flowhmr_base")
        if checkpoint in ("rl_smooth", "both"):
            variants.append("flowhmr_latest")
        for variant in variants:
            _add(f"flowhmr/checkpoints/{variant}/config.yml", SMALL_CONFIG_MIN_BYTES)
            _add(f"flowhmr/checkpoints/{variant}/{variant}.ckpt", FLOWHMR_CKPT_MIN_BYTES)

    if backend in ("gem_soma", "all"):
        for fname, min_b in GEM_WEIGHT_SPECS:
            _add(f"gem_soma/weights/{fname}", min_b)
        _add("gem_soma/weights/yolox_humanart.onnx", YOLOX_MIN_BYTES)
        for fname, min_b in SOMA_ASSET_SPECS:
            _add(f"gem_soma/soma_v0.3.3/{fname}", min_b)

    return tuple(specs)


# ---------------------------------------------------------------------------
# Component 2: Local Keyless SA Impersonation & Pre-Transfer Scope Verification
# ---------------------------------------------------------------------------
def _hitl_switch_hint(session: str, colab_config: str | None) -> str:
    cfg_part = f" --colab-config {colab_config}" if colab_config else ""
    return (
        f"To proceed immediately with interactive browser consent instead, re-run with:\n"
        f"  python3 scripts/colab/stage_colab_drive_cache.py --session {session}{cfg_part} "
        f"--auth-mode {AUTH_MODE_HITL_DRIVEMOUNT}"
    )


def _http_get_json_with_bearer(
    url: str,
    token: str,
    *,
    timeout_s: int = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, object]]:
    """Send an authenticated GET request using Authorization header (never query params)."""
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = {"raw": body[:MAX_ERROR_SNIPPET_CHARS]}
        return exc.code, payload


def verify_readonly_token_before_transfer(
    token: str,
    *,
    expected_ttl_s: int | None = None,
    http_get_fn: Callable[[str, str], tuple[int, dict[str, object]]] = _http_get_json_with_bearer,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> ShortLivedToken:
    """Verify actual granted scopes and remaining expiry locally before sending any token to a VM."""
    if not token or len(token) < MIN_TOKEN_LENGTH:
        raise DriveAuthError("Minted access token is empty or unexpectedly short.")

    try:
        status, payload = http_get_fn(GOOGLE_TOKENINFO_URL, token)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DriveAuthError(
            f"Pre-transfer tokeninfo network error ({type(exc).__name__}). "
            "Check network connectivity and retry."
        ) from None

    if status != HTTP_OK:
        raise DriveAuthError(
            f"Pre-transfer tokeninfo verification failed (HTTP {status}). "
            "Re-authenticate local ADC (`gcloud auth application-default login`) or check network connectivity."
        )

    granted_scopes = frozenset(str(payload.get("scope", "")).split())
    if granted_scopes != frozenset({DRIVE_READONLY_SCOPE}):
        raise PrivilegeViolationError(
            f"Refusing to transfer token: expected exact scope {{{DRIVE_READONLY_SCOPE}}}, "
            f"got {sorted(granted_scopes)}. Never send write-capable or overly broad tokens to a Colab VM."
        )

    raw_expires = payload.get("expires_in")
    try:
        expires_in_s = int(str(raw_expires))
    except (TypeError, ValueError) as exc:
        raise DriveAuthError(f"tokeninfo returned invalid expires_in={raw_expires!r}") from exc

    if not (MIN_LIVE_TOKEN_TTL_S <= expires_in_s <= MAX_LIVE_TOKEN_TTL_S):
        raise DriveAuthError(
            f"Refusing to transfer token with out-of-bounds expires_in={expires_in_s}s "
            f"(expected {MIN_LIVE_TOKEN_TTL_S}..{MAX_LIVE_TOKEN_TTL_S}s)."
        )
    if expected_ttl_s is not None and expected_ttl_s < MIN_LIVE_TOKEN_TTL_S:
        raise DriveAuthError(f"Minted token expiry is too short ({expected_ttl_s}s).")

    effective_ttl = min(expires_in_s, expected_ttl_s) if expected_ttl_s is not None else expires_in_s
    return ShortLivedToken(
        token=token,
        expires_in_s=effective_ttl,
        scopes=granted_scopes,
        expires_at_monotonic=monotonic_fn() + effective_ttl,
    )


def verify_unshared_file_denied(
    token: ShortLivedToken,
    unshared_file_id: str,
    *,
    http_get_fn: Callable[[str, str], tuple[int, dict[str, object]]] = _http_get_json_with_bearer,
) -> None:
    """One-time setup boundary check: confirm an unshared private file returns HTTP 404."""
    url = f"{DRIVE_FILES_API_BASE}/{unshared_file_id}?fields=id,name"
    try:
        status, _payload = http_get_fn(url, token.token)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DriveTransferError(
            f"Setup read-boundary check could not reach Google Drive ({type(exc).__name__}); "
            "check network connectivity and retry."
        ) from None

    if status == HTTP_NOT_FOUND:
        return
    if status == HTTP_OK:
        raise PrivilegeViolationError(
            f"Setup read-boundary check failed: unshared file {unshared_file_id!r} was readable (HTTP 200). "
            "Check Google Drive sharing permissions on the dedicated service account."
        )
    raise DriveTransferError(
        f"Setup read-boundary check did not complete cleanly for {unshared_file_id!r} (HTTP {status}). "
        "Verify Drive API quota, authorization, or transient service status and retry."
    )


def mint_readonly_drive_token(
    service_account: str,
    *,
    lifetime_s: int = DEFAULT_TOKEN_LIFETIME_S,
    http_get_fn: Callable[[str, str], tuple[int, dict[str, object]]] = _http_get_json_with_bearer,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> ShortLivedToken:
    """Mint a short-lived read-only Drive token via keyless ADC + Service Account Impersonation."""
    if not service_account or "@" not in service_account:
        raise DriveAuthError(
            "Missing or invalid --service-account (or BYOMOCAP_DRIVE_SA_EMAIL). "
            "Provide your dedicated read-only GCP Service Account email."
        )

    try:
        import google.auth
        from google.auth import impersonated_credentials
        from google.auth.transport.requests import Request
    except ImportError as exc:
        raise DriveAuthError(
            "Missing `google-auth` / `requests` for keyless Service Account Impersonation. "
            "Run with `uv run --with google-auth --with requests python3 scripts/colab/stage_colab_drive_cache.py ...`."
        ) from exc

    try:
        source_creds, _project_id = google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE])
        target_creds = impersonated_credentials.Credentials(
            source_credentials=source_creds,
            target_principal=service_account,
            target_scopes=[DRIVE_READONLY_SCOPE],
            lifetime=lifetime_s,
        )
        target_creds.refresh(Request())
    except Exception as exc:
        # Omit raw exception text/response body because RefreshError can embed raw IAM JSON including accessToken.
        raise DriveAuthError(
            f"Keyless Service Account Impersonation failed for {service_account} ({type(exc).__name__}). "
            "Verify `gcloud auth application-default login`, quota project (`set-quota-project`), "
            "`iamcredentials.googleapis.com`, and `roles/iam.serviceAccountTokenCreator` on the service account."
        ) from None

    token = str(target_creds.token or "")
    ttl_s: int | None = None
    if target_creds.expiry is not None:
        expiry_utc = target_creds.expiry
        if expiry_utc.tzinfo is None:
            expiry_utc = expiry_utc.replace(tzinfo=datetime.timezone.utc)
        ttl_s = int((expiry_utc - datetime.datetime.now(datetime.timezone.utc)).total_seconds())

    return verify_readonly_token_before_transfer(
        token,
        expected_ttl_s=ttl_s,
        http_get_fn=http_get_fn,
        monotonic_fn=monotonic_fn,
    )


# ---------------------------------------------------------------------------
# Component 3: Non-Logged Colab SSH Transport & Pure-Stdlib Remote Drive Puller
# ---------------------------------------------------------------------------
def build_colab_base_cmd(colab_config: str | None) -> list[str]:
    cmd = ["colab"]
    if colab_config:
        cmd.extend(["--config", colab_config])
    return cmd


def build_remote_drive_pull_script(
    *,
    models_folder_id: str,
    remote_drive_root: str,
    specs: Sequence[CacheFileSpec],
) -> str:
    """Build a self-contained pure-stdlib Python script executed on Colab via `colab ssh`.

    Security & integrity contract:
    - Reads the short-lived bearer token strictly from line 1 of `stdin` (never argv/env/disk).
    - Never echoes the token to stdout/stderr or writes it to files.
    - Stages into a fresh destination; refuses to overwrite any pre-existing target file so
      caller-owned files remain untouched.
    - Follows Drive `nextPageToken` pagination and fails closed on duplicate Drive filenames.
    - Verifies received bytes against declared Drive metadata `size`, HTTP `Content-Length`,
      and `min_bytes` before atomic publication (`os.replace`).
    - Reports HTTP 404 as missing or inaccessible and parses structured Drive error reasons
      before truncating display text.
    """
    serialized_specs = [[spec.rel_under_models, spec.min_bytes] for spec in specs]
    lines = [
        "import hashlib, json, os, pathlib, sys, tempfile, time, urllib.error, urllib.parse, urllib.request",
        "token = sys.stdin.readline().strip()",
        "if not token:",
        "    raise SystemExit('ERROR: empty bearer token on stdin')",
        f"root_id = {models_folder_id!r}",
        f"drive_root = pathlib.Path({remote_drive_root!r})",
        f"specs = {serialized_specs!r}",
        f"CHUNK = {DOWNLOAD_CHUNK_BYTES}",
        f"HTTP_TIMEOUT = {DEFAULT_HTTP_TIMEOUT_S}",
        f"DL_TIMEOUT = {REMOTE_DOWNLOAD_TIMEOUT_S}",
        f"SHA_LEN = {SHA256_PREFIX_LEN}",
        f"MAX_SNIPPET = {MAX_ERROR_SNIPPET_CHARS}",
        f"QUOTA_REASONS = {set(DRIVE_QUOTA_REASONS)!r}",
        f"AUTH_DENIED_REASONS = {set(DRIVE_AUTH_DENIED_REASONS)!r}",
        f"RESULT_PREFIX = {STAGE_RESULT_PREFIX!r}",
        "headers = {'Authorization': f'Bearer {token}'}",
        "folder_cache = {}",
        "def _classify_http(exc, ctx):",
        "    code = exc.code",
        "    raw_body = exc.read().decode('utf-8', 'replace')",
        "    reasons = set()",
        "    try:",
        "        err_obj = json.loads(raw_body).get('error', {})",
        "        for item in err_obj.get('errors', []):",
        "            if isinstance(item, dict) and item.get('reason'):",
        "                reasons.add(str(item['reason']))",
        "    except Exception:",
        "        pass",
        "    snippet = raw_body[:MAX_SNIPPET]",
        f"    if code == {HTTP_NOT_FOUND}:",
        "        return RuntimeError(f'Drive resource missing or inaccessible (HTTP 404) for {ctx}. Verify folder/file exists and Viewer sharing on 01_models.')",
        f"    if code == {HTTP_TOO_MANY_REQUESTS} or (reasons & QUOTA_REASONS):",
        "        return RuntimeError(f'Google Drive API quota/rate limit error (HTTP {code}, reasons={sorted(reasons)}) for {ctx}: {snippet}')",
        f"    if code == {HTTP_UNAUTHORIZED}:",
        "        return RuntimeError(f'Google Drive authorization expired or invalid (HTTP 401) for {ctx}.')",
        f"    if code == {HTTP_FORBIDDEN}:",
        "        if reasons & AUTH_DENIED_REASONS:",
        "            return RuntimeError(f'Google Drive authorization denied or revoked (HTTP 403, reasons={sorted(reasons)}) for {ctx}. Verify Viewer sharing and impersonation credentials.')",
        "        return RuntimeError(f'Google Drive request forbidden (HTTP 403, reasons={sorted(reasons)}) for {ctx}: {snippet}')",
        "    return RuntimeError(f'Google Drive API error (HTTP {code}) for {ctx}: {snippet}')",
        "def _list_unique_child(parent_id, name, rel_ctx):",
        "    key = (parent_id, name)",
        "    if key in folder_cache:",
        "        return folder_cache[key]",
        "    safe = name.replace('\\\\', '\\\\\\\\').replace(\"'\", \"\\\\'\")",
        "    q = urllib.parse.quote(f\"'{parent_id}' in parents and name = '{safe}' and trashed = false\")",
        "    matches = []",
        "    page_token = None",
        "    while True:",
        f"        url = f'{DRIVE_FILES_API_BASE}?q={{q}}&fields=nextPageToken,files(id,name,mimeType,size)&pageSize=10'",
        "        if page_token:",
        "            url += '&pageToken=' + urllib.parse.quote(page_token)",
        "        req = urllib.request.Request(url, headers=headers)",
        "        try:",
        "            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:",
        "                page = json.loads(r.read().decode('utf-8'))",
        "        except urllib.error.HTTPError as exc:",
        "            raise _classify_http(exc, rel_ctx) from None",
        "        except (urllib.error.URLError, TimeoutError, OSError) as exc:",
        "            raise RuntimeError(f'Network/transport error querying Drive for {rel_ctx} ({type(exc).__name__}).') from None",
        "        matches.extend(page.get('files', []))",
        "        if len(matches) > 1:",
        "            raise RuntimeError(f'Ambiguous duplicate Drive entries ({len(matches)} matches) for {rel_ctx}; remove duplicate files in Google Drive.')",
        "        page_token = page.get('nextPageToken')",
        "        if not page_token:",
        "            break",
        "    if len(matches) == 0:",
        "        raise RuntimeError(f'Drive resource missing or inaccessible (0 matches) for {rel_ctx}. Verify the file exists under 01_models and is shared with the service account.')",
        "    folder_cache[key] = matches[0]",
        "    return matches[0]",
        "# Refuse to overwrite pre-existing caller-owned targets before starting downloads.",
        "for rel_under_models, _min_bytes in specs:",
        "    dst_check = drive_root / '01_models' / rel_under_models",
        "    if dst_check.exists() or dst_check.is_symlink():",
        "        raise RuntimeError(f'Destination path already exists: {dst_check}. Pass a fresh --remote-drive-root so existing files are not overwritten.')",
        "t_all = time.monotonic()",
        "total_bytes = 0",
        "downloaded = 0",
        "records = []",
        "for rel_under_models, min_bytes in specs:",
        "    dst = drive_root / '01_models' / rel_under_models",
        "    parts = rel_under_models.split('/')",
        "    cur_id = root_id",
        "    meta = None",
        "    for i, part in enumerate(parts):",
        "        meta = _list_unique_child(cur_id, part, '01_models/' + '/'.join(parts[:i + 1]))",
        "        cur_id = meta['id']",
        "    meta_size = int(meta['size']) if (meta and meta.get('size') is not None) else None",
        "    dst.parent.mkdir(parents=True, exist_ok=True)",
        "    fd, tmp_name = tempfile.mkstemp(prefix='.byomocap_dl_', suffix='.tmp', dir=str(dst.parent))",
        "    os.close(fd)",
        "    tmp_path = pathlib.Path(tmp_name)",
        "    h = hashlib.sha256()",
        "    nbytes = 0",
        "    t_file = time.monotonic()",
        f"    dl_url = f'{DRIVE_FILES_API_BASE}/{{cur_id}}?alt=media'",
        "    req = urllib.request.Request(dl_url, headers=headers)",
        "    try:",
        "        try:",
        "            out_f = tmp_path.open('wb')",
        "        except OSError as exc:",
        "            raise RuntimeError(f'Local filesystem error writing/publishing 01_models/{rel_under_models} ({type(exc).__name__}).') from None",
        "        try:",
        "            with out_f as f:",
        "                with urllib.request.urlopen(req, timeout=DL_TIMEOUT) as r:",
        "                    cl_hdr = r.headers.get('Content-Length') if r.headers is not None else None",
        "                    content_length = int(cl_hdr) if (cl_hdr is not None and str(cl_hdr).isdigit()) else None",
        "                    while True:",
        "                        chunk = r.read(CHUNK)",
        "                        if not chunk:",
        "                            break",
        "                        try:",
        "                            f.write(chunk)",
        "                        except OSError as exc:",
        "                            raise RuntimeError(f'Local filesystem error writing/publishing 01_models/{rel_under_models} ({type(exc).__name__}).') from None",
        "                        h.update(chunk)",
        "                        nbytes += len(chunk)",
        "        except urllib.error.HTTPError as exc:",
        "            raise _classify_http(exc, f'01_models/{rel_under_models}') from None",
        "        except (urllib.error.URLError, TimeoutError, OSError) as exc:",
        "            raise RuntimeError(f'Network/transport error downloading 01_models/{rel_under_models} ({type(exc).__name__}).') from None",
        "        if meta_size is not None and nbytes != meta_size:",
        "            raise RuntimeError(f'Truncated download for 01_models/{rel_under_models}: received {nbytes} bytes, expected {meta_size} bytes from Drive metadata')",
        "        if content_length is not None and nbytes != content_length:",
        "            raise RuntimeError(f'Truncated download for 01_models/{rel_under_models}: received {nbytes} bytes, expected {content_length} bytes from HTTP Content-Length')",
        "        if nbytes < min_bytes:",
        "            raise RuntimeError(f'Downloaded 01_models/{rel_under_models} too small ({nbytes} bytes < {min_bytes} min_bytes)')",
        "        if dst.exists() or dst.is_symlink():",
        "            raise RuntimeError(f'Destination path already exists: {dst}. Pass a fresh --remote-drive-root so existing files are not overwritten.')",
        "        try:",
        "            os.replace(tmp_path, dst)",
        "        except OSError as exc:",
        "            raise RuntimeError(f'Local filesystem error writing/publishing 01_models/{rel_under_models} ({type(exc).__name__}).') from None",
        "    finally:",
        "        tmp_path.unlink(missing_ok=True)",
        "    dt_file = time.monotonic() - t_file",
        "    total_bytes += nbytes",
        "    downloaded += 1",
        "    records.append({'rel_path': f'01_models/{rel_under_models}', 'bytes': nbytes, 'status': 'downloaded', 'sha256_prefix': h.hexdigest()[:SHA_LEN]})",
        "    print(f'[STAGE-OK] 01_models/{rel_under_models} ({nbytes} bytes in {dt_file:.2f}s, sha256={h.hexdigest()[:SHA_LEN]})', flush=True)",
        "summary = {'bytes_transferred': total_bytes, 'elapsed_s': round(time.monotonic() - t_all, 2), 'files_downloaded': downloaded, 'files': records}",
        "print(RESULT_PREFIX + json.dumps(summary), flush=True)",
    ]
    return "\n".join(lines)


def stage_files_via_colab_ssh(
    config: StageConfig,
    token: ShortLivedToken,
    specs: Sequence[CacheFileSpec],
    *,
    subprocess_run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> CachePrepareResult:
    """Transfer short-lived read-only token via ephemeral `colab ssh` stdin and stage files."""
    if not config.models_folder_id.strip():
        raise DriveAuthError("Missing --models-folder-id (or BYOMOCAP_DRIVE_MODELS_FOLDER_ID).")

    if token.expires_at_monotonic > 0.0:
        remaining_s = token.expires_at_monotonic - monotonic_fn()
        if remaining_s < MIN_LIVE_TOKEN_TTL_S:
            raise DriveAuthError(
                f"Short-lived Drive token has insufficient remaining validity ({max(0, int(remaining_s))}s); "
                "re-run to mint a fresh short-lived token."
            )

    remote_script = build_remote_drive_pull_script(
        models_folder_id=config.models_folder_id.strip(),
        remote_drive_root=config.remote_drive_root,
        specs=specs,
    )

    t0 = monotonic_fn()
    with tempfile.TemporaryDirectory(prefix="byomocap_colab_ssh_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        os.chmod(tmp_path, DIR_MODE_PRIVATE)
        ssh_key = tmp_path / "ephemeral_ed25519"
        kg = subprocess_run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(ssh_key), "-q"],
            capture_output=True,
            text=True,
            check=False,
        )
        if kg.returncode != 0:
            raise DriveTransferError(f"Failed to generate ephemeral SSH key: {kg.stderr.strip()}")

        cmd = [
            *build_colab_base_cmd(config.colab_config),
            "ssh",
            "-s",
            config.session,
            "-i",
            str(ssh_key),
            "--",
            "python3",
            "-c",
            remote_script,
        ]
        try:
            proc = subprocess_run(
                cmd,
                input=(token.token + "\n").encode("ascii"),
                capture_output=True,
                timeout=config.ssh_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise DriveTransferError(
                f"Remote Drive v3 staging over `colab ssh` timed out after {config.ssh_timeout_s}s. "
                "Retry against a fresh --remote-drive-root or increase --ssh-timeout-s."
            ) from None

    stdout = proc.stdout.decode("utf-8", "replace") if isinstance(proc.stdout, (bytes, bytearray)) else str(proc.stdout)
    stderr = proc.stderr.decode("utf-8", "replace") if isinstance(proc.stderr, (bytes, bytearray)) else str(proc.stderr)

    # Guard against accidental token echo in stdout/stderr
    if token.token in stdout or token.token in stderr:
        raise DriveTransferError("SECURITY FAILURE: bearer token appeared in command output; aborting.")

    if proc.returncode != 0:
        err_msg = (stderr.strip() or stdout.strip() or f"exit code {proc.returncode}")
        raise DriveTransferError(
            f"Remote Drive v3 staging failed (exit {proc.returncode}): {err_msg}\n"
            f"{RETRY_FRESH_ROOT_GUIDANCE}\n"
            + _hitl_switch_hint(config.session, config.colab_config)
        )

    parsed_summary: dict[str, object] | None = None
    for line in stdout.splitlines():
        if line.startswith(STAGE_RESULT_PREFIX):
            parsed_summary = json.loads(line[len(STAGE_RESULT_PREFIX):])
        else:
            print(line, flush=True)

    if parsed_summary is None:
        raise DriveTransferError("Remote Drive v3 staging exited 0 without emitting a result summary.")

    elapsed_s = monotonic_fn() - t0
    return CachePrepareResult(
        status="ok",
        auth_mode=AUTH_MODE_SA_IMPERSONATION,
        manual_approvals_required=0,
        effective_drive_root=config.remote_drive_root,
        bytes_transferred=int(parsed_summary.get("bytes_transferred", 0)),
        elapsed_s=elapsed_s,
        files_downloaded=int(parsed_summary.get("files_downloaded", 0)),
        files=tuple(parsed_summary.get("files", ())),
    )


def mount_via_colab_hitl(
    config: StageConfig,
    *,
    subprocess_run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> CachePrepareResult:
    """Explicit HITL mode: invoke native `colab drivemount` and verify `--mount-drive-root`."""
    t0 = time.monotonic()
    mount_cmd = [*build_colab_base_cmd(config.colab_config), "drivemount", "-s", config.session]
    proc = subprocess_run(mount_cmd, check=False)
    if proc.returncode != 0:
        raise DriveTransferError(f"Interactive `colab drivemount` failed with exit code {proc.returncode}.")

    # Verify the target Drive root directory exists on the mounted VM
    with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="byomocap_mount_chk_", delete=False, encoding="utf-8") as f:
        check_script = Path(f.name)
        f.write(
            "import os, sys\n"
            f"p = {config.mount_drive_root!r}\n"
            "if not os.path.isdir(p):\n"
            "    print(f'MISSING_MOUNT_DIR:{p}', file=sys.stderr)\n"
            "    sys.exit(1)\n"
            "print(f'MOUNT_DIR_OK:{p}')\n"
        )
    try:
        chk_cmd = [
            *build_colab_base_cmd(config.colab_config),
            "exec",
            "-s",
            config.session,
            "-f",
            str(check_script),
            "--timeout",
            str(DEFAULT_MOUNT_CHECK_TIMEOUT_S),
        ]
        try:
            chk = subprocess_run(chk_cmd, capture_output=True, text=True, timeout=DEFAULT_MOUNT_CHECK_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            raise DriveTransferError(
                f"Timed out checking mounted directory {config.mount_drive_root!r} after {DEFAULT_MOUNT_CHECK_TIMEOUT_S}s."
            ) from None
    finally:
        check_script.unlink(missing_ok=True)

    if chk.returncode != 0:
        detail = (chk.stderr or chk.stdout or "").strip()
        raise DriveTransferError(
            f"Google Drive mounted, but expected cache directory {config.mount_drive_root!r} "
            f"was not found on Colab VM ({detail}). Create it or pass `--mount-drive-root`."
        )

    return CachePrepareResult(
        status="ok",
        auth_mode=AUTH_MODE_HITL_DRIVEMOUNT,
        manual_approvals_required=1,
        effective_drive_root=config.mount_drive_root,
        bytes_transferred=0,
        elapsed_s=time.monotonic() - t0,
        files_downloaded=0,
        files=(),
    )


# ---------------------------------------------------------------------------
# Component 4: Linear Top-Level Orchestrator (No Mid-Flight Auth Switching)
# ---------------------------------------------------------------------------
def prepare_colab_drive_cache(
    config: StageConfig,
    *,
    mint_token_fn: Callable[[str, int], ShortLivedToken] | None = None,
    verify_unshared_fn: Callable[[ShortLivedToken, str], None] | None = None,
    stage_fn: Callable[[StageConfig, ShortLivedToken, Sequence[CacheFileSpec]], CachePrepareResult] | None = None,
    hitl_mount_fn: Callable[[StageConfig], CachePrepareResult] | None = None,
) -> CachePrepareResult:
    """Prepare `--drive-root` on Colab using the explicitly selected `--auth-mode`."""
    if config.auth_mode == AUTH_MODE_HITL_DRIVEMOUNT:
        mount_impl = hitl_mount_fn or mount_via_colab_hitl
        return mount_impl(config)

    # Default: keyless Service Account Impersonation (fail immediately before transfer on auth error)
    hint = _hitl_switch_hint(config.session, config.colab_config)
    if not config.service_account.strip() or not config.models_folder_id.strip():
        raise DriveAuthError(
            "Keyless Service Account Impersonation requires both --service-account "
            "(or BYOMOCAP_DRIVE_SA_EMAIL) and --models-folder-id (or BYOMOCAP_DRIVE_MODELS_FOLDER_ID).\n"
            + hint
        )

    mint_impl = mint_token_fn or (
        lambda sa, life: mint_readonly_drive_token(sa, lifetime_s=life)
    )
    try:
        token = mint_impl(config.service_account.strip(), config.token_lifetime_s)
    except PrivilegeViolationError:
        raise
    except DriveAuthError as exc:
        raise DriveAuthError(f"{exc}\n{hint}") from None
    except Exception as exc:
        # Omit raw exception text to prevent accidental credential disclosure in stderr.
        raise DriveAuthError(
            f"Keyless Service Account Impersonation failed before transfer ({type(exc).__name__}).\n{hint}"
        ) from None

    if config.verify_unshared_file_id.strip():
        verify_impl = verify_unshared_fn or verify_unshared_file_denied
        verify_impl(token, config.verify_unshared_file_id.strip())

    specs = resolve_backend_cache_specs(
        config.backend,
        checkpoint=config.checkpoint,
        include_smplh=config.include_smplh,
        include_span_sr=config.include_span_sr,
    )
    stage_impl = stage_fn or stage_files_via_colab_ssh
    return stage_impl(config, token, specs)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Prepare BYOMocap Google Drive model caches on a Colab runtime into `--drive-root` "
            "(default: keyless Service Account Impersonation; optional manual HITL `colab drivemount`)."
        )
    )
    ap.add_argument(
        "--session",
        "-s",
        default=os.environ.get("BYOMOCAP_COLAB_SESSION", ""),
        help="Target Colab session name (or BYOMOCAP_COLAB_SESSION)",
    )
    ap.add_argument(
        "--colab-config",
        default=os.environ.get("BYOMOCAP_COLAB_CONFIG") or None,
        help="Optional `--config` path passed to `colab` CLI (or BYOMOCAP_COLAB_CONFIG)",
    )
    ap.add_argument(
        "--auth-mode",
        default=os.environ.get("BYOMOCAP_DRIVE_AUTH_MODE", AUTH_MODE_SA_IMPERSONATION),
        choices=VALID_AUTH_MODES,
        help=(
            "Authentication mode: `sa_impersonation` (default, zero repeated browser approvals) "
            "or `hitl_drivemount` (manual interactive `colab drivemount`)."
        ),
    )
    ap.add_argument(
        "--backend",
        default="flowhmr",
        choices=VALID_BACKENDS,
        help="Model family to stage under 01_models/ (default: flowhmr)",
    )
    ap.add_argument(
        "--checkpoint",
        default="base",
        choices=VALID_CHECKPOINTS,
        help="FlowHMR checkpoint variant(s) to stage when backend is flowhmr or all (default: base)",
    )
    ap.add_argument(
        "--skip-smplh",
        action="store_true",
        help="Skip staging body_models/smplh/neutral/model.npz (use when supplying --smplh-npz separately)",
    )
    ap.add_argument(
        "--skip-span-sr",
        action="store_true",
        help="Skip staging upscale_models/2xNomosUni_span_multijpg_ldl.safetensors",
    )
    ap.add_argument(
        "--service-account",
        default=os.environ.get("BYOMOCAP_DRIVE_SA_EMAIL", ""),
        help="Dedicated read-only GCP Service Account email (or BYOMOCAP_DRIVE_SA_EMAIL)",
    )
    ap.add_argument(
        "--models-folder-id",
        default=os.environ.get("BYOMOCAP_DRIVE_MODELS_FOLDER_ID", ""),
        help="Google Drive folder ID of `01_models/` (or BYOMOCAP_DRIVE_MODELS_FOLDER_ID)",
    )
    ap.add_argument(
        "--remote-drive-root",
        default=os.environ.get("BYOMOCAP_REMOTE_DRIVE_ROOT", DEFAULT_REMOTE_DRIVE_ROOT),
        help=f"Fresh target `--drive-root` directory on Colab VM for `sa_impersonation` (default: {DEFAULT_REMOTE_DRIVE_ROOT})",
    )
    ap.add_argument(
        "--mount-drive-root",
        default=os.environ.get("BYOMOCAP_MOUNT_DRIVE_ROOT", DEFAULT_MOUNT_DRIVE_ROOT),
        help=f"Expected mounted `--drive-root` directory for `hitl_drivemount` (default: {DEFAULT_MOUNT_DRIVE_ROOT})",
    )
    ap.add_argument(
        "--token-lifetime-s",
        type=int,
        default=DEFAULT_TOKEN_LIFETIME_S,
        help=f"Short-lived impersonated token lifetime in seconds ({MIN_CONFIG_TOKEN_LIFETIME_S}..{MAX_CONFIG_TOKEN_LIFETIME_S})",
    )
    ap.add_argument(
        "--ssh-timeout-s",
        type=int,
        default=DEFAULT_SSH_TIMEOUT_S,
        help=f"Timeout in seconds for remote staging over `colab ssh` (default: {DEFAULT_SSH_TIMEOUT_S})",
    )
    ap.add_argument(
        "--verify-unshared-file-id",
        default="",
        help="Optional setup check: verify this unshared Drive file ID returns HTTP 404 before staging",
    )
    ap.add_argument(
        "--json-out",
        default="",
        help="Optional local path to write the secret-free CachePrepareResult JSON summary",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = StageConfig(
        session=args.session,
        auth_mode=args.auth_mode,
        backend=args.backend,
        checkpoint=args.checkpoint,
        include_smplh=not args.skip_smplh,
        include_span_sr=not args.skip_span_sr,
        service_account=args.service_account,
        models_folder_id=args.models_folder_id,
        colab_config=args.colab_config,
        remote_drive_root=args.remote_drive_root,
        mount_drive_root=args.mount_drive_root,
        token_lifetime_s=args.token_lifetime_s,
        ssh_timeout_s=args.ssh_timeout_s,
        verify_unshared_file_id=args.verify_unshared_file_id,
    )
    try:
        result = prepare_colab_drive_cache(config)
    except (DriveAuthError, PrivilegeViolationError, DriveTransferError) as exc:
        print(f"[DRIVE-STAGE-ERROR] {exc}", file=sys.stderr, flush=True)
        return 1

    payload = result.to_dict()
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"[DRIVE-STAGE-OK] auth_mode={result.auth_mode} effective_drive_root={result.effective_drive_root} "
        f"bytes={result.bytes_transferred} ({result.bytes_transferred / BYTES_PER_MIB:.2f} MiB) "
        f"elapsed_s={result.elapsed_s:.2f} downloaded={result.files_downloaded} "
        f"manual_approvals={result.manual_approvals_required}",
        flush=True,
    )
    print(json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
