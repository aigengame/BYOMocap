"""Pluggable Domain 2 3D Motion Extraction Backend Registry for BYOMocap.

Mirrors the `StrategyRegistry` pattern in `retarget_strategies.py`:
  - Tier 1 (Config): Select `extraction.backend` in YAML or `--backend <name>` on CLI.
  - Tier 2 (Plugin): Pass `--plugin path/to/my_extractor.py` exposing `register(registry)`.
  - Tier 3 (Compliance Guard): `--commercial-only` rejects any backend whose `license_tier`
    is not `"commercial_clean"`, preventing accidental non-commercial SMPL/MANO leakage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Protocol, runtime_checkable

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import contract_schemas as cs  # noqa: E402
from motion_contract import VALID_LICENSE_TIERS, load_canonical_motion  # noqa: E402

VALID_CAMERA_MODES = cs.VALID_CAMERA_MODES
GEM_SOMA_NATIVE_FPS = 30.0  # Native operating frame rate of NVIDIA GEM-X (GEM-SOMA)
PLUGIN_HASH_HEX_LEN = 12  # Short SHA-256 hex digest length for unique dynamic plugin module names

_DEFAULT_FLOWHMR_OPTS = cs.FlowHMRWiLoROptions()
_DEFAULT_GEM_SOMA_OPTS = cs.GemSomaOptions()
_DEFAULT_WILOR_CFG = cs.WiLoRHandsConfig()


def _parse_strict_bool(value: Any, *, key: str, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise ValueError(f"Expected boolean for extraction option `{key}`, got {type(value).__name__}: {value!r}")


@dataclass(frozen=True)
class BackendCapabilities:
    """Declarative metadata describing an extraction backend's contract and compliance tier."""

    name: str
    display_name: str
    license_tier: str  # "commercial_clean" | "research_noncommercial"
    source_skeleton: str  # e.g. "somaskel77", "smplh", "mhr"
    includes_native_hands: bool
    supports_static_camera: bool
    summary: str
    upstream_license_notes: str
    native_fps: float | None = None  # None = preserves input FPS; e.g. 30.0 for GEM-SOMA

    def __post_init__(self) -> None:
        if self.license_tier not in VALID_LICENSE_TIERS:
            raise ValueError(
                f"Backend {self.name!r} has invalid license_tier={self.license_tier!r}; "
                f"expected one of {sorted(VALID_LICENSE_TIERS)}."
            )


@dataclass
class ExtractionRequest:
    """Normalized request passed into any `ExtractionBackend.extract()` implementation."""

    video_path: Path
    out_dir: Path
    tag: str = "clip"
    camera_mode: str = "static"
    python_exe: str = ""
    work_dir: str = ""
    config_path: str = ""
    extra_options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractionResult:
    """Standardized output artifact bundle produced by every `ExtractionBackend`."""

    backend: str
    license_tier: str
    canonical_npz: Path
    native_sidecar_path: Path | None = None
    meta_json_path: Path | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ExtractionBackend(Protocol):
    """Protocol implemented by all built-in and third-party Domain 2 extractors."""

    capabilities: BackendCapabilities

    def build_commands(self, request: ExtractionRequest) -> list[list[str]]:
        """Return the ordered CLI commands required to execute extraction."""
        ...

    def extract(self, request: ExtractionRequest, *, dry_run: bool = False) -> ExtractionResult:
        """Execute extraction and emit a validated `CanonicalMotion v3` NPZ."""
        ...


def _resolve_python(python_exe: str) -> str:
    return python_exe.strip() if python_exe and python_exe.strip() else sys.executable


def _run_subprocess(cmd: list[str], *, label: str) -> None:
    print(f"[{label}] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


class FlowHMRWiLoRBackend:
    """Research-default SMPL-H + WiLoR-mini (MANO) extraction backend."""

    capabilities = BackendCapabilities(
        name="flowhmr_wilor",
        display_name="FlowHMR + WiLoR-mini (SMPL-H + MANO)",
        license_tier="research_noncommercial",
        source_skeleton="smplh",
        includes_native_hands=False,
        supports_static_camera=True,
        summary="FlowHMR body recovery + WiLoR-mini 1280/ROI hand tracking + circular-mean fusion.",
        upstream_license_notes=(
            "Non-commercial research default: requires AMASS SMPL-H (Max Planck NC), "
            "WiLoR-mini (CC-BY-NC-ND 4.0) + MANO (Max Planck NC), and YOLO26m (AGPL-3.0)."
        ),
    )

    def _artifact_paths(self, req: ExtractionRequest) -> dict[str, Path]:
        od = req.out_dir.resolve()
        use_latest = _parse_strict_bool(
            req.extra_options.get("use_latest"),
            key="use_latest",
            default=_DEFAULT_FLOWHMR_OPTS.use_latest,
        )
        body_variant = "latest" if use_latest else "base"
        return {
            "flowhmr_dir": od / "flowhmr",
            "body_fk_npz": od / "flowhmr" / f"{req.tag}_flowhmr_{body_variant}_static_fk.npz",
            "wilor_npz": od / "wilor" / f"{req.tag}_wilor.npz",
            "wilor_qc": od / "wilor" / f"{req.tag}_wilor_qc.png",
            "fused_npz": od / f"{req.tag}_flowhmr_wilor_fullbody.npz",
            "meta_json": od / "flowhmr" / f"{req.tag}_flowhmr_meta.json",
        }

    def build_commands(self, request: ExtractionRequest) -> list[list[str]]:
        if request.camera_mode != "static":
            raise ValueError(
                f"Backend 'flowhmr_wilor' only supports camera_mode='static' (got {request.camera_mode!r}); "
                "`run_flowhmr_extract.py` executes FlowHMR in static-camera mode."
            )
        py = _resolve_python(request.python_exe)
        paths = self._artifact_paths(request)
        opts = request.extra_options
        also_latest = _parse_strict_bool(
            opts.get("also_latest"),
            key="also_latest",
            default=_DEFAULT_FLOWHMR_OPTS.also_latest,
        )
        use_latest = _parse_strict_bool(
            opts.get("use_latest"),
            key="use_latest",
            default=_DEFAULT_FLOWHMR_OPTS.use_latest,
        )

        cmd_body = [
            py,
            str(REPO_ROOT / "scripts/colab/run_flowhmr_extract.py"),
            "--video", str(request.video_path.resolve()),
            "--tag", request.tag,
            "--out-dir", str(paths["flowhmr_dir"]),
        ]
        if request.work_dir:
            cmd_body.extend(["--work-dir", request.work_dir])
        if also_latest or use_latest:
            cmd_body.append("--also-latest")
        if opts.get("smplh_npz"):
            cmd_body.extend(["--smplh-npz", str(opts["smplh_npz"])])
        if opts.get("drive_root"):
            cmd_body.extend(["--drive-root", str(opts["drive_root"])])

        cmd_hands = [
            py,
            str(REPO_ROOT / "scripts/local/extract_wilor_hands.py"),
            "--video", str(request.video_path.resolve()),
            "--gvhmr-npz", str(paths["body_fk_npz"]),
            "--out-npz", str(paths["wilor_npz"]),
            "--out-qc", str(paths["wilor_qc"]),
        ]
        if request.config_path:
            cmd_hands.extend(["--config", request.config_path])
        # Only forward CLI overrides when explicitly specified in extra_options (or when no --config is given)
        # so `--config`'s `wilor_hands:` section is never silently clobbered.
        if "det_imgsz" in opts:
            cmd_hands.extend(["--det-imgsz", str(opts["det_imgsz"])])
        elif not request.config_path:
            cmd_hands.extend(["--det-imgsz", str(_DEFAULT_WILOR_CFG.det_imgsz)])
        if "det_imgsz_max" in opts:
            cmd_hands.extend(["--det-imgsz-max", str(int(opts["det_imgsz_max"]))])
        elif not request.config_path:
            cmd_hands.extend(["--det-imgsz-max", str(_DEFAULT_WILOR_CFG.det_imgsz_max)])
        if "wrist_roi" in opts:
            cmd_hands.extend(["--wrist-roi", str(opts["wrist_roi"])])
        elif not request.config_path:
            cmd_hands.extend(["--wrist-roi", _DEFAULT_WILOR_CFG.wrist_roi])

        cmd_fuse = [
            py,
            str(REPO_ROOT / "scripts/local/fuse_body_hands.py"),
            "--body-npz", str(paths["body_fk_npz"]),
            "--hands-npz", str(paths["wilor_npz"]),
            "--out-npz", str(paths["fused_npz"]),
        ]
        return [cmd_body, cmd_hands, cmd_fuse]

    def extract(self, request: ExtractionRequest, *, dry_run: bool = False) -> ExtractionResult:
        paths = self._artifact_paths(request)
        cmds = self.build_commands(request)
        if not dry_run:
            paths["flowhmr_dir"].mkdir(parents=True, exist_ok=True)
            paths["wilor_npz"].parent.mkdir(parents=True, exist_ok=True)
            for idx, cmd in enumerate(cmds, start=1):
                _run_subprocess(cmd, label=f"flowhmr_wilor:{idx}/{len(cmds)}")
            load_canonical_motion(paths["fused_npz"])

        metrics: dict[str, Any] = {}
        if not dry_run and paths["meta_json"].is_file():
            metrics = json.loads(paths["meta_json"].read_text(encoding="utf-8"))

        return ExtractionResult(
            backend=self.capabilities.name,
            license_tier=self.capabilities.license_tier,
            canonical_npz=paths["fused_npz"],
            native_sidecar_path=paths["body_fk_npz"],
            meta_json_path=paths["meta_json"],
            metrics=metrics,
        )


class GemSomaBackend:
    """Commercial-clean NVIDIA GEM-X (`GEM-SOMA`, 77-joint SOMA) extraction backend."""

    capabilities = BackendCapabilities(
        name="gem_soma",
        display_name="NVIDIA GEM-X (GEM-SOMA 77-Joint Whole-Body)",
        license_tier="commercial_clean",
        source_skeleton="somaskel77",
        includes_native_hands=True,
        supports_static_camera=True,
        summary=(
            "Temporal whole-body 3D motion recovery on NVIDIA SOMA-77 "
            "(body + hands, --camera-mode static, optional Contact/IK postprocessing)."
        ),
        upstream_license_notes=(
            "Conditional commercial-clean SMPL-free stack (zero SMPL-H, MANO, or AGPL): "
            "NVlabs/GEM-X (Apache-2.0 + OpenMDW-1.1/MIT/BSD-3/Meta SAM License notices), "
            "SOMA-X 0.3.3 (Apache-2.0), nvidia/GEM-X & ViTPose77 weights (NVIDIA Open Model License), "
            "DINOv3 backbone (Meta DINOv3 License), and YOLOX-X HumanArt detector (Apache-2.0). "
            "Commercial use is permitted subject to respective upstream terms/notices."
        ),
        native_fps=GEM_SOMA_NATIVE_FPS,
    )

    def _artifact_paths(self, req: ExtractionRequest) -> dict[str, Path]:
        od = req.out_dir.resolve()
        return {
            "out_dir": od,
            "canonical_npz": od / f"{req.tag}_gem_soma_canonical_v3.npz",
            "raw_sidecar": od / f"{req.tag}_gem_soma_raw.npz",
            "meta_json": od / f"{req.tag}_gem_soma_meta.json",
        }

    def build_commands(self, request: ExtractionRequest) -> list[list[str]]:
        if request.camera_mode not in VALID_CAMERA_MODES:
            raise ValueError(
                f"Unsupported camera_mode={request.camera_mode!r}; expected one of {sorted(VALID_CAMERA_MODES)}."
            )
        py = _resolve_python(request.python_exe)
        paths = self._artifact_paths(request)
        opts = request.extra_options
        postprocess = _parse_strict_bool(
            opts.get("postprocess"),
            key="postprocess",
            default=_DEFAULT_GEM_SOMA_OPTS.postprocess,
        )

        runner = REPO_ROOT / "scripts/colab/run_gem_soma_extract.py"
        cmd = [
            py,
            str(runner),
            "--video", str(request.video_path.resolve()),
            "--tag", request.tag,
            "--camera-mode", request.camera_mode,
            "--out-dir", str(paths["out_dir"]),
        ]
        if request.work_dir:
            cmd.extend(["--work-dir", request.work_dir])
        if opts.get("drive_root"):
            cmd.extend(["--drive-root", str(opts["drive_root"])])
        if opts.get("remote"):
            cmd.extend(["--remote", str(opts["remote"])])
        if opts.get("rclone_conf"):
            cmd.extend(["--rclone-conf", str(opts["rclone_conf"])])
        if opts.get("soma_assets"):
            cmd.extend(["--soma-assets", str(opts["soma_assets"])])
        if opts.get("gem_config"):
            cmd.extend(["--gem-config", str(opts["gem_config"])])
        cmd.append("--postprocess" if postprocess else "--no-postprocess")
        if opts.get("device"):
            cmd.extend(["--device", str(opts["device"])])
        return [cmd]

    def extract(self, request: ExtractionRequest, *, dry_run: bool = False) -> ExtractionResult:
        runner = REPO_ROOT / "scripts/colab/run_gem_soma_extract.py"
        paths = self._artifact_paths(request)
        cmds = self.build_commands(request)
        if not dry_run:
            if not runner.is_file():
                raise NotImplementedError(
                    "GEM-SOMA GPU runner (`scripts/colab/run_gem_soma_extract.py`) is scheduled in Issue #32 PR 2. "
                    "Use `--dry-run` to inspect the command contract or convert pre-extracted SOMA-77 outputs via "
                    "`motion_contract.soma77_to_canonical_v3()`."
                )
            paths["out_dir"].mkdir(parents=True, exist_ok=True)
            for cmd in cmds:
                _run_subprocess(cmd, label="gem_soma")
            load_canonical_motion(paths["canonical_npz"])

        metrics: dict[str, Any] = {}
        if not dry_run and paths["meta_json"].is_file():
            metrics = json.loads(paths["meta_json"].read_text(encoding="utf-8"))

        return ExtractionResult(
            backend=self.capabilities.name,
            license_tier=self.capabilities.license_tier,
            canonical_npz=paths["canonical_npz"],
            native_sidecar_path=paths["raw_sidecar"],
            meta_json_path=paths["meta_json"],
            metrics=metrics,
        )


class ExtractionBackendRegistry:
    """Registry for built-in and `--plugin` Domain 2 extraction backends."""

    def __init__(self) -> None:
        self._backends: dict[str, ExtractionBackend] = {}
        self._loaded_plugins: set[Path] = set()

    def register_backend(self, backend: ExtractionBackend, *, overwrite: bool = False) -> None:
        if not isinstance(backend, ExtractionBackend):
            raise TypeError(f"Expected an ExtractionBackend instance, got {type(backend).__name__}.")
        name = backend.capabilities.name.strip()
        if not name:
            raise ValueError("Backend name must be non-empty.")
        if name in self._backends and not overwrite:
            raise ValueError(f"Extraction backend {name!r} is already registered.")
        self._backends[name] = backend

    def get(self, name: str, *, commercial_only: bool = False) -> ExtractionBackend:
        key = name.strip()
        if key not in self._backends:
            avail = ", ".join(sorted(self._backends))
            raise KeyError(f"Unknown extraction backend {name!r}. Available backends: [{avail}]")
        backend = self._backends[key]
        if commercial_only and backend.capabilities.license_tier != "commercial_clean":
            raise PermissionError(
                f"Backend {key!r} has license_tier={backend.capabilities.license_tier!r}, which is blocked "
                f"under --commercial-only. {backend.capabilities.upstream_license_notes}"
            )
        return backend

    def list_backends(self, *, commercial_only: bool = False) -> list[BackendCapabilities]:
        caps = [b.capabilities for b in self._backends.values()]
        if commercial_only:
            caps = [c for c in caps if c.license_tier == "commercial_clean"]
        return sorted(caps, key=lambda c: c.name)

    def load_plugin(self, plugin_path: str | Path) -> Path:
        """Load a third-party extractor plugin `.py` exposing `register(registry)` safely and idempotently."""
        p = Path(plugin_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Extractor plugin not found: {p}")
        if p in self._loaded_plugins:
            return p
        local_dir = str(SCRIPT_DIR)
        if local_dir not in sys.path:
            sys.path.insert(0, local_dir)
        digest = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:PLUGIN_HASH_HEX_LEN]
        mod_name = f"byomocap_extractor_plugin_{p.stem}_{digest}"
        spec = importlib.util.spec_from_file_location(mod_name, str(p))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load plugin spec from {p}")
        mod = importlib.util.module_from_spec(spec)
        # Register before exec_module so @dataclass + `from __future__ import annotations` resolves cleanly.
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
            register_fn: Callable[[ExtractionBackendRegistry], Any] | None = getattr(mod, "register", None)
            if not callable(register_fn):
                raise AttributeError(f"Extractor plugin {p} must define a callable `register(registry)` function.")
            register_fn(self)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
        self._loaded_plugins.add(p)
        return p


def create_default_registry() -> ExtractionBackendRegistry:
    """Create the default registry containing built-in Domain 2 extractors."""
    reg = ExtractionBackendRegistry()
    reg.register_backend(FlowHMRWiLoRBackend())
    reg.register_backend(GemSomaBackend())
    return reg


def load_extractor_plugin(plugin_path: str | Path, registry: ExtractionBackendRegistry) -> Path:
    """Convenience wrapper delegating to `registry.load_plugin(plugin_path)`."""
    return registry.load_plugin(plugin_path)
