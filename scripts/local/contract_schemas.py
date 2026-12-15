"""BYOMocap — Pure-Python Stdlib Contract Schemas (`contract_schemas.py`).

Single Source of Truth (SSOT) for BYOMocap declarative data contracts, implemented purely
with Python 3.10+ stdlib frozen `@dataclass(frozen=True, slots=True)` types (zero `bpy`,
zero `numpy`, zero `yaml`, zero third-party packages — runs identically in CI, local CLI,
Colab, and Blender 5.2 LTS embedded Python).

Slice 1 contracts (1:1 wire parity for `BYORig`-emitted `RigProfile` JSON payloads,
merged in `aigengame/BYORig` PR #40; intentional consumer defaults: `EngineContract.animations_importer`
defaults to `"animation_library"`, `RigProfile` relaxes empty-string metadata defaults for partial
profiles, and `WeaponSpec` models the `RigProfile` wire schema without `RigSpec`-only `rest_head`/`rest_tail`):
  - `WeaponSpec` (zero hardcoded weapon-instance defaults; `rail_bounds_y` validation &
    `Decimal` `ROUND_DOWN` derivation; `compute_grip_local_y_bounds`)
  - `EngineContract` (downstream engine Pure-LBS & importer handoff metadata)
  - `RigProfile` (frozen target rig contract with `MappingProxyType` mappings, consumer
    `from_dict`/`from_json_file` deserializers, and optional `finger_bones`)

Slice 2 contracts (Domain 2 extraction, WiLoR hands & weapon-prior policy SSOT):
  - `FlowHMRWiLoROptions`, `GemSomaOptions`, `ExtractionConfig` (locked 1:1 to `pipeline.example.yaml` `extraction:`)
  - `WiLoRHandsConfig` (locked 1:1 to `pipeline.example.yaml` `wilor_hands:`)
  - `WeaponPriorConfig` (centralizes `extract_weapon_prior.py` CLI/function policy defaults)
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from decimal import Decimal, InvalidOperation, ROUND_DOWN
import json
import math
import ntpath
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any

# ---------------------------------------------------------------------------
# Shared Contract Policy Constants & Canonical Bone Topology (SSOT)
# ---------------------------------------------------------------------------

DEFAULT_PURE_LBS_MAX_WEIGHTS = 4  # Standard glTF 2.0 4-bone Pure-LBS influence cap
DEFAULT_WEAPON_RAIL_SLIDE_RATIO = 0.45  # Category-2 policy default when rail_bounds_y is omitted (BYORig parity)
MAX_WEAPON_RAIL_SLIDE_RATIO = 0.50  # Maximum symmetric rail half-span ratio (cannot exceed weapon half-length)
WEAPON_RAIL_DERIVED_QUANT = Decimal("0.0001")  # Floor-quantization step (0.1 mm) for ratio-derived rail_bounds_y
WEAPON_RAIL_LOCAL_DECIMALS = 6  # Rounding precision for rest-offset-compensated LOCAL LIMIT_LOCATION Y bounds
WEAPON_RAIL_SPAN_EPS_M = 1e-6  # Float tolerance when checking rail_bounds_y span <= length_m

DEFAULT_WEAPON_SOCKET = "DEF-weapon_root"
DEFAULT_WEAPON_PARENT_BONE = "DEF-spine.001"
DEFAULT_CTRL_WEAPON_BONE = "CTRL-weapon"
DEFAULT_MCH_GRIP_R_BONE = "MCH-grip.R"
DEFAULT_MCH_GRIP_L_BONE = "MCH-grip.L"

DEFAULT_BODY_CTRL_PREFIX = "CTRL-"
DEFAULT_FINGER_CTRL_PREFIX = "CTRL-"
DEFAULT_DEF_PREFIX = "DEF-"

# Domain 2 CanonicalMotion, Extraction & Prior Policy Constants (SSOT)
CANONICAL_MOTION_SCHEMA_VERSION = "3.0"
VALID_LICENSE_TIERS: frozenset[str] = frozenset({"commercial_clean", "research_noncommercial"})
VALID_CAMERA_MODES: frozenset[str] = frozenset({"static", "dynamic"})
VALID_WRIST_ROI_MODES: frozenset[str] = frozenset({"off", "fallback", "always"})
VALID_DET_IMGSZ_AUTO_SPECS: frozenset[str] = frozenset({"auto", "adaptive", "native"})
VALID_WEAPON_PRIOR_FACING_MODES: tuple[str, ...] = ("left", "right")
VALID_WEAPON_PRIOR_INIT_SIGNS: tuple[str, ...] = ("forward", "backward")

# Recognized top-level YAML sections in `configs/pipeline.example.yaml`
PIPELINE_CONFIG_SECTIONS: frozenset[str] = frozenset(
    {
        "drive_cache",
        "orchestrator",
        "video_generation",
        "super_resolution",
        "extraction",
        "body_mocap",
        "wilor_hands",
        "retarget",
    }
)

# Shared Domain 2 numerical / plumbing constants (single SSOT across Domain 2 modules)
NUM_FINGERS = 5  # Per-hand finger curl channel count: [thumb, index, middle, ring, pinky]
FINGER_CURL_OFFSET_DEG = 15.0  # Resting two-joint bend offset (deg) mapped to curl = 0.0
FINGER_CURL_SPAN_DEG = 145.0  # Full-flexion two-joint bend span (deg) mapped to curl = 1.0
MAX_SMOOTH_TAU_S = 2.0  # Upper safety cap (seconds) on physical temporal smoothing time constants
FPS_PROBE_MIN = 1.0  # Minimum plausible container FPS accepted by video header probes
FPS_PROBE_MAX = 240.0  # Maximum plausible container FPS accepted by video header probes
PLUGIN_HASH_HEX_LEN = 12  # Short SHA-256 hex digest length for unique dynamic plugin module names

DEFAULT_EXTRACTION_BACKEND = "flowhmr_wilor"
DEFAULT_CAMERA_MODE = "static"
DEFAULT_GEM_SOMA_DEVICE = "cuda"

DEFAULT_WILOR_DET_IMGSZ = "auto"
DEFAULT_WILOR_DET_IMGSZ_MIN = 640
DEFAULT_WILOR_DET_IMGSZ_MAX = 1280
DEFAULT_WILOR_DET_IMGSZ_SCALE = 1.0
DEFAULT_WILOR_DET_CONF = 0.22
DEFAULT_WILOR_VALID_CONF = 0.20
DEFAULT_WILOR_PNP_CONF_MIN = 0.35
DEFAULT_WILOR_PNP_ERR_RATIO = 0.020
DEFAULT_WILOR_WRIST_ROI = "fallback"
DEFAULT_WILOR_ROI_TRIGGER_CONF = 0.35
DEFAULT_WILOR_ROI_SIZE_RATIO = 0.24
DEFAULT_WILOR_ROI_MIN_PX = 256
DEFAULT_WILOR_ROI_MAX_PX = 480
DEFAULT_WILOR_ROI_DET_CONF = 0.15
DEFAULT_WILOR_ROI_ALLOW_HANDEDNESS_OVERRIDE = True
DEFAULT_WILOR_ROI_DIRECT_VIT_FALLBACK = False

DEFAULT_WEAPON_PRIOR_TRACKER = "color_line"
DEFAULT_WEAPON_PRIOR_FACING = "left"
DEFAULT_WEAPON_PRIOR_INIT_SIGN = "forward"
DEFAULT_WEAPON_PRIOR_FPS = 24.0
DEFAULT_WEAPON_PRIOR_SMOOTH_TAU_S = 0.04
DEFAULT_WEAPON_PRIOR_MAX_TAU_S = MAX_SMOOTH_TAU_S
DEFAULT_WEAPON_PRIOR_PITCH_OFFSET_DEG = 0.0
DEFAULT_WEAPON_PRIOR_DOWNSAMPLE = 2
DEFAULT_WEAPON_PRIOR_MIN_CONF = 0.15
DEFAULT_WEAPON_PRIOR_MIN_DETECT_RATIO = 0.25
DEFAULT_WEAPON_PRIOR_SEED = 42

# Canonical `def_bones` keys whose underlying bone stem differs from the lookup alias
DEF_BONE_CANONICAL_STEMS: Mapping[str, str] = MappingProxyType({"chest": "spine.002"})

# Geometry fields that belong exclusively to an armed (`enabled=True`) WeaponSpec
WEAPON_SPEC_ARMED_GEOMETRY_KEYS: frozenset[str] = frozenset(
    {
        "length_m",
        "grip_radius_m",
        "grip_l_rest_offset_y",
        "rail_bounds_y",
        "rail_slide_ratio",
    }
)

# Fixed 22-joint canonical humanoid topology (parent-before-child order, matching BYORig & CanonicalMotion v3)
CANONICAL_JOINT_NAMES: tuple[str, ...] = (
    "hips",
    "spine.001",
    "spine.002",
    "spine.003",
    "neck",
    "head",
    "clavicle.L",
    "upper_arm.L",
    "forearm.L",
    "hand.L",
    "clavicle.R",
    "upper_arm.R",
    "forearm.R",
    "hand.R",
    "thigh.L",
    "shin.L",
    "foot.L",
    "toe.L",
    "thigh.R",
    "shin.R",
    "foot.R",
    "toe.R",
)

# ---------------------------------------------------------------------------
# Shared Primitive Validators
# ---------------------------------------------------------------------------


def validate_finite_float(val: Any, field_name: str, *, positive: bool = False) -> float:
    """Validate that `val` is a finite non-boolean numeric value (optionally strictly positive)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        qualifier = "positive " if positive else ""
        raise ValueError(f"{field_name} must be a finite {qualifier}number, got {val!r}")
    out = float(val)
    if not math.isfinite(out) or (positive and out <= 0.0):
        qualifier = "positive " if positive else ""
        raise ValueError(f"{field_name} must be a finite {qualifier}number, got {val!r}")
    return out


def validate_non_negative_float(val: Any, field_name: str) -> float:
    """Validate that `val` is a finite non-boolean float >= 0.0."""
    out = validate_finite_float(val, field_name)
    if out < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0.0, got {out}.")
    return out


def validate_unit_interval(val: Any, field_name: str) -> float:
    """Validate that `val` is a finite non-boolean float in `[0.0, 1.0]`."""
    out = validate_finite_float(val, field_name)
    if not (0.0 <= out <= 1.0):
        raise ValueError(f"{field_name} must lie in [0.0, 1.0], got {out}.")
    return out


def validate_int(val: Any, field_name: str, *, min_value: int | None = None) -> int:
    """Validate that `val` is a non-boolean integer (optionally >= `min_value`)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{field_name} must be an integer, got {val!r}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{field_name} must be an integer >= {min_value}, got {val!r}")
    return int(val)


def validate_vec2_finite(val: Any, field_name: str) -> tuple[float, float]:
    """Validate that `val` is a 2-element sequence of finite non-boolean floats."""
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"{field_name} must be a 2-element sequence of finite numbers, got {val!r}")
    return (
        validate_finite_float(val[0], f"{field_name}[0]"),
        validate_finite_float(val[1], f"{field_name}[1]"),
    )


def validate_vec3_finite(val: Any, field_name: str) -> tuple[float, float, float]:
    """Validate that `val` is a 3-element sequence of finite non-boolean floats."""
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{field_name} must be a 3-element [x, y, z] sequence of finite numbers, got {val!r}")
    return (
        validate_finite_float(val[0], f"{field_name}[0]"),
        validate_finite_float(val[1], f"{field_name}[1]"),
        validate_finite_float(val[2], f"{field_name}[2]"),
    )


def validate_single_segment_filename(val: Any, field_name: str) -> str:
    """Validate a clean single-segment filename without directory traversal."""
    if not isinstance(val, str):
        raise ValueError(f"{field_name} must be a string filename, got {val!r}")
    s = val.strip()
    if not s:
        raise ValueError(f"{field_name} must be a non-empty filename.")
    if (
        os.path.isabs(s)
        or ntpath.splitdrive(s)[0]
        or ":" in s
        or "/" in s
        or "\\" in s
        or s in (".", "..")
        or Path(s).name != s
    ):
        raise ValueError(f"{field_name} must be a single-segment filename (no path separators), got {val!r}")
    return s


def compute_grip_local_y_bounds(
    rail_bounds_y: Sequence[float],
    rest_offset_y: float = 0.0,
) -> tuple[float, float]:
    """Compute `(min_y, max_y)` for a grip anchor's `LOCAL` `LIMIT_LOCATION` constraint."""
    rail_min_m, rail_max_m = validate_vec2_finite(rail_bounds_y, "rail_bounds_y")
    if not (rail_min_m < rail_max_m):
        raise ValueError(f"rail_bounds_y must satisfy min_m < max_m, got [{rail_min_m}, {rail_max_m}].")
    clean_off = validate_finite_float(rest_offset_y, "rest_offset_y")
    lo = round(rail_min_m - clean_off, WEAPON_RAIL_LOCAL_DECIMALS)
    hi = round(rail_max_m - clean_off, WEAPON_RAIL_LOCAL_DECIMALS)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(
            f"Computed LOCAL Y bounds overflowed float range: [{lo}, {hi}] for rail_bounds_y={rail_bounds_y!r}, "
            f"rest_offset_y={clean_off!r}."
        )
    return lo, hi


def _field_names(cls: type) -> frozenset[str]:
    return frozenset(f.name for f in fields(cls))


def _check_unknown_keys(raw: Mapping[str, Any], valid: frozenset[str], label: str, source: str = "") -> None:
    unknown = sorted(set(raw.keys()) - valid)
    if unknown:
        ctx = f" in {source}" if source else ""
        raise ValueError(f"Unknown {label} key(s){ctx}: {unknown}")


def _freeze_str_map(
    val: Any,
    field_name: str,
    *,
    require_non_empty_keys: bool = True,
    require_non_empty_values: bool = False,
    strip_values: bool = False,
    source: str = "",
) -> Mapping[str, str] | None:
    if val is None:
        return None
    ctx = f" in {source}" if source else ""
    if not isinstance(val, Mapping):
        raise ValueError(f"{field_name}{ctx} must be a dict, got {type(val).__name__}.")
    clean: dict[str, str] = {}
    for k, v in val.items():
        if not isinstance(k, str) or (require_non_empty_keys and not k.strip()):
            raise ValueError(f"{field_name}{ctx} keys must be non-empty strings, got {k!r}.")
        if not isinstance(v, str):
            raise ValueError(f"{field_name}[{k!r}]{ctx} must be a string, got {v!r}.")
        val_out = v.strip() if strip_values else v
        if require_non_empty_values and not val_out.strip():
            raise ValueError(f"{field_name}[{k!r}]{ctx} must be a non-empty string, got {v!r}.")
        clean[k] = val_out
    return MappingProxyType(clean)


def _resolve_weapon_bone_name(raw: Mapping[str, Any], key: str, default: str, *, source: str = "") -> str:
    if key not in raw:
        return default
    val = raw[key]
    ctx = f" in {source}" if source else ""
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"weapon_spec.{key}{ctx} must be a non-empty string, got {val!r}")
    return val.strip()


# ---------------------------------------------------------------------------
# Cross-Repo Handoff Contracts (1:1 Wire Parity for BYORig-Emitted RigProfiles)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WeaponSpec:
    """Authoritative `RigProfile.weapon_spec` contract (zero hardcoded weapon-instance defaults)."""

    enabled: bool = False
    weapon_socket: str = DEFAULT_WEAPON_SOCKET
    parent_bone: str = DEFAULT_WEAPON_PARENT_BONE
    length_m: float | None = None
    grip_radius_m: float | None = None
    grip_l_rest_offset_y: float | None = None
    rail_bounds_y: tuple[float, float] | None = None
    ctrl_weapon_bone: str = DEFAULT_CTRL_WEAPON_BONE
    mch_grip_r_bone: str = DEFAULT_MCH_GRIP_R_BONE
    mch_grip_l_bone: str = DEFAULT_MCH_GRIP_L_BONE

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"weapon_spec.enabled must be a boolean, got {self.enabled!r}")
        if not self.enabled:
            return
        for bk in ("weapon_socket", "parent_bone", "ctrl_weapon_bone", "mch_grip_r_bone", "mch_grip_l_bone"):
            bv = getattr(self, bk)
            if not isinstance(bv, str) or not bv.strip():
                raise ValueError(f"weapon_spec.{bk} must be a non-empty string, got {bv!r}")
        length_m = validate_finite_float(self.length_m, "weapon_spec.length_m", positive=True)
        validate_finite_float(self.grip_radius_m, "weapon_spec.grip_radius_m", positive=True)
        grip_l_off = validate_finite_float(self.grip_l_rest_offset_y, "weapon_spec.grip_l_rest_offset_y")
        if self.rail_bounds_y is None:
            raise ValueError("Armed WeaponSpec requires resolved rail_bounds_y.")
        min_m, max_m = validate_vec2_finite(self.rail_bounds_y, "weapon_spec.rail_bounds_y")
        if not (min_m < max_m):
            raise ValueError(f"weapon_spec.rail_bounds_y must satisfy min_m < max_m, got [{min_m}, {max_m}].")
        span = max_m - min_m
        if not math.isfinite(span) or span > length_m + WEAPON_RAIL_SPAN_EPS_M:
            raise ValueError(
                f"weapon_spec.rail_bounds_y span ({span} m) exceeds weapon_spec.length_m ({length_m} m)."
            )
        if not (min_m <= 0.0 <= max_m):
            raise ValueError(
                f"weapon_spec.rail_bounds_y [{min_m}, {max_m}] must contain right-grip rest origin 0.0."
            )
        if not (min_m <= grip_l_off <= max_m):
            raise ValueError(
                f"weapon_spec.grip_l_rest_offset_y ({grip_l_off}) must lie within rail_bounds_y [{min_m}, {max_m}]."
            )

    @property
    def half_length_m(self) -> float:
        if not self.enabled or self.length_m is None:
            raise ValueError("WeaponSpec is disabled or missing length_m.")
        return self.length_m * 0.5

    def grip_local_y_bounds(self, rest_offset_y: float = 0.0) -> tuple[float, float]:
        if not self.enabled or self.rail_bounds_y is None:
            raise ValueError("WeaponSpec is disabled or missing rail_bounds_y.")
        return compute_grip_local_y_bounds(self.rail_bounds_y, rest_offset_y)

    @classmethod
    def validate_raw_dict(cls, raw: Any, *, source: str = "") -> dict[str, Any]:
        """Validate `weapon_spec` is a mapping and reject legacy `weapon_bone` fail-closed."""
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"weapon_spec{ctx} must be a dict, got {type(raw).__name__}.")
        if "weapon_bone" in raw:
            raise ValueError(
                f"Legacy key 'weapon_spec.weapon_bone'{ctx} is no longer supported; use 'weapon_spec.weapon_socket'."
            )
        return dict(raw)

    @classmethod
    def resolve_rail_bounds(cls, raw: Any, *, source: str = "") -> tuple[float, float]:
        """Resolve `(rail_min_m, rail_max_m)` in `CTRL-weapon` space from an armed `weapon_spec` mapping."""
        ws = cls.validate_raw_dict(raw, source=source)
        ctx = f" in {source}" if source else ""
        if "length_m" not in ws or ws["length_m"] is None:
            raise ValueError(f"Missing required field 'weapon_spec.length_m'{ctx} when weapon_spec.enabled is true.")
        if "grip_l_rest_offset_y" not in ws or ws["grip_l_rest_offset_y"] is None:
            raise ValueError(
                f"Missing required field 'weapon_spec.grip_l_rest_offset_y'{ctx} when weapon_spec.enabled is true."
            )
        length_m = validate_finite_float(ws["length_m"], f"weapon_spec.length_m{ctx}", positive=True)
        grip_l_off = validate_finite_float(ws["grip_l_rest_offset_y"], f"weapon_spec.grip_l_rest_offset_y{ctx}")
        has_bounds = "rail_bounds_y" in ws
        has_ratio = "rail_slide_ratio" in ws
        if has_bounds and has_ratio:
            raise ValueError(
                f"weapon_spec{ctx} cannot specify both 'rail_bounds_y' and 'rail_slide_ratio'; provide at most one."
            )
        if has_bounds:
            min_m, max_m = validate_vec2_finite(ws["rail_bounds_y"], f"weapon_spec.rail_bounds_y{ctx}")
        else:
            if has_ratio:
                ratio = validate_finite_float(
                    ws["rail_slide_ratio"], f"weapon_spec.rail_slide_ratio{ctx}", positive=True
                )
                if ratio > MAX_WEAPON_RAIL_SLIDE_RATIO:
                    raise ValueError(
                        f"weapon_spec.rail_slide_ratio{ctx} must lie in (0.0, {MAX_WEAPON_RAIL_SLIDE_RATIO}], got {ratio}."
                    )
            else:
                ratio = DEFAULT_WEAPON_RAIL_SLIDE_RATIO
            try:
                half = float(
                    (Decimal(str(length_m)) * Decimal(str(ratio))).quantize(
                        WEAPON_RAIL_DERIVED_QUANT, rounding=ROUND_DOWN
                    )
                )
            except InvalidOperation:
                half = length_m * ratio
            min_m, max_m = -half, +half

        if not (min_m < max_m):
            raise ValueError(f"weapon_spec.rail_bounds_y{ctx} must satisfy min_m < max_m, got [{min_m}, {max_m}].")
        span = max_m - min_m
        if not math.isfinite(span) or span > length_m + WEAPON_RAIL_SPAN_EPS_M:
            raise ValueError(
                f"weapon_spec.rail_bounds_y{ctx} span ({span} m) exceeds weapon_spec.length_m ({length_m} m)."
            )
        if not (min_m <= 0.0 <= max_m):
            raise ValueError(
                f"weapon_spec.rail_bounds_y{ctx} [{min_m}, {max_m}] must contain right-grip rest origin 0.0."
            )
        if not (min_m <= grip_l_off <= max_m):
            raise ValueError(
                f"weapon_spec.grip_l_rest_offset_y{ctx} ({grip_l_off}) must lie within rail_bounds_y [{min_m}, {max_m}]."
            )
        return min_m, max_m

    @classmethod
    def from_dict(cls, raw: Any, *, default_enabled: bool = False, source: str = "") -> WeaponSpec:
        ws = cls.validate_raw_dict(raw, source=source)
        allowed = _field_names(cls) | {"rail_slide_ratio"}
        _check_unknown_keys(ws, allowed, "weapon_spec", source)
        ctx = f" in {source}" if source else ""
        if "enabled" in ws:
            enabled_raw = ws["enabled"]
            if not isinstance(enabled_raw, bool):
                raise ValueError(f"weapon_spec.enabled{ctx} must be a boolean, got {enabled_raw!r}")
            enabled = enabled_raw
        else:
            if ws and not default_enabled:
                raise ValueError(
                    f"weapon_spec{ctx} omits 'enabled' while specifying {sorted(ws.keys())}; "
                    "set 'enabled': true or false explicitly."
                )
            enabled = bool(default_enabled)
        if not enabled:
            bad_geom = sorted(k for k in WEAPON_SPEC_ARMED_GEOMETRY_KEYS if k in ws and ws[k] is not None)
            if bad_geom:
                raise ValueError(
                    f"weapon_spec{ctx} has enabled=false but specifies armed geometry key(s) {bad_geom}; "
                    "remove them or set 'enabled': true."
                )
            return cls(enabled=False)

        for req_k in ("length_m", "grip_radius_m", "grip_l_rest_offset_y"):
            if req_k not in ws or ws[req_k] is None:
                raise ValueError(f"Missing required field 'weapon_spec.{req_k}'{ctx} when weapon_spec.enabled is true.")
        length_m = validate_finite_float(ws["length_m"], f"weapon_spec.length_m{ctx}", positive=True)
        grip_radius_m = validate_finite_float(ws["grip_radius_m"], f"weapon_spec.grip_radius_m{ctx}", positive=True)
        grip_l_off = validate_finite_float(ws["grip_l_rest_offset_y"], f"weapon_spec.grip_l_rest_offset_y{ctx}")
        rail_bounds = cls.resolve_rail_bounds(ws, source=source)
        return cls(
            enabled=True,
            weapon_socket=_resolve_weapon_bone_name(ws, "weapon_socket", DEFAULT_WEAPON_SOCKET, source=source),
            parent_bone=_resolve_weapon_bone_name(ws, "parent_bone", DEFAULT_WEAPON_PARENT_BONE, source=source),
            length_m=length_m,
            grip_radius_m=grip_radius_m,
            grip_l_rest_offset_y=grip_l_off,
            rail_bounds_y=rail_bounds,
            ctrl_weapon_bone=_resolve_weapon_bone_name(ws, "ctrl_weapon_bone", DEFAULT_CTRL_WEAPON_BONE, source=source),
            mch_grip_r_bone=_resolve_weapon_bone_name(ws, "mch_grip_r_bone", DEFAULT_MCH_GRIP_R_BONE, source=source),
            mch_grip_l_bone=_resolve_weapon_bone_name(ws, "mch_grip_l_bone", DEFAULT_MCH_GRIP_L_BONE, source=source),
        )

    def to_json_dict(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}
        assert self.rail_bounds_y is not None
        return {
            "enabled": True,
            "weapon_socket": self.weapon_socket,
            "parent_bone": self.parent_bone,
            "length_m": self.length_m,
            "grip_radius_m": self.grip_radius_m,
            "grip_l_rest_offset_y": self.grip_l_rest_offset_y,
            "rail_bounds_y": [self.rail_bounds_y[0], self.rail_bounds_y[1]],
            "ctrl_weapon_bone": self.ctrl_weapon_bone,
            "mch_grip_r_bone": self.mch_grip_r_bone,
            "mch_grip_l_bone": self.mch_grip_l_bone,
        }


@dataclass(frozen=True, slots=True)
class EngineContract:
    """Downstream game-engine Pure-LBS and importer handoff metadata embedded in `RigProfile`."""

    def_prefix: str = DEFAULT_DEF_PREFIX
    pure_lbs_preserve_volume: bool = False
    pure_lbs_max_weights: int = DEFAULT_PURE_LBS_MAX_WEIGHTS
    weapon_socket: str = ""
    animations_importer: str = "animation_library"
    godot_humanoid_retarget: bool | None = None

    def __post_init__(self) -> None:
        for sk in ("def_prefix", "weapon_socket", "animations_importer"):
            sv = getattr(self, sk)
            if not isinstance(sv, str):
                raise ValueError(f"EngineContract.{sk} must be a string, got {sv!r}")
        if not isinstance(self.pure_lbs_preserve_volume, bool):
            raise ValueError(
                f"EngineContract.pure_lbs_preserve_volume must be a boolean, got {self.pure_lbs_preserve_volume!r}"
            )
        validate_int(self.pure_lbs_max_weights, "EngineContract.pure_lbs_max_weights", min_value=1)
        if self.godot_humanoid_retarget is not None and not isinstance(self.godot_humanoid_retarget, bool):
            raise ValueError(
                f"EngineContract.godot_humanoid_retarget must be a boolean or None, got {self.godot_humanoid_retarget!r}"
            )

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> EngineContract:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"engine_contract{ctx} must be a dict, got {type(raw).__name__}.")
        _check_unknown_keys(raw, _field_names(cls), "engine_contract", source)
        kwargs: dict[str, Any] = {}
        for sk in ("def_prefix", "weapon_socket", "animations_importer"):
            if sk in raw:
                if not isinstance(raw[sk], str):
                    raise ValueError(f"engine_contract.{sk}{ctx} must be a string, got {raw[sk]!r}")
                kwargs[sk] = raw[sk]
        if "pure_lbs_preserve_volume" in raw:
            if not isinstance(raw["pure_lbs_preserve_volume"], bool):
                raise ValueError(
                    f"engine_contract.pure_lbs_preserve_volume{ctx} must be a boolean, "
                    f"got {raw['pure_lbs_preserve_volume']!r}"
                )
            kwargs["pure_lbs_preserve_volume"] = raw["pure_lbs_preserve_volume"]
        if "pure_lbs_max_weights" in raw:
            kwargs["pure_lbs_max_weights"] = validate_int(
                raw["pure_lbs_max_weights"], f"engine_contract.pure_lbs_max_weights{ctx}", min_value=1
            )
        if "godot_humanoid_retarget" in raw:
            v = raw["godot_humanoid_retarget"]
            if v is not None and not isinstance(v, bool):
                raise ValueError(f"engine_contract.godot_humanoid_retarget{ctx} must be a boolean or null, got {v!r}")
            kwargs["godot_humanoid_retarget"] = v
        return cls(**kwargs)

    def to_json_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "def_prefix": self.def_prefix,
            "pure_lbs_preserve_volume": self.pure_lbs_preserve_volume,
            "pure_lbs_max_weights": self.pure_lbs_max_weights,
            "weapon_socket": self.weapon_socket,
            "animations_importer": self.animations_importer,
        }
        if self.godot_humanoid_retarget is not None:
            out["godot_humanoid_retarget"] = self.godot_humanoid_retarget
        return out


@dataclass(frozen=True, slots=True)
class RigProfile:
    """Authoritative target rig contract consumed by BYOMocap Domain 3 & `generate_test_rig.py`.

    Maintains 1:1 wire parity for `BYORig`-emitted `RigProfile` JSON payloads (merged in
    `BYORig` PR #40), while adding consumer deserializers (`from_dict`/`from_json_file`),
    relaxed empty-string metadata defaults for partial profiles, and optional `finger_bones`
    for rigs like `biped_arp_native.json`.
    """

    name: str = ""
    archetype: str = ""
    description: str = ""
    armature_name: str = ""
    weapon_mesh_name: str = ""
    character_mesh_prefix: str = ""
    root_ctrl: str = ""
    weapon_spec: WeaponSpec = field(default_factory=WeaponSpec)
    engine_contract: EngineContract = field(default_factory=EngineContract)
    def_bones: Mapping[str, str] | None = None
    ctrl_bones: Mapping[str, str] | None = None
    finger_bones: Mapping[str, str] | None = None
    footwear_meshes: Mapping[str, str] | None = None
    ctrl_prefixes: Mapping[str, str] | None = None
    clavicle_auto_bones: Mapping[str, str] | None = None
    export_names: Mapping[str, str] | None = None
    stance: str | None = None
    tail_segments: int | None = None
    deform_bone_count: int | None = None

    def __post_init__(self) -> None:
        for sk in (
            "name",
            "archetype",
            "description",
            "armature_name",
            "weapon_mesh_name",
            "character_mesh_prefix",
            "root_ctrl",
        ):
            sv = getattr(self, sk)
            if not isinstance(sv, str):
                raise ValueError(f"RigProfile.{sk} must be a string, got {sv!r}")
        if not isinstance(self.weapon_spec, WeaponSpec):
            raise ValueError(f"RigProfile.weapon_spec must be a WeaponSpec, got {type(self.weapon_spec).__name__}")
        if not isinstance(self.engine_contract, EngineContract):
            raise ValueError(
                f"RigProfile.engine_contract must be an EngineContract, got {type(self.engine_contract).__name__}"
            )
        if self.stance is not None and not isinstance(self.stance, str):
            raise ValueError(f"RigProfile.stance must be a string or None, got {self.stance!r}")
        if self.tail_segments is not None:
            validate_int(self.tail_segments, "RigProfile.tail_segments", min_value=0)
        if self.deform_bone_count is not None:
            validate_int(self.deform_bone_count, "RigProfile.deform_bone_count", min_value=1)

        for bmap_k in ("def_bones", "ctrl_bones", "finger_bones"):
            frozen_bm = _freeze_str_map(
                getattr(self, bmap_k),
                f"RigProfile.{bmap_k}",
                require_non_empty_keys=True,
                require_non_empty_values=True,
                strip_values=True,
            )
            object.__setattr__(self, bmap_k, frozen_bm)

        for smap_k in ("footwear_meshes", "ctrl_prefixes"):
            frozen_sm = _freeze_str_map(
                getattr(self, smap_k),
                f"RigProfile.{smap_k}",
                require_non_empty_keys=True,
                require_non_empty_values=False,
                strip_values=False,
            )
            object.__setattr__(self, smap_k, frozen_sm)

        if self.clavicle_auto_bones is not None:
            raw_clav = self.clavicle_auto_bones
            if not isinstance(raw_clav, Mapping):
                raise ValueError(f"RigProfile.clavicle_auto_bones must be a dict, got {type(raw_clav).__name__}.")
            clean_clav: dict[str, str] = {}
            for side_k, bone_v in raw_clav.items():
                if side_k not in ("L", "R"):
                    raise ValueError(f"clavicle_auto_bones keys must be 'L' or 'R', got {side_k!r}.")
                if not isinstance(bone_v, str) or not bone_v.strip():
                    raise ValueError(f"clavicle_auto_bones[{side_k!r}] must be a non-empty bone name, got {bone_v!r}.")
                clean_clav[side_k] = bone_v.strip()
            if clean_clav and set(clean_clav) != {"L", "R"}:
                raise ValueError(
                    f"clavicle_auto_bones must specify both 'L' and 'R' when non-empty, got {sorted(clean_clav)}."
                )
            object.__setattr__(self, "clavicle_auto_bones", MappingProxyType(clean_clav) if clean_clav else None)

        if self.export_names is not None:
            raw_exp = self.export_names
            if not isinstance(raw_exp, Mapping):
                raise ValueError(f"RigProfile.export_names must be a dict, got {type(raw_exp).__name__}.")
            clean_exp: dict[str, str] = {}
            for ek, ev in raw_exp.items():
                if not isinstance(ek, str) or not ek.strip():
                    raise ValueError(f"RigProfile.export_names keys must be non-empty strings, got {ek!r}.")
                if not isinstance(ev, str):
                    raise ValueError(f"RigProfile.export_names[{ek!r}] must be a string, got {ev!r}.")
                if ev.strip():
                    clean_exp[ek] = validate_single_segment_filename(ev, f"export_names.{ek}")
            object.__setattr__(self, "export_names", MappingProxyType(clean_exp) if clean_exp else None)

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> RigProfile:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"RigProfile{ctx} must be a JSON object, got {type(raw).__name__}.")
        if "smpl_to_ctrl" in raw:
            raise ValueError(
                f"Legacy key 'smpl_to_ctrl'{ctx} is no longer supported; use 22-key canonical 'ctrl_bones'."
            )
        _check_unknown_keys(raw, _field_names(cls), "RigProfile", source)

        kwargs: dict[str, Any] = {}
        for sk in (
            "name",
            "archetype",
            "description",
            "armature_name",
            "weapon_mesh_name",
            "character_mesh_prefix",
            "root_ctrl",
        ):
            if sk in raw:
                if not isinstance(raw[sk], str):
                    raise ValueError(f"RigProfile.{sk}{ctx} must be a string, got {raw[sk]!r}")
                kwargs[sk] = raw[sk]

        if "weapon_spec" in raw:
            kwargs["weapon_spec"] = WeaponSpec.from_dict(raw["weapon_spec"], default_enabled=False, source=source)
        if "engine_contract" in raw:
            kwargs["engine_contract"] = EngineContract.from_dict(raw["engine_contract"], source=source)

        for map_k in (
            "def_bones",
            "ctrl_bones",
            "finger_bones",
            "footwear_meshes",
            "ctrl_prefixes",
            "clavicle_auto_bones",
            "export_names",
        ):
            if map_k in raw:
                if not isinstance(raw[map_k], Mapping):
                    raise ValueError(f"{map_k}{ctx} must be a dict, got {type(raw[map_k]).__name__}.")
                kwargs[map_k] = raw[map_k]

        if "stance" in raw:
            if raw["stance"] is not None and not isinstance(raw["stance"], str):
                raise ValueError(f"RigProfile.stance{ctx} must be a string, got {raw['stance']!r}")
            kwargs["stance"] = raw["stance"]
        if "tail_segments" in raw:
            kwargs["tail_segments"] = validate_int(raw["tail_segments"], f"RigProfile.tail_segments{ctx}", min_value=0)
        if "deform_bone_count" in raw:
            kwargs["deform_bone_count"] = validate_int(
                raw["deform_bone_count"], f"RigProfile.deform_bone_count{ctx}", min_value=1
            )
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path) -> RigProfile:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"RigProfile JSON not found: {p}")
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")), source=str(p))

    def resolve_body_map(self, canonical_joint_names: Sequence[str] = CANONICAL_JOINT_NAMES) -> list[tuple[str, str]]:
        """Return topological parent-before-child `(canonical_joint, ctrl_bone)` pairs."""
        if self.ctrl_bones:
            return [(cj, self.ctrl_bones[cj]) for cj in canonical_joint_names if cj in self.ctrl_bones]
        body_pref = (
            self.ctrl_prefixes["body_ctrl"]
            if self.ctrl_prefixes and "body_ctrl" in self.ctrl_prefixes
            else DEFAULT_BODY_CTRL_PREFIX
        )
        return [(cj, f"{body_pref}{cj}") for cj in canonical_joint_names]

    def resolve_clavicle_auto_bones(self) -> dict[str, str]:
        return dict(self.clavicle_auto_bones) if self.clavicle_auto_bones else {}

    def resolve_clavicle_ctrl_bones(self) -> dict[str, str]:
        body_pref = (
            self.ctrl_prefixes["body_ctrl"]
            if self.ctrl_prefixes and "body_ctrl" in self.ctrl_prefixes
            else DEFAULT_BODY_CTRL_PREFIX
        )
        out: dict[str, str] = {}
        for side in ("L", "R"):
            key = f"clavicle.{side}"
            if self.ctrl_bones and key in self.ctrl_bones:
                out[side] = self.ctrl_bones[key]
            else:
                out[side] = f"{body_pref}{key}"
        return out

    def resolve_clavicle_def_bones(self) -> dict[str, str]:
        def_pref = self.engine_contract.def_prefix
        out: dict[str, str] = {}
        for side in ("L", "R"):
            key = f"clavicle.{side}"
            if self.def_bones and key in self.def_bones:
                out[side] = self.def_bones[key]
            else:
                out[side] = f"{def_pref}{key}"
        return out

    def resolve_def_bone(self, key: str, default: str | None = None) -> str:
        if self.def_bones and key in self.def_bones:
            return self.def_bones[key]
        if default is not None:
            return default
        stem = DEF_BONE_CANONICAL_STEMS.get(key, key)
        return f"{self.engine_contract.def_prefix}{stem}"

    def to_json_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "archetype": self.archetype,
            "description": self.description,
            "armature_name": self.armature_name,
            "weapon_mesh_name": self.weapon_mesh_name,
            "character_mesh_prefix": self.character_mesh_prefix,
            "root_ctrl": self.root_ctrl,
        }
        if self.footwear_meshes is not None:
            out["footwear_meshes"] = dict(self.footwear_meshes)
        if self.ctrl_prefixes is not None:
            out["ctrl_prefixes"] = dict(self.ctrl_prefixes)
        out["weapon_spec"] = self.weapon_spec.to_json_dict()
        if self.export_names is not None:
            out["export_names"] = dict(self.export_names)
        if self.ctrl_bones is not None:
            out["ctrl_bones"] = dict(self.ctrl_bones)
        if self.finger_bones is not None:
            out["finger_bones"] = dict(self.finger_bones)
        if self.def_bones is not None:
            out["def_bones"] = dict(self.def_bones)
        if self.clavicle_auto_bones is not None:
            out["clavicle_auto_bones"] = dict(self.clavicle_auto_bones)
        if self.stance is not None:
            out["stance"] = self.stance
        if self.tail_segments is not None:
            out["tail_segments"] = self.tail_segments
        out["engine_contract"] = self.engine_contract.to_json_dict()
        if self.deform_bone_count is not None:
            out["deform_bone_count"] = self.deform_bone_count
        return out


def coerce_rig_profile(
    profile: RigProfile | Mapping[str, Any] | None,
    *,
    source: str = "",
) -> RigProfile:
    """Normalize a typed `RigProfile`, raw mapping, or `None` into a validated frozen `RigProfile`."""
    if isinstance(profile, RigProfile):
        return profile
    if profile is None:
        return RigProfile()
    return RigProfile.from_dict(profile, source=source)


# ---------------------------------------------------------------------------
# Domain 2 Policy Contracts (Extraction, WiLoR Hands & Weapon-Axis Prior)
# ---------------------------------------------------------------------------


def _validate_strict_bool(val: Any, field_name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Expected boolean for `{field_name}`, got {type(val).__name__}: {val!r}")
    return val


def _validate_det_imgsz(val: Any, field_name: str) -> str | int:
    if isinstance(val, bool):
        raise ValueError(f"{field_name} must be 'auto'|'adaptive'|'native' or a positive integer, got {val!r}")
    if isinstance(val, int):
        if val < 1:
            raise ValueError(f"{field_name} must be >= 1, got {val!r}")
        return int(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in VALID_DET_IMGSZ_AUTO_SPECS:
            return s
        try:
            num = int(s)
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must be one of {sorted(VALID_DET_IMGSZ_AUTO_SPECS)} or a positive integer, got {val!r}"
            ) from exc
        if num < 1:
            raise ValueError(f"{field_name} must be >= 1, got {val!r}")
        return num
    raise ValueError(
        f"{field_name} must be one of {sorted(VALID_DET_IMGSZ_AUTO_SPECS)} or a positive integer, got {val!r}"
    )


def _validate_opt_nonempty_str(val: Any, field_name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {val!r}")
    return val.strip()


@dataclass(frozen=True, slots=True)
class FlowHMRWiLoROptions:
    """Typed `extraction.backends.flowhmr_wilor` options (fail-closed on unknown keys)."""

    also_latest: bool = False
    use_latest: bool = False
    smplh_npz: str | None = None
    drive_root: str | None = None
    det_imgsz: str | int | None = None
    det_imgsz_max: int | None = None
    wrist_roi: str | None = None

    def __post_init__(self) -> None:
        _validate_strict_bool(self.also_latest, "extraction.backends.flowhmr_wilor.also_latest")
        _validate_strict_bool(self.use_latest, "extraction.backends.flowhmr_wilor.use_latest")
        object.__setattr__(
            self,
            "smplh_npz",
            _validate_opt_nonempty_str(self.smplh_npz, "extraction.backends.flowhmr_wilor.smplh_npz"),
        )
        object.__setattr__(
            self,
            "drive_root",
            _validate_opt_nonempty_str(self.drive_root, "extraction.backends.flowhmr_wilor.drive_root"),
        )
        if self.det_imgsz is not None:
            object.__setattr__(
                self,
                "det_imgsz",
                _validate_det_imgsz(self.det_imgsz, "extraction.backends.flowhmr_wilor.det_imgsz"),
            )
        if self.det_imgsz_max is not None:
            object.__setattr__(
                self,
                "det_imgsz_max",
                validate_int(self.det_imgsz_max, "extraction.backends.flowhmr_wilor.det_imgsz_max", min_value=1),
            )
        if self.wrist_roi is not None:
            wr = _validate_opt_nonempty_str(self.wrist_roi, "extraction.backends.flowhmr_wilor.wrist_roi")
            assert wr is not None
            wr_low = wr.lower()
            if wr_low not in VALID_WRIST_ROI_MODES:
                raise ValueError(
                    f"extraction.backends.flowhmr_wilor.wrist_roi must be one of "
                    f"{sorted(VALID_WRIST_ROI_MODES)}, got {self.wrist_roi!r}"
                )
            object.__setattr__(self, "wrist_roi", wr_low)

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> FlowHMRWiLoROptions:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Expected mapping under `extraction.backends.flowhmr_wilor:`{ctx}, got {type(raw).__name__}"
            )
        _check_unknown_keys(raw, _field_names(cls), "extraction.backends.flowhmr_wilor", source)
        kwargs: dict[str, Any] = {}
        for key in ("also_latest", "use_latest"):
            if key in raw:
                kwargs[key] = _validate_strict_bool(raw[key], f"extraction.backends.flowhmr_wilor.{key}{ctx}")
        for key in ("smplh_npz", "drive_root", "det_imgsz", "det_imgsz_max", "wrist_roi"):
            if key in raw:
                kwargs[key] = raw[key]
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "also_latest": self.also_latest,
            "use_latest": self.use_latest,
        }
        for key in ("smplh_npz", "drive_root", "det_imgsz", "det_imgsz_max", "wrist_roi"):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out


@dataclass(frozen=True, slots=True)
class GemSomaOptions:
    """Typed `extraction.backends.gem_soma` options (fail-closed on unknown keys)."""

    postprocess: bool = True
    device: str = DEFAULT_GEM_SOMA_DEVICE
    drive_root: str | None = None
    remote: str | None = None
    rclone_conf: str | None = None
    soma_assets: str | None = None
    gem_config: str | None = None

    def __post_init__(self) -> None:
        _validate_strict_bool(self.postprocess, "extraction.backends.gem_soma.postprocess")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError(f"extraction.backends.gem_soma.device must be a non-empty string, got {self.device!r}")
        object.__setattr__(self, "device", self.device.strip())
        for key in ("drive_root", "remote", "rclone_conf", "soma_assets", "gem_config"):
            object.__setattr__(
                self,
                key,
                _validate_opt_nonempty_str(getattr(self, key), f"extraction.backends.gem_soma.{key}"),
            )

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> GemSomaOptions:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping under `extraction.backends.gem_soma:`{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "extraction.backends.gem_soma", source)
        kwargs: dict[str, Any] = {}
        if "postprocess" in raw:
            kwargs["postprocess"] = _validate_strict_bool(
                raw["postprocess"], f"extraction.backends.gem_soma.postprocess{ctx}"
            )
        if "device" in raw:
            if not isinstance(raw["device"], str) or not raw["device"].strip():
                raise ValueError(
                    f"extraction.backends.gem_soma.device{ctx} must be a non-empty string, got {raw['device']!r}"
                )
            kwargs["device"] = raw["device"].strip()
        for key in ("drive_root", "remote", "rclone_conf", "soma_assets", "gem_config"):
            if key in raw:
                kwargs[key] = raw[key]
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "postprocess": self.postprocess,
            "device": self.device,
        }
        for key in ("drive_root", "remote", "rclone_conf", "soma_assets", "gem_config"):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out


@dataclass(frozen=True, slots=True)
class ExtractionConfig:
    """Authoritative Domain 2 `extraction:` config contract (locked 1:1 to `configs/pipeline.example.yaml`)."""

    backend: str = DEFAULT_EXTRACTION_BACKEND
    camera_mode: str = DEFAULT_CAMERA_MODE
    flowhmr_wilor: FlowHMRWiLoROptions = field(default_factory=FlowHMRWiLoROptions)
    gem_soma: GemSomaOptions = field(default_factory=GemSomaOptions)
    plugin_backends: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError(f"`extraction.backend` must be a non-empty string, got {self.backend!r}")
        if not isinstance(self.camera_mode, str) or self.camera_mode.strip() not in VALID_CAMERA_MODES:
            raise ValueError(
                f"Unsupported camera_mode={self.camera_mode!r}; expected one of {sorted(VALID_CAMERA_MODES)}."
            )
        if not isinstance(self.flowhmr_wilor, FlowHMRWiLoROptions):
            raise ValueError(f"extraction.flowhmr_wilor must be FlowHMRWiLoROptions, got {type(self.flowhmr_wilor).__name__}")
        if not isinstance(self.gem_soma, GemSomaOptions):
            raise ValueError(f"extraction.gem_soma must be GemSomaOptions, got {type(self.gem_soma).__name__}")
        if not isinstance(self.plugin_backends, Mapping):
            raise ValueError(
                f"extraction.plugin_backends must be a mapping, got {type(self.plugin_backends).__name__}"
            )
        frozen_plugins: dict[str, Mapping[str, Any]] = {}
        for bk, bv in self.plugin_backends.items():
            if not isinstance(bk, str) or not bk.strip():
                raise ValueError(f"extraction.backends key must be a non-empty string, got {bk!r}")
            if not isinstance(bv, Mapping):
                raise ValueError(f"Expected YAML mapping under `extraction.backends.{bk}:`, got {type(bv).__name__}")
            frozen_plugins[bk.strip()] = MappingProxyType(dict(bv))
        object.__setattr__(self, "backend", self.backend.strip())
        object.__setattr__(self, "camera_mode", self.camera_mode.strip())
        object.__setattr__(self, "plugin_backends", MappingProxyType(frozen_plugins))

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> ExtractionConfig:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML mapping under `extraction:`{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, frozenset({"backend", "camera_mode", "backends"}), "extraction", source)

        if "backend" in raw:
            raw_backend = raw["backend"]
            if not isinstance(raw_backend, str) or not raw_backend.strip():
                raise ValueError(f"`extraction.backend`{ctx} must be a non-empty string, got {raw_backend!r}")
            backend = raw_backend.strip()
        else:
            backend = DEFAULT_EXTRACTION_BACKEND

        if "camera_mode" in raw:
            raw_cam = raw["camera_mode"]
            if not isinstance(raw_cam, str) or not raw_cam.strip():
                raise ValueError(f"`extraction.camera_mode`{ctx} must be a non-empty string, got {raw_cam!r}")
            camera_mode = raw_cam.strip()
        else:
            camera_mode = DEFAULT_CAMERA_MODE

        if "backends" in raw:
            raw_backends = raw["backends"]
            if not isinstance(raw_backends, Mapping):
                raise ValueError(
                    f"Expected YAML mapping under `extraction.backends:`{ctx}, got {type(raw_backends).__name__}"
                )
            backends_map: Mapping[str, Any] = raw_backends
        else:
            backends_map = {}

        if "flowhmr_wilor" in backends_map:
            if not isinstance(backends_map["flowhmr_wilor"], Mapping):
                raise ValueError(
                    f"Expected YAML mapping under `extraction.backends.flowhmr_wilor:`{ctx}, "
                    f"got {type(backends_map['flowhmr_wilor']).__name__}"
                )
            fh_opts = FlowHMRWiLoROptions.from_dict(backends_map["flowhmr_wilor"], source=source)
        else:
            fh_opts = FlowHMRWiLoROptions()

        if "gem_soma" in backends_map:
            if not isinstance(backends_map["gem_soma"], Mapping):
                raise ValueError(
                    f"Expected YAML mapping under `extraction.backends.gem_soma:`{ctx}, "
                    f"got {type(backends_map['gem_soma']).__name__}"
                )
            gs_opts = GemSomaOptions.from_dict(backends_map["gem_soma"], source=source)
        else:
            gs_opts = GemSomaOptions()

        plugin_backends: dict[str, Mapping[str, Any]] = {}
        for bk, bv in backends_map.items():
            if bk in ("flowhmr_wilor", "gem_soma"):
                continue
            if not isinstance(bv, Mapping):
                raise ValueError(
                    f"Expected YAML mapping under `extraction.backends.{bk}:`{ctx}, got {type(bv).__name__}"
                )
            plugin_backends[bk] = dict(bv)

        return cls(
            backend=backend,
            camera_mode=camera_mode,
            flowhmr_wilor=fh_opts,
            gem_soma=gs_opts,
            plugin_backends=plugin_backends,
        )

    def options_for_backend(self, backend_name: str) -> dict[str, Any]:
        if backend_name == "flowhmr_wilor":
            return self.flowhmr_wilor.to_dict()
        if backend_name == "gem_soma":
            return self.gem_soma.to_dict()
        if backend_name in self.plugin_backends:
            return dict(self.plugin_backends[backend_name])
        return {}

    def to_yaml_dict(self) -> dict[str, Any]:
        backends: dict[str, Any] = {
            "flowhmr_wilor": self.flowhmr_wilor.to_dict(),
            "gem_soma": self.gem_soma.to_dict(),
        }
        for bk, bv in self.plugin_backends.items():
            backends[bk] = dict(bv)
        return {
            "backend": self.backend,
            "camera_mode": self.camera_mode,
            "backends": backends,
        }


@dataclass(frozen=True, slots=True)
class WiLoRHandsConfig:
    """Authoritative Domain 2 `wilor_hands:` config contract (locked 1:1 to `configs/pipeline.example.yaml`)."""

    det_imgsz: str | int = DEFAULT_WILOR_DET_IMGSZ
    det_imgsz_min: int = DEFAULT_WILOR_DET_IMGSZ_MIN
    det_imgsz_max: int = DEFAULT_WILOR_DET_IMGSZ_MAX
    det_imgsz_scale: float = DEFAULT_WILOR_DET_IMGSZ_SCALE
    det_conf: float = DEFAULT_WILOR_DET_CONF
    valid_conf: float = DEFAULT_WILOR_VALID_CONF
    pnp_conf_min: float = DEFAULT_WILOR_PNP_CONF_MIN
    pnp_err_ratio: float = DEFAULT_WILOR_PNP_ERR_RATIO
    wrist_roi: str = DEFAULT_WILOR_WRIST_ROI
    roi_trigger_conf: float = DEFAULT_WILOR_ROI_TRIGGER_CONF
    roi_size_ratio: float = DEFAULT_WILOR_ROI_SIZE_RATIO
    roi_min_px: int = DEFAULT_WILOR_ROI_MIN_PX
    roi_max_px: int = DEFAULT_WILOR_ROI_MAX_PX
    roi_det_conf: float = DEFAULT_WILOR_ROI_DET_CONF
    roi_allow_handedness_override: bool = DEFAULT_WILOR_ROI_ALLOW_HANDEDNESS_OVERRIDE
    roi_direct_vit_fallback: bool = DEFAULT_WILOR_ROI_DIRECT_VIT_FALLBACK

    def __post_init__(self) -> None:
        object.__setattr__(self, "det_imgsz", _validate_det_imgsz(self.det_imgsz, "wilor_hands.det_imgsz"))
        det_min = validate_int(self.det_imgsz_min, "wilor_hands.det_imgsz_min", min_value=1)
        det_max = validate_int(self.det_imgsz_max, "wilor_hands.det_imgsz_max", min_value=1)
        if det_max < det_min:
            raise ValueError(f"wilor_hands.det_imgsz_max ({det_max}) must be >= det_imgsz_min ({det_min}).")
        object.__setattr__(self, "det_imgsz_min", det_min)
        object.__setattr__(self, "det_imgsz_max", det_max)
        object.__setattr__(
            self,
            "det_imgsz_scale",
            validate_finite_float(self.det_imgsz_scale, "wilor_hands.det_imgsz_scale", positive=True),
        )
        for fk in ("det_conf", "valid_conf", "pnp_conf_min", "roi_trigger_conf", "roi_det_conf"):
            object.__setattr__(self, fk, validate_unit_interval(getattr(self, fk), f"wilor_hands.{fk}"))
        object.__setattr__(
            self,
            "pnp_err_ratio",
            validate_finite_float(self.pnp_err_ratio, "wilor_hands.pnp_err_ratio", positive=True),
        )
        if not isinstance(self.wrist_roi, str) or self.wrist_roi.strip().lower() not in VALID_WRIST_ROI_MODES:
            raise ValueError(
                f"wilor_hands.wrist_roi must be one of {sorted(VALID_WRIST_ROI_MODES)}, got {self.wrist_roi!r}"
            )
        object.__setattr__(self, "wrist_roi", self.wrist_roi.strip().lower())
        object.__setattr__(
            self,
            "roi_size_ratio",
            validate_finite_float(self.roi_size_ratio, "wilor_hands.roi_size_ratio", positive=True),
        )
        roi_min = validate_int(self.roi_min_px, "wilor_hands.roi_min_px", min_value=1)
        roi_max = validate_int(self.roi_max_px, "wilor_hands.roi_max_px", min_value=1)
        if roi_max < roi_min:
            raise ValueError(f"wilor_hands.roi_max_px ({roi_max}) must be >= roi_min_px ({roi_min}).")
        object.__setattr__(self, "roi_min_px", roi_min)
        object.__setattr__(self, "roi_max_px", roi_max)
        _validate_strict_bool(self.roi_allow_handedness_override, "wilor_hands.roi_allow_handedness_override")
        _validate_strict_bool(self.roi_direct_vit_fallback, "wilor_hands.roi_direct_vit_fallback")

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> WiLoRHandsConfig:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping under `wilor_hands:`{ctx}, got {type(raw).__name__}")
        valid_keys = _field_names(cls)
        _check_unknown_keys(raw, valid_keys, "wilor_hands", source)
        return cls(**dict(raw))

    @classmethod
    def from_pipeline_dict(cls, raw: Any, *, source: str = "") -> WiLoRHandsConfig:
        """Load `WiLoRHandsConfig` from either a full pipeline config or a flat WiLoR config mapping.

        - Fails closed on non-mapping root payloads (lists, scalars, booleans).
        - When `wilor_hands` is present, validates that exact section (failing closed on `null`/non-dict).
        - When `wilor_hands` is absent, returns defaults if `raw` is empty or contains only recognized
          top-level pipeline sections (e.g. an extraction-only YAML forwarded by `run_extract.py`);
          otherwise validates `raw` as a flat `WiLoRHandsConfig` dict (failing closed on typos).
        """
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML/JSON mapping{ctx}, got {type(raw).__name__}")
        if "wilor_hands" in raw:
            sec = raw["wilor_hands"]
            if not isinstance(sec, Mapping):
                raise ValueError(f"Expected mapping under `wilor_hands:`{ctx}, got {type(sec).__name__}")
            return cls.from_dict(sec, source=source)
        if not raw or set(raw.keys()).issubset(PIPELINE_CONFIG_SECTIONS):
            return cls()
        return cls.from_dict(raw, source=source)

    def to_dict(self) -> dict[str, Any]:
        return {
            "det_imgsz": self.det_imgsz,
            "det_imgsz_min": self.det_imgsz_min,
            "det_imgsz_max": self.det_imgsz_max,
            "det_imgsz_scale": self.det_imgsz_scale,
            "det_conf": self.det_conf,
            "valid_conf": self.valid_conf,
            "pnp_conf_min": self.pnp_conf_min,
            "pnp_err_ratio": self.pnp_err_ratio,
            "wrist_roi": self.wrist_roi,
            "roi_trigger_conf": self.roi_trigger_conf,
            "roi_size_ratio": self.roi_size_ratio,
            "roi_min_px": self.roi_min_px,
            "roi_max_px": self.roi_max_px,
            "roi_det_conf": self.roi_det_conf,
            "roi_allow_handedness_override": self.roi_allow_handedness_override,
            "roi_direct_vit_fallback": self.roi_direct_vit_fallback,
        }


@dataclass(frozen=True, slots=True)
class WeaponPriorConfig:
    """Authoritative Domain 2 `extract_weapon_prior.py` CLI/function policy defaults."""

    tracker: str = DEFAULT_WEAPON_PRIOR_TRACKER
    facing: str = DEFAULT_WEAPON_PRIOR_FACING
    init_sign: str = DEFAULT_WEAPON_PRIOR_INIT_SIGN
    fps: float = DEFAULT_WEAPON_PRIOR_FPS
    smooth_tau_s: float = DEFAULT_WEAPON_PRIOR_SMOOTH_TAU_S
    pitch_offset_deg: float = DEFAULT_WEAPON_PRIOR_PITCH_OFFSET_DEG
    downsample: int = DEFAULT_WEAPON_PRIOR_DOWNSAMPLE
    min_conf: float = DEFAULT_WEAPON_PRIOR_MIN_CONF
    min_detect_ratio: float = DEFAULT_WEAPON_PRIOR_MIN_DETECT_RATIO
    seed: int = DEFAULT_WEAPON_PRIOR_SEED

    def __post_init__(self) -> None:
        if not isinstance(self.tracker, str) or not self.tracker.strip():
            raise ValueError(f"weapon_prior.tracker must be a non-empty string, got {self.tracker!r}")
        object.__setattr__(self, "tracker", self.tracker.strip())
        if not isinstance(self.facing, str) or self.facing.strip().lower() not in VALID_WEAPON_PRIOR_FACING_MODES:
            raise ValueError(
                f"weapon_prior.facing must be one of {VALID_WEAPON_PRIOR_FACING_MODES}, got {self.facing!r}"
            )
        object.__setattr__(self, "facing", self.facing.strip().lower())
        if not isinstance(self.init_sign, str) or self.init_sign.strip().lower() not in VALID_WEAPON_PRIOR_INIT_SIGNS:
            raise ValueError(
                f"weapon_prior.init_sign must be one of {VALID_WEAPON_PRIOR_INIT_SIGNS}, got {self.init_sign!r}"
            )
        object.__setattr__(self, "init_sign", self.init_sign.strip().lower())
        object.__setattr__(self, "fps", validate_finite_float(self.fps, "weapon_prior.fps", positive=True))
        tau = validate_non_negative_float(self.smooth_tau_s, "weapon_prior.smooth_tau_s")
        if tau > DEFAULT_WEAPON_PRIOR_MAX_TAU_S:
            raise ValueError(
                f"weapon_prior.smooth_tau_s ({tau}) must lie in [0.0, {DEFAULT_WEAPON_PRIOR_MAX_TAU_S}]."
            )
        object.__setattr__(self, "smooth_tau_s", tau)
        object.__setattr__(
            self,
            "pitch_offset_deg",
            validate_finite_float(self.pitch_offset_deg, "weapon_prior.pitch_offset_deg"),
        )
        object.__setattr__(self, "downsample", validate_int(self.downsample, "weapon_prior.downsample", min_value=1))
        object.__setattr__(self, "min_conf", validate_unit_interval(self.min_conf, "weapon_prior.min_conf"))
        mdr = validate_unit_interval(self.min_detect_ratio, "weapon_prior.min_detect_ratio")
        if mdr <= 0.0:
            raise ValueError(f"weapon_prior.min_detect_ratio must lie in (0.0, 1.0], got {mdr}.")
        object.__setattr__(self, "min_detect_ratio", mdr)
        object.__setattr__(self, "seed", validate_int(self.seed, "weapon_prior.seed"))

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> WeaponPriorConfig:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping for WeaponPriorConfig{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "weapon_prior", source)
        return cls(**dict(raw))

    def to_dict(self) -> dict[str, Any]:
        return {
            "tracker": self.tracker,
            "facing": self.facing,
            "init_sign": self.init_sign,
            "fps": self.fps,
            "smooth_tau_s": self.smooth_tau_s,
            "pitch_offset_deg": self.pitch_offset_deg,
            "downsample": self.downsample,
            "min_conf": self.min_conf,
            "min_detect_ratio": self.min_detect_ratio,
            "seed": self.seed,
        }
