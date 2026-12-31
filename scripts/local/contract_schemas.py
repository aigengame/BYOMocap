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

Slice 2 contracts (Motion Recovery extraction, WiLoR hands & weapon-prior policy SSOT):
  - `FlowHMRWiLoROptions`, `GemSomaOptions`, `ExtractionConfig` (locked 1:1 to `pipeline.example.yaml` `extraction:`)
  - `WiLoRHandsConfig` (locked 1:1 to `pipeline.example.yaml` `wilor_hands:`)
  - `WeaponPriorConfig` (centralizes `extract_weapon_prior.py` CLI/function policy defaults)

Slice 3 & Issue #55 contracts (Retargeting solvers, SourceProfile, Motion Quality Gate & Policy Layering SSOT):
  - `SourceProfile` (backed by `configs/source_profiles/*.json`)
  - `QualityGateContract`, `CORE_QUALITY_GATE_CONTRACTS` (`unarmed`, `weapon_carry`, `weapon_2hand`), and
    `load_quality_gate_contracts_json()` (for external/example combat contract packs such as
    `configs/examples/action_presets/combat_quality_gates.example.json`)
  - `ClaviclePolicy`, `DenoisePolicy`, `FootContactPolicy`, `HumanoidSolverPolicy`,
    `HumanoidRetargetPolicy` (locked 1:1 to `configs/retarget_policies/humanoid_base.json`;
    zero weapon/combat-move keys; supports runtime `--policy` partial overrides)
  - `WeaponCouplingDefaults` & `WeaponStrategyPolicyDefaults` (dimensionless rail ratios on
    `WeaponSpec.rail_bounds_y`; strategy defaults queued for Slice 3 extraction in #57)
  - `MotionActionRecipe` & `FbxActionRecipe` (inheriting `HumanoidRetargetPolicy` overrides,
    preserving context-dependent `None` semantics & Tier-2 `--plugin` dict ABI)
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
import re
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

# Motion Recovery CanonicalMotion, Extraction & Prior Policy Constants (SSOT)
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
        "runtime",
    }
)

# Shared Motion Recovery numerical / plumbing constants (single SSOT across Motion Recovery modules)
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

# Video Production Domain constants & defaults (SSOT)
DEFAULT_VIDEO_BACKEND = "comfyui_minimax_h3"
DEFAULT_VIDEO_GENERATOR = "MiniMax-H3"
DEFAULT_VIDEO_CANDIDATE_GENERATORS: tuple[str, ...] = (
    "MiniMax-H3",
    "Wan2.1-I2V-14B",
    "Wan2.2-I2V",
    "Kling",
    "Seedance",
    "Veo",
    "HunyuanVideo",
    "LTX-Video",
)
DEFAULT_VIDEO_RESOLUTION = "1280x704"
DEFAULT_VIDEO_WIDTH = 1280
DEFAULT_VIDEO_HEIGHT = 704
DEFAULT_VIDEO_FPS = 24
DEFAULT_VIDEO_FPS_F = 24.0
PROMPT_DURATION_TOLERANCE_S = 0.005  # Half-ULP rounding tolerance for 2-decimal clip timestamps
MIN_TIMELINE_COVERAGE_RATIO = 0.80  # Minimum fraction of clip duration timeline must cover when frames are known
DEFAULT_PROMPT_SOUNDSCAPE = "N/A"
DEFAULT_PROMPT_MUSIC = "N/A"
VALID_VISUAL_RETENTION_MODES: frozenset[str] = frozenset(
    {"fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference", "newly_generated"}
)
VALID_AUDIO_RETENTION_MODES: frozenset[str] = frozenset(
    {"fully_copy", "partially_copy", "reference", "weak_reference"}
)
VALID_PROMPT_RETENTION_MODES: frozenset[str] = VALID_VISUAL_RETENTION_MODES | VALID_AUDIO_RETENTION_MODES
PROMPT_REF_TAG_RE = re.compile(r"^<(Picture|Video|Audio) ([1-9][0-9]*)>$")
PROMPT_ANY_REF_RE = re.compile(r"<\s*(picture|video|audio)(?:\s+([^>]+)|([0-9][^>]*))>", re.IGNORECASE)
DEFAULT_VIDEO_SPEED_FACTOR = 0.5
DEFAULT_VIDEO_FRAMES = 73
DEFAULT_VIDEO_SEED = 42
DEFAULT_COMFYUI_H3_STEPS = 20
DEFAULT_COMFYUI_PORT = 8188
DEFAULT_COMFYUI_H3_TIMEOUT_S = 1800
MAX_TCP_PORT = 65535
TELA_SEED_MIN = -1  # tela accepts -1 (random) or non-negative integers

# MiniMax-H3 in tela uses 17k + 5 frame cadence (5, 22, 39, 56, 73, 90, 107, 124, ...)
H3_TELA_FRAME_MIN = 5
H3_TELA_FRAME_STRIDE = 17
H3_TELA_DIMENSION_MULTIPLE = 32

VALID_VIDEO_MODES: frozenset[str] = frozenset({"i2v", "flf2v", "ref2va", "viggle_swap"})
VALID_TELA_AUDIO_MODES: frozenset[str] = frozenset({"none", "forced", "generate"})
VALID_TELA_SPARK_MODES: frozenset[str] = frozenset({"auto", "on", "off"})
VALID_TELA_SPECTRAL_MODES: frozenset[str] = frozenset({"off", "on", "speed"})
VALID_TELA_QUANT_PARTS: frozenset[str] = frozenset(
    {"dit", "attn", "attn-dense", "attn-sparse", "vae-video-enc", "vae-video-dec", "text"}
)
VALID_TELA_SAMPLERS: frozenset[str] = frozenset(
    {
        "lcm",
        "euler",
        "piflow",
        "res_2s",
        "euler_ancestral",
        "res_multistep",
        "dpmpp_2m",
        "dpmpp_2m_sde",
        "er_sde",
        "dpmpp_3m_sde",
    }
)
DEFAULT_TELA_AUDIO_MODE = "none"
DEFAULT_TELA_QUANT: tuple[str, ...] = (
    "dit=int8",
    "text=w4a8",
    "vae-video-dec=fp16",
)
DEFAULT_TELA_PREVIEW_MODE = "off"
DEFAULT_TELA_VRAM_BUDGET = "auto"
DEFAULT_TELA_SAMPLER = "euler"
DEFAULT_TELA_CFG = 1.0
DEFAULT_TELA_I2V_PRESET_PATH = "configs/video_presets/tela_fl2va_i2v_int8.json"
DEFAULT_TELA_DROP_SEAM_FRAMES = 1
_RESOLUTION_RE = re.compile(r"^[1-9][0-9]*x[1-9][0-9]*$")

# Super-Resolution, RuntimeConfig & 4-Stage Mode B PipelineRecipe Constants (SSOT)
VALID_SUPER_RESOLUTION_MODES: frozenset[str] = frozenset({"span", "off"})
DEFAULT_SUPER_RESOLUTION_MODE = "span"
DEFAULT_SUPER_RESOLUTION_MODEL = "2xNomosUni_span_multijpg_ldl.safetensors"
DEFAULT_SUPER_RESOLUTION_TARGET_RESOLUTION = "1920x1080"
DEFAULT_SUPER_RESOLUTION_CRF = 15
MAX_H264_CRF = 51
PIPELINE_STAGES: tuple[str, ...] = ("video_gen", "span_sr", "extract", "retarget")
DEFAULT_PIPELINE_OUT_DIR = "outputs/pipeline"
AUTO_TEST_RIG_SENTINEL = "AUTO_TEST_RIG"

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


def validate_output_fps(value: Any, field_name: str = "fps_out") -> float:
    """Require a finite positive integer output frame rate (Blender 5.2.1 glTF export requires fps_base=1.0)."""
    rate = validate_finite_float(value, field_name, positive=True)
    if not rate.is_integer() or rate > BLENDER_MAX_FPS:
        raise ValueError(
            f"{field_name} must be a positive whole-number frame rate in [1, {BLENDER_MAX_FPS}] for exact .blend/.glb timing "
            f"(Blender 5.2 glTF 2.0 export requires fps_base=1.0), got {value!r}."
        )
    return rate


def validate_fbx_batch_fps(recipes: Sequence[Any]) -> float:
    """Ensure every recipe in a single FBX batch shares the exact same validated output FPS."""
    if not recipes:
        return DEFAULT_FPS_OUT
    first_fps = validate_output_fps(recipes[0].fps_out, "fps_out")
    distinct = sorted({validate_output_fps(r.fps_out, "fps_out") for r in recipes})
    if len(distinct) > 1:
        raise ValueError(
            "All FBX recipes in one batch must share the same fps_out (single Blender scene rate); "
            f"got {distinct}."
        )
    return first_fps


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

    def resolve_rail_pos(self, ratio: float) -> float:
        """Resolve a dimensionless rail fraction in `[-1.0, 1.0]` into meters along `rail_bounds_y`."""
        if not self.enabled or self.rail_bounds_y is None:
            raise ValueError("WeaponSpec is disabled or missing rail_bounds_y.")
        r = validate_finite_float(ratio, "rail_ratio")
        if r < -1.0 or r > 1.0:
            raise ValueError(f"rail_ratio must lie within [-1.0, 1.0], got {r}")
        lo, hi = self.rail_bounds_y
        return abs(r) * lo if r < 0.0 else r * hi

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
    """Authoritative target rig contract consumed by BYOMocap Retargeting Domain & `generate_test_rig.py`.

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
        p = Path(path).expanduser()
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
# Motion Recovery Policy Contracts (Extraction, WiLoR Hands & Weapon-Axis Prior)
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


VALID_FLOWHMR_CHECKPOINTS: tuple[str, ...] = ("base", "rl_smooth", "both")
DEFAULT_FLOWHMR_CHECKPOINT = "base"


def resolve_flowhmr_selected_variants(checkpoint: str) -> tuple[str, ...]:
    """Validate `checkpoint` against `VALID_FLOWHMR_CHECKPOINTS` and return ordered variants to run."""
    ckpt = _require_nonempty_str(checkpoint, "flowhmr.checkpoint").lower()
    if ckpt not in VALID_FLOWHMR_CHECKPOINTS:
        raise ValueError(
            f"FlowHMR checkpoint must be one of {list(VALID_FLOWHMR_CHECKPOINTS)}, got {checkpoint!r}"
        )
    return ("base", "rl_smooth") if ckpt == "both" else (ckpt,)


def resolve_flowhmr_primary_variant(checkpoint: str) -> str:
    """Validate `checkpoint` and return the primary body variant routed to downstream stages."""
    ckpt = _require_nonempty_str(checkpoint, "flowhmr.checkpoint").lower()
    if ckpt not in VALID_FLOWHMR_CHECKPOINTS:
        raise ValueError(
            f"FlowHMR checkpoint must be one of {list(VALID_FLOWHMR_CHECKPOINTS)}, got {checkpoint!r}"
        )
    return "rl_smooth" if ckpt == "rl_smooth" else "base"


@dataclass(frozen=True, slots=True)
class FlowHMRWiLoROptions:
    """Typed `extraction.backends.flowhmr_wilor` options (fail-closed on unknown keys)."""

    checkpoint: str = DEFAULT_FLOWHMR_CHECKPOINT
    smplh_npz: str | None = None
    drive_root: str | None = None
    det_imgsz: str | int | None = None
    det_imgsz_max: int | None = None
    wrist_roi: str | None = None

    def __post_init__(self) -> None:
        ckpt = _require_nonempty_str(
            self.checkpoint,
            "extraction.backends.flowhmr_wilor.checkpoint",
        ).lower()
        if ckpt not in VALID_FLOWHMR_CHECKPOINTS:
            raise ValueError(
                f"extraction.backends.flowhmr_wilor.checkpoint must be one of "
                f"{list(VALID_FLOWHMR_CHECKPOINTS)}, got {self.checkpoint!r}"
            )
        object.__setattr__(self, "checkpoint", ckpt)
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
        if "checkpoint" in raw:
            kwargs["checkpoint"] = raw["checkpoint"]
        for key in ("smplh_npz", "drive_root", "det_imgsz", "det_imgsz_max", "wrist_roi"):
            if key in raw:
                kwargs[key] = raw[key]
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "checkpoint": self.checkpoint,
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
    soma_assets: str | None = None
    gem_config: str | None = None

    def __post_init__(self) -> None:
        _validate_strict_bool(self.postprocess, "extraction.backends.gem_soma.postprocess")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError(f"extraction.backends.gem_soma.device must be a non-empty string, got {self.device!r}")
        object.__setattr__(self, "device", self.device.strip())
        for key in ("drive_root", "soma_assets", "gem_config"):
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
        for key in ("drive_root", "soma_assets", "gem_config"):
            if key in raw:
                kwargs[key] = raw[key]
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "postprocess": self.postprocess,
            "device": self.device,
        }
        for key in ("drive_root", "soma_assets", "gem_config"):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out


@dataclass(frozen=True, slots=True)
class ExtractionConfig:
    """Authoritative Motion Recovery `extraction:` config contract (locked 1:1 to `configs/pipeline.example.yaml`)."""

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
    """Authoritative Motion Recovery `wilor_hands:` config contract (locked 1:1 to `configs/pipeline.example.yaml`)."""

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
    """Authoritative Motion Recovery `extract_weapon_prior.py` CLI/function policy defaults."""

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


# ---------------------------------------------------------------------------
# Retargeting Domain Enums, Policy Constants & Contracts (Slice 3 SSOT)
# ---------------------------------------------------------------------------

VALID_ARM_MODES: tuple[str, ...] = ("fk", "ik-hand", "weapon-carry", "weapon-2hand")
VALID_FINGER_MODES: tuple[str, ...] = ("retarget", "preset")
VALID_HAND_PRESETS: tuple[str, ...] = ("Grip_Tight", "Grip_Slide", "Grip_ThumbSupport", "Grip_Open")
VALID_ROOT_MOTION_MODES: tuple[str, ...] = ("in-place", "root-xy", "root-xyz", "hips")
VALID_FOOT_IK_MODES: tuple[str, ...] = ("none", "ground", "plant-lock")
VALID_SOLVERS: tuple[str, ...] = ("motion", "fbx")
VALID_HAND_SIDES: tuple[str, ...] = ("L", "R")
VALID_WEAPON_HANDS_MODES: tuple[str, ...] = ("none", "L", "R", "both")

VALID_RECIPE_ANCHOR_MODES: tuple[str, ...] = (
    "wrist_r",
    "wrist_midpoint",
    "chest_arc",
    "chest_guard",
)
VALID_PLAN_ANCHOR_MODES: tuple[str, ...] = (*VALID_RECIPE_ANCHOR_MODES, "custom")

VALID_CLAVICLE_MODES: tuple[str, ...] = ("rig_auto", "ik_elevate", "source_2dof")
DEFAULT_CLAVICLE_MODE = "rig_auto"
DEFAULT_CLAVICLE_GAIN = 0.5
MAX_CLAVICLE_GAIN = 1.5
CLAVICLE_LIMIT_BOUND_DEG = 90.0
DEFAULT_CLAVICLE_ELEV_LIMITS_DEG: tuple[float, float] = (-6.0, 22.0)
DEFAULT_CLAVICLE_PROTRACT_LIMITS_DEG: tuple[float, float] = (-15.0, 20.0)
CLAVICLE_SOURCE_2DOF_PARAM_KEYS: tuple[str, ...] = (
    "clavicle_gain",
    "clavicle_elev_limits_deg",
    "clavicle_protract_limits_deg",
)

BUILTIN_DENOISE_STRATEGIES: tuple[str, ...] = ("fixed", "adaptive")
DEFAULT_DENOISE_MODE = "adaptive"
DEFAULT_SMOOTH_SIGMA = 1.2
DEFAULT_DENOISE_TAU_STILL_S = 0.08
DEFAULT_DENOISE_TAU_FAST_S = 0.015
DEFAULT_DENOISE_V_REF_MPS = 0.5
DEFAULT_DENOISE_VEL_SMOOTH_S = 0.03
DENOISE_TAU_ORDER_TOL = 1e-12

DEFAULT_FOOT_CONTACT_LOW = 0.25
DEFAULT_FOOT_CONTACT_HIGH = 0.65
DEFAULT_FOOT_CONTACT_HEIGHT_LOW_M = 0.05
DEFAULT_FOOT_CONTACT_HEIGHT_HIGH_M = 0.11
DEFAULT_FOOT_PENETRATION_RAMP_M = 0.015
DEFAULT_FLOOR_Z_M = 0.002
DEFAULT_PLANT_HEIGHT_THRESH_M = 0.045
DEFAULT_PLANT_SPEED_THRESH_MPS = 0.28
DEFAULT_PLANT_MIN_FRAMES = 3
DEFAULT_PLANT_BLEND_FRAMES = 2

BUILTIN_POSTURE_MODIFIERS: tuple[str, ...] = (
    "head_forward_gaze",
    "weapon_floor_clamp",
)
VALID_POSTURE_MODIFIER_PHASES: tuple[str, ...] = (
    "pre_arm",
    "pre_weapon_solve",
    "post_arm",
)
SOLVER_SUPPORTED_BUILTIN_MODIFIERS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "motion": BUILTIN_POSTURE_MODIFIERS,
        "fbx": BUILTIN_POSTURE_MODIFIERS,
    }
)

DEFAULT_SOURCE_OPTIONAL_PREFIXES: tuple[str, ...] = ("",)
DEFAULT_SOURCE_FACING_BONES: Mapping[str, str] = MappingProxyType({"foot": "LeftFoot", "toe": "LeftToeBase"})
DEFAULT_SOURCE_LEG_REF_BONES: Mapping[str, str] = MappingProxyType(
    {"hips": "Hips", "ankle_l": "LeftFoot", "ankle_r": "RightFoot"}
)
DEFAULT_SOURCE_AXIAL_ALIGN_KEYS: tuple[str, ...] = (
    "upper_arm.L",
    "forearm.L",
    "hand.L",
    "upper_arm.R",
    "forearm.R",
    "hand.R",
)

BUILTIN_WEAPON_STRATEGIES: tuple[str, ...] = ("wrist_diff", "planar_fit", "world_axis")

# Reconciled Retargeting Domain Generic Weapon-Strategy & Coupling Policy Defaults (Move-Agnostic Core)
DEFAULT_ARC_RADIUS_M = 0.41
DEFAULT_MIN_HAND_SEP_M = 0.28
DEFAULT_MAX_HAND_SEP_M = 0.56
DEFAULT_PELVIS_SHARE = 0.45
DEFAULT_GUARD_DIST_M = 0.33
DEFAULT_GUARD_X_OFFSET_M = 0.0
DEFAULT_PLANE_Z_BLEND_ARC = 0.6
DEFAULT_PLANE_Z_BLEND_GUARD = 0.35
DEFAULT_L_REACH_RATIO = 0.89
# Dimensionless rail fractions along `WeaponSpec.rail_bounds_y` (scale across any weapon length)
DEFAULT_S_R_RAIL_RATIO_LEFT_FRONT = -0.54
DEFAULT_S_R_RAIL_RATIO_RIGHT_FRONT = 0.15
DEFAULT_CARRY_RAIL_RATIO = -0.36
DEFAULT_MAX_PITCH_DEG = 14.0
DEFAULT_HAND_SEP_STANDARD = 0.34
DEFAULT_DIR_SMOOTH_PLANAR_FIT = 2.2
DEFAULT_DIR_SMOOTH_WRIST_DIFF = 1.8

DEFAULT_CARRY_HAND = "R"
DEFAULT_FRONT_HAND = "L"
DEFAULT_CARRY_ABDUCTION_DEG = 14.0
DEFAULT_MAX_WRIST_BEND_DEG = 30.0
DEFAULT_R_GRIP_SIGN = 1.0
DEFAULT_L_GRIP_SIGN = -1.0
DEFAULT_PALM_WEIGHT_WITH_OBS = 180.0
DEFAULT_PALM_WEIGHT_NO_OBS = 4.0
DEFAULT_TW_FREE_DEG_WITH_OBS = 148.0
DEFAULT_TW_FREE_DEG_NO_OBS = 95.0

DEFAULT_HEAD_FORWARD_WEIGHT = 0.85
DEFAULT_WEAPON_FLOOR_Z_M = 0.028
DEFAULT_JUMP_SCALE = 1.0
DEFAULT_AIRBORNE_THRESH_M = 0.015
DEFAULT_XY_MOTION_SCALE = 0.35
VALID_YAW_ALIGN_MODES: tuple[str, ...] = ("auto", "mid_clip", "start_pose")
DEFAULT_YAW_ALIGN_MODE = "auto"
AUTO_YAW_MID_WINDOW_DIV = 5  # Mid-clip facing window denominator ([1/5..4/5] = 20%..80%)
AUTO_YAW_SPIN_SPAN_DEG = 120.0  # Unwrapped heading span threshold (deg) selecting start_pose in auto mode
AUTO_YAW_START_FRAMES = 3  # Opening frame count averaged by yaw_align_mode='start_pose'

VALID_WORLD_AXIS_ANCHOR_XY_MODES: tuple[str, ...] = ("start_midpoint", "mean_midpoint")
VALID_WORLD_AXIS_ANCHOR_Z_MODES: tuple[str, ...] = ("floor_contact", "mean_midpoint")
DEFAULT_WORLD_AXIS_VEC: tuple[float, float, float] = (0.0, 0.0, 1.0)
WORLD_AXIS_VERTICAL_DOT_MIN = 0.9  # Minimum |u_axis · (0,0,1)| classifying axis_world as vertical
DEFAULT_WORLD_AXIS_MIN_BODY_CLEARANCE_M = 0.22  # Default minimum torso/head radial clearance from world_axis shaft (m)
DEFAULT_FPS_OUT = 60.0
BLENDER_MAX_FPS = 32_767  # Blender 5.2 RenderSettings.fps RNA hard maximum
DEFAULT_ROOT_XY_SCALE = 1.0
DEFAULT_LOOP_BLEND_FRAMES = 4

# Core physical contact-topology Motion Quality Gate baseline constants (`unarmed`, `weapon_carry`, `weapon_2hand`)
DEFAULT_QUALITY_GATE_MAX_ACTIVE_ELEV_DEG = 90.0
DEFAULT_QUALITY_GATE_MAX_WB_DEG = 35.0
DEFAULT_QUALITY_GATE_MAX_GE_CM = 1.2
DEFAULT_QUALITY_GATE_MIN_CHEST_CM = 18.0
DEFAULT_QUALITY_GATE_MIN_SOLE_CM = -2.0
QUALITY_GATE_UNARMED_MAX_GE_CM = 999.0

LEGACY_ACTION_RECIPE_KEYS: Mapping[str, str] = MappingProxyType(
    {
        "weapon_mode": "weapon_strategy",
        "axis_source": "weapon_strategy",
        "staff_chest_angle_deg": "strategy_params (with a --plugin weapon_strategy)",
        "staff_elev_deg": "strategy_params (with a --plugin weapon_strategy)",
        "stabilize_clavicles": "clavicle_mode ('ik_elevate')",
        "retarget_clavicles": "clavicle_mode ('source_2dof')",
        "overhead_cleave_align": "posture_modifiers (via a --plugin posture modifier)",
        "head_forward_align": "posture_modifiers (['head_forward_gaze'])",
    }
)

METADATA_ACTION_RECIPE_KEYS: frozenset[str] = frozenset(
    {"tag", "notes", "status", "tuning_notes", "description", "_meta", "plugin_params"}
)

_SHARED_STRATEGY_KEYS: frozenset[str] = frozenset(
    {
        "anchor_mode",
        "clavicle_elev_limits_deg",
        "clavicle_gain",
        "clavicle_mode",
        "clavicle_protract_limits_deg",
        "dir_smooth_sigma",
        "front_hand",
        "hand_sep",
        "max_pitch_deg",
        "max_sep",
        "min_sep",
        "posture_modifiers",
        "strategy_params",
    }
)

MOTION_RECIPE_KEYS: frozenset[str] = frozenset(
    {
        *_SHARED_STRATEGY_KEYS,
        *METADATA_ACTION_RECIPE_KEYS,
        "action",
        "airborne_thresh_m",
        "arm_mode",
        "carry_abduction_deg",
        "carry_hand",
        "carry_rail_pos",
        "conf_gate_palm",
        "denoise_mode",
        "denoise_tau_fast_s",
        "denoise_tau_still_s",
        "denoise_v_ref_mps",
        "f_end",
        "f_start",
        "foot_contact_high",
        "foot_contact_low",
        "quality_gate",
        "head_forward_weight",
        "jump_scale",
        "l_grip_sign",
        "l_preset",
        "l_reach_ratio",
        "max_wrist_bend_deg",
        "npz",
        "palm_weight",
        "ping_pong_loop",
        "plane_z",
        "plane_z_blend",
        "plant_both_feet",
        "r_grip_sign",
        "r_preset",
        "s_l_rail_fixed",
        "s_r_rail",
        "smooth_sigma",
        "t_end",
        "t_start",
        "target_frames",
        "timing_knots",
        "tw_free_deg",
        "use_finger_curl",
        "use_foot_contact_grounding",
        "use_hand_obs",
        "use_video_jump",
        "use_video_pitch",
        "weapon_floor_z",
        "weapon_strategy",
        "xy_motion_scale",
        "yaw_align_mode",
        "yaw_deg",
    }
)

FBX_RECIPE_KEYS: frozenset[str] = frozenset(
    {
        *_SHARED_STRATEGY_KEYS,
        *METADATA_ACTION_RECIPE_KEYS,
        "action",
        "arm_mode",
        "carry_abduction_deg",
        "carry_flip_axis",
        "carry_hand",
        "carry_min_lateral_m",
        "carry_pitch_deg",
        "carry_rail_pos",
        "carry_roll_deg",
        "carry_yaw_deg",
        "f_end",
        "f_start",
        "fbx",
        "finger_mode",
        "floor_z",
        "foot_ik",
        "fps_out",
        "quality_gate",
        "head_forward_weight",
        "l_grip_sign",
        "l_preset",
        "l_reach_ratio",
        "loop_blend_frames",
        "loop_seamless",
        "max_wrist_bend_deg",
        "plane_z",
        "plane_z_blend",
        "plant_blend_frames",
        "plant_both_feet",
        "plant_height_thresh_m",
        "plant_min_frames",
        "plant_speed_thresh_mps",
        "r_grip_sign",
        "r_preset",
        "root_motion",
        "root_xy_scale",
        "s_l_rail_fixed",
        "s_r_rail",
        "source_profile",
        "t_end",
        "t_start",
        "target_frames",
        "timing_knots",
        "weapon_floor_z",
        "weapon_strategy",
        "yaw_deg",
    }
)


def _freeze_str_candidates_map(
    raw: Any,
    field_name: str,
    *,
    require_nonempty: bool = False,
) -> Mapping[str, tuple[str, ...]]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field_name} must be a JSON object mapping, got {type(raw).__name__}")
    if require_nonempty and not raw:
        raise ValueError(f"{field_name} must not be empty.")
    out: dict[str, tuple[str, ...]] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{field_name} keys must be non-empty strings, got {k!r}")
        if isinstance(v, str):
            cands = (v.strip(),)
        elif isinstance(v, (list, tuple)) and len(v) > 0:
            if any(not isinstance(item, str) or not item.strip() for item in v):
                raise ValueError(f"{field_name}[{k!r}] entries must be non-empty strings, got {v!r}")
            cands = tuple(item.strip() for item in v)
        else:
            raise ValueError(f"{field_name}[{k!r}] must be a non-empty string or list of strings, got {v!r}")
        if any(not c for c in cands):
            raise ValueError(f"{field_name}[{k!r}] must contain non-empty strings, got {v!r}")
        out[k.strip()] = cands
    return MappingProxyType(out)


def _freeze_str_map_strict(raw: Any, field_name: str) -> Mapping[str, str]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field_name} must be a mapping of string -> string, got {type(raw).__name__}")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{field_name} keys must be non-empty strings, got {k!r}")
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{field_name}[{k!r}] must be a non-empty string, got {v!r}")
        out[k.strip()] = v.strip()
    return MappingProxyType(out)


@dataclass(frozen=True, slots=True)
class SourceProfile:
    """Declarative external FBX/mocap source skeleton contract (backed by `configs/source_profiles/*.json`)."""

    name: str
    body_map: Mapping[str, tuple[str, ...]]
    description: str = ""
    optional_prefixes: tuple[str, ...] = DEFAULT_SOURCE_OPTIONAL_PREFIXES
    prefix_regex: str = ""
    facing_bones: Mapping[str, str] = field(default_factory=lambda: DEFAULT_SOURCE_FACING_BONES)
    leg_reference_bones: Mapping[str, str] = field(default_factory=lambda: DEFAULT_SOURCE_LEG_REF_BONES)
    axial_align_keys: tuple[str, ...] = DEFAULT_SOURCE_AXIAL_ALIGN_KEYS
    finger_map: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"SourceProfile.name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.description, str):
            raise ValueError(f"SourceProfile.description must be a string, got {type(self.description).__name__}")
        if not isinstance(self.optional_prefixes, (list, tuple)) or any(
            not isinstance(p, str) for p in self.optional_prefixes
        ):
            raise ValueError(
                f"SourceProfile.optional_prefixes must be a sequence of strings, got {self.optional_prefixes!r}"
            )
        if not isinstance(self.prefix_regex, str):
            raise ValueError(f"SourceProfile.prefix_regex must be a string, got {type(self.prefix_regex).__name__}")
        if self.prefix_regex:
            try:
                re.compile(self.prefix_regex)
            except re.error as exc:
                raise ValueError(f"Invalid SourceProfile.prefix_regex={self.prefix_regex!r}: {exc}") from exc
        if not isinstance(self.axial_align_keys, (list, tuple)) or any(
            not isinstance(k, str) or not k.strip() for k in self.axial_align_keys
        ):
            raise ValueError(
                f"SourceProfile.axial_align_keys must be a sequence of non-empty strings, got {self.axial_align_keys!r}"
            )
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "optional_prefixes", tuple(self.optional_prefixes))
        object.__setattr__(self, "axial_align_keys", tuple(k.strip() for k in self.axial_align_keys))
        object.__setattr__(self, "body_map", _freeze_str_candidates_map(self.body_map, "source_profile.body_map", require_nonempty=True))
        object.__setattr__(self, "finger_map", _freeze_str_candidates_map(self.finger_map, "source_profile.finger_map", require_nonempty=False))
        object.__setattr__(self, "facing_bones", _freeze_str_map_strict(self.facing_bones, "source_profile.facing_bones"))
        object.__setattr__(self, "leg_reference_bones", _freeze_str_map_strict(self.leg_reference_bones, "source_profile.leg_reference_bones"))

    @classmethod
    def from_dict(cls, raw: Any, *, default_name: str = "", source: str = "") -> SourceProfile:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Source profile must be a JSON object{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "source_profile", source)
        if "body_map" not in raw or not isinstance(raw["body_map"], Mapping):
            raise ValueError(f"Source profile missing 'body_map' dictionary{ctx}")
        kwargs: dict[str, Any] = {"body_map": raw["body_map"]}
        if "name" in raw:
            kwargs["name"] = raw["name"]
        elif default_name:
            kwargs["name"] = default_name
        else:
            raise ValueError(f"Source profile missing 'name'{ctx}")
        for key in (
            "description",
            "optional_prefixes",
            "prefix_regex",
            "facing_bones",
            "leg_reference_bones",
            "axial_align_keys",
            "finger_map",
        ):
            if key in raw:
                kwargs[key] = raw[key]
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path) -> SourceProfile:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Source profile not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data, default_name=p.stem, source=str(p))

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "optional_prefixes": list(self.optional_prefixes),
            "prefix_regex": self.prefix_regex,
            "facing_bones": dict(self.facing_bones),
            "leg_reference_bones": dict(self.leg_reference_bones),
            "axial_align_keys": list(self.axial_align_keys),
            "body_map": {k: list(v) for k, v in self.body_map.items()},
            "finger_map": {k: list(v) for k, v in self.finger_map.items()},
        }


def coerce_source_profile(profile: SourceProfile | Mapping[str, Any], *, source: str = "") -> SourceProfile:
    """Normalize a typed `SourceProfile` or raw mapping into a validated frozen `SourceProfile`."""
    if isinstance(profile, SourceProfile):
        return profile
    return SourceProfile.from_dict(profile, default_name="inline_source", source=source)


@dataclass(frozen=True, slots=True)
class QualityGateContract:
    """Typed Motion Quality Gate biomechanical & gameplay contract."""

    name: str
    require_weapon: bool = True
    weapon_hands: str | None = None
    min_sweep_az_deg: float = 0.0
    max_active_elev_deg: float = DEFAULT_QUALITY_GATE_MAX_ACTIVE_ELEV_DEG
    min_peak_angvel_dps: float = 0.0
    max_wb_deg: float = DEFAULT_QUALITY_GATE_MAX_WB_DEG
    max_ge_cm: float = DEFAULT_QUALITY_GATE_MAX_GE_CM
    min_chest_cm: float = DEFAULT_QUALITY_GATE_MIN_CHEST_CM
    min_sole_cm: float = DEFAULT_QUALITY_GATE_MIN_SOLE_CM

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"QualityGateContract.name must be a non-empty string, got {self.name!r}")
        object.__setattr__(self, "name", self.name.strip())
        _validate_strict_bool(self.require_weapon, "quality_gate.require_weapon")
        if self.weapon_hands is not None:
            if not isinstance(self.weapon_hands, str) or self.weapon_hands.strip() not in VALID_WEAPON_HANDS_MODES:
                raise ValueError(
                    f"quality_gate.weapon_hands must be one of {VALID_WEAPON_HANDS_MODES}, got {self.weapon_hands!r}"
                )
            object.__setattr__(self, "weapon_hands", self.weapon_hands.strip())
        object.__setattr__(self, "min_sweep_az_deg", validate_non_negative_float(self.min_sweep_az_deg, "quality_gate.min_sweep_az_deg"))
        elev = validate_finite_float(self.max_active_elev_deg, "quality_gate.max_active_elev_deg", positive=True)
        if elev > DEFAULT_QUALITY_GATE_MAX_ACTIVE_ELEV_DEG:
            raise ValueError(
                f"quality_gate.max_active_elev_deg ({elev}) must be <= {DEFAULT_QUALITY_GATE_MAX_ACTIVE_ELEV_DEG}."
            )
        object.__setattr__(self, "max_active_elev_deg", elev)
        object.__setattr__(self, "min_peak_angvel_dps", validate_non_negative_float(self.min_peak_angvel_dps, "quality_gate.min_peak_angvel_dps"))
        object.__setattr__(self, "max_wb_deg", validate_finite_float(self.max_wb_deg, "quality_gate.max_wb_deg", positive=True))
        object.__setattr__(self, "max_ge_cm", validate_non_negative_float(self.max_ge_cm, "quality_gate.max_ge_cm"))
        object.__setattr__(self, "min_chest_cm", validate_finite_float(self.min_chest_cm, "quality_gate.min_chest_cm"))
        object.__setattr__(self, "min_sole_cm", validate_finite_float(self.min_sole_cm, "quality_gate.min_sole_cm"))

    def effective_weapon_hands(self, has_weapon: bool) -> str:
        if self.weapon_hands is not None:
            return self.weapon_hands
        return "both" if has_weapon else "none"

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> QualityGateContract:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"QualityGateContract must be a mapping{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "quality_gate", source)
        if "name" not in raw:
            raise ValueError(f"QualityGateContract missing required 'name'{ctx}")
        return cls(**dict(raw))

    def with_overrides(self, overrides: Mapping[str, Any], *, name: str | None = None, source: str = "") -> QualityGateContract:
        if not isinstance(overrides, Mapping):
            raise ValueError(f"QualityGateContract overrides must be a mapping, got {type(overrides).__name__}")
        allowed = _field_names(type(self)) | {"preset"}
        _check_unknown_keys(overrides, allowed, "quality_gate", source)
        merged = self.to_json_dict()
        for k, v in overrides.items():
            if k == "preset":
                continue
            merged[k] = v
        if name is not None:
            merged["name"] = name
        return QualityGateContract.from_dict(merged, source=source)

    def to_json_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "require_weapon": self.require_weapon,
        }
        if self.weapon_hands is not None:
            out["weapon_hands"] = self.weapon_hands
        out.update(
            {
                "min_sweep_az_deg": self.min_sweep_az_deg,
                "max_active_elev_deg": self.max_active_elev_deg,
                "min_peak_angvel_dps": self.min_peak_angvel_dps,
                "max_wb_deg": self.max_wb_deg,
                "max_ge_cm": self.max_ge_cm,
                "min_chest_cm": self.min_chest_cm,
                "min_sole_cm": self.min_sole_cm,
            }
        )
        return out


CORE_QUALITY_GATE_CONTRACTS: Mapping[str, QualityGateContract] = MappingProxyType(
    {
        "unarmed": QualityGateContract(
            name="unarmed",
            require_weapon=False,
            weapon_hands="none",
            min_sweep_az_deg=0.0,
            max_active_elev_deg=DEFAULT_QUALITY_GATE_MAX_ACTIVE_ELEV_DEG,
            min_peak_angvel_dps=0.0,
            max_wb_deg=DEFAULT_QUALITY_GATE_MAX_WB_DEG,
            max_ge_cm=QUALITY_GATE_UNARMED_MAX_GE_CM,
            min_chest_cm=DEFAULT_QUALITY_GATE_MIN_CHEST_CM,
            min_sole_cm=DEFAULT_QUALITY_GATE_MIN_SOLE_CM,
        ),
        "weapon_carry": QualityGateContract(
            name="weapon_carry",
            require_weapon=True,
            weapon_hands=DEFAULT_CARRY_HAND,
            min_sweep_az_deg=0.0,
            max_active_elev_deg=DEFAULT_QUALITY_GATE_MAX_ACTIVE_ELEV_DEG,
            min_peak_angvel_dps=0.0,
            max_wb_deg=DEFAULT_QUALITY_GATE_MAX_WB_DEG,
            max_ge_cm=DEFAULT_QUALITY_GATE_MAX_GE_CM,
            min_chest_cm=DEFAULT_QUALITY_GATE_MIN_CHEST_CM,
            min_sole_cm=DEFAULT_QUALITY_GATE_MIN_SOLE_CM,
        ),
        "weapon_2hand": QualityGateContract(
            name="weapon_2hand",
            require_weapon=True,
            weapon_hands="both",
            min_sweep_az_deg=0.0,
            max_active_elev_deg=DEFAULT_QUALITY_GATE_MAX_ACTIVE_ELEV_DEG,
            min_peak_angvel_dps=0.0,
            max_wb_deg=DEFAULT_QUALITY_GATE_MAX_WB_DEG,
            max_ge_cm=DEFAULT_QUALITY_GATE_MAX_GE_CM,
            min_chest_cm=DEFAULT_QUALITY_GATE_MIN_CHEST_CM,
            min_sole_cm=DEFAULT_QUALITY_GATE_MIN_SOLE_CM,
        ),
    }
)

BUILTIN_QUALITY_GATE_CONTRACTS: tuple[str, ...] = tuple(CORE_QUALITY_GATE_CONTRACTS.keys())
_SINGLE_QUALITY_GATE_CONTRACT_INDICATOR_KEYS: frozenset[str] = frozenset(
    {
        "require_weapon",
        "weapon_hands",
        "min_sweep_az_deg",
        "max_active_elev_deg",
        "min_peak_angvel_dps",
        "max_wb_deg",
        "max_ge_cm",
        "min_chest_cm",
        "min_sole_cm",
    }
)


def default_quality_gate_contract_for_arm_mode(arm_mode: str, *, carry_hand: str = DEFAULT_CARRY_HAND) -> str | dict[str, Any]:
    """Return the baseline Motion Quality Gate preset name (`str`) or override dict (`dict`) for an `arm_mode`."""
    mode = str(arm_mode).strip()
    if mode in ("fk", "ik-hand"):
        return "unarmed"
    if mode == "weapon-carry":
        hand = str(carry_hand).strip().upper()
        if hand not in VALID_HAND_SIDES:
            raise ValueError(f"Invalid carry_hand={carry_hand!r}; expected one of {VALID_HAND_SIDES}")
        return {"preset": "weapon_carry", "weapon_hands": hand}
    if mode == "weapon-2hand":
        return "weapon_2hand"
    raise ValueError(f"Invalid arm_mode={arm_mode!r}; expected one of {VALID_ARM_MODES}")


def parse_quality_gate_contracts_mapping(raw: Any, *, source: str = "", default_single_name: str = "custom") -> dict[str, QualityGateContract]:
    """Parse either a single `QualityGateContract` JSON object or a named `{name: contract}` pack fail-closed."""
    ctx = f" in {source}" if source else ""
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"QualityGateContract JSON{ctx} must be a non-empty JSON object.")
    raw_keys = set(raw.keys())
    if (raw_keys & _SINGLE_QUALITY_GATE_CONTRACT_INDICATOR_KEYS) or (
        raw_keys == {"name"} and isinstance(raw.get("name"), str)
    ):
        single_payload = dict(raw)
        if "name" not in single_payload:
            single_payload["name"] = default_single_name
        contract = QualityGateContract.from_dict(single_payload, source=source)
        return {contract.name: contract}
    out: dict[str, QualityGateContract] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"QualityGateContract pack key{ctx} must be a non-empty string, got {key!r}")
        cname = key.strip()
        if not isinstance(val, Mapping):
            raise ValueError(
                f"QualityGateContract entry {cname!r}{ctx} must be a JSON object, got {type(val).__name__}"
            )
        entry = dict(val)
        if "name" in entry:
            entry_name = _require_nonempty_str(entry["name"], f"quality_gate[{cname}].name")
            if entry_name != cname:
                raise ValueError(
                    f"QualityGateContract pack key {cname!r} disagrees with entry name {entry_name!r}{ctx}."
                )
        else:
            entry["name"] = cname
        out[cname] = QualityGateContract.from_dict(entry, source=f"{source}#{cname}" if source else cname)
    return out


def load_quality_gate_contracts_json(path: str | Path) -> dict[str, QualityGateContract]:
    """Load and validate a single `QualityGateContract` or named contract pack from a UTF-8 JSON file."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"QualityGateContract JSON not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    return parse_quality_gate_contracts_mapping(raw, source=str(p), default_single_name=p.stem)


QUALITY_GATE_SCORECARD_PILLAR_KEYS: tuple[str, ...] = (
    "gameplay_contract",
    "biomechanics",
    "weapon_lock",
)


def validate_quality_gate_scorecard(
    raw: Any,
    *,
    source: str | Path = "",
) -> dict[str, bool]:
    """Validate a Motion Quality Gate scorecard JSON payload fail-closed.

    Enforces:
      - Top-level JSON object (``Mapping``).
      - Strict JSON booleans (``isinstance(v, bool)``) for ``overall_pass`` and
        ``pass`` inside ``gameplay_contract``, ``biomechanics``, and ``weapon_lock``.
      - Canonical conjunction invariant:
        ``overall_pass == (gameplay_contract.pass and biomechanics.pass and weapon_lock.pass)``.
    """
    ctx = f" ({source})" if str(source) else ""
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Malformed Motion Quality Gate scorecard{ctx}: expected top-level JSON object, "
            f"got {type(raw).__name__}."
        )
    if "overall_pass" not in raw:
        raise ValueError(
            f"Malformed Motion Quality Gate scorecard{ctx}: missing required boolean field 'overall_pass'."
        )
    overall_pass = raw["overall_pass"]
    if not isinstance(overall_pass, bool):
        raise ValueError(
            f"Malformed Motion Quality Gate scorecard{ctx}: field 'overall_pass' must be a JSON boolean, "
            f"got {type(overall_pass).__name__} ({overall_pass!r})."
        )

    pillar_pass: dict[str, bool] = {}
    for section in QUALITY_GATE_SCORECARD_PILLAR_KEYS:
        sec_obj = raw.get(section)
        if not isinstance(sec_obj, Mapping):
            raise ValueError(
                f"Malformed Motion Quality Gate scorecard{ctx}: missing or non-object section '{section}'."
            )
        if "pass" not in sec_obj:
            raise ValueError(
                f"Malformed Motion Quality Gate scorecard{ctx}: missing required boolean field '{section}.pass'."
            )
        sec_val = sec_obj["pass"]
        if not isinstance(sec_val, bool):
            raise ValueError(
                f"Malformed Motion Quality Gate scorecard{ctx}: field '{section}.pass' must be a JSON boolean, "
                f"got {type(sec_val).__name__} ({sec_val!r})."
            )
        pillar_pass[section] = sec_val

    expected_overall = (
        pillar_pass["gameplay_contract"]
        and pillar_pass["biomechanics"]
        and pillar_pass["weapon_lock"]
    )
    if overall_pass != expected_overall:
        pillar_summary = ", ".join(f"{s}.pass={pillar_pass[s]}" for s in QUALITY_GATE_SCORECARD_PILLAR_KEYS)
        raise ValueError(
            f"Inconsistent Motion Quality Gate scorecard{ctx}: overall_pass={overall_pass} conflicts with "
            f"pillar conjunction ({pillar_summary}; expected overall_pass={expected_overall})."
        )

    return {
        "overall_pass": overall_pass,
        "gameplay_pass": pillar_pass["gameplay_contract"],
        "biomechanics_pass": pillar_pass["biomechanics"],
        "weapon_lock_pass": pillar_pass["weapon_lock"],
    }


def _validate_clavicle_limit_pair(val: Any, field_name: str) -> tuple[float, float]:
    lo, hi = validate_vec2_finite(val, field_name)
    if lo < -CLAVICLE_LIMIT_BOUND_DEG or hi > CLAVICLE_LIMIT_BOUND_DEG or lo > hi:
        raise ValueError(
            f"{field_name} must satisfy -{CLAVICLE_LIMIT_BOUND_DEG} <= min_deg <= max_deg <= "
            f"{CLAVICLE_LIMIT_BOUND_DEG}, got [{lo}, {hi}]"
        )
    return (lo, hi)


@dataclass(frozen=True, slots=True)
class ClaviclePolicy:
    """Category-2 declarative clavicle retargeting policy."""

    mode: str = DEFAULT_CLAVICLE_MODE
    gain: float = DEFAULT_CLAVICLE_GAIN
    elev_limits_deg: tuple[float, float] = DEFAULT_CLAVICLE_ELEV_LIMITS_DEG
    protract_limits_deg: tuple[float, float] = DEFAULT_CLAVICLE_PROTRACT_LIMITS_DEG

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode.strip() not in VALID_CLAVICLE_MODES:
            raise ValueError(f"Invalid clavicle_mode={self.mode!r}; expected one of {VALID_CLAVICLE_MODES}")
        object.__setattr__(self, "mode", self.mode.strip())
        gain_f = validate_finite_float(self.gain, "clavicle_gain", positive=True)
        if gain_f > MAX_CLAVICLE_GAIN:
            raise ValueError(f"clavicle_gain must lie in (0.0, {MAX_CLAVICLE_GAIN}], got {self.gain!r}")
        object.__setattr__(self, "gain", gain_f)
        object.__setattr__(
            self,
            "elev_limits_deg",
            _validate_clavicle_limit_pair(self.elev_limits_deg, "clavicle_elev_limits_deg"),
        )
        object.__setattr__(
            self,
            "protract_limits_deg",
            _validate_clavicle_limit_pair(self.protract_limits_deg, "clavicle_protract_limits_deg"),
        )

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> ClaviclePolicy:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping for ClaviclePolicy{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "clavicle_policy", source)
        return cls(**dict(raw))

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "gain": self.gain,
            "elev_limits_deg": list(self.elev_limits_deg),
            "protract_limits_deg": list(self.protract_limits_deg),
        }


@dataclass(frozen=True, slots=True)
class DenoisePolicy:
    """Category-2 zero-phase temporal denoise policy."""

    mode: str = DEFAULT_DENOISE_MODE
    smooth_sigma: float = DEFAULT_SMOOTH_SIGMA
    tau_still_s: float = DEFAULT_DENOISE_TAU_STILL_S
    tau_fast_s: float = DEFAULT_DENOISE_TAU_FAST_S
    v_ref_mps: float = DEFAULT_DENOISE_V_REF_MPS
    vel_smooth_s: float = DEFAULT_DENOISE_VEL_SMOOTH_S

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or not self.mode.strip():
            raise ValueError(f"denoise_mode must be a non-empty string, got {self.mode!r}")
        object.__setattr__(self, "mode", self.mode.strip())
        sm = validate_non_negative_float(self.smooth_sigma, "smooth_sigma")
        ts = validate_non_negative_float(self.tau_still_s, "denoise_tau_still_s")
        tf = validate_non_negative_float(self.tau_fast_s, "denoise_tau_fast_s")
        vr = validate_finite_float(self.v_ref_mps, "denoise_v_ref_mps", positive=True)
        vs = validate_non_negative_float(self.vel_smooth_s, "vel_smooth_s")
        if ts > MAX_SMOOTH_TAU_S:
            raise ValueError(f"denoise_tau_still_s ({ts}) must be <= {MAX_SMOOTH_TAU_S} s.")
        if tf > ts + DENOISE_TAU_ORDER_TOL:
            raise ValueError(f"denoise_tau_fast_s ({tf}) must be <= denoise_tau_still_s ({ts}).")
        object.__setattr__(self, "smooth_sigma", sm)
        object.__setattr__(self, "tau_still_s", ts)
        object.__setattr__(self, "tau_fast_s", tf)
        object.__setattr__(self, "v_ref_mps", vr)
        object.__setattr__(self, "vel_smooth_s", vs)

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> DenoisePolicy:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping for DenoisePolicy{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "denoise_policy", source)
        return cls(**dict(raw))

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "smooth_sigma": self.smooth_sigma,
            "tau_still_s": self.tau_still_s,
            "tau_fast_s": self.tau_fast_s,
            "v_ref_mps": self.v_ref_mps,
            "vel_smooth_s": self.vel_smooth_s,
        }


@dataclass(frozen=True, slots=True)
class FootContactPolicy:
    """Category-2 foot-contact grounding & FBX stance-plant policy defaults."""

    use_foot_contact_grounding: bool = False
    foot_contact_low: float = DEFAULT_FOOT_CONTACT_LOW
    foot_contact_high: float = DEFAULT_FOOT_CONTACT_HIGH
    height_low_m: float = DEFAULT_FOOT_CONTACT_HEIGHT_LOW_M
    height_high_m: float = DEFAULT_FOOT_CONTACT_HEIGHT_HIGH_M
    penetration_ramp_m: float = DEFAULT_FOOT_PENETRATION_RAMP_M
    floor_z: float = DEFAULT_FLOOR_Z_M
    plant_height_thresh_m: float = DEFAULT_PLANT_HEIGHT_THRESH_M
    plant_speed_thresh_mps: float = DEFAULT_PLANT_SPEED_THRESH_MPS
    plant_min_frames: int = DEFAULT_PLANT_MIN_FRAMES
    plant_blend_frames: int = DEFAULT_PLANT_BLEND_FRAMES

    def __post_init__(self) -> None:
        _validate_strict_bool(self.use_foot_contact_grounding, "use_foot_contact_grounding")
        lo = validate_unit_interval(self.foot_contact_low, "foot_contact_low")
        hi = validate_unit_interval(self.foot_contact_high, "foot_contact_high")
        if lo >= hi:
            raise ValueError(f"foot_contact_low ({lo}) must be strictly less than foot_contact_high ({hi}).")
        h_lo = validate_non_negative_float(self.height_low_m, "height_low_m")
        h_hi = validate_non_negative_float(self.height_high_m, "height_high_m")
        if h_hi <= h_lo:
            raise ValueError(f"height_high_m ({h_hi}) must be > height_low_m ({h_lo}).")
        object.__setattr__(self, "foot_contact_low", lo)
        object.__setattr__(self, "foot_contact_high", hi)
        object.__setattr__(self, "height_low_m", h_lo)
        object.__setattr__(self, "height_high_m", h_hi)
        object.__setattr__(self, "penetration_ramp_m", validate_finite_float(self.penetration_ramp_m, "penetration_ramp_m", positive=True))
        object.__setattr__(self, "floor_z", validate_finite_float(self.floor_z, "floor_z"))
        object.__setattr__(self, "plant_height_thresh_m", validate_non_negative_float(self.plant_height_thresh_m, "plant_height_thresh_m"))
        object.__setattr__(self, "plant_speed_thresh_mps", validate_non_negative_float(self.plant_speed_thresh_mps, "plant_speed_thresh_mps"))
        object.__setattr__(self, "plant_min_frames", validate_int(self.plant_min_frames, "plant_min_frames", min_value=1))
        object.__setattr__(self, "plant_blend_frames", validate_int(self.plant_blend_frames, "plant_blend_frames", min_value=0))

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> FootContactPolicy:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping for FootContactPolicy{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "foot_contact_policy", source)
        return cls(**dict(raw))

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "use_foot_contact_grounding": self.use_foot_contact_grounding,
            "foot_contact_low": self.foot_contact_low,
            "foot_contact_high": self.foot_contact_high,
            "height_low_m": self.height_low_m,
            "height_high_m": self.height_high_m,
            "penetration_ramp_m": self.penetration_ramp_m,
            "floor_z": self.floor_z,
            "plant_height_thresh_m": self.plant_height_thresh_m,
            "plant_speed_thresh_mps": self.plant_speed_thresh_mps,
            "plant_min_frames": self.plant_min_frames,
            "plant_blend_frames": self.plant_blend_frames,
        }


@dataclass(frozen=True, slots=True)
class WeaponStrategyPolicyDefaults:
    """Category-2 generic geometric weapon-strategy & torso/wrist anchor defaults (zero concrete combat moves)."""

    arc_radius: float = DEFAULT_ARC_RADIUS_M
    min_sep: float = DEFAULT_MIN_HAND_SEP_M
    max_sep: float = DEFAULT_MAX_HAND_SEP_M
    pelvis_share: float = DEFAULT_PELVIS_SHARE
    guard_dist_m: float = DEFAULT_GUARD_DIST_M
    guard_x_offset_m: float = DEFAULT_GUARD_X_OFFSET_M
    plane_z_blend_arc: float = DEFAULT_PLANE_Z_BLEND_ARC
    plane_z_blend_guard: float = DEFAULT_PLANE_Z_BLEND_GUARD
    l_reach_ratio: float = DEFAULT_L_REACH_RATIO
    s_r_rail_ratio_left_front: float = DEFAULT_S_R_RAIL_RATIO_LEFT_FRONT
    s_r_rail_ratio_right_front: float = DEFAULT_S_R_RAIL_RATIO_RIGHT_FRONT
    max_pitch_deg: float = DEFAULT_MAX_PITCH_DEG
    hand_sep_standard: float = DEFAULT_HAND_SEP_STANDARD
    dir_smooth_planar_fit: float = DEFAULT_DIR_SMOOTH_PLANAR_FIT
    dir_smooth_wrist_diff: float = DEFAULT_DIR_SMOOTH_WRIST_DIFF

    def __post_init__(self) -> None:
        min_s = validate_finite_float(self.min_sep, "weapon_strategy.min_sep", positive=True)
        max_s = validate_finite_float(self.max_sep, "weapon_strategy.max_sep", positive=True)
        if max_s < min_s:
            raise ValueError(f"weapon_strategy.max_sep ({max_s}) must be >= min_sep ({min_s}).")
        object.__setattr__(self, "min_sep", min_s)
        object.__setattr__(self, "max_sep", max_s)
        for pos_key in (
            "arc_radius",
            "guard_dist_m",
            "l_reach_ratio",
            "max_pitch_deg",
            "hand_sep_standard",
        ):
            object.__setattr__(self, pos_key, validate_finite_float(getattr(self, pos_key), f"weapon_strategy.{pos_key}", positive=True))
        for unit_key in ("pelvis_share", "plane_z_blend_arc", "plane_z_blend_guard"):
            object.__setattr__(self, unit_key, validate_unit_interval(getattr(self, unit_key), f"weapon_strategy.{unit_key}"))
        for ratio_key in ("s_r_rail_ratio_left_front", "s_r_rail_ratio_right_front"):
            rval = validate_finite_float(getattr(self, ratio_key), f"weapon_strategy.{ratio_key}")
            if rval < -1.0 or rval > 1.0:
                raise ValueError(f"weapon_strategy.{ratio_key} must lie within [-1.0, 1.0], got {rval}")
            object.__setattr__(self, ratio_key, rval)
        for nonneg_key in ("dir_smooth_planar_fit", "dir_smooth_wrist_diff"):
            object.__setattr__(self, nonneg_key, validate_non_negative_float(getattr(self, nonneg_key), f"weapon_strategy.{nonneg_key}"))
        object.__setattr__(self, "guard_x_offset_m", validate_finite_float(self.guard_x_offset_m, "weapon_strategy.guard_x_offset_m"))

    def default_s_r_rail_ratio(self, front_hand: str) -> float:
        return self.s_r_rail_ratio_left_front if front_hand == "L" else self.s_r_rail_ratio_right_front


@dataclass(frozen=True, slots=True)
class WeaponCouplingDefaults:
    """Category-2 rigid-prop coupling defaults (dimensionless rail ratios, separate from `HumanoidRetargetPolicy`)."""

    carry_hand: str = DEFAULT_CARRY_HAND
    front_hand: str = DEFAULT_FRONT_HAND
    carry_rail_ratio: float = DEFAULT_CARRY_RAIL_RATIO
    carry_abduction_deg: float = DEFAULT_CARRY_ABDUCTION_DEG
    carry_flip_axis: bool = False
    r_grip_sign_default: float = DEFAULT_R_GRIP_SIGN
    l_grip_sign_default: float = DEFAULT_L_GRIP_SIGN
    weapon_floor_z: float = DEFAULT_WEAPON_FLOOR_Z_M
    default_weapon_modifiers: tuple[str, ...] = ("weapon_floor_clamp",)

    def __post_init__(self) -> None:
        if not isinstance(self.carry_hand, str) or self.carry_hand.strip().upper() not in VALID_HAND_SIDES:
            raise ValueError(f"weapon_coupling.carry_hand must be 'L' or 'R', got {self.carry_hand!r}")
        object.__setattr__(self, "carry_hand", self.carry_hand.strip().upper())
        if not isinstance(self.front_hand, str) or self.front_hand.strip().upper() not in VALID_HAND_SIDES:
            raise ValueError(f"weapon_coupling.front_hand must be 'L' or 'R', got {self.front_hand!r}")
        object.__setattr__(self, "front_hand", self.front_hand.strip().upper())
        _validate_strict_bool(self.carry_flip_axis, "weapon_coupling.carry_flip_axis")
        rval = validate_finite_float(self.carry_rail_ratio, "weapon_coupling.carry_rail_ratio")
        if rval < -1.0 or rval > 1.0:
            raise ValueError(f"weapon_coupling.carry_rail_ratio must lie within [-1.0, 1.0], got {rval}")
        object.__setattr__(self, "carry_rail_ratio", rval)
        object.__setattr__(self, "carry_abduction_deg", validate_finite_float(self.carry_abduction_deg, "weapon_coupling.carry_abduction_deg"))
        object.__setattr__(self, "r_grip_sign_default", validate_finite_float(self.r_grip_sign_default, "weapon_coupling.r_grip_sign_default"))
        object.__setattr__(self, "l_grip_sign_default", validate_finite_float(self.l_grip_sign_default, "weapon_coupling.l_grip_sign_default"))
        object.__setattr__(self, "weapon_floor_z", validate_finite_float(self.weapon_floor_z, "weapon_coupling.weapon_floor_z"))
        if not isinstance(self.default_weapon_modifiers, (list, tuple)) or any(
            not isinstance(m, str) or not m.strip() for m in self.default_weapon_modifiers
        ):
            raise ValueError(
                f"weapon_coupling.default_weapon_modifiers must be a sequence of non-empty strings, got {self.default_weapon_modifiers!r}"
            )
        object.__setattr__(self, "default_weapon_modifiers", tuple(m.strip() for m in self.default_weapon_modifiers))


@dataclass(frozen=True, slots=True)
class HumanoidSolverPolicy:
    """Category-2 generic humanoid solver & biomechanics defaults (zero weapon or combat-move keys)."""

    default_fps_out: float = DEFAULT_FPS_OUT
    default_root_xy_scale: float = DEFAULT_ROOT_XY_SCALE
    default_loop_blend_frames: int = DEFAULT_LOOP_BLEND_FRAMES
    xy_motion_scale: float = DEFAULT_XY_MOTION_SCALE
    yaw_align_mode: str = DEFAULT_YAW_ALIGN_MODE
    jump_scale: float = DEFAULT_JUMP_SCALE
    airborne_thresh_m: float = DEFAULT_AIRBORNE_THRESH_M
    head_forward_weight: float = DEFAULT_HEAD_FORWARD_WEIGHT
    max_wrist_bend_deg: float = DEFAULT_MAX_WRIST_BEND_DEG
    palm_weight_with_obs: float = DEFAULT_PALM_WEIGHT_WITH_OBS
    palm_weight_no_obs: float = DEFAULT_PALM_WEIGHT_NO_OBS
    tw_free_deg_with_obs: float = DEFAULT_TW_FREE_DEG_WITH_OBS
    tw_free_deg_no_obs: float = DEFAULT_TW_FREE_DEG_NO_OBS

    def __post_init__(self) -> None:
        object.__setattr__(self, "default_fps_out", validate_output_fps(self.default_fps_out, "solver.default_fps_out"))
        object.__setattr__(self, "default_root_xy_scale", validate_non_negative_float(self.default_root_xy_scale, "solver.default_root_xy_scale"))
        object.__setattr__(self, "default_loop_blend_frames", validate_int(self.default_loop_blend_frames, "solver.default_loop_blend_frames", min_value=0))
        object.__setattr__(self, "xy_motion_scale", validate_non_negative_float(self.xy_motion_scale, "solver.xy_motion_scale"))
        if not isinstance(self.yaw_align_mode, str) or self.yaw_align_mode.strip() not in VALID_YAW_ALIGN_MODES:
            raise ValueError(
                f"Invalid solver.yaw_align_mode={self.yaw_align_mode!r}; expected one of {VALID_YAW_ALIGN_MODES}"
            )
        object.__setattr__(self, "yaw_align_mode", self.yaw_align_mode.strip())
        object.__setattr__(self, "jump_scale", validate_non_negative_float(self.jump_scale, "solver.jump_scale"))
        object.__setattr__(self, "airborne_thresh_m", validate_non_negative_float(self.airborne_thresh_m, "solver.airborne_thresh_m"))
        object.__setattr__(self, "head_forward_weight", validate_unit_interval(self.head_forward_weight, "solver.head_forward_weight"))
        object.__setattr__(self, "max_wrist_bend_deg", validate_finite_float(self.max_wrist_bend_deg, "solver.max_wrist_bend_deg", positive=True))
        object.__setattr__(self, "palm_weight_with_obs", validate_non_negative_float(self.palm_weight_with_obs, "solver.palm_weight_with_obs"))
        object.__setattr__(self, "palm_weight_no_obs", validate_non_negative_float(self.palm_weight_no_obs, "solver.palm_weight_no_obs"))
        object.__setattr__(self, "tw_free_deg_with_obs", validate_non_negative_float(self.tw_free_deg_with_obs, "solver.tw_free_deg_with_obs"))
        object.__setattr__(self, "tw_free_deg_no_obs", validate_non_negative_float(self.tw_free_deg_no_obs, "solver.tw_free_deg_no_obs"))

    def default_palm_weight(self, has_palm_obs: bool) -> float:
        return self.palm_weight_with_obs if has_palm_obs else self.palm_weight_no_obs

    def default_tw_free_deg(self, has_palm_obs: bool) -> float:
        return self.tw_free_deg_with_obs if has_palm_obs else self.tw_free_deg_no_obs

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> HumanoidSolverPolicy:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping for HumanoidSolverPolicy{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "solver", source)
        return cls(**dict(raw))

    def to_json_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True, slots=True)
class HumanoidRetargetPolicy:
    """Generic humanoid retargeting policy SSOT (locked 1:1 to `configs/retarget_policies/humanoid_base.json`)."""

    clavicle: ClaviclePolicy = field(default_factory=ClaviclePolicy)
    denoise: DenoisePolicy = field(default_factory=DenoisePolicy)
    foot_contact: FootContactPolicy = field(default_factory=FootContactPolicy)
    solver: HumanoidSolverPolicy = field(default_factory=HumanoidSolverPolicy)

    def with_overrides(self, raw: Any, *, source: str = "") -> HumanoidRetargetPolicy:
        """Merge a partial policy override mapping fail-closed onto this policy."""
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping for HumanoidRetargetPolicy{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(type(self)), "humanoid_retarget_policy", source)
        sections: tuple[tuple[str, Any], ...] = (
            ("clavicle", ClaviclePolicy),
            ("denoise", DenoisePolicy),
            ("foot_contact", FootContactPolicy),
            ("solver", HumanoidSolverPolicy),
        )
        merged: dict[str, Any] = {}
        for sec_name, sec_cls in sections:
            base_sec = getattr(self, sec_name)
            if sec_name not in raw:
                merged[sec_name] = base_sec
                continue
            override_sec = raw[sec_name]
            if not isinstance(override_sec, Mapping):
                raise ValueError(
                    f"Expected mapping for {sec_name}{ctx}, got {type(override_sec).__name__}"
                )
            _check_unknown_keys(override_sec, _field_names(sec_cls), sec_name, source)
            combined = base_sec.to_json_dict()
            combined.update(override_sec)
            merged[sec_name] = sec_cls.from_dict(combined, source=source)
        return HumanoidRetargetPolicy(**merged)

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> HumanoidRetargetPolicy:
        return cls().with_overrides(raw, source=source)

    @classmethod
    def from_json_file(cls, path: str | Path) -> HumanoidRetargetPolicy:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"HumanoidRetargetPolicy JSON not found: {p}")
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")), source=str(p))

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "clavicle": self.clavicle.to_json_dict(),
            "denoise": self.denoise.to_json_dict(),
            "foot_contact": self.foot_contact.to_json_dict(),
            "solver": self.solver.to_json_dict(),
        }


DEFAULT_HUMANOID_POLICY = HumanoidRetargetPolicy()
DEFAULT_WEAPON_STRATEGY_POLICY = WeaponStrategyPolicyDefaults()
DEFAULT_WEAPON_COUPLING = WeaponCouplingDefaults()


def load_humanoid_policy_json(
    paths: Sequence[str | Path] = (),
    *,
    base: HumanoidRetargetPolicy = DEFAULT_HUMANOID_POLICY,
) -> HumanoidRetargetPolicy:
    """Layer zero or more partial `--policy <file.json>` overrides onto `base` in order."""
    policy = base
    for raw_path in paths:
        s = str(raw_path).strip()
        if not s:
            raise ValueError("Policy override path must be a non-empty file path.")
        p = Path(s).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Policy override JSON not found: {p}")
        policy = policy.with_overrides(json.loads(p.read_text(encoding="utf-8")), source=str(p))
    return policy


def default_posture_modifiers_for_arm_mode(arm_mode: str) -> tuple[str, ...]:
    """Return mode-aware default `posture_modifiers` (weapon modes enable `weapon_floor_clamp`; unarmed defaults empty)."""
    if str(arm_mode).strip() in ("weapon-carry", "weapon-2hand"):
        return DEFAULT_WEAPON_COUPLING.default_weapon_modifiers
    return ()


def _resolve_default_hand_presets_schema(arm_mode: str, carry_hand: str) -> tuple[str, str]:
    if arm_mode == "weapon-2hand":
        return ("Grip_Tight", "Grip_ThumbSupport")
    if arm_mode == "weapon-carry":
        return ("Grip_Tight", "Grip_Open") if carry_hand == "R" else ("Grip_Open", "Grip_Tight")
    return ("Grip_Open", "Grip_Open")


def _validate_hand_preset_name(val: Any, key: str) -> str:
    if not isinstance(val, str) or val.strip() not in VALID_HAND_PRESETS:
        raise ValueError(f"Invalid {key}={val!r}; expected one of {VALID_HAND_PRESETS}")
    return val.strip()


def _validate_opt_finite_float(val: Any, key: str) -> float | None:
    if val is None:
        return None
    return validate_finite_float(val, key)


def _validate_opt_nonneg_float(val: Any, key: str) -> float | None:
    if val is None:
        return None
    return validate_non_negative_float(val, key)


def _validate_opt_pos_float(val: Any, key: str) -> float | None:
    if val is None:
        return None
    return validate_finite_float(val, key, positive=True)


def _validate_opt_unit_interval(val: Any, key: str) -> float | None:
    if val is None:
        return None
    return validate_unit_interval(val, key)


def _validate_opt_int(val: Any, key: str, *, min_value: int | None = None) -> int | None:
    if val is None:
        return None
    return validate_int(val, key, min_value=min_value)


def _freeze_json_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return MappingProxyType({k: _freeze_json_value(v) for k, v in val.items()})
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_json_value(v) for v in val)
    return val


def _unfreeze_json_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return {k: _unfreeze_json_value(v) for k, v in val.items()}
    if isinstance(val, tuple):
        return [_unfreeze_json_value(v) for v in val]
    return val


def _validate_strategy_params(raw: Any) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"strategy_params must be a JSON object mapping, got {type(raw).__name__}")
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"strategy_params keys must be non-empty strings, got {k!r}")
        k_clean = k.strip()
        if k_clean in out:
            raise ValueError(f"Duplicate strategy_params key after whitespace normalization: {k_clean!r}")
        out[k_clean] = _freeze_json_value(v)
    return MappingProxyType(out)


def validate_plan_defaults(defaults: Any, *, strategy_name: str = "") -> Mapping[str, Any]:
    """Fail-closed domain validation for `WeaponTrajectoryPlan.defaults`."""
    ctx = f"weapon_strategy {strategy_name!r} " if strategy_name else ""
    if not isinstance(defaults, Mapping):
        raise ValueError(f"{ctx}plan.defaults must be a mapping, got {type(defaults).__name__}")
    for key in ("arc_radius", "guard_dist_m", "l_reach_ratio"):
        if key in defaults and defaults[key] is not None:
            validate_finite_float(defaults[key], f"{ctx}plan.defaults.{key}", positive=True)
    for key in ("pelvis_share", "plane_z_blend"):
        if key in defaults and defaults[key] is not None:
            validate_unit_interval(defaults[key], f"{ctx}plan.defaults.{key}")
    for key in ("arc_z", "guard_x_offset_m", "guard_z_m"):
        if key in defaults and defaults[key] is not None:
            validate_finite_float(defaults[key], f"{ctx}plan.defaults.{key}")
    return defaults


def _validate_recipe_quality_gate(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, QualityGateContract):
        return raw
    if isinstance(raw, str):
        if not raw.strip():
            raise ValueError("quality_gate string must be non-empty.")
        return raw.strip()
    if isinstance(raw, Mapping):
        return _freeze_json_value(raw)
    raise ValueError(
        f"quality_gate must be a preset name string, QualityGateContract, or mapping, got {type(raw).__name__}"
    )


def _validate_recipe_common_invariants(recipe: Any, *, solver: str) -> None:
    """Shared `__post_init__` validator for both `MotionActionRecipe` and `FbxActionRecipe`."""
    object.__setattr__(recipe, "action", _require_nonempty_str(recipe.action, "action"))
    if not isinstance(recipe.arm_mode, str) or recipe.arm_mode.strip() not in VALID_ARM_MODES:
        raise ValueError(f"Invalid arm_mode={recipe.arm_mode!r}; expected one of {VALID_ARM_MODES}")
    object.__setattr__(recipe, "arm_mode", recipe.arm_mode.strip())
    object.__setattr__(
        recipe,
        "weapon_strategy",
        _require_nonempty_str(recipe.weapon_strategy, "weapon_strategy", msg="weapon_strategy must be a non-empty string."),
    )
    if recipe.anchor_mode is not None:
        if recipe.arm_mode != "weapon-2hand":
            raise ValueError(
                f"anchor_mode is only supported when arm_mode='weapon-2hand', got arm_mode={recipe.arm_mode!r}."
            )
        if not isinstance(recipe.anchor_mode, str) or recipe.anchor_mode.strip() not in VALID_RECIPE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid anchor_mode={recipe.anchor_mode!r}; expected one of {VALID_RECIPE_ANCHOR_MODES}"
            )
        object.__setattr__(recipe, "anchor_mode", recipe.anchor_mode.strip())
    if not isinstance(recipe.carry_hand, str) or recipe.carry_hand.strip().upper() not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid carry_hand={recipe.carry_hand!r}; expected 'L' or 'R'")
    object.__setattr__(recipe, "carry_hand", recipe.carry_hand.strip().upper())
    if not isinstance(recipe.front_hand, str) or recipe.front_hand.strip().upper() not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid front_hand={recipe.front_hand!r}; expected 'L' or 'R'")
    object.__setattr__(recipe, "front_hand", recipe.front_hand.strip().upper())
    object.__setattr__(recipe, "r_preset", _validate_hand_preset_name(recipe.r_preset, "r_preset"))
    object.__setattr__(recipe, "l_preset", _validate_hand_preset_name(recipe.l_preset, "l_preset"))
    if not isinstance(recipe.posture_modifiers, (list, tuple)) or any(
        not isinstance(m, str) or not m.strip() for m in recipe.posture_modifiers
    ):
        raise ValueError(
            f"posture_modifiers must be a list of non-empty strings, got {recipe.posture_modifiers!r}"
        )
    object.__setattr__(recipe, "posture_modifiers", tuple(m.strip() for m in recipe.posture_modifiers))
    if not isinstance(recipe.clavicle, ClaviclePolicy):
        raise ValueError(f"clavicle must be a ClaviclePolicy, got {type(recipe.clavicle).__name__}")
    object.__setattr__(recipe, "f_start", _validate_opt_int(recipe.f_start, "f_start", min_value=0))
    object.__setattr__(recipe, "f_end", _validate_opt_int(recipe.f_end, "f_end", min_value=0))
    if recipe.f_start is not None and recipe.f_end is not None and recipe.f_start > recipe.f_end:
        raise ValueError(f"f_start ({recipe.f_start}) must be <= f_end ({recipe.f_end}).")
    object.__setattr__(recipe, "t_start", _validate_opt_nonneg_float(recipe.t_start, "t_start"))
    object.__setattr__(recipe, "t_end", _validate_opt_nonneg_float(recipe.t_end, "t_end"))
    if recipe.t_start is not None and recipe.t_end is not None and recipe.t_start > recipe.t_end:
        raise ValueError(f"t_start ({recipe.t_start}) must be <= t_end ({recipe.t_end}).")
    object.__setattr__(recipe, "target_frames", _validate_opt_int(recipe.target_frames, "target_frames", min_value=2))
    if recipe.timing_knots is not None:
        if not isinstance(recipe.timing_knots, (list, tuple)):
            raise ValueError(f"timing_knots must be a list/tuple, got {type(recipe.timing_knots).__name__}")
        object.__setattr__(recipe, "timing_knots", _freeze_json_value(recipe.timing_knots))
    object.__setattr__(recipe, "yaw_deg", _validate_opt_finite_float(recipe.yaw_deg, "yaw_deg"))
    _validate_strict_bool(recipe.plant_both_feet, "plant_both_feet")
    object.__setattr__(recipe, "head_forward_weight", validate_unit_interval(recipe.head_forward_weight, "head_forward_weight"))
    object.__setattr__(recipe, "weapon_floor_z", validate_finite_float(recipe.weapon_floor_z, "weapon_floor_z"))
    object.__setattr__(recipe, "carry_rail_pos", _validate_opt_finite_float(recipe.carry_rail_pos, "carry_rail_pos"))
    object.__setattr__(recipe, "carry_abduction_deg", validate_finite_float(recipe.carry_abduction_deg, "carry_abduction_deg"))
    object.__setattr__(recipe, "max_wrist_bend_deg", validate_finite_float(recipe.max_wrist_bend_deg, "max_wrist_bend_deg", positive=True))
    object.__setattr__(recipe, "r_grip_sign", _validate_opt_finite_float(recipe.r_grip_sign, "r_grip_sign"))
    object.__setattr__(recipe, "l_grip_sign", _validate_opt_finite_float(recipe.l_grip_sign, "l_grip_sign"))
    object.__setattr__(recipe, "s_r_rail", _validate_opt_finite_float(recipe.s_r_rail, "s_r_rail"))
    object.__setattr__(recipe, "s_l_rail_fixed", _validate_opt_finite_float(recipe.s_l_rail_fixed, "s_l_rail_fixed"))
    object.__setattr__(recipe, "l_reach_ratio", _validate_opt_pos_float(recipe.l_reach_ratio, "l_reach_ratio"))
    object.__setattr__(recipe, "plane_z", _validate_opt_finite_float(recipe.plane_z, "plane_z"))
    object.__setattr__(recipe, "plane_z_blend", _validate_opt_unit_interval(recipe.plane_z_blend, "plane_z_blend"))
    object.__setattr__(recipe, "hand_sep", _validate_opt_pos_float(recipe.hand_sep, "hand_sep"))
    object.__setattr__(recipe, "dir_smooth_sigma", _validate_opt_nonneg_float(recipe.dir_smooth_sigma, "dir_smooth_sigma"))
    object.__setattr__(recipe, "max_pitch_deg", _validate_opt_pos_float(recipe.max_pitch_deg, "max_pitch_deg"))
    sp = _validate_strategy_params(recipe.strategy_params)
    if sp and recipe.arm_mode != "weapon-2hand":
        raise ValueError(
            f"strategy_params is only supported when arm_mode='weapon-2hand', got arm_mode={recipe.arm_mode!r}."
        )
    object.__setattr__(recipe, "strategy_params", sp)
    object.__setattr__(recipe, "quality_gate", _validate_recipe_quality_gate(recipe.quality_gate))
    if not isinstance(recipe.metadata, Mapping):
        raise ValueError(f"metadata must be a mapping, got {type(recipe.metadata).__name__}")
    object.__setattr__(recipe, "metadata", _freeze_json_value(recipe.metadata))
    if not isinstance(recipe.extra_plugin_keys, Mapping):
        raise ValueError(f"extra_plugin_keys must be a mapping, got {type(recipe.extra_plugin_keys).__name__}")
    object.__setattr__(recipe, "extra_plugin_keys", _freeze_json_value(recipe.extra_plugin_keys))
    if solver == "motion":
        min_s = _validate_opt_pos_float(recipe.min_sep, "min_sep")
        max_s = _validate_opt_pos_float(recipe.max_sep, "max_sep")
        object.__setattr__(recipe, "min_sep", min_s)
        object.__setattr__(recipe, "max_sep", max_s)
        eff_min = min_s if min_s is not None else DEFAULT_MIN_HAND_SEP_M
        eff_max = max_s if max_s is not None else DEFAULT_MAX_HAND_SEP_M
        if eff_min > eff_max:
            raise ValueError(f"min_sep ({eff_min}) must be <= max_sep ({eff_max}).")
    else:
        min_s = validate_finite_float(recipe.min_sep, "min_sep", positive=True)
        max_s = validate_finite_float(recipe.max_sep, "max_sep", positive=True)
        if min_s > max_s:
            raise ValueError(f"min_sep ({min_s}) must be <= max_sep ({max_s}).")
        object.__setattr__(recipe, "min_sep", min_s)
        object.__setattr__(recipe, "max_sep", max_s)


def _check_recipe_common_keys(raw: Any, solver: str, allow_unknown_keys: bool) -> None:
    if not isinstance(raw, Mapping):
        raise ValueError(f"ActionRecipe must be a dict, got {type(raw).__name__}")
    legacy_found = [k for k in sorted(raw) if k in LEGACY_ACTION_RECIPE_KEYS]
    if legacy_found:
        hints = "; ".join(f"{k!r} -> {LEGACY_ACTION_RECIPE_KEYS[k]}" for k in legacy_found)
        raise ValueError(f"Deprecated legacy ActionRecipe key(s) are not supported: {hints}")
    allowed = MOTION_RECIPE_KEYS if solver == "motion" else FBX_RECIPE_KEYS
    if not allow_unknown_keys:
        unknown = sorted(k for k in raw if k not in allowed)
        if unknown:
            raise ValueError(f"Unknown or unsupported ActionRecipe key(s) for solver={solver!r}: {unknown}")


def _parse_clavicle_fields_from_recipe(
    raw: Mapping[str, Any],
    *,
    base_clavicle: ClaviclePolicy = DEFAULT_HUMANOID_POLICY.clavicle,
) -> tuple[ClaviclePolicy, bool]:
    """Parse clavicle policy enforcing presence-gating of `source_2dof` tuning keys with `base_clavicle` inheritance."""
    if "clavicle_mode" in raw:
        raw_cm = raw["clavicle_mode"]
        if not isinstance(raw_cm, str) or raw_cm.strip() not in VALID_CLAVICLE_MODES:
            raise ValueError(f"Invalid clavicle_mode={raw_cm!r}; expected one of {VALID_CLAVICLE_MODES}")
        mode = raw_cm.strip()
    else:
        mode = base_clavicle.mode
    if mode != "source_2dof":
        bad_params = [k for k in CLAVICLE_SOURCE_2DOF_PARAM_KEYS if k in raw]
        if bad_params:
            raise ValueError(
                f"Clavicle tuning parameter(s) {bad_params} are only valid under "
                f'clavicle_mode="source_2dof", got clavicle_mode={mode!r}.'
            )
        return ClaviclePolicy(
            mode=mode,
            gain=base_clavicle.gain,
            elev_limits_deg=base_clavicle.elev_limits_deg,
            protract_limits_deg=base_clavicle.protract_limits_deg,
        ), False
    policy = ClaviclePolicy(
        mode=mode,
        gain=raw["clavicle_gain"] if "clavicle_gain" in raw else base_clavicle.gain,
        elev_limits_deg=raw["clavicle_elev_limits_deg"] if "clavicle_elev_limits_deg" in raw else base_clavicle.elev_limits_deg,
        protract_limits_deg=raw["clavicle_protract_limits_deg"] if "clavicle_protract_limits_deg" in raw else base_clavicle.protract_limits_deg,
    )
    return policy, True


def _extract_recipe_metadata_and_extras(raw: Mapping[str, Any], known_keys: frozenset[str]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    meta = {k: _freeze_json_value(raw[k]) for k in METADATA_ACTION_RECIPE_KEYS if k in raw}
    extras = {k: _freeze_json_value(v) for k, v in raw.items() if k not in known_keys}
    return MappingProxyType(meta), MappingProxyType(extras)


class _WeaponAnchorRecipeMixin:
    """Shared context-dependent resolution helpers for `MotionActionRecipe` and `FbxActionRecipe`."""

    __slots__ = ()

    front_hand: str
    carry_rail_pos: float | None
    s_r_rail: float | None
    r_grip_sign: float | None
    l_grip_sign: float | None
    plane_z_blend: float | None
    l_reach_ratio: float | None

    def resolve_s_r_rail(self, weapon_spec: WeaponSpec) -> float:
        if self.s_r_rail is not None:
            return self.s_r_rail
        ratio = DEFAULT_WEAPON_STRATEGY_POLICY.default_s_r_rail_ratio(self.front_hand)
        return weapon_spec.resolve_rail_pos(ratio)

    def resolve_carry_rail_pos(self, weapon_spec: WeaponSpec) -> float:
        if self.carry_rail_pos is not None:
            return self.carry_rail_pos
        return weapon_spec.resolve_rail_pos(DEFAULT_WEAPON_COUPLING.carry_rail_ratio)

    def resolve_r_grip_sign(self) -> float:
        return self.r_grip_sign if self.r_grip_sign is not None else DEFAULT_WEAPON_COUPLING.r_grip_sign_default

    def resolve_l_grip_sign(self) -> float:
        return self.l_grip_sign if self.l_grip_sign is not None else DEFAULT_WEAPON_COUPLING.l_grip_sign_default

    def resolve_guard_dist_m(self, plan_defaults: Mapping[str, Any] = MappingProxyType({})) -> float:
        if "guard_dist_m" in plan_defaults and plan_defaults["guard_dist_m"] is not None:
            return validate_finite_float(plan_defaults["guard_dist_m"], "plan.defaults.guard_dist_m", positive=True)
        return DEFAULT_WEAPON_STRATEGY_POLICY.guard_dist_m

    def resolve_guard_x_offset_m(self, plan_defaults: Mapping[str, Any] = MappingProxyType({})) -> float:
        if "guard_x_offset_m" in plan_defaults and plan_defaults["guard_x_offset_m"] is not None:
            return validate_finite_float(plan_defaults["guard_x_offset_m"], "plan.defaults.guard_x_offset_m")
        return DEFAULT_WEAPON_STRATEGY_POLICY.guard_x_offset_m

    def resolve_arc_radius(self, plan_defaults: Mapping[str, Any] = MappingProxyType({})) -> float:
        if "arc_radius" in plan_defaults and plan_defaults["arc_radius"] is not None:
            return validate_finite_float(plan_defaults["arc_radius"], "plan.defaults.arc_radius", positive=True)
        return DEFAULT_WEAPON_STRATEGY_POLICY.arc_radius

    def resolve_arc_z(self, default_chest_z: float, plan_defaults: Mapping[str, Any] = MappingProxyType({})) -> float:
        if "arc_z" in plan_defaults and plan_defaults["arc_z"] is not None:
            return validate_finite_float(plan_defaults["arc_z"], "plan.defaults.arc_z")
        return default_chest_z

    def resolve_guard_z_m(self, default_chest_z: float, plan_defaults: Mapping[str, Any] = MappingProxyType({})) -> float:
        if "guard_z_m" in plan_defaults and plan_defaults["guard_z_m"] is not None:
            return validate_finite_float(plan_defaults["guard_z_m"], "plan.defaults.guard_z_m")
        return default_chest_z

    def resolve_plane_z_blend(self, plan_defaults: Mapping[str, Any], *, anchor_mode: str) -> float:
        if self.plane_z_blend is not None:
            return self.plane_z_blend
        if "plane_z_blend" in plan_defaults and plan_defaults["plane_z_blend"] is not None:
            return validate_unit_interval(plan_defaults["plane_z_blend"], "plan.defaults.plane_z_blend")
        ws = DEFAULT_WEAPON_STRATEGY_POLICY
        return ws.plane_z_blend_arc if anchor_mode == "chest_arc" else ws.plane_z_blend_guard

    def resolve_l_reach_ratio(self, plan_defaults: Mapping[str, Any]) -> float:
        if self.l_reach_ratio is not None:
            return self.l_reach_ratio
        if "l_reach_ratio" in plan_defaults and plan_defaults["l_reach_ratio"] is not None:
            return validate_finite_float(plan_defaults["l_reach_ratio"], "plan.defaults.l_reach_ratio", positive=True)
        return DEFAULT_WEAPON_STRATEGY_POLICY.l_reach_ratio

    def resolve_pelvis_share(self, plan_defaults: Mapping[str, Any] = MappingProxyType({})) -> float:
        if "pelvis_share" in plan_defaults and plan_defaults["pelvis_share"] is not None:
            return validate_unit_interval(plan_defaults["pelvis_share"], "plan.defaults.pelvis_share")
        return DEFAULT_WEAPON_STRATEGY_POLICY.pelvis_share


def _require_nonempty_str(val: Any, key: str, *, msg: str = "") -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(msg or f"{key} must be a non-empty string, got {val!r}")
    return val.strip()


def _parse_enum_str(raw: Mapping[str, Any], key: str, default: str, valid: tuple[str, ...], *, upper: bool = False) -> str:
    val = raw[key] if key in raw else default
    if not isinstance(val, str):
        raise ValueError(f"Invalid {key}={val!r}; expected one of {valid}")
    norm = val.strip().upper() if upper else val.strip()
    if norm not in valid:
        raise ValueError(f"Invalid {key}={val!r}; expected one of {valid}")
    return norm


def _parse_posture_modifiers(raw: Mapping[str, Any], *, arm_mode: str) -> tuple[str, ...]:
    if "posture_modifiers" not in raw:
        return default_posture_modifiers_for_arm_mode(arm_mode)
    raw_mods = raw["posture_modifiers"]
    if isinstance(raw_mods, (list, tuple)) and all(isinstance(m, str) and m.strip() for m in raw_mods):
        return tuple(m.strip() for m in raw_mods)
    raise ValueError(f"posture_modifiers must be a list of non-empty strings, got {raw_mods!r}")


def _parse_timing_knots(raw: Mapping[str, Any]) -> tuple[Any, ...] | None:
    if "timing_knots" not in raw or raw["timing_knots"] is None:
        return None
    raw_tk = raw["timing_knots"]
    if not isinstance(raw_tk, (list, tuple)):
        raise ValueError(f"timing_knots must be a list/tuple, got {type(raw_tk).__name__}")
    return tuple(raw_tk)


@dataclass(frozen=True, slots=True)
class MotionActionRecipe(_WeaponAnchorRecipeMixin):
    """Typed ActionRecipe contract for `retarget_motion.py` (preserving context-dependent `None` fields)."""

    action: str
    npz: str
    arm_mode: str = "weapon-2hand"
    weapon_strategy: str = "planar_fit"
    anchor_mode: str | None = None
    carry_hand: str = DEFAULT_CARRY_HAND
    front_hand: str = DEFAULT_FRONT_HAND
    r_preset: str = "Grip_Tight"
    l_preset: str = "Grip_ThumbSupport"
    posture_modifiers: tuple[str, ...] = DEFAULT_WEAPON_COUPLING.default_weapon_modifiers
    clavicle: ClaviclePolicy = field(default_factory=ClaviclePolicy)
    denoise: DenoisePolicy = field(default_factory=DenoisePolicy)
    foot_contact: FootContactPolicy = field(default_factory=FootContactPolicy)
    # Presence-gated & clip-instance fields (None = omitted / auto-resolved at runtime)
    f_start: int | None = None
    f_end: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    target_frames: int | None = None
    timing_knots: tuple[Any, ...] | None = None
    ping_pong_loop: bool = False
    yaw_deg: float | None = None
    yaw_align_mode: str = DEFAULT_YAW_ALIGN_MODE
    xy_motion_scale: float = DEFAULT_XY_MOTION_SCALE
    use_hand_obs: bool = True
    use_finger_curl: bool = True
    use_video_jump: bool = False
    use_video_pitch: bool = False
    plant_both_feet: bool = False
    conf_gate_palm: bool = False
    jump_scale: float = DEFAULT_JUMP_SCALE
    airborne_thresh_m: float = DEFAULT_AIRBORNE_THRESH_M
    head_forward_weight: float = DEFAULT_HEAD_FORWARD_WEIGHT
    weapon_floor_z: float = DEFAULT_WEAPON_FLOOR_Z_M
    carry_rail_pos: float | None = None
    carry_abduction_deg: float = DEFAULT_CARRY_ABDUCTION_DEG
    max_wrist_bend_deg: float = DEFAULT_MAX_WRIST_BEND_DEG
    # Context-dependent / runtime / strategy / presence-gated optional overrides
    smooth_sigma_explicit: float | None = None
    denoise_tau_still_explicit: float | None = None
    denoise_tau_fast_explicit: float | None = None
    denoise_v_ref_explicit: float | None = None
    r_grip_sign: float | None = None
    l_grip_sign: float | None = None
    s_r_rail: float | None = None
    s_l_rail_fixed: float | None = None
    palm_weight: float | None = None
    tw_free_deg: float | None = None
    l_reach_ratio: float | None = None
    plane_z: float | None = None
    plane_z_blend: float | None = None
    min_sep: float | None = None
    max_sep: float | None = None
    hand_sep: float | None = None
    dir_smooth_sigma: float | None = None
    max_pitch_deg: float | None = None
    strategy_params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    quality_gate: Any = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    extra_plugin_keys: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "npz",
            _require_nonempty_str(
                self.npz,
                "npz",
                msg="ActionRecipe for solver='motion' requires a non-empty 'npz' path.",
            ),
        )
        if not isinstance(self.denoise, DenoisePolicy):
            raise ValueError(f"denoise must be a DenoisePolicy, got {type(self.denoise).__name__}")
        if not isinstance(self.foot_contact, FootContactPolicy):
            raise ValueError(f"foot_contact must be a FootContactPolicy, got {type(self.foot_contact).__name__}")
        for bk in ("ping_pong_loop", "use_hand_obs", "use_finger_curl", "use_video_jump", "use_video_pitch", "conf_gate_palm"):
            _validate_strict_bool(getattr(self, bk), bk)
        object.__setattr__(self, "xy_motion_scale", validate_non_negative_float(self.xy_motion_scale, "xy_motion_scale"))
        if not isinstance(self.yaw_align_mode, str) or self.yaw_align_mode.strip() not in VALID_YAW_ALIGN_MODES:
            raise ValueError(
                f"Invalid yaw_align_mode={self.yaw_align_mode!r}; expected one of {VALID_YAW_ALIGN_MODES}"
            )
        object.__setattr__(self, "yaw_align_mode", self.yaw_align_mode.strip())
        if self.weapon_strategy == "world_axis" and self.anchor_mode is not None:
            raise ValueError(
                "weapon_strategy='world_axis' manages its own world anchor and cannot be combined with top-level anchor_mode."
            )
        if self.weapon_strategy == "world_axis" and (self.s_r_rail is not None or self.s_l_rail_fixed is not None):
            raise ValueError(
                "weapon_strategy='world_axis' computes its own world-pinned shaft rails and cannot be combined with s_r_rail or s_l_rail_fixed."
            )
        object.__setattr__(self, "jump_scale", validate_non_negative_float(self.jump_scale, "jump_scale"))
        object.__setattr__(self, "airborne_thresh_m", validate_non_negative_float(self.airborne_thresh_m, "airborne_thresh_m"))
        object.__setattr__(self, "smooth_sigma_explicit", _validate_opt_nonneg_float(self.smooth_sigma_explicit, "smooth_sigma"))
        object.__setattr__(self, "denoise_tau_still_explicit", _validate_opt_nonneg_float(self.denoise_tau_still_explicit, "denoise_tau_still_s"))
        object.__setattr__(self, "denoise_tau_fast_explicit", _validate_opt_nonneg_float(self.denoise_tau_fast_explicit, "denoise_tau_fast_s"))
        object.__setattr__(self, "denoise_v_ref_explicit", _validate_opt_pos_float(self.denoise_v_ref_explicit, "denoise_v_ref_mps"))
        object.__setattr__(self, "palm_weight", _validate_opt_nonneg_float(self.palm_weight, "palm_weight"))
        object.__setattr__(self, "tw_free_deg", _validate_opt_nonneg_float(self.tw_free_deg, "tw_free_deg"))
        _validate_recipe_common_invariants(self, solver="motion")

    def resolve_target_frames(
        self,
        *,
        source_frames: int,
        src_fps: float,
        fps_out: float = DEFAULT_FPS_OUT,
    ) -> int:
        """Return explicit `target_frames` or derive from source clip duration × `fps_out`."""
        if self.target_frames is not None:
            return self.target_frames
        n_src = validate_int(source_frames, "source_frames", min_value=2)
        fps_in = validate_finite_float(src_fps, "src_fps", positive=True)
        fps_dst = validate_output_fps(fps_out, "fps_out")
        duration_s = float(n_src - 1) / fps_in
        return max(2, int(round(duration_s * fps_dst)) + 1)

    def resolve_palm_weight(
        self,
        has_palm_obs: bool,
        *,
        policy: HumanoidRetargetPolicy = DEFAULT_HUMANOID_POLICY,
    ) -> float:
        if self.palm_weight is not None:
            return self.palm_weight
        return policy.solver.default_palm_weight(has_palm_obs)

    def resolve_tw_free_deg(
        self,
        has_palm_obs: bool,
        *,
        policy: HumanoidRetargetPolicy = DEFAULT_HUMANOID_POLICY,
    ) -> float:
        if self.tw_free_deg is not None:
            return self.tw_free_deg
        return policy.solver.default_tw_free_deg(has_palm_obs)

    @classmethod
    def from_dict(
        cls,
        raw: Any,
        *,
        base_policy: HumanoidRetargetPolicy | None = None,
        allow_unknown_keys: bool = False,
    ) -> MotionActionRecipe:
        _check_recipe_common_keys(raw, "motion", allow_unknown_keys)
        pol = base_policy if base_policy is not None else DEFAULT_HUMANOID_POLICY
        npz = _require_nonempty_str(
            raw.get("npz"),
            "npz",
            msg="ActionRecipe for solver='motion' requires a non-empty 'npz' path.",
        )
        action = _require_nonempty_str(
            raw.get("action"),
            "action",
            msg="ActionRecipe for solver='motion' requires a non-empty 'action' name.",
        )

        arm_mode = _parse_enum_str(raw, "arm_mode", "weapon-2hand", VALID_ARM_MODES)
        weapon_strategy = _require_nonempty_str(
            raw["weapon_strategy"] if "weapon_strategy" in raw else "planar_fit",
            "weapon_strategy",
            msg="weapon_strategy must be a non-empty string.",
        )

        anchor_mode: str | None = None
        if "anchor_mode" in raw:
            if arm_mode != "weapon-2hand":
                raise ValueError(
                    f"anchor_mode is only supported when arm_mode='weapon-2hand', got arm_mode={arm_mode!r}."
                )
            raw_am = raw["anchor_mode"]
            if not isinstance(raw_am, str) or raw_am.strip() not in VALID_RECIPE_ANCHOR_MODES:
                raise ValueError(f"Invalid anchor_mode={raw_am!r}; expected one of {VALID_RECIPE_ANCHOR_MODES}")
            anchor_mode = raw_am.strip()

        carry_hand = _parse_enum_str(raw, "carry_hand", DEFAULT_CARRY_HAND, VALID_HAND_SIDES, upper=True)
        front_hand = _parse_enum_str(raw, "front_hand", DEFAULT_FRONT_HAND, VALID_HAND_SIDES, upper=True)

        target_frames = _validate_opt_int(raw.get("target_frames"), "target_frames", min_value=2)
        def_r, def_l = _resolve_default_hand_presets_schema(arm_mode, carry_hand)
        r_preset = _validate_hand_preset_name(raw["r_preset"] if "r_preset" in raw else def_r, "r_preset")
        l_preset = _validate_hand_preset_name(raw["l_preset"] if "l_preset" in raw else def_l, "l_preset")

        clav_policy, _ = _parse_clavicle_fields_from_recipe(raw, base_clavicle=pol.clavicle)

        raw_denoise = raw["denoise_mode"] if "denoise_mode" in raw else pol.denoise.mode
        if not isinstance(raw_denoise, str) or not raw_denoise.strip():
            raise ValueError(f"denoise_mode must be a non-empty string, got {raw_denoise!r}")
        denoise_mode = raw_denoise.strip()
        if denoise_mode == "adaptive" and "smooth_sigma" in raw:
            raise ValueError(
                'smooth_sigma is ignored under denoise_mode="adaptive" (default). '
                'Set "denoise_mode": "fixed" to use smooth_sigma, or omit smooth_sigma '
                "and tune denoise_tau_still_s / denoise_tau_fast_s / denoise_v_ref_mps."
            )
        if denoise_mode == "fixed":
            bad_adp = [
                k
                for k in ("denoise_tau_still_s", "denoise_tau_fast_s", "denoise_v_ref_mps")
                if k in raw
            ]
            if bad_adp:
                raise ValueError(
                    f"Adaptive denoise keys {bad_adp} are ignored under denoise_mode='fixed'. "
                    'Use "denoise_mode": "adaptive" or remove those keys.'
                )
        denoise_policy = DenoisePolicy(
            mode=denoise_mode,
            smooth_sigma=raw["smooth_sigma"] if "smooth_sigma" in raw else pol.denoise.smooth_sigma,
            tau_still_s=raw["denoise_tau_still_s"] if "denoise_tau_still_s" in raw else pol.denoise.tau_still_s,
            tau_fast_s=raw["denoise_tau_fast_s"] if "denoise_tau_fast_s" in raw else pol.denoise.tau_fast_s,
            v_ref_mps=raw["denoise_v_ref_mps"] if "denoise_v_ref_mps" in raw else pol.denoise.v_ref_mps,
            vel_smooth_s=pol.denoise.vel_smooth_s,
        )

        raw_fc_use = (
            raw["use_foot_contact_grounding"]
            if "use_foot_contact_grounding" in raw
            else pol.foot_contact.use_foot_contact_grounding
        )
        if not isinstance(raw_fc_use, bool):
            raise ValueError(f"use_foot_contact_grounding must be a bool, got {raw_fc_use!r}")
        fc_policy = FootContactPolicy(
            use_foot_contact_grounding=raw_fc_use,
            foot_contact_low=raw["foot_contact_low"] if "foot_contact_low" in raw else pol.foot_contact.foot_contact_low,
            foot_contact_high=raw["foot_contact_high"] if "foot_contact_high" in raw else pol.foot_contact.foot_contact_high,
            height_low_m=pol.foot_contact.height_low_m,
            height_high_m=pol.foot_contact.height_high_m,
            penetration_ramp_m=pol.foot_contact.penetration_ramp_m,
            floor_z=pol.foot_contact.floor_z,
            plant_height_thresh_m=pol.foot_contact.plant_height_thresh_m,
            plant_speed_thresh_mps=pol.foot_contact.plant_speed_thresh_mps,
            plant_min_frames=pol.foot_contact.plant_min_frames,
            plant_blend_frames=pol.foot_contact.plant_blend_frames,
        )

        posture_modifiers = _parse_posture_modifiers(raw, arm_mode=arm_mode)
        strategy_params = _validate_strategy_params(raw["strategy_params"]) if "strategy_params" in raw else MappingProxyType({})

        min_sep = _validate_opt_pos_float(raw.get("min_sep"), "min_sep")
        max_sep = _validate_opt_pos_float(raw.get("max_sep"), "max_sep")

        meta, extras = _extract_recipe_metadata_and_extras(raw, MOTION_RECIPE_KEYS)
        return cls(
            action=action,
            npz=npz,
            arm_mode=arm_mode,
            weapon_strategy=weapon_strategy,
            anchor_mode=anchor_mode,
            carry_hand=carry_hand,
            front_hand=front_hand,
            r_preset=r_preset,
            l_preset=l_preset,
            posture_modifiers=posture_modifiers,
            clavicle=clav_policy,
            denoise=denoise_policy,
            foot_contact=fc_policy,
            f_start=_validate_opt_int(raw.get("f_start"), "f_start", min_value=0),
            f_end=_validate_opt_int(raw.get("f_end"), "f_end", min_value=0),
            t_start=_validate_opt_nonneg_float(raw.get("t_start"), "t_start"),
            t_end=_validate_opt_nonneg_float(raw.get("t_end"), "t_end"),
            target_frames=target_frames,
            timing_knots=_parse_timing_knots(raw),
            ping_pong_loop=_validate_strict_bool(raw.get("ping_pong_loop", False), "ping_pong_loop"),
            yaw_deg=_validate_opt_finite_float(raw.get("yaw_deg"), "yaw_deg"),
            yaw_align_mode=_parse_enum_str(raw, "yaw_align_mode", pol.solver.yaw_align_mode, VALID_YAW_ALIGN_MODES),
            xy_motion_scale=validate_non_negative_float(raw.get("xy_motion_scale", pol.solver.xy_motion_scale), "xy_motion_scale"),
            use_hand_obs=_validate_strict_bool(raw.get("use_hand_obs", True), "use_hand_obs"),
            use_finger_curl=_validate_strict_bool(raw.get("use_finger_curl", True), "use_finger_curl"),
            use_video_jump=_validate_strict_bool(raw.get("use_video_jump", False), "use_video_jump"),
            use_video_pitch=_validate_strict_bool(raw.get("use_video_pitch", False), "use_video_pitch"),
            plant_both_feet=_validate_strict_bool(raw.get("plant_both_feet", False), "plant_both_feet"),
            conf_gate_palm=_validate_strict_bool(raw.get("conf_gate_palm", False), "conf_gate_palm"),
            jump_scale=validate_non_negative_float(raw.get("jump_scale", pol.solver.jump_scale), "jump_scale"),
            airborne_thresh_m=validate_non_negative_float(raw.get("airborne_thresh_m", pol.solver.airborne_thresh_m), "airborne_thresh_m"),
            head_forward_weight=validate_unit_interval(raw.get("head_forward_weight", pol.solver.head_forward_weight), "head_forward_weight"),
            weapon_floor_z=validate_finite_float(raw.get("weapon_floor_z", DEFAULT_WEAPON_FLOOR_Z_M), "weapon_floor_z"),
            carry_rail_pos=_validate_opt_finite_float(raw.get("carry_rail_pos"), "carry_rail_pos"),
            carry_abduction_deg=validate_finite_float(raw.get("carry_abduction_deg", DEFAULT_CARRY_ABDUCTION_DEG), "carry_abduction_deg"),
            max_wrist_bend_deg=validate_finite_float(raw.get("max_wrist_bend_deg", pol.solver.max_wrist_bend_deg), "max_wrist_bend_deg", positive=True),
            smooth_sigma_explicit=(
                denoise_policy.smooth_sigma
                if ("smooth_sigma" in raw or (denoise_mode != "adaptive" and denoise_policy.smooth_sigma != DEFAULT_SMOOTH_SIGMA))
                else None
            ),
            denoise_tau_still_explicit=(
                denoise_policy.tau_still_s
                if ("denoise_tau_still_s" in raw or (denoise_mode != "fixed" and denoise_policy.tau_still_s != DEFAULT_DENOISE_TAU_STILL_S))
                else None
            ),
            denoise_tau_fast_explicit=(
                denoise_policy.tau_fast_s
                if ("denoise_tau_fast_s" in raw or (denoise_mode != "fixed" and denoise_policy.tau_fast_s != DEFAULT_DENOISE_TAU_FAST_S))
                else None
            ),
            denoise_v_ref_explicit=(
                denoise_policy.v_ref_mps
                if ("denoise_v_ref_mps" in raw or (denoise_mode != "fixed" and denoise_policy.v_ref_mps != DEFAULT_DENOISE_V_REF_MPS))
                else None
            ),
            r_grip_sign=_validate_opt_finite_float(raw.get("r_grip_sign"), "r_grip_sign"),
            l_grip_sign=_validate_opt_finite_float(raw.get("l_grip_sign"), "l_grip_sign"),
            s_r_rail=_validate_opt_finite_float(raw.get("s_r_rail"), "s_r_rail"),
            s_l_rail_fixed=_validate_opt_finite_float(raw.get("s_l_rail_fixed"), "s_l_rail_fixed"),
            palm_weight=_validate_opt_nonneg_float(raw.get("palm_weight"), "palm_weight"),
            tw_free_deg=_validate_opt_nonneg_float(raw.get("tw_free_deg"), "tw_free_deg"),
            l_reach_ratio=_validate_opt_pos_float(raw.get("l_reach_ratio"), "l_reach_ratio"),
            plane_z=_validate_opt_finite_float(raw.get("plane_z"), "plane_z"),
            plane_z_blend=_validate_opt_unit_interval(raw.get("plane_z_blend"), "plane_z_blend"),
            min_sep=min_sep,
            max_sep=max_sep,
            hand_sep=_validate_opt_pos_float(raw.get("hand_sep"), "hand_sep"),
            dir_smooth_sigma=_validate_opt_nonneg_float(raw.get("dir_smooth_sigma"), "dir_smooth_sigma"),
            max_pitch_deg=_validate_opt_pos_float(raw.get("max_pitch_deg"), "max_pitch_deg"),
            strategy_params=strategy_params,
            quality_gate=_validate_recipe_quality_gate(raw.get("quality_gate")),
            metadata=meta,
            extra_plugin_keys=extras,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to normalized dict view preserving Tier-2 `--plugin` callback ABI and presence-gated keys."""
        out: dict[str, Any] = {
            "action": self.action,
            "npz": self.npz,
            "arm_mode": self.arm_mode,
            "weapon_strategy": self.weapon_strategy,
            "carry_hand": self.carry_hand,
            "front_hand": self.front_hand,
            "r_preset": self.r_preset,
            "l_preset": self.l_preset,
            "posture_modifiers": list(self.posture_modifiers),
            "clavicle_mode": self.clavicle.mode,
            "denoise_mode": self.denoise.mode,
            "use_foot_contact_grounding": self.foot_contact.use_foot_contact_grounding,
            "foot_contact_low": self.foot_contact.foot_contact_low,
            "foot_contact_high": self.foot_contact.foot_contact_high,
            "ping_pong_loop": self.ping_pong_loop,
            "yaw_align_mode": self.yaw_align_mode,
            "xy_motion_scale": self.xy_motion_scale,
            "use_hand_obs": self.use_hand_obs,
            "use_finger_curl": self.use_finger_curl,
            "use_video_jump": self.use_video_jump,
            "use_video_pitch": self.use_video_pitch,
            "plant_both_feet": self.plant_both_feet,
            "conf_gate_palm": self.conf_gate_palm,
            "jump_scale": self.jump_scale,
            "airborne_thresh_m": self.airborne_thresh_m,
            "head_forward_weight": self.head_forward_weight,
            "weapon_floor_z": self.weapon_floor_z,
            "carry_abduction_deg": self.carry_abduction_deg,
            "max_wrist_bend_deg": self.max_wrist_bend_deg,
        }
        if self.clavicle.mode == "source_2dof":
            out["clavicle_gain"] = self.clavicle.gain
            out["clavicle_elev_limits_deg"] = list(self.clavicle.elev_limits_deg)
            out["clavicle_protract_limits_deg"] = list(self.clavicle.protract_limits_deg)
        if self.smooth_sigma_explicit is not None:
            out["smooth_sigma"] = self.smooth_sigma_explicit
        if self.denoise_tau_still_explicit is not None:
            out["denoise_tau_still_s"] = self.denoise_tau_still_explicit
        if self.denoise_tau_fast_explicit is not None:
            out["denoise_tau_fast_s"] = self.denoise_tau_fast_explicit
        if self.denoise_v_ref_explicit is not None:
            out["denoise_v_ref_mps"] = self.denoise_v_ref_explicit
        for key in (
            "anchor_mode",
            "carry_rail_pos",
            "f_start",
            "f_end",
            "t_start",
            "t_end",
            "target_frames",
            "yaw_deg",
            "r_grip_sign",
            "l_grip_sign",
            "s_r_rail",
            "s_l_rail_fixed",
            "palm_weight",
            "tw_free_deg",
            "l_reach_ratio",
            "plane_z",
            "plane_z_blend",
            "min_sep",
            "max_sep",
            "hand_sep",
            "dir_smooth_sigma",
            "max_pitch_deg",
            "quality_gate",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = _unfreeze_json_value(val) if key == "quality_gate" else val
        if self.timing_knots is not None:
            out["timing_knots"] = _unfreeze_json_value(self.timing_knots)
        if self.strategy_params:
            out["strategy_params"] = _unfreeze_json_value(self.strategy_params)
        out.update(_unfreeze_json_value(self.metadata))
        out.update(_unfreeze_json_value(self.extra_plugin_keys))
        return out


@dataclass(frozen=True, slots=True)
class FbxActionRecipe(_WeaponAnchorRecipeMixin):
    """Typed ActionRecipe contract for `retarget_fbx.py` (preserving context-dependent `None` fields)."""

    action: str
    fbx: str
    arm_mode: str = "fk"
    weapon_strategy: str = "wrist_diff"
    anchor_mode: str | None = None
    carry_hand: str = DEFAULT_CARRY_HAND
    front_hand: str = DEFAULT_FRONT_HAND
    r_preset: str = "Grip_Open"
    l_preset: str = "Grip_Open"
    posture_modifiers: tuple[str, ...] = ()
    clavicle: ClaviclePolicy = field(default_factory=ClaviclePolicy)
    finger_mode: str = "retarget"
    root_motion: str = "in-place"
    foot_ik: str = "ground"
    fps_out: float = DEFAULT_FPS_OUT
    root_xy_scale: float = DEFAULT_ROOT_XY_SCALE
    floor_z: float = DEFAULT_FLOOR_Z_M
    loop_seamless: bool = False
    loop_blend_frames: int = DEFAULT_LOOP_BLEND_FRAMES
    plant_both_feet: bool = False
    max_wrist_bend_deg: float = DEFAULT_MAX_WRIST_BEND_DEG
    carry_rail_pos: float | None = None
    carry_abduction_deg: float = DEFAULT_CARRY_ABDUCTION_DEG
    carry_flip_axis: bool = False
    carry_yaw_deg: float | None = None
    carry_pitch_deg: float | None = None
    carry_roll_deg: float | None = None
    carry_min_lateral_m: float | None = None
    min_sep: float = DEFAULT_MIN_HAND_SEP_M
    max_sep: float = DEFAULT_MAX_HAND_SEP_M
    plant_height_thresh_m: float = DEFAULT_PLANT_HEIGHT_THRESH_M
    plant_speed_thresh_mps: float = DEFAULT_PLANT_SPEED_THRESH_MPS
    plant_min_frames: int = DEFAULT_PLANT_MIN_FRAMES
    plant_blend_frames: int = DEFAULT_PLANT_BLEND_FRAMES
    head_forward_weight: float = DEFAULT_HEAD_FORWARD_WEIGHT
    weapon_floor_z: float = DEFAULT_WEAPON_FLOOR_Z_M
    # Context-dependent & optional clip overrides
    source_profile: str | None = None
    f_start: int | None = None
    f_end: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    target_frames: int | None = None
    timing_knots: tuple[Any, ...] | None = None
    yaw_deg: float | None = None
    r_grip_sign: float | None = None
    l_grip_sign: float | None = None
    s_r_rail: float | None = None
    s_l_rail_fixed: float | None = None
    l_reach_ratio: float | None = None
    plane_z: float | None = None
    plane_z_blend: float | None = None
    hand_sep: float | None = None
    dir_smooth_sigma: float | None = None
    max_pitch_deg: float | None = None
    strategy_params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    quality_gate: Any = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    extra_plugin_keys: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "fbx",
            _require_nonempty_str(self.fbx, "fbx", msg="Clip config requires a non-empty 'fbx' path."),
        )
        if str(self.weapon_strategy).strip() == "world_axis":
            raise ValueError(
                "weapon_strategy='world_axis' is supported only in retarget_motion.py, not retarget_fbx.py."
            )
        if not isinstance(self.finger_mode, str) or self.finger_mode.strip() not in VALID_FINGER_MODES:
            raise ValueError(f"Invalid finger_mode={self.finger_mode!r}; expected one of {VALID_FINGER_MODES}")
        object.__setattr__(self, "finger_mode", self.finger_mode.strip())
        if not isinstance(self.root_motion, str) or self.root_motion.strip() not in VALID_ROOT_MOTION_MODES:
            raise ValueError(f"Invalid root_motion={self.root_motion!r}; expected one of {VALID_ROOT_MOTION_MODES}")
        object.__setattr__(self, "root_motion", self.root_motion.strip())
        if not isinstance(self.foot_ik, str) or self.foot_ik.strip() not in VALID_FOOT_IK_MODES:
            raise ValueError(f"Invalid foot_ik={self.foot_ik!r}; expected one of {VALID_FOOT_IK_MODES}")
        object.__setattr__(self, "foot_ik", self.foot_ik.strip())
        object.__setattr__(self, "fps_out", validate_output_fps(self.fps_out, "fps_out"))
        object.__setattr__(self, "root_xy_scale", validate_non_negative_float(self.root_xy_scale, "root_xy_scale"))
        object.__setattr__(self, "floor_z", validate_finite_float(self.floor_z, "floor_z"))
        _validate_strict_bool(self.loop_seamless, "loop_seamless")
        object.__setattr__(self, "loop_blend_frames", validate_int(self.loop_blend_frames, "loop_blend_frames", min_value=0))
        _validate_strict_bool(self.carry_flip_axis, "carry_flip_axis")
        object.__setattr__(self, "carry_yaw_deg", _validate_opt_finite_float(self.carry_yaw_deg, "carry_yaw_deg"))
        object.__setattr__(self, "carry_pitch_deg", _validate_opt_finite_float(self.carry_pitch_deg, "carry_pitch_deg"))
        object.__setattr__(self, "carry_roll_deg", _validate_opt_finite_float(self.carry_roll_deg, "carry_roll_deg"))
        object.__setattr__(self, "carry_min_lateral_m", _validate_opt_nonneg_float(self.carry_min_lateral_m, "carry_min_lateral_m"))
        object.__setattr__(self, "plant_height_thresh_m", validate_non_negative_float(self.plant_height_thresh_m, "plant_height_thresh_m"))
        object.__setattr__(self, "plant_speed_thresh_mps", validate_non_negative_float(self.plant_speed_thresh_mps, "plant_speed_thresh_mps"))
        object.__setattr__(self, "plant_min_frames", validate_int(self.plant_min_frames, "plant_min_frames", min_value=1))
        object.__setattr__(self, "plant_blend_frames", validate_int(self.plant_blend_frames, "plant_blend_frames", min_value=0))
        object.__setattr__(self, "source_profile", _validate_opt_nonempty_str(self.source_profile, "source_profile"))
        _validate_recipe_common_invariants(self, solver="fbx")

    @classmethod
    def from_dict(
        cls,
        raw: Any,
        *,
        base_policy: HumanoidRetargetPolicy | None = None,
        allow_unknown_keys: bool = False,
    ) -> FbxActionRecipe:
        _check_recipe_common_keys(raw, "fbx", allow_unknown_keys)
        pol = base_policy if base_policy is not None else DEFAULT_HUMANOID_POLICY
        fbx = _require_nonempty_str(raw.get("fbx"), "fbx", msg="Clip config requires a non-empty 'fbx' path.")
        if "action" in raw:
            action = _require_nonempty_str(raw["action"], "action")
        else:
            action = Path(fbx).stem

        arm_mode = _parse_enum_str(raw, "arm_mode", "fk", VALID_ARM_MODES)
        weapon_strategy = _require_nonempty_str(
            raw["weapon_strategy"] if "weapon_strategy" in raw else "wrist_diff",
            "weapon_strategy",
            msg="weapon_strategy must be a non-empty string.",
        )

        anchor_mode: str | None = None
        if "anchor_mode" in raw:
            if arm_mode != "weapon-2hand":
                raise ValueError(
                    f"anchor_mode is only supported when arm_mode='weapon-2hand', got arm_mode={arm_mode!r}."
                )
            raw_am = raw["anchor_mode"]
            if not isinstance(raw_am, str) or raw_am.strip() not in VALID_RECIPE_ANCHOR_MODES:
                raise ValueError(f"Invalid anchor_mode={raw_am!r}; expected one of {VALID_RECIPE_ANCHOR_MODES}")
            anchor_mode = raw_am.strip()

        carry_hand = _parse_enum_str(raw, "carry_hand", DEFAULT_CARRY_HAND, VALID_HAND_SIDES, upper=True)
        front_hand = _parse_enum_str(raw, "front_hand", DEFAULT_FRONT_HAND, VALID_HAND_SIDES, upper=True)

        target_frames = _validate_opt_int(raw.get("target_frames"), "target_frames", min_value=2)
        def_r, def_l = _resolve_default_hand_presets_schema(arm_mode, carry_hand)
        r_preset = _validate_hand_preset_name(raw["r_preset"] if "r_preset" in raw else def_r, "r_preset")
        l_preset = _validate_hand_preset_name(raw["l_preset"] if "l_preset" in raw else def_l, "l_preset")

        clav_policy, _ = _parse_clavicle_fields_from_recipe(raw, base_clavicle=pol.clavicle)

        finger_mode = _parse_enum_str(raw, "finger_mode", "retarget", VALID_FINGER_MODES)
        root_motion = _parse_enum_str(raw, "root_motion", "in-place", VALID_ROOT_MOTION_MODES)
        foot_ik = _parse_enum_str(raw, "foot_ik", "ground", VALID_FOOT_IK_MODES)
        fps_out = validate_output_fps(raw["fps_out"] if "fps_out" in raw else pol.solver.default_fps_out, "fps_out")

        posture_modifiers = _parse_posture_modifiers(raw, arm_mode=arm_mode)
        strategy_params = _validate_strategy_params(raw["strategy_params"]) if "strategy_params" in raw else MappingProxyType({})

        min_sep = validate_finite_float(raw["min_sep"] if "min_sep" in raw else DEFAULT_MIN_HAND_SEP_M, "min_sep", positive=True)
        max_sep = validate_finite_float(raw["max_sep"] if "max_sep" in raw else DEFAULT_MAX_HAND_SEP_M, "max_sep", positive=True)

        meta, extras = _extract_recipe_metadata_and_extras(raw, FBX_RECIPE_KEYS)
        return cls(
            action=action,
            fbx=fbx,
            arm_mode=arm_mode,
            weapon_strategy=weapon_strategy,
            anchor_mode=anchor_mode,
            carry_hand=carry_hand,
            front_hand=front_hand,
            r_preset=r_preset,
            l_preset=l_preset,
            posture_modifiers=posture_modifiers,
            clavicle=clav_policy,
            finger_mode=finger_mode,
            root_motion=root_motion,
            foot_ik=foot_ik,
            fps_out=fps_out,
            root_xy_scale=validate_non_negative_float(raw.get("root_xy_scale", pol.solver.default_root_xy_scale), "root_xy_scale"),
            floor_z=validate_finite_float(raw.get("floor_z", pol.foot_contact.floor_z), "floor_z"),
            loop_seamless=_validate_strict_bool(raw.get("loop_seamless", False), "loop_seamless"),
            loop_blend_frames=validate_int(raw.get("loop_blend_frames", pol.solver.default_loop_blend_frames), "loop_blend_frames", min_value=0),
            plant_both_feet=_validate_strict_bool(raw.get("plant_both_feet", False), "plant_both_feet"),
            max_wrist_bend_deg=validate_finite_float(raw.get("max_wrist_bend_deg", pol.solver.max_wrist_bend_deg), "max_wrist_bend_deg", positive=True),
            carry_rail_pos=_validate_opt_finite_float(raw.get("carry_rail_pos"), "carry_rail_pos"),
            carry_abduction_deg=validate_finite_float(raw.get("carry_abduction_deg", DEFAULT_CARRY_ABDUCTION_DEG), "carry_abduction_deg"),
            carry_flip_axis=_validate_strict_bool(raw.get("carry_flip_axis", False), "carry_flip_axis"),
            carry_yaw_deg=_validate_opt_finite_float(raw.get("carry_yaw_deg"), "carry_yaw_deg"),
            carry_pitch_deg=_validate_opt_finite_float(raw.get("carry_pitch_deg"), "carry_pitch_deg"),
            carry_roll_deg=_validate_opt_finite_float(raw.get("carry_roll_deg"), "carry_roll_deg"),
            carry_min_lateral_m=_validate_opt_nonneg_float(raw.get("carry_min_lateral_m"), "carry_min_lateral_m"),
            min_sep=min_sep,
            max_sep=max_sep,
            plant_height_thresh_m=validate_non_negative_float(raw.get("plant_height_thresh_m", pol.foot_contact.plant_height_thresh_m), "plant_height_thresh_m"),
            plant_speed_thresh_mps=validate_non_negative_float(raw.get("plant_speed_thresh_mps", pol.foot_contact.plant_speed_thresh_mps), "plant_speed_thresh_mps"),
            plant_min_frames=validate_int(raw.get("plant_min_frames", pol.foot_contact.plant_min_frames), "plant_min_frames", min_value=1),
            plant_blend_frames=validate_int(raw.get("plant_blend_frames", pol.foot_contact.plant_blend_frames), "plant_blend_frames", min_value=0),
            head_forward_weight=validate_unit_interval(raw.get("head_forward_weight", pol.solver.head_forward_weight), "head_forward_weight"),
            weapon_floor_z=validate_finite_float(raw.get("weapon_floor_z", DEFAULT_WEAPON_FLOOR_Z_M), "weapon_floor_z"),
            source_profile=_validate_opt_nonempty_str(raw.get("source_profile"), "source_profile"),
            f_start=_validate_opt_int(raw.get("f_start"), "f_start", min_value=0),
            f_end=_validate_opt_int(raw.get("f_end"), "f_end", min_value=0),
            t_start=_validate_opt_nonneg_float(raw.get("t_start"), "t_start"),
            t_end=_validate_opt_nonneg_float(raw.get("t_end"), "t_end"),
            target_frames=target_frames,
            timing_knots=_parse_timing_knots(raw),
            yaw_deg=_validate_opt_finite_float(raw.get("yaw_deg"), "yaw_deg"),
            r_grip_sign=_validate_opt_finite_float(raw.get("r_grip_sign"), "r_grip_sign"),
            l_grip_sign=_validate_opt_finite_float(raw.get("l_grip_sign"), "l_grip_sign"),
            s_r_rail=_validate_opt_finite_float(raw.get("s_r_rail"), "s_r_rail"),
            s_l_rail_fixed=_validate_opt_finite_float(raw.get("s_l_rail_fixed"), "s_l_rail_fixed"),
            l_reach_ratio=_validate_opt_pos_float(raw.get("l_reach_ratio"), "l_reach_ratio"),
            plane_z=_validate_opt_finite_float(raw.get("plane_z"), "plane_z"),
            plane_z_blend=_validate_opt_unit_interval(raw.get("plane_z_blend"), "plane_z_blend"),
            hand_sep=_validate_opt_pos_float(raw.get("hand_sep"), "hand_sep"),
            dir_smooth_sigma=_validate_opt_nonneg_float(raw.get("dir_smooth_sigma"), "dir_smooth_sigma"),
            max_pitch_deg=_validate_opt_pos_float(raw.get("max_pitch_deg"), "max_pitch_deg"),
            strategy_params=strategy_params,
            quality_gate=_validate_recipe_quality_gate(raw.get("quality_gate")),
            metadata=meta,
            extra_plugin_keys=extras,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to normalized dict view preserving Tier-2 `--plugin` callback ABI."""
        out: dict[str, Any] = {
            "action": self.action,
            "fbx": self.fbx,
            "arm_mode": self.arm_mode,
            "weapon_strategy": self.weapon_strategy,
            "carry_hand": self.carry_hand,
            "front_hand": self.front_hand,
            "r_preset": self.r_preset,
            "l_preset": self.l_preset,
            "posture_modifiers": list(self.posture_modifiers),
            "clavicle_mode": self.clavicle.mode,
            "finger_mode": self.finger_mode,
            "root_motion": self.root_motion,
            "foot_ik": self.foot_ik,
            "fps_out": self.fps_out,
            "root_xy_scale": self.root_xy_scale,
            "floor_z": self.floor_z,
            "loop_seamless": self.loop_seamless,
            "loop_blend_frames": self.loop_blend_frames,
            "plant_both_feet": self.plant_both_feet,
            "max_wrist_bend_deg": self.max_wrist_bend_deg,
            "carry_abduction_deg": self.carry_abduction_deg,
            "carry_flip_axis": self.carry_flip_axis,
            "min_sep": self.min_sep,
            "max_sep": self.max_sep,
            "plant_height_thresh_m": self.plant_height_thresh_m,
            "plant_speed_thresh_mps": self.plant_speed_thresh_mps,
            "plant_min_frames": self.plant_min_frames,
            "plant_blend_frames": self.plant_blend_frames,
            "head_forward_weight": self.head_forward_weight,
            "weapon_floor_z": self.weapon_floor_z,
        }
        if self.clavicle.mode == "source_2dof":
            out["clavicle_gain"] = self.clavicle.gain
            out["clavicle_elev_limits_deg"] = list(self.clavicle.elev_limits_deg)
            out["clavicle_protract_limits_deg"] = list(self.clavicle.protract_limits_deg)
        for key in (
            "anchor_mode",
            "source_profile",
            "carry_rail_pos",
            "carry_yaw_deg",
            "carry_pitch_deg",
            "carry_roll_deg",
            "carry_min_lateral_m",
            "f_start",
            "f_end",
            "t_start",
            "t_end",
            "target_frames",
            "yaw_deg",
            "r_grip_sign",
            "l_grip_sign",
            "s_r_rail",
            "s_l_rail_fixed",
            "l_reach_ratio",
            "plane_z",
            "plane_z_blend",
            "hand_sep",
            "dir_smooth_sigma",
            "max_pitch_deg",
            "quality_gate",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = _unfreeze_json_value(val) if key == "quality_gate" else val
        if self.timing_knots is not None:
            out["timing_knots"] = _unfreeze_json_value(self.timing_knots)
        if self.strategy_params:
            out["strategy_params"] = _unfreeze_json_value(self.strategy_params)
        out.update(_unfreeze_json_value(self.metadata))
        out.update(_unfreeze_json_value(self.extra_plugin_keys))
        return out


# ---------------------------------------------------------------------------
# Video Production Domain Contracts (SSOT: VideoPreset & VideoGenerationConfig)
# ---------------------------------------------------------------------------


def snap_h3_frame_count(frames: int) -> int:
    """Snap a requested video frame count upward to `tela`'s MiniMax-H3 `17k + 5` cadence.

    Scoped strictly to `tela_minimax_h3` (not ComfyUI `4n + 1`). Fails closed on `frames < 5`
    or non-integer/boolean inputs.
    """
    n = validate_int(frames, "frames", min_value=H3_TELA_FRAME_MIN)
    rem = (n - H3_TELA_FRAME_MIN) % H3_TELA_FRAME_STRIDE
    if rem == 0:
        return n
    return n + (H3_TELA_FRAME_STRIDE - rem)


def _validate_tela_quant_specs(raw: Sequence[str], field_name: str) -> tuple[str, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{field_name} must be a list of '<part>=<type>' strings, got {type(raw).__name__}")
    out: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name}[{idx}] must be a non-empty '<part>=<type>' string, got {item!r}")
        cleaned = item.strip()
        if cleaned.count("=") != 1:
            raise ValueError(f"{field_name}[{idx}] must have form '<part>=<type>', got {item!r}")
        part, qtype = cleaned.split("=", 1)
        part_norm = part.strip().lower()
        qtype_norm = qtype.strip().lower()
        if part_norm not in VALID_TELA_QUANT_PARTS or not qtype_norm:
            raise ValueError(
                f"{field_name}[{idx}] has invalid quant spec {item!r}; "
                f"part must be one of {sorted(VALID_TELA_QUANT_PARTS)} with non-empty type."
            )
        out.append(f"{part_norm}={qtype_norm}")
    return tuple(out)


def _validate_str_tuple(raw: Any, field_name: str) -> tuple[str, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{field_name} must be a list of non-empty strings, got {type(raw).__name__}")
    out: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name}[{idx}] must be a non-empty string, got {item!r}")
        out.append(item.strip())
    return tuple(out)


def _validate_tela_dim(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    dim = validate_int(value, field_name, min_value=H3_TELA_DIMENSION_MULTIPLE)
    if dim % H3_TELA_DIMENSION_MULTIPLE != 0:
        raise ValueError(
            f"{field_name} must be a positive multiple of {H3_TELA_DIMENSION_MULTIPLE}, got {dim}."
        )
    return dim


@dataclass(frozen=True, slots=True)
class VideoPreset:
    """Pure-stdlib declarative `tela` video generation preset contract (generic core layer)."""

    name: str
    mode: str = "i2v"
    description: str = ""
    checkpoint: str = ""
    tela_preset: str = ""
    loras: tuple[str, ...] = ()
    quant: tuple[str, ...] = DEFAULT_TELA_QUANT
    audio: str = DEFAULT_TELA_AUDIO_MODE
    width: int | None = None
    height: int | None = None
    frames: int | None = None
    steps: int | None = None
    knots: str = ""
    sampler: str = DEFAULT_TELA_SAMPLER
    cfg: float = DEFAULT_TELA_CFG
    shift: str = ""
    spark: str = "auto"
    spectral: str = "off"
    vram_budget: str = DEFAULT_TELA_VRAM_BUDGET
    ram_budget: str = ""
    guide_max_mp: float | None = None
    keyframe_until: float | None = None
    window_frames: int = 0
    drop_seam_frames: int = DEFAULT_TELA_DROP_SEAM_FRAMES
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"VideoPreset.name must be a non-empty string, got {self.name!r}")
        object.__setattr__(self, "name", self.name.strip())

        if not isinstance(self.mode, str) or self.mode.strip().lower() not in VALID_VIDEO_MODES:
            raise ValueError(
                f"VideoPreset.mode must be one of {sorted(VALID_VIDEO_MODES)}, got {self.mode!r}"
            )
        object.__setattr__(self, "mode", self.mode.strip().lower())

        for sk in ("description", "checkpoint", "tela_preset", "knots", "shift", "vram_budget", "ram_budget"):
            val = getattr(self, sk)
            if not isinstance(val, str):
                raise ValueError(f"VideoPreset.{sk} must be a string, got {type(val).__name__}")
            object.__setattr__(self, sk, val.strip())

        object.__setattr__(self, "loras", _validate_str_tuple(self.loras, "VideoPreset.loras"))
        object.__setattr__(self, "quant", _validate_tela_quant_specs(self.quant, "VideoPreset.quant"))
        object.__setattr__(self, "extra_args", _validate_str_tuple(self.extra_args, "VideoPreset.extra_args"))

        if not isinstance(self.audio, str) or self.audio.strip().lower() not in VALID_TELA_AUDIO_MODES:
            raise ValueError(
                f"VideoPreset.audio must be one of {sorted(VALID_TELA_AUDIO_MODES)}, got {self.audio!r}"
            )
        object.__setattr__(self, "audio", self.audio.strip().lower())

        w = _validate_tela_dim(self.width, "VideoPreset.width")
        h = _validate_tela_dim(self.height, "VideoPreset.height")
        if (w is None) != (h is None):
            raise ValueError("VideoPreset.width and VideoPreset.height must be set together or both omitted.")
        object.__setattr__(self, "width", w)
        object.__setattr__(self, "height", h)

        if self.frames is not None:
            object.__setattr__(
                self, "frames", validate_int(self.frames, "VideoPreset.frames", min_value=H3_TELA_FRAME_MIN)
            )

        if self.steps is not None:
            object.__setattr__(self, "steps", validate_int(self.steps, "VideoPreset.steps", min_value=1))
        if self.steps is not None and self.knots:
            raise ValueError("VideoPreset cannot specify both `steps` and `knots` (mutually exclusive in tela).")

        if not isinstance(self.sampler, str) or self.sampler.strip().lower() not in VALID_TELA_SAMPLERS:
            raise ValueError(
                f"VideoPreset.sampler must be one of {sorted(VALID_TELA_SAMPLERS)}, got {self.sampler!r}"
            )
        object.__setattr__(self, "sampler", self.sampler.strip().lower())

        object.__setattr__(self, "cfg", validate_finite_float(self.cfg, "VideoPreset.cfg", positive=True))

        if not isinstance(self.spark, str) or self.spark.strip().lower() not in VALID_TELA_SPARK_MODES:
            raise ValueError(
                f"VideoPreset.spark must be one of {sorted(VALID_TELA_SPARK_MODES)}, got {self.spark!r}"
            )
        object.__setattr__(self, "spark", self.spark.strip().lower())

        if not isinstance(self.spectral, str) or self.spectral.strip().lower() not in VALID_TELA_SPECTRAL_MODES:
            raise ValueError(
                f"VideoPreset.spectral must be one of {sorted(VALID_TELA_SPECTRAL_MODES)}, got {self.spectral!r}"
            )
        object.__setattr__(self, "spectral", self.spectral.strip().lower())

        if self.guide_max_mp is not None:
            object.__setattr__(
                self,
                "guide_max_mp",
                validate_finite_float(self.guide_max_mp, "VideoPreset.guide_max_mp", positive=True),
            )
        if self.keyframe_until is not None:
            object.__setattr__(
                self,
                "keyframe_until",
                validate_unit_interval(self.keyframe_until, "VideoPreset.keyframe_until"),
            )
        object.__setattr__(
            self, "window_frames", validate_int(self.window_frames, "VideoPreset.window_frames", min_value=0)
        )
        object.__setattr__(
            self, "drop_seam_frames", validate_int(self.drop_seam_frames, "VideoPreset.drop_seam_frames", min_value=0)
        )

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> VideoPreset:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON/YAML object for VideoPreset{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "VideoPreset", source)
        if "name" not in raw:
            raise ValueError(f"VideoPreset{ctx} missing required key 'name'.")
        kwargs: dict[str, Any] = dict(raw)
        for seq_k in ("loras", "quant", "extra_args"):
            if seq_k in kwargs:
                kwargs[seq_k] = _validate_str_tuple(kwargs[seq_k], f"VideoPreset.{seq_k}{ctx}")
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path) -> VideoPreset:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"VideoPreset JSON not found: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(raw, source=str(p))

    def to_json_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "mode": self.mode,
        }
        if self.description:
            out["description"] = self.description
        if self.checkpoint:
            out["checkpoint"] = self.checkpoint
        if self.tela_preset:
            out["tela_preset"] = self.tela_preset
        if self.loras:
            out["loras"] = list(self.loras)
        out["quant"] = list(self.quant)
        out["audio"] = self.audio
        if self.width is not None:
            out["width"] = self.width
        if self.height is not None:
            out["height"] = self.height
        if self.frames is not None:
            out["frames"] = self.frames
        if self.steps is not None:
            out["steps"] = self.steps
        out["sampler"] = self.sampler
        out["cfg"] = self.cfg
        if self.shift:
            out["shift"] = self.shift
        if self.knots:
            out["knots"] = self.knots
        out["spark"] = self.spark
        out["spectral"] = self.spectral
        out["vram_budget"] = self.vram_budget
        if self.ram_budget:
            out["ram_budget"] = self.ram_budget
        if self.guide_max_mp is not None:
            out["guide_max_mp"] = self.guide_max_mp
        if self.keyframe_until is not None:
            out["keyframe_until"] = self.keyframe_until
        if self.window_frames != 0:
            out["window_frames"] = self.window_frames
        if self.drop_seam_frames != DEFAULT_TELA_DROP_SEAM_FRAMES:
            out["drop_seam_frames"] = self.drop_seam_frames
        if self.extra_args:
            out["extra_args"] = list(self.extra_args)
        return out


@dataclass(frozen=True, slots=True)
class PromptSubject:
    """Model-agnostic subject/asset definition inside a declarative `PromptSpec`."""

    id: str
    description: str
    ref: str = ""
    retention: str = ""
    retention_note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"PromptSubject.id must be a non-empty string, got {self.id!r}")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError(f"PromptSubject.description must be a non-empty string, got {self.description!r}")
        if not isinstance(self.ref, str):
            raise ValueError(f"PromptSubject.ref must be a string, got {type(self.ref).__name__}")
        if not isinstance(self.retention, str):
            raise ValueError(f"PromptSubject.retention must be a string, got {type(self.retention).__name__}")
        if not isinstance(self.retention_note, str):
            raise ValueError(
                f"PromptSubject.retention_note must be a string, got {type(self.retention_note).__name__}"
            )

        clean_ref = self.ref.strip()
        ref_kind = ""
        if clean_ref:
            m = PROMPT_REF_TAG_RE.match(clean_ref)
            if m is None:
                raise ValueError(
                    f"PromptSubject.ref must match '<Picture N>', '<Video K>', or '<Audio M>' (1-based), "
                    f"got {self.ref!r}."
                )
            ref_kind = m.group(1)

        clean_retention = self.retention.strip().lower()
        if clean_retention:
            if clean_retention not in VALID_PROMPT_RETENTION_MODES:
                raise ValueError(
                    f"PromptSubject.retention must be one of {sorted(VALID_PROMPT_RETENTION_MODES)}, "
                    f"got {self.retention!r}."
                )
            if ref_kind == "Audio" and clean_retention not in VALID_AUDIO_RETENTION_MODES:
                raise ValueError(
                    f"PromptSubject.retention={clean_retention!r} is invalid for audio ref {clean_ref!r}; "
                    f"expected one of {sorted(VALID_AUDIO_RETENTION_MODES)}."
                )
            if ref_kind in ("Picture", "Video") and clean_retention not in VALID_VISUAL_RETENTION_MODES:
                raise ValueError(
                    f"PromptSubject.retention={clean_retention!r} is invalid for visual ref {clean_ref!r}; "
                    f"expected one of {sorted(VALID_VISUAL_RETENTION_MODES)}."
                )

        object.__setattr__(self, "id", self.id.strip())
        object.__setattr__(self, "description", self.description.strip())
        object.__setattr__(self, "ref", clean_ref)
        object.__setattr__(self, "retention", clean_retention)
        object.__setattr__(self, "retention_note", self.retention_note.strip())

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> PromptSubject:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping for PromptSubject{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "PromptSubject", source)
        for req_k in ("id", "description"):
            if req_k not in raw:
                raise ValueError(f"PromptSubject{ctx} missing required key {req_k!r}.")
        kwargs: dict[str, Any] = {}
        for k, v in raw.items():
            if v is None and k in ("ref", "retention", "retention_note"):
                kwargs[k] = ""
            else:
                kwargs[k] = v
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "description": self.description,
        }
        if self.ref:
            out["ref"] = self.ref
        if self.retention:
            out["retention"] = self.retention
        if self.retention_note:
            out["retention_note"] = self.retention_note
        return out


@dataclass(frozen=True, slots=True)
class PromptBeat:
    """Single monotonic time-bounded motion beat inside `PromptSpec.timeline`."""

    start_s: float
    end_s: float
    action: str
    shot: int = 1

    def __post_init__(self) -> None:
        s0 = validate_non_negative_float(self.start_s, "PromptBeat.start_s")
        s1 = validate_finite_float(self.end_s, "PromptBeat.end_s", positive=True)
        if s1 <= s0:
            raise ValueError(f"PromptBeat.end_s ({s1}) must be strictly greater than start_s ({s0}).")
        if not isinstance(self.action, str) or not self.action.strip():
            raise ValueError(f"PromptBeat.action must be a non-empty string, got {self.action!r}")
        shot_val = validate_int(self.shot, "PromptBeat.shot", min_value=1)
        object.__setattr__(self, "start_s", s0)
        object.__setattr__(self, "end_s", s1)
        object.__setattr__(self, "action", self.action.strip())
        object.__setattr__(self, "shot", shot_val)

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> PromptBeat:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping for PromptBeat{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "PromptBeat", source)
        for req_k in ("start_s", "end_s", "action"):
            if req_k not in raw:
                raise ValueError(f"PromptBeat{ctx} missing required key {req_k!r}.")
        return cls(**dict(raw))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "start_s": self.start_s,
            "end_s": self.end_s,
            "action": self.action,
        }
        if self.shot != 1:
            out["shot"] = self.shot
        return out


@dataclass(frozen=True, slots=True)
class PromptSpec:
    """Model-agnostic structured creative intent contract compiled by `PromptFormatterRegistry`.

    Required creative invariants (fail-closed, zero hardcoded defaults):
      - `subjects`: non-empty sequence of unique subject definitions
      - `camera`: non-empty camera angle, lens/motion lock, and framing specification (string or mapping)
      - `timeline`: non-empty monotonic, non-overlapping beat sequence with non-decreasing shot indices
    Optional / neutral defaults:
      - `scene=""`, `summary=""`, `constraints=()`, `soundscape="N/A"`, `music="N/A"`, `negative_prompt=""`
    """

    subjects: tuple[PromptSubject, ...] = ()
    camera: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    timeline: tuple[PromptBeat, ...] = ()
    scene: str = ""
    summary: str = ""
    constraints: tuple[str, ...] = ()
    soundscape: str = DEFAULT_PROMPT_SOUNDSCAPE
    music: str = DEFAULT_PROMPT_MUSIC
    negative_prompt: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.subjects, (str, bytes)) or not isinstance(self.subjects, Sequence):
            raise ValueError(f"PromptSpec.subjects must be a sequence of PromptSubject, got {type(self.subjects).__name__}")
        clean_subjects: list[PromptSubject] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(self.subjects):
            subj = item if isinstance(item, PromptSubject) else PromptSubject.from_dict(item)
            key = subj.id.lower()
            if key in seen_ids:
                raise ValueError(f"Duplicate PromptSpec.subjects id {subj.id!r} at index {idx}.")
            seen_ids.add(key)
            clean_subjects.append(subj)
        if not clean_subjects:
            raise ValueError("PromptSpec.subjects must contain at least one subject definition.")
        object.__setattr__(self, "subjects", tuple(clean_subjects))

        if isinstance(self.camera, str):
            cam_text = self.camera.strip()
            frozen_cam: Mapping[str, str] = MappingProxyType({"description": cam_text}) if cam_text else MappingProxyType({})
        else:
            cam_map = _freeze_str_map(
                self.camera,
                "PromptSpec.camera",
                require_non_empty_keys=True,
                require_non_empty_values=True,
                strip_values=True,
            )
            frozen_cam = MappingProxyType({}) if cam_map is None else cam_map
        if not frozen_cam:
            raise ValueError(
                "PromptSpec.camera is required and must be a non-empty string or mapping "
                "(e.g. camera angle, motion lock, and framing)."
            )
        object.__setattr__(self, "camera", frozen_cam)

        if isinstance(self.timeline, (str, bytes)) or not isinstance(self.timeline, Sequence):
            raise ValueError(f"PromptSpec.timeline must be a sequence of PromptBeat, got {type(self.timeline).__name__}")
        clean_beats: list[PromptBeat] = []
        for idx, item in enumerate(self.timeline):
            beat = item if isinstance(item, PromptBeat) else PromptBeat.from_dict(item)
            if clean_beats:
                prev = clean_beats[-1]
                if beat.start_s < prev.end_s:
                    raise ValueError(
                        f"PromptSpec.timeline[{idx}] start_s ({beat.start_s}) overlaps or precedes "
                        f"previous beat end_s ({prev.end_s})."
                    )
                if beat.shot < prev.shot:
                    raise ValueError(
                        f"PromptSpec.timeline[{idx}] shot ({beat.shot}) cannot decrease after "
                        f"previous beat shot ({prev.shot})."
                    )
            clean_beats.append(beat)
        if not clean_beats:
            raise ValueError("PromptSpec.timeline must contain at least one motion beat.")
        if clean_beats[0].start_s > PROMPT_DURATION_TOLERANCE_S:
            raise ValueError(
                f"PromptSpec.timeline must start at 0.00s (got {clean_beats[0].start_s:.2f}s)."
            )
        object.__setattr__(self, "timeline", tuple(clean_beats))

        for opt_str in ("scene", "summary"):
            val = getattr(self, opt_str)
            if not isinstance(val, str):
                raise ValueError(f"PromptSpec.{opt_str} must be a string, got {type(val).__name__}")
            object.__setattr__(self, opt_str, val.strip())

        object.__setattr__(self, "constraints", _validate_str_tuple(self.constraints, "PromptSpec.constraints"))

        for field_name, default_val in (
            ("soundscape", DEFAULT_PROMPT_SOUNDSCAPE),
            ("music", DEFAULT_PROMPT_MUSIC),
        ):
            raw_v = getattr(self, field_name)
            if not isinstance(raw_v, str):
                raise ValueError(f"PromptSpec.{field_name} must be a string, got {type(raw_v).__name__}")
            cleaned = raw_v.strip()
            object.__setattr__(self, field_name, cleaned if cleaned else default_val)

        if not isinstance(self.negative_prompt, str):
            raise ValueError(
                f"PromptSpec.negative_prompt must be a string, got {type(self.negative_prompt).__name__}"
            )
        object.__setattr__(self, "negative_prompt", self.negative_prompt.strip())

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> PromptSpec:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML/JSON object for PromptSpec{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "PromptSpec", source)
        kwargs: dict[str, Any] = {}
        if "subjects" in raw:
            raw_subjs = raw["subjects"]
            if isinstance(raw_subjs, (str, bytes)) or not isinstance(raw_subjs, Sequence):
                raise ValueError(f"PromptSpec.subjects{ctx} must be a list of subject objects.")
            kwargs["subjects"] = tuple(
                s if isinstance(s, PromptSubject) else PromptSubject.from_dict(s, source=source) for s in raw_subjs
            )
        if "camera" in raw:
            kwargs["camera"] = raw["camera"]
        if "timeline" in raw and raw["timeline"] is not None:
            raw_tl = raw["timeline"]
            if isinstance(raw_tl, (str, bytes)) or not isinstance(raw_tl, Sequence):
                raise ValueError(f"PromptSpec.timeline{ctx} must be a list of timeline beats.")
            kwargs["timeline"] = tuple(
                b if isinstance(b, PromptBeat) else PromptBeat.from_dict(b, source=source) for b in raw_tl
            )
        if "scene" in raw and raw["scene"] is not None:
            kwargs["scene"] = raw["scene"]
        if "summary" in raw and raw["summary"] is not None:
            kwargs["summary"] = raw["summary"]
        if "constraints" in raw:
            kwargs["constraints"] = () if raw["constraints"] is None else raw["constraints"]
        if "soundscape" in raw:
            kwargs["soundscape"] = DEFAULT_PROMPT_SOUNDSCAPE if raw["soundscape"] is None else raw["soundscape"]
        if "music" in raw:
            kwargs["music"] = DEFAULT_PROMPT_MUSIC if raw["music"] is None else raw["music"]
        if "negative_prompt" in raw:
            kwargs["negative_prompt"] = "" if raw["negative_prompt"] is None else raw["negative_prompt"]
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path) -> PromptSpec:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"PromptSpec JSON not found: {p}")
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")), source=str(p))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "subjects": [s.to_dict() for s in self.subjects],
            "camera": dict(self.camera),
            "timeline": [b.to_dict() for b in self.timeline],
        }
        if self.scene:
            out["scene"] = self.scene
        if self.summary:
            out["summary"] = self.summary
        if self.constraints:
            out["constraints"] = list(self.constraints)
        out["soundscape"] = self.soundscape
        out["music"] = self.music
        if self.negative_prompt:
            out["negative_prompt"] = self.negative_prompt
        return out


@dataclass(frozen=True, slots=True)
class ComfyUIVideoOptions:
    """Typed `video_generation.backends.comfyui_minimax_h3` options (fail-closed on unknown keys)."""

    width: int = DEFAULT_VIDEO_WIDTH
    height: int = DEFAULT_VIDEO_HEIGHT
    length: int = DEFAULT_VIDEO_FRAMES
    steps: int = DEFAULT_COMFYUI_H3_STEPS
    seed: int = DEFAULT_VIDEO_SEED
    comfy_dir: str | None = None
    comfy_python: str | None = None
    model_cache_dir: str | None = None
    port: int = DEFAULT_COMFYUI_PORT
    timeout: int = DEFAULT_COMFYUI_H3_TIMEOUT_S

    def __post_init__(self) -> None:
        object.__setattr__(self, "width", validate_int(self.width, "comfyui_minimax_h3.width", min_value=1))
        object.__setattr__(self, "height", validate_int(self.height, "comfyui_minimax_h3.height", min_value=1))
        object.__setattr__(self, "length", validate_int(self.length, "comfyui_minimax_h3.length", min_value=1))
        object.__setattr__(self, "steps", validate_int(self.steps, "comfyui_minimax_h3.steps", min_value=1))
        object.__setattr__(self, "seed", validate_int(self.seed, "comfyui_minimax_h3.seed"))
        port = validate_int(self.port, "comfyui_minimax_h3.port", min_value=1)
        if port > MAX_TCP_PORT:
            raise ValueError(f"comfyui_minimax_h3.port must be <= {MAX_TCP_PORT}, got {port}.")
        object.__setattr__(self, "port", port)
        object.__setattr__(self, "timeout", validate_int(self.timeout, "comfyui_minimax_h3.timeout", min_value=1))
        for key in ("comfy_dir", "comfy_python", "model_cache_dir"):
            object.__setattr__(
                self,
                key,
                _validate_opt_nonempty_str(getattr(self, key), f"comfyui_minimax_h3.{key}"),
            )

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> ComfyUIVideoOptions:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Expected mapping under `video_generation.backends.comfyui_minimax_h3:`{ctx}, "
                f"got {type(raw).__name__}"
            )
        _check_unknown_keys(raw, _field_names(cls), "video_generation.backends.comfyui_minimax_h3", source)
        return cls(**dict(raw))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "width": self.width,
            "height": self.height,
            "length": self.length,
            "steps": self.steps,
            "seed": self.seed,
            "port": self.port,
            "timeout": self.timeout,
        }
        for key in ("comfy_dir", "comfy_python", "model_cache_dir"):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out


@dataclass(frozen=True, slots=True)
class TelaVideoOptions:
    """Typed `video_generation.backends.tela_minimax_h3` options (fail-closed on unknown keys)."""

    preset: str = DEFAULT_TELA_I2V_PRESET_PATH
    mode: str | None = None
    width: int | None = None
    height: int | None = None
    frames: int | None = None
    steps: int | None = None
    seed: int = DEFAULT_VIDEO_SEED
    audio: str | None = None
    vram_budget: str | None = None
    ram_budget: str | None = None
    tela_bin: str | None = None
    tela_models_dir: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.preset, str) or not self.preset.strip():
            raise ValueError(f"tela_minimax_h3.preset must be a non-empty string, got {self.preset!r}")
        object.__setattr__(self, "preset", self.preset.strip())
        if self.mode is not None:
            if not isinstance(self.mode, str) or self.mode.strip().lower() not in VALID_VIDEO_MODES:
                raise ValueError(
                    f"tela_minimax_h3.mode must be one of {sorted(VALID_VIDEO_MODES)}, got {self.mode!r}"
                )
            object.__setattr__(self, "mode", self.mode.strip().lower())
        w = _validate_tela_dim(self.width, "tela_minimax_h3.width")
        h = _validate_tela_dim(self.height, "tela_minimax_h3.height")
        if (w is None) != (h is None):
            raise ValueError("tela_minimax_h3.width and height must be set together or both omitted.")
        object.__setattr__(self, "width", w)
        object.__setattr__(self, "height", h)
        if self.frames is not None:
            object.__setattr__(
                self, "frames", validate_int(self.frames, "tela_minimax_h3.frames", min_value=H3_TELA_FRAME_MIN)
            )
        if self.steps is not None:
            object.__setattr__(self, "steps", validate_int(self.steps, "tela_minimax_h3.steps", min_value=1))
        object.__setattr__(self, "seed", validate_int(self.seed, "tela_minimax_h3.seed", min_value=TELA_SEED_MIN))
        if self.audio is not None:
            if not isinstance(self.audio, str) or self.audio.strip().lower() not in VALID_TELA_AUDIO_MODES:
                raise ValueError(
                    f"tela_minimax_h3.audio must be one of {sorted(VALID_TELA_AUDIO_MODES)}, got {self.audio!r}"
                )
            object.__setattr__(self, "audio", self.audio.strip().lower())
        for key in ("vram_budget", "ram_budget", "tela_bin", "tela_models_dir"):
            object.__setattr__(
                self,
                key,
                _validate_opt_nonempty_str(getattr(self, key), f"tela_minimax_h3.{key}"),
            )

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> TelaVideoOptions:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Expected mapping under `video_generation.backends.tela_minimax_h3:`{ctx}, "
                f"got {type(raw).__name__}"
            )
        _check_unknown_keys(raw, _field_names(cls), "video_generation.backends.tela_minimax_h3", source)
        return cls(**dict(raw))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "preset": self.preset,
            "seed": self.seed,
        }
        for key in (
            "mode",
            "width",
            "height",
            "frames",
            "steps",
            "audio",
            "vram_budget",
            "ram_budget",
            "tela_bin",
            "tela_models_dir",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out


@dataclass(frozen=True, slots=True)
class VideoGenerationConfig:
    """Authoritative Video Production `video_generation:` config contract (bidirectionally locked to pipeline template).

    `actor_reference_dir` defaults to `""` in core code so zero example or showcase literals appear in core modules,
    while preserving any non-empty reference path present in `configs/pipeline.example.yaml` on round-trip.
    """

    backend: str = DEFAULT_VIDEO_BACKEND
    actor_reference_dir: str = ""
    generator: str = DEFAULT_VIDEO_GENERATOR
    candidate_generators: tuple[str, ...] = DEFAULT_VIDEO_CANDIDATE_GENERATORS
    resolution: str = DEFAULT_VIDEO_RESOLUTION
    fps: int = DEFAULT_VIDEO_FPS
    speed_factor: float = DEFAULT_VIDEO_SPEED_FACTOR
    comfyui_minimax_h3: ComfyUIVideoOptions = field(default_factory=ComfyUIVideoOptions)
    tela_minimax_h3: TelaVideoOptions = field(default_factory=TelaVideoOptions)
    plugin_backends: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError(f"`video_generation.backend` must be a non-empty string, got {self.backend!r}")
        if not isinstance(self.actor_reference_dir, str):
            raise ValueError(
                f"`video_generation.actor_reference_dir` must be a string, "
                f"got {type(self.actor_reference_dir).__name__}"
            )
        if not isinstance(self.generator, str) or not self.generator.strip():
            raise ValueError(f"`video_generation.generator` must be a non-empty string, got {self.generator!r}")
        object.__setattr__(
            self,
            "candidate_generators",
            _validate_str_tuple(self.candidate_generators, "video_generation.candidate_generators"),
        )
        if not isinstance(self.resolution, str) or not _RESOLUTION_RE.match(self.resolution.strip()):
            raise ValueError(
                f"`video_generation.resolution` must have form '<W>x<H>', got {self.resolution!r}"
            )
        object.__setattr__(self, "fps", validate_int(self.fps, "video_generation.fps", min_value=1))
        object.__setattr__(
            self,
            "speed_factor",
            validate_finite_float(self.speed_factor, "video_generation.speed_factor", positive=True),
        )
        if not isinstance(self.comfyui_minimax_h3, ComfyUIVideoOptions):
            raise ValueError(
                f"video_generation.comfyui_minimax_h3 must be ComfyUIVideoOptions, "
                f"got {type(self.comfyui_minimax_h3).__name__}"
            )
        if not isinstance(self.tela_minimax_h3, TelaVideoOptions):
            raise ValueError(
                f"video_generation.tela_minimax_h3 must be TelaVideoOptions, "
                f"got {type(self.tela_minimax_h3).__name__}"
            )
        if not isinstance(self.plugin_backends, Mapping):
            raise ValueError(
                f"video_generation.plugin_backends must be a mapping, got {type(self.plugin_backends).__name__}"
            )
        frozen_plugins: dict[str, Mapping[str, Any]] = {}
        for bk, bv in self.plugin_backends.items():
            if not isinstance(bk, str) or not bk.strip():
                raise ValueError(f"video_generation.backends key must be a non-empty string, got {bk!r}")
            norm_bk = bk.strip()
            if norm_bk in frozen_plugins:
                raise ValueError(f"Duplicate video_generation.backends key after trimming: {norm_bk!r}")
            if not isinstance(bv, Mapping):
                raise ValueError(
                    f"Expected YAML mapping under `video_generation.backends.{bk}:`, got {type(bv).__name__}"
                )
            frozen_plugins[norm_bk] = _freeze_json_value(dict(bv))
        object.__setattr__(self, "backend", self.backend.strip())
        object.__setattr__(self, "actor_reference_dir", self.actor_reference_dir.strip())
        object.__setattr__(self, "generator", self.generator.strip())
        object.__setattr__(self, "resolution", self.resolution.strip())
        object.__setattr__(self, "plugin_backends", MappingProxyType(frozen_plugins))

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> VideoGenerationConfig:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML mapping under `video_generation:`{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(
            raw,
            frozenset(
                {
                    "backend",
                    "actor_reference_dir",
                    "generator",
                    "candidate_generators",
                    "resolution",
                    "fps",
                    "speed_factor",
                    "backends",
                }
            ),
            "video_generation",
            source,
        )
        kwargs: dict[str, Any] = {}
        for key in (
            "backend",
            "actor_reference_dir",
            "generator",
            "candidate_generators",
            "resolution",
            "fps",
            "speed_factor",
        ):
            if key in raw:
                kwargs[key] = raw[key]

        if "backends" in raw:
            raw_backends = raw["backends"]
            if not isinstance(raw_backends, Mapping):
                raise ValueError(
                    f"Expected YAML mapping under `video_generation.backends:`{ctx}, "
                    f"got {type(raw_backends).__name__}"
                )
            backends_map: Mapping[str, Any] = raw_backends
        else:
            backends_map = {}

        if "comfyui_minimax_h3" in backends_map:
            if not isinstance(backends_map["comfyui_minimax_h3"], Mapping):
                raise ValueError(
                    f"Expected YAML mapping under `video_generation.backends.comfyui_minimax_h3:`{ctx}, "
                    f"got {type(backends_map['comfyui_minimax_h3']).__name__}"
                )
            kwargs["comfyui_minimax_h3"] = ComfyUIVideoOptions.from_dict(
                backends_map["comfyui_minimax_h3"], source=source
            )
        if "tela_minimax_h3" in backends_map:
            if not isinstance(backends_map["tela_minimax_h3"], Mapping):
                raise ValueError(
                    f"Expected YAML mapping under `video_generation.backends.tela_minimax_h3:`{ctx}, "
                    f"got {type(backends_map['tela_minimax_h3']).__name__}"
                )
            kwargs["tela_minimax_h3"] = TelaVideoOptions.from_dict(
                backends_map["tela_minimax_h3"], source=source
            )

        plugin_backends: dict[str, Mapping[str, Any]] = {}
        for bk, bv in backends_map.items():
            if bk in ("comfyui_minimax_h3", "tela_minimax_h3"):
                continue
            if not isinstance(bv, Mapping):
                raise ValueError(
                    f"Expected YAML mapping under `video_generation.backends.{bk}:`{ctx}, got {type(bv).__name__}"
                )
            plugin_backends[bk] = dict(bv)
        kwargs["plugin_backends"] = plugin_backends
        return cls(**kwargs)

    def options_for_backend(self, backend_name: str) -> dict[str, Any]:
        if backend_name == "comfyui_minimax_h3":
            return self.comfyui_minimax_h3.to_dict()
        if backend_name == "tela_minimax_h3":
            return self.tela_minimax_h3.to_dict()
        if backend_name in self.plugin_backends:
            return _unfreeze_json_value(self.plugin_backends[backend_name])
        return {}

    def to_yaml_dict(self) -> dict[str, Any]:
        backends: dict[str, Any] = {
            "comfyui_minimax_h3": self.comfyui_minimax_h3.to_dict(),
            "tela_minimax_h3": self.tela_minimax_h3.to_dict(),
        }
        for bk, bv in self.plugin_backends.items():
            backends[bk] = _unfreeze_json_value(bv)
        out: dict[str, Any] = {
            "backend": self.backend,
        }
        if self.actor_reference_dir:
            out["actor_reference_dir"] = self.actor_reference_dir
        out.update(
            {
                "generator": self.generator,
                "candidate_generators": list(self.candidate_generators),
                "resolution": self.resolution,
                "fps": self.fps,
                "speed_factor": self.speed_factor,
                "backends": backends,
            }
        )
        return out


# ---------------------------------------------------------------------------
# Super-Resolution, Pluggable RuntimeConfig & Mode B PipelineRecipe (SSOT)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SuperResolutionConfig:
    """Deterministic super-resolution contract (`super_resolution:` in `configs/pipeline.example.yaml`)."""

    mode: str = DEFAULT_SUPER_RESOLUTION_MODE
    model: str = DEFAULT_SUPER_RESOLUTION_MODEL
    target_resolution: str = DEFAULT_SUPER_RESOLUTION_TARGET_RESOLUTION
    crf: int = DEFAULT_SUPER_RESOLUTION_CRF

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode.strip().lower() not in VALID_SUPER_RESOLUTION_MODES:
            raise ValueError(
                f"super_resolution.mode must be one of {sorted(VALID_SUPER_RESOLUTION_MODES)}, got {self.mode!r}"
            )
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError(f"super_resolution.model must be a non-empty string, got {self.model!r}")
        if not isinstance(self.target_resolution, str) or not _RESOLUTION_RE.match(self.target_resolution.strip()):
            raise ValueError(
                f"super_resolution.target_resolution must have form '<W>x<H>', got {self.target_resolution!r}"
            )
        crf_val = validate_int(self.crf, "super_resolution.crf", min_value=0)
        if crf_val > MAX_H264_CRF:
            raise ValueError(f"super_resolution.crf must be <= {MAX_H264_CRF}, got {crf_val}.")
        object.__setattr__(self, "mode", self.mode.strip().lower())
        object.__setattr__(self, "model", self.model.strip())
        object.__setattr__(self, "target_resolution", self.target_resolution.strip())
        object.__setattr__(self, "crf", crf_val)

    def target_dimensions(self) -> tuple[int, int]:
        w_s, h_s = self.target_resolution.split("x", 1)
        return int(w_s), int(h_s)

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> SuperResolutionConfig:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML mapping under `super_resolution:`{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "super_resolution", source)
        return cls(**dict(raw))

    def to_yaml_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "model": self.model,
            "target_resolution": self.target_resolution,
            "crf": self.crf,
        }


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Lightweight Tier-2B pluggable per-stage runtime bindings (`runtime:` in `configs/pipeline.example.yaml`).

    Empty string fields fall back cleanly to default system/environment executables and caches.
    """

    tela_bin: str = ""
    tela_models_dir: str = ""
    gpu_python: str = ""
    blender_bin: str = ""
    model_cache_root: str = ""
    work_dir: str = ""

    def __post_init__(self) -> None:
        for fk in ("tela_bin", "tela_models_dir", "gpu_python", "blender_bin", "model_cache_root", "work_dir"):
            val = getattr(self, fk)
            if not isinstance(val, str):
                raise ValueError(f"runtime.{fk} must be a string, got {type(val).__name__}")
            object.__setattr__(self, fk, val.strip())

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> RuntimeConfig:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML mapping under `runtime:`{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "runtime", source)
        return cls(**dict(raw))

    def to_yaml_dict(self) -> dict[str, Any]:
        return {
            "tela_bin": self.tela_bin,
            "tela_models_dir": self.tela_models_dir,
            "gpu_python": self.gpu_python,
            "blender_bin": self.blender_bin,
            "model_cache_root": self.model_cache_root,
            "work_dir": self.work_dir,
        }


def _validate_opt_str_or_seq(raw: Any, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        cleaned = raw.strip()
        return (cleaned,) if cleaned else ()
    return _validate_str_tuple(raw, field_name)


@dataclass(frozen=True, slots=True)
class PipelineVideoStageConfig:
    """Stage 1 (`video_gen`) configuration inside a declarative `PipelineRecipe`."""

    backend: str = DEFAULT_VIDEO_BACKEND
    mode: str = ""
    preset: str = ""
    start_image: str = ""
    end_image: str = ""
    refs: tuple[str, ...] = ()
    pins: str = ""
    segments: tuple[Mapping[str, Any], ...] = ()
    prompt: str = ""
    prompt_file: str = ""
    prompt_spec: PromptSpec | str | None = None
    prompt_format: str = ""
    width: int | None = None
    height: int | None = None
    frames: int | None = None
    steps: int | None = None
    seed: int | None = None
    audio: str | None = None
    spectral: str | None = None
    keyframe_until: float | None = None
    drop_seam_frames: int | None = None
    vram_budget: str | None = None
    ram_budget: str | None = None
    plugin: tuple[str, ...] = ()
    extra_options: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError(f"video_gen.backend must be a non-empty string, got {self.backend!r}")
        object.__setattr__(self, "backend", self.backend.strip())
        if not isinstance(self.mode, str):
            raise ValueError(f"video_gen.mode must be a string, got {type(self.mode).__name__}")
        norm_mode = self.mode.strip().lower()
        if norm_mode and norm_mode not in VALID_VIDEO_MODES:
            raise ValueError(f"video_gen.mode must be one of {sorted(VALID_VIDEO_MODES)}, got {self.mode!r}")
        object.__setattr__(self, "mode", norm_mode)
        for sk in ("preset", "start_image", "end_image", "pins", "prompt", "prompt_file"):
            val = getattr(self, sk)
            if not isinstance(val, str):
                raise ValueError(f"video_gen.{sk} must be a string, got {type(val).__name__}")
            object.__setattr__(self, sk, val.strip())
        if not isinstance(self.prompt_format, str):
            raise ValueError(
                f"video_gen.prompt_format must be a string, got {type(self.prompt_format).__name__}"
            )
        object.__setattr__(self, "prompt_format", self.prompt_format.strip().lower())
        if self.prompt_spec is None:
            norm_pspec: PromptSpec | str | None = None
        elif isinstance(self.prompt_spec, PromptSpec):
            norm_pspec = self.prompt_spec
        elif isinstance(self.prompt_spec, Mapping):
            norm_pspec = PromptSpec.from_dict(self.prompt_spec)
        elif isinstance(self.prompt_spec, str):
            cleaned_ps = self.prompt_spec.strip()
            norm_pspec = cleaned_ps if cleaned_ps else None
        else:
            raise ValueError(
                "video_gen.prompt_spec must be a PromptSpec mapping, file path string, or null, "
                f"got {type(self.prompt_spec).__name__}."
            )
        object.__setattr__(self, "prompt_spec", norm_pspec)

        prompt_sources = [
            name
            for name, active in (
                ("prompt", bool(self.prompt)),
                ("prompt_file", bool(self.prompt_file)),
                ("prompt_spec", self.prompt_spec is not None),
            )
            if active
        ]
        if len(prompt_sources) > 1:
            raise ValueError(
                f"video_gen prompt sources are mutually exclusive; specify at most one of {prompt_sources}."
            )
        if self.prompt_format and self.prompt_spec is None:
            raise ValueError(
                "video_gen.prompt_format requires `video_gen.prompt_spec` "
                "(raw `prompt`/`prompt_file` text is passed verbatim without reformatting)."
            )
        if self.prompt_spec is not None and self.segments:
            raise ValueError(
                "video_gen.prompt_spec cannot be combined with multi-segment `video_gen.segments`; "
                "use per-segment raw `prompt` strings or invoke single-pass generation."
            )
        object.__setattr__(self, "refs", _validate_str_tuple(self.refs, "video_gen.refs"))
        object.__setattr__(self, "plugin", _validate_opt_str_or_seq(self.plugin, "video_gen.plugin"))
        if isinstance(self.segments, (str, bytes)) or not isinstance(self.segments, Sequence):
            raise ValueError(f"video_gen.segments must be a list of mappings, got {type(self.segments).__name__}")
        frozen_segs: list[Mapping[str, Any]] = []
        for idx, seg in enumerate(self.segments):
            if not isinstance(seg, Mapping):
                raise ValueError(f"video_gen.segments[{idx}] must be a mapping, got {type(seg).__name__}")
            frozen_segs.append(_freeze_json_value(dict(seg)))
        object.__setattr__(self, "segments", tuple(frozen_segs))
        if self.width is not None:
            object.__setattr__(self, "width", validate_int(self.width, "video_gen.width", min_value=1))
        if self.height is not None:
            object.__setattr__(self, "height", validate_int(self.height, "video_gen.height", min_value=1))
        if self.frames is not None:
            object.__setattr__(self, "frames", validate_int(self.frames, "video_gen.frames", min_value=1))
        if self.steps is not None:
            object.__setattr__(self, "steps", validate_int(self.steps, "video_gen.steps", min_value=1))
        if self.seed is not None:
            object.__setattr__(self, "seed", validate_int(self.seed, "video_gen.seed"))
        if self.audio is not None:
            if not isinstance(self.audio, str) or self.audio.strip().lower() not in VALID_TELA_AUDIO_MODES:
                raise ValueError(
                    f"video_gen.audio must be one of {sorted(VALID_TELA_AUDIO_MODES)}, got {self.audio!r}"
                )
            object.__setattr__(self, "audio", self.audio.strip().lower())
        if self.spectral is not None:
            if not isinstance(self.spectral, str) or self.spectral.strip().lower() not in VALID_TELA_SPECTRAL_MODES:
                raise ValueError(
                    f"video_gen.spectral must be one of {sorted(VALID_TELA_SPECTRAL_MODES)}, got {self.spectral!r}"
                )
            object.__setattr__(self, "spectral", self.spectral.strip().lower())
        if self.keyframe_until is not None:
            object.__setattr__(
                self, "keyframe_until", validate_unit_interval(self.keyframe_until, "video_gen.keyframe_until")
            )
        if self.drop_seam_frames is not None:
            object.__setattr__(
                self, "drop_seam_frames", validate_int(self.drop_seam_frames, "video_gen.drop_seam_frames", min_value=0)
            )
        for ok in ("vram_budget", "ram_budget"):
            object.__setattr__(self, ok, _validate_opt_nonempty_str(getattr(self, ok), f"video_gen.{ok}"))
        if not isinstance(self.extra_options, Mapping):
            raise ValueError(f"video_gen.extra_options must be a mapping, got {type(self.extra_options).__name__}")
        object.__setattr__(self, "extra_options", _freeze_json_value(dict(self.extra_options)))

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> PipelineVideoStageConfig:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping under `video_gen:`{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "video_gen", source)
        kwargs: dict[str, Any] = dict(raw)
        if "refs" in kwargs:
            kwargs["refs"] = _validate_str_tuple(kwargs["refs"], f"video_gen.refs{ctx}")
        if "plugin" in kwargs:
            kwargs["plugin"] = _validate_opt_str_or_seq(kwargs["plugin"], f"video_gen.plugin{ctx}")
        if "prompt_spec" in kwargs and isinstance(kwargs["prompt_spec"], Mapping):
            kwargs["prompt_spec"] = PromptSpec.from_dict(kwargs["prompt_spec"], source=source)
        return cls(**kwargs)


@dataclass(frozen=True, slots=True)
class PipelineExtractStageConfig:
    """Stage 3 (`extract`) configuration inside a declarative `PipelineRecipe`."""

    backend: str = DEFAULT_EXTRACTION_BACKEND
    camera_mode: str = DEFAULT_CAMERA_MODE
    commercial_only: bool = False
    postprocess: bool | None = None
    plugin: tuple[str, ...] = ()
    backends: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: MappingProxyType({}))
    wilor_hands: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError(f"extract.backend must be a non-empty string, got {self.backend!r}")
        if not isinstance(self.camera_mode, str) or self.camera_mode.strip() not in VALID_CAMERA_MODES:
            raise ValueError(
                f"extract.camera_mode must be one of {sorted(VALID_CAMERA_MODES)}, got {self.camera_mode!r}"
            )
        _validate_strict_bool(self.commercial_only, "extract.commercial_only")
        if self.postprocess is not None:
            _validate_strict_bool(self.postprocess, "extract.postprocess")
        object.__setattr__(self, "backend", self.backend.strip())
        object.__setattr__(self, "camera_mode", self.camera_mode.strip())
        object.__setattr__(self, "plugin", _validate_opt_str_or_seq(self.plugin, "extract.plugin"))
        if not isinstance(self.backends, Mapping):
            raise ValueError(f"extract.backends must be a mapping, got {type(self.backends).__name__}")
        # Validate nested extraction config via ExtractionConfig SSOT
        ext_check = ExtractionConfig.from_dict(
            {"backend": self.backend, "camera_mode": self.camera_mode, "backends": dict(self.backends)}
        )
        frozen_b = {bk: _freeze_json_value(dict(bv)) for bk, bv in self.backends.items()}
        object.__setattr__(self, "backends", MappingProxyType(frozen_b))
        if self.wilor_hands is not None:
            if not isinstance(self.wilor_hands, Mapping):
                raise ValueError(f"extract.wilor_hands must be a mapping, got {type(self.wilor_hands).__name__}")
            WiLoRHandsConfig.from_dict(self.wilor_hands)
            object.__setattr__(self, "wilor_hands", _freeze_json_value(dict(self.wilor_hands)))
        _ = ext_check

    def to_extraction_config_dict(self) -> dict[str, Any]:
        """Return a minimal pipeline config dict containing ONLY recognized extraction/wilor_hands sections."""
        ext_sec: dict[str, Any] = {
            "backend": self.backend,
            "camera_mode": self.camera_mode,
        }
        if self.backends:
            ext_sec["backends"] = {bk: _unfreeze_json_value(bv) for bk, bv in self.backends.items()}
        payload: dict[str, Any] = {"extraction": ext_sec}
        if self.wilor_hands is not None:
            payload["wilor_hands"] = _unfreeze_json_value(self.wilor_hands)
        return payload

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> PipelineExtractStageConfig:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping under `extract:`{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "extract", source)
        kwargs: dict[str, Any] = dict(raw)
        if "plugin" in kwargs:
            kwargs["plugin"] = _validate_opt_str_or_seq(kwargs["plugin"], f"extract.plugin{ctx}")
        return cls(**kwargs)


@dataclass(frozen=True, slots=True)
class PipelineRetargetStageConfig:
    """Stage 4 (`retarget`) configuration inside a declarative `PipelineRecipe`."""

    rig_profile: str = ""
    action_config: str = ""
    blend_in: str = AUTO_TEST_RIG_SENTINEL
    action_filter: str = ""
    policy: tuple[str, ...] = ()
    contract_pack: tuple[str, ...] = ()
    plugin: tuple[str, ...] = ()
    anims_out: str = ""
    export_glb_dir: str = ""
    blend_out: str = ""
    eval_dir: str = ""
    render_qa: bool = False
    source_video: str = ""
    strict_quality_gate: bool = False

    def __post_init__(self) -> None:
        for sk in (
            "rig_profile",
            "action_config",
            "blend_in",
            "action_filter",
            "anims_out",
            "export_glb_dir",
            "blend_out",
            "eval_dir",
            "source_video",
        ):
            val = getattr(self, sk)
            if not isinstance(val, str):
                raise ValueError(f"retarget.{sk} must be a string, got {type(val).__name__}")
            object.__setattr__(self, sk, val.strip())
        if self.anims_out and self.export_glb_dir:
            raise ValueError("retarget.anims_out and retarget.export_glb_dir are mutually exclusive.")
        object.__setattr__(self, "policy", _validate_opt_str_or_seq(self.policy, "retarget.policy"))
        object.__setattr__(
            self, "contract_pack", _validate_opt_str_or_seq(self.contract_pack, "retarget.contract_pack")
        )
        object.__setattr__(self, "plugin", _validate_opt_str_or_seq(self.plugin, "retarget.plugin"))
        _validate_strict_bool(self.render_qa, "retarget.render_qa")
        _validate_strict_bool(self.strict_quality_gate, "retarget.strict_quality_gate")

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> PipelineRetargetStageConfig:
        ctx = f" in {source}" if source else ""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping under `retarget:`{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "retarget", source)
        kwargs: dict[str, Any] = dict(raw)
        for seq_k in ("policy", "contract_pack", "plugin"):
            if seq_k in kwargs:
                kwargs[seq_k] = _validate_opt_str_or_seq(kwargs[seq_k], f"retarget.{seq_k}{ctx}")
        return cls(**kwargs)


@dataclass(frozen=True, slots=True)
class PipelineRecipe:
    """Declarative 4-stage Mode B CLI composition recipe (`video_gen` -> `span_sr` -> `extract` -> `retarget`)."""

    name: str
    tag: str = "clip"
    description: str = ""
    out_dir: str = DEFAULT_PIPELINE_OUT_DIR
    input_video: str = ""
    input_npz: str = ""
    video_gen: PipelineVideoStageConfig = field(default_factory=PipelineVideoStageConfig)
    super_resolution: SuperResolutionConfig = field(default_factory=SuperResolutionConfig)
    extract: PipelineExtractStageConfig = field(default_factory=PipelineExtractStageConfig)
    retarget: PipelineRetargetStageConfig = field(default_factory=PipelineRetargetStageConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"PipelineRecipe.name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.tag, str) or not self.tag.strip():
            raise ValueError(f"PipelineRecipe.tag must be a non-empty string, got {self.tag!r}")
        if not isinstance(self.out_dir, str) or not self.out_dir.strip():
            raise ValueError(f"PipelineRecipe.out_dir must be a non-empty string, got {self.out_dir!r}")
        for sk in ("description", "input_video", "input_npz"):
            val = getattr(self, sk)
            if not isinstance(val, str):
                raise ValueError(f"PipelineRecipe.{sk} must be a string, got {type(val).__name__}")
            object.__setattr__(self, sk, val.strip())
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "tag", validate_single_segment_filename(self.tag, "PipelineRecipe.tag"))
        object.__setattr__(self, "out_dir", self.out_dir.strip())
        if not isinstance(self.video_gen, PipelineVideoStageConfig):
            raise ValueError(f"PipelineRecipe.video_gen must be PipelineVideoStageConfig, got {type(self.video_gen).__name__}")
        if not isinstance(self.super_resolution, SuperResolutionConfig):
            raise ValueError(
                f"PipelineRecipe.super_resolution must be SuperResolutionConfig, got {type(self.super_resolution).__name__}"
            )
        if not isinstance(self.extract, PipelineExtractStageConfig):
            raise ValueError(
                f"PipelineRecipe.extract must be PipelineExtractStageConfig, got {type(self.extract).__name__}"
            )
        if not isinstance(self.retarget, PipelineRetargetStageConfig):
            raise ValueError(
                f"PipelineRecipe.retarget must be PipelineRetargetStageConfig, got {type(self.retarget).__name__}"
            )
        if not isinstance(self.runtime, RuntimeConfig):
            raise ValueError(f"PipelineRecipe.runtime must be RuntimeConfig, got {type(self.runtime).__name__}")

    @classmethod
    def from_dict(cls, raw: Any, *, source: str = "") -> PipelineRecipe:
        ctx = f" in {source}" if source else ""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML/JSON object for PipelineRecipe{ctx}, got {type(raw).__name__}")
        _check_unknown_keys(raw, _field_names(cls), "PipelineRecipe", source)
        if "name" not in raw:
            raise ValueError(f"PipelineRecipe{ctx} missing required key 'name'.")
        kwargs: dict[str, Any] = {}
        for sk in ("name", "tag", "description", "out_dir", "input_video", "input_npz"):
            if sk in raw:
                kwargs[sk] = raw[sk]
        if "video_gen" in raw:
            kwargs["video_gen"] = PipelineVideoStageConfig.from_dict(raw["video_gen"], source=source)
        if "super_resolution" in raw:
            kwargs["super_resolution"] = SuperResolutionConfig.from_dict(raw["super_resolution"], source=source)
        if "extract" in raw:
            kwargs["extract"] = PipelineExtractStageConfig.from_dict(raw["extract"], source=source)
        if "retarget" in raw:
            kwargs["retarget"] = PipelineRetargetStageConfig.from_dict(raw["retarget"], source=source)
        if "runtime" in raw:
            kwargs["runtime"] = RuntimeConfig.from_dict(raw["runtime"], source=source)
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path) -> PipelineRecipe:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"PipelineRecipe JSON not found: {p}")
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")), source=str(p))


def unfreeze_json_value(val: Any) -> Any:
    """Recursively convert frozen `MappingProxyType`/tuple values back to plain JSON-serializable dicts/lists."""
    return _unfreeze_json_value(val)
