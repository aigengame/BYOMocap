#!/usr/bin/env python3
"""GPU Runner (Colab or Local CUDA): FlowHMR (`--checkpoint base|rl_smooth|both` + `--static_camera`) + SMPL-H FK.

Part of the BYOMocap pipeline:
  Proxy Actor v2 -> Video Gen (720p+@24fps, 0.5x slow) -> 1080p SPAN SR
  -> FlowHMR (`--checkpoint base|rl_smooth|both` + `--static_camera`) -> WiLoR-mini
  -> Body-Hand Fusion -> Coupled Weapon-Hand IK

Model resolution order:
  1. Direct `--smplh-npz` path (for SMPL-H) or local/Drive model cache (`--drive-root`)
  2. `rclone` remote (`--remote`, if `--rclone-conf` exists)
  3. HuggingFace / GitHub fallback (uses `HF_TOKEN` or `--hf-token-file`)
"""
from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import importlib
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath

_SCRIPTS_LOCAL_DIR = Path(__file__).resolve().parents[1] / "local"
if str(_SCRIPTS_LOCAL_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_LOCAL_DIR))

import contract_schemas as cs  # noqa: E402

SMPLH_JOINT_COUNT = 52
SMPLH_FULL_POSE_DIM = 156  # 52 joints x 3 axis-angle
SMPLH_BODY_JOINT_COUNT = 22
SMPLH_BODY_POSE_DIM = 66  # 22 body joints x 3 axis-angle
SMPLH_LEFT_HAND_END_IDX = 37  # 22 + 15 left-hand joints
SMPLH_LEFT_ANKLE_IDX = 7
SMPLH_RIGHT_ANKLE_IDX = 8
RODRIGUES_EPS = 1e-8
DEFAULT_MOCAP_FPS = 30.0
M_TO_MM = 1000.0
M_TO_CM = 100.0
FLOOR_DRIFT_EDGE_FRAMES = 8
BYTES_PER_MB = 1e6
HIGH_VRAM_THRESHOLD_MIB = 20000
SAM_CHUNK_HIGH_VRAM = "32"
SAM_CHUNK_LOW_VRAM = "16"
FLOWHMR_SOURCE_HASH_PREFIX_LEN = 12
SHA256_READ_CHUNK_BYTES = 1024 * 1024

# Option B (FlowHMR + WiLoR-mini) PyTorch / torchvision bounds and aligned overrides.
# Upstream `facebookresearch/sam-3d-body` (`mhr_head.py`) deserializes `mhr_model.pt`
# via `torch.jit.load`, which PyTorch 2.16+ removed. Commercial-friendly Option A
# (`gem_soma`) stays independently unconstrained by this ceiling.
FLOWHMR_TORCH_SPEC = "torch>=2.5,<2.16"
FLOWHMR_TORCHVISION_SPEC = "torchvision>=0.20,<0.30"
FLOWHMR_ULTRALYTICS_SPEC = "ultralytics==8.4.216"
FLOWHMR_OPENCV_HEADLESS_SPEC = "opencv-python-headless>=4.10.0"

DINOV3_REPO_ID = "facebookresearch/dinov3"
DINOV3_HUB_DIRNAME = "facebookresearch_dinov3_main"
DINOV3_ARCHIVE_REL_PATH = "01_models/flowhmr/torch_hub/facebookresearch_dinov3_main.zip"
DINOV3_LOCAL_DIR_ENV = "BYOMOCAP_DINOV3_LOCAL_DIR"
ZIP_SYMLINK_MODE = 0o120000
ZIP_FILETYPE_MASK = 0o170000
ZIP_UNIX_MODE_SHIFT = 16


def format_flowhmr_torch_install_cmd(python_exe: str | Path | None = None) -> str:
    """Format the documented Option B PyTorch/torchvision install command for the active interpreter."""
    target = shlex.quote(str(python_exe if python_exe is not None else sys.executable))
    return (
        f"uv pip install --python {target} --reinstall-package torch --reinstall-package torchvision "
        f'--torch-backend=auto "{FLOWHMR_TORCH_SPEC}" "{FLOWHMR_TORCHVISION_SPEC}"'
    )


def verify_flowhmr_torch_runtime(
    torch_mod: object | None = None,
    torchvision_mod: object | None = None,
    *,
    python_exe: str | Path | None = None,
) -> dict[str, object]:
    """Fail closed before downloads or inference if PyTorch/torchvision/CUDA cannot run FlowHMR + SAM 3D Body."""
    install_cmd = format_flowhmr_torch_install_cmd(python_exe)

    if torch_mod is None:
        try:
            torch_mod = importlib.import_module("torch")
        except Exception as exc:
            raise RuntimeError(
                "FlowHMR / SAM 3D Body requires PyTorch with `torch.jit.load` and CUDA support, "
                f"but importing `torch` failed ({type(exc).__name__}: {exc}). "
                f"Install the supported Option B GPU runtime into this interpreter with:\n  {install_cmd}\n"
                "(Commercial-friendly `--backend gem_soma` does not require `torch.jit.load` and remains independent.)"
            ) from exc

    torch_version = str(getattr(torch_mod, "__version__", "unknown"))
    jit_mod = getattr(torch_mod, "jit", None)
    jit_load = getattr(jit_mod, "load", None)
    if not callable(jit_load):
        raise RuntimeError(
            f"Incompatible PyTorch build for FlowHMR / SAM 3D Body (`torch=={torch_version}`): "
            "`torch.jit.load` is unavailable, which upstream SAM 3D Body (`mhr_head.py`) requires "
            "to deserialize `assets/mhr_model.pt`.\n"
            "Install a supported Option B PyTorch/torchvision pair into this interpreter:\n"
            f"  {install_cmd}\n"
            "(Commercial-friendly `--backend gem_soma` does not require `torch.jit.load` and remains independent.)"
        )

    if torchvision_mod is None:
        try:
            torchvision_mod = importlib.import_module("torchvision")
        except Exception as exc:
            raise RuntimeError(
                f"FlowHMR / SAM 3D Body failed to import `torchvision` alongside `torch=={torch_version}` "
                f"({type(exc).__name__}: {exc}). Install a matched Option B PyTorch/torchvision pair "
                f"into this interpreter:\n  {install_cmd}"
            ) from exc

    torchvision_version = str(getattr(torchvision_mod, "__version__", "unknown"))
    cuda_version = getattr(getattr(torch_mod, "version", None), "cuda", None)
    cuda_mod = getattr(torch_mod, "cuda", None)
    is_avail_fn = getattr(cuda_mod, "is_available", None)
    cuda_available = bool(is_avail_fn()) if callable(is_avail_fn) else False
    if not cuda_available:
        if cuda_version is None:
            raise RuntimeError(
                f"CUDA is unavailable in the active PyTorch runtime for FlowHMR / SAM 3D Body "
                f"(`torch=={torch_version}`, `torch.version.cuda=None`, `torch.cuda.is_available()==False`): "
                "this is a CPU-only PyTorch wheel.\n"
                "Install CUDA-enabled Option B PyTorch/torchvision wheels into this interpreter:\n"
                f"  {install_cmd}\n"
                "(Commercial-friendly `--backend gem_soma` remains independent.)"
            )
        raise RuntimeError(
            f"CUDA is unavailable in the active PyTorch runtime for FlowHMR / SAM 3D Body "
            f"(`torch=={torch_version}`, `torch.version.cuda={cuda_version}`, `torch.cuda.is_available()==False`): "
            "this wheel already includes CUDA support, so first check GPU driver and device visibility "
            "(`nvidia-smi`, `CUDA_VISIBLE_DEVICES`, and CUDA driver compatibility). "
            "If you need to replace mismatched wheels in this interpreter, run:\n"
            f"  {install_cmd}\n"
            "(Commercial-friendly `--backend gem_soma` remains independent.)"
        )

    return {
        "torch_version": torch_version,
        "torchvision_version": torchvision_version,
        "cuda_version": cuda_version,
        "cuda_available": cuda_available,
        "has_torch_jit_load": True,
    }


def verify_flowhmr_torch_runtime_in_subprocess(
    python_exe: str | Path | None = None,
    *,
    env: dict[str, str] | None = None,
) -> dict[str, object]:
    """Validate the FlowHMR PyTorch/torchvision/CUDA runtime in a fresh interpreter process."""
    target_py = str(python_exe if python_exe is not None else sys.executable)
    script_path = Path(__file__).resolve()
    probe = (
        "import importlib.util, json; "
        f"spec = importlib.util.spec_from_file_location('_byomocap_rt_probe', {str(script_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "print(json.dumps(mod.verify_flowhmr_torch_runtime()))"
    )
    proc = subprocess.run(
        [target_py, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(
            f"Fresh-interpreter FlowHMR runtime check failed for {target_py}:\n{detail}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def ensure_flowhmr_fallback_deps(
    work_dir: Path,
    *,
    python_exe: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> bool:
    """Install missing Option B Python packages under torch/vision constraints and verify in a fresh process.

    Returns True when a fallback install executed, False when dependencies were already satisfied.
    """
    marker = work_dir / ".flowhmr_deps_ok"
    if marker.exists():
        return False

    target_py = str(python_exe if python_exe is not None else sys.executable)
    required_mods = (
        "accelerate", "torchdiffeq", "transforms3d", "einops", "cv2", "matplotlib",
        "yaml", "omegaconf", "tqdm", "joblib", "imageio", "imageio_ffmpeg", "safetensors",
        "ultralytics", "supervision", "loguru", "psutil", "tabulate", "pycocotools",
        "thop", "roma", "yacs", "timm", "braceexpand", "PIL", "termcolor",
        "pytorch_lightning", "huggingface_hub",
    )
    missing = [m for m in required_mods if importlib.util.find_spec(m) is None]
    installed_any = False
    if missing:
        # Fallback list kept aligned with `[project.optional-dependencies].gpu` in pyproject.toml.
        pkgs = [
            "accelerate", "torchdiffeq==0.2.5", "transforms3d==0.4.2",
            "einops", FLOWHMR_OPENCV_HEADLESS_SPEC, "matplotlib", "PyYAML", "omegaconf",
            "tqdm", "joblib", "imageio", "imageio-ffmpeg", "safetensors",
            FLOWHMR_ULTRALYTICS_SPEC, "supervision>=0.25,<0.31",
            "loguru", "psutil", "tabulate", "pycocotools", "thop",
            "roma", "yacs", "timm", "braceexpand", "pillow", "termcolor",
            "pytorch-lightning>=2.0", "huggingface_hub>=1.31.0,<3.0",
        ]
        with tempfile.TemporaryDirectory(prefix="byomocap_flowhmr_constraints_") as cdir:
            constraints_file = Path(cdir) / "torch_constraints.txt"
            constraints_file.write_text(
                f"{FLOWHMR_TORCH_SPEC}\n{FLOWHMR_TORCHVISION_SPEC}\n",
                encoding="utf-8",
            )
            uv_bin = shutil.which("uv")
            if uv_bin:
                run(
                    [uv_bin, "pip", "install", "--python", target_py, "-q", "-c", str(constraints_file), *pkgs],
                    env=env,
                )
            else:
                run(
                    [target_py, "-m", "pip", "install", "-q", "-c", str(constraints_file), *pkgs],
                    env=env,
                )
        installed_any = True
        # Re-verify in a fresh interpreter process so installer-mutated on-disk packages are never
        # masked by stale in-process `sys.modules` entries before recording the success marker.
        verify_flowhmr_torch_runtime_in_subprocess(target_py, env=env)

    marker.write_text("ok", encoding="utf-8")
    return installed_any


def default_work_dir() -> Path:
    if os.access("/content", os.W_OK):
        return Path("/content")
    return Path("./work_flowhmr")


def run(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None, check: bool = True) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0 and check:
        raise subprocess.CalledProcessError(rc, cmd)


def export_smplh_fk(raw_npz: Path, smplh_npz: Path, out_fk_npz: Path) -> dict:
    import numpy as np

    d = dict(np.load(raw_npz, allow_pickle=True))
    poses = np.asarray(d["poses"], dtype=np.float32)
    if poses.ndim == 2 and poses.shape[1] == SMPLH_FULL_POSE_DIM:
        poses = poses.reshape(-1, SMPLH_JOINT_COUNT, 3)
    elif poses.ndim == 2 and poses.shape[1] == SMPLH_BODY_POSE_DIM:
        pad = np.zeros((poses.shape[0], SMPLH_JOINT_COUNT, 3), dtype=np.float32)
        pad[:, :SMPLH_BODY_JOINT_COUNT, :] = poses.reshape(-1, SMPLH_BODY_JOINT_COUNT, 3)
        poses = pad
    trans = np.asarray(d["trans"], dtype=np.float32)
    betas = np.asarray(d["betas"], dtype=np.float32)
    if betas.ndim == 1:
        betas = betas[None, :]
    T = len(poses)

    bm = np.load(smplh_npz, allow_pickle=True)
    v_template = np.asarray(bm["v_template"], dtype=np.float32)
    shapedirs = np.asarray(bm["shapedirs"], dtype=np.float32)
    J_reg = np.asarray(bm["J_regressor"], dtype=np.float32)
    parents = np.asarray(bm["kintree_table"][0], dtype=np.int64)
    parents[0] = -1

    n_b = min(betas.shape[-1], shapedirs.shape[-1])
    v_shaped = v_template + np.einsum("vcb,b->vc", shapedirs[:, :, :n_b], betas[0, :n_b])
    J_rest = J_reg @ v_shaped

    def rodrigues(aa: np.ndarray) -> np.ndarray:
        ang = np.linalg.norm(aa, axis=-1, keepdims=True)
        axis = np.divide(aa, np.maximum(ang, RODRIGUES_EPS))
        x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
        c = np.cos(ang[..., 0])
        s = np.sin(ang[..., 0])
        C = 1.0 - c
        R = np.empty(aa.shape[:-1] + (3, 3), dtype=np.float32)
        R[..., 0, 0] = c + x * x * C
        R[..., 0, 1] = x * y * C - z * s
        R[..., 0, 2] = x * z * C + y * s
        R[..., 1, 0] = y * x * C + z * s
        R[..., 1, 1] = c + y * y * C
        R[..., 1, 2] = y * z * C - x * s
        R[..., 2, 0] = z * x * C - y * s
        R[..., 2, 1] = z * y * C + x * s
        R[..., 2, 2] = c + z * z * C
        return R

    R_local = rodrigues(poses)
    n_j = min(R_local.shape[1], J_rest.shape[0])
    R_glob = np.zeros((T, n_j, 3, 3), dtype=np.float32)
    J_glob = np.zeros((T, n_j, 3), dtype=np.float32)
    R_glob[:, 0] = R_local[:, 0]
    J_glob[:, 0] = J_rest[0][None, :] + trans
    for j in range(1, n_j):
        p = int(parents[j])
        rel = J_rest[j] - J_rest[p]
        R_glob[:, j] = np.matmul(R_glob[:, p], R_local[:, j])
        J_glob[:, j] = J_glob[:, p] + np.einsum("tij,j->ti", R_glob[:, p], rel)

    fps_val = float(np.asarray(d.get("mocap_framerate", DEFAULT_MOCAP_FPS)).ravel()[0])
    np.savez_compressed(
        out_fk_npz,
        poses=poses,
        trans=trans,
        betas=betas,
        joints_3d=J_glob,
        global_orient=poses[:, 0, :],
        body_pose=poses[:, 1:SMPLH_BODY_JOINT_COUNT, :],
        hand_pose_l=poses[:, SMPLH_BODY_JOINT_COUNT:SMPLH_LEFT_HAND_END_IDX, :],
        hand_pose_r=poses[:, SMPLH_LEFT_HAND_END_IDX:SMPLH_JOINT_COUNT, :],
        mocap_framerate=np.asarray(fps_val, dtype=np.float32),
        fps=np.array([fps_val], dtype=np.float32),
    )
    ank_y = np.minimum(J_glob[:, SMPLH_LEFT_ANKLE_IDX, 1], J_glob[:, SMPLH_RIGHT_ANKLE_IDX, 1])
    pel_xz = J_glob[:, 0, [0, 2]]
    lunge_m = float(np.linalg.norm(pel_xz - pel_xz[0], axis=-1).max())
    acc_body = np.diff(J_glob[:, :SMPLH_BODY_JOINT_COUNT, :], n=2, axis=0)
    body_jitter_mm = float(np.sqrt(np.mean(np.sum(acc_body ** 2, axis=-1))) * M_TO_MM)
    meta = {
        "T": int(T),
        "fps": fps_val,
        "floor_drift_cm": round(
            abs(float(np.median(ank_y[-FLOOR_DRIFT_EDGE_FRAMES:]) - np.median(ank_y[:FLOOR_DRIFT_EDGE_FRAMES])))
            * M_TO_CM,
            2,
        ),
        "floor_span_cm": round(float(ank_y.max() - ank_y.min()) * M_TO_CM, 2),
        "pelvis_lunge_span_m": round(lunge_m, 4),
        "body_jitter_mm": round(body_jitter_mm, 2),
    }
    print(f"[FK-OK] {out_fk_npz.name}: {json.dumps(meta)}", flush=True)
    return meta


# Upstream HuggingFace (`fafsaf1/flowhmr-0.46B`) checkpoint directory/filename mapping.
# Isolates upstream's "flowhmr_latest" filename quirk at the model-loader boundary.
FLOWHMR_CHECKPOINT_UPSTREAM_IDS: dict[str, str] = {
    "base": "flowhmr_base",
    "rl_smooth": "flowhmr_latest",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(SHA256_READ_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_torch_hub_dir(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the active Torch Hub directory following `torch.hub._get_torch_home()` precedence."""
    source_env = os.environ if env is None else env
    torch_home = (source_env.get("TORCH_HOME") or "").strip()
    if torch_home:
        return Path(torch_home).expanduser() / "hub"
    xdg_cache = (source_env.get("XDG_CACHE_HOME") or "").strip()
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "torch" / "hub"
    return Path.home() / ".cache" / "torch" / "hub"


def _required_dinov3_modules_from_hubconf(hubconf_source: str, source_label: str) -> tuple[tuple[str, ...], ...]:
    """Return top-level `dinov3.*` module paths imported by `hubconf.py`."""
    try:
        tree = ast.parse(hubconf_source, filename=source_label)
    except SyntaxError as exc:
        raise ValueError(f"Unparseable hubconf.py ({source_label}): {exc}") from exc
    modules: list[tuple[str, ...]] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = tuple(node.module.split("."))
            if parts[0] == "dinov3":
                modules.append(parts)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = tuple(alias.name.split("."))
                if parts[0] == "dinov3":
                    modules.append(parts)
    if not modules:
        raise ValueError(
            f"Empty or incomplete hubconf.py ({source_label}): expected at least one top-level dinov3.* import"
        )
    return tuple(dict.fromkeys(modules))


def verify_dinov3_source_tree(repo_dir: Path) -> Path:
    """Verify an extracted DINOv3 Torch Hub repository tree is structurally loadable."""
    if not repo_dir.is_dir():
        raise ValueError(f"DINOv3 Hub directory does not exist or is not a directory: {repo_dir}")
    hubconf = repo_dir / "hubconf.py"
    if not hubconf.is_file():
        raise ValueError(f"Incomplete DINOv3 Hub directory {repo_dir}: missing hubconf.py")
    pkg_dir = repo_dir / "dinov3"
    if not pkg_dir.is_dir() or not any(pkg_dir.rglob("*.py")):
        raise ValueError(f"Incomplete DINOv3 Hub directory {repo_dir}: missing dinov3 Python package")
    try:
        hubconf_source = hubconf.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Unreadable hubconf.py in {repo_dir}: {exc}") from exc
    for mod_parts in _required_dinov3_modules_from_hubconf(hubconf_source, str(hubconf)):
        mod_file = repo_dir.joinpath(*mod_parts).with_suffix(".py")
        pkg_init = repo_dir.joinpath(*mod_parts, "__init__.py")
        if not (mod_file.is_file() or pkg_init.is_file()):
            raise ValueError(
                f"Incomplete DINOv3 Hub directory {repo_dir}: missing module imported by hubconf.py "
                f"({'.'.join(mod_parts)})"
            )
    return repo_dir.resolve()


def _validate_zip_member_parts(filename: str) -> tuple[str, ...]:
    if not filename or filename.startswith(("/", "\\")) or "\\" in filename:
        raise ValueError(f"Unsafe ZIP member path: {filename!r}")
    pure = PurePosixPath(filename)
    if pure.is_absolute():
        raise ValueError(f"Absolute ZIP member path: {filename!r}")
    parts = pure.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Path traversal in ZIP member: {filename!r}")
    if ":" in parts[0]:
        raise ValueError(f"Drive-prefixed ZIP member path: {filename!r}")
    return parts


def validate_dinov3_archive(zip_path: Path) -> tuple[str, str]:
    """Validate a prefetched DINOv3 GitHub zipball read-only; return `(root_name, archive_sha256)`."""
    if not zip_path.is_file():
        raise ValueError(f"DINOv3 cache archive does not exist: {zip_path}")
    archive_sha256 = _sha256_file(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt ZIP member {bad_member!r} in {zip_path}")
        infos = zf.infolist()
        if not infos:
            raise ValueError(f"Empty DINOv3 ZIP archive: {zip_path}")
        roots: set[str] = set()
        file_member_parts: set[tuple[str, ...]] = set()
        has_dinov3_py = False
        for info in infos:
            mode = (info.external_attr >> ZIP_UNIX_MODE_SHIFT) & ZIP_FILETYPE_MASK
            if mode == ZIP_SYMLINK_MODE:
                raise ValueError(f"Refusing symlink ZIP member {info.filename!r} in {zip_path}")
            parts = _validate_zip_member_parts(info.filename)
            roots.add(parts[0])
            if not info.is_dir():
                rel_parts = parts[1:]
                file_member_parts.add(rel_parts)
                if len(rel_parts) >= 2 and rel_parts[0] == "dinov3" and rel_parts[-1].endswith(".py"):
                    has_dinov3_py = True
        if len(roots) != 1:
            raise ValueError(
                f"Expected a single top-level directory in {zip_path}, found {sorted(roots)!r}"
            )
        root_name = next(iter(roots))
        if ("hubconf.py",) not in file_member_parts:
            raise ValueError(f"Incomplete DINOv3 archive {zip_path}: missing {root_name}/hubconf.py")
        if not has_dinov3_py:
            raise ValueError(
                f"Incomplete DINOv3 archive {zip_path}: missing Python modules under {root_name}/dinov3/"
            )
        try:
            hubconf_source = zf.read(f"{root_name}/hubconf.py").decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Unreadable {root_name}/hubconf.py in {zip_path}: {exc}") from exc
        for mod_parts in _required_dinov3_modules_from_hubconf(hubconf_source, f"{zip_path}:{root_name}/hubconf.py"):
            mod_file_parts = (*mod_parts[:-1], f"{mod_parts[-1]}.py")
            pkg_init_parts = (*mod_parts, "__init__.py")
            if mod_file_parts not in file_member_parts and pkg_init_parts not in file_member_parts:
                raise ValueError(
                    f"Incomplete DINOv3 archive {zip_path}: missing module imported by hubconf.py "
                    f"({'.'.join(mod_parts)})"
                )
    return root_name, archive_sha256


def _safe_extract_dinov3_zip(zip_path: Path, staging_dir: Path) -> None:
    """Extract a validated DINOv3 ZIP into `staging_dir` without trusting archive permissions or paths."""
    staging_root = staging_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            parts = _validate_zip_member_parts(info.filename)
            dst = (staging_root / Path(*parts)).resolve()
            if staging_root not in dst.parents and dst != staging_root:
                raise ValueError(f"ZIP member escapes staging directory: {info.filename!r}")
            if info.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, dst.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)


def stage_dinov3_torch_hub_cache(
    *,
    drive_root: Path,
    hub_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    rclone_pull_fn: Callable[[str, Path], bool] | None = None,
) -> dict[str, object]:
    """Ensure `<hub_dir>/facebookresearch_dinov3_main` holds a verified DINOv3 source tree.

    Never mutates the Drive archive original and never touches unrelated Torch Hub entries.
    Returns a structured status dict (`warm_hit`, `staged_from_archive`, `archive_invalid`,
    or `cache_absent`) with `repo_dir` set only when the local tree is verified loadable.
    """
    effective_hub_dir = hub_dir if hub_dir is not None else resolve_torch_hub_dir(env)
    target_dir = effective_hub_dir / DINOV3_HUB_DIRNAME
    prior_error: str | None = None

    if target_dir.exists() or target_dir.is_symlink():
        try:
            verified_dir = verify_dinov3_source_tree(target_dir)
        except (ValueError, OSError) as exc:
            prior_error = str(exc)
            print(
                f"[DINOV3-CACHE] Local Torch Hub entry {target_dir} is incomplete/corrupt ({exc}); "
                "attempting fresh staging from cache archive.",
                flush=True,
            )
        else:
            print(
                f"[DINOV3-CACHE] Warm hit: reusing verified local Torch Hub directory {verified_dir} "
                "(zero downloads, Drive archive untouched).",
                flush=True,
            )
            return {
                "status": "warm_hit",
                "hub_dir": effective_hub_dir,
                "repo_dir": verified_dir,
                "archive_path": None,
                "archive_sha256": None,
                "extracted_root_name": None,
                "error": None,
            }

    def _remove_corrupt_target() -> None:
        if target_dir.is_symlink() or target_dir.is_file():
            target_dir.unlink(missing_ok=True)
        elif target_dir.is_dir():
            shutil.rmtree(target_dir)

    drive_archive = drive_root / DINOV3_ARCHIVE_REL_PATH
    pulled_tmp_dir: Path | None = None
    staging_tmp: Path | None = None
    try:
        archive_src: Path | None = None
        if drive_archive.is_file():
            archive_src = drive_archive
        elif rclone_pull_fn is not None:
            pulled_tmp_dir = Path(tempfile.mkdtemp(prefix="byomocap_dinov3_pull_"))
            pulled_zip = pulled_tmp_dir / Path(DINOV3_ARCHIVE_REL_PATH).name
            if rclone_pull_fn(DINOV3_ARCHIVE_REL_PATH, pulled_zip) and pulled_zip.is_file():
                archive_src = pulled_zip

        if archive_src is None:
            if prior_error is not None:
                _remove_corrupt_target()
            msg = (
                f"Prefetched DINOv3 archive not found at {drive_archive}. "
                "Online GitHub Torch Hub acquisition remains enabled; for offline starts, prefetch with "
                "`scripts/colab/cache_models_to_drive.py --backend flowhmr`."
            )
            if prior_error is not None:
                msg = f"Removed incomplete local cache ({prior_error}). {msg}"
            print(f"[DINOV3-CACHE] Cache absent: {msg}", flush=True)
            return {
                "status": "cache_absent",
                "hub_dir": effective_hub_dir,
                "repo_dir": None,
                "archive_path": drive_archive,
                "archive_sha256": None,
                "extracted_root_name": None,
                "error": msg,
            }

        try:
            root_name, archive_sha256 = validate_dinov3_archive(archive_src)
            effective_hub_dir.mkdir(parents=True, exist_ok=True)
            staging_tmp = Path(tempfile.mkdtemp(prefix=".dinov3_stage_", dir=effective_hub_dir))
            _safe_extract_dinov3_zip(archive_src, staging_tmp)
            extracted_root = staging_tmp / root_name
            verify_dinov3_source_tree(extracted_root)

            backup_target: Path | None = None
            if target_dir.exists() or target_dir.is_symlink():
                backup_target = staging_tmp / "_replaced_target"
                os.replace(target_dir, backup_target)
            try:
                os.replace(extracted_root, target_dir)
            except OSError:
                if backup_target is not None and (backup_target.exists() or backup_target.is_symlink()):
                    os.replace(backup_target, target_dir)
                raise

            verified_dir = verify_dinov3_source_tree(target_dir)
        except (zipfile.BadZipFile, zlib.error, ValueError, OSError) as exc:
            if prior_error is not None:
                _remove_corrupt_target()
            msg = (
                f"Invalid DINOv3 cache archive {archive_src}: {exc}. "
                "Re-populate the archive with `scripts/colab/cache_models_to_drive.py --backend flowhmr`; "
                "falling back to online GitHub Torch Hub acquisition."
            )
            print(f"[DINOV3-CACHE] WARNING: {msg}", flush=True)
            return {
                "status": "archive_invalid",
                "hub_dir": effective_hub_dir,
                "repo_dir": None,
                "archive_path": archive_src,
                "archive_sha256": None,
                "extracted_root_name": None,
                "error": msg,
            }

        print(
            f"[DINOV3-CACHE] Staged {root_name} (sha256={archive_sha256[:FLOWHMR_SOURCE_HASH_PREFIX_LEN]}) -> {verified_dir} "
            "(read-only Drive archive untouched).",
            flush=True,
        )
        return {
            "status": "staged_from_archive",
            "hub_dir": effective_hub_dir,
            "repo_dir": verified_dir,
            "archive_path": archive_src,
            "archive_sha256": archive_sha256,
            "extracted_root_name": root_name,
            "error": None,
        }
    finally:
        if staging_tmp is not None:
            shutil.rmtree(staging_tmp, ignore_errors=True)
        if pulled_tmp_dir is not None:
            shutil.rmtree(pulled_tmp_dir, ignore_errors=True)


def write_dinov3_sitecustomize(bootstrap_dir: Path, repo_dir: Path) -> Path:
    """Write a private `sitecustomize.py` redirecting DINOv3 `torch.hub.load` calls to `repo_dir`.

    Upstream `sam-3d-body` calls `torch.hub.load("facebookresearch/dinov3", ..., source="github")`
    without a `:main` ref, which makes PyTorch attempt a GitHub `tree/main/` revision lookup even
    when `<hub_dir>/facebookresearch_dinov3_main` already exists. Redirecting verified DINOv3 calls
    to `source="local"` eliminates all GitHub network requests while preserving normal behavior for
    unrelated repos, non-main refs, and `force_reload=True`.
    """
    verify_dinov3_source_tree(repo_dir)
    bootstrap_dir.mkdir(parents=True, exist_ok=True)
    hook_path = bootstrap_dir / "sitecustomize.py"
    hook_src = f"""# Auto-generated by BYOMocap run_flowhmr_extract.py for offline DINOv3 Torch Hub loading.
from __future__ import annotations

import importlib.util
import os
import sys


def _chain_downstream_sitecustomize() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in list(sys.path):
        if os.path.abspath(entry or ".") == here:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(candidate):
            spec = importlib.util.spec_from_file_location("_byomocap_chained_sitecustomize", candidate)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            break


def _install_local_dinov3_hub_loader() -> None:
    local_dir = (os.environ.get({DINOV3_LOCAL_DIR_ENV!r}) or "").strip()
    if (
        not local_dir
        or not os.path.isfile(os.path.join(local_dir, "hubconf.py"))
        or not os.path.isdir(os.path.join(local_dir, "dinov3"))
    ):
        return
    try:
        import torch.hub as torch_hub
    except ImportError:
        return
    orig_load = getattr(torch_hub, "load", None)
    if not callable(orig_load) or getattr(orig_load, "_byomocap_dinov3_local_dir", None) == local_dir:
        return

    def _is_dinov3_default_ref(repo_or_dir: object) -> bool:
        if not isinstance(repo_or_dir, str):
            return False
        repo_base, _, ref = repo_or_dir.partition(":")
        return repo_base == {DINOV3_REPO_ID!r} and ref in ("", "main")

    def _wrapped_load(*args, **kwargs):
        source = str(kwargs.get("source", "github")).lower()
        force_reload = bool(kwargs.get("force_reload", False))
        if source == "github" and not force_reload:
            if args and _is_dinov3_default_ref(args[0]):
                new_kwargs = dict(kwargs)
                new_kwargs["source"] = "local"
                return orig_load(local_dir, *args[1:], **new_kwargs)
            if not args and _is_dinov3_default_ref(kwargs.get("repo_or_dir")):
                new_kwargs = dict(kwargs)
                new_kwargs["repo_or_dir"] = local_dir
                new_kwargs["source"] = "local"
                return orig_load(**new_kwargs)
        return orig_load(*args, **kwargs)

    _wrapped_load._byomocap_dinov3_local_dir = local_dir  # type: ignore[attr-defined]
    torch_hub.load = _wrapped_load


_chain_downstream_sitecustomize()
_install_local_dinov3_hub_loader()
"""
    hook_path.write_text(hook_src, encoding="utf-8")
    return hook_path


def _snapshot_video_with_sha256(video: Path, dst: Path) -> tuple[Path, str]:
    """Copy `video` to private `dst` while computing its SHA-256 in a single pass."""
    digest = hashlib.sha256()
    with video.open("rb") as src_fh, dst.open("wb") as dst_fh:
        for chunk in iter(lambda: src_fh.read(SHA256_READ_CHUNK_BYTES), b""):
            digest.update(chunk)
            dst_fh.write(chunk)
    return dst, digest.hexdigest()


def resolve_flowhmr_output_npz(
    repo: Path,
    video: Path,
    upstream_id: str,
    *,
    expected_sha: str | None = None,
) -> Path:
    """Resolve the upstream FlowHMR `.npz` from the directory cryptographically bound to `video`.

    Matches upstream `flowhmr.utils.video_cache.video_output_name` (`.source.sha256` marker in
    `output/<stem>-<sha256[:12]>` or `output/<stem>`). When `expected_sha` is supplied (from a
    single-pass private input snapshot), verifies against that pinned digest rather than re-reading
    the caller's path. Fails closed if zero or multiple candidate directories match (never falls
    back to unverified bare stem or mtime).
    """
    output_root = repo / "output"
    video_sha = expected_sha if expected_sha is not None else _sha256_file(video)
    sha_prefix = video_sha[:FLOWHMR_SOURCE_HASH_PREFIX_LEN]
    expected_marker = video_sha.encode("ascii")
    candidates = (
        output_root / f"{video.stem}-{sha_prefix}",
        output_root / video.stem,
    )
    matched_dirs: list[Path] = []
    for folder in candidates:
        marker = folder / ".source.sha256"
        if marker.is_file() and marker.read_bytes().strip() == expected_marker:
            matched_dirs.append(folder)
    if not matched_dirs:
        raise RuntimeError(
            f"Cannot verify upstream FlowHMR output directory for {video} (sha256={sha_prefix}): "
            f"no candidate under {output_root} carries a matching .source.sha256 marker."
        )
    if len(matched_dirs) > 1:
        raise RuntimeError(
            f"Ambiguous upstream FlowHMR output directories matching {video} (sha256={sha_prefix}): "
            f"{[str(d) for d in matched_dirs]}"
        )
    cand_npz = matched_dirs[0] / f"{upstream_id}.npz"
    if not cand_npz.is_file():
        raise FileNotFoundError(f"Missing verified FlowHMR output NPZ: {cand_npz}")
    return cand_npz


def pack_flowhmr_archive(out_tar: Path, out_dir: Path, produced_files: Sequence[Path]) -> Path:
    """Archive ONLY the explicit artifacts produced by the current FlowHMR invocation."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    out_tar_resolved = out_tar.resolve()
    out_dir_resolved = out_dir.resolve()
    with tarfile.open(out_tar, "w") as tf:
        for p in produced_files:
            rp = p.resolve()
            if rp == out_tar_resolved or rp.suffix == ".tar":
                continue
            if not rp.is_file():
                raise FileNotFoundError(f"Missing FlowHMR output to archive: {p}")
            tf.add(rp, arcname=rp.relative_to(out_dir_resolved).as_posix())
    return out_tar


def export_flowhmr_variants(
    *,
    repo: Path,
    video: Path,
    tag: str,
    selected_variants: Sequence[str],
    smplh_dst: Path,
    out_dir: Path,
    out_tar: Path,
    vram_mb: int,
    chunk_sz: str,
    env: dict[str, str],
    dinov3_local_dir: Path | None = None,
) -> tuple[dict, list[Path]]:
    """Run upstream FlowHMR for `selected_variants`, verify source-bound NPZs, export FK, and pack TAR."""
    all_meta: dict = {"tag": tag, "vram_mb": vram_mb, "sam_chunk_size": int(chunk_sz), "variants": {}}
    produced_files: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="byomocap_flowhmr_in_") as snap_dir:
        # Pin one private, immutable input snapshot + SHA-256 before pass 1 so in-flight
        # replacement of the caller's video path cannot mix or substitute results across passes.
        snapshot_video, expected_sha = _snapshot_video_with_sha256(video, Path(snap_dir) / video.name)

        sub_env = env
        if dinov3_local_dir is not None:
            verified_dinov3_dir = verify_dinov3_source_tree(dinov3_local_dir)
            bootstrap_dir = Path(snap_dir) / "_torch_hub_bootstrap"
            write_dinov3_sitecustomize(bootstrap_dir, verified_dinov3_dir)
            sub_env = dict(env)
            sub_env[DINOV3_LOCAL_DIR_ENV] = str(verified_dinov3_dir)
            existing_pp = sub_env.get("PYTHONPATH", "")
            sub_env["PYTHONPATH"] = (
                f"{bootstrap_dir}{os.pathsep}{existing_pp}" if existing_pp else str(bootstrap_dir)
            )

        for idx, variant in enumerate(selected_variants):
            upstream_id = FLOWHMR_CHECKPOINT_UPSTREAM_IDS[variant]
            tr = time.time()
            cmd = [
                sys.executable, "run_v2m_demo_generation.py", str(snapshot_video),
                "--ckpt", f"checkpoints/{upstream_id}/{upstream_id}.ckpt",
                "--static_camera", "--sam_chunk_size", chunk_sz,
            ]
            if idx == 0:
                cmd.append("--overwrite")
            run(cmd, cwd=repo, env=sub_env)

            cand_npz = resolve_flowhmr_output_npz(
                repo,
                snapshot_video,
                upstream_id,
                expected_sha=expected_sha,
            )
            dst_raw = out_dir / f"{tag}_flowhmr_{variant}_static.npz"
            dst_fk = out_dir / f"{tag}_flowhmr_{variant}_static_fk.npz"
            shutil.copy2(cand_npz, dst_raw)
            m = export_smplh_fk(dst_raw, smplh_dst, dst_fk)
            m["elapsed_s"] = round(time.time() - tr, 2)
            all_meta["variants"][f"{variant}_static"] = m
            produced_files.extend((dst_raw, dst_fk))

    meta_path = out_dir / f"{tag}_flowhmr_meta.json"
    meta_path.write_text(json.dumps(all_meta, indent=2) + "\n", encoding="utf-8")
    produced_files.append(meta_path)
    pack_flowhmr_archive(out_tar, out_dir, produced_files)
    return all_meta, produced_files


def build_arg_parser() -> argparse.ArgumentParser:
    d_work = default_work_dir()
    d_drive = "/content/drive/MyDrive/byomocap" if os.access("/content", os.W_OK) else str(d_work / "models")
    ap = argparse.ArgumentParser(
        description="Run FlowHMR (--checkpoint base|rl_smooth|both, static camera) + SMPL-H FK on Colab or Local CUDA"
    )
    ap.add_argument("--video", required=True)
    ap.add_argument("--tag", default="clip")
    ap.add_argument(
        "--checkpoint",
        choices=cs.VALID_FLOWHMR_CHECKPOINTS,
        default=cs.DEFAULT_FLOWHMR_CHECKPOINT,
        help=(
            "FlowHMR checkpoint variant: 'base' (full dynamic range, default), "
            "'rl_smooth' (GRPO post-trained with PHC+ physical reward, lower jitter), or "
            "'both' (run base + rl_smooth reusing cached SAM features)"
        ),
    )
    ap.add_argument("--work-dir", default=str(d_work), help="Working directory for FlowHMR checkout and markers (defaults to /content on Colab, ./work_flowhmr locally)")
    ap.add_argument("--smplh-npz", default=None, help="Direct path to AMASS SMPL-H neutral/model.npz (useful on local workstations without Drive layout)")
    ap.add_argument("--drive-root", default=os.environ.get("BYOMOCAP_DRIVE_ROOT", d_drive), help="Model cache root (Colab Drive mount or local cache directory)")
    ap.add_argument("--remote", default=os.environ.get("BYOMOCAP_RCLONE_REMOTE", "gdrive:byomocap"))
    ap.add_argument("--rclone-conf", default=None, help="Optional ephemeral rclone.conf path (defaults to <work-dir>/.rclone.conf)")
    ap.add_argument("--hf-token-file", default=None, help="Optional ephemeral HF token file (defaults to <work-dir>/.hf_token; else uses HF_TOKEN env)")
    ap.add_argument("--out-dir", default=None, help="Output directory for FK/raw NPZ exports (defaults to <work-dir>/flowhmr_exports)")
    ap.add_argument("--out-tar", default=None, help="Optional tar archive path (defaults to <work-dir>/flowhmr_export.tar)")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)

    t0 = time.time()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    repo = work_dir / "FlowHMR"
    video = Path(args.video).resolve()
    drive_root = Path(args.drive_root)
    rclone_conf = Path(args.rclone_conf) if args.rclone_conf else (work_dir / ".rclone.conf")
    token_file = Path(args.hf_token_file) if args.hf_token_file else (work_dir / ".hf_token")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (work_dir / "flowhmr_exports")
    out_tar = Path(args.out_tar).resolve() if args.out_tar else (work_dir / "flowhmr_export.tar")
    out_dir.mkdir(parents=True, exist_ok=True)
    assert video.exists(), f"Missing video: {video}"

    runtime_info = verify_flowhmr_torch_runtime()
    print(
        f"[RUNTIME-OK] FlowHMR torch={runtime_info['torch_version']} "
        f"torchvision={runtime_info['torchvision_version']} "
        f"cuda={runtime_info['cuda_version']} cuda_available={runtime_info['cuda_available']} "
        "torch.jit.load=ok",
        flush=True,
    )

    def rclone_pull(rel_path: str, dst: Path, is_dir: bool = False) -> bool:
        if not rclone_conf.exists():
            return False
        if not shutil.which("rclone"):
            run(["bash", "-c", "curl -fsSL https://rclone.org/install.sh | bash"])
        if is_dir:
            dst.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(["rclone", "--config", str(rclone_conf), "copy", f"{args.remote}/{rel_path}", str(dst), "--transfers=4"], check=False)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(["rclone", "--config", str(rclone_conf), "copyto", f"{args.remote}/{rel_path}", str(dst)], check=False)
        return res.returncode == 0 and dst.exists()

    def link_or_copy(rel_path: str, dst: Path, is_dir: bool = False) -> bool:
        src = drive_root / rel_path
        if not src.exists():
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            return True
        if is_dir:
            dst.symlink_to(src, target_is_directory=True)
            print(f"[DRIVE-LINK] {dst} -> {src}", flush=True)
        else:
            shutil.copy2(src, dst)
            print(f"[DRIVE-COPY] {src} -> {dst}", flush=True)
        return True

    # Reassemble SMPL-H if uploaded as chunks
    parts = sorted(glob.glob(str(work_dir / "smplh_part_*")))
    smplh_raw = Path(args.smplh_npz).resolve() if args.smplh_npz else (work_dir / "smplh_neutral.npz")
    if parts and not smplh_raw.exists():
        with smplh_raw.open("wb") as wf:
            for p in parts:
                wf.write(Path(p).read_bytes())
                Path(p).unlink()
        print(f"[REASSEMBLE] {smplh_raw} ({smplh_raw.stat().st_size / BYTES_PER_MB:.2f} MB)", flush=True)

    run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"])
    hf_token = token_file.read_text().strip() if token_file.exists() else os.environ.get("HF_TOKEN", "")
    env = os.environ.copy()
    if env.get("MPLBACKEND", "").startswith("module://"):
        env["MPLBACKEND"] = "Agg"

    selected_variants = cs.resolve_flowhmr_selected_variants(args.checkpoint)
    try:
        if not repo.exists():
            run(["git", "clone", "--depth", "1", "https://github.com/flowhmr/flowhmr.git", str(repo)])
        run(["git", "submodule", "update", "--init", "--recursive", "--", "third_party/sam-3d-body"], cwd=repo)

        ensure_flowhmr_fallback_deps(work_dir, python_exe=sys.executable, env=env)

        smplh_dst = repo / "assets/body_models/smplh/neutral/model.npz"
        smplh_dst.parent.mkdir(parents=True, exist_ok=True)
        if not smplh_dst.exists():
            if smplh_raw.exists():
                shutil.copy2(smplh_raw, smplh_dst)
            elif not (
                link_or_copy("01_models/body_models/smplh/neutral/model.npz", smplh_dst)
                or link_or_copy("body_models/smplh/neutral/model.npz", smplh_dst)
                or rclone_pull("01_models/body_models/smplh/neutral/model.npz", smplh_dst)
                or rclone_pull("body_models/smplh/neutral/model.npz", smplh_dst)
            ):
                raise FileNotFoundError("Missing SMPL-H neutral/model.npz; pass --smplh-npz or see docs/MODEL_DOWNLOADS.md")

        jreg_dst = repo / "assets/body_models/smpl_neutral_J_regressor.pt"
        if not jreg_dst.exists():
            if not link_or_copy("01_models/flowhmr/assets/body_models/smpl_neutral_J_regressor.pt", jreg_dst):
                if not rclone_pull("01_models/flowhmr/assets/body_models/smpl_neutral_J_regressor.pt", jreg_dst):
                    run([
                        "curl", "-sSL",
                        "https://raw.githubusercontent.com/zju3dv/GVHMR/main/hmr4d/utils/body_model/smpl_neutral_J_regressor.pt",
                        "-o", str(jreg_dst),
                    ])

        dinov3_cache_info = stage_dinov3_torch_hub_cache(
            drive_root=drive_root,
            env=env,
            rclone_pull_fn=lambda rel, dst: rclone_pull(rel, dst, is_dir=False),
        )
        dinov3_local_dir = dinov3_cache_info["repo_dir"]
        assert dinov3_local_dir is None or isinstance(dinov3_local_dir, Path)

        from huggingface_hub import hf_hub_download, snapshot_download

        yolo_dst = repo / "ckpts/yolo26m/yolo26m.pt"
        if not yolo_dst.exists():
            if not link_or_copy("01_models/flowhmr/ckpts/yolo26m/yolo26m.pt", yolo_dst):
                if not rclone_pull("01_models/flowhmr/ckpts/yolo26m/yolo26m.pt", yolo_dst):
                    yolo_dst.parent.mkdir(parents=True, exist_ok=True)
                    hf_hub_download("Ultralytics/YOLO26", "yolo26m.pt", local_dir=str(yolo_dst.parent), token=hf_token)

        sam_dir = repo / "ckpts/sam-3d-body-dinov3"
        if not (sam_dir / "model.ckpt").exists():
            if not link_or_copy("01_models/flowhmr/ckpts/sam-3d-body-dinov3", sam_dir, is_dir=True):
                if not rclone_pull("01_models/flowhmr/ckpts/sam-3d-body-dinov3", sam_dir, is_dir=True):
                    snapshot_download("facebook/sam-3d-body-dinov3", local_dir=str(sam_dir), token=hf_token)

        cfg_dst = repo / "checkpoints/config.json"
        if not cfg_dst.exists():
            if not link_or_copy("01_models/flowhmr/checkpoints/config.json", cfg_dst):
                rclone_pull("01_models/flowhmr/checkpoints/config.json", cfg_dst)

        for variant in selected_variants:
            upstream_id = FLOWHMR_CHECKPOINT_UPSTREAM_IDS[variant]
            ck_dst = repo / f"checkpoints/{upstream_id}/{upstream_id}.ckpt"
            if not ck_dst.exists():
                if not link_or_copy(f"01_models/flowhmr/checkpoints/{upstream_id}", repo / f"checkpoints/{upstream_id}", is_dir=True):
                    if not rclone_pull(f"01_models/flowhmr/checkpoints/{upstream_id}", repo / f"checkpoints/{upstream_id}", is_dir=True):
                        snapshot_download(
                            "fafsaf1/flowhmr-0.46B",
                            allow_patterns=[f"{upstream_id}/*", "config.json"],
                            local_dir=str(repo / "checkpoints"),
                            token=hf_token,
                        )
    finally:
        # Only remove ephemeral credential files placed inside work_dir (never user's persistent ~/.config files)
        if token_file.exists() and token_file.resolve().parent == work_dir:
            token_file.unlink(missing_ok=True)
        if rclone_conf.exists() and rclone_conf.resolve().parent == work_dir:
            rclone_conf.unlink(missing_ok=True)
        env.pop("HF_TOKEN", None)
        env.pop("HUGGING_FACE_HUB_TOKEN", None)

    vram_mb = int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True
    ).splitlines()[0].strip())
    chunk_sz = SAM_CHUNK_HIGH_VRAM if vram_mb >= HIGH_VRAM_THRESHOLD_MIB else SAM_CHUNK_LOW_VRAM

    export_flowhmr_variants(
        repo=repo,
        video=video,
        tag=args.tag,
        selected_variants=selected_variants,
        smplh_dst=smplh_dst,
        out_dir=out_dir,
        out_tar=out_tar,
        vram_mb=vram_mb,
        chunk_sz=chunk_sz,
        env=env,
        dinov3_local_dir=dinov3_local_dir,
    )
    print(f"[ARCHIVE] Packed {out_tar} ({out_tar.stat().st_size / BYTES_PER_MB:.2f} MB)", flush=True)
    print(f"FLOWHMR_EXTRACT_DONE=OK in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
