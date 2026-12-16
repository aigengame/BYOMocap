"""Shared subprocess, VRAM-release, and path utilities for BYOMocap ComfyUI Custom Nodes.

Kept strictly free of heavy top-level imports (`torch`, `cv2`, `comfy`, `bpy`) so
both ComfyUI plugin discovery and standalone CLI usage stay fast and side-effect free.
"""
from __future__ import annotations

import gc
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_ERROR_TAIL_LINES = 40
UINT8_MAX_F = 255.0


def resolve_repo_path(raw: str) -> str:
    """Resolve non-empty relative paths against REPO_ROOT if not found relative to CWD."""
    val = (raw or "").strip()
    if not val:
        return ""
    p = Path(val).expanduser()
    if p.is_absolute() or p.exists():
        return str(p.resolve())
    cand = REPO_ROOT / p
    if cand.exists():
        return str(cand.resolve())
    return str(p)


def resolve_python_exe(python_exe: str) -> str:
    val = (python_exe or "").strip()
    return val if val else sys.executable


def _blender_version_key(exe: Path) -> tuple[int, ...]:
    nums = [int(n) for n in re.findall(r"\d+", exe.parent.name)]
    return tuple(nums) if nums else (0,)


def _windows_blender_candidates() -> list[Path]:
    """Return standard Windows Blender install paths ordered newest version first."""
    roots: list[Path] = []
    seen_roots: set[str] = set()
    for env_key in ("ProgramFiles", "ProgramW6432"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            cand_root = Path(raw) / "Blender Foundation"
            norm = os.path.normcase(str(cand_root))
            if norm not in seen_roots:
                seen_roots.add(norm)
                roots.append(cand_root)
    if not roots:
        roots.append(Path(r"C:\Program Files") / "Blender Foundation")
    found: list[Path] = []
    seen_exes: set[str] = set()
    for base in roots:
        if not base.is_dir():
            continue
        for exe in base.glob("Blender */blender.exe"):
            if exe.is_file():
                norm_exe = os.path.normcase(str(exe))
                if norm_exe not in seen_exes:
                    seen_exes.add(norm_exe)
                    found.append(exe)
    found.sort(key=lambda p: (_blender_version_key(p), str(p)), reverse=True)
    return found


def resolve_blender_exe(blender_exe: str) -> str:
    val = (blender_exe or "").strip() or os.environ.get("BLENDER_BIN", "").strip()
    if val:
        expanded = str(Path(val).expanduser())
        found = shutil.which(expanded)
        return found if found else expanded
    for cand in (
        "blender",
        "/content/blender/blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ):
        found = shutil.which(cand)
        if found:
            return found
        if Path(cand).is_file():
            return cand
    if sys.platform == "win32":
        for exe in _windows_blender_candidates():
            return str(exe)
    return "blender"


def release_comfy_vram() -> None:
    """Ask ComfyUI (if loaded in this process) to unload cached models and release VRAM + host RAM.

    Essential on 16-24 GB GPUs (52 GB RAM Colab L4) when transitioning from 33B MiniMax-H3
    to streaming SPAN SR, FlowHMR + SAM 3D Body, or WiLoR-mini subprocesses.
    """
    try:
        import comfy.model_management as mm  # type: ignore

        mm.unload_all_models()
        if hasattr(mm, "free_pins"):
            mm.free_pins()
        if hasattr(mm, "cleanup_models"):
            mm.cleanup_models()
        if hasattr(mm, "cleanup_models_gc"):
            mm.cleanup_models_gc()
        mm.soft_empty_cache()
    except Exception:
        pass

    gc.collect()

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass

    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass

    gc.collect()


def run_cli(
    cmd: list[str],
    *,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    label: str = "BYOMocap",
) -> str:
    """Execute a BYOMocap CLI script in an isolated subprocess and return combined output."""
    work_cwd = str(cwd) if cwd else str(REPO_ROOT)
    run_env = os.environ.copy()
    if run_env.get("MPLBACKEND", "").startswith("module://"):
        run_env["MPLBACKEND"] = "Agg"
    if env:
        run_env.update(env)

    print(f"[{label}] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=work_cwd,
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    output = "".join(lines)
    if rc != 0:
        tail = "".join(lines[-CLI_ERROR_TAIL_LINES:])
        raise RuntimeError(f"[{label}] Command exited with code {rc}:\n{' '.join(cmd)}\n--- tail ---\n{tail}")
    return output


def load_image_tensor(path: str | Path):
    """Load an image file into a ComfyUI IMAGE tensor of shape [1, H, W, 3] float32 in [0, 1]."""
    import numpy as np
    import torch
    from PIL import Image

    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / UINT8_MAX_F
    return torch.from_numpy(arr)[None, ...]
