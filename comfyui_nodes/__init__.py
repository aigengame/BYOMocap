"""BYOMocap ComfyUI Custom Node Registry."""
from __future__ import annotations

import re
from pathlib import Path

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS


def _read_version() -> str:
    """Read project version dynamically from pyproject.toml (SSOT, zero third-party deps)."""
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if not pyproject.exists():
        return "0.0.0+unknown"
    text = pyproject.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+ stdlib

        return str(tomllib.loads(text)["project"]["version"])
    except ImportError:
        match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
        return match.group(1) if match else "0.0.0+unknown"


__version__ = _read_version()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "__version__"]
