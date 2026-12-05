"""BYOMocap ComfyUI Custom Node Registry."""
from __future__ import annotations

import re
from pathlib import Path

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS


def _extract_project_version_fallback(text: str) -> str:
    """Extract `[project].version` without third-party TOML parsers (Python 3.10 fallback)."""
    in_project = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project = stripped == "[project]"
            continue
        if in_project:
            match = re.match(r'^version\s*=\s*["\']([^"\']+)["\']', stripped)
            if match:
                return match.group(1)
    return "0.0.0+unknown"


def _read_version() -> str:
    """Read project version dynamically from pyproject.toml (SSOT, zero third-party deps)."""
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if not pyproject.exists():
        return "0.0.0+unknown"
    try:
        text = pyproject.read_text(encoding="utf-8")
        try:
            import tomllib  # Python 3.11+ stdlib

            return str(tomllib.loads(text)["project"]["version"])
        except ImportError:
            return _extract_project_version_fallback(text)
    except (OSError, KeyError, ValueError):
        return "0.0.0+unknown"


__version__ = _read_version()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "__version__"]
