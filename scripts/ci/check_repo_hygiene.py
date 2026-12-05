#!/usr/bin/env python3
"""Zero-dependency repository hygiene, static integrity, and sanitization gate.

Designed to run identically in local dev (`uv run python scripts/ci/check_repo_hygiene.py`)
and in GitHub Actions CI (<5s, zero model downloads, zero GPU):
  1. Python syntax compilation (`py_compile`) across all repository `.py` files
  2. JSON syntax validation across workflows, configs, and release manifests
  3. SVG XML well-formedness across `assets/*.svg`
  4. Relative Markdown link resolution across all `*.md`
  5. PNG chunk hygiene across `showcase/**/*.png` (forbids embedded prompts/EXIF/PII)
  6. Data sanitization & deprecated-parameter keyword guard
  7. Version parity across `pyproject.toml`, `.release-please-manifest.json`, and `comfyui_nodes/__init__.py`
"""
from __future__ import annotations

import json
import py_compile
import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

FORBIDDEN_PNG_CHUNKS = {"tEXt", "zTXt", "iTXt", "eXIf", "tIME"}
EXCLUDED_DIRS = {".git", ".venv", "__pycache__", "outputs", "work", "tmp"}

# Patterns that must never appear in committed public OSS source/docs/configs.
SANITIZATION_PATTERNS: list[tuple[str, str]] = [
    (r"/Users/[A-Za-z0-9_.-]+/", "macOS personal home path"),
    (r"C:\\Users\\[A-Za-z0-9_.-]+\\", "Windows personal home path"),
    (r"colab-3d-pipeline", "private upstream workspace reference"),
    (r"hf_[A-Za-z0-9]{16,}", "HuggingFace API token"),
    (r"ghp_[A-Za-z0-9]{20,}", "GitHub classic PAT"),
    (r"github_pat_[A-Za-z0-9_]{20,}", "GitHub fine-grained PAT"),
    (r"AIza[0-9A-Za-z_-]{25,}", "Google API key"),
    (r"skip_first_frames=1", "deprecated splice flag (use drop_seam_frames=1)"),
]


def iter_repo_files(pattern: str) -> list[Path]:
    out: list[Path] = []
    for p in sorted(REPO_ROOT.rglob(pattern)):
        if any(part in EXCLUDED_DIRS for part in p.relative_to(REPO_ROOT).parts):
            continue
        if p.is_file():
            out.append(p)
    return out


def check_py_compile() -> list[str]:
    errors: list[str] = []
    py_files = iter_repo_files("*.py")
    for p in py_files:
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"py_compile failed for {p.relative_to(REPO_ROOT)}: {exc}")
    print(f"[hygiene] py_compile: {len(py_files)} files checked")
    return errors


def check_json_and_svg() -> list[str]:
    errors: list[str] = []
    json_files = iter_repo_files("*.json")
    for p in json_files:
        try:
            json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid JSON in {p.relative_to(REPO_ROOT)}: {exc}")

    svg_files = iter_repo_files("*.svg")
    for p in svg_files:
        try:
            ET.fromstring(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid SVG XML in {p.relative_to(REPO_ROOT)}: {exc}")

    print(f"[hygiene] JSON/SVG: {len(json_files)} JSON, {len(svg_files)} SVG checked")
    return errors


def check_markdown_links() -> list[str]:
    errors: list[str] = []
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)#\s]+)")
    md_files = iter_repo_files("*.md")
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        for m in link_re.finditer(text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            resolved = (md.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"broken relative link in {md.relative_to(REPO_ROOT)}: {target}")
    print(f"[hygiene] Markdown links: {len(md_files)} files checked")
    return errors


def check_png_chunks() -> list[str]:
    errors: list[str] = []
    png_files = [
        p for p in iter_repo_files("*.png")
        if p.relative_to(REPO_ROOT).parts[0] == "showcase"
    ]
    for png in png_files:
        data = png.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            errors.append(f"invalid PNG header: {png.relative_to(REPO_ROOT)}")
            continue
        pos = 8
        found_bad: set[str] = set()
        while pos + 8 <= len(data):
            length = struct.unpack(">I", data[pos : pos + 4])[0]
            ctype = data[pos + 4 : pos + 8].decode("ascii", errors="replace")
            if ctype in FORBIDDEN_PNG_CHUNKS:
                found_bad.add(ctype)
            pos += 12 + length
        if found_bad:
            errors.append(
                f"forbidden PNG metadata chunks {sorted(found_bad)} in {png.relative_to(REPO_ROOT)}"
            )
    print(f"[hygiene] Showcase PNG chunks: {len(png_files)} PNGs checked")
    return errors


def check_sanitization() -> list[str]:
    errors: list[str] = []
    self_path = Path(__file__).resolve()
    text_globs = ("*.py", "*.md", "*.json", "*.yaml", "*.yml", "*.toml")
    scanned = 0
    for glob in text_globs:
        for p in iter_repo_files(glob):
            if p.resolve() == self_path:
                continue
            scanned += 1
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat, reason in SANITIZATION_PATTERNS:
                if re.search(pat, txt):
                    errors.append(
                        f"sanitization violation ({reason}) in {p.relative_to(REPO_ROOT)}"
                    )
    print(f"[hygiene] Sanitization scan: {scanned} text files checked")
    return errors


def check_version_parity() -> list[str]:
    errors: list[str] = []
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    if not m_py:
        return ["missing project version in pyproject.toml"]
    v_pyproject = m_py.group(1)

    manifest_path = REPO_ROOT / ".release-please-manifest.json"
    if manifest_path.exists():
        v_manifest = json.loads(manifest_path.read_text(encoding="utf-8")).get(".")
        if v_manifest != v_pyproject:
            errors.append(
                f"version mismatch: pyproject.toml={v_pyproject!r} vs .release-please-manifest.json={v_manifest!r}"
            )

    init_text = (REPO_ROOT / "comfyui_nodes" / "__init__.py").read_text(encoding="utf-8")
    m_init = re.search(r'^__version__\s*=\s*"([^"]+)"', init_text, re.MULTILINE)
    if not m_init:
        errors.append("missing __version__ in comfyui_nodes/__init__.py")
    elif m_init.group(1) != v_pyproject:
        errors.append(
            f"version mismatch: pyproject.toml={v_pyproject!r} vs comfyui_nodes/__init__.py={m_init.group(1)!r}"
        )

    print(f"[hygiene] Version parity: {v_pyproject}")
    return errors


def main() -> int:
    errors: list[str] = []
    errors.extend(check_py_compile())
    errors.extend(check_json_and_svg())
    errors.extend(check_markdown_links())
    errors.extend(check_png_chunks())
    errors.extend(check_sanitization())
    errors.extend(check_version_parity())

    if errors:
        print("\n[hygiene] FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("[hygiene] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
