from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release-please.yml"
BYOMOCAP_PORTAL_URL_RE = re.compile(r'https?://aigengame\.xyz(?:/[A-Za-z-]+)?/byomocap[^\s)"\'>]*')
EXPECTED_RELEASE_FOOTER = "[BYOMocap Website & 3D Motion Showcase](https://aigengame.xyz/byomocap/)"

FAKE_GH_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$FAKE_GH_STATE/calls.log"
cmd="$1"
sub="$2"
shift 2
if [[ "$cmd" != "release" ]]; then
  echo "unexpected gh command: $cmd" >&2
  exit 2
fi
case "$sub" in
  view)
    cat "$FAKE_GH_STATE/body.md"
    ;;
  edit)
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --notes-file)
          cp "$2" "$FAKE_GH_STATE/body.md"
          shift 2
          ;;
        *)
          shift
          ;;
      esac
    done
    ;;
  *)
    echo "unexpected gh release subcommand: $sub" >&2
    exit 2
    ;;
esac
"""


def _posix_bash() -> str | None:
    candidates: list[str] = []
    if sys.platform == "win32":
        git_path = shutil.which("git")
        if git_path:
            git_root = Path(git_path).resolve().parents[1]
            for rel in ("bin/bash.exe", "usr/bin/bash.exe"):
                candidate = git_root / rel
                if candidate.is_file():
                    candidates.append(str(candidate))
    which_bash = shutil.which("bash")
    if which_bash and "system32" not in which_bash.lower():
        candidates.append(which_bash)
    for candidate in candidates:
        try:
            probe = subprocess.run(
                [candidate, "-c", "printf ok"],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except OSError:
            continue
        if probe.returncode == 0 and probe.stdout == "ok":
            return candidate
    return None


@pytest.mark.parametrize(
    ("readme_name", "expected_url", "expected_nav_line"),
    [
        (
            "README.md",
            "https://aigengame.xyz/byomocap/",
            "**English** | [简体中文](README_zh-CN.md) | **[Website & Showcase](https://aigengame.xyz/byomocap/)**",
        ),
        (
            "README_zh-CN.md",
            "https://aigengame.xyz/zh/byomocap/",
            "[English](README.md) | **简体中文** | **[官网与 3D 展示](https://aigengame.xyz/zh/byomocap/)**",
        ),
    ],
)
def test_readmes_link_hero_and_top_nav_to_localized_byomocap_pages(
    readme_name: str,
    expected_url: str,
    expected_nav_line: str,
) -> None:
    text = (REPO_ROOT / readme_name).read_text(encoding="utf-8")
    hero_re = re.compile(
        rf'<a\s+href="{re.escape(expected_url)}"\s*>\s*<img\s+src="assets/byomocap-hero\.svg"',
    )
    assert hero_re.search(text), f"{readme_name} hero banner does not link to {expected_url}"
    assert expected_nav_line in text
    byomocap_urls = BYOMOCAP_PORTAL_URL_RE.findall(text)
    assert len(byomocap_urls) >= 2
    assert {url.split("#", 1)[0] for url in byomocap_urls} == {expected_url}


def test_release_please_workflow_declares_two_job_output_contract() -> None:
    workflow = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    assert workflow["permissions"] == {"contents": "read"}

    jobs = workflow["jobs"]
    release_job = jobs["release-please"]
    append_job = jobs["append-release-portal-link"]

    assert release_job["outputs"] == {
        "release_created": "${{ steps.release.outputs.release_created }}",
        "tag_name": "${{ steps.release.outputs.tag_name }}",
    }
    assert append_job["needs"] == "release-please"
    assert append_job["if"] == "needs.release-please.outputs.release_created == 'true'"
    assert append_job["permissions"] == {"contents": "write"}

    step = append_job["steps"][0]
    assert step["env"]["RELEASE_TAG"] == "${{ needs.release-please.outputs.tag_name }}"
    assert isinstance(step["run"], str) and step["run"].strip()


def test_release_please_workflow_appends_portal_link_idempotently(tmp_path: Path) -> None:
    workflow = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    script: str = workflow["jobs"]["append-release-portal-link"]["steps"][0]["run"]

    bash = _posix_bash()
    if bash is None:
        if sys.platform.startswith("linux"):
            pytest.fail("POSIX bash is required on Linux CI")
        pytest.skip("requires POSIX bash to execute workflow step")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    gh_stub = fake_bin / "gh"
    gh_stub.write_bytes(FAKE_GH_SCRIPT.encode("utf-8"))
    gh_stub.chmod(0o755)

    state_dir = tmp_path / "gh-state"
    state_dir.mkdir()
    body_file = state_dir / "body.md"
    calls_log = state_dir / "calls.log"

    bash_dir = str(Path(bash).parent)
    base_path = os.environ.get("PATH", "")
    env = {
        **os.environ,
        "PATH": os.pathsep.join(["./fake-bin", bash_dir, base_path]),
        "FAKE_GH_STATE": "./gh-state",
        "RELEASE_TAG": "v0.9.0",
        "GITHUB_REPOSITORY": "aigengame/BYOMocap",
    }

    def run_step() -> list[str]:
        calls_log.unlink(missing_ok=True)
        subprocess.run(
            [bash, "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return calls_log.read_text(encoding="utf-8").splitlines()

    # 1. Trailing-newline body where the exact footer text appears inside a changelog bullet
    #    and inside a double-backtick inline span still appends the standalone footer line once.
    core_notes = (
        "## [0.9.0](https://github.com/aigengame/BYOMocap/compare/v0.8.0...v0.9.0)\n\n"
        "### Documentation\n\n"
        f"* docs: mention {EXPECTED_RELEASE_FOOTER} and ``{EXPECTED_RELEASE_FOOTER}`` in notes"
    )
    body_file.write_bytes((core_notes + "\n\n").encode("utf-8"))
    first_calls = run_step()
    expected_stamped = f"{core_notes}\n\n{EXPECTED_RELEASE_FOOTER}\n"
    assert body_file.read_text(encoding="utf-8") == expected_stamped
    assert len(first_calls) == 2
    assert first_calls[1].startswith("release edit v0.9.0 --repo aigengame/BYOMocap --notes-file ")

    # 2. Re-running (even with CRLF line endings) performs no `gh release edit`.
    crlf_bytes = expected_stamped.replace("\n", "\r\n").encode("utf-8")
    body_file.write_bytes(crlf_bytes)
    second_calls = run_step()
    assert body_file.read_bytes() == crlf_bytes
    assert len(second_calls) == 1
    assert second_calls[0].startswith("release view v0.9.0 ")

    # 3. Empty or whitespace-only release body omits leading blank lines.
    body_file.write_bytes(b"  \n")
    empty_calls = run_step()
    assert body_file.read_text(encoding="utf-8") == f"{EXPECTED_RELEASE_FOOTER}\n"
    assert len(empty_calls) == 2
