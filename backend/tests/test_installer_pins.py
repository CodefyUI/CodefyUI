"""Supply-chain pins in the install path and the CI workflows.

Two promises, each easy to undo by accident in an unrelated edit:

* Every place that fetches and runs astral's uv installer asks for the
  versioned script (``https://astral.sh/uv/<version>/install.sh``), which
  pins uv and carries the sha256 of each archive it downloads, and all of
  them ask for the same version as ``scripts/dev.py``'s
  ``UV_BOOTSTRAP_VERSION``. The bare ``/uv/install.sh`` is whatever
  astral.sh serves that day.
* Every ``uses:`` in ``.github/workflows`` names a full 40-hex commit SHA
  (with the version in a trailing comment), so a moved or hijacked tag
  cannot change what CI or the release job runs, and no ``run:`` block
  expands a tag name or other event text with ``${{ }}``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS = sorted((_REPO_ROOT / ".github" / "workflows").glob("*.yml"))

_ANY_UV_INSTALLER = re.compile(r"astral\.sh/uv/(?:[^/\s'\"]+/)?install\.(?:sh|ps1)")
_VERSIONED_UV_INSTALLER = re.compile(r"astral\.sh/uv/(\d+\.\d+\.\d+)/install\.(?:sh|ps1)")


def _read(rel: str) -> str:
    return (_REPO_ROOT / rel).read_text(encoding="utf-8")


def _dev_py_uv_version() -> str:
    found = re.findall(r'^UV_BOOTSTRAP_VERSION = "(\d+\.\d+\.\d+)"$', _read("scripts/dev.py"), re.M)
    assert len(found) == 1, "scripts/dev.py must define UV_BOOTSTRAP_VERSION once"
    return found[0]


def _installer_sources() -> list[tuple[str, str]]:
    rels = ["install.sh", "install.ps1"]
    rels += [str(p.relative_to(_REPO_ROOT)) for p in _WORKFLOWS]
    return [(rel, _read(rel)) for rel in rels]


def test_workflows_exist():
    assert _WORKFLOWS, "no workflow files found; the path in this test is stale"


_SOURCES = _installer_sources()


@pytest.mark.parametrize("rel,text", _SOURCES, ids=[rel for rel, _ in _SOURCES])
def test_uv_installer_is_versioned_and_matches_dev_py(rel, text):
    want = _dev_py_uv_version()
    every = _ANY_UV_INSTALLER.findall(text)
    versioned = _VERSIONED_UV_INSTALLER.findall(text)
    assert len(every) == len(versioned), (
        f"{rel} fetches the unversioned uv installer; use astral.sh/uv/{want}/install.*")
    assert all(v == want for v in versioned), (
        f"{rel} installs uv {sorted(set(versioned))}, scripts/dev.py pins {want}")


def test_dev_py_bootstrap_uses_the_pinned_installer():
    text = _read("scripts/dev.py")
    assert "astral.sh/uv/install." not in text
    assert text.count("astral.sh/uv/{UV_BOOTSTRAP_VERSION}/install.") == 2


def test_setup_uv_action_pins_the_same_version():
    want = _dev_py_uv_version()
    text = _read(".github/workflows/backend-test.yml")
    blocks = re.findall(r"uses: astral-sh/setup-uv@\S+.*\n\s+with:\n\s+version: \"([^\"]+)\"", text)
    assert blocks == [want]


_USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)(.*)$", re.M)


@pytest.mark.parametrize("wf", _WORKFLOWS, ids=lambda p: p.name)
def test_actions_are_pinned_to_a_commit_sha(wf):
    text = wf.read_text(encoding="utf-8")
    for ref, rest in _USES.findall(text):
        if ref.startswith("./"):
            continue  # a local action is the checked-out code itself
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", ref), (
            f"{wf.name}: `uses: {ref}` is not pinned to a full commit SHA")
        assert re.match(r"\s+# v\d", rest), (
            f"{wf.name}: `uses: {ref}` needs the version in a trailing comment")


@pytest.mark.parametrize("wf", _WORKFLOWS, ids=lambda p: p.name)
def test_checkouts_do_not_persist_the_token(wf):
    text = wf.read_text(encoding="utf-8")
    steps = re.split(r"\n\s*- (?=uses:|name:|id:|if:|run:|shell:|env:|with:|working-directory:)", text)
    for step in steps:
        if "actions/checkout@" in step:
            assert re.search(r"persist-credentials:\s*false", step), (
                f"{wf.name}: a checkout step leaves the job token in .git/config")


def _run_blocks(text: str) -> list[str]:
    """The body of every ``run: |`` block (and one-line ``run:``)."""
    blocks: list[str] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        m = re.match(r"^(\s*)(?:-\s+)?run:\s*(.*)$", lines[i])
        if not m:
            i += 1
            continue
        head = m.group(2)
        if head not in ("|", ">", "|-", ">-"):
            blocks.append(head)
            i += 1
            continue
        indent = len(m.group(1))
        body = []
        i += 1
        while i < len(lines) and (not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent):
            body.append(lines[i])
            i += 1
        blocks.append("\n".join(body))
    return blocks


@pytest.mark.parametrize("wf", _WORKFLOWS, ids=lambda p: p.name)
def test_no_template_expansion_of_event_text_in_scripts(wf):
    # Tag and branch names are valid refs with $(...) or a quote in them
    # (git check-ref-format accepts 1.0.0$(touch${IFS}x)); spliced into a
    # script with ${{ }} they run as code. Pass them through env instead.
    risky = re.compile(
        r"\$\{\{\s*(?:github\.(?:event\.|head_ref|ref_name|ref\b)|inputs\.|steps\.[\w-]+\.outputs\.tag)")
    for body in _run_blocks(wf.read_text(encoding="utf-8")):
        hit = risky.search(body)
        assert hit is None, f"{wf.name}: run: block expands {hit.group(0)}...; move it to env:"


def test_injection_check_sees_the_old_install_check_form():
    """The scan above would have caught the form install-check.yml used."""
    old = (
        "      - name: Resolve release tag\n"
        "        run: |\n"
        "          if [[ \"${{ github.event_name }}\" == \"release\" ]]; then\n"
        "            echo \"tag=${{ github.event.release.tag_name }}\" >> \"$GITHUB_OUTPUT\"\n"
        "          fi\n"
    )
    bodies = _run_blocks(old)
    assert bodies and "github.event.release.tag_name" in bodies[0]
