"""Supply-chain pins in the install path and the CI workflows.

Promises, each easy to undo by accident in an unrelated edit:

* Every place that fetches and runs astral's uv installer asks for the
  versioned script (``https://astral.sh/uv/<version>/install.sh``), which
  pins uv and carries the sha256 of each archive it downloads, and all of
  them ask for the same version as ``scripts/dev.py``'s
  ``UV_BOOTSTRAP_VERSION``. The bare ``/uv/install.sh`` is whatever
  astral.sh serves that day. The known bootstrap sites must still be there:
  a site that disappears or switches to another URL fails, too.
* Every ``uses:`` in ``.github/workflows`` (steps and reusable-workflow
  jobs) names a full 40-hex commit SHA with its version in a trailing
  ``# vX.Y.Z`` comment, and one action is pinned to one (version, SHA) pair
  across all workflows, so a moved or hijacked tag cannot change what CI or
  the release job runs and a second, unreviewed SHA for the same action
  stands out.
* Every ``actions/checkout`` step sets ``persist-credentials: false``.
* No ``run:`` body contains a ``${{ }}`` expression at all. Event text
  (tag and branch names, inputs, step outputs derived from them) spliced
  into a script runs as code; the safe form is ``env:`` plus a quoted shell
  variable. Banning every expression, not a list of risky contexts, is what
  ``format()``, bracket notation or a renamed output cannot slip past.

The workflows are parsed with PyYAML (a direct backend dependency), not
matched with regular expressions, so quoting a key, commenting a setting out
or a block scalar's indentation indicator does not change the verdict. The
checks are plain functions over ``{name: text}`` so that the mutation tests
at the bottom run the very same code against deliberately broken copies.

Limit: an action used once, pinned to a well-formed SHA under a plausible
version comment, is not checked against upstream; that needs the network.
"""

from __future__ import annotations

import collections
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOW_DIR = _REPO_ROOT / ".github" / "workflows"
# GitHub reads both extensions.
_WORKFLOWS = sorted([*_WORKFLOW_DIR.glob("*.yml"), *_WORKFLOW_DIR.glob("*.yaml")])


def _read(rel: str) -> str:
    return (_REPO_ROOT / rel).read_text(encoding="utf-8")


def _workflow_texts() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in _WORKFLOWS}


def test_workflows_exist():
    assert _WORKFLOWS, "no workflow files found; the path in this test is stale"


# ── parsing ──────────────────────────────────────────────────────────────────


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses a key given twice in one mapping, where a
    reader and the parser could disagree on which one counts."""


def _construct_mapping(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            continue
        key = loader.construct_object(key_node, deep=True)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark)
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _uses_sites(name: str, doc) -> tuple[list[tuple[str, dict | None]], list[str]]:
    """Every ``uses`` value (with its step, or None for a job-level one) and
    the problems with the shape of the file itself."""
    problems: list[str] = []
    sites: list[tuple[str, dict | None]] = []
    if not isinstance(doc, dict) or not isinstance(doc.get("jobs"), dict):
        return sites, [f"{name}: no `jobs:` mapping; this test does not understand the file"]
    for job_id, job in doc["jobs"].items():
        if not isinstance(job, dict):
            problems.append(f"{name}: job {job_id!r} is not a mapping")
            continue
        if "uses" in job:  # a reusable workflow
            sites.append((job["uses"], None))
        steps = job.get("steps", [])
        if not isinstance(steps, list):
            problems.append(f"{name}: job {job_id!r} has non-list steps")
            continue
        if "uses" not in job and not steps:
            problems.append(f"{name}: job {job_id!r} has neither steps nor uses")
        for i, step in enumerate(steps):
            if not isinstance(step, dict):
                problems.append(f"{name}: {job_id} step {i} is not a mapping")
                continue
            if "uses" in step:
                sites.append((step["uses"], step))
    return sites, problems


def _steps(doc) -> list[tuple[str, int, dict]]:
    out = []
    for job_id, job in (doc.get("jobs") or {}).items():
        if isinstance(job, dict) and isinstance(job.get("steps"), list):
            out += [(job_id, i, s) for i, s in enumerate(job["steps"]) if isinstance(s, dict)]
    return out


_SHA_REF = re.compile(r"(?P<action>[\w.-]+/[\w./-]+)@(?P<sha>[0-9a-f]{40})")


def _uses_line(ref: str) -> re.Pattern:
    """The one source-line form a pinned ``uses`` may take: the key (quoted
    or not), the ref (quoted or not), then ``# vX.Y.Z`` and nothing else."""
    return re.compile(
        r"^\s*(?:-\s+)?(?P<q>[\"']?)uses(?P=q)\s*:\s*(?P<r>[\"']?)" + re.escape(ref)
        + r"(?P=r)\s+#\s*(?P<version>v\d+\.\d+\.\d+)\s*$")


def _workflow_problems(texts: dict[str, str]) -> list[str]:
    problems: list[str] = []
    pins: dict[str, set[tuple[str, str]]] = collections.defaultdict(set)
    where: dict[str, list[str]] = collections.defaultdict(list)
    for name, text in texts.items():
        try:
            doc = yaml.load(text, Loader=_StrictLoader)
        except yaml.YAMLError as e:
            problems.append(f"{name}: does not parse: {e}")
            continue
        sites, shape = _uses_sites(name, doc)
        problems += shape
        lines = text.splitlines()

        # Pinned to a SHA, and the version comment on the line that says so.
        count = collections.Counter()
        for ref, _step in sites:
            if not isinstance(ref, str):
                problems.append(f"{name}: `uses: {ref!r}` is not a string")
                continue
            if ref.startswith("./"):
                continue  # a local action or workflow is the checked-out code itself
            m = _SHA_REF.fullmatch(ref)
            if not m:
                problems.append(f"{name}: `uses: {ref}` is not pinned to a full commit SHA")
                continue
            count[ref] += 1
        for ref, n in count.items():
            action = _SHA_REF.fullmatch(ref).group("action")
            pattern = _uses_line(ref)
            containing = [ln for ln in lines if ref in ln and not ln.lstrip().startswith("#")]
            versions = [pattern.match(ln) for ln in containing]
            if len(containing) != n or not all(versions):
                problems.append(
                    f"{name}: `uses: {ref}` must sit on its own `uses: <ref> # vX.Y.Z` line, "
                    f"once per use ({n} parsed, {sum(map(bool, versions))} such lines)")
                continue
            for v in versions:
                pins[action].add((v.group("version"), _SHA_REF.fullmatch(ref).group("sha")))
                where[action].append(name)

        # Checkout leaves no token behind, as the parsed value says.
        for ref, step in sites:
            if step is None or not isinstance(ref, str) or not ref.startswith("actions/checkout@"):
                continue
            with_ = step.get("with")
            value = with_.get("persist-credentials") if isinstance(with_, dict) else None
            if value not in (False, "false"):
                problems.append(f"{name}: checkout step {step.get('name', ref)!r} does not set "
                                f"persist-credentials: false (parsed value {value!r})")

        # No expression in a script body at all.
        if isinstance(doc, dict):
            for job_id, i, step in _steps(doc):
                body = step.get("run")
                if body is None:
                    continue
                if not isinstance(body, str):
                    problems.append(f"{name}: {job_id} step {i} has a non-string run:")
                elif "${{" in body:
                    problems.append(
                        f"{name}: {job_id} step {step.get('name', i)!r} has ${{{{ }}}} in its "
                        f"run: body; pass the value through env: and quote the variable")

    for action, pairs in pins.items():
        if len(pairs) > 1:
            problems.append(f"{action} is pinned {len(pairs)} ways across "
                            f"{sorted(set(where[action]))}: {sorted(pairs)}; use one version and SHA")
    return problems


def test_workflows_are_pinned_keep_no_token_and_splice_nothing_into_scripts():
    problems = _workflow_problems(_workflow_texts())
    assert not problems, "\n".join(problems)


def test_the_check_sees_every_workflow_job_and_checkout():
    """Guards the guard: the parse walked real content, not an empty tree."""
    texts = _workflow_texts()
    checkouts = runs = 0
    for text in texts.values():
        doc = yaml.load(text, Loader=_StrictLoader)
        sites, _ = _uses_sites("x", doc)
        checkouts += sum(1 for ref, s in sites if s is not None
                         and str(ref).startswith("actions/checkout@"))
        runs += sum(1 for *_, s in _steps(doc) if "run" in s)
    assert checkouts >= len(texts)
    assert runs >= 20


# ── uv bootstrap ─────────────────────────────────────────────────────────────

#: Every way to name astral's uv installer: astral.sh/uv/[<anything>/]install.*,
#: the GitHub release copy (uv-installer.sh / .ps1) and any URL under
#: astral-sh/uv/releases/.
_ANY_UV_INSTALLER = re.compile(
    r"astral\.sh/uv/[^\s'\"]*install\.(?:sh|ps1)"
    r"|astral-sh/uv/releases/[^\s'\"]*"
    r"|uv-installer\.(?:sh|ps1)")
_VERSIONED_UV_INSTALLER = re.compile(r"astral\.sh/uv/(\d+\.\d+\.\d+)/install\.(?:sh|ps1)")

#: Where uv is bootstrapped today, and how many times. A site that loses its
#: installer line, or swaps it for another URL, fails here; a new site has to
#: be added (and is checked like the rest).
_UV_BOOTSTRAP_SITES = {
    "install.sh": 1,
    "install.ps1": 1,
    "scripts/dev.py": 2,
    ".github/workflows/backend-test.yml": 4,
    ".github/workflows/browser-e2e.yml": 1,
}


def _dev_py_uv_version() -> str:
    found = re.findall(r'^UV_BOOTSTRAP_VERSION = "(\d+\.\d+\.\d+)"$', _read("scripts/dev.py"), re.M)
    assert len(found) == 1, "scripts/dev.py must define UV_BOOTSTRAP_VERSION once"
    return found[0]


def _uv_sources() -> dict[str, str]:
    """Everything that runs on a user's machine or in CI and could fetch uv."""
    rels = ["install.sh", "install.ps1", "cdui", "cdui.cmd", "Makefile"]
    rels += [str(p.relative_to(_REPO_ROOT).as_posix()) for p in _WORKFLOWS]
    rels += [str(p.relative_to(_REPO_ROOT).as_posix())
             for p in sorted((_REPO_ROOT / "scripts").rglob("*"))
             if p.is_file() and p.suffix in {".py", ".sh", ".ps1", ".cmd", ".bat", ""}]
    return {rel: _read(rel) for rel in rels if (_REPO_ROOT / rel).is_file()}


def _uv_problems(sources: dict[str, str], want: str) -> list[str]:
    problems = []
    found: dict[str, int] = {}
    for rel, text in sources.items():
        if rel == "scripts/dev.py":
            # dev.py builds the URL from its own constant.
            text = text.replace("{UV_BOOTSTRAP_VERSION}", want)
        n = 0
        for m in _ANY_UV_INSTALLER.finditer(text):
            v = _VERSIONED_UV_INSTALLER.fullmatch(m.group(0))
            if v is None:
                problems.append(f"{rel}: `{m.group(0)}` is not the versioned astral.sh/uv/"
                                f"{want}/install.* installer")
            elif v.group(1) != want:
                problems.append(f"{rel}: installs uv {v.group(1)}, scripts/dev.py pins {want}")
            else:
                n += 1
        found[rel] = n
    for rel, n in _UV_BOOTSTRAP_SITES.items():
        if found.get(rel, 0) != n:
            problems.append(f"{rel}: expected {n} pinned uv installer line(s), found "
                            f"{found.get(rel, 0)}; a bootstrap site moved or was replaced")
    return problems


def test_uv_installer_is_versioned_everywhere_and_present_where_expected():
    problems = _uv_problems(_uv_sources(), _dev_py_uv_version())
    assert not problems, "\n".join(problems)


def test_dev_py_bootstrap_uses_the_pinned_installer():
    text = _read("scripts/dev.py")
    assert "astral.sh/uv/install." not in text
    assert text.count("astral.sh/uv/{UV_BOOTSTRAP_VERSION}/install.") == 2


def test_setup_uv_action_pins_the_same_version():
    want = _dev_py_uv_version()
    doc = yaml.load(_read(".github/workflows/backend-test.yml"), Loader=_StrictLoader)
    versions = [str((step.get("with") or {}).get("version"))
                for *_, step in _steps(doc)
                if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")]
    assert versions == [want]


# ── the tag a workflow writes to $GITHUB_OUTPUT ─────────────────────────────


def _step_run(workflow: str, job: str, step_id: str) -> str:
    doc = yaml.load(_read(f".github/workflows/{workflow}"), Loader=_StrictLoader)
    steps = [s for s in doc["jobs"][job]["steps"] if s.get("id") == step_id]
    assert len(steps) == 1, f"{workflow}: no single step {step_id!r} in job {job!r}"
    return steps[0]["run"]


_HOSTILE_TAGS = ["3.5.0\ntag=main", "3.5.0\n", "1.0.0$(touch x)", "--upload-pack=x", "1.0.0&calc"]


def _bash():
    exe = shutil.which("bash")
    if exe is None:
        return None
    try:
        ok = subprocess.run([exe, "-c", "exit 0"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return None
    return exe if ok else None


@pytest.mark.parametrize("workflow, job, step_id, env", [
    pytest.param("install-check.yml", "install-sh", "tag",
                 {"EVENT": "workflow_dispatch", "REL_TAG": ""}, id="install-check"),
    pytest.param("release-build.yml", "build-frontend-dist", "resolve",
                 {"EVENT": "workflow_dispatch", "REL_TAG": "", "REF_NAME": ""}, id="release-build"),
])
@pytest.mark.parametrize("tag", _HOSTILE_TAGS)
def test_workflow_refuses_a_hostile_tag_before_writing_github_output(
        tmp_path, workflow, job, step_id, env, tag):
    """$GITHUB_OUTPUT holds one name=value per line: a newline in an input
    would add an output of the caller's choosing. The step must fail and
    write nothing."""
    bash = _bash()
    if bash is None:
        pytest.skip("no working bash here")
    out = tmp_path / "github_output"
    out.write_bytes(b"")
    proc = subprocess.run(
        [bash, "-e", "-s"], input=_step_run(workflow, job, step_id).encode(),
        env={**os.environ, **env, "INPUT_TAG": tag, "GITHUB_OUTPUT": out.as_posix()},
        capture_output=True, timeout=60)
    assert proc.returncode != 0, proc.stdout
    assert out.read_bytes() == b""


@pytest.mark.parametrize("workflow, job, step_id, want", [
    pytest.param("install-check.yml", "install-sh", "tag", b"tag=3.5.0\n", id="install-check"),
    pytest.param("release-build.yml", "build-frontend-dist", "resolve",
                 b"ref=refs/tags/3.5.0\ntag=3.5.0\nprerelease=false\n", id="release-build"),
])
def test_workflow_writes_a_good_tag(tmp_path, workflow, job, step_id, want):
    bash = _bash()
    if bash is None:
        pytest.skip("no working bash here")
    out = tmp_path / "github_output"
    out.write_bytes(b"")
    env = {**os.environ, "EVENT": "workflow_dispatch", "REL_TAG": "", "REF_NAME": "",
           "INPUT_TAG": "3.5.0", "GITHUB_OUTPUT": out.as_posix()}
    proc = subprocess.run([bash, "-e", "-s"], input=_step_run(workflow, job, step_id).encode(),
                          env=env, capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert out.read_bytes() == want


def test_install_check_validates_the_tag_in_its_powershell_step_too():
    """No PowerShell is needed to see the same rule, anchored with \\A and \\z
    (in .NET, ``$`` also matches before a final newline), guards the write."""
    body = _step_run("install-check.yml", "install-ps1", "tag")
    check = body.index(r"-cnotmatch '\A[A-Za-z0-9][A-Za-z0-9._+-]*\z'")
    assert check < body.index("GITHUB_OUTPUT")
    assert "exit 1" in body[check:body.index("GITHUB_OUTPUT")]


def test_release_build_checks_out_the_tag_ref_not_a_bare_name():
    """Given a bare name, actions/checkout takes a branch of that name over
    the tag; refs/tags/<tag> cannot be a branch."""
    doc = yaml.load(_read(".github/workflows/release-build.yml"), Loader=_StrictLoader)
    refs = [(s.get("with") or {}).get("ref") for *_, s in _steps(doc)
            if str(s.get("uses", "")).startswith("actions/checkout@")]
    assert refs == ["${{ steps.resolve.outputs.ref || github.ref }}"]


# ── the checks above catch what they are meant to ───────────────────────────
#
# Each mutation is one of the fourteen deliberate regressions from the second
# review of this file (its mutation table): the old regex scan caught four.
# Each is applied to a copy of the real sources and must produce the named
# complaint -- a parse error or an unrelated complaint does not count.

_CHECKOUT = "actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803 # v6.1.0"
_IC = "install-check.yml"
_IC_RESOLVE = '''        run: |
          if [[ "$EVENT" == "release" ]]; then
            tag="$REL_TAG"
'''


def _swap(old: str, new: str):
    def apply(text: str) -> str:
        assert old in text, f"mutation anchor not found: {old!r}"
        return text.replace(old, new, 1)
    return apply


_WORKFLOW_MUTATIONS = {
    "floating-tag": (_IC, _swap(_CHECKOUT, "actions/checkout@v6"),
                     "is not pinned to a full commit SHA"),
    "quoted-uses-key": (_IC, _swap("- uses: " + _CHECKOUT, '- "uses": actions/checkout@v6'),
                        "is not pinned to a full commit SHA"),
    "conflicting-sha-same-version": (
        _IC, _swap(_CHECKOUT, "actions/checkout@" + "a" * 40 + " # v6.1.0"), "pinned 2 ways"),
    "wrong-version-comment": (
        _IC, _swap(_CHECKOUT, "actions/checkout@" + "b" * 40 + " # v999.0.0"), "pinned 2 ways"),
    "persist-credentials-removed": (
        _IC, _swap("        with:\n          persist-credentials: false\n", ""),
        "persist-credentials: false (parsed value None)"),
    "persist-credentials-commented-out": (
        _IC, _swap("          persist-credentials: false\n",
                   "          # persist-credentials: false\n          fetch-depth: 1\n"),
        "persist-credentials: false (parsed value None)"),
    "direct-event-interpolation": (
        _IC, _swap(_IC_RESOLVE, _IC_RESOLVE.replace('"$REL_TAG"', '"${{ github.event.release.tag_name }}"')),
        "in its run: body"),
    "format-wrapper": (
        _IC, _swap(_IC_RESOLVE, _IC_RESOLVE.replace('"$REL_TAG"', "\"${{ format('{0}', inputs.release_tag) }}\"")),
        "in its run: body"),
    "bracket-notation": (
        _IC, _swap(_IC_RESOLVE, _IC_RESOLVE.replace('"$REL_TAG"', "\"${{ github['event'].release.tag_name }}\"")),
        "in its run: body"),
    "block-indentation-indicator": (
        _IC, _swap(_IC_RESOLVE, _IC_RESOLVE.replace("run: |", "run: |2").replace(
            '"$REL_TAG"', '"${{ github.event.release.tag_name }}"')),
        "in its run: body"),
    "renamed-step-output": (
        "release-build.yml",
        _swap('run: python3 scripts/check_changelog.py --tag "$TAG"',
              'run: python3 scripts/check_changelog.py --tag "${{ steps.resolve.outputs.release_tag }}"'),
        "in its run: body"),
}

_UV_MUTATIONS = {
    "uv-url-version-removed": (".github/workflows/backend-test.yml",
                               _swap("astral.sh/uv/0.13.8/install.sh", "astral.sh/uv/install.sh"),
                               "is not the versioned"),
    "uv-alternate-unpinned-url": (
        ".github/workflows/backend-test.yml",
        _swap("https://astral.sh/uv/0.13.8/install.sh",
              "https://github.com/astral-sh/uv/releases/latest/download/uv-installer.sh"),
        "is not the versioned"),
    "uv-installer-removed": ("install.sh",
                             _swap("  curl -LsSf https://astral.sh/uv/0.13.8/install.sh | sh\n", "  :\n"),
                             "expected 1 pinned uv installer line(s), found 0"),
}


def test_mutation_table_is_the_reviewers_fourteen():
    assert len(_WORKFLOW_MUTATIONS) + len(_UV_MUTATIONS) == 14


@pytest.mark.parametrize("name", list(_WORKFLOW_MUTATIONS))
def test_workflow_check_catches(name):
    target, mutate, complaint = _WORKFLOW_MUTATIONS[name]
    texts = _workflow_texts()
    assert not _workflow_problems(texts)
    texts[target] = mutate(texts[target])
    problems = _workflow_problems(texts)
    assert any(complaint in p for p in problems), problems
    assert not any("does not parse" in p for p in problems), problems


@pytest.mark.parametrize("name", list(_UV_MUTATIONS))
def test_uv_check_catches(name):
    target, mutate, complaint = _UV_MUTATIONS[name]
    sources, want = _uv_sources(), _dev_py_uv_version()
    assert not _uv_problems(sources, want)
    sources[target] = mutate(sources[target])
    problems = _uv_problems(sources, want)
    assert any(complaint in p for p in problems), problems


def test_workflow_check_reads_yaml_extension_files():
    texts = _workflow_texts()
    texts["extra.yaml"] = (
        "on: push\njobs:\n  j:\n    runs-on: ubuntu-latest\n    steps:\n"
        "      - uses: actions/checkout@v6\n")
    assert any("extra.yaml" in p for p in _workflow_problems(texts))
    assert {p.suffix for p in _WORKFLOWS} <= {".yml", ".yaml"}
    assert _WORKFLOWS == sorted(p for p in _WORKFLOW_DIR.iterdir() if p.suffix in {".yml", ".yaml"})


def test_workflow_check_rejects_a_duplicate_key():
    texts = {"dup.yml": (
        "on: push\njobs:\n  j:\n    runs-on: ubuntu-latest\n    steps:\n"
        "      - uses: " + _CHECKOUT + "\n        with:\n"
        "          persist-credentials: false\n          persist-credentials: true\n")}
    assert any("duplicate key" in p for p in _workflow_problems(texts))


def test_workflow_check_covers_reusable_workflow_jobs():
    texts = {"reuse.yml": "on: push\njobs:\n  j:\n    uses: org/repo/.github/workflows/x.yml@main\n"}
    assert any("not pinned" in p for p in _workflow_problems(texts))
