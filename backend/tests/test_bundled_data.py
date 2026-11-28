"""Everything the install bundles under ``backend/data`` is found in project
mode (round 6, H0b).

H0 fixed ``data/samples/``. Running every example in both modes on 3.4.0
found two more: ``ImageReader``'s ``test_digit.png`` (Diffusion/Forward-
Process failed in a project) and ``Dataset``'s MNIST (project mode always
used ``<project>/assets/data``, so the first quick-start example needed a
network download on a fresh install). The rule is H0's: the project's copy
wins, else the bundled one read in place, else today's behaviour.

The data-driven test reads the list of bundled files from the checked-in
manifest (``backend/data/bundled-files.txt``), which a second test keeps
equal to ``git ls-files backend/data`` wherever git is available, so it also
runs from a packaged install. For every bundled file an example references --
by its path, its file name, a folder it is in, or a dataset name -- the
referencing node's own resolver must read that file in project mode. No file
name is listed here.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import shutil
import socket
import subprocess
from pathlib import Path, PurePosixPath

import pytest

from app.config import settings
from app.core import projects
from app.core.data_paths import (
    bundled_data_dir,
    bundled_dataset_names,
    bundled_files,
    bundled_image,
)
from app.core.graph_engine import execute_graph
from app.core.project import scaffold_project
from app.nodes.data.csv_reader_node import CSVReaderNode
from app.nodes.data.dataset_node import DatasetNode
from app.nodes.io.image_reader_node import ImageReaderNode
from app.nodes.llm.document_loader_node import _resolve_document_path
from app.nodes.llm.text_corpus_dataset_node import _resolve_corpus_path
from tests._example_graphs import graph_nodes

_BACKEND = Path(__file__).resolve().parents[1]
_REPO = _BACKEND.parent


def _files_under(path: Path) -> set[Path]:
    if path.is_file():
        return {path}
    if path.is_dir():
        return {p for p in path.rglob("*") if p.is_file()}
    return set()


def _dataset_files(params: dict) -> set[Path]:
    name = str(params.get("name", "MNIST"))
    split = str(params.get("split", "train"))
    root, _ = DatasetNode._dataset_root(str(params.get("data_dir", "./data")), name, split)
    return set().union(*(_files_under(p) for p in DatasetNode._owned_paths(name, split, root) or []))


#: What each reader node reads for its params, by node type. A node type that
#: references a bundled file and is missing here fails the test -- add it.
READS = {
    "CSVReader": lambda p: _files_under(CSVReaderNode._resolve_path(str(p.get("path", "")))),
    "DocumentLoader": lambda p: _files_under(
        _resolve_document_path(str(p.get("directory", "")), kind="directory")),
    "TextCorpusDataset": lambda p: _files_under(_resolve_corpus_path(str(p.get("local_path", "")))),
    "ImageReader": lambda p: _files_under(ImageReaderNode._resolve_path(str(p.get("path", "")))),
    "Dataset": _dataset_files,
}

#: Path parts too generic to count as a reference on their own.
_GENERIC = {"data", "raw", "samples", "images"}


def _references(bundled: str) -> set[str]:
    """The parameter values that point at *bundled* (``data/...``)."""
    path = PurePosixPath(bundled)
    refs = {bundled, path.name}
    refs |= {str(parent) for parent in path.parents if str(parent) not in (".", "data")}
    refs |= {part for part in path.parts[1:-1] if part not in _GENERIC}
    return refs


def _example_nodes():
    for graph_path in sorted([*_REPO.glob("examples/**/graph.json"),
                              *_REPO.glob("plugins/*/examples/**/graph.json")]):
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        for node in graph_nodes(graph):
            node_type = node.get("type")
            params = (node.get("data") or {}).get("params") or {}
            yield graph_path.relative_to(_REPO).as_posix(), node_type, params
            # A preset card carries its inner nodes' params (TrainCNN-MNIST's
            # Training Pipeline holds its Dataset): read them as nodes too.
            for inner_id, inner in ((node.get("data") or {}).get("internalParams") or {}).items():
                if inner_id == "dataset":
                    yield graph_path.relative_to(_REPO).as_posix(), "Dataset", inner


def _referenced() -> list[tuple[str, str, str, dict]]:
    """(bundled file, graph, node type, params) for every reference."""
    out = []
    files = [f for f in bundled_files() if f != "data/bundled-files.txt"]
    nodes = list(_example_nodes())
    for bundled in files:
        refs = _references(bundled)
        for graph, node_type, params in nodes:
            if any(isinstance(v, str) and v.strip().replace("\\", "/").removeprefix("./") in refs
                   for v in params.values()):
                out.append((bundled, graph, node_type, params))
    return out


REFERENCED = _referenced()


# ── the manifest ─────────────────────────────────────────────────────────

def test_the_manifest_lists_what_git_tracks():
    if shutil.which("git") is None:
        pytest.skip("no git: the manifest is the list")
    proc = subprocess.run(["git", "-C", str(_REPO), "ls-files", "backend/data"],
                          capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        pytest.skip("not a git checkout")
    tracked = {line[len("backend/"):] for line in proc.stdout.split()
               if not line.endswith(".gitkeep")}
    tracked.add("data/bundled-files.txt")  # the manifest lists itself
    assert set(bundled_files()) == tracked, (
        "backend/data/bundled-files.txt is out of date; regenerate it from "
        "`git ls-files backend/data`")


def test_every_manifest_entry_is_on_disk():
    assert bundled_files()
    for entry in bundled_files():
        assert (_BACKEND / entry).is_file(), entry


def test_examples_do_reference_bundled_data():
    """Guards the parametrisation against collecting nothing."""
    kinds = {node_type for _, _, node_type, _ in REFERENCED}
    assert {"CSVReader", "ImageReader", "Dataset"} <= kinds


def test_every_referencing_node_has_a_reader_here():
    missing = {node_type for _, _, node_type, _ in REFERENCED} - READS.keys()
    assert not missing, f"add these node types to READS: {sorted(missing)}"


# ── project mode reads the bundled file ──────────────────────────────────

@pytest.fixture
def open_project(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    root = tmp_path / "proj"
    root.mkdir()
    scaffold_project(root, "Bundled data test")
    projects.activate(root)
    return settings.PROJECT_DIR


@pytest.mark.parametrize(
    "bundled,graph,node_type,params", REFERENCED,
    ids=[f"{b}<-{g}:{t}" for b, g, t, _ in REFERENCED])
def test_a_referenced_bundled_file_is_read_in_project_mode(bundled, graph, node_type, params,
                                                           open_project):
    reads = READS[node_type](params)
    assert _BACKEND / bundled in reads, f"{graph}: {node_type} {params} reads {sorted(reads)[:3]}"


# ── the rule, both halves ────────────────────────────────────────────────

def test_the_projects_own_image_wins(open_project):
    own = settings.IMAGES_DIR / "test_digit.png"
    own.parent.mkdir(parents=True, exist_ok=True)
    own.write_bytes(b"\x89PNG mine")
    assert ImageReaderNode._resolve_path("test_digit.png") == own


def test_only_shipped_images_count_as_bundled(open_project, tmp_path, monkeypatch):
    # In flat mode backend/data/images is also the upload store: an upload
    # there must not turn up in a project as if it were bundled.
    assert bundled_image("test_digit.png") == bundled_data_dir() / "images" / "test_digit.png"
    assert bundled_image("someone-uploaded.png") is None
    assert bundled_image("../files/x.png") is None


def test_the_projects_own_mnist_wins(open_project):
    raw = settings.PROJECT_DIR / "assets" / "data" / "MNIST" / "raw"
    raw.mkdir(parents=True)
    (raw / "x").write_bytes(b"1")
    root, bundled = DatasetNode._dataset_root("./data", "MNIST", "train")
    assert (Path(root), bundled) == (settings.PROJECT_DIR / "assets" / "data", False)


def test_a_dataset_the_install_does_not_bundle_downloads_into_the_project(open_project):
    assert "CIFAR10" not in bundled_dataset_names()
    root, bundled = DatasetNode._dataset_root("./data", "CIFAR10", "train")
    assert (Path(root), bundled) == (settings.PROJECT_DIR / "assets" / "data", False)


def test_an_absolute_data_dir_is_honoured(open_project, tmp_path):
    root, bundled = DatasetNode._dataset_root(str(tmp_path / "elsewhere"), "MNIST", "train")
    assert (root, bundled) == (str(tmp_path / "elsewhere"), False)


def test_the_bundled_mnist_is_loaded_without_download(open_project, monkeypatch):
    from torchvision import datasets

    seen = {}
    real = datasets.MNIST.__init__

    def spy(self, root, *args, **kwargs):
        seen.update(root=str(root), download=kwargs.get("download"))
        real(self, root, *args, **kwargs)
    monkeypatch.setattr(datasets.MNIST, "__init__", spy)
    out = DatasetNode().execute({}, {"name": "MNIST", "split": "test", "data_dir": "./data"})
    assert seen == {"root": str(bundled_data_dir()), "download": False}
    assert len(out["dataset"]) == 10000


# ── Train CNN on MNIST, project mode, offline ────────────────────────────

def _is_loopback(family: int, address) -> bool:
    """AF_UNIX, or an IP literal in 127.0.0.0/8 or ::1. A host name is not
    resolved here, so ``localhost`` counts as the network: nothing in this
    process has a reason to dial a name."""
    if family == getattr(socket, "AF_UNIX", object()):
        return True
    host = address[0] if isinstance(address, tuple) and address else address
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


def _block_network(monkeypatch) -> None:
    """Refuse every connection that leaves this machine.

    Loopback is let through: on Windows asyncio's ProactorEventLoop makes its
    self-pipe from a socket pair connected over 127.0.0.1, and CI's Windows
    job failed on exactly that, with no download in sight.
    """
    def refused(where):
        raise AssertionError(f"network access attempted: {where}")

    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_create = socket.create_connection

    def connect(self, address):
        if not _is_loopback(self.family, address):
            refused(address)
        return real_connect(self, address)

    def connect_ex(self, address):
        if not _is_loopback(self.family, address):
            refused(address)
        return real_connect_ex(self, address)

    def create_connection(address, *args, **kwargs):
        if not _is_loopback(socket.AF_INET, address):
            refused(address)
        return real_create(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    import torchvision.datasets.utils as tv_utils
    monkeypatch.setattr(tv_utils, "download_url", lambda *a, **k: refused(("download_url", *a[:1])))


def test_the_network_block_lets_loopback_through_and_nothing_else(monkeypatch):
    _block_network(monkeypatch)
    # Loopback: a real socket pair over 127.0.0.1, as asyncio makes on Windows.
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client.connect(server.getsockname())
    finally:
        client.close()
        server.close()
    for loopback in (("127.0.0.1", 1), ("127.8.9.10", 1), ("::1", 1, 0, 0)):
        assert _is_loopback(socket.AF_INET, loopback)
    if hasattr(socket, "AF_UNIX"):
        assert _is_loopback(socket.AF_UNIX, "/tmp/x.sock")
    # Everything else is refused before a packet goes out.
    for address in (("93.184.216.34", 443), ("10.0.0.1", 80), ("localhost", 80),
                    ("2001:db8::1", 443, 0, 0)):
        family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            with pytest.raises(AssertionError, match="network access attempted"):
                sock.connect(address)
            with pytest.raises(AssertionError, match="network access attempted"):
                sock.connect_ex(address)
        finally:
            sock.close()
    with pytest.raises(AssertionError, match="network access attempted"):
        socket.create_connection(("example.com", 443))
    import torchvision.datasets.utils as tv_utils
    with pytest.raises(AssertionError, match="download_url"):
        tv_utils.download_url("https://example.com/x", "/tmp")


def test_train_cnn_on_mnist_runs_offline_in_project_mode(open_project, monkeypatch):
    from app.core.execution_context import ExecutionContext

    _block_network(monkeypatch)

    graph = json.loads((_REPO / "examples" / "Usage_Example" / "CNN-MNIST" / "TrainCNN-MNIST"
                        / "graph.json").read_text(encoding="utf-8"))
    for node in graph["nodes"]:
        data = node.get("data") or {}
        inner = data.get("internalParams") or {}
        if "train_loop" in inner:
            inner["train_loop"].update(epochs=1, max_steps=2, device="cpu")
            inner["dataloader"].update(batch_size=8, num_workers=0)
        params = data.get("params") or {}
        if node.get("type") in ("EvaluateModel", "Inference"):
            params.update(device="cpu")
        if node.get("type") == "EvaluateModel":
            params.update(batch_size=1000)
    results = asyncio.run(execute_graph(
        graph["nodes"], graph["edges"], error_mode="fail_fast",
        subgraphs=graph.get("subgraphs"),
        context=ExecutionContext(device="cpu", seed=(graph.get("settings") or {}).get("seed", 0))))
    assert 0.0 <= results["eval"]["accuracy"] <= 1.0
    # Nothing was downloaded into the project, and nothing written into the install.
    assert not (settings.PROJECT_DIR / "assets" / "data" / "MNIST").exists()
