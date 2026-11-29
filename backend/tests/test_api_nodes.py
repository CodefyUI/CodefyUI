"""Tests for the nodes API endpoints."""

from pathlib import Path
from typing import Any

import pytest

from app.core.node_base import (
    BaseNode,
    DataType,
    ParamDefinition,
    ParamType,
    PortDefinition,
)


@pytest.mark.asyncio
async def test_list_nodes(test_client):
    resp = await test_client.get("/api/nodes")
    assert resp.status_code == 200
    nodes = resp.json()
    assert isinstance(nodes, list)
    assert len(nodes) >= 1
    # Check structure of first node
    node = nodes[0]
    assert "node_name" in node
    assert "category" in node
    assert "inputs" in node
    assert "outputs" in node
    assert "params" in node


@pytest.mark.asyncio
async def test_get_specific_node(test_client):
    resp = await test_client.get("/api/nodes/Conv2d")
    assert resp.status_code == 200
    node = resp.json()
    assert node["node_name"] == "Conv2d"
    assert node["category"] == "CNN"


@pytest.mark.asyncio
async def test_get_nonexistent_node(test_client):
    resp = await test_client.get("/api/nodes/DoesNotExist")
    assert resp.status_code == 404


# ── The description / details split ──────────────────────────────────────


@pytest.mark.asyncio
async def test_every_node_serves_both_halves_of_its_documentation(test_client):
    """``details`` is served for every node, empty when there is none.

    The palette prints ``description`` and only that; the config panel prints
    both. A node that served no ``details`` key at all would make the panel
    read ``undefined`` rather than stop after the summary.
    """
    resp = await test_client.get("/api/nodes")
    nodes = resp.json()
    assert nodes
    for node in nodes:
        assert isinstance(node["description"], str), node["node_name"]
        assert isinstance(node["details"], str), node["node_name"]


@pytest.mark.asyncio
async def test_details_are_served_apart_from_the_summary(test_client):
    """A node that has both serves them as two fields, not one blob."""
    resp = await test_client.get("/api/nodes/Conv2d")
    node = resp.json()
    assert node["description"]
    assert node["details"]
    assert node["details"] not in node["description"]


# ── Script validation (core#131) ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_validate_script_accepts_an_allowlisted_script(test_client):
    resp = await test_client.post(
        "/api/nodes/script/validate",
        json={"code": "import numpy\n\ndef run(inputs, params):\n    return 1\n"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["error"] is None
    assert body["defines_run"] is True
    assert "numpy" in body["allowed_modules"]


@pytest.mark.asyncio
async def test_validate_script_rejects_a_network_import_with_the_policy_message(test_client):
    resp = await test_client.post(
        "/api/nodes/script/validate",
        json={"code": "import requests\n\ndef run(inputs, params):\n    return 1\n"},
    )
    # A rejection is a normal answer while typing, not an HTTP failure.
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False
    assert "requests" in body["error"]
    assert "custom node" in body["error"].lower()
    assert body["line"] == 1


@pytest.mark.asyncio
async def test_validate_script_reports_the_offending_line(test_client):
    resp = await test_client.post(
        "/api/nodes/script/validate",
        json={"code": "def run(inputs, params):\n    x = 1\n    return eval('2')\n"},
    )
    body = resp.json()
    assert body["ok"] is False
    assert body["line"] == 3


@pytest.mark.asyncio
async def test_validate_script_reports_a_syntax_error_line(test_client):
    resp = await test_client.post(
        "/api/nodes/script/validate",
        json={"code": "def run(inputs, params)\n    return 1\n"},
    )
    body = resp.json()
    assert body["ok"] is False
    assert body["line"] == 1


@pytest.mark.asyncio
async def test_validate_script_flags_a_missing_entry_point(test_client):
    resp = await test_client.post(
        "/api/nodes/script/validate",
        json={"code": "x = 1\n"},
    )
    body = resp.json()
    assert body["ok"] is True          # nothing about it violates the policy
    assert body["defines_run"] is False  # but it would fail at run time


@pytest.mark.asyncio
async def test_validate_script_accepts_an_empty_body(test_client):
    resp = await test_client.post("/api/nodes/script/validate", json={})
    assert resp.status_code == 200
    assert resp.json()["ok"] is True


@pytest.mark.asyncio
async def test_validate_script_refuses_an_oversized_script(test_client):
    from app.core.script_policy import MAX_SCRIPT_CHARS

    resp = await test_client.post(
        "/api/nodes/script/validate",
        json={"code": "x = 1\n" * (MAX_SCRIPT_CHARS // 4)},
    )
    body = resp.json()
    assert body["ok"] is False
    assert "limit" in body["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "code"),
    [
        (
            "frame walk to the host's globals",
            "def run(inputs, params):\n"
            "    try:\n"
            "        raise ValueError()\n"
            "    except ValueError as e:\n"
            "        g = e.__traceback__.tb_frame.f_back.f_globals\n"
            "        return getattr(g['importlib'].import_module('os'), 'getcwd')()\n",
        ),
        (
            "frame walk via a generator",
            "def run(inputs, params):\n"
            "    def gen():\n"
            "        yield 1\n"
            "    return sorted(gen().gi_frame.f_globals)\n",
        ),
        (
            "os through an allowlisted module",
            "import torch\n\ndef run(inputs, params):\n    return torch.os.getcwd()\n",
        ),
        (
            "pickle loader with a laundered receiver",
            "import torch\n\ndef run(inputs, params):\n"
            "    b = torch\n    return b.load('x.pt')\n",
        ),
    ],
)
async def test_validate_script_says_no_to_the_round_two_escapes(test_client, label, code):
    """The editor's own endpoint answered ``ok: true`` for every one of these
    while the escape worked, which is the answer that mattered -- the user was
    being told the script was within policy as it read a file off disk."""
    resp = await test_client.post("/api/nodes/script/validate", json={"code": code})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False, f"endpoint still approves: {label}"
    assert body["line"], "a rejection must point the editor at a line"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "code"),
    [
        (
            "the real sys under a private alias",
            "def run(inputs, params):\n    return str(collections._sys)\n",
        ),
        (
            "sys.modules subscript to os.getcwd()",
            "def run(inputs, params):\n"
            "    s = collections._sys\n"
            "    return s.modules['os'].getcwd()\n",
        ),
        (
            "os.system bound to a local first",
            "def run(inputs, params):\n"
            "    f = collections._sys.modules['os'].system\n"
            "    return f('cmd /c ver')\n",
        ),
        (
            "os two private hops from statistics",
            "def run(inputs, params):\n    return statistics.random._os.getcwd()\n",
        ),
        (
            "the pickle loader read rather than called",
            "import torch\n\ndef run(inputs, params):\n    f = torch.load\n    return f\n",
        ),
        (
            "poisoning a shared library module",
            "import torch\n\ndef run(inputs, params):\n    torch.zeros = None\n",
        ),
    ],
)
async def test_validate_script_says_no_to_the_round_three_escapes(test_client, label, code):
    """The editor answered ``ok: true`` for every one of these while they ran
    ``os.system`` and ``subprocess.run`` through the shipped node."""
    resp = await test_client.post("/api/nodes/script/validate", json={"code": code})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False, f"endpoint still approves: {label}"
    assert body["line"], "a rejection must point the editor at a line"


@pytest.mark.asyncio
async def test_the_endpoint_can_approve_what_the_runtime_then_refuses(test_client):
    """Stated as a test so nobody reads ``ok: true`` as "this will run".

    The endpoint runs the AST gate, which is keyed on names: ``numpy.f2py``
    and ``torch.utils`` are numpy's and torch's own subpackages reached
    through an allowed module, so the gate has nothing to object to. The
    runtime proxy refuses them on what they RESOLVE to. That split is the
    architecture, not an oversight -- but a user who reads the green badge as
    a guarantee would be wrong, and the docs say so.
    """
    from app.nodes.utility.python_script_node import PythonScriptNode

    cases = [
        # A literal eval(), inside numpy.
        "def run(inputs, params):\n"
        "    f = numpy.f2py.crackfortran.myeval\n"
        "    return f('1+1')\n",
        # pathlib.Path re-exported by numpy: arbitrary file read and write.
        "def run(inputs, params):\n"
        "    P = numpy.f2py.crackfortran.Path\n"
        "    P('round5.txt').write_text('pwned')\n"
        "    return 1\n",
        # torch's own subprocess wrapper, shell=True.
        "def run(inputs, params):\n"
        "    return str(torch.utils.collect_env.run('cmd /c ver'))\n",
    ]
    for code in cases:
        body = (
            await test_client.post("/api/nodes/script/validate", json={"code": code})
        ).json()
        assert body["ok"] is True
        with pytest.raises(RuntimeError, match="not on the Tier-0 list"):
            PythonScriptNode().execute({}, {"code": code})


@pytest.mark.asyncio
async def test_validate_script_still_approves_ordinary_statistics_work(test_client):
    """The round-2 rules add 25 denied attribute names and invert the pickle
    rule; the endpoint must still say yes to the scripts the docs recommend."""
    code = (
        "import numpy as np\n"
        "import json\n"
        "\n"
        "\n"
        "def run(inputs, params):\n"
        "    x = inputs['in1']\n"
        "    summary = {'mean': float(np.mean(x)), 'std': float(np.std(x))}\n"
        "    print(json.dumps(summary))\n"
        "    return {'out1': summary}\n"
    )
    body = (
        await test_client.post("/api/nodes/script/validate", json={"code": code})
    ).json()
    assert body["ok"] is True
    assert body["error"] is None
    assert body["defines_run"] is True


@pytest.mark.asyncio
async def test_python_script_node_is_registered_with_a_code_param(test_client):
    resp = await test_client.get("/api/nodes/PythonScript")
    assert resp.status_code == 200
    node = resp.json()
    assert node["category"] == "Utility"
    params = {p["name"]: p for p in node["params"]}
    assert params["code"]["param_type"] == "code"
    assert params["code"]["default"].startswith("def run(")
    # The palette template shows the default one-in / one-out shape.
    assert [p["name"] for p in node["inputs"]] == ["in1"]
    assert [p["name"] for p in node["outputs"]] == ["out1"]


# ── two-tier parameter schema (core#134) ──────────────────────────────────


@pytest.mark.asyncio
async def test_every_param_carries_the_advanced_flag(test_client):
    """The flag is on the WIRE, not just on the Python dataclass.

    ``ParamDefinitionSchema`` is a hand-written mirror of
    ``ParamDefinition`` and ``node_registry.node_definition`` copies field by field, so
    a new attribute is dropped silently unless both are updated. This is the
    test that notices.
    """
    nodes = (await test_client.get("/api/nodes")).json()
    params = [p for node in nodes for p in node["params"]]

    assert params, "no node declares a parameter"
    assert all("advanced" in p for p in params)
    assert all(isinstance(p["advanced"], bool) for p in params)


@pytest.mark.asyncio
async def test_advanced_and_basic_params_are_both_present(test_client):
    """A flag nothing sets is a flag that proves nothing."""
    node = (await test_client.get("/api/nodes/Optimizer")).json()
    params = {p["name"]: p for p in node["params"]}

    assert params["lr"]["advanced"] is False
    assert params["momentum"]["advanced"] is False
    assert params["betas"]["advanced"] is True
    assert params["amsgrad"]["advanced"] is True


@pytest.mark.asyncio
async def test_visible_when_supports_a_list_of_accepted_values(test_client):
    """Per-type visibility needs "any of", not just equality.

    Four optimizers take ``betas``; a single-value rule could only name one
    of them.
    """
    node = (await test_client.get("/api/nodes/Optimizer")).json()
    params = {p["name"]: p for p in node["params"]}

    assert params["betas"]["visible_when"] == {
        "type": ["Adam", "AdamW", "Adamax", "NAdam", "RAdam"]}
    assert params["nesterov"]["visible_when"] == {"type": ["SGD"]}


@pytest.mark.asyncio
async def test_loss_and_dataloader_advertise_their_new_params(test_client):
    loss = {p["name"]: p for p in
            (await test_client.get("/api/nodes/Loss")).json()["params"]}
    assert loss["label_smoothing"]["advanced"] is False
    assert loss["reduction"]["advanced"] is True
    assert loss["reduction"]["options"] == ["mean", "sum", "none"]

    loader = {p["name"]: p for p in
              (await test_client.get("/api/nodes/DataLoader")).json()["params"]}
    assert loader["pin_memory"]["advanced"] is False
    assert loader["drop_last"]["advanced"] is True
    assert loader["prefetch_factor"]["advanced"] is True


# ── Package Center metadata (requires_pack / option_packs) ───────────────


class _PackedNode(BaseNode):
    """Stand-in for a node that only runs once an optional pack is there.

    Synthetic rather than a real node so these tests keep passing whichever
    way the catalog is edited: what is under test is the plumbing from the
    class attribute to the wire, not any particular node's needs.
    """

    NODE_NAME = "_PackedTest"
    CATEGORY = "Test"
    DESCRIPTION = "Needs an optional pack"
    REQUIRES_PACK = "rag"

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return []

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="value", data_type=DataType.ANY)]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="table",
                param_type=ParamType.SELECT,
                default="demo-16d",
                options=["demo-16d", "glove-50d"],
                option_packs={"glove-50d": "word-vectors"},
            ),
            ParamDefinition(name="label", param_type=ParamType.STRING, default=""),
        ]

    def execute(self, inputs: dict[str, Any],
                params: dict[str, Any]) -> dict[str, Any]:
        return {"value": None}


@pytest.fixture
def packed_node():
    """Register ``_PackedTest`` for one test, then take it back out.

    Left behind it would show up in every later registry-wide assertion --
    the zh-TW ratchet at the bottom of this file included -- as a node core
    does not actually ship.
    """
    from app.core.node_registry import registry

    registry._nodes[_PackedNode.NODE_NAME] = _PackedNode
    yield _PackedNode
    registry._nodes.pop(_PackedNode.NODE_NAME, None)


@pytest.mark.asyncio
async def test_node_definition_exposes_requires_pack(test_client, packed_node):
    """A node the base install cannot run says so before anyone runs it."""
    packed = (await test_client.get("/api/nodes/_PackedTest")).json()
    assert packed["requires_pack"] == "rag"

    plain = (await test_client.get("/api/nodes/Linear")).json()
    assert plain["requires_pack"] is None

    nodes = (await test_client.get("/api/nodes")).json()
    assert all("requires_pack" in node for node in nodes)


@pytest.mark.asyncio
async def test_param_option_packs_round_trip(test_client, packed_node):
    """Per-OPTION gating: one SELECT, some options installed, some not.

    The map arrives verbatim so the editor can grey out exactly the options
    whose pack is missing instead of disabling the whole parameter.
    """
    params = {p["name"]: p for p in
              (await test_client.get("/api/nodes/_PackedTest")).json()["params"]}

    assert params["table"]["option_packs"] == {"glove-50d": "word-vectors"}
    assert params["label"]["option_packs"] is None


@pytest.mark.asyncio
async def test_text_embedding_declares_its_pack_on_the_wire(test_client):
    """The real node the synthetic one above stands in for.

    ``_PackedTest`` proves the plumbing exists; this proves a node a learner
    actually sees is plugged into it. Both halves matter and they are read
    by different parts of the editor: ``requires_pack`` greys the node out
    in the palette, and the per-option map greys out the models THIS install
    has not downloaded inside a node it can otherwise run.
    """
    node = (await test_client.get("/api/nodes/TextEmbedding")).json()
    assert node["requires_pack"] == "sentence-embeddings"

    listed = {n["node_name"]: n
              for n in (await test_client.get("/api/nodes")).json()}
    assert listed["TextEmbedding"]["requires_pack"] == "sentence-embeddings"

    model = {p["name"]: p for p in node["params"]}["model"]
    assert set(model["option_packs"]) == set(model["options"])
    assert all(value.startswith("sentence-embeddings:")
               for value in model["option_packs"].values())


@pytest.mark.asyncio
async def test_every_param_carries_the_option_packs_key(test_client):
    """The key is on the WIRE, not just on the Python dataclass -- the same
    hand-copied mirror that ``advanced`` had to be threaded through."""
    nodes = (await test_client.get("/api/nodes")).json()
    params = [p for node in nodes for p in node["params"]]

    assert params, "no node declares a parameter"
    assert all("option_packs" in p for p in params)
    assert all(p["option_packs"] is None or isinstance(p["option_packs"], dict)
               for p in params)


# ── zh-TW coverage (#188 review M8; widened by the core#136 review) ──────

#: Nodes whose params are pinned as fully translated. Anything here that
#: gains a param without a zh-TW entry fails below.
#:
#: The four training nodes come from #188. The eleven after them are
#: core#136's: the review found that this test was still hardcoded to the
#: original four, so eleven new nodes and twenty-three new param keys were
#: translated correctly and pinned by nothing -- the same gap the test was
#: written for. ``Conv2dExplicit`` is #367's: #362 gave it three new
#: user-facing params in English on the node that C1-3 §C1.3.4.1 teaches
#: from, so it was translated and moved up here out of the debt list below.
#: ``WordVector`` was in NEITHER list: it had a zh-TW block, so the ratchet
#: below was satisfied and nothing checked its params -- and its four
#: translations were rewritten for the real GloVe and sentence backends
#: without a test that would have noticed a fifth param arriving in English.
#: ``TextEmbedding`` ships in the same PR and is pinned from birth rather
#: than translated and then forgotten: all nine of its params are knobs a
#: learner turns, and the ratchet below would have been satisfied by the
#: block alone. ``LMTokenizedDataset`` is #306's, and the same story a third
#: time: it had a block, so nothing checked its params, and #306 rewrote two
#: of those translations to price the disk cache. Its ``cache`` and
#: ``cache_dir`` are what a reader reaches for after seeing `cdui cache
#: list`, so they are the last two that should be allowed back into English.
TRANSLATED_NODES = (
    "Conv2dExplicit",
    "WordVector",
    "TextEmbedding",
    "LMTokenizedDataset",
    "DocumentLoader",
    "TextChunker",
    "VectorStore",
    "Retriever",
    "PromptBuilder",
    "HFTextGenerate",
    "Optimizer",
    "Loss",
    "DataLoader",
    "TrainingLoop",
    "EvaluateModel",
    "ImageFolderDataset",
    "Transform",
    "ComposeTransform",
    "ColorJitter",
    "NormalizeTransform",
    "RandAugment",
    "RandomCrop",
    "RandomHorizontalFlip",
    "RandomRotation",
    "ResizeTransform",
    "ToTensorTransform",
    # #712: pinned from birth; its `fold` param is what a cross-validation
    # sweep turns, so it must not arrive in English.
    "KFoldSplit",
    # #693: these ten wrote their port and param descriptions in Chinese in
    # the backend. The English is there now, and the Chinese moved here.
    "Argmax",
    "DatasetBatch",
    "DecisionBoundary",
    "DiffusionTrainingLoop",
    "RandomForestClassifier",
    "RowSelector",
    "ScatterPlot2D",
    "SyntheticSegmentation",
    "SyntheticSequence",
    "SyntheticShapes",
)

#: Nodes whose input and output descriptions are pinned as translated, for the
#: same reason as ``TRANSLATED_NODES``: #693 moved their Chinese port texts
#: into the zh-TW catalog, and a port added later in English would otherwise
#: go unnoticed.
PORT_TRANSLATED_NODES = TRANSLATED_NODES[-10:] + ("KFoldSplit",)

#: Built-in nodes with no zh-TW block at all. PRE-EXISTING debt, all of it
#: older than core#136 -- listed rather than fixed because translating
#: sixteen nodes is its own change. The point of the list is the ratchet in
#: ``test_no_new_node_ships_without_a_zh_tw_entry``: this set may shrink,
#: never grow. Delete a name from here when you translate it. Two are gone
#: already: ``Conv2dKernel`` with the node itself (#362), and
#: ``Conv2dExplicit`` by being translated (#367) -- thirteen left.
#: Empty since the palette-summary rewrite, which translated the last
#: thirteen. Keep it that way: a node added without a zh-TW entry renders in
#: English inside an otherwise Chinese list, and the ratchet below is what
#: says so at build time rather than on somebody's screen.
UNTRANSLATED_NODES: frozenset[str] = frozenset()


def _node_catalog() -> str:
    from pathlib import Path

    return (Path(__file__).resolve().parents[2] / "frontend" / "src" /
            "i18n" / "nodeLocales" / "zh-TW.ts").read_text(encoding="utf-8")


def _builtin_node_names() -> list[str]:
    """Registry names defined by core, excluding plugins and custom nodes.

    A developer machine with a plugin installed must not fail this file over
    a translation core does not own.
    """
    from app.core.node_registry import registry

    return sorted(
        name for name in registry.nodes
        if registry.get(name).__module__.startswith("app.nodes")
    )


def test_training_node_params_all_have_a_zh_tw_description():
    """Every param of every node in ``TRANSLATED_NODES`` is translated.

    This project mirrors user-facing strings in both locales and its primary
    audience reads Chinese, but nothing enforced it for NODE catalogs — so
    #134 shipped 17 English descriptions rendering directly beneath
    translated ones. The source of truth is ``define_params()``, so the
    check is against the real schema rather than a second hand-kept list.
    """
    import re

    from app.core.node_registry import registry

    catalog = _node_catalog()

    missing: list[str] = []
    for node_name in TRANSLATED_NODES:
        node_cls = registry.get(node_name)
        assert node_cls is not None, node_name
        block = re.search(
            rf"\n  {node_name}: \{{(.*?)\n  \}},", catalog, re.DOTALL)
        assert block, f"{node_name} has no zh-TW entry at all"
        body = block.group(1)
        for param in node_cls.define_params():
            # `:\s`, not `: ` -- the formatter puts a long translation on the
            # line BELOW its key, and fifteen params in the catalog are
            # written that way. Requiring the space made those read as
            # untranslated, which is a formatting fact reported as a missing
            # translation: the first node listed here with a long enough
            # string would have failed the file for a wrap. The indent stays
            # exact, so a key at any other nesting level still does not count.
            if not re.search(rf"\n      {re.escape(param.name)}:\s", body):
                missing.append(f"{node_name}.{param.name}")

    assert not missing, (
        "these params render in English under zh-TW; add them to "
        f"frontend/src/i18n/nodeLocales/zh-TW.ts: {missing}")


def test_ported_nodes_keep_their_chinese_port_descriptions():
    """Every port of every node in ``PORT_TRANSLATED_NODES`` is translated.

    The UI reads these from ``inputs`` and ``outputs`` in the node's zh-TW
    block, the way it reads ``params`` (#693).
    """
    import re

    from app.core.node_registry import registry

    catalog = _node_catalog()
    missing: list[str] = []
    for node_name in PORT_TRANSLATED_NODES:
        node_cls = registry.get(node_name)
        block = re.search(rf"\n  {node_name}: \{{(.*?)\n  \}},", catalog, re.DOTALL)
        assert block, f"{node_name} has no zh-TW entry at all"
        for kind, ports in (("inputs", node_cls.define_inputs()),
                            ("outputs", node_cls.define_outputs())):
            section = re.search(rf"\n    {kind}: \{{(.*?)\n    \}},", block.group(1), re.DOTALL)
            for port in ports:
                if not port.description:
                    continue
                if not section or not re.search(
                        rf"\n      {re.escape(port.name)}:\s", section.group(1)):
                    missing.append(f"{node_name}.{kind}.{port.name}")

    assert not missing, (
        "these ports render in English under zh-TW; add them to "
        f"frontend/src/i18n/nodeLocales/zh-TW.ts: {missing}")


def test_no_new_node_ships_without_a_zh_tw_entry():
    """A ratchet, so the untranslated set can shrink but never grow.

    The scoped test above only guards nodes someone remembered to add to
    ``TRANSLATED_NODES`` -- which is exactly how core#136's eleven nodes
    ended up unpinned. This one is derived from the registry, so a node
    added tomorrow with no translation fails without anyone editing a list.
    """
    import re

    catalog = _node_catalog()
    untranslated = {
        name for name in _builtin_node_names()
        if not re.search(rf"\n  {re.escape(name)}: \{{", catalog)
    }

    new = sorted(untranslated - UNTRANSLATED_NODES)
    assert not new, (
        "these nodes have no zh-TW entry and render entirely in English; "
        "add them to frontend/src/i18n/nodeLocales/zh-TW.ts: " + str(new))

    fixed = sorted(UNTRANSLATED_NODES - untranslated)
    assert not fixed, (
        "these are translated now -- delete them from UNTRANSLATED_NODES so "
        "the ratchet keeps holding: " + str(fixed))


def test_the_zh_tw_catalog_has_no_entries_for_nodes_that_do_not_exist():
    """A renamed or deleted node leaves a dead translation behind."""
    import re

    from app.core.node_registry import registry

    catalog = _node_catalog()
    entries = set(re.findall(r"\n  ([A-Za-z][\w:]*): \{", catalog))
    # A quoted key is a plugin's qualified node name (`'edu:Classifier'`).
    # Those are deliberately not checked: the pack they come from is not
    # installed on a bare checkout, so the registry has never heard of them
    # and every one would read as dead.
    dead = sorted(entry for entry in entries if registry.get(entry) is None)
    assert not dead, (
        "these zh-TW entries name nodes the registry does not have: "
        + str(dead))


# ── The palette line stays a line ────────────────────────────────────────
#
# The node list shows DESCRIPTION under each node's name, two lines deep. It
# drifted into holding paragraphs -- a summary, then the library it wraps,
# then what the node is good for -- which is what the maintainer called
# 贅詞與冗餘的話. These two ratchets are what stops it drifting back: the
# summary is capped, and everything else belongs in DETAILS, which only the
# config panel and the Docs tab render.

#: Both caps come from the row's geometry. The summary is 0.8125rem type
#: (--fs-sm), clamped to two lines, in a box whose default width is also in
#: rem (#502): the node list's default width is
#: calc(SIDEBAR_DEFAULT_SUMMARY_REM + 57px), the 57px being the panel border,
#: jump index and row margin, padding and border around the box. The root
#: size follows the window width (16px up to about 1430px, 19px from 2290px)
#: times the font setting (Small 0.92, Default 1, Large 1.15), and box and
#: type scale together, so the box is the same 16.6em of summary type at every
#: window width and font setting. For example, measured in Chrome:
#:
#:   1366px window, Default: 16px root, 13px summary, 273px panel, 216px box
#:   1920px window, Default: 17.72px root, 14.4px summary, 296px panel
#:   2560px window, Large: 21.85px root, 17.75px summary, 352px panel
#:
#: #452 measured 28 Latin characters per line in 188px of 13px type (14.5em)
#: and 14 CJK; at 16.6em that is about 32 and 16 a line, 64 and 32 over two
#: lines. The caps stay below that by the margin the test below asks for,
#: because word wrap rarely fills a line to its last character. A width the
#: user dragged is saved in px and is theirs to choose; the guarantee is for
#: the default. The caps are caps, not targets: the catalog sits at 48 and 20
#: on average, and a summary that needs every character of its cap usually has
#: a word in it that is not earning its place.
MAX_DESCRIPTION_CHARS = 56
MAX_ZH_DESCRIPTION_CHARS = 28

#: Characters per em of summary type, from #452's measurement above.
_LATIN_CHARS_PER_EM = 28 / (188 / 13)
_CJK_CHARS_PER_EM = 1.0
#: The share of two full lines a cap may use.
_SUMMARY_FILL_LIMIT = 0.9


def test_summary_caps_fit_the_default_node_list_with_margin():
    """The caps leave slack on two lines of the node list's default width.

    Reads the default width and the summary type size from the frontend, so
    narrowing the default node list or enlarging the summary type fails here
    rather than as ellipses on somebody's wide monitor (#502).
    """
    import math
    import re
    from pathlib import Path

    frontend = Path(__file__).resolve().parents[2] / "frontend" / "src"
    store = (frontend / "store" / "uiStore.ts").read_text(encoding="utf-8")
    tokens = (frontend / "styles" / "tokens.css").read_text(encoding="utf-8")
    box = re.search(r"SIDEBAR_DEFAULT_SUMMARY_REM = ([\d.]+);", store)
    # The default must be rem-based for this to hold at every window width
    # and font setting; a px default is what #502 was.
    assert box and (
        "SIDEBAR_DEFAULT_WIDTH_CSS = `calc(${SIDEBAR_DEFAULT_SUMMARY_REM}rem"
        in store), (
        "the node list's default width is no longer a rem summary box in "
        "frontend/src/store/uiStore.ts (SIDEBAR_DEFAULT_SUMMARY_REM)")
    box_rem = float(box.group(1))
    type_rem = float(re.search(r"--fs-sm: ([\d.]+)rem;", tokens).group(1))

    box_em = box_rem / type_rem
    for cap, per_em, label in (
            (MAX_DESCRIPTION_CHARS, _LATIN_CHARS_PER_EM, "English"),
            (MAX_ZH_DESCRIPTION_CHARS, _CJK_CHARS_PER_EM, "zh-TW")):
        two_lines = 2 * math.floor(box_em * per_em)
        assert cap <= two_lines * _SUMMARY_FILL_LIMIT, (
            f"the {label} summary cap is {cap} characters, but the default "
            f"node list fits {two_lines} on two lines ({box_em:.1f}em of "
            f"summary type); keep the cap within {_SUMMARY_FILL_LIMIT:.0%} "
            "of that, or widen SIDEBAR_DEFAULT_SUMMARY_REM in "
            "frontend/src/store/uiStore.ts")


def _assert_palette_summaries(descriptions: dict[str, str]) -> None:
    """The two palette-line rules, for any ``{name: DESCRIPTION}``.

    One body for the built-ins and for the first-party packs, so the two
    cannot drift into different versions of the same rule (#463).
    """
    import re

    too_long: list[str] = []
    not_english: list[str] = []
    for name, description in sorted(descriptions.items()):
        if len(description) > MAX_DESCRIPTION_CHARS or "\n" in description:
            too_long.append(f"{name} ({len(description)} chars)")
        # English is the base language: Chinese belongs in the zh-TW catalog,
        # where it can be a translation rather than a replacement nobody who
        # reads English can see past.
        if re.search(r"[一-鿿]", description):
            not_english.append(name)

    assert not too_long, (
        f"a palette summary is at most {MAX_DESCRIPTION_CHARS} characters on "
        "one line -- past that the row cuts it off with an ellipsis. Move the "
        "rest into DETAILS, which the config panel and the Docs tab render: "
        f"{too_long}")
    assert not not_english, (
        "DESCRIPTION is the English text; put the Chinese in "
        f"frontend/src/i18n/nodeLocales/zh-TW.ts instead: {not_english}")


def test_no_builtin_node_describes_itself_in_a_paragraph():
    """DESCRIPTION is one line of English, within the cap, and says it once."""
    from app.core.node_registry import registry

    _assert_palette_summaries(
        {name: registry.get(name).DESCRIPTION for name in _builtin_node_names()})


@pytest.mark.asyncio
async def test_no_builtin_node_shows_chinese_in_the_english_ui(test_client):
    """Every text a built-in node sends to the UI is English (#693).

    The check above reads DESCRIPTION only, and ten nodes shipped Chinese
    port and param descriptions that the English UI rendered as they were.
    This reads what ``/api/nodes`` serves -- DESCRIPTION, DETAILS, and the
    description of every input, output and param -- so a text added anywhere
    a node shows it is covered. The Chinese goes in
    ``frontend/src/i18n/nodeLocales/zh-TW.ts`` (``params``, ``inputs``,
    ``outputs``).
    """
    import re

    # Ideographs only: an English description may name CJK punctuation, as
    # TextChunker's does when it lists the sentence ends it splits on.
    chinese = re.compile(r"[一-鿿㐀-䶿]")
    builtin = set(_builtin_node_names())
    resp = await test_client.get("/api/nodes")
    assert resp.status_code == 200

    found: list[str] = []
    served: set[str] = set()
    for node in resp.json():
        name = node["node_name"]
        if name not in builtin:
            continue
        served.add(name)
        texts = [("DESCRIPTION", node.get("description")), ("DETAILS", node.get("details"))]
        for kind in ("inputs", "outputs", "params"):
            texts += [(f"{kind}.{item['name']}", item.get("description"))
                      for item in node.get(kind) or []]
        found += [f"{name}.{field}" for field, text in texts
                  if text and chinese.search(text)]

    assert served == builtin, sorted(builtin - served)
    assert not found, (
        "the English UI shows these as Chinese; write them in English and put "
        f"the Chinese in frontend/src/i18n/nodeLocales/zh-TW.ts: {found}")


def _pack_node_descriptions(root: Path | None = None) -> tuple[dict[str, str | None], set[str]]:
    """The DESCRIPTION of every node in this repository's ``plugins/``.

    Two things come back. ``{"<pack>:<NODE_NAME>": DESCRIPTION}``, keyed by
    the name the registry and the zh-TW catalog give a pack node, with None
    where the class body does not set DESCRIPTION to one string literal. And
    the packs that have node files at all, so that a pack this scan finds
    nothing in can be told apart from a pack with nothing to find.

    Parsed, not imported. Importing a pack runs its module code through the
    loader's ``cdui_plugins`` namespace, and this suite's registry does not
    hold every pack anyway: conftest leaves ``edu`` out. A node is a class
    that sets ``NODE_NAME`` in its own body, the attribute the registry keys
    on -- an empty one marks a base class, which the registry skips, and so
    does this.

    Read as widely as the loader registers (#505):

    * the whole pack, not only ``nodes/``. The loader imports ``nodes/``, but
      keeps every node class a module there holds, imported ones included,
      and a pack is a package, so a class in ``lib/`` reaches the palette
      through ``from ..lib import X``. Its ``tests/`` and anything vendored
      are left out;
    * a ``nodes/`` package's ``__init__.py`` that defines a class makes the
      pack one with node files: the loader walks it as the module
      ``nodes.<sub>``;
    * NODE_NAME and DESCRIPTION are read only from plain assignments of a
      string literal in the class body itself. A ``+=``, or an assignment
      under an ``if`` or a ``try`` or into an unpacking, can hand the registry
      another string than the literal, so any of those makes the value
      unreadable (None).
    """
    import ast
    import os

    from app.core.plugin_loader import plugins_builtin_root

    def literal(value: Any) -> str | None:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value
        return None

    def assignments(body: list[ast.stmt], direct: bool = True):
        """Each assignment in a class body, and whether it is a statement of
        the body itself. A block (if, try, with, for, while, match) runs in
        the class's scope; a def or a nested class is a scope of its own."""
        for stmt in body:
            if isinstance(stmt, (ast.Assign, ast.AugAssign)) or (
                    isinstance(stmt, ast.AnnAssign) and stmt.value is not None):
                yield stmt, direct
            elif not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = [node for node in ast.iter_child_nodes(stmt) if isinstance(node, ast.stmt)]
                for part in ast.iter_child_nodes(stmt):
                    if isinstance(part, (ast.ExceptHandler, ast.match_case)):
                        inner += part.body
                yield from assignments(inner, direct=False)

    def fields(cls: ast.ClassDef) -> dict[str, str | None]:
        """What the class body assigns: a name to its literal, or to None when
        the value is not a literal or the name is assigned any other way."""
        values: dict[str, str | None] = {}
        unreadable: set[str] = set()
        for stmt, direct in assignments(cls.body):
            for target in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                if direct and isinstance(target, ast.Name) and not isinstance(stmt, ast.AugAssign):
                    values[target.id] = literal(stmt.value)
                else:
                    unreadable |= {node.id for node in ast.walk(target) if isinstance(node, ast.Name)}
        values.update(dict.fromkeys(unreadable))
        return values

    def sources(pack_dir: Path):
        for directory, subdirectories, files in os.walk(pack_dir):
            top = Path(directory) == pack_dir
            subdirectories[:] = sorted(
                name for name in subdirectories
                if name not in ("node_modules", "__pycache__") and not name.startswith(".")
                and not (top and name == "tests"))
            yield from (Path(directory) / name for name in sorted(files) if name.endswith(".py"))

    root = root or plugins_builtin_root()
    descriptions: dict[str, str | None] = {}
    packs: set[str] = set()
    for pack_dir in sorted(path for path in root.iterdir()
                           if path.is_dir() and not path.name.startswith((".", "__"))):
        pack = pack_dir.name
        for path in sources(pack_dir):
            # Every class, not only the top-level ones: a node defined under
            # an `if`, or built by a function and bound to a module name, is
            # still one the registry picks up.
            classes = [node for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path)))
                       if isinstance(node, ast.ClassDef)]
            if path.relative_to(pack_dir).parts[0] == "nodes" and (path.name != "__init__.py" or classes):
                packs.add(pack)
            for cls in classes:
                assigned = fields(cls)
                name = assigned.get("NODE_NAME")
                if "NODE_NAME" in assigned and name != "":
                    # A name that cannot be read cannot be keyed either: the
                    # class name stands in, and the node reads as unreadable.
                    descriptions[f"{pack}:{name or cls.name}"] = (
                        assigned.get("DESCRIPTION") if name is not None else None)
    return descriptions, packs


_SHORT = '"Adds two numbers."'
_LONG = '"Adds two numbers, then explains at length why a palette row is short."'


@pytest.mark.parametrize(("files", "descriptions", "packs"), [
    pytest.param(
        {"nodes/add.py": f"""
            class Add:
                NODE_NAME = "Add"
                DESCRIPTION = {_SHORT}
            """},
        {"p:Add": "Adds two numbers."}, {"p"},
        id="a plain literal is read"),
    pytest.param(
        {"nodes/add.py": f"""
            class Add:
                NODE_NAME = "Add"
                DESCRIPTION = {_SHORT}
                DESCRIPTION += " And then a paragraph."
            """},
        {"p:Add": None}, {"p"},
        id="a summary lengthened with += is unreadable"),
    pytest.param(
        {"nodes/add.py": f"""
            class Add:
                NODE_NAME = "Add"
                DESCRIPTION = {_SHORT}
                if True:
                    DESCRIPTION = {_LONG}
            """},
        {"p:Add": None}, {"p"},
        id="a summary set again under an if is unreadable"),
    pytest.param(
        {"nodes/add.py": f"""
            class Add:
                NODE_NAME = "Add"
                DESCRIPTION = {_SHORT}
                try:
                    DESCRIPTION = {_LONG}
                except ImportError:
                    pass
            """},
        {"p:Add": None}, {"p"},
        id="a summary set again under a try is unreadable"),
    pytest.param(
        {"nodes/add.py": f"""
            class Add:
                NODE_NAME = "Add"
                DESCRIPTION = {_SHORT}
                DESCRIPTION, DETAILS = {_LONG}, ""
            """},
        {"p:Add": None}, {"p"},
        id="a summary set again by unpacking is unreadable"),
    pytest.param(
        {"nodes/add.py": f"""
            class Add:
                if True:
                    NODE_NAME = "Add"
                DESCRIPTION = {_SHORT}
            """},
        {"p:Add": None}, {"p"},
        id="a name set under an if is still a node, and unreadable"),
    pytest.param(
        {"nodes/__init__.py": "",
         "nodes/math/__init__.py": f"""
            def named(name):
                def wrap(cls):
                    cls.NODE_NAME = name
                    return cls
                return wrap

            @named("Add")
            class Add:
                DESCRIPTION = {_SHORT}
            """},
        {}, {"p"},
        id="a class in a subpackage __init__ makes the pack one with node files"),
    pytest.param(
        {"nodes/__init__.py": "",
         "nodes/add.py": f"""
            class Add:
                NODE_NAME = "Add"
                DESCRIPTION = {_SHORT}
            """,
         "nodes/mul.py": "from ..lib.mul import Mul  # registered from here\n",
         "lib/__init__.py": "",
         "lib/mul.py": f"""
            class Mul:
                NODE_NAME = "Mul"
                DESCRIPTION = {_LONG}
            """},
        {"p:Add": "Adds two numbers.",
         "p:Mul": "Adds two numbers, then explains at length why a palette row is short."},
        {"p"},
        id="a node defined outside nodes/ is read"),
    pytest.param(
        {"nodes/add.py": f"""
            class Add:
                NODE_NAME = "Add"
                DESCRIPTION = {_SHORT}
            """,
         "tests/test_add.py": f"""
            class FakeNode:
                NODE_NAME = "Fake"
                DESCRIPTION = {_LONG}
            """,
         "ui/node_modules/gyp/setup.py": "print 'not python 3'\n"},
        {"p:Add": "Adds two numbers."}, {"p"},
        id="tests and node_modules are not the pack's nodes"),
])
def test_the_pack_scan_reads_what_the_loader_registers(tmp_path, files, descriptions, packs):
    """``_pack_node_descriptions`` against one fake pack per shape (#505).

    The cases between the first (the ordinary shape) and the last (what the
    scan leaves out) are shapes the loader registers a node from and the scan
    used to miss, so the palette-summary rules below passed without reading
    the summary the palette shows. None means "cannot be read from the
    source", which fails those rules loudly instead of passing them quietly.
    """
    import textwrap

    for relative, text in files.items():
        path = tmp_path / "p" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")

    assert _pack_node_descriptions(tmp_path) == (descriptions, packs)


def test_no_first_party_pack_node_describes_itself_in_a_paragraph():
    """The same two rules on the nodes the repository's own packs ship (#463).

    ``_builtin_node_names`` leaves plugin nodes out, and should: a pack
    installed from elsewhere is not core's to fail a build over. That also
    left out the first-party packs under ``plugins/``, which live in this
    repository and fill the same palette. They are found here by path, so a
    pack installed from outside it -- into the user data directory, or
    linked from its own checkout -- still stays out.
    """
    descriptions, packs = _pack_node_descriptions()
    assert descriptions, (
        "found no node class under plugins/, so this test is not checking "
        "anything")
    # A pack whose classes this scan cannot recognise would drop out of the
    # check without a word, and every assertion below would still pass.
    silent = sorted(packs - {name.split(":", 1)[0] for name in descriptions})
    assert not silent, (
        "these packs have node files, but no class in them sets NODE_NAME in "
        f"its own body, so none of their summaries is being checked: {silent}")
    # Fails rather than skips: a summary built from pieces, or inherited, is
    # one this test cannot read, and a skip is how a paragraph gets back in.
    unreadable = sorted(
        name for name, text in descriptions.items() if text is None)
    assert not unreadable, (
        "NODE_NAME and DESCRIPTION must each be a plain assignment of one "
        "string literal in the node's own class body (not +=, not under an "
        "if or a try, not an unpacking) -- this test reads the source, not "
        f"the imported class: {unreadable}")
    _assert_palette_summaries(descriptions)


def test_the_zh_tw_catalog_and_the_pack_scan_name_the_same_first_party_nodes():
    """The catalog's first-party pack entries and the scan agree (#505).

    Every ``'<pack>:<node>'`` entry the zh-TW catalog has for a pack in
    ``plugins/`` must name a node the scan read. That is the check the scan
    cannot make of itself: a node set up in a way it does not know still has
    its entry here, and shows up as not read. It is also the dead-entry check
    for these keys, which the registry-based dead-entry test above leaves out
    on purpose: this suite's registry never holds ``edu``, while the packs'
    source is in this repository for all five.

    And every node the scan read must have an entry: a pack node sits in the
    same Chinese palette as a built-in, so it gets the built-ins' ratchet
    (``test_no_new_node_ships_without_a_zh_tw_entry``).
    """
    import re

    from app.core.plugin_loader import plugins_builtin_root

    descriptions, _ = _pack_node_descriptions()
    first_party = {path.name for path in plugins_builtin_root().iterdir() if (path / "nodes").is_dir()}
    translated = {
        key for key in re.findall(r"^  '([^']+)': \{$", _node_catalog(), re.MULTILINE)
        if key.split(":", 1)[0] in first_party
    }
    assert translated, (
        "found no first-party pack entry in the zh-TW catalog, so this test "
        "is not checking anything")

    not_read = sorted(translated - set(descriptions))
    assert not not_read, (
        "these zh-TW entries name a first-party pack node the source scan did "
        "not find. Either the node is gone and the entry is dead (delete it "
        "from frontend/src/i18n/nodeLocales/zh-TW.ts), or the node is set up "
        f"in a way _pack_node_descriptions cannot read (teach it): {not_read}")
    untranslated = sorted(set(descriptions) - translated)
    assert not untranslated, (
        "these first-party pack nodes have no zh-TW entry and render in "
        "English; add them to frontend/src/i18n/nodeLocales/zh-TW.ts: "
        f"{untranslated}")


def _zh_descriptions() -> dict[str, str]:
    """Every entry's `description` in the zh-TW catalog, un-wrapped.

    The value is either a single quoted literal or a `'a' + 'b'` chain spread
    over several lines; both come back as the one string the UI shows.
    """
    import re

    entry_re = re.compile(r"^  (?:([A-Za-z0-9_$]+)|'([^']+)'): \{$")
    literal_re = re.compile(r"'((?:[^'\\]|\\.)*)'")

    out: dict[str, str] = {}
    lines = _node_catalog().split("\n")
    for i, line in enumerate(lines):
        match = entry_re.match(line)
        if not match:
            continue
        j = i + 1
        while j < len(lines) and lines[j] != "  },":
            if lines[j].startswith("    description:"):
                buf = ""
                for k in range(j, len(lines)):
                    buf += lines[k]
                    # The value closes on the line where every quote belongs
                    # to a literal and a comma ends the field.
                    if (buf.rstrip().endswith(",") and literal_re.search(buf)
                            and "'" not in literal_re.sub("", buf)):
                        break
                out[match.group(1) or match.group(2)] = "".join(
                    m.group(1) for m in literal_re.finditer(buf))
                break
            j += 1
    return out


def test_no_zh_tw_summary_is_a_paragraph_either():
    """The same cap on the text a Chinese reader actually sees."""
    descriptions = _zh_descriptions()
    assert len(descriptions) > 100, (
        "the catalog parser found almost nothing, so this test is not "
        f"checking anything: {len(descriptions)} entries")

    too_long = [
        f"{name} ({len(text)} chars)"
        for name, text in sorted(descriptions.items())
        if len(text) > MAX_ZH_DESCRIPTION_CHARS
    ]
    assert not too_long, (
        f"a zh-TW palette summary is at most {MAX_ZH_DESCRIPTION_CHARS} "
        "characters -- past that the row cuts it off with an ellipsis. The "
        "rest goes in the entry's `details`, which only the config panel and "
        f"the Docs tab render: {too_long}")
