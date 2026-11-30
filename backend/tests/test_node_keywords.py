"""Search aliases: ``BaseNode.KEYWORDS``, the built-in table and the served field."""

from __future__ import annotations

from app.core.node_base import BaseNode
from app.core.node_keywords import NODE_KEYWORDS, node_keywords_for
from app.core.node_registry import node_definition, provider_for, registry


def _builtin_names() -> list[str]:
    return sorted(
        name for name, cls in registry.nodes.items()
        if not name.startswith("_") and provider_for(name, cls) == "builtin"
    )


def test_every_table_key_is_a_registered_builtin_node():
    builtins = set(_builtin_names())
    unknown = sorted(set(NODE_KEYWORDS) - builtins)
    assert unknown == []


def test_every_builtin_node_has_at_least_one_keyword():
    missing = [
        name for name in _builtin_names()
        if not node_keywords_for(name, registry.nodes[name])
    ]
    assert missing == []


def test_table_entries_are_non_empty_unique_strings():
    for name, words in NODE_KEYWORDS.items():
        assert words, name
        assert all(isinstance(w, str) and w.strip() == w and w for w in words), name
        assert len(set(words)) == len(words), name


def test_definition_serves_keywords():
    definition = node_definition("Concat", registry.nodes["Concat"])
    assert "torch.cat" in definition.keywords
    assert "concatenate" in definition.keywords
    assert definition.model_dump()["keywords"] == definition.keywords


def test_class_keywords_merge_before_the_table_without_duplicates():
    class Mine(BaseNode):
        NODE_NAME = "Concat"
        KEYWORDS = ("glue", "torch.cat")

        def execute(self, inputs, params):  # pragma: no cover - never run
            return {}

    words = node_keywords_for("Concat", Mine)
    assert words[:2] == ["glue", "torch.cat"]
    assert words.count("torch.cat") == 1
    assert "concatenate" in words


def test_plugin_node_reads_only_its_own_keywords():
    class PluginNode(BaseNode):
        NODE_NAME = "Linear"
        KEYWORDS = ("teaching linear",)

        def execute(self, inputs, params):  # pragma: no cover - never run
            return {}

    assert node_keywords_for("edu:Linear", PluginNode) == ["teaching linear"]


def test_node_without_keywords_serves_an_empty_list():
    class Bare:  # never inherited BaseNode: still lists
        pass

    assert node_keywords_for("edu:Bare", Bare) == []
