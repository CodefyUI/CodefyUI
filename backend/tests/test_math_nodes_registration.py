"""The math nodes added in round 7 are registered, searchable, and translated."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.core.node_registry import registry

MATH_NODES = (
    "Subtract", "Divide", "Power", "Maximum", "Minimum", "Remainder",
    "MathFunction", "Sqrt", "Exp", "Log", "Abs", "Clamp",
    "Sum", "Max", "Min", "Prod", "Std", "Var", "Any", "All", "LogSumExp",
    "CumSum", "CumProd", "Argmin",
    "Compare", "Where", "LogicalOp", "IsFinite", "NanToNum", "LogSoftmax",
)

_CATALOG = (Path(__file__).resolve().parents[2] / "frontend" / "src" / "i18n"
            / "nodeLocales" / "zh-TW.ts").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", MATH_NODES)
def test_registered_in_tensor_operations_with_keywords(name):
    cls = registry.get(name)
    assert cls is not None, name
    assert cls.__module__.startswith("app.nodes.tensor_ops."), cls.__module__
    assert cls.CATEGORY == "Tensor Operations"
    assert cls.DESCRIPTION
    keywords = getattr(cls, "KEYWORDS", ())
    assert keywords and all(isinstance(k, str) and k for k in keywords)


@pytest.mark.parametrize("name", MATH_NODES)
def test_zh_tw_entry_covers_description_params_and_ports(name):
    cls = registry.get(name)
    block = re.search(rf"\n  {name}: \{{(.*?)\n  \}},", _CATALOG, re.DOTALL)
    assert block, f"{name} has no zh-TW entry"
    body = block.group(1)
    assert "\n    description: " in body
    for param in cls.define_params():
        assert re.search(rf"\n      {re.escape(param.name)}:\s", body), f"{name}.{param.name}"
    for kind, ports in (("inputs", cls.define_inputs()), ("outputs", cls.define_outputs())):
        section = re.search(rf"\n    {kind}: \{{(.*?)\n    \}},", body, re.DOTALL)
        for port in ports:
            assert section and re.search(rf"\n      {re.escape(port.name)}:\s", section.group(1)), \
                f"{name}.{kind}.{port.name}"


async def test_exported_script_reproduces_a_math_chain(test_client, tmp_path):
    """Export Python runs the new nodes through the real classes.

    ones(3) - full(3, 2.5) = -1.5 each; Clamp to [-1, 1] = -1; Power 2 = 1;
    Sum over everything = 3.
    """
    import os
    import subprocess
    import sys

    def node(node_id, node_type, **params):
        return {"id": node_id, "type": node_type, "position": {"x": 0, "y": 0},
                "data": {"params": params}}

    def data(src, dst, sh, th):
        return {"id": f"{src}-{dst}-{th}", "source": src, "target": dst,
                "sourceHandle": sh, "targetHandle": th, "type": "data"}

    graph = {
        "name": "math chain",
        "nodes": [
            node("start", "Start"),
            node("a", "TensorCreate", shape="3", fill="ones"),
            node("b", "TensorCreate", shape="3", fill="full", value=2.5),
            node("sub", "Subtract", alpha=1.0),
            node("clamp", "Clamp", use_min=True, min=-1.0, use_max=True, max=1.0),
            node("pow", "Power", exponent=2.0),
            node("sum", "Sum", dim="", keepdim=False),
            node("print", "Print", label="math total"),
        ],
        "edges": [
            {"id": "t-a", "source": "start", "target": "a", "sourceHandle": "trigger",
             "targetHandle": "", "type": "trigger"},
            {"id": "t-b", "source": "start", "target": "b", "sourceHandle": "trigger",
             "targetHandle": "", "type": "trigger"},
            data("a", "sub", "tensor", "tensor_a"),
            data("b", "sub", "tensor", "tensor_b"),
            data("sub", "clamp", "tensor", "tensor"),
            data("clamp", "pow", "tensor", "tensor"),
            data("pow", "sum", "tensor", "tensor"),
            data("sum", "print", "tensor", "value"),
        ],
    }
    response = await test_client.post("/api/graph/export", json=graph)
    assert response.status_code == 200, response.text
    script = tmp_path / "exported_graph.py"
    script.write_text(response.json()["script"], encoding="utf-8")
    # Put this checkout's backend first, so a developer venv whose editable
    # install points at another checkout still runs the nodes under test.
    backend = str(Path(__file__).resolve().parents[1])
    runner = ("import runpy, sys; sys.path.insert(0, sys.argv[1]); "
              "sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')")
    env = dict(os.environ, CODEFYUI_USER_DATA_DIR=str(tmp_path / "user-data"),
               MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    completed = subprocess.run(
        [sys.executable, "-I", "-c", runner, backend, str(script), "--device", "cpu"],
        cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", check=False)
    assert completed.returncode == 0, completed.stderr
    assert "[math total] 3.0" in completed.stdout
