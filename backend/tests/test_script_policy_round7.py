"""PythonScript escapes found in round 7, each one a full escape before the
fix: both reached the HOST's real ``__builtins__`` through a pure-Python
numpy function's ``__globals__`` and ran ``exec`` with it.

Each attempt writes a marker file when it gets through; the test asserts
the node refused it AND that the marker is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.plugin_validator import PluginValidationError
from app.nodes.utility.python_script_node import PythonScriptNode


def _payload(marker: Path) -> str:
    return f"open({str(marker)!r}, 'w').write('ran')"


def _escape_via_getattr_alias(marker: Path) -> str:
    return (
        "import numpy as np\n"
        "def run(inputs, params):\n"
        "    g = getattr\n"
        "    gl = g(np.get_printoptions, '__glob' + 'als__')\n"
        "    b = gl['__builtins__']\n"
        f"    b['ex' + 'ec']({_payload(marker)!r}, {{'__builtins__': b}})\n"
        "    return {}\n"
    )


def _escape_via_match_class(marker: Path) -> str:
    return (
        "import numpy as np\n"
        "def run(inputs, params):\n"
        "    match np.get_printoptions:\n"
        "        case object(__globals__=gl):\n"
        "            b = gl['__builtins__']\n"
        f"            b['ex' + 'ec']({_payload(marker)!r}, {{'__builtins__': b}})\n"
        "    return {}\n"
    )


@pytest.mark.parametrize("build", [_escape_via_getattr_alias,
                                   _escape_via_match_class])
def test_escape_is_refused_and_runs_nothing(tmp_path, build):
    marker = tmp_path / "MARKER"
    with pytest.raises((PluginValidationError, RuntimeError)) as info:
        PythonScriptNode().execute({}, {"code": build(marker)})
    assert "__globals__" in str(info.value)
    assert not marker.exists()


@pytest.mark.parametrize("attr", ["__code__", "__globals__", "__class__",
                                  "f_globals", "tofile"])
@pytest.mark.parametrize("func", ["getattr", "hasattr"])
def test_an_aliased_attribute_builtin_checks_the_name_at_run_time(func, attr):
    code = (
        "def run(inputs, params):\n"
        f"    g = [{func}][0]\n"
        f"    return {{'out1': g(run, '{attr[:2]}' + '{attr[2:]}')}}\n"
    )
    with pytest.raises(RuntimeError, match="closed"):
        PythonScriptNode().execute({}, {"code": code})


@pytest.mark.parametrize("attr", ["__mro__", "gi_frame", "tofile"])
def test_a_class_pattern_on_a_closed_attribute_is_refused(attr):
    code = (
        "def run(inputs, params):\n"
        "    match run:\n"
        f"        case object({attr}=x):\n"
        "            return {'out1': x}\n"
        "    return {'out1': 0}\n"
    )
    with pytest.raises(PluginValidationError, match="class pattern"):
        PythonScriptNode().execute({}, {"code": code})


def test_ordinary_getattr_and_class_patterns_still_work():
    code = (
        "import collections\n"
        "P = collections.namedtuple('P', 'x y')\n"
        "def run(inputs, params):\n"
        "    p = P(1, 2)\n"
        "    g = getattr\n"
        "    total = g(p, 'x') + getattr(p, 'y', 0) + int(hasattr(p, 'x'))\n"
        "    match p:\n"
        "        case P(x=a, y=b):\n"
        "            total += a + b\n"
        "    return {'out1': total}\n"
    )
    assert PythonScriptNode().execute({}, {"code": code})["out1"] == 7
