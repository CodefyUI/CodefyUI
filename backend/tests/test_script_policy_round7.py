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


# --- lead review: a str subclass and run-time format strings ---------------


def test_a_str_subclass_name_cannot_fool_the_guarded_getattr(tmp_path):
    """``name in closed`` calls the subclass's own ``__eq__``; the real
    ``getattr`` then reads the true text. Exact ``str`` only."""
    marker = tmp_path / "MARKER"
    code = (
        "import numpy as np\n"
        "class S(str):\n"
        "    n = 0\n"
        "    def __eq__(self, o):\n"
        "        S.n += 1\n"
        "        return S.n > 1 and str(self) == o\n"
        "    def __hash__(self):\n"
        "        return hash(str(self))\n"
        "def run(inputs, params):\n"
        "    g = getattr\n"
        "    gl = g(np.get_printoptions, S('__glob' + 'als__'))\n"
        "    b = gl['__builtins__']\n"
        f"    b['ex' + 'ec']({_payload(marker)!r}, {{'__builtins__': b}})\n"
        "    return {}\n"
    )
    with pytest.raises(RuntimeError, match="exact str"):
        PythonScriptNode().execute({}, {"code": code})
    assert not marker.exists()


@pytest.mark.parametrize("func", ["getattr", "hasattr", "setattr", "delattr"])
def test_every_guarded_attribute_builtin_refuses_a_str_subclass(func):
    args = {"getattr": "", "hasattr": "", "setattr": ", 1", "delattr": ""}[func]
    code = (
        "class S(str):\n"
        "    pass\n"
        "class O:\n"
        "    x = 1\n"
        "def run(inputs, params):\n"
        f"    g = [{func}][0]   # the alias skips the gate; the run-time check is under test\n"
        f"    g(O(), S('x'){args})\n"
        "    return {'out1': 0}\n"
    )
    with pytest.raises(RuntimeError, match="exact str"):
        PythonScriptNode().execute({}, {"code": code})


def test_a_non_str_name_still_gets_the_builtins_own_type_error():
    code = (
        "def run(inputs, params):\n"
        "    g = getattr\n"
        "    return {'out1': g(1, 2)}\n"
    )
    with pytest.raises(RuntimeError, match="TypeError"):
        PythonScriptNode().execute({}, {"code": code})


@pytest.mark.parametrize("body", [
    # the run-time-built field that read os.environ through numpy.info
    "s = '{0.__glob' + 'als__[os].environ}'\n    return {'out1': s.format(np.info)}",
    "return {'out1': '{0.real}'.format(1)}",
    "return {'out1': '{0[0]}'.format([1])}",
    "return {'out1': '{a.real}'.format_map({'a': 1})}",
    "f = 'x'.format\n    return {'out1': f()}",
    "return {'out1': str.format('{0}', 1)}",
    "return {'out1': getattr('{0}', 'format')(1)}",
    "g = getattr\n    return {'out1': g('{0}', 'form' + 'at')(1)}",
])
def test_format_with_traversal_or_off_a_literal_is_refused(body, monkeypatch):
    monkeypatch.setenv("R7_SECRET", "hunter2")
    code = (
        "import numpy as np\n"
        "def run(inputs, params):\n"
        f"    {body}\n"
    )
    with pytest.raises((PluginValidationError, RuntimeError), match="format") as info:
        PythonScriptNode().execute({}, {"code": code})
    assert "hunter2" not in str(info.value)


def test_plain_literal_format_calls_and_f_strings_still_work():
    code = (
        "def run(inputs, params):\n"
        "    a = '{} and {:>4}'.format(1, 2)\n"
        "    b = '{x}-{0:.2f}'.format(3.14159, x='k')\n"
        "    c = '{n}'.format_map({'n': 5})\n"
        "    d = f'{a}|{b}|{c}'\n"
        "    e = '%s/%d' % ('p', 4)\n"
        "    return {'out1': d + '|' + e}\n"
    )
    out = PythonScriptNode().execute({}, {"code": code})["out1"]
    assert out == "1 and    2|k-3.14|5|p/4"


def test_the_module_proxy_refuses_a_str_subclass_name():
    """Second lock: even with the real ``getattr``, the proxy's own ``in``
    checks never see a name that answers with its own ``__eq__``."""
    import json

    from app.core.script_policy import ScriptPolicyError
    from app.core.script_proxy import module_proxy

    class S(str):
        pass

    proxy = module_proxy(json)
    assert getattr(proxy, "dumps") is json.dumps
    with pytest.raises(ScriptPolicyError, match="exact strings"):
        getattr(proxy, S("dumps"))


def test_the_guarded_import_refuses_a_str_subclass_name():
    from app.nodes.utility.python_script_node import _guarded_import

    class S(str):
        pass

    with pytest.raises(ImportError, match="exact strings"):
        _guarded_import(S("json"))
    with pytest.raises(ImportError, match="exact strings"):
        _guarded_import("json", None, None, (S("dumps"),))
