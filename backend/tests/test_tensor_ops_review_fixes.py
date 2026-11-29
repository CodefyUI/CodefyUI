"""Regression tests for the second-opinion review of the tensor math, shape,
indexing, creation and reduction nodes (round 7, report 5).

Each test is the reviewer's own reproduction, or the closest input to it,
so removing the fix makes it fail. The two cases that kill the process on
x86 (SIGFPE from an integer division the CPU traps) run in a subprocess:
if the guard ever regresses, that test fails instead of taking pytest down.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

BACKEND = Path(__file__).resolve().parents[1]


def _run_isolated(code: str) -> subprocess.CompletedProcess[str]:
    """Run *code* in a fresh interpreter with this backend importable."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "PYTHONPATH": str(BACKEND)},
    )


# ── Arange: a fractional int64 step must not reach torch ─────────────


def test_arange_int64_fractional_step_is_refused_in_a_subprocess():
    proc = _run_isolated(
        """
        from app.nodes.tensor_ops.arange_node import ArangeNode
        try:
            ArangeNode().execute({}, {"start": 0, "end": 2, "step": 0.5, "dtype": "int64"})
        except ValueError as exc:
            print("refused:", exc)
        else:
            print("ran")
        """
    )
    assert proc.returncode == 0, (proc.returncode, proc.stderr)
    assert "refused:" in proc.stdout and "step" in proc.stdout, proc.stdout


@pytest.mark.parametrize("params", [
    {"start": 0.5, "end": 3, "step": 1},
    {"start": 0, "end": 2.5, "step": 1},
])
def test_arange_int64_names_the_fractional_param(params):
    from app.nodes.tensor_ops.arange_node import ArangeNode

    name = "start" if params["start"] != int(params["start"]) else "end"
    with pytest.raises(ValueError, match=name):
        ArangeNode().execute({}, {**params, "dtype": "int64"})


def test_arange_int64_whole_values_still_work():
    from app.nodes.tensor_ops.arange_node import ArangeNode

    out = ArangeNode().execute({}, {"start": 0.0, "end": 6.0, "step": 2.0, "dtype": "int64"})["tensor"]
    assert out.dtype == torch.int64
    assert out.tolist() == [0, 2, 4]


# ── Divide / Remainder: the smallest integer divided by -1 ───────────


@pytest.mark.parametrize("mode", ["floor", "trunc"])
def test_divide_min_int_by_minus_one_is_refused_in_a_subprocess(mode):
    proc = _run_isolated(
        f"""
        import torch
        from app.nodes.tensor_ops.divide_node import DivideNode
        a = torch.tensor([-2**63], dtype=torch.int64)
        b = torch.tensor([-1], dtype=torch.int64)
        try:
            out = DivideNode().execute({{"tensor_a": a, "tensor_b": b}}, {{"rounding_mode": "{mode}"}})
        except ValueError as exc:
            print("refused:", exc)
        else:
            print("ran", out["tensor"].tolist())
        """
    )
    assert proc.returncode == 0, (proc.returncode, proc.stderr)
    assert "refused:" in proc.stdout and "-1" in proc.stdout, proc.stdout


def test_divide_min_int_check_broadcasts_and_spares_other_values():
    from app.nodes.tensor_ops.divide_node import DivideNode

    a = torch.tensor([[-2**31], [6]], dtype=torch.int32)
    with pytest.raises(ValueError, match="smallest"):
        DivideNode().execute({"tensor_a": a, "tensor_b": torch.tensor([-1, 2], dtype=torch.int32)},
                             {"rounding_mode": "floor"})
    out = DivideNode().execute({"tensor_a": torch.tensor([7, -7]), "tensor_b": torch.tensor(-1)},
                               {"rounding_mode": "trunc"})["tensor"]
    assert out.tolist() == [-7, 7]


def test_remainder_min_int_by_minus_one_is_zero_in_a_subprocess():
    proc = _run_isolated(
        """
        import torch
        from app.nodes.tensor_ops.remainder_node import RemainderNode
        a = torch.tensor([-2**63, 5, -5], dtype=torch.int64)
        b = torch.tensor([-1, -1, 3], dtype=torch.int64)
        print(RemainderNode().execute({"tensor_a": a, "tensor_b": b}, {})["tensor"].tolist())
        """
    )
    assert proc.returncode == 0, (proc.returncode, proc.stderr)
    assert proc.stdout.strip() == "[0, 0, 1]", proc.stdout
