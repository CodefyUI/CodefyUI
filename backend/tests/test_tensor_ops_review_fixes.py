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


# ── Allocation guards: one param must not ask for tens of gigabytes ──
# Every case below is refused from the sizes alone, before any allocation.


def test_random_tensor_refuses_a_shape_of_many_gigabytes():
    from app.nodes.tensor_ops.random_tensor_node import RandomTensorNode

    with pytest.raises(ValueError, match="GB"):
        RandomTensorNode().execute({}, {"shape": "100000,100000", "distribution": "rand"})


def test_one_hot_refuses_a_class_count_of_many_gigabytes():
    from app.nodes.tensor_ops.one_hot_node import OneHotNode

    with pytest.raises(ValueError, match="GB"):
        OneHotNode().execute({"tensor": torch.zeros(1000, dtype=torch.long)}, {"num_classes": 10**9})
    with pytest.raises(ValueError, match="GB"):
        OneHotNode().execute({"tensor": torch.tensor([0, 10**9])}, {"num_classes": -1})


def test_bincount_refuses_a_huge_largest_value():
    from app.nodes.tensor_ops.bincount_node import BincountNode

    with pytest.raises(ValueError, match="GB"):
        BincountNode().execute({"tensor": torch.tensor([0, 10**12])}, {"minlength": 0})
    with pytest.raises(ValueError, match="GB"):
        BincountNode().execute({"tensor": torch.tensor([0, 1])}, {"minlength": 10**12})


def test_repeat_and_pad_refuse_many_gigabytes():
    from app.nodes.tensor_ops.pad_node import PadNode
    from app.nodes.tensor_ops.repeat_node import RepeatNode

    with pytest.raises(ValueError, match="GB"):
        RepeatNode().execute({"tensor": torch.zeros(10, 10)}, {"repeats": "100000,100000"})
    with pytest.raises(ValueError, match="GB"):
        PadNode().execute({"tensor": torch.zeros(1000, 10)}, {"pad": "0,10000000", "mode": "constant"})


def test_allocation_guards_leave_ordinary_sizes_alone():
    from app.nodes.tensor_ops.bincount_node import BincountNode
    from app.nodes.tensor_ops.one_hot_node import OneHotNode
    from app.nodes.tensor_ops.repeat_node import RepeatNode

    assert OneHotNode().execute({"tensor": torch.tensor([0, 2])}, {"num_classes": -1})["tensor"].shape == (2, 3)
    assert BincountNode().execute({"tensor": torch.tensor([1, 1])}, {"minlength": 4})["tensor"].tolist() == [0, 2, 0, 0]
    assert RepeatNode().execute({"tensor": torch.ones(2, 3)}, {"repeats": "2,1"})["tensor"].shape == (4, 3)
