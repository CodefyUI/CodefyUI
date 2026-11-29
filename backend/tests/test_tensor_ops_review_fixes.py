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


# ── Scatter / Gather / Unflatten ─────────────────────────────────────


@pytest.mark.parametrize("reduce", ["none", "add"])
def test_scatter_with_src_larger_than_index_backpropagates(reduce):
    from app.nodes.tensor_ops.scatter_node import ScatterNode

    x = torch.zeros(2, 4, requires_grad=True)
    src = torch.arange(6.0, requires_grad=True).reshape(2, 3)
    src.retain_grad()
    index = torch.tensor([[1, 0], [2, 3]])
    out = ScatterNode().execute({"tensor": x, "src": src, "index": index}, {"dim": 1, "reduce": reduce})["tensor"]
    assert out.tolist() == [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 4.0]]
    out.sum().backward()
    assert src.grad.tolist() == [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]


def test_scatter_none_refuses_duplicate_indices_when_src_needs_a_gradient():
    from app.nodes.tensor_ops.scatter_node import ScatterNode

    args = {"tensor": torch.zeros(3), "index": torch.tensor([0, 0])}
    with pytest.raises(ValueError, match="add"):
        ScatterNode().execute({**args, "src": torch.tensor([5.0, 7.0], requires_grad=True)}, {"dim": 0, "reduce": "none"})
    # Without a gradient, or with add, duplicates stay allowed.
    ScatterNode().execute({**args, "src": torch.tensor([5.0, 7.0])}, {"dim": 0, "reduce": "none"})
    out = ScatterNode().execute({**args, "src": torch.tensor([5.0, 7.0], requires_grad=True)},
                                {"dim": 0, "reduce": "add"})["tensor"]
    assert out.tolist() == [12.0, 0.0, 0.0]
    # Distinct indices with a gradient are fine.
    ScatterNode().execute({"tensor": torch.zeros(2, 3), "index": torch.tensor([[0, 1], [0, 1]]),
                           "src": torch.ones(2, 2, requires_grad=True)}, {"dim": 1, "reduce": "none"})


def test_scatter_refuses_a_float_src_into_an_integer_tensor():
    from app.nodes.tensor_ops.scatter_node import ScatterNode

    with pytest.raises(ValueError, match="Cast"):
        ScatterNode().execute({"tensor": torch.zeros(2, dtype=torch.int64), "index": torch.tensor([1]),
                               "src": torch.tensor([1.7], requires_grad=True)}, {"dim": 0, "reduce": "none"})
    out = ScatterNode().execute({"tensor": torch.zeros(2), "index": torch.tensor([1]),
                                 "src": torch.tensor([3])}, {"dim": 0, "reduce": "none"})["tensor"]
    assert out.tolist() == [0.0, 3.0]


def test_gather_and_scatter_accept_a_scalar_like_torch():
    from app.nodes.tensor_ops.gather_node import GatherNode
    from app.nodes.tensor_ops.scatter_node import ScatterNode

    g = GatherNode().execute({"tensor": torch.tensor(3.0), "index": torch.tensor(0)}, {"dim": 0})["tensor"]
    assert g.item() == 3.0
    s = ScatterNode().execute({"tensor": torch.tensor(3.0), "index": torch.tensor(0), "src": torch.tensor(7.0)},
                              {"dim": 0})["tensor"]
    assert s.item() == 7.0


def test_unflatten_refuses_a_scalar_with_a_message():
    from app.nodes.tensor_ops.unflatten_node import UnflattenNode

    with pytest.raises(ValueError, match="scalar"):
        UnflattenNode().execute({"tensor": torch.tensor(3.0)}, {"dim": 0, "sizes": "1"})


# ── Compare: the value param against an integer tensor is exact ──────


def _compare(a, op, value):
    from app.nodes.tensor_ops.compare_node import CompareNode

    return CompareNode().execute({"tensor_a": a}, {"op": op, "value": value})["tensor"].tolist()


def test_compare_value_agrees_with_tensor_b_for_large_integers():
    from app.nodes.tensor_ops.compare_node import CompareNode

    x = torch.tensor([16777217], dtype=torch.int64)
    via_tensor = CompareNode().execute({"tensor_a": x, "tensor_b": torch.tensor([16777216])}, {"op": "eq"})["tensor"]
    assert via_tensor.tolist() == [False]
    assert _compare(x, "eq", 16777216) == [False]
    assert _compare(x, "eq", 16777216.0) == [False]
    assert _compare(x, "gt", 16777216.5) == [True]
    assert _compare(torch.tensor([2**62 + 1]), "eq", 2**62) == [False]


@pytest.mark.parametrize("op", ["eq", "ne", "gt", "ge", "lt", "le"])
@pytest.mark.parametrize("value", [2.5, -2.5, 3.0, 300, -1, 1e30, float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint8, torch.int8])
def test_compare_integer_tensor_with_a_number_matches_exact_python(op, value, dtype):
    values = [0, 1, 2, 3, 100, 127] if dtype != torch.uint8 else [0, 1, 2, 3, 100, 255]
    if dtype.is_signed:
        values += [-3, -128]
    py = {"eq": lambda x: x == value, "ne": lambda x: x != value, "gt": lambda x: x > value,
          "ge": lambda x: x >= value, "lt": lambda x: x < value, "le": lambda x: x <= value}[op]
    assert _compare(torch.tensor(values, dtype=dtype), op, value) == [py(v) for v in values]


# ── Reductions ───────────────────────────────────────────────────────


def _node(module: str, cls: str):
    from importlib import import_module

    return getattr(import_module(f"app.nodes.tensor_ops.{module}"), cls)()


def test_logsumexp_of_a_scalar_is_the_scalar():
    out = _node("logsumexp_node", "LogSumExpNode").execute({"tensor": torch.tensor(3.0)}, {"dim": ""})["tensor"]
    assert out.item() == pytest.approx(3.0)


@pytest.mark.parametrize("module,cls,value,index", [
    ("max_node", "MaxNode", True, 1), ("min_node", "MinNode", False, 1),
])
def test_max_min_of_a_bool_tensor_with_a_blank_dim(module, cls, value, index):
    x = torch.tensor([False, True]) if value else torch.tensor([True, False])
    out = _node(module, cls).execute({"tensor": x}, {"dim": ""})
    assert out["tensor"].item() is value
    assert out["indices"].item() == index
    scalar = _node(module, cls).execute({"tensor": torch.tensor(True)}, {"dim": ""})
    assert scalar["tensor"].item() is True and scalar["indices"].item() == 0


@pytest.mark.parametrize("module,cls", [("max_node", "MaxNode"), ("min_node", "MinNode")])
def test_max_min_reduce_an_empty_tensor_over_a_non_empty_dim(module, cls):
    out = _node(module, cls).execute({"tensor": torch.empty(0, 3)}, {"dim": "1"})
    assert out["tensor"].shape == (0,) and out["indices"].shape == (0,)
    out = _node(module, cls).execute({"tensor": torch.empty(0, 3, 4)}, {"dim": "1,2"})
    assert out["tensor"].shape == (0,)
    with pytest.raises(ValueError, match="size 0"):
        _node(module, cls).execute({"tensor": torch.empty(0, 3)}, {"dim": "0"})
    with pytest.raises(ValueError, match="empty"):
        _node(module, cls).execute({"tensor": torch.empty(0, 3)}, {"dim": ""})


@pytest.mark.parametrize("module,cls", [("all_node", "AllNode"), ("any_node", "AnyNode")])
@pytest.mark.parametrize("dim", ["", "0"])
def test_all_any_return_bool_for_uint8(module, cls, dim):
    out = _node(module, cls).execute({"tensor": torch.tensor([1, 2], dtype=torch.uint8)}, {"dim": dim})["tensor"]
    assert out.dtype == torch.bool and out.item() is True


@pytest.mark.parametrize("module,cls", [
    ("prod_node", "ProdNode"), ("sum_node", "SumNode"), ("max_node", "MaxNode"),
    ("min_node", "MinNode"), ("std_node", "StdNode"), ("logsumexp_node", "LogSumExpNode"),
])
def test_reductions_refuse_a_repeated_dim_the_same_way(module, cls):
    with pytest.raises(ValueError, match="same dimension"):
        _node(module, cls).execute({"tensor": torch.full((2, 3), 2.0)}, {"dim": "1,-1"})


@pytest.mark.parametrize("module,cls", [("max_node", "MaxNode"), ("min_node", "MinNode"), ("prod_node", "ProdNode")])
def test_scalar_reductions_refuse_0_and_minus_1_together(module, cls):
    with pytest.raises(ValueError, match="same dimension"):
        _node(module, cls).execute({"tensor": torch.tensor(2.0)}, {"dim": "0,-1"})


# ── Pad: integer input and negative pads work in every mode ──────────


@pytest.mark.parametrize("mode,int_out,neg_out", [
    ("reflect", [2, 1, 2, 3, 4, 3], [2.0, 3.0, 4.0, 3.0]),
    ("replicate", [1, 1, 2, 3, 4, 4], [2.0, 3.0, 4.0, 4.0]),
    ("circular", [4, 1, 2, 3, 4, 1], [2.0, 3.0, 4.0, 2.0]),
])
def test_pad_non_constant_modes_take_integers_and_negative_pads(mode, int_out, neg_out):
    from app.nodes.tensor_ops.pad_node import PadNode

    x = torch.tensor([[1, 2, 3, 4]])
    assert PadNode().execute({"tensor": x}, {"pad": "1,1", "mode": mode})["tensor"].tolist() == [int_out]
    assert PadNode().execute({"tensor": x.float()}, {"pad": "-1,1", "mode": mode})["tensor"].tolist() == [neg_out]


def test_pad_bool_reflect_is_a_clear_message():
    from app.nodes.tensor_ops.pad_node import PadNode

    with pytest.raises(ValueError, match="reflect padding of a torch.bool"):
        PadNode().execute({"tensor": torch.tensor([[True, False, True]])}, {"pad": "1,1", "mode": "reflect"})


# ── From xfix-content: TensorLike full, All/Any over every dtype ─────


def test_tensor_like_full_refuses_a_fraction_for_an_integer_input():
    from app.nodes.tensor_ops.tensor_like_node import TensorLikeNode

    with pytest.raises(ValueError, match="whole number"):
        TensorLikeNode().execute({"tensor": torch.zeros(2, dtype=torch.int64)}, {"fill": "full", "value": 2.7})
    with pytest.raises(ValueError, match="0 or 1"):
        TensorLikeNode().execute({"tensor": torch.zeros(2, dtype=torch.bool)}, {"fill": "full", "value": 0.5})
    out = TensorLikeNode().execute({"tensor": torch.zeros(2, dtype=torch.int64)}, {"fill": "full", "value": 3.0})["tensor"]
    assert out.tolist() == [3, 3] and out.dtype == torch.int64
    out = TensorLikeNode().execute({"tensor": torch.zeros(2)}, {"fill": "full", "value": 2.7})["tensor"]
    assert out.tolist() == pytest.approx([2.7, 2.7])


@pytest.mark.parametrize("module,cls", [("all_node", "AllNode"), ("any_node", "AnyNode")])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.bool, torch.int64, torch.float32])
@pytest.mark.parametrize("dim", ["", "0", "1", "0,1"])
def test_all_any_output_is_bool_for_every_dtype(module, cls, dtype, dim):
    x = torch.tensor([[1, 0], [2, 3]]).to(dtype)
    out = _node(module, cls).execute({"tensor": x}, {"dim": dim})["tensor"]
    assert out.dtype == torch.bool
    reference = getattr(torch, "all" if cls == "AllNode" else "any")
    dims = tuple(int(d) for d in dim.split(",")) if dim else (0, 1)
    assert out.tolist() == reference(x.bool(), dim=dims).tolist()


# ── Bool and int params go through the shared parsers ────────────────


def test_argmin_reads_keepdim_false_as_false_and_refuses_a_fractional_dim():
    node = _node("argmin_node", "ArgminNode")
    assert node.execute({"tensor": torch.ones(1, 2)}, {"dim": -1, "keepdim": "false"})["tensor"].shape == (1,)
    with pytest.raises(ValueError, match="whole number"):
        node.execute({"tensor": torch.ones(1, 2)}, {"dim": 0.5, "keepdim": False})


@pytest.mark.parametrize("module,cls", [("std_node", "StdNode"), ("var_node", "VarNode")])
def test_std_var_read_unbiased_false_as_population(module, cls):
    out = _node(module, cls).execute({"tensor": torch.tensor([1.0])}, {"dim": "", "unbiased": "false"})["tensor"]
    assert out.item() == 0.0


# ── Where keeps non-broadcast errors; NanToNum output is finite ──────


def test_where_does_not_call_a_device_mismatch_a_broadcast_failure():
    node = _node("where_node", "WhereNode")
    with pytest.raises(RuntimeError) as info:
        node.execute({"condition": torch.tensor([True, False]), "tensor_a": torch.ones(2, device="meta"),
                      "tensor_b": torch.zeros(2)}, {})
    assert "broadcast" not in str(info.value)
    with pytest.raises(ValueError, match="cannot be broadcast"):
        node.execute({"condition": torch.tensor([True, False]), "tensor_a": torch.ones(3),
                      "tensor_b": torch.zeros(2)}, {})


def test_nan_to_num_refuses_a_replacement_the_dtype_cannot_hold():
    node = _node("nan_to_num_node", "NanToNumNode")
    x = torch.tensor([float("inf"), float("nan")], dtype=torch.float16)
    with pytest.raises(ValueError, match="posinf"):
        node.execute({"tensor": x}, {"use_posinf": True, "posinf": 1e9})
    with pytest.raises(ValueError, match="nan="):
        node.execute({"tensor": x}, {"nan": -1e9})
    out = node.execute({"tensor": x}, {"use_posinf": True, "posinf": 1000.0})["tensor"]
    assert torch.isfinite(out).all()
    # float32 still takes 1e9.
    assert node.execute({"tensor": x.float()}, {"use_posinf": True, "posinf": 1e9})["tensor"][0].item() == 1e9


# ── Slice: a trailing comma, as in Python ────────────────────────────


def test_slice_trailing_comma_is_python_indexing():
    node = _node("slice_node", "SliceNode")
    x = torch.tensor([1.0, 2.0, 3.0])
    assert node.execute({"tensor": x}, {"slices": "0,"})["tensor"].item() == x[0,].item()
    assert node.execute({"tensor": x}, {"slices": "-2:2"})["tensor"].tolist() == x[-2:2].tolist() == [2.0]
    with pytest.raises(ValueError, match="trailing comma"):
        node.execute({"tensor": x}, {"slices": "0,,"})


# ── parse_int_list: malformed sequences are refused ──────────────────


@pytest.mark.parametrize("text,expected", [
    ("1, 2", [1, 2]), ("1,0", [1, 0]), ("(1, 0)", [1, 0]), ("[1,0]", [1, 0]),
    ("1 0", [1, 0]), ("(1,)", [1]), ("-1", [-1]), (" [ 2 , 3 ] ", [2, 3]),
])
def test_parse_int_list_accepts_the_documented_spellings(text, expected):
    from app.nodes.tensor_ops._shape_args import parse_int_list

    assert parse_int_list(text, node="X", param="p") == expected


@pytest.mark.parametrize("text", ["1,,2", "[1,2)", "[[1,2]]", "(1,2", "1,2]", "1.5", ",1", "1 2,3"])
def test_parse_int_list_refuses_malformed_sequences(text):
    from app.nodes.tensor_ops._shape_args import parse_int_list

    with pytest.raises(ValueError, match="p"):
        parse_int_list(text, node="X", param="p")


# ── Text that matches behaviour ──────────────────────────────────────


def test_linspace_is_float32_whatever_the_default_dtype():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        out = _node("linspace_node", "LinspaceNode").execute({}, {"start": 0, "end": 1, "steps": 3})["tensor"]
    finally:
        torch.set_default_dtype(before)
    assert out.dtype == torch.float32


def test_abs_and_clamp_dtype_rules_match_their_details():
    abs_out = _node("abs_node", "AbsNode").execute({"tensor": torch.tensor([3 + 4j], dtype=torch.complex64)}, {})["tensor"]
    assert abs_out.dtype == torch.float32 and abs_out.item() == 5.0
    clamp = _node("clamp_node", "ClampNode")
    both = {"use_min": True, "use_max": True}
    assert clamp.execute({"tensor": torch.tensor([1, 5])}, {**both, "min": 0.0, "max": 3.0})["tensor"].dtype == torch.int64
    assert clamp.execute({"tensor": torch.tensor([1, 5])}, {**both, "min": 0.5, "max": 3.5})["tensor"].dtype == torch.float32
    assert clamp.execute({"tensor": torch.tensor([True])}, {**both, "min": 0.0, "max": 1.0})["tensor"].dtype == torch.int64
    assert "complex64 becomes float32" in type(_node("abs_node", "AbsNode")).DETAILS
    assert "int64 when the bounds" in type(clamp).DETAILS


def test_search_aliases_do_not_name_a_different_torch_function():
    from app.nodes.tensor_ops.power_node import PowerNode
    from app.nodes.tensor_ops.remainder_node import RemainderNode

    assert "torch.fmod" not in RemainderNode.KEYWORDS
    assert "torch.float_power" not in PowerNode.KEYWORDS


# ── NonZero and TopK on a scalar ─────────────────────────────────────


def test_nonzero_of_a_scalar_matches_torch():
    node = _node("nonzero_node", "NonZeroNode")
    assert node.execute({"tensor": torch.tensor(3.0)}, {})["tensor"].shape == (1, 0)
    assert node.execute({"tensor": torch.tensor(0.0)}, {})["tensor"].shape == (0, 0)


def test_topk_of_a_scalar_needs_k_1():
    node = _node("topk_node", "TopKNode")
    with pytest.raises(ValueError, match="k must be 1"):
        node.execute({"tensor": torch.tensor(3.0)}, {"k": 0, "dim": -1})
    out = node.execute({"tensor": torch.tensor(3.0)}, {"k": 1, "dim": -1})
    assert out["values"].item() == 3.0
