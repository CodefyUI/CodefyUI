"""Element-wise math nodes: Subtract, Divide, Power, Maximum, Minimum,
Remainder, MathFunction, Sqrt, Exp, Log, Abs, Clamp.

Each is compared with the direct torch call on two shapes (one of them
broadcast), checked for gradient flow, and checked for a clear error.
"""

from __future__ import annotations

import pytest
import torch

from app.nodes.tensor_ops.abs_node import AbsNode
from app.nodes.tensor_ops.clamp_node import ClampNode
from app.nodes.tensor_ops.divide_node import DivideNode
from app.nodes.tensor_ops.exp_node import ExpNode
from app.nodes.tensor_ops.log_node import LogNode
from app.nodes.tensor_ops.math_function_node import MathFunctionNode
from app.nodes.tensor_ops.maximum_node import MaximumNode
from app.nodes.tensor_ops.minimum_node import MinimumNode
from app.nodes.tensor_ops.power_node import PowerNode
from app.nodes.tensor_ops.remainder_node import RemainderNode
from app.nodes.tensor_ops.sqrt_node import SqrtNode
from app.nodes.tensor_ops.subtract_node import SubtractNode
from app.nodes.tensor_ops._unary import UNARY_OPS

SHAPES = [((3, 4), (3, 4)), ((2, 3, 4), (4,)), ((5, 1), (1, 6))]

BINARY = [
    (SubtractNode, {}, torch.sub),
    (DivideNode, {}, torch.div),
    (MaximumNode, {}, torch.maximum),
    (MinimumNode, {}, torch.minimum),
    (RemainderNode, {}, torch.remainder),
]


def _bin(node_cls, a, b, **params):
    return node_cls().execute({"tensor_a": a, "tensor_b": b}, params)["tensor"]


@pytest.mark.parametrize("node_cls,params,fn", BINARY)
@pytest.mark.parametrize("sa,sb", SHAPES)
def test_binary_matches_torch(node_cls, params, fn, sa, sb):
    g = torch.Generator().manual_seed(0)
    a = torch.randn(sa, generator=g)
    b = torch.randn(sb, generator=g) + 3.0
    out = _bin(node_cls, a, b, **params)
    assert torch.allclose(out, fn(a, b))
    assert out.shape == torch.broadcast_shapes(sa, sb)


@pytest.mark.parametrize("node_cls", [SubtractNode, DivideNode, MaximumNode, MinimumNode])
def test_binary_gradients_flow(node_cls):
    g = torch.Generator().manual_seed(1)
    a = torch.randn(3, 4, generator=g, requires_grad=True)
    b = (torch.randn(4, generator=g) + 3.0).requires_grad_()
    _bin(node_cls, a, b).sum().backward()
    assert a.grad is not None and b.grad is not None


@pytest.mark.parametrize("node_cls", [SubtractNode, DivideNode, MaximumNode, MinimumNode, RemainderNode])
def test_binary_bad_broadcast_names_the_ports(node_cls):
    with pytest.raises(ValueError, match="cannot be broadcast"):
        _bin(node_cls, torch.ones(3), torch.ones(4))


def test_binary_rejects_non_tensor():
    with pytest.raises(ValueError, match="Subtract: tensor_a must be a tensor"):
        _bin(SubtractNode, "x", torch.ones(2))


def test_subtract_alpha_and_integer_dtype():
    a = torch.tensor([10, 20])
    b = torch.tensor([1, 2])
    assert _bin(SubtractNode, a, b).dtype == torch.int64
    assert torch.equal(_bin(SubtractNode, a, b, alpha=2.0), torch.tensor([8, 16]))
    assert torch.allclose(_bin(SubtractNode, a, b, alpha=0.5), torch.tensor([9.5, 19.0]))


def test_divide_integer_true_division_is_float():
    out = _bin(DivideNode, torch.tensor([7, -7]), torch.tensor([2, 2]))
    assert out.dtype == torch.float32
    assert torch.allclose(out, torch.tensor([3.5, -3.5]))


@pytest.mark.parametrize("mode,expected", [("floor", [3, -4]), ("trunc", [3, -3])])
def test_divide_rounding_keeps_integer(mode, expected):
    out = _bin(DivideNode, torch.tensor([7, -7]), torch.tensor([2, 2]), rounding_mode=mode)
    assert out.dtype == torch.int64
    assert torch.equal(out, torch.tensor(expected))


def test_divide_integer_by_zero_and_bad_mode():
    with pytest.raises(ValueError, match="Divide: integer tensor_b contains zero"):
        _bin(DivideNode, torch.tensor([1]), torch.tensor([0]), rounding_mode="floor")
    with pytest.raises(ValueError, match="Divide: rounding_mode must be one of"):
        _bin(DivideNode, torch.ones(2), torch.ones(2), rounding_mode="ceil")


def test_remainder_sign_follows_divisor_and_int_zero():
    out = _bin(RemainderNode, torch.tensor([-7, 7]), torch.tensor([3, -3]))
    assert torch.equal(out, torch.tensor([2, -2]))
    with pytest.raises(ValueError, match="Remainder: integer tensor_b contains zero"):
        _bin(RemainderNode, torch.tensor([1]), torch.tensor([0]))


def _pow(t, exponent_in=None, **params):
    return PowerNode().execute({"tensor": t, "exponent": exponent_in}, params)["tensor"]


@pytest.mark.parametrize("shape", [(3,), (2, 3, 4)])
def test_power_scalar_and_tensor_exponent(shape):
    g = torch.Generator().manual_seed(2)
    x = torch.rand(shape, generator=g) + 0.5
    assert torch.allclose(_pow(x, exponent=3.0), torch.pow(x, 3))
    assert torch.allclose(_pow(x, exponent=0.5), torch.pow(x, 0.5))
    e = torch.rand(shape[-1], generator=g)
    assert torch.allclose(_pow(x, e), torch.pow(x, e))


def test_power_integer_dtypes_and_grad():
    assert _pow(torch.tensor([2, 3]), exponent=2.0).dtype == torch.int64
    out = _pow(torch.tensor([2, 4]), exponent=-1.0)
    assert out.dtype == torch.float32 and torch.allclose(out, torch.tensor([0.5, 0.25]))
    out = _pow(torch.tensor([2, 4]), torch.tensor([-1, 1]))
    assert torch.allclose(out, torch.tensor([0.5, 4.0]))
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    _pow(x, exponent=2.0).sum().backward()
    assert torch.allclose(x.grad, torch.tensor([2.0, 4.0]))


def test_power_bad_exponent_param():
    with pytest.raises(ValueError, match="Power: exponent must be a number"):
        _pow(torch.ones(2), exponent="two")


def _math(op, t):
    return MathFunctionNode().execute({"tensor": t}, {"op": op})["tensor"]


# The oracle is written out here, NOT read from UNARY_OPS: a test that asks
# the implementation's own table what "sin" means passes when sin and cos
# are swapped in that table.
EXPECTED_UNARY = {
    "sqrt": torch.sqrt, "rsqrt": torch.rsqrt, "exp": torch.exp, "log": torch.log,
    "log2": torch.log2, "log10": torch.log10, "log1p": torch.log1p, "expm1": torch.expm1,
    "abs": torch.abs, "neg": torch.neg, "sign": torch.sign, "square": torch.square,
    "reciprocal": torch.reciprocal, "sin": torch.sin, "cos": torch.cos, "tan": torch.tan,
    "tanh": torch.tanh, "sigmoid": torch.sigmoid, "floor": torch.floor, "ceil": torch.ceil,
    "round": torch.round, "erf": torch.erf,
}


def test_math_function_offers_exactly_the_expected_ops():
    assert set(UNARY_OPS) == set(EXPECTED_UNARY)
    op_param = next(p for p in MathFunctionNode.define_params() if p.name == "op")
    assert set(op_param.options) == set(EXPECTED_UNARY)


@pytest.mark.parametrize("op", sorted(EXPECTED_UNARY))
@pytest.mark.parametrize("shape", [(5,), (2, 3, 4)])
def test_math_function_matches_torch(op, shape):
    g = torch.Generator().manual_seed(3)
    # Spread over (-2.9, 3.1) so neighbouring ops (sin/cos, floor/ceil/round,
    # abs/neg/sign) give different answers; shift the log family positive.
    x = torch.rand(shape, generator=g) * 6 - 2.9
    if op in {"sqrt", "rsqrt", "log", "log2", "log10", "log1p"}:
        x = x.abs() + 0.1
    expected = EXPECTED_UNARY[op](x)
    assert torch.allclose(_math(op, x), expected, equal_nan=True)


@pytest.mark.parametrize("op", ["sqrt", "exp", "log", "sin", "tanh", "sigmoid", "erf", "square", "reciprocal"])
def test_math_function_gradients_flow(op):
    x = (torch.rand(4, generator=torch.Generator().manual_seed(4)) + 0.5).requires_grad_()
    _math(op, x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_math_function_integer_and_bool_input():
    assert _math("sqrt", torch.tensor([4, 9])).dtype == torch.float32
    assert _math("abs", torch.tensor([-4, 9])).dtype == torch.int64
    assert torch.equal(_math("neg", torch.tensor([True, False])), torch.tensor([-1.0, -0.0]))


def test_math_function_bad_op():
    with pytest.raises(ValueError, match="MathFunction: op must be one of"):
        _math("cosh", torch.ones(2))


@pytest.mark.parametrize("node_cls,fn", [(SqrtNode, torch.sqrt), (ExpNode, torch.exp),
                                         (LogNode, torch.log), (AbsNode, torch.abs)])
@pytest.mark.parametrize("shape", [(6,), (2, 3, 4)])
def test_named_unary_nodes_match_torch(node_cls, fn, shape):
    x = torch.rand(shape, generator=torch.Generator().manual_seed(5)) + 0.1
    if node_cls is AbsNode:
        x = x - 0.5
    out = node_cls().execute({"tensor": x}, {})["tensor"]
    assert torch.allclose(out, fn(x))
    y = x.clone().requires_grad_()
    node_cls().execute({"tensor": y}, {})["tensor"].sum().backward()
    assert y.grad is not None


def test_named_unary_rejects_non_tensor():
    with pytest.raises(ValueError, match="Sqrt: tensor must be a tensor"):
        SqrtNode().execute({"tensor": "abc"}, {})


def _clamp(t, **params):
    return ClampNode().execute({"tensor": t}, params)["tensor"]


@pytest.mark.parametrize("shape", [(7,), (2, 3, 4)])
def test_clamp_matches_torch(shape):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(6)) * 3
    assert torch.allclose(_clamp(x, min=-1.0, max=1.0), torch.clamp(x, -1.0, 1.0))
    assert torch.allclose(_clamp(x, use_min=True, min=0.0, use_max=False), torch.clamp(x, min=0.0))
    assert torch.allclose(_clamp(x, use_min=False, max=0.5), torch.clamp(x, max=0.5))


def test_clamp_integer_and_grad_and_errors():
    out = _clamp(torch.tensor([-5, 0, 5]), min=-1.0, max=2.0)
    assert out.dtype == torch.int64 and torch.equal(out, torch.tensor([-1, 0, 2]))
    assert _clamp(torch.tensor([-5, 5]), min=-0.5, max=0.5).dtype == torch.float32
    x = torch.tensor([-2.0, 0.5, 2.0], requires_grad=True)
    _clamp(x, min=-1.0, max=1.0).sum().backward()
    assert torch.equal(x.grad, torch.tensor([0.0, 1.0, 0.0]))
    with pytest.raises(ValueError, match="Clamp: turn on use_min or use_max"):
        _clamp(x, use_min=False, use_max=False)
    with pytest.raises(ValueError, match="Clamp: min must be a number"):
        _clamp(x, min="low")
