"""Plain-language hints for node failures (core/error_hints.py).

Every message here is produced by actually running the failing torch call,
not typed by hand, so a change in PyTorch's wording fails this file instead
of silently dropping the hint a student would have seen.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.core.error_handling import NodeOOMError
from app.core.error_hints import HINT_IDS, classify_error, describe_inputs
from app.core.graph_engine import execute_graph
from app.core.node_base import BaseNode, DataType, PortDefinition
from app.core.node_registry import registry
from app.core.run_events import cap_event_payload, error_fields


def _raised(fn) -> BaseException:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001 - the point is to catch it
        return exc
    raise AssertionError("expected the call to fail")


def _hint(fn, **kw):
    return classify_error(_raised(fn), **kw)


# ── shapes ────────────────────────────────────────────────────────────────


def test_linear_in_features_names_both_sizes_and_the_param():
    x = torch.randn(64, 3136)
    h = _hint(lambda: nn.Linear(1024, 10)(x), node_type="Linear",
              input_meta=describe_inputs({"tensor": x}))
    assert h == {"id": "linear_in_features",
                 "values": {"got": 3136, "expected": 1024, "param": "in_features"}}


def test_sequence_into_linear_names_the_last_size():
    # Linear accepts (*, in_features): (8, 16, 30) is a valid sequence input
    # whose fix may be in_features=30, not a Flatten. The hint id is the same
    # one as for an image; its wording (en.ts) offers both remedies, and the
    # values carry the last size and in_features for either.
    x = torch.randn(8, 16, 30)
    h = _hint(lambda: nn.Linear(28, 10)(x), node_type="Linear",
              input_meta=describe_inputs({"tensor": x}))
    assert h == {"id": "linear_needs_flatten",
                 "values": {"shape": "[8, 16, 30]", "got": 30, "expected": 28}}


def test_image_into_linear_says_flatten():
    x = torch.randn(8, 1, 28, 30)
    h = _hint(lambda: nn.Linear(28, 10)(x), node_type="Linear",
              input_meta=describe_inputs({"tensor": x}))
    assert h["id"] == "linear_needs_flatten"
    assert h["values"]["shape"] == "[8, 1, 28, 30]"


def test_matmul_outside_a_linear_node_is_a_plain_matmul_hint():
    h = _hint(lambda: torch.randn(2, 3) @ torch.randn(4, 5), node_type="MatMul")
    assert h["id"] == "matmul_shape"
    assert h["values"] == {"a": "2x3", "b": "4x5", "got": 3, "expected": 4}


def test_conv_channel_mismatch():
    h = _hint(lambda: nn.Conv2d(3, 16, 3)(torch.randn(8, 1, 28, 28)), node_type="Conv2d")
    assert h["id"] == "conv_channels"
    assert h["values"]["expected"] == 3 and h["values"]["got"] == 1
    assert h["values"]["param"] == "in_channels"


def test_batchnorm_feature_mismatch():
    h = _hint(lambda: nn.BatchNorm2d(16)(torch.randn(2, 8, 4, 4)))
    assert h == {"id": "norm_features", "values": {"expected": 16, "got": 8}}


@pytest.mark.parametrize("shape", [(8, 28), (1, 8, 3, 28, 28)])
def test_wrong_number_of_dimensions_into_conv(shape):
    h = _hint(lambda: nn.Conv2d(3, 16, 3)(torch.randn(*shape)))
    assert h["id"] == "wrong_ndim"
    assert h["values"]["got_ndim"] == len(shape)
    assert h["values"]["batched"] == 4
    assert h["values"]["op"] == "conv2d"


def test_add_size_mismatch():
    h = _hint(lambda: torch.randn(2, 3) + torch.randn(2, 4))
    assert h == {"id": "size_mismatch", "values": {"a": 3, "b": 4, "dim": 1}}


def test_concat_size_mismatch():
    h = _hint(lambda: torch.cat([torch.randn(2, 3), torch.randn(2, 4)], 0))
    assert h == {"id": "concat_size_mismatch",
                 "values": {"dim": 0, "expected": 3, "got": 4}}


def test_loss_batch_size_mismatch():
    h = _hint(lambda: F.cross_entropy(torch.randn(4, 10), torch.tensor([1, 2, 3])))
    assert h == {"id": "batch_size_mismatch", "values": {"input": 4, "target": 3}}


def test_reshape_invalid():
    h = _hint(lambda: torch.randn(4, 10).view(3, 7))
    assert h == {"id": "reshape_invalid", "values": {"shape": "[3, 7]", "size": 40}}


# ── dtypes ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("node_type", ["Loss", "TrainingLoop", "LMCrossEntropyLoss"])
def test_float_class_labels_into_cross_entropy(node_type):
    h = _hint(lambda: F.cross_entropy(torch.randn(4, 10), torch.tensor([1., 2., 3., 4.])),
              node_type=node_type)
    assert h == {"id": "labels_not_long", "values": {"expected": "Long", "found": "Float"}}


@pytest.mark.parametrize("call", [
    lambda: torch.bmm(torch.ones(1, 2, 2, dtype=torch.long), torch.ones(1, 2, 2)),
])
def test_long_versus_float_outside_a_loss_is_not_called_labels(call):
    # "expected scalar type Long but found Float" is torch.bmm's message too,
    # with no label in sight: outside a loss it is a plain dtype mismatch.
    h = _hint(call, node_type="PythonScript")
    assert h == {"id": "dtype_mismatch", "values": {"a": "Long", "b": "Float"}}


def test_labels_with_an_extra_dimension():
    h = _hint(lambda: nn.CrossEntropyLoss()(torch.randn(4, 10),
                                            torch.tensor([[1], [2], [3], [4]])))
    assert h == {"id": "labels_extra_dim", "values": {}}


@pytest.mark.parametrize("dtype, name", [(torch.long, "Long"), (torch.float64, "Double")])
def test_input_dtype_mismatch_into_linear(dtype, name):
    h = _hint(lambda: nn.Linear(4, 2)(torch.ones(1, 4, dtype=dtype)))
    assert h == {"id": "dtype_mismatch", "values": {"a": name, "b": "Float"}}


def test_float_indices_into_embedding():
    h = _hint(lambda: nn.Embedding(100, 8)(torch.tensor([5., 1.])))
    assert h["id"] == "embedding_index_dtype"


# ── index ranges ──────────────────────────────────────────────────────────


def test_target_out_of_range_reports_target_and_class_count():
    logits = torch.randn(4, 10)
    h = _hint(lambda: F.cross_entropy(logits, torch.tensor([1, 2, 3, 12])),
              input_meta=describe_inputs({"logits": logits}))
    assert h == {"id": "target_out_of_range", "values": {"target": 12, "classes": 10}}


def test_target_out_of_range_omits_a_class_count_it_cannot_be_sure_of():
    # Two floating inputs: the 2-D one is NOT the logits. Before, its 100 was
    # reported as the class count, which says target 12 should be valid.
    logits = torch.randn(2, 10, 3, 3)
    target = torch.full((2, 3, 3), 12, dtype=torch.long)
    meta = describe_inputs({"unrelated": torch.randn(2, 100), "logits": logits,
                            "target": target})
    h = _hint(lambda: F.cross_entropy(logits, target), input_meta=meta)
    assert h == {"id": "target_out_of_range", "values": {"target": 12}}
    two_d = describe_inputs({"other": torch.randn(4, 100), "logits": torch.randn(4, 10)})
    h = _hint(lambda: F.cross_entropy(torch.randn(4, 10), torch.tensor([12, 0, 0, 0])),
              input_meta=two_d)
    assert h == {"id": "target_out_of_range", "values": {"target": 12}}


def test_embedding_index_out_of_range_reports_vocab():
    h = _hint(lambda: nn.Embedding(100, 8)(torch.tensor([5, 150])),
              node_type="Embedding", params={"num_embeddings": 100})
    assert h == {"id": "embedding_out_of_range", "values": {"vocab": 100}}


def test_index_out_of_range_elsewhere_gets_no_guess():
    """The same torch wording from a node that is not an embedding: no hint."""
    exc = _raised(lambda: nn.Embedding(100, 8)(torch.tensor([150])))
    assert classify_error(exc, node_type="PythonScript") is None


# ── devices, memory, training ─────────────────────────────────────────────


def test_device_mismatch_on_meta():
    h = _hint(lambda: torch.randn(2, device="meta") + torch.randn(2))
    assert h["id"] == "device_mismatch"
    assert {h["values"]["a"], h["values"]["b"]} == {"cpu", "meta"}


_ACCEL = ("cuda" if torch.cuda.is_available() else
          "mps" if torch.backends.mps.is_available() else None)


@pytest.mark.skipif(_ACCEL is None, reason="needs a second device")
@pytest.mark.parametrize("call", [
    lambda d: torch.randn(2, device=d) + torch.randn(2),
    lambda d: nn.Linear(2, 2).to(d)(torch.randn(1, 2)),
    lambda d: nn.Conv2d(1, 1, 1).to(d)(torch.randn(1, 1, 2, 2)),
])
def test_device_mismatch_on_an_accelerator(call):
    h = _hint(lambda: call(_ACCEL))
    assert h is not None and h["id"] == "device_mismatch"
    assert any(_ACCEL in str(v) for v in h["values"].values())
    assert any("cpu" in str(v) for v in h["values"].values())


def test_out_of_memory_reuses_the_existing_classifier():
    assert classify_error(MemoryError())["id"] == "out_of_memory"
    oom = NodeOOMError.from_exception(RuntimeError("CUDA out of memory"),
                                      node_type="Linear", device="cuda:0")
    assert classify_error(oom) == {"id": "out_of_memory", "values": {"device": "cuda:0"}}


def test_nan_gradient_under_anomaly_detection_is_not_called_a_nan_loss():
    # The forward loss here is 0.0, finite; only its gradient is NaN. The
    # message names a backward function, not the loss, so no hint is given.
    def bad():
        with torch.autograd.detect_anomaly(check_nan=True):
            x = torch.tensor([0.0], requires_grad=True)
            loss = (x.sqrt() * 0).sum()
            assert torch.isfinite(loss)
            loss.backward()

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exc = _raised(bad)
    assert "returned nan values" in str(exc)
    assert classify_error(exc) is None


def test_loss_nan_message():
    assert classify_error(ValueError("loss is nan at epoch 3"))["id"] == "loss_not_finite"


# ── wiring, files, packages, policy ───────────────────────────────────────


def test_missing_input_port_only_when_it_is_a_declared_unconnected_port():
    exc = KeyError("tensor")
    assert classify_error(exc, input_ports=["tensor"], provided_inputs=[]) == {
        "id": "input_not_connected", "values": {"port": "tensor"}}
    # Connected, or not a port at all: some other dict lookup failed.
    assert classify_error(exc, input_ports=["tensor"], provided_inputs=["tensor"]) is None
    assert classify_error(KeyError("lr"), input_ports=["tensor"], provided_inputs=[]) is None
    assert classify_error(exc) is None


def test_file_not_found(tmp_path):
    missing = tmp_path / "nope.csv"
    h = _hint(lambda: open(missing))
    assert h == {"id": "file_not_found", "values": {"path": str(missing)}}


def test_missing_optional_package():
    h = _hint(lambda: __import__("codefyui_no_such_package_xyz"))
    assert h == {"id": "missing_package", "values": {"package": "codefyui_no_such_package_xyz"}}


def test_missing_pack():
    from app.core.packs import PackMissingError
    exc = PackMissingError("word-vectors", "needs the word vectors")
    assert classify_error(exc) == {"id": "missing_pack", "values": {"pack": "word-vectors"}}


def test_script_policy_refusal():
    from app.core.script_policy import ScriptPolicyError
    assert classify_error(ScriptPolicyError("import os is refused"))["id"] == "script_policy"


# ── no guessing ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("exc", [
    RuntimeError("something nobody has seen before"),
    ValueError("epochs must be positive"),
    ZeroDivisionError("division by zero"),
    KeyError("x"),
])
def test_unknown_errors_get_no_hint(exc):
    assert classify_error(exc) is None


def test_every_declared_id_is_produced_and_every_produced_id_is_declared(tmp_path):
    # One real failure per branch of the classifier. Equality, not subset:
    # an id in HINT_IDS that no rule returns is as wrong as the reverse.
    class ScriptPolicyError(Exception):
        pass

    class PackMissingError(Exception):
        pass

    image = torch.randn(8, 1, 28, 30)
    logits = torch.randn(4, 10)
    cases = [
        classify_error(_raised(lambda: nn.Linear(1024, 10)(torch.randn(64, 3136))),
                       node_type="Linear"),
        classify_error(_raised(lambda: nn.Linear(28, 10)(image)), node_type="Linear",
                       input_meta=describe_inputs({"tensor": image})),
        _hint(lambda: torch.randn(2, 3) @ torch.randn(4, 5), node_type="MatMul"),
        _hint(lambda: nn.Conv2d(3, 16, 3)(torch.randn(8, 1, 28, 28))),
        _hint(lambda: nn.BatchNorm2d(16).eval()(torch.randn(2, 8, 4, 4))),
        _hint(lambda: nn.Conv2d(1, 4, 3)(torch.randn(28))),
        _hint(lambda: torch.randn(2, 3) + torch.randn(2, 4)),
        _hint(lambda: torch.cat([torch.randn(2, 3), torch.randn(2, 4)], dim=0)),
        _hint(lambda: F.cross_entropy(torch.randn(4, 10), torch.tensor([1, 2, 3]))),
        _hint(lambda: torch.randn(2, 3).reshape(4, 2)),
        _hint(lambda: F.cross_entropy(logits, torch.tensor([1., 2., 3., 4.])), node_type="Loss"),
        _hint(lambda: nn.CrossEntropyLoss()(logits, torch.tensor([[1], [2], [3], [4]]))),
        _hint(lambda: nn.Linear(4, 2)(torch.ones(1, 4, dtype=torch.long))),
        _hint(lambda: nn.Embedding(100, 8)(torch.tensor([5., 1.]))),
        _hint(lambda: F.cross_entropy(logits, torch.tensor([1, 2, 3, 12]))),
        _hint(lambda: nn.Embedding(100, 8)(torch.tensor([200])), node_type="Embedding"),
        _hint(lambda: torch.ones(2) + torch.ones(2, device="meta")),
        classify_error(NodeOOMError("x", node_id="1", node_type="Linear", device="cuda:0")),
        classify_error(ValueError("loss is nan at epoch 3")),
        classify_error(KeyError("tensor"), input_ports=["tensor"], provided_inputs=[]),
        _hint(lambda: open(tmp_path / "missing.txt")),
        classify_error(ModuleNotFoundError("No module named 'sklearn'", name="sklearn")),
        classify_error(PackMissingError("needs pack=vision-extra")),
        classify_error(ScriptPolicyError("import os is not allowed")),
    ]
    produced = [c["id"] for c in cases if c]
    assert len(produced) == len(cases), cases
    assert set(produced) == set(HINT_IDS)


def test_describe_inputs_skips_non_tensors():
    meta = describe_inputs({"tensor": torch.zeros(2, 3), "model": nn.Linear(1, 1), "n": 3})
    assert meta == {"tensor": {"shape": [2, 3], "dtype": "float32", "device": "cpu"}}


# ── the payload the client receives ───────────────────────────────────────


def test_error_fields_carries_the_hint_and_the_cap_keeps_it():
    hint = {"id": "linear_in_features", "values": {"got": 3136, "expected": 1024}}
    fields = error_fields("error", {"error": "x", "error_type": "RuntimeError", "hint": hint})
    assert fields["hint"] == hint
    capped = cap_event_payload({"node_id": "1", "status": "error",
                                "error": "y" * 5000, "hint": hint}, cap_bytes=200)
    assert capped.get("hint") == hint
    assert "hint" not in error_fields("error", {"error": "x"})


def test_a_hint_value_is_bounded_in_the_hint_and_in_the_payload():
    import json

    from app.core.error_hints import HINT_VALUE_MAX_CHARS

    hint = classify_error(FileNotFoundError(2, "not found", "x" * 5000 + "/data.csv"))
    assert hint["id"] == "file_not_found"
    path = hint["values"]["path"]
    assert len(path) == HINT_VALUE_MAX_CHARS and path.endswith("/data.csv")

    # A hint built elsewhere is bounded where the payload is built.
    huge = {"id": "file_not_found", "values": {"path": "p" * 5000, "nested": {"a": 1},
                                               **{f"k{i}": i for i in range(50)}}}
    fields = error_fields("error", {"error": "x", "hint": huge})
    assert len(json.dumps(fields["hint"])) < 1000
    assert "nested" not in fields["hint"]["values"]

    # And the elided marker respects its own cap: the hint is dropped
    # before the marker is allowed to exceed it.
    for cap in (200, 400, 4000):
        capped = cap_event_payload({"node_id": "1", "status": "error",
                                    "error": "y" * 50000, "hint": huge}, cap_bytes=cap)
        assert len(json.dumps(capped).encode()) <= cap


class _LinearLike(BaseNode):
    NODE_NAME = "_HintTestMatMul"
    CATEGORY = "Test"
    DESCRIPTION = "Applies a Linear(1024, 10) to its input"

    @classmethod
    def define_inputs(cls):
        return []

    @classmethod
    def define_outputs(cls):
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR)]

    def execute(self, inputs, params):
        return {"tensor": nn.Linear(1024, 10)(torch.randn(64, 3136))}


@pytest.mark.asyncio
async def test_engine_attaches_hint_to_the_node_error_payload():
    captured: dict = {}

    async def on_progress(node_id, status, data):
        if status == "error":
            captured.update(data or {})

    registry._nodes[_LinearLike.NODE_NAME] = _LinearLike
    try:
        await execute_graph(
            [{"id": "start", "type": "Start", "data": {"params": {}}},
             {"id": "1", "type": _LinearLike.NODE_NAME, "data": {"params": {}}}],
            [{"id": "e", "source": "start", "target": "1",
              "sourceHandle": "trigger", "type": "trigger"}],
            on_progress=on_progress,
            error_mode="continue",
        )
    finally:
        registry._nodes.pop(_LinearLike.NODE_NAME, None)
    # Not startswith: newer torch names the kernel first
    # ("addmm: mat1 and mat2 shapes cannot be multiplied ...").
    assert "mat1 and mat2 shapes cannot be multiplied" in captured["error"]
    assert captured["error_type"] == "RuntimeError"
    # Not a node called "Linear", so the generic matmul explanation.
    assert captured["hint"]["id"] == "matmul_shape"
    assert captured["hint"]["values"]["got"] == 3136


@pytest.mark.asyncio
async def test_engine_sends_no_hint_for_an_unknown_error():
    captured: dict = {}

    class _Odd(_LinearLike):
        NODE_NAME = "_HintTestOdd"

        def execute(self, inputs, params):
            raise RuntimeError("an error with no rule")

    async def on_progress(node_id, status, data):
        if status == "error":
            captured.update(data or {})

    registry._nodes[_Odd.NODE_NAME] = _Odd
    try:
        await execute_graph(
            [{"id": "start", "type": "Start", "data": {"params": {}}},
             {"id": "1", "type": _Odd.NODE_NAME, "data": {"params": {}}}],
            [{"id": "e", "source": "start", "target": "1",
              "sourceHandle": "trigger", "type": "trigger"}],
            on_progress=on_progress,
            error_mode="continue",
        )
    finally:
        registry._nodes.pop(_Odd.NODE_NAME, None)
    assert captured["error"] == "an error with no rule"
    assert "hint" not in captured
