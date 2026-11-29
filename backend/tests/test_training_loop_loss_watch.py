"""TrainingLoop tells the user, once, when the loss stops being a number.

The watcher only reads loss values the loop already converted to floats, so
a diverging run must produce identical metrics and weights with the watcher
on and off. Detection is checked against a run whose divergence epoch is
known (see ``_first_nan_epoch``).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from app.core.output_entries import build_node_output_entries
from app.nodes.training import loss_watch
from app.nodes.training.loss_watch import LOSS_NOT_FINITE, LOSS_NOTE_PREFIX
from app.nodes.training.training_loop_node import TrainingLoopNode


class _Context:
    def __init__(self):
        self.current_node_id = "train"
        self.metrics = []
        self.warnings = []

    def should_stop(self):
        return False

    def log_metric(self, name, value, step, node_id=None):
        self.metrics.append((name, value, step))

    def log_warning(self, kind, detail, node_id=None):
        self.warnings.append((kind, detail))

    def can_record_artifacts(self):
        return False


def _diverging_run(params=None, lr=5.0):
    torch.manual_seed(0)
    x = torch.randn(16, 4) * 3
    y = torch.randn(16, 1) * 3
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y), batch_size=4)
    model = nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    context = _Context()
    result = TrainingLoopNode().execute(
        {"model": model, "dataloader": loader, "optimizer": optimizer,
         "loss_fn": nn.MSELoss()},
        {"epochs": 6, "device": "cpu", "batch_metrics": True,
         "log_interval": 1, **(params or {})},
        context=context,
    )
    return result, context, model


def _first_nan_epoch(losses):
    return next(i + 1 for i, v in enumerate(losses) if not math.isfinite(v))


def test_a_diverging_run_warns_exactly_once_with_where_it_happened():
    result, context, _ = _diverging_run()
    losses = result["losses"].tolist()
    assert not all(math.isfinite(v) for v in losses), losses  # it diverged
    batch_points = [(v, s) for n, v, s in context.metrics
                    if n == "train_loss_batch"]
    first_bad = next(i for i, (v, _) in enumerate(batch_points)
                     if not math.isfinite(v))
    _, first_bad_step = batch_points[first_bad]
    expected_epoch = (first_bad_step - 1) // 4 + 1
    expected_batch = (first_bad_step - 1) % 4 + 1
    assert expected_epoch <= _first_nan_epoch(losses)

    assert [k for k, _ in context.warnings] == [LOSS_NOT_FINITE]
    detail = context.warnings[0][1]
    assert f"epoch {expected_epoch}, batch {expected_batch}" in detail
    assert "learning rate 5" in detail
    # Only what is true for every optimizer: the value was SEEN there (the
    # watcher samples), and training may be unstable. An infinite loss can
    # still have finite gradients that improve the weights, so "no longer
    # being improved" would be false.
    assert "was first seen at" in detail
    assert "may be unstable" in detail
    assert "no longer" not in detail and "became" not in detail

    hint = result["__log_hint__"]
    assert hint["id"] == LOSS_NOT_FINITE
    assert hint["values"]["epoch"] == expected_epoch
    assert hint["values"]["step"] == expected_batch
    assert hint["values"]["lr"] == "5"
    assert math.isclose(float(hint["values"]["last_loss"]),
                        batch_points[first_bad - 1][0], rel_tol=1e-5)
    assert result["__log__"] == LOSS_NOTE_PREFIX + detail

    # The canvas text entry carries the hint, so the Log line can explain it.
    entries = build_node_output_entries("completed", result)
    text = [e for e in entries if e["output_kind"] == "text"]
    assert text and text[0]["hint"] == hint


def test_the_epoch_average_alone_still_catches_it():
    """Without per-batch metrics (the default) the epoch average reports it."""
    result, context, _ = _diverging_run({"batch_metrics": False})
    assert [k for k, _ in context.warnings] == [LOSS_NOT_FINITE]
    hint = result["__log_hint__"]
    # A throttled progress frame may see it first; never later than the
    # first epoch whose average is not finite.
    assert hint["values"]["epoch"] <= _first_nan_epoch(result["losses"].tolist())


def test_the_watcher_changes_no_result(monkeypatch):
    with_result, with_ctx, with_model = _diverging_run()
    monkeypatch.setattr(loss_watch, "ENABLED", False)
    without_result, without_ctx, without_model = _diverging_run()

    assert without_ctx.warnings == []
    assert "__log_hint__" not in without_result
    assert "__log__" not in without_result

    def same(a, b):
        return a == b or (math.isnan(a) and math.isnan(b))

    assert len(with_ctx.metrics) == len(without_ctx.metrics)
    for (n1, v1, s1), (n2, v2, s2) in zip(with_ctx.metrics, without_ctx.metrics):
        assert (n1, s1) == (n2, s2) and same(float(v1), float(v2))
    assert torch.allclose(with_result["losses"], without_result["losses"],
                          rtol=0, atol=0, equal_nan=True)
    for p1, p2 in zip(with_model.state_dict().values(),
                      without_model.state_dict().values()):
        assert torch.allclose(p1, p2, rtol=0, atol=0, equal_nan=True)


def test_a_healthy_run_says_nothing():
    result, context, _ = _diverging_run(lr=0.001)
    assert all(math.isfinite(v) for v in result["losses"].tolist())
    assert context.warnings == []
    assert "__log_hint__" not in result
