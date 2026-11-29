"""Tests for ClassificationMetricsNode, checked against scikit-learn."""

from __future__ import annotations

import pytest
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app.nodes.classical.classification_metrics_node import ClassificationMetricsNode


def _run(preds, labels, **params):
    return ClassificationMetricsNode().execute(
        {"predictions": preds, "labels": labels}, params)


_CASES = [
    ([0, 1, 1, 2, 2, 2, 0, 1], [0, 1, 2, 2, 2, 1, 1, 0]),
    # class 3 is predicted but never true; class 4 is true but never predicted
    ([0, 0, 3, 1, 1, 2, 2, 0, 1, 0], [0, 0, 1, 1, 4, 2, 2, 2, 1, 4]),
]


@pytest.mark.parametrize("average", ["macro", "micro", "weighted"])
@pytest.mark.parametrize("preds,labels", _CASES)
def test_matches_sklearn(preds, labels, average):
    out = _run(preds, labels, average=average)
    p, r, f, _ = precision_recall_fscore_support(
        labels, preds, average=average, zero_division=0)
    assert out["precision"] == pytest.approx(p)
    assert out["recall"] == pytest.approx(r)
    assert out["f1"] == pytest.approx(f)


@pytest.mark.parametrize("preds,labels", _CASES)
def test_per_class_and_matrix_match_sklearn(preds, labels):
    out = _run(preds, labels)
    classes = sorted(set(preds) | set(labels))
    assert out["classes"] == [str(c) for c in classes]
    p, r, f, s = precision_recall_fscore_support(
        labels, preds, labels=classes, average=None, zero_division=0)
    for row, pi, ri, fi, si in zip(out["per_class"], p, r, f, s):
        assert (row["precision"], row["recall"], row["f1"]) == pytest.approx((pi, ri, fi))
        assert row["support"] == si
    ref = torch.tensor(confusion_matrix(labels, preds, labels=classes))
    assert torch.equal(out["confusion_matrix"], ref)


def test_micro_equals_accuracy_on_single_label_data():
    preds, labels = _CASES[0]
    acc = sum(a == b for a, b in zip(preds, labels)) / len(preds)
    assert _run(preds, labels, average="micro")["f1"] == pytest.approx(acc)


def test_tensor_and_string_labels_agree():
    preds, labels = _CASES[0]
    a = _run(torch.tensor(preds).reshape(-1, 1), [str(v) for v in labels])
    b = _run(preds, labels)
    assert a["f1"] == pytest.approx(b["f1"])


def test_numeric_classes_sort_numerically():
    assert _run([10, 2, 1], [1, 2, 10])["classes"] == ["1", "2", "10"]


def test_length_mismatch_is_reported():
    with pytest.raises(ValueError, match="length mismatch"):
        _run([0, 1], [0])


def test_bad_average_names_the_param():
    with pytest.raises(ValueError, match="average"):
        _run([0], [0], average="samples")


def test_metrics_are_logged():
    logged = {}

    class _Ctx:
        def log_metric(self, name, value, step):
            logged[name] = value

    out = ClassificationMetricsNode().execute(
        {"predictions": [0, 1], "labels": [0, 0]}, {}, context=_Ctx())
    assert logged == {"precision": out["precision"], "recall": out["recall"], "f1": out["f1"]}


def test_class_order_does_not_depend_on_set_order():
    """"1", "01" and "1.0" are distinct classes with one numeric value; the
    order used to follow set iteration, which changes between processes."""
    from app.nodes.classical.classification_metrics_node import _sort_key

    labels = ["1.0", "01", "1", "nan", "b", "2", "inf"]
    want = ["01", "1", "1.0", "2", "b", "inf", "nan"]
    for perm in (labels, labels[::-1], sorted(labels)):
        assert sorted(perm, key=_sort_key) == want
    # At node level "1.0" is read as "1" (label_strings), so use "1e0".
    out = _run(["1", "01", "1e0"], ["1e0", "1", "01"])
    assert out["classes"] == ["01", "1", "1e0"]
