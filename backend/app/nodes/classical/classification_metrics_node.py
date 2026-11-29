"""ClassificationMetricsNode — precision, recall, F1 and a confusion matrix.

Accuracy alone hides an imbalanced dataset: 95% accuracy on a 95/5 split is
the score of a model that always answers the majority class. This node gives
the per-class view next to it, with the same label handling as Accuracy.
"""

from __future__ import annotations

import math
from typing import Any

from ...core.node_base import (
    BaseNode,
    DataType,
    ParamDefinition,
    ParamType,
    PortDefinition,
)

from ._labels import label_strings

AVERAGES = ["macro", "micro", "weighted"]


def _sort_key(label: str) -> tuple[Any, ...]:
    """Numeric labels in numeric order, then everything else as text.

    The label itself breaks ties, so "1", "01" and "1.0" (distinct classes,
    equal as numbers) always come out in the same order; "nan" and "inf"
    sort as text, since NaN has no numeric order.
    """
    try:
        value = float(label)
    except ValueError:
        return (1, label)
    if not math.isfinite(value):
        return (1, label)
    return (0, value, label)


class ClassificationMetricsNode(BaseNode):
    NODE_NAME = "ClassificationMetrics"
    CATEGORY = "Classical"
    DESCRIPTION = "Precision, recall, F1 and a confusion matrix"
    DETAILS = (
        "The numbers of sklearn.metrics.precision_recall_fscore_support and "
        "confusion_matrix, computed directly. Labels are compared as strings, as "
        "in Accuracy, and the classes are every label seen in either list, in "
        "sorted order. average picks how per-class scores combine: macro (plain "
        "mean over classes), weighted (mean weighted by each class's true "
        "count) or micro (from the pooled counts; equals accuracy for "
        "single-label data). A class that is never predicted has precision 0, "
        "as in sklearn's zero_division=0. confusion_matrix is a [C, C] tensor: "
        "row = true class, column = predicted class. precision, recall and f1 "
        "are also recorded as run metrics."
    )
    KEYWORDS: tuple[str, ...] = (
        "precision", "recall", "F1", "f1_score", "F-score",
        "confusion matrix", "confusion_matrix", "sklearn.metrics",
        "precision_recall_fscore_support", "classification_report",
        "macro", "micro", "weighted", "精確率", "召回率", "混淆矩陣",
    )

    # Metrics go out through ``context.log_metric`` too; a cache hit would
    # skip that (see AccuracyNode).
    cacheable = False

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="predictions", data_type=DataType.LIST,
                           description="Predicted labels (length N)."),
            PortDefinition(name="labels", data_type=DataType.LIST,
                           description="Ground-truth labels (length N)."),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="precision", data_type=DataType.SCALAR,
                           description="Averaged precision in [0, 1]."),
            PortDefinition(name="recall", data_type=DataType.SCALAR,
                           description="Averaged recall in [0, 1]."),
            PortDefinition(name="f1", data_type=DataType.SCALAR,
                           description="Averaged F1 score in [0, 1]."),
            PortDefinition(name="per_class", data_type=DataType.LIST,
                           description="One row per class: class, precision, recall, f1, support."),
            PortDefinition(name="confusion_matrix", data_type=DataType.TENSOR,
                           description="[C, C] counts; row = true class, column = predicted."),
            PortDefinition(name="classes", data_type=DataType.LIST,
                           description="The class labels, in the matrix's order."),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="average",
                param_type=ParamType.SELECT,
                default="macro",
                options=list(AVERAGES),
                description="How per-class scores combine into one number",
            ),
        ]

    def execute(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        progress_callback: Any | None = None,
        *,
        context: Any = None,
    ) -> dict[str, Any]:
        import torch

        preds = inputs.get("predictions")
        labels = inputs.get("labels")
        if preds is None or labels is None:
            raise ValueError(
                "ClassificationMetrics requires `predictions` and `labels` inputs.")
        average = str(params.get("average", "macro") or "macro")
        if average not in AVERAGES:
            raise ValueError(
                f"ClassificationMetrics average: {average!r} is not one of {AVERAGES}.")

        p = label_strings(preds, "ClassificationMetrics predictions")
        y = label_strings(labels, "ClassificationMetrics labels")
        if len(p) != len(y):
            raise ValueError(
                f"ClassificationMetrics: length mismatch — predictions {len(p)} "
                f"vs labels {len(y)}.")
        if not p:
            raise ValueError("ClassificationMetrics: predictions and labels are empty.")

        classes = sorted(set(p) | set(y), key=_sort_key)
        index = {c: i for i, c in enumerate(classes)}
        n = len(classes)
        cm = torch.zeros(n, n, dtype=torch.int64)
        for yt, yp in zip(y, p):
            cm[index[yt], index[yp]] += 1

        tp = cm.diag().double()
        predicted = cm.sum(dim=0).double()
        support = cm.sum(dim=1).double()

        def ratio(a, b):
            safe = torch.where(b > 0, b, torch.ones_like(b))
            return torch.where(b > 0, a / safe, torch.zeros_like(a))

        prec = ratio(tp, predicted)
        rec = ratio(tp, support)
        f1 = ratio(2 * prec * rec, prec + rec)

        if average == "micro":
            total_tp = tp.sum()
            micro_p = float(total_tp / predicted.sum())
            micro_r = float(total_tp / support.sum())
            precision, recall = micro_p, micro_r
            f1_avg = (2 * micro_p * micro_r / (micro_p + micro_r)
                      if micro_p + micro_r > 0 else 0.0)
        else:
            # Classes that appear only among the predictions have support 0;
            # sklearn still counts them in a macro mean, and so do we.
            w = (support / support.sum()) if average == "weighted" else torch.full((n,), 1.0 / n, dtype=torch.float64)
            precision = float((prec * w).sum())
            recall = float((rec * w).sum())
            f1_avg = float((f1 * w).sum())

        per_class = [
            {"class": c, "precision": float(prec[i]), "recall": float(rec[i]),
             "f1": float(f1[i]), "support": int(support[i])}
            for i, c in enumerate(classes)
        ]
        if context is not None:
            context.log_metric("precision", precision, 0)
            context.log_metric("recall", recall, 0)
            context.log_metric("f1", f1_avg, 0)
        return {
            "precision": precision,
            "recall": recall,
            "f1": float(f1_avg),
            "per_class": per_class,
            "confusion_matrix": cm,
            "classes": list(classes),
        }
