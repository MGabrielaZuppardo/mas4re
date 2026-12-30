"""Quality of the F/NF type and of the NFR category against the reference labels.

One rule holds for every metric here: each labelled requirement counts, also when the agents gave
no valid answer for it. A final failure is an error, never a guessed label, so it goes in a column
of its own (`FAILURE`) of the confusion matrix: the recall of the true class drops and no other
class receives a false positive.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

from domain.enums import NFRCategory, NFRGroup, RequirementType
from domain.models import ClassifiedRequirement, Requirement

logger = logging.getLogger(__name__)

FAILURE = "FAILURE"  # no valid answer after the retries
NO_CATEGORY = "NONE"  # predicted NF without a valid category
OUT_OF_GROUPS = "OUT"  # any answer that is not one of the six groups

_TYPES = [t.value for t in RequirementType]
_CATEGORIES = [c.value for c in NFRCategory.nfr_only()]
_GROUPS = [g.value for g in NFRGroup]


def _labelled(ground_truth: Sequence[Requirement]) -> list[Requirement]:
    return [r for r in ground_truth if r.metadata.get("label_type")]


def _predicted_category(prediction: ClassifiedRequirement | None) -> str:
    """The category code answered: "F" for a requirement called functional."""
    if prediction is None:
        return FAILURE
    if prediction.requirement_type is RequirementType.FUNCTIONAL:
        return RequirementType.FUNCTIONAL.value
    return prediction.nfr_category if prediction.nfr_category in _CATEGORIES else NO_CATEGORY


def _confusion(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, dict[str, int]]:
    """Reference class -> answer -> count; only the answers that occurred."""
    table: dict[str, dict[str, int]] = {}
    for (gold, answer), count in sorted(Counter(zip(y_true, y_pred, strict=True)).items()):
        table.setdefault(gold, {})[answer] = count
    return table


def _per_class(
    y_true: Sequence[str], y_pred: Sequence[str], labels: list[str]
) -> dict[str, dict[str, float]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        label: {
            "f1": round(float(f1[i]), 4),
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }


def _macro(per_class: dict[str, dict[str, float]]) -> dict[str, float]:
    """Mean over the classes present in the reference: an absent class has nothing to recover."""
    present = [scores for scores in per_class.values() if scores["support"]]
    return {
        **{
            name: round(float(np.mean([scores[name] for scores in present])), 4) if present else 0.0
            for name in ("f1", "precision", "recall")
        },
        "support": int(sum(scores["support"] for scores in present)),
    }


def compute_classification_metrics(
    predictions: Sequence[ClassifiedRequirement],
    ground_truth: Sequence[Requirement],
) -> dict[str, Any]:
    """F/NF quality over every labelled requirement.

    `mcc` is the Matthews coefficient of the confusion matrix with the failure column (Gorodkin's
    multiclass form, equal to the binary one when nothing failed). `mcc_original_proportion` weighs
    each requirement by `metadata["population_weight"]`, for a sample whose F/NF proportion differs
    from the dataset's; it is present only when every requirement has that weight.
    """
    labelled = _labelled(ground_truth)
    if not labelled:
        logger.warning("Nenhum requisito com rótulo F/NF para avaliar.")
        return {}

    by_id = {p.id: p for p in predictions}
    y_true = [r.metadata["label_type"] for r in labelled]
    y_pred = [by_id[r.id].requirement_type.value if r.id in by_id else FAILURE for r in labelled]
    n_failed = y_pred.count(FAILURE)

    present = [t for t in _TYPES if t in y_true or t in y_pred]

    def f1(average: str) -> float:
        return round(
            float(f1_score(y_true, y_pred, labels=present, average=average, zero_division=0)), 4
        )

    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": f1("macro"),
        "f1_weighted": f1("weighted"),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "n_evaluated": len(labelled),
        "n_failed": n_failed,
        "per_class": _per_class(y_true, y_pred, _TYPES),
        "confusion_matrix": _confusion(y_true, y_pred),
    }
    weights = [r.metadata.get("population_weight") for r in labelled]
    if all(w is not None for w in weights):
        metrics["mcc_original_proportion"] = round(
            float(matthews_corrcoef(y_true, y_pred, sample_weight=np.array(weights, dtype=float))),
            4,
        )
    logger.info(
        "Métricas F/NF | n=%d | falhas=%d | f1_macro=%.4f | mcc=%.4f",
        len(labelled),
        n_failed,
        metrics["f1_macro"],
        metrics["mcc"],
    )
    return metrics


def compute_subcategory_metrics(
    predictions: Sequence[ClassifiedRequirement],
    ground_truth: Sequence[Requirement],
) -> dict[str, dict[str, float]]:
    """Precision, recall and F1 of each original NFR category, descriptive only.

    Recall is over every reference NF of the category, including those called F and those that
    failed. Precision also counts the reference F that were given the category.
    """
    labelled = [r for r in _labelled(ground_truth) if r.metadata.get("label_category")]
    if not any(r.metadata["label_category"] in _CATEGORIES for r in labelled):
        logger.warning("Nenhum NF com subtipo de referência para avaliar.")
        return {}

    by_id = {p.id: p for p in predictions}
    y_true = [r.metadata["label_category"] for r in labelled]
    y_pred = [_predicted_category(by_id.get(r.id)) for r in labelled]
    per_class = _per_class(y_true, y_pred, _CATEGORIES)
    return {**per_class, "macro_avg": _macro(per_class)}


def compute_group_metrics(
    predictions: Sequence[ClassifiedRequirement],
    ground_truth: Sequence[Requirement],
) -> dict[str, Any]:
    """Multiclass MCC of the six ISO/IEC 25010 groups.

    Evaluated on the reference NF that belong to a group; L, O and SC have none and are reported
    only by category. Every answer that is not a group (F, L, O, SC, no category, failure) is an
    error and shares one column for the MCC; `confusion_matrix` shows each of them apart.
    """
    by_id = {p.id: p for p in predictions}
    y_true: list[str] = []
    y_pred: list[str] = []
    detail: list[str] = []
    for requirement in ground_truth:
        group = NFRGroup.of(requirement.metadata.get("label_category"))
        if group is None:
            continue
        answer = _predicted_category(by_id.get(requirement.id))
        answered_group = NFRGroup.of(answer)
        y_true.append(group.value)
        y_pred.append(answered_group.value if answered_group else OUT_OF_GROUPS)
        detail.append(answered_group.value if answered_group else answer)
    if not y_true:
        return {}

    per_class = _per_class(y_true, y_pred, _GROUPS)
    return {
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "f1_macro": _macro(per_class)["f1"],
        "n_evaluated": len(y_true),
        "n_predicted_functional": detail.count(RequirementType.FUNCTIONAL.value),
        "n_failed": detail.count(FAILURE),
        "per_class": per_class,
        "confusion_matrix": _confusion(y_true, detail),
    }
