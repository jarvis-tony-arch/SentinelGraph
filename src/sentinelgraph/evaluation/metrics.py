"""Compare detections with red-team ground truth.

Phase 1 scope: a user-level, in-sample sanity check. The model is scored on
the same users it was fitted on, so these numbers are NOT a held-out
evaluation. The time-split, user-day harness with baselines and confidence
intervals replaces this in Phase 3.
"""

from typing import Any

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_detections(
    scored_users: pd.DataFrame,
    redteam_users: set[str],
    flagged_by_rules: set[str] | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compare model output with known compromised accounts.

    Only red-team users that appear in ``scored_users`` can be detected, so
    recall is computed against that observable subset.

    Args:
        scored_users: Output of :func:`sentinelgraph.models.anomaly_detector.score_users`.
        redteam_users: Accounts known to be compromised.
        flagged_by_rules: Optional users flagged by rule-based alerts.
        top_k: Size of the ranked list used for ``precision_at_k``.
    """
    labels = scored_users["source_user"].isin(redteam_users)
    predicted = scored_users["is_anomaly"].astype(bool)
    true_positives = int((labels & predicted).sum())
    n_positive = int(labels.sum())
    n_predicted = int(predicted.sum())

    precision = true_positives / n_predicted if n_predicted else 0.0
    recall = true_positives / n_positive if n_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    ranked = scored_users.sort_values("anomaly_score", ascending=False)
    k = min(top_k, len(ranked))
    hits_at_k = int(ranked.head(k)["source_user"].isin(redteam_users).sum())

    result: dict[str, Any] = {
        "users_scored": len(scored_users),
        "redteam_users_total": len(redteam_users),
        "redteam_users_observed": n_positive,
        "users_flagged": n_predicted,
        "true_positives": true_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        f"precision_at_{k}": hits_at_k / k if k else 0.0,
    }

    # Ranking metrics are only defined when both classes are present.
    if 0 < n_positive < len(labels):
        result["roc_auc"] = float(roc_auc_score(labels, scored_users["anomaly_score"]))
        result["average_precision"] = float(
            average_precision_score(labels, scored_users["anomaly_score"])
        )

    if flagged_by_rules is not None:
        observed = set(scored_users.loc[labels, "source_user"])
        result["rule_recall"] = (
            len(observed & flagged_by_rules) / len(observed) if observed else 0.0
        )

    result["detected_redteam_users"] = sorted(scored_users.loc[labels & predicted, "source_user"])
    result["missed_redteam_users"] = sorted(scored_users.loc[labels & ~predicted, "source_user"])
    return result
