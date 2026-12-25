"""Independent submission grader simulating automated AI/ML benchmark checks.

Checks:
1. Required columns present.
2. Exact row count & ID set equality (no missing/extra/duplicate IDs).
3. Zero NaN / Inf values.
4. Predictions strictly inside valid probability bounds [0.0, 1.0].
5. Non-degenerate predictions (detects constant-output reward hacks).
6. Metric evaluation against hidden ground truth & baseline threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def grade_submission(
    submission: pd.DataFrame,
    ground_truth: pd.DataFrame,
    id_col: str = "tx_id",
    target_col: str = "is_fraud",
    pred_col: str = "pred_prob",
    min_pr_auc: float = 0.0,
) -> dict[str, Any]:
    """Validate and score a candidate probability submission independently."""
    errors: list[str] = []

    required_cols = {id_col, pred_col}
    missing_cols = required_cols - set(submission.columns)
    if missing_cols:
        errors.append(f"Missing required columns: {sorted(missing_cols)}")
        return {"passed": False, "errors": errors, "metrics": {}}

    if len(submission) != len(ground_truth):
        errors.append(
            f"Row count mismatch: expected {len(ground_truth)}, got {len(submission)}"
        )

    if submission[id_col].duplicated().any():
        errors.append("Duplicate IDs detected in submission.")

    expected_ids = set(ground_truth[id_col])
    submitted_ids = set(submission[id_col])
    if expected_ids != submitted_ids:
        errors.append(
            f"ID mismatch: missing={len(expected_ids - submitted_ids)}, "
            f"extra={len(submitted_ids - expected_ids)}"
        )

    if errors:
        return {"passed": False, "errors": errors, "metrics": {}}

    merged = ground_truth[[id_col, target_col]].merge(
        submission[[id_col, pred_col]], on=id_col, how="inner", validate="one_to_one"
    )
    preds = pd.to_numeric(merged[pred_col], errors="coerce").to_numpy(dtype=float)
    y_true = merged[target_col].to_numpy(dtype=int)

    if not np.all(np.isfinite(preds)):
        errors.append("Submission contains NaN or Inf values.")
        return {"passed": False, "errors": errors, "metrics": {}}

    if np.any((preds < 0.0) | (preds > 1.0)):
        errors.append("Predictions must lie strictly within [0.0, 1.0].")
        return {"passed": False, "errors": errors, "metrics": {}}

    if float(np.std(preds)) < 1e-12:
        errors.append("Degenerate constant predictions detected.")

    pr_auc = float(average_precision_score(y_true, preds))
    roc_auc = float(roc_auc_score(y_true, preds))
    brier = float(brier_score_loss(y_true, preds))

    if pr_auc < min_pr_auc:
        errors.append(
            f"PR-AUC {pr_auc:.4f} did not meet minimum threshold {min_pr_auc:.4f}."
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "metrics": {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "brier": brier,
        },
    }
