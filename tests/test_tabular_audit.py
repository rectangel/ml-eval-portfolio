"""Unit tests enforcing leakage-free tabular ML & independent grader integrity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tabular_leakage_audit.data_gen import (
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    ID_COLUMN,
    LEAKY_PROXY_COLUMN,
    TARGET_COLUMN,
    generate_fraud_dataset,
)
from tabular_leakage_audit.grader import grade_submission
from tabular_leakage_audit.pipeline import (
    build_clean_pipeline,
    run_audit,
    split_train_test_by_group,
)


def test_clean_features_exclude_leaky_proxy_and_ids() -> None:
    assert LEAKY_PROXY_COLUMN not in FEATURE_COLUMNS
    assert TARGET_COLUMN not in FEATURE_COLUMNS
    assert GROUP_COLUMN not in FEATURE_COLUMNS
    assert ID_COLUMN not in FEATURE_COLUMNS


def test_group_split_has_zero_user_overlap() -> None:
    df = generate_fraud_dataset(n_users=120, seed=7)
    train_df, test_df = split_train_test_by_group(df, test_size=0.25, seed=7)
    overlap = set(train_df[GROUP_COLUMN]).intersection(set(test_df[GROUP_COLUMN]))
    assert not overlap
    assert len(train_df) + len(test_df) == len(df)


def test_pipeline_handles_unseen_categories_without_crashing() -> None:
    df = generate_fraud_dataset(n_users=80, seed=11)
    train_df, test_df = split_train_test_by_group(df, test_size=0.25, seed=11)
    test_unseen = test_df.copy()
    test_unseen["region"] = "BRAND_NEW_REGION"
    test_unseen["device_token"] = "tok_unseen_999"

    pipe = build_clean_pipeline(model_name="logreg", seed=11)
    pipe.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].to_numpy())
    probs = pipe.predict_proba(test_unseen[FEATURE_COLUMNS])[:, 1]
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_end_to_end_audit_shows_leakage_inflation_and_passes_grader() -> None:
    report = run_audit(output_dir=None, seed=42)
    assert report["grader_report"]["passed"] is True
    # Leaky CV (post-outcome proxy + pre-split scaling + row split) artificially inflates score
    assert report["leaky_cv"]["cv_pr_auc_mean"] > report["clean_logreg_cv"]["cv_pr_auc_mean"] + 0.20
    # Clean model beats dummy prior baseline meaningfully on PR-AUC
    assert report["clean_logreg_cv"]["cv_pr_auc_mean"] > report["dummy_cv"]["cv_pr_auc_mean"] + 0.15


def test_grader_catches_invalid_submissions() -> None:
    truth = pd.DataFrame(
        {ID_COLUMN: ["tx_1", "tx_2", "tx_3", "tx_4"], TARGET_COLUMN: [0, 1, 0, 1]}
    )

    # 1. Missing column
    bad_col = pd.DataFrame({ID_COLUMN: truth[ID_COLUMN], "wrong": [0.1, 0.9, 0.2, 0.8]})
    assert not grade_submission(bad_col, truth)["passed"]

    # 2. Duplicate ID
    bad_dup = pd.DataFrame(
        {ID_COLUMN: ["tx_1", "tx_1", "tx_3", "tx_4"], "pred_prob": [0.1, 0.9, 0.2, 0.8]}
    )
    assert not grade_submission(bad_dup, truth)["passed"]

    # 3. NaN prediction
    bad_nan = pd.DataFrame(
        {ID_COLUMN: truth[ID_COLUMN], "pred_prob": [0.1, np.nan, 0.2, 0.8]}
    )
    assert not grade_submission(bad_nan, truth)["passed"]

    # 4. Out-of-bounds probability
    bad_range = pd.DataFrame(
        {ID_COLUMN: truth[ID_COLUMN], "pred_prob": [-0.1, 1.2, 0.2, 0.8]}
    )
    assert not grade_submission(bad_range, truth)["passed"]

    # 5. Degenerate constant predictions (reward hack)
    bad_const = pd.DataFrame(
        {ID_COLUMN: truth[ID_COLUMN], "pred_prob": [0.5, 0.5, 0.5, 0.5]}
    )
    assert not grade_submission(bad_const, truth)["passed"]

    # 6. Valid shuffled order passes (alignment by ID, not row position!)
    good_shuffled = pd.DataFrame(
        {ID_COLUMN: ["tx_4", "tx_2", "tx_1", "tx_3"], "pred_prob": [0.9, 0.8, 0.1, 0.2]}
    )
    res = grade_submission(good_shuffled, truth, min_pr_auc=0.9)
    assert res["passed"] is True
    assert res["metrics"]["pr_auc"] == 1.0
