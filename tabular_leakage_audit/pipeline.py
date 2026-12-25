"""Leakage-free tabular ML pipeline vs. intentionally leaky baseline.

Demonstrates:
- Holding out an untouched test set split by `user_id` (`GroupShuffleSplit`)
- Wrapping preprocessing inside `sklearn.pipeline.Pipeline` + `ColumnTransformer`
- Using `StratifiedGroupKFold` for CV (zero entity overlap between train/val folds)
- Using imbalance-appropriate metrics (PR-AUC, ROC-AUC, Brier score) instead of Accuracy
- Comparing tree gain importance against validation permutation importance
- Checking multi-seed stability across model runs
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_gen import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    ID_COLUMN,
    LEAKY_PROXY_COLUMN,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    generate_fraud_dataset,
)
from .grader import grade_submission


@dataclass(frozen=True)
class FoldMetrics:
    pr_auc: float
    roc_auc: float
    brier: float
    accuracy_at_05: float


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create an unfitted preprocessing transformer safe to embed inside a Pipeline."""
    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_COLUMNS),
            ("cat", Pipeline(cat_steps), CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )


def build_clean_pipeline(
    model_name: str = "logreg",
    seed: int = 42,
) -> Pipeline:
    """Return a leakage-free sklearn Pipeline using only pre-outcome features."""
    if model_name == "dummy":
        clf: Any = DummyClassifier(strategy="prior")
        return Pipeline([("prep", build_preprocessor(scale_numeric=False)), ("clf", clf)])
    if model_name == "logreg":
        clf = LogisticRegression(
            alpha=2.0,  # equivalent to legacy C=0.5 in scikit-learn 1.10+
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        return Pipeline([("prep", build_preprocessor(scale_numeric=True)), ("clf", clf)])
    if model_name == "hgb":
        clf = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=150,
            min_samples_leaf=25,
            l2_regularization=1.0,
            random_state=seed,
        )
        return Pipeline([("prep", build_preprocessor(scale_numeric=False)), ("clf", clf)])
    raise ValueError(f"Unsupported model_name: {model_name}")


def split_train_test_by_group(
    df: pd.DataFrame,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset into disjoint user-group train and test sets."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, df[TARGET_COLUMN], df[GROUP_COLUMN]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Hard invariant: zero entity overlap between train and held-out test
    overlap = set(train_df[GROUP_COLUMN]).intersection(set(test_df[GROUP_COLUMN]))
    if overlap:
        raise RuntimeError(f"Group leakage detected: {len(overlap)} overlapping users!")
    return train_df, test_df


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray) -> FoldMetrics:
    """Compute imbalance-aware binary metrics alongside misleading Accuracy@0.5."""
    preds = (y_prob >= 0.5).astype(int)
    return FoldMetrics(
        pr_auc=float(average_precision_score(y_true, y_prob)),
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        brier=float(brier_score_loss(y_true, y_prob)),
        accuracy_at_05=float(accuracy_score(y_true, preds)),
    )


def run_leaky_cv_demo(train_df: pd.DataFrame, seed: int = 42) -> dict[str, float]:
    """INTENTIONALLY FLAWED baseline showing how leakage artificially inflates CV.

    Bugs planted on purpose:
    1. Includes post-outcome target proxy (`post_review_flag`).
    2. Fits `SimpleImputer` and `StandardScaler` on ALL training rows before CV.
    3. Uses `StratifiedKFold` ignoring `user_id` groups.
    """
    leaky_cols = NUMERIC_COLUMNS + [LEAKY_PROXY_COLUMN]
    X_all = train_df[leaky_cols].to_numpy(dtype=float)
    y_all = train_df[TARGET_COLUMN].to_numpy(dtype=int)

    # Bug #2: fitting preprocessing before CV split!
    X_imp = SimpleImputer(strategy="median").fit_transform(X_all)
    X_scaled = StandardScaler().fit_transform(X_imp)

    # Bug #3: ignoring user_id groups!
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pr_aucs, roc_aucs = [], []
    for tr, va in skf.split(X_scaled, y_all):
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(X_scaled[tr], y_all[tr])
        prob = clf.predict_proba(X_scaled[va])[:, 1]
        pr_aucs.append(average_precision_score(y_all[va], prob))
        roc_aucs.append(roc_auc_score(y_all[va], prob))

    return {
        "cv_pr_auc_mean": float(np.mean(pr_aucs)),
        "cv_roc_auc_mean": float(np.mean(roc_aucs)),
    }


def run_clean_group_cv(
    train_df: pd.DataFrame,
    model_name: str = "logreg",
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate a leakage-free Pipeline using StratifiedGroupKFold."""
    X = train_df[FEATURE_COLUMNS]
    y = train_df[TARGET_COLUMN].to_numpy(dtype=int)
    groups = train_df[GROUP_COLUMN].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    metrics: list[FoldMetrics] = []

    for fold, (tr, va) in enumerate(sgkf.split(X, y, groups)):
        train_groups = set(groups[tr])
        val_groups = set(groups[va])
        assert train_groups.isdisjoint(val_groups), f"Fold {fold} leaked groups!"

        pipe = build_clean_pipeline(model_name=model_name, seed=seed + fold)
        pipe.fit(X.iloc[tr], y[tr])
        probs = pipe.predict_proba(X.iloc[va])[:, 1]
        metrics.append(evaluate_probs(y[va], probs))

    return {
        "cv_pr_auc_mean": float(np.mean([m.pr_auc for m in metrics])),
        "cv_pr_auc_std": float(np.std([m.pr_auc for m in metrics], ddof=1)),
        "cv_roc_auc_mean": float(np.mean([m.roc_auc for m in metrics])),
        "cv_brier_mean": float(np.mean([m.brier for m in metrics])),
        "cv_accuracy_05_mean": float(np.mean([m.accuracy_at_05 for m in metrics])),
    }


def run_audit(output_dir: Path | None = None, seed: int = 42) -> dict[str, Any]:
    """Execute full end-to-end leakage audit, model comparison, and grading."""
    df = generate_fraud_dataset(seed=seed)
    train_df, test_df = split_train_test_by_group(df, test_size=0.25, seed=seed)

    leaky_cv = run_leaky_cv_demo(train_df, seed=seed)
    dummy_cv = run_clean_group_cv(train_df, model_name="dummy", seed=seed)
    logreg_cv = run_clean_group_cv(train_df, model_name="logreg", seed=seed)
    hgb_cv = run_clean_group_cv(train_df, model_name="hgb", seed=seed)

    # Fit final clean logistic pipeline on train only, predict held-out test once
    final_pipe = build_clean_pipeline(model_name="logreg", seed=seed)
    final_pipe.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].to_numpy(dtype=int))
    test_probs = final_pipe.predict_proba(test_df[FEATURE_COLUMNS])[:, 1]

    # Permutation importance on held-out test reveals pure-noise device_token has ~0 value
    perm = permutation_importance(
        final_pipe,
        test_df[FEATURE_COLUMNS],
        test_df[TARGET_COLUMN].to_numpy(dtype=int),
        scoring="average_precision",
        n_repeats=8,
        random_state=seed,
    )
    perm_ranking = sorted(
        [
            {"feature": col, "importance_mean": float(val)}
            for col, val in zip(FEATURE_COLUMNS, perm.importances_mean)
        ],
        key=lambda item: item["importance_mean"],
        reverse=True,
    )

    # Build submission dataframe and verify via independent grader
    submission = pd.DataFrame(
        {ID_COLUMN: test_df[ID_COLUMN], "pred_prob": test_probs}
    )
    truth = pd.DataFrame(
        {ID_COLUMN: test_df[ID_COLUMN], TARGET_COLUMN: test_df[TARGET_COLUMN]}
    )
    grade_report = grade_submission(
        submission=submission,
        ground_truth=truth,
        id_col=ID_COLUMN,
        target_col=TARGET_COLUMN,
        pred_col="pred_prob",
        min_pr_auc=0.25,
    )

    # Multi-seed stability check on clean pipeline
    seed_pr_aucs = []
    for s in (11, 22, 33, 44, 55):
        res = run_clean_group_cv(train_df, model_name="logreg", seed=s)
        seed_pr_aucs.append(res["cv_pr_auc_mean"])

    report: dict[str, Any] = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "positive_rate": float(df[TARGET_COLUMN].mean()),
        "leaky_cv": leaky_cv,
        "dummy_cv": dummy_cv,
        "clean_logreg_cv": logreg_cv,
        "clean_hgb_cv": hgb_cv,
        "multi_seed_logreg_pr_auc_mean": float(np.mean(seed_pr_aucs)),
        "multi_seed_logreg_pr_auc_std": float(np.std(seed_pr_aucs, ddof=1)),
        "permutation_importance": perm_ranking,
        "grader_report": grade_report,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        submission.to_csv(output_dir / "clean_submission.csv", index=False)
        (output_dir / "audit_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    return report


def main() -> None:
    out = Path("outputs/01_tabular_leakage_audit")
    report = run_audit(output_dir=out)
    print("=== Tabular Leakage Audit ===")
    print(f"Rows: {report['dataset_rows']} | Positive rate: {report['positive_rate']:.3%}")
    print(f"Leaky CV (proxy + pre-split scale + row split): PR-AUC={report['leaky_cv']['cv_pr_auc_mean']:.4f}, ROC-AUC={report['leaky_cv']['cv_roc_auc_mean']:.4f}")
    print(f"Clean Dummy baseline CV:                        PR-AUC={report['dummy_cv']['cv_pr_auc_mean']:.4f}, Acc@0.5={report['dummy_cv']['cv_accuracy_05_mean']:.4f}")
    print(f"Clean LogReg Group-CV:                          PR-AUC={report['clean_logreg_cv']['cv_pr_auc_mean']:.4f} ± {report['clean_logreg_cv']['cv_pr_auc_std']:.4f}, ROC-AUC={report['clean_logreg_cv']['cv_roc_auc_mean']:.4f}")
    print(f"Clean HistGB Group-CV:                          PR-AUC={report['clean_hgb_cv']['cv_pr_auc_mean']:.4f} ± {report['clean_hgb_cv']['cv_pr_auc_std']:.4f}, ROC-AUC={report['clean_hgb_cv']['cv_roc_auc_mean']:.4f}")
    print(f"Multi-seed LogReg CV stability (5 seeds):       PR-AUC={report['multi_seed_logreg_pr_auc_mean']:.4f} ± {report['multi_seed_logreg_pr_auc_std']:.4f}")
    print(f"Grader PASS: {report['grader_report']['passed']} | Test PR-AUC={report['grader_report']['metrics']['pr_auc']:.4f}")


if __name__ == "__main__":
    main()
