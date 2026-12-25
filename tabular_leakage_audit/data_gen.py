"""Deterministic synthetic dataset generator with realistic ML evaluation traps.

Included traps (mirroring real-world tabular & benchmark audits):
1. Repeated entity IDs (`user_id`) -> random K-Fold leaks user profiles across splits.
2. Class imbalance (~9% positive rate) -> Accuracy is misleading; use PR-AUC & Brier.
3. Missing values (MNAR-like) -> imputation must fit strictly inside each training fold.
4. High-cardinality random noise category (`device_token`) -> fools impurity importance.
5. Subtle post-outcome proxy column (`post_review_flag`) -> target leakage if kept!
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "tx_amount_log",
    "account_age_days",
    "tx_count_24h",
    "failed_logins_7d",
    "region",
    "device_token",
]
NUMERIC_COLUMNS = [
    "tx_amount_log",
    "account_age_days",
    "tx_count_24h",
    "failed_logins_7d",
]
CATEGORICAL_COLUMNS = ["region", "device_token"]
TARGET_COLUMN = "is_fraud"
GROUP_COLUMN = "user_id"
ID_COLUMN = "tx_id"
LEAKY_PROXY_COLUMN = "post_review_flag"


def generate_fraud_dataset(
    n_users: int = 300,
    tx_per_user_range: tuple[int, int] = (4, 10),
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic, grouped, imbalanced binary classification dataset.

    Each user has a persistent latent risk profile and multiple transactions.
    Splitting randomly by row instead of grouping by `user_id` leaks the user's
    risk profile directly from train into validation/test.
    """
    rng = np.random.default_rng(seed)

    regions = np.array(["ID", "SG", "MY", "US", "DE"])
    # High-cardinality pure-noise token to expose biased tree gain importance
    device_tokens = np.array([f"tok_{i:03d}" for i in range(120)])

    rows: list[dict[str, object]] = []
    tx_counter = 0

    for user_idx in range(n_users):
        user_id = f"user_{user_idx:04d}"
        user_risk = rng.normal(0.0, 1.3)
        account_age_base = float(rng.integers(5, 1200))
        region = str(rng.choice(regions, p=[0.35, 0.2, 0.15, 0.2, 0.1]))
        n_tx = int(rng.integers(tx_per_user_range[0], tx_per_user_range[1] + 1))

        for step in range(n_tx):
            tx_amount_log = float(rng.normal(3.6 + 0.35 * user_risk, 0.9))
            account_age_days = max(1.0, account_age_base + step * 3.0)
            tx_count_24h = float(rng.poisson(max(0.5, 1.5 + 0.9 * max(user_risk, -0.5))))
            failed_logins_7d = float(
                rng.poisson(max(0.1, 0.4 + 0.75 * max(user_risk, 0.0)))
            )

            logit = (
                -3.35
                + 0.85 * user_risk
                + 0.55 * (tx_amount_log - 3.6)
                + 0.48 * failed_logins_7d
                + 0.18 * tx_count_24h
                - 0.0012 * account_age_days
                + (0.45 if region == "US" else 0.0)
            )
            prob = 1.0 / (1.0 + np.exp(-logit))
            is_fraud = int(rng.random() < prob)

            # Informative missingness (missing more often on risky newer accounts)
            miss_prob = 0.08 + (0.14 if user_risk > 0.8 else 0.0)
            if rng.random() < miss_prob:
                account_age_val: float = float("nan")
            else:
                account_age_val = account_age_days

            if rng.random() < 0.05:
                tx_amount_val: float = float("nan")
            else:
                tx_amount_val = tx_amount_log

            # Post-outcome proxy trap: only populated after fraud team reviews outcome
            post_review_flag = int(
                rng.random() < (0.88 if is_fraud == 1 else 0.02)
            )

            rows.append(
                {
                    ID_COLUMN: f"tx_{tx_counter:06d}",
                    GROUP_COLUMN: user_id,
                    "tx_amount_log": tx_amount_val,
                    "account_age_days": account_age_val,
                    "tx_count_24h": tx_count_24h,
                    "failed_logins_7d": failed_logins_7d,
                    "region": region,
                    "device_token": str(rng.choice(device_tokens)),
                    LEAKY_PROXY_COLUMN: post_review_flag,
                    TARGET_COLUMN: is_fraud,
                }
            )
            tx_counter += 1

    return pd.DataFrame(rows)
