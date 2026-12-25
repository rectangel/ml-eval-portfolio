"""Numerical analysis, statistical pitfall, and optimization verification audit.

Bridges ML Engineering & Math/Statistics evaluation standards:
1. Condition number blow-up: normal equations `inv(A^T A) A^T b` vs. SVD `lstsq`.
2. Overflow-safe Log-Sum-Exp trick vs. naive `log(sum(exp(x)))`.
3. Silent variance convention bug: `NumPy` (`ddof=0`) vs. `pandas` (`ddof=1`).
4. Multiple-testing false positive inflation + Benjamini-Hochberg FDR control.
5. Constrained optimization (`scipy.optimize.minimize`) + independent KKT/feasibility audit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats


def audit_least_squares_conditioning() -> dict[str, float]:
    """Compare normal equations `(A^T A)^-1 A^T b` against SVD `np.linalg.lstsq`."""
    # Ill-conditioned Vandermonde matrix where cond(A) ~ 1e6 -> cond(A^T A) ~ 1e12
    # (kept below 1/eps ~ 4.5e15 so cond(A^T A) accurately reflects cond(A)^2!)
    t = np.linspace(1.0, 1.4, 40)
    degree = 5
    A = np.vander(t, N=degree + 1, increasing=True)
    x_true = np.ones(degree + 1, dtype=np.float64)
    b = A @ x_true

    cond_A = float(np.linalg.cond(A))
    cond_AtA = float(np.linalg.cond(A.T @ A))

    x_normal = np.linalg.inv(A.T @ A) @ (A.T @ b)
    x_svd, *_ = np.linalg.lstsq(A, b, rcond=None)

    err_normal = float(np.linalg.norm(x_normal - x_true) / np.linalg.norm(x_true))
    err_svd = float(np.linalg.norm(x_svd - x_true) / np.linalg.norm(x_true))

    return {
        "cond_A": cond_A,
        "cond_AtA": cond_AtA,
        "rel_error_normal_eq": err_normal,
        "rel_error_svd_lstsq": err_svd,
    }


def logsumexp_naive(x: np.ndarray) -> float:
    """Naive computation prone to float64 overflow when max(x) > ~709."""
    return float(np.log(np.sum(np.exp(x))))


def logsumexp_stable(x: np.ndarray) -> float:
    """Overflow/underflow-safe shifted Log-Sum-Exp."""
    m = float(np.max(x))
    return float(m + np.log(np.sum(np.exp(x - m))))


def audit_ddof_discrepancy() -> dict[str, float]:
    """Highlight `np.std` (ddof=0) vs `pd.Series.std` (ddof=1) default mismatch."""
    values = np.array([10.0, 12.0, 15.0, 18.0, 20.0])
    np_default = float(np.std(values))  # ddof=0 (population)
    pd_default = float(pd.Series(values).std())  # ddof=1 (sample)
    np_sample = float(np.std(values, ddof=1))
    return {
        "numpy_default_ddof0": np_default,
        "pandas_default_ddof1": pd_default,
        "numpy_ddof1": np_sample,
        "abs_diff_defaults": float(abs(np_default - pd_default)),
    }


def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Return boolean mask of hypotheses rejected under Benjamini-Hochberg FDR."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    sorted_p = p[order]
    thresholds = (np.arange(1, m + 1) / m) * alpha
    passing = np.where(sorted_p <= thresholds)[0]

    rejected = np.zeros(m, dtype=bool)
    if len(passing) > 0:
        max_idx = int(passing[-1])
        rejected[order[: max_idx + 1]] = True
    return rejected


def audit_multiple_testing(
    n_null_tests: int = 40,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Show false-positive inflation on all-null tests and FDR control via BH."""
    rng = np.random.default_rng(seed)
    p_values = []
    for _ in range(n_null_tests):
        a = rng.normal(0.0, 1.0, size=30)
        b = rng.normal(0.0, 1.0, size=30)
        # Welch's t-test (equal_var=False) avoids assuming equal variance
        _, p_val = stats.ttest_ind(a, b, equal_var=False)
        p_values.append(float(p_val))

    p_arr = np.array(p_values)
    raw_rejections = int(np.sum(p_arr <= alpha))
    bonferroni_rejections = int(np.sum(p_arr <= alpha / n_null_tests))
    bh_rejections = int(np.sum(benjamini_hochberg(p_arr, alpha=alpha)))
    theoretical_fwer = float(1.0 - (1.0 - alpha) ** n_null_tests)

    return {
        "n_null_tests": n_null_tests,
        "theoretical_at_least_one_fp": theoretical_fwer,
        "raw_rejections_alpha_05": raw_rejections,
        "bonferroni_rejections": bonferroni_rejections,
        "bh_fdr_rejections": bh_rejections,
    }


def audit_constrained_optimization() -> dict[str, Any]:
    """Solve a convex QP and independently verify feasibility + KKT optimality.

    Problem:
        minimize   (x0 - 2)^2 + (x1 - 3)^2
        subject to x0 + x1 <= 4
                   x0 >= 0, x1 >= 0

    Analytic solution: unconstrained optimum (2, 3) violates x0 + x1 <= 4.
    Projecting onto x0 + x1 = 4 gives x* = (1.5, 2.5), f* = 0.5, lambda* = 1.0.
    """

    def objective(x: np.ndarray) -> float:
        return float((x[0] - 2.0) ** 2 + (x[1] - 3.0) ** 2)

    def grad(x: np.ndarray) -> np.ndarray:
        return np.array([2.0 * (x[0] - 2.0), 2.0 * (x[1] - 3.0)])

    constraints = [
        {"type": "ineq", "fun": lambda x: 4.0 - (x[0] + x[1])},  # g(x) = x0+x1-4 <= 0
    ]
    bounds = [(0.0, None), (0.0, None)]

    res = optimize.minimize(
        objective,
        x0=np.array([0.5, 0.5]),
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 200},
    )

    # Independent verification (never trust res.x without checking res.success & KKT!)
    x_star = res.x
    primal_violation = max(0.0, float(x_star[0] + x_star[1] - 4.0), float(-x_star[0]), float(-x_star[1]))
    analytic_x = np.array([1.5, 2.5])
    analytic_f = 0.5
    # Verify KKT stationarity with dual multiplier lambda* = 1.0 for x0 + x1 - 4 <= 0
    kkt_stationarity_residual = float(np.linalg.norm(grad(x_star) + 1.0 * np.array([1.0, 1.0])))
    complementary_slackness = float(abs(1.0 * (x_star[0] + x_star[1] - 4.0)))

    return {
        "solver_success": bool(res.success),
        "x_sol": [float(x_star[0]), float(x_star[1])],
        "objective_val": float(res.fun),
        "analytic_error_norm": float(np.linalg.norm(x_star - analytic_x)),
        "objective_error": float(abs(res.fun - analytic_f)),
        "primal_violation": primal_violation,
        "kkt_stationarity_residual": kkt_stationarity_residual,
        "complementary_slackness": complementary_slackness,
    }


def run_all_audits(output_dir: Path | None = None) -> dict[str, Any]:
    large_logits = np.array([1000.0, 1001.0, 1002.0])
    with np.errstate(over="ignore"):
        naive_lse = logsumexp_naive(large_logits)
    stable_lse = logsumexp_stable(large_logits)

    report = {
        "least_squares": audit_least_squares_conditioning(),
        "logsumexp": {
            "naive_is_finite": bool(np.isfinite(naive_lse)),
            "stable_value": stable_lse,
            "expected_value": float(1002.0 + np.log(np.exp(-2.0) + np.exp(-1.0) + 1.0)),
        },
        "ddof_mismatch": audit_ddof_discrepancy(),
        "multiple_testing": audit_multiple_testing(),
        "constrained_opt": audit_constrained_optimization(),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "numerical_stats_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report


def main() -> None:
    report = run_all_audits(output_dir=Path("outputs/03_numerical_stats_audit"))
    ls = report["least_squares"]
    print("=== Numerical & Statistics Audit ===")
    print(f"cond(A)={ls['cond_A']:.2e} vs cond(A^T A)={ls['cond_AtA']:.2e}")
    print(f"Normal eq rel error={ls['rel_error_normal_eq']:.2e} vs SVD lstsq={ls['rel_error_svd_lstsq']:.2e}")
    print(f"LogSumExp([1000,1001,1002]): naive_finite={report['logsumexp']['naive_is_finite']}, stable={report['logsumexp']['stable_value']:.6f}")
    print(f"ddof mismatch: np.std={report['ddof_mismatch']['numpy_default_ddof0']:.4f} vs pd.Series.std={report['ddof_mismatch']['pandas_default_ddof1']:.4f}")
    print(f"Multiple testing (40 nulls): raw={report['multiple_testing']['raw_rejections_alpha_05']}, Bonferroni={report['multiple_testing']['bonferroni_rejections']}, BH-FDR={report['multiple_testing']['bh_fdr_rejections']}")
    opt = report["constrained_opt"]
    print(f"Convex QP: success={opt['solver_success']}, x={opt['x_sol']}, KKT_residual={opt['kkt_stationarity_residual']:.2e}")


if __name__ == "__main__":
    main()
