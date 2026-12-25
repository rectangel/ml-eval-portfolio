"""Unit tests for numerical stability, statistics traps, and optimization verification."""

from __future__ import annotations

import numpy as np

from numerical_stats_audit.audit import (
    audit_constrained_optimization,
    audit_ddof_discrepancy,
    audit_least_squares_conditioning,
    audit_multiple_testing,
    benjamini_hochberg,
    logsumexp_naive,
    logsumexp_stable,
)


def test_svd_lstsq_beats_normal_equations_on_ill_conditioned_matrix() -> None:
    res = audit_least_squares_conditioning()
    assert res["cond_AtA"] > res["cond_A"] ** 1.8
    assert res["rel_error_svd_lstsq"] < res["rel_error_normal_eq"]


def test_logsumexp_stable_avoids_overflow() -> None:
    x = np.array([1000.0, 1001.0, 1002.0])
    with np.errstate(over="ignore"):
        assert not np.isfinite(logsumexp_naive(x))
    stable = logsumexp_stable(x)
    expected = float(1002.0 + np.log(np.exp(-2.0) + np.exp(-1.0) + 1.0))
    assert np.isclose(stable, expected, rtol=1e-12, atol=1e-12)


def test_ddof_mismatch_documented_and_verified() -> None:
    res = audit_ddof_discrepancy()
    assert res["abs_diff_defaults"] > 0.2
    assert np.isclose(res["pandas_default_ddof1"], res["numpy_ddof1"], rtol=1e-12)


def test_benjamini_hochberg_fdr_logic() -> None:
    # Two strong signals + three null p-values
    p_vals = np.array([0.001, 0.015, 0.20, 0.45, 0.80])
    rejected = benjamini_hochberg(p_vals, alpha=0.05)
    assert rejected.tolist() == [True, True, False, False, False]

    mt = audit_multiple_testing(n_null_tests=40, alpha=0.05, seed=42)
    assert mt["bonferroni_rejections"] <= mt["raw_rejections_alpha_05"]
    assert mt["bh_fdr_rejections"] <= mt["raw_rejections_alpha_05"]


def test_constrained_qp_satisfies_feasibility_and_kkt_conditions() -> None:
    res = audit_constrained_optimization()
    assert res["solver_success"] is True
    assert res["primal_violation"] < 1e-8
    assert res["analytic_error_norm"] < 1e-6
    assert res["objective_error"] < 1e-6
    assert res["kkt_stationarity_residual"] < 1e-6
    assert res["complementary_slackness"] < 1e-6
