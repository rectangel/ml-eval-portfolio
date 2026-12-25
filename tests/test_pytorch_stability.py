"""Unit tests for PyTorch training stability, bug traps, and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pytorch_stability_lab.train_pytorch import (
    demonstrate_broadcast_loss_bug,
    demonstrate_state_dict_aliasing_bug,
    train_and_evaluate,
    verify_one_batch_overfit,
)


def test_one_batch_overfit_sanity_check() -> None:
    res = verify_one_batch_overfit(seed=42)
    assert res["passed"] is True
    assert res["final_loss"] < 0.05


def test_state_dict_aliasing_bug_and_deepcopy_fix() -> None:
    res = demonstrate_state_dict_aliasing_bug()
    assert res["buggy_snapshot_overwritten"] is True
    assert res["deepcopy_snapshot_preserved"] is True


def test_broadcast_shape_trap_is_detected() -> None:
    res = demonstrate_broadcast_loss_bug()
    assert res["broadcasted_shape"] == [8, 8]
    assert res["expected_shape"] == [8, 1]
    assert res["strict_shape_check_passed"] is True


def test_pytorch_training_is_reproducible_across_runs() -> None:
    run_a = train_and_evaluate(seed=123, epochs=8, patience=5, output_dir=None)
    run_b = train_and_evaluate(seed=123, epochs=8, patience=5, output_dir=None)
    assert run_a["best_epoch"] == run_b["best_epoch"]
    assert np.isclose(
        run_a["best_val_loss"], run_b["best_val_loss"], rtol=1e-6, atol=1e-6
    )
    assert np.isclose(
        run_a["test_metrics"]["pr_auc"],
        run_b["test_metrics"]["pr_auc"],
        rtol=1e-6,
        atol=1e-6,
    )
