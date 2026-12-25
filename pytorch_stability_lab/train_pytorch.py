"""Modular PyTorch training loop and classic stability/bug diagnostics.

Demonstrates:
- Full deterministic seeding (`random`, `numpy`, `torch`, `DataLoader` generator)
- Explicit tensor shape checks preventing `(B,)` vs `(B, 1)` broadcasting bugs
- Raw logits fed directly into `BCEWithLogitsLoss` (no double sigmoid!)
- `AdamW` with decoupled weight decay excluding biases & LayerNorm parameters
- `copy.deepcopy(model.state_dict())` vs. the mutable `state_dict()` aliasing bug
- `loss.item()` logging (avoiding autograd computation graph retention / OOM)
- 1-batch overfit sanity test verifying model + loss + gradients before full run
- Early stopping strictly on validation loss with gradient clipping
- Optional `bfloat16` AMP when CUDA is available
"""

from __future__ import annotations

import copy
import json
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed: int = 42) -> None:
    """Pin Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ResidualMLP(nn.Module):
    """Compact MLP outputting raw logits (never sigmoid/softmax internally)."""

    def __init__(self, in_features: int, hidden_dim: int = 32, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),  # Raw logit
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_adamw_optimizer(
    model: nn.Module,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
) -> torch.optim.AdamW:
    """Exclude biases and LayerNorm weights from decoupled weight decay."""
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bias" in name or "norm" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def verify_one_batch_overfit(
    in_features: int = 12,
    batch_size: int = 16,
    steps: int = 150,
    seed: int = 42,
) -> dict[str, Any]:
    """Sanity check: a healthy network MUST memorize one tiny batch near loss=0."""
    seed_everything(seed)
    X = torch.randn(batch_size, in_features)
    y = torch.randint(0, 2, (batch_size,)).float().unsqueeze(1)  # Explicit (B, 1)

    model = ResidualMLP(in_features=in_features, hidden_dim=32, dropout=0.0)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_adamw_optimizer(model, lr=1e-2, weight_decay=0.0)

    losses: list[float] = []
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(X)
        assert logits.shape == y.shape, f"Shape mismatch: {logits.shape} vs {y.shape}"
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.item()))  # .item() avoids retaining autograd graph

    return {
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "passed": losses[-1] < 0.05,
    }


def demonstrate_state_dict_aliasing_bug(in_features: int = 6) -> dict[str, bool]:
    """Contrast buggy `model.state_dict()` reference vs. `copy.deepcopy()`."""
    seed_everything(7)
    model = nn.Linear(in_features, 1)
    buggy_snapshot = model.state_dict()
    safe_snapshot = copy.deepcopy(model.state_dict())
    initial_weight = model.weight.detach().clone()

    # Mutate weights in place as an optimizer step would
    with torch.no_grad():
        model.weight.add_(5.0)

    buggy_was_overwritten = not torch.allclose(buggy_snapshot["weight"], initial_weight)
    safe_preserved = torch.allclose(safe_snapshot["weight"], initial_weight)
    return {
        "buggy_snapshot_overwritten": bool(buggy_was_overwritten),
        "deepcopy_snapshot_preserved": bool(safe_preserved),
    }


def demonstrate_broadcast_loss_bug() -> dict[str, Any]:
    """Show how `(B, 1)` logits vs `(B,)` labels silently broadcasts to `(B, B)`."""
    logits = torch.randn(8, 1)
    labels_1d = torch.randint(0, 2, (8,)).float()
    labels_2d = labels_1d.unsqueeze(1)

    with torch.no_grad():
        per_elem_bad = nn.functional.binary_cross_entropy_with_logits(
            logits.expand(-1, 8), labels_1d.expand(8, -1), reduction="none"
        )
        good_shape_ok = logits.shape == labels_2d.shape
    return {
        "broadcasted_shape": list(per_elem_bad.shape),
        "expected_shape": list(labels_2d.shape),
        "strict_shape_check_passed": bool(good_shape_ok),
    }


def prepare_dataloaders(
    seed: int = 42,
    batch_size: int = 64,
) -> tuple[DataLoader[tuple[torch.Tensor, torch.Tensor]], DataLoader[tuple[torch.Tensor, torch.Tensor]], DataLoader[tuple[torch.Tensor, torch.Tensor]], int]:
    """Create leakage-free train/val/test DataLoaders (scaler fit on train ONLY)."""
    X, y = make_classification(
        n_samples=2000,
        n_features=16,
        n_informative=8,
        n_redundant=4,
        weights=[0.88, 0.12],
        flip_y=0.03,
        random_state=seed,
    )
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.35, stratify=y, random_state=seed
    )
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed
    )

    # Fit scaler strictly on training split!
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.float32)).unsqueeze(1)
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_va_s), torch.from_numpy(y_va.astype(np.float32)).unsqueeze(1)
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_te_s), torch.from_numpy(y_te.astype(np.float32)).unsqueeze(1)
    )

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, X.shape[1]


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate model in eval/inference mode without building autograd graphs."""
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        assert logits.shape == yb.shape, f"Shape mismatch: {logits.shape} vs {yb.shape}"
        loss = criterion(logits, yb)
        bsz = xb.size(0)
        total_loss += float(loss.item()) * bsz
        total_count += bsz
        all_probs.append(torch.sigmoid(logits).cpu().numpy().ravel())
        all_targets.append(yb.cpu().numpy().ravel())

    probs = np.concatenate(all_probs)
    targets = np.concatenate(all_targets).astype(int)
    return {
        "loss": total_loss / max(1, total_count),
        "pr_auc": float(average_precision_score(targets, probs)),
        "roc_auc": float(roc_auc_score(targets, probs)),
    }


def train_and_evaluate(
    seed: int = 42,
    epochs: int = 35,
    patience: int = 8,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run clean reproducible PyTorch training with validation early stopping."""
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    train_loader, val_loader, test_loader, in_features = prepare_dataloaders(seed=seed)
    model = ResidualMLP(in_features=in_features, hidden_dim=32, dropout=0.15).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_adamw_optimizer(model, lr=3e-3, weight_decay=1e-2)

    best_val_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    amp_ctx = (
        (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16))
        if use_bf16_amp
        else (lambda: nullcontext())
    )

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                logits = model(xb)
                assert logits.shape == yb.shape, (
                    f"Shape mismatch: {logits.shape} vs {yb.shape}"
                )
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bsz = xb.size(0)
            train_loss_sum += float(loss.item()) * bsz
            train_count += bsz

        val_metrics = evaluate_loader(model, val_loader, criterion, device)
        train_loss = train_loss_sum / max(1, train_count)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_pr_auc": val_metrics["pr_auc"],
            }
        )

        if val_metrics["loss"] < best_val_loss - 1e-5:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            # deepcopy avoids the mutable state_dict reference aliasing bug!
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    assert best_state is not None, "Training produced no valid checkpoint."
    model.load_state_dict(best_state)
    test_metrics = evaluate_loader(model, test_loader, criterion, device)

    report: dict[str, Any] = {
        "seed": seed,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "test_metrics": test_metrics,
        "one_batch_overfit": verify_one_batch_overfit(seed=seed),
        "state_dict_aliasing_check": demonstrate_state_dict_aliasing_bug(),
        "broadcast_check": demonstrate_broadcast_loss_bug(),
        "epochs_run": len(history),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "pytorch_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    return report


def main() -> None:
    report = train_and_evaluate(output_dir=Path("outputs/02_pytorch_stability_lab"))
    print("=== PyTorch Stability Lab ===")
    print(f"Device: {report['device']} | Epochs run: {report['epochs_run']} | Best epoch: {report['best_epoch']}")
    print(f"Best Val Loss: {report['best_val_loss']:.4f}")
    print(f"Test PR-AUC: {report['test_metrics']['pr_auc']:.4f} | Test ROC-AUC: {report['test_metrics']['roc_auc']:.4f}")
    print(f"1-Batch Overfit Check: passed={report['one_batch_overfit']['passed']} (final_loss={report['one_batch_overfit']['final_loss']:.6f})")
    print(f"state_dict aliasing trap verified: {report['state_dict_aliasing_check']}")


if __name__ == "__main__":
    main()
