# ML Evaluation, Leakage Audit & Numerical Stability Portfolio

A reproducible, test-verified portfolio demonstrating practical standards for **ML engineering evaluations, automated benchmark graders, PyTorch training stability, and numerical/statistical auditing**.

Designed as public technical evidence of engineering rigor: pinned environments, deterministic seeds, leakage-free validation, independent property-based grading, and automated CI checks.

---

## Repository Structure

```text
ml-eval-portfolio/
├── tabular_leakage_audit/
│   ├── data_gen.py        # Grouped, imbalanced synthetic fraud dataset w/ planted traps
│   ├── pipeline.py        # Leaky baseline vs. clean StratifiedGroupKFold Pipeline
│   └── grader.py          # Independent submission validator (IDs, bounds, NaNs, degenerate hacks)
├── pytorch_stability_lab/
│   └── train_pytorch.py   # Clean ResidualMLP loop, 1-batch overfit, deepcopy & broadcast demos
├── numerical_stats_audit/
│   └── audit.py           # cond(A^T A) vs SVD, Log-Sum-Exp, ddof, BH-FDR, QP KKT verifier
├── tests/                 # pytest regression suite enforcing all invariants (14/14 passing)
├── .github/workflows/ci.yml
├── pyproject.toml
└── requirements.txt
```

---

## Verified Benchmark Results (Python 3.12, CPU PyTorch 2.16, scikit-learn 1.10)

All **14 unit & invariant tests pass with 0 warnings** (`pytest -v`).

### 1. `tabular_leakage_audit` — Leakage-Free Tabular ML & Grader
Dataset: `2,105` transactions across `300` users (`11.40%` positive rate) with repeated user profiles, MNAR-like missingness, high-cardinality noise column (`device_token`), and a post-outcome target proxy (`post_review_flag`).

| Setup | CV PR-AUC | CV ROC-AUC | Notes |
| :--- | :---: | :---: | :--- |
| **Leaky CV** (proxy + pre-split scale + row split) | `0.9285` | `0.9764` | Artificially inflated — fails on real deployment |
| **Clean Dummy Prior Baseline** | `0.1099` | `—` | **Accuracy@0.5 = `0.8901`** (proves Accuracy trap!) |
| **Clean LogReg (`StratifiedGroupKFold`)** | `0.5602 ± 0.0807` | `0.8646` | 5-seed CV stability: `0.5668 ± 0.0067` |
| **Clean HistGB (`StratifiedGroupKFold`)** | `0.5316 ± 0.1257` | `0.8603` | No group overlap, `Pipeline` fit strictly per fold |
| **Independent Test Grader (`grader.py`)** | **`0.6899` (PASS)** | — | Verifies IDs, bounds, NaNs, degenerate constant outputs |

### 2. `pytorch_stability_lab` — PyTorch Debugging & Reproducibility
- Clean `ResidualMLP` (`LayerNorm`, `GELU`, raw logits → `BCEWithLogitsLoss`, decoupled `AdamW` excluding biases/norms, gradient clipping, validation early stopping, optional `bfloat16` AMP on CUDA).
- **Best epoch:** `12` / `20` | **Best Val Loss:** `0.2423` | **Test PR-AUC:** `0.7624` | **Test ROC-AUC:** `0.8963`
- **1-Batch Overfit Sanity Check:** `passed=True` (`final_loss=0.000203`)
- **Verified Bug Demos:** `state_dict()` aliasing trap overwritten vs `copy.deepcopy()` preserved; `(B, 1)` vs `(B,)` silent broadcasting caught via strict shape assertion.

### 3. `numerical_stats_audit` — Numerical Stability, Stats & Optimization
- **Condition number blow-up:** `cond(A) = 8.80e+06` vs `cond(A^T A) = 7.72e+13` → Normal equations relative error **`4.59e-03`** vs SVD `lstsq` relative error **`3.86e-10`** (>10M× more accurate).
- **Overflow-safe Log-Sum-Exp (`[1000, 1001, 1002]`):** naive overflows (`finite=False`), stable = **`1002.407606`**.
- **`ddof` default mismatch:** `np.std()` (`ddof=0`) = `3.6878` vs `pd.Series.std()` (`ddof=1`) = `4.1231`.
- **Multiple testing (`40` null Welch t-tests):** raw false positives = `2`, Bonferroni = `0`, Benjamini-Hochberg FDR = `0`.
- **Constrained convex QP (`SLSQP`):** `success=True`, `x* = [1.500000, 2.500000]`, KKT stationarity residual = **`9.93e-16`**.

---

## Quickstart & Verification

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Run automated invariant & regression suite
pytest -v

# Generate reproducible JSON/CSV audit outputs under outputs/
python -m tabular_leakage_audit.pipeline
python -m pytorch_stability_lab.train_pytorch
python -m numerical_stats_audit.audit
```

## Notes on Reproducibility
- Every script uses explicit seeds and writes structured JSON/CSV reports under `outputs/` (gitignored).
- Hardware caveat: bit-for-bit floating-point equality across different GPU architectures or BLAS builds is not guaranteed, so numeric tests assert tolerances (`rtol`/`atol`) rather than naive float equality.
