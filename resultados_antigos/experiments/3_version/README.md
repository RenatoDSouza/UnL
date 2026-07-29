# Version 3 — Quantum Federated Unlearning (SHAP + QFI)

This directory contains the Version 3 experimental setup, configurations, execution scripts, outputs, and documentation.

## Features & Improvements in Version 3

1. **Detailed Backtracking Diagnostics**: Logs per-iteration gradient norms, direction norms, trial counts, objective component values, mask densities, accepted step sizes, and explicit `stop_reason`.
2. **Parametric Objective Function**:
   $$J = \alpha D_{\text{forget}} + \beta D_{\text{retain-accuracy}} + \gamma D_{\text{retain-loss}}$$
   Enforces a strict retain accuracy constraint (`max_retain_accuracy_drop: 0.02`).
3. **QFI & SHAP Diagnostics**: Eigenvalue decomposition, condition number, effective rank, clipped eigenvalue fractions, and SHAP mask summary metrics.
4. **Multi-Variant MIA & Bootstrap CIs**: Evaluates `loss_threshold`, `confidence_attack`, `entropy_attack`, `margin_attack`, and `learned_attack` with 95% bootstrap confidence intervals ($2,000$ resamples).
5. **Direct Distances to Retraining Reference**: $D_{\text{forget-acc}}$, $D_{\text{retain-acc}}$, $D_{\text{MIA}}$, $D_{\text{prediction}}$, and $D_{\text{weights}}$.
6. **Two-Stage Strategy**:
   - **Stage A**: Grid search across 64 combinations (`mask_quantile` $\in [0.20, 0.35, 0.50, 0.65]$, `unlearn_lr` $\in [0.05, 0.10, 0.20, 0.40]$, `damping` $\in [1e-4, 1e-3, 1e-2, 1e-1]$) with composite selection score $S$.
   - **Stage B**: Final experiment executed across 10 random seeds (`42` to `51`) for all encodings (`angle`, `iqp`, `reupload`).
7. **Paired Statistical Testing**: Wilcoxon signed-rank, paired t-test, and effect sizes (*Cohen's d*, *rank-biserial correlation*).

## Directory Structure

```text
3_version/
├── configs/
│   ├── grid_search.yaml
│   └── full_experiment.yaml
├── outputs/
│   ├── grid_search/
│   ├── final_runs/
│   └── summaries/
├── scripts/
│   ├── run_grid_search.py
│   ├── run_final_experiment.py
│   └── summarize_results.py
└── README.md
```

## How to Run

1. **Step 1: Grid Search**:
   ```bash
   ./.venv/bin/python 3_version/scripts/run_grid_search.py
   ```

2. **Step 2: Final 10-Seed Experiment**:
   ```bash
   ./.venv/bin/python 3_version/scripts/run_final_experiment.py
   ```

3. **Step 3: Statistical Summary & Reports**:
   ```bash
   ./.venv/bin/python 3_version/scripts/summarize_results.py
   ```
