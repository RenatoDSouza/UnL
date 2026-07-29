# Version 1 Results & Configuration

This directory contains the original outputs, checkpoints, logs, and plots for **Version 1** of the Quantum Federated Unlearning experiment.

## Parameters Used in Version 1

- **Data Partitioning**: `feature_mode: backdoor`
- **Federated Training**: `num_clients: 5`, `num_rounds: 20`, `train_epochs: 20`, `train_lr: 0.2`, `data_reuploads: 2`
- **Model Architecture**: `n_features: 8`, `num_layers: 2`
- **Unlearning Hyperparameters**:
  - `shap_permutations: 16`
  - `unlearn_lr: 0.4`
  - `unlearn_max_steps: 12`
  - `mask_quantile: 0.5`
- **Seeds Evaluated**: `[42, 43, 44]`
- **Encodings Evaluated**: `[angle, iqp, reupload]`
