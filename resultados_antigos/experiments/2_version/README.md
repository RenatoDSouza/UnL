# Version 2 Results & Configuration

This directory contains the configuration, outputs, checkpoints, logs, and plots for **Version 2** of the Quantum Federated Unlearning experiment.

## Parameters Used in Version 2

- **Data Partitioning**: `feature_mode: backdoor`
- **Federated Training**: `num_clients: 5`, `num_rounds: 20`, `train_epochs: 50`, `train_lr: 0.1`, `data_reuploads: 4`
- **Model Architecture**: `n_features: 8`, `num_layers: 2`
- **Unlearning Hyperparameters**:
  - `shap_permutations: 32`
  - `unlearn_lr: 0.15`
  - `unlearn_max_steps: 25`
  - `mask_quantile: 0.7`
- **Seeds Evaluated**: `[42]`
- **Encodings Evaluated**: `[angle, iqp, reupload]`
