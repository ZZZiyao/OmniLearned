# JetNet30 experiment configs

Put custom JetNet30 training and evaluation YAML files in this directory.
The 96 tracked baseline configs remain directly under `configs/`.

The older custom JetNet30 YAMLs are still absent. The existing model batch
jobs under `experiment/` reference files in this directory, so recover their
intended YAMLs before submitting those jobs. New tau ablation YAMLs live in
`experiment/jetnet30_tau_condition_ablation/` as requested. Both `shell/run.sh` and
`shell/evaluate.sh` resolve paths such as
`experiment/jetnet30/jetnet30_full.yaml` relative to `configs/`.
