# Experiments

Experiment-specific scripts and generated results are grouped by study.
Run the scripts from the repository root so relative data and report paths
resolve consistently.

| Directory | Contents |
| --- | --- |
| `jetnet30_generation_comparison/` | Solver and step-count comparison |
| `jetnet30_model_comparison/` | Conditional, unconditional, fine-tuned, and 2D comparisons |
| `jetnet30_tau_condition_comparison/` | Three-condition versus five-condition tau comparison |
| `jetnet30_tau_condition_ablation/` | Planned tau range and condition-encoder ablations |
| `jetnet30_tau_response/` | Tau response scans |
| `jetnet30_tau_calibration/` | Tau calibration and residuals |
| `jetnet30_tau_gradients/` | Velocity Jacobian analysis |
| `jetnet30_tau_transformer/` | Attention and representation analysis |
| `jetnet30_diagnostics/` | Generation diagnostics |

Each experiment keeps its scripts, model batch jobs, and report PDF at the
directory root. Generated plots, metrics, caches, and logs are under its own
`outputs/` directory when results exist.

The shared Python package remains in `src/omnilearned/`, reusable launchers
remain in `shell/`, and model batch jobs are in the relevant experiment
directories. The new tau ablation YAMLs live beside their Slurm scripts in
`jetnet30_tau_condition_ablation/`; older custom JetNet30 YAMLs remain absent.
