# JetNet30 deterministic AE latent-size comparison

Source: `omnilearnedv2` commit `b9f2baadd3977ea19fa66b1380f898b521302aac`
plus local, uncommitted `latent_dim` and five-hour resume support.
Baseline: `configs/jetnet30_small_encoder_scratch.yaml`.
No diffusion, classifier, or pretrain_decoder branch is enabled.

| Run | Tokens | Latent features/token | Scalar count | Current status |
| --- | ---: | ---: | ---: | --- |
| AE_2x2 | 2 | 2 | 4 | Runnable |
| AE_2x4 | 2 | 4 | 8 | Runnable |
| AE_2x8 | 2 | 8 | 16 | Configured; training pending |
| AE_4x2 | 4 | 2 | 8 | Runnable |
| AE_4x4 | 4 | 4 | 16 | Runnable |
| AE_4x8 | 4 | 8 | 32 | Configured; training pending |

These six shapes form a 2×3 factorial grid: `num_tokens` in `{2, 4}`
and `latent_dim` in `{2, 4, 8}`. All six training configurations target
50 epochs for the initial comparison. The original encoder baseline targets
200 epochs; changing the target also changes the cosine scheduler horizon.

`num_feat=4` denotes the input/output particle feature count; it must stay 4.
`num_tokens` controls both learned PET-body prefix tokens and latent token count.
`base_dim=128` is the Transformer hidden width, not latent width.
`2x4` versus `4x2` is an equal-scalar-count comparison, but changing
`num_tokens` also changes the number of learned PET-body query tokens and
some model parameters; a performance gap cannot be attributed solely to
the arrangement of an otherwise identical bottleneck.
`PET2.__init__` projects every learned body token from 128 to
`latent_dim`, applies `LayerNorm((num_tokens,latent_dim))`, then passes
the latent to `PET_decoder.input_proj`. Omitting `latent_dim` retains
the original `input_dim` width and 4×4 behavior. Do not replace
`num_feat: 4` with 2.
LayerNorm spans all tokens and latent features jointly. It removes one
per-event mean and one overall scale (approximately two scalar degrees of
freedom), rather than reducing each two-feature token separately to one
degree. This is most restrictive for `2x2`, whose four raw scalars have
roughly two normalized degrees of freedom.

All six YAMLs copy the encoder baseline's explicit model/training options
except the common 50-epoch target. Only `num_tokens`, latent width, and
unique path/tag/output settings vary between the six runs. Unspecified CLI
defaults stay shared: Lion, cosine scheduler, seed 42,
FP32, EMA decay 0.999, no global conditions, no particle PID/additional inputs,
no interaction bias, 8 small-model body blocks and 2 decoder blocks.
The original config points at another user's inaccessible `/pscratch` path.
These configs use the existing local JetNet30 train/val/test data under
`/pscratch/sd/x/xziyao/omnilearned_data`; the dataset is unchanged.

Each run has its own `outdir` and `save_tag`. The training engine writes
`resolved_<tag>.json`, `best_model_<tag>.pt`,
`best_model_<tag>_latest.pth`, and `training_<tag>.json`. The latter records
per-epoch train/validation total, AE, Hungarian MSE (`loss_ot`), EMD, and
MET/HT losses. Slurm stdout/err files live in `logs/` and include per-epoch
loss lines. Formal scripts require `AE_APPROVED=1`. `run_segment.py`
starts a new run only when its output directory is absent, and resumes
only when that directory has a matching latest checkpoint. It checks the
latent shape, model/data options and save tag before resuming. The training
engine saves the history JSON after each completed epoch; on resume it
restores the history through the checkpoint epoch.
The six 50-epoch training runs were submitted on 2026-12-12; job IDs are
recorded in `submission_2026-12-12.md`. Training scripts require
`AE_APPROVED=1` in the submission environment.
`validate_configs.py` checks that only the permitted fields differ from
the baseline, all three data splits exist, and run paths/tags are distinct.
Formal scripts request one node with four A100 GPUs under Perlmutter
`regular` QOS for **five hours per chunk**. The engine stops after a
complete epoch when another epoch may exceed the 280-minute work budget.
The next chunk resumes optimizer, scheduler, EMA, RNG and epoch state from
the latest checkpoint. `queue_segments.sh` can chain three chunks per
shape with `afterok` dependencies after approval.
The effective batch is the baseline 64 for every shape. A three-step 4x4 smoke
benchmark on an A100 40 GB measured 0.081 and 0.057 seconds for two steady
training steps after a 40.3-second first-step compilation. Scaling the
earlier single-GPU 200-epoch planning estimate suggests roughly 9–13
single-GPU hours for 50 epochs. Four-GPU scaling is unmeasured; the
three five-hour chunks per model allow for DDP, validation and I/O overhead.
The larger latent widths have not yet been timed on a full epoch.
This is a planning estimate, not a full-epoch measurement.

## Smoke checks

`smoke.py` uses one real batch of 64 JetNet30 training events for a forward
pass, exact encoder loss, backward, finite gradients, Lion step, memory peak,
and checkpoint save/EMA reload. `smoke.slurm` requests one GPU for 25 minutes.
`verify_default.py` checks that omitted and explicit `latent_dim=4`
produce identical weights, latent, reconstruction and mask logits.
`verify_resume.slurm` checks two sequential one-epoch chunks and loss history.

## Evaluation after training

`evaluate_reconstruction.py` loads each best checkpoint with EMA, applies
`original particles → encoder → latent → decoder` on held-out test events,
and recomputes jet pT, mass, multiplicity, tau21 and tau32 from particles.
`observables.py` follows the same massless four-vector, `exp(log pT)`,
exclusive-kT/FastJet R=0.8, beta=1 definition as the previous JetNet30
generation-comparison code. It never reads HDF5 `global` for reconstructed
quantities.

Reconstructed particles are selected only with predicted
`sigmoid(mask_logits)`. The recommended `--calibrate-mask-on-val` option
chooses one threshold by validation-set multiplicity MAE, freezes it, then
evaluates test jets. Test truth multiplicity/mask is never used to choose
reconstructed slots; there is no oracle-mask result. Encoder mode has no
explicit mask BCE term, so report the selected threshold and invalid-tau
fractions with every result. Tau ratio is NaN for fewer than three predicted
particles, nonfinite kinematics, or a zero tau denominator. These events
remain in the invalid counts and are excluded from paired finite-error
metrics.

For every model, evaluation writes paired observables, per-class and pooled
MAE/RMSE/bias/Pearson/Spearman, invalid counts, and 6 PDF sheets (all classes
and each of five classes) containing original/reconstructed distributions,
paired scatter, and residuals. `compare.py` collects per-model loss curves
and test metrics into cross-shape plots and `comparison.csv`.
Evaluation output directories also refuse overwrites. `evaluate.slurm`
is prepared but not submitted.
