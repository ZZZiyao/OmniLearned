# JetNet30 tau-condition ablation: experiment plan

Status: all eight ablation models have completed training. All six paired
tau-response cases and all eight ordinary test-generation cases are complete
with 10-step midpoint sampling. The existing full-test B0 generation was
validated and reused.

## Question and fixed baseline

Does the five-condition generator respond poorly to tau21/tau32 because it
must learn across the full tau range, or because its condition encoder is too
small? The existing `jetnet30_conditional_full_tau` checkpoint is the common
reference. Its saved config specifies JetNet30, five conditions, five jet
classes, `size: small`, batch 64 per GPU, learning rate `5e-5`, seed 42,
200 epochs, EMA, and no fine-tuning. Reuse this checkpoint for evaluation;
do not train B0 again. The small model has `base_dim: 128`.

The HDF5 global columns are `[log_jet_pt, log_jet_mass, tau21, tau32,
multiplicity_over_100]`. Tau21 and tau32 are recomputed from generated
particles with the same definition used to build the tau data view.
The existing response pilot has only 10 anchors per class and two draws per
anchor. Its five-condition model has median tau32 response slopes of roughly
0.10–0.28 across classes, versus roughly 0.43–0.81 for tau21; treat these as
motivation rather than final estimates.

## Training-set bands

Compute thresholds from the **training split only**, separately for each of
the five jet classes. For a selected tau, band 0 is `< q33`, band 1 is
`[q33, q67)`, and band 2 is `>= q67`. Keep the other tau and all remaining
conditions as inputs. Use the same training thresholds to filter validation
and test events. Save full-precision thresholds, the data manifest hash,
selected row indices, and per-class counts before training.

Approximate thresholds measured from the current tau view:

| Jet class | tau21 q33 | tau21 q67 | tau32 q33 | tau32 q67 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.441833 | 0.678217 | 0.706687 | 0.843234 |
| 1 | 0.506808 | 0.768380 | 0.750925 | 0.865473 |
| 2 | 0.295517 | 0.486507 | 0.359315 | 0.642883 |
| 3 | 0.194022 | 0.325615 | 0.686453 | 0.835415 |
| 4 | 0.180288 | 0.311271 | 0.673241 | 0.829633 |

The current view has 554,397 train, 61,601 validation, and 264,002 test
events. Each band has about 184,800 train, 20,500 validation, and 88,000 test
events overall. Each class contributes about 35,800–37,400 train events per
band. All measured tau values are finite; no zero tau values were found.

## Model matrix

| Run | Training selection | Condition encoder | Purpose |
| --- | --- | --- | --- |
| B0 | All train events | Existing width 128 | Evaluate the existing five-condition checkpoint; no new job |
| T32-L/M/H | Class-specific tau32 low/middle/high band | Width 128 | Test restricted tau32 support |
| T21-L/M/H | Class-specific tau21 low/middle/high band | Width 128 | Test restricted tau21 support |
| R1/3 | Stratified random one-third across class and joint tau21/tau32 bands, full tau support | Width 128 | Control for reduced unique training data |
| W2 | All train events | Condition MLP hidden width 256, output width 128 | Test condition-encoder capacity |

The existing `jetnet30_full_tau_finetune` checkpoint can be evaluated as a
secondary reference, but it is not B0 because its initialization and
optimization history differ.

Keep the particle backbone, condition input order, optimizer, learning rate,
batch size, noise schedule, EMA, solver, and seed fixed. W2 changes only
`PET_body.cond_embed` hidden width; do not alter the shared `mlp_ratio`,
because that also changes the particle network. Train W2 from scratch to
avoid silently mixing old and new condition-MLP weights.

First train T32, T21, R1/3, and W2 for 200 epochs and select each new model
by its validation loss. T32, T21, and R1/3 then have the same sample count,
batch size, and approximate optimizer-update count as one another. B0 is
already trained on the full dataset for 200 epochs, so it has about three
times more optimizer updates than these one-third-data runs. Record update
counts and interpret B0 comparisons with this difference in mind.

If the 200-epoch results are inconclusive, an optional equal-update control
would train the one-third-data runs for about 600 epochs: each epoch contains
roughly one-third as many batches, so 600 such epochs yield roughly the same
number of updates as B0's 200 full-data epochs. This revisits each selected
event about three times as often as B0 and could overfit; inspect the
validation curve. For a clean cosine-schedule comparison, start a separate
600-epoch run from the same seed rather than silently extending a completed
200-epoch schedule. No new B0 training is needed. Run T32-L/M/H, R1/3, and
W2 first, then T21-L/M/H if resources are limited.

## Evaluation

1. Use held-out test anchors from each class and tau band. Give B0, the
   matching band model, R1/3, and W2 the **same condition tuples and initial
   noise**. Evaluate W2 and B0 on all three bands. Report the five classes
   separately before pooling them.
2. For a local tau response scan, hold class, multiplicity, pT, mass, and
   the other tau fixed. Choose only tau values supported by nearby training
   events and lying inside the model's training band. Do not score a band
   model on unseen bands as the primary result. Aim for at least 30 supported
   anchors per class per band, four noise draws and five scan points; report
   actual accepted counts. Increase further if uncertainty remains large.
3. Primary metrics: paired change in `|1 - response_slope|`, absolute tau
   error, and calibration bias. Bootstrap over anchors within class, keeping
   all draws from one anchor together, and report 95% intervals. Aggregate
   classes with equal weight and retain per-class results. Use a paired
   comparison against B0 and R1/3 on the exact same anchors; adjust the six
   band comparisons for multiple testing before claiming a discovery.
4. Check the other tau, jet pT, jet mass, multiplicity, and existing shape
   summaries for drift or degradation. Plot response curves and error as a
   function of target tau, including points near both band edges. Use the
   full test distribution only for B0/W2 and for an explicitly labeled
   out-of-band diagnostic of band models.
5. An improvement supports a range or capacity hypothesis only if the
   paired tau metric improves with uncertainty excluding zero and the
   other observables stay acceptable. A band model beating B0 but not R1/3
   does not isolate restricted support as the cause. Inspect train versus
   validation loss for overfitting from repeated exposure to fewer events.

## Implementation notes

`prepare_selections.py` computes thresholds from the existing training view
and writes sorted row selections under `outputs/selections/`. It checks the
source manifest and original file index before reusing selections; the
original HDF5 data are untouched. The six bands partition each split. R1/3
selects only training rows; its validation set stays full-range. Each
training config and its matching Slurm script live in this directory.

Submit from the repository root, for example:

```bash
sbatch experiment/jetnet30_tau_condition_ablation/train_tau32_low.slurm
sbatch experiment/jetnet30_tau_condition_ablation/train_random_third.slurm
sbatch experiment/jetnet30_tau_condition_ablation/train_cond_mlp_x2.slurm
```

Each Slurm script requests one node and four A100 GPUs. The seven
one-third-data jobs request three hours; the full-data W2 job requests seven
hours. The old full-data baseline completed in about five
hours fifty-four minutes on the same four-GPU setup. The scripts run
`prepare_selections.py` before training when a selection is needed, and
write unique checkpoint tags to the baseline checkpoint directory. The
earlier custom tau YAMLs remain absent from this checkout; these eight new
YAMLs reconstruct the relevant settings from B0's resolved checkpoint
metadata.

If W2 has little effect, the next architecture test should examine how five
conditions are compressed into a single condition token. That is a separate
experiment from widening the encoder MLP.

## Paired generation

`generate_tau_response.slurm` runs six one-GPU array tasks, at most two at a
time. Each task uses 30 supported test anchors per class, four common noise
draws, five in-band tau points, EMA weights, and the same 10-step midpoint
sampler for B0, the matching band model, R1/3, and W2. It does not retrain or
overwrite any checkpoint. The job limit is 50 minutes per task.

```bash
sbatch experiment/jetnet30_tau_condition_ablation/generate_tau_response.slurm
```

Each case saves generated observables and conditions as
`outputs/generation/<case>.npz`, selection/model/solver metadata as JSON, and
a descriptive per-class CSV. The six cases are `tau32_low`,
`tau32_middle`, `tau32_high`, `tau21_low`, `tau21_middle`, and `tau21_high`.
The CSV is an initial summary; use paired uncertainty estimates before
claiming an improvement.

## Ordinary test generation

`ordinary_generation.yaml` fixes 10-step midpoint sampling with EMA weights.
The six band models generate only on their matching held-out tau-band rows
(about 88,000 events each). `random_third` and `cond_mlp_x2` generate on the
entire 264,002-event test split. The existing B0 full-test generation at
`/pscratch/sd/x/xziyao/omnilearned_generation/jetnet30_full_tau_nsteps10/`
is reused after validation. Generated particle HDF5 files are stored under
`/pscratch/sd/x/xziyao/omnilearned_generation/jetnet30_tau_condition_ablation_midpoint10/`.

Inside a four-GPU interactive allocation, run up to four band models in
parallel, then run each full-test model on four GPUs:

```bash
bash experiment/jetnet30_tau_condition_ablation/run_interactive_ordinary_generation.sh tau32_low tau32_middle tau32_high tau21_low
bash experiment/jetnet30_tau_condition_ablation/run_interactive_ordinary_generation.sh tau21_middle tau21_high
bash experiment/jetnet30_tau_condition_ablation/run_interactive_full_generation.sh random_third
bash experiment/jetnet30_tau_condition_ablation/run_interactive_full_generation.sh cond_mlp_x2
```

The validator checks source rows, event counts, five-condition shape, solver,
and step count before writing `validated.json`. Re-running a completed case
skips it. `test_selection` in the evaluation CLI makes the band selections
available to the standard generated-particle HDF5 pipeline.

## Generation-quality slide deck

`build_generation_quality_report.py` builds the 25-page
`jetnet30_tau_ablation_generation_quality.pdf`. Its first 19 pages compare
matched test jets with B0, the matching band model, R1/3, and W2. Each of
the six bands has a
tau21 page, a tau32 page, and a table of descriptive chi-square/ndf scores
for the other nine particle and jet features. Both tau pages show all five
jet classes, normalized distributions, generated/test ratios, and approximate
68.3% counting intervals. The page for the target tau also gives median
absolute error. The table reports the median score across classes and how
often the band model beats B0; full per-class scores are saved as
`outputs/quality/chi2_by_class.csv` and `chi2_summary.csv`. The six band
sections use exactly the corresponding test rows for every model.
Multiplicity is copied from the test condition and is excluded from the
quality score.

The mechanism probe `probe_tau_mechanisms.py` replays the same supported
tau-response anchors with B0, Band, R1/3, and W2. Six one-GPU Slurm array
tasks each select eight anchors per class and one shared-noise draw. For all
18 midpoint velocity calls, it measures the fixed-state JVP of velocity
with respect to a one-training-SD change in the target tau. At calls 1, 5,
9, 13, and 18 it also records condition-MLP and particle-token activations,
but those plots are omitted from this PDF. It groups particles by their
final-jet pT and radial thirds and records the JVP RMS within each group.
Results are in
`outputs/mechanisms/<case>/velocity.csv`, `layers.csv`, and `particles.csv`.
`summarize_tau_mechanisms.py` combines these files with the 30-anchor-per-class
endpoint response results into `outputs/mechanisms/summary.csv`; it also
prints class-stratified paired bootstrap intervals for selected B0 contrasts.
When all six `complete.json` markers are present, the PDF builder appends
four pages (20–23): two for velocity JVPs and two for particle localization.
The last two use midpoint calls 13–18, where the solver state is closer to
the final jet. These probes describe the model along its own center-condition
trajectory; they do not measure the causal effect on final generated tau.

Pages 24–25 directly compare each generated jet with the original held-out
jet whose exact class and five global conditions were supplied to the model.
The existing ordinary-generation files already contain one generated draw
per source test row, so no new GPU sampling is needed. The plots show an
equal-class empirical CDF of absolute target-tau error for each of the six
bands and a table with the mean of the five class medians. Full per-class
median, mean, 90th-percentile absolute error and signed bias are in
`outputs/quality/paired_original_jet_tau_errors.csv`. The input tau is
identical to tau recomputed from the original test particles in this data
view. This is a conditional-observable agreement check: the model receives
the original jet's global conditions and class, not its constituent list.
One draw per source jet cannot characterize conditional sample variance.

```bash
sbatch experiment/jetnet30_tau_condition_ablation/probe_tau_mechanisms.slurm
```

For the submitted probe array, the CPU-only
`render_tau_mechanism_report.slurm` is submitted with an `afterok` dependency
on the full array so that the PDF is rebuilt only after all six probes
complete successfully.

Observable caches live in `outputs/quality/`. To rebuild on a CPU node:

```bash
sbatch experiment/jetnet30_tau_condition_ablation/build_generation_quality_report.slurm
```

## Paired tau-response analysis

`analyze_tau_response.py` uses each test anchor as the resampling unit, first
averaging its four shared-noise draws. It compares models on exactly the same
five tau scan points, averages the five jet classes with equal weight, and
reports class-stratified paired bootstrap 95% intervals. A paired sign-flip
test provides two-sided p-values; the six primary band-vs-B0 slope-error tests
receive a Holm correction. Lower `slope_error = |1 - response slope|` and lower
absolute tau error are better. Results are in
`outputs/response_analysis/paired_results.csv` and `.json`.

For band minus B0 slope error, the differences are positive in all six cases.
The Holm-adjusted tests identify degradation in tau32 middle (+0.088,
95% CI +0.028 to +0.144), tau21 middle (+0.114, +0.074 to +0.156), and
tau21 high (+0.098, +0.066 to +0.128). The other three band differences have
intervals crossing zero. W2 has no clear slope-error improvement in any of the
six cases. These are response results; the generation-quality PDF shows
descriptive distribution comparisons, without a formal shape test.

## Descriptive generation-quality distances

`analyze_generation_quality.py` compares every band model with B0 on the
same held-out rows and jet classes. For seven reconstructed jet observables
it uses one-dimensional Wasserstein distance divided by the test interquartile
range; multiplicity is excluded because it is copied from the condition.
For the four stored particle features it uses total variation between the
fixed-bin histograms. Results are in
`outputs/generation_quality_analysis/distances.csv` and `summary.csv`.

Across six bands, the band model is closer to the test distribution than B0
in 59 of 210 class-by-jet-feature comparisons and 35 of 120 particle-feature
comparisons. Mean jet-feature distance is higher in every band. Tau32 itself
is closer in the low and high tau32 bands (4/5 and 5/5 classes respectively),
but the other jet observables are mostly farther from test. These are
descriptive one-dimensional shape distances, not a multivariate or
uncertainty-adjusted quality claim.
