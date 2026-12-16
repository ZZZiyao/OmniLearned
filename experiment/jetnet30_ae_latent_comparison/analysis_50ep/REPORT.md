# JetNet30 Autoencoder latent-space comparison (50 epochs)

## Scope and data

Six pure `mode: encoder` models used the same JetNet30 train/validation/test
split, optimizer, scheduler, seed and reconstruction loss. Only the paired
`num_tokens` and `latent_dim` settings vary between models. Each run finished
all 50 epochs on four GPUs: 554,396 training events per epoch across four
DDP ranks (one sample omitted from the 554,397-event training set by
distributed partitioning) and 61,601 validation events. Best checkpoints
were selected by validation loss. The reconstruction evaluation loads the
EMA weights at that checkpoint epoch and uses the same 264,002 test jets
for all six models; row IDs and original observables were checked equal.

`loss_ae` is the sum of three independent losses: `loss_ot` (Hungarian
matched feature MSE), `loss_emd` and `loss_met_ht`. In pure encoder mode,
`loss` equals `loss_ae`. The four named terms have separate train and
validation curves in [loss_components_50ep.pdf](loss_components_50ep.pdf)
and raw values in [loss_components_50ep.csv](loss_components_50ep.csv).

## Validation reconstruction loss

| Model | K×D | Scalars | Best epoch | AE total | OT | EMD | MET+HT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AE_2x2 | 2×2 | 4 | 33 | 0.09134 | 0.02793 | 0.06055 | 0.00287 |
| AE_2x4 | 2×4 | 8 | 49 | 0.04337 | 0.01619 | 0.02672 | 0.00047 |
| AE_2x8 | 2×8 | 16 | 50 | 0.02631 | 0.00926 | 0.01695 | 0.00009 |
| AE_4x2 | 4×2 | 8 | 49 | 0.04339 | 0.01639 | 0.02674 | 0.00027 |
| AE_4x4 | 4×4 | 16 | 50 | 0.02552 | 0.00854 | 0.01694 | 0.00004 |
| AE_4x8 | 4×8 | 32 | 49 | 0.02276 | 0.00688 | 0.01581 | 0.00007 |

The reconstruction objective improves as the scalar latent capacity grows,
with diminishing gains at the largest sizes. Equal-capacity 2×4 and 4×2
have effectively the same best validation total loss. At 16 scalars, 4×4
is modestly better than 2×8. Changing `num_tokens` also changes the PET
body learnable token count, so these are architecture comparisons as well
as latent-layout comparisons.
Five of six models reached their best validation loss at epoch 49 or 50;
the 50-epoch run is a screening comparison, not proof of full convergence.

## Primary test result: predicted mask

Every reconstructed observable was recomputed from reconstructed particles.
One model-specific, global `sigmoid(mask_logits)` threshold was chosen on
the **validation** set to minimize multiplicity MAE, then frozen for all
test jets. No test truth mask or count was passed to this primary result.
The thresholds differ strongly between models because encoder mode has no
explicit mask-presence BCE. The full per-class MAE, RMSE, bias, Pearson and
Spearman results are in [comparison.csv](refined_comparison/comparison.csv)
and the factorial plot is in [factorial_metrics.pdf](factorial/factorial_metrics.pdf).

Pooled test MAE (264,002 jets; lower is better):

| Model | Threshold | Jet pT | Mass | Multiplicity | τ21 | τ32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AE_2x2 | 0.0251 | 33.37 | 46.24 | 0.304 | 0.416 | 0.190 |
| AE_2x4 | 0.0112 | 13.31 | 14.43 | 0.326 | 0.221 | 0.218 |
| AE_2x8 | 0.0141 | 26.71 | 4.92 | 0.886 | 0.166 | 0.320 |
| AE_4x2 | 0.000158 | 11.48 | 14.18 | 0.266 | 0.212 | 0.208 |
| AE_4x4 | 0.000000200 | 13.51 | 5.74 | 0.673 | 0.173 | 0.276 |
| AE_4x8 | 0.0355 | 12.30 | 4.19 | 0.932 | 0.155 | 0.320 |

All 264,002 test jets have finite τ21 and τ32 in this evaluation; no
invalid-ratio pairs were dropped. Pooled and per-class metrics are available
in each model's `metrics.csv` under
`/pscratch/sd/x/xziyao/omnilearned_ae_eval_refined/`. The same directories
contain original/reconstructed distribution, per-jet scatter and residual
PDFs for all classes and each individual class.

## Direct distribution overlays and histogram χ²

The [all-class overlay](distribution_chi2/distributions_all.pdf) shows the
original distribution against all six reconstructed distributions for the
five requested observables. Separate overlays are provided for
[class 0](distribution_chi2/distributions_0.pdf),
[class 1](distribution_chi2/distributions_1.pdf),
[class 2](distribution_chi2/distributions_2.pdf),
[class 3](distribution_chi2/distributions_3.pdf), and
[class 4](distribution_chi2/distributions_4.pdf).

Pooled two-sample histogram χ²/ndf (lower means closer distributions):

| Model | Jet pT | Mass | Multiplicity | τ21 | τ32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AE_2x2 | 609.7 | 4394.8 | 12.6 | 5556.9 | 2155.0 |
| AE_2x4 | 3.6 | 1412.4 | 20.6 | 2614.3 | 424.2 |
| AE_2x8 | 312.8 | 300.9 | 2212.8 | 1369.6 | 3338.0 |
| AE_4x2 | 3.7 | 1593.0 | 11.7 | 2184.0 | 333.1 |
| AE_4x4 | 76.1 | 373.6 | 1711.5 | 1529.3 | 2575.5 |
| AE_4x8 | 53.0 | 182.1 | 1380.7 | 1298.5 | 3284.6 |

These are **descriptive** distances. Histogram bins are shared across six
models for each observable and class; continuous distributions use the
original 0.5th–99.5th percentile range plus underflow/overflow bins.
See [binning and formula](distribution_chi2/METHOD.md) and the complete
[χ² table](distribution_chi2/chi2.csv), which also includes a normalized
χ² shape distance independent of test-set size. We do not report a
χ² p-value because original and reconstructed jets are paired, violating
the ordinary independent-sample assumption. With 264,002 jets, even modest
distribution differences can produce large χ²/ndf.

The revised [uncertainty-aware pooled PDF](distribution_chi2_uncertainty/distributions_uncertainty_all.pdf)
has one page per observable: six individual original/reconstructed overlays
with marginal 95% histogram bands and a χ² table beneath the panels.
Equivalent five-page PDFs are available for
[class 0](distribution_chi2_uncertainty/distributions_uncertainty_0.pdf),
[class 1](distribution_chi2_uncertainty/distributions_uncertainty_1.pdf),
[class 2](distribution_chi2_uncertainty/distributions_uncertainty_2.pdf),
[class 3](distribution_chi2_uncertainty/distributions_uncertainty_3.pdf), and
[class 4](distribution_chi2_uncertainty/distributions_uncertainty_4.pdf).
The [χ² uncertainty table](distribution_chi2_uncertainty/chi2_uncertainty.csv)
contains all 180 model/class/observable results. Approximate 95% χ²
intervals come from 300 paired bootstrap resamples of the joint
original/reconstructed histogram. They quantify finite test-sample
variation conditional on the fitted model and chosen mask threshold;
they do not include training-seed or threshold-selection uncertainty.

A close **distribution** does not imply good **per-jet reconstruction**.
For example, 4×2 gives the closest τ32 distribution among the six
(χ²/ndf 333.1), yet its per-jet τ32 Pearson is only 0.006. Conversely,
2×4 and 4×2 reproduce the jet pT distribution closely (χ²/ndf ≈3.6–3.7)
while their per-jet pT MAEs remain 13.31 and 11.48.

## Interpretation

- **Equal 8-scalar capacity:** 4×2 improves the five pooled MAEs relative
  to 2×4, but the best validation AE losses differ by only 0.00002. The
  difference cannot be assigned solely to token layout because the PET body
  also has two more learnable tokens in 4×2.
- **Equal 16-scalar capacity:** 4×4 improves validation AE loss, jet pT,
  multiplicity and τ32 MAE relative to 2×8, while 2×8 is better
  on mass and τ21 MAE. The trade-off remains after validation threshold
  refinement.
- **Largest latent:** 4×8 has the lowest validation AE loss and best mass
  and τ21 MAE, but its multiplicity MAE is 0.932 and τ32 MAE is 0.320.
  A lower reconstruction loss therefore does not imply better preservation
  of every physics observable.
- **Smallest latent:** 2×2 has a much larger mass and τ21 error. Its small
  τ32 MAE is misleading as evidence of preserved per-jet information:
  pooled τ32 Pearson is only 0.174. The 2×2 bottleneck has only four raw
  scalars before a joint LayerNorm; this is consistent with a capacity
  bottleneck but does not isolate LayerNorm as its cause.
- **τ32 remains problematic:** 2×4 and 4×2 have pooled τ32 Pearson near
  zero (0.031 and 0.006) despite moderate MAE. The larger models have
  Pearson 0.592–0.639 but a large negative bias (about −0.26 to −0.31).
  Within-class correlation remains important; class-specific plots and
  metrics are provided in `refined_comparison/`.

If each of the five MAEs is divided by the original observable's test-set
standard deviation and then weighted equally, 4×2 has the lowest average
normalized MAE (0.486), followed by 4×4 (0.510) and 2×4 (0.512).
This is an explicit but optional weighting choice; 4×2's τ32 Pearson
of 0.006 shows why it cannot alone justify calling that latent the best.

## Mask diagnostic and limits

The [oracle-mask diagnostic](factorial/mask_sensitivity.pdf) selects the
true number of predicted slots for each test jet using mask score order.
It **uses test truth multiplicity** and is not a deployable or primary
result. It makes multiplicity MAE zero by construction, while pT, mass,
τ21 and τ32 MAEs change little for most models. Thus the observable errors
cannot be explained solely by hard-mask count mistakes. The exact values
and the primary predicted-mask values are both in
[summary.csv](factorial/summary.csv).

This is one training seed and a 50-epoch preliminary comparison. No latent
prior, diffusion generation or full-model training was run. None of the six
models is uniformly best over all five physical observables; model selection
requires an explicit priority among reconstruction error, multiplicity and
substructure fidelity.
