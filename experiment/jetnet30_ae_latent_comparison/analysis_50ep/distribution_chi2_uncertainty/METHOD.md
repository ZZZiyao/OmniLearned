# Uncertainty definition

All distributions are from the primary predicted-mask evaluation.
All six models use the same original-jet-derived bins within each class
and observable; bin definitions and χ² formula are in the earlier
distribution_chi2/METHOD.md. Each plot has original and reconstructed
marginal 95% normal-approximation binomial uncertainty bands.

For χ²/ndf and χ² shape distance, 300 paired bootstrap
replicates draw from the observed joint original/reconstructed bin
contingency table using a multinomial sample of the same number of
paired jets. The reported 95% interval is the 2.5th–97.5th percentile.
The ndf is fixed to the observed number of nonempty pooled bins minus one.
Bin edges are also treated as fixed. Because χ² is nonnegative and quadratic,
the bootstrap percentile range can be asymmetric and need not be centered
on the observed value, especially when the two histograms are very close.

These intervals cover finite test-sample variation conditional on
the trained model and fixed validation-chosen mask threshold. They do
not include training-seed variability or uncertainty from threshold
selection or bin-edge selection. Compare models only within the same
class and observable. Original and reconstructed jets are paired, so no ordinary
independent-sample chi-square p-value is reported.
