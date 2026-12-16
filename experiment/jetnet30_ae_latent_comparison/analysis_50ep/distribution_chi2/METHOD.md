# Histogram χ² method

The primary input is the predicted-mask test evaluation. Original and
reconstructed histograms use the same bins for all six models within
each class and observable. Multiplicity has integer bins 0–30. Each
continuous observable has 58 linear bins between the original 0.5th
and 99.5th percentiles, plus underflow and overflow bins. Invalid
values are excluded from histograms and reported in chi2.csv.

For bin counts O_i and R_i, E_Oi=N_O(O_i+R_i)/(N_O+N_R) and
E_Ri=N_R(O_i+R_i)/(N_O+N_R). The two-sample Pearson statistic is
χ²=Σ[(O_i−E_Oi)²/E_Oi+(R_i−E_Ri)²/E_Ri], over nonempty pooled
bins; ndf is the number of such bins minus one. Also report the
sample-size-independent shape distance 0.5 Σ(p_i−q_i)²/(p_i+q_i),
where p and q are normalized bin probabilities (range 0–1).

The jets are paired original/reconstruction observations, so the
usual independent-sample chi-square p-value is not valid. Use χ²/ndf
and the shape distance only as descriptive distribution comparisons.
