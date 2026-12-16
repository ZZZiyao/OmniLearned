# 2026-12-12: six AE 50-epoch training runs

All jobs request one node, four GPUs, 32 CPUs per task, four tasks per node,
and five hours under regular QOS. The second and third jobs for each model
have `afterok` dependencies on the preceding job. A completed run causes
later segments to exit successfully without retraining.

| Model | Segment 1 | Segment 2 | Segment 3 |
| --- | ---: | ---: | ---: |
| AE_2x2 | 63087056 | 63087057 | 63087058 |
| AE_2x4 | 63087060 | 63087061 | 63087062 |
| AE_2x8 | 63087063 | 63087064 | 63087065 |
| AE_4x2 | 63087066 | 63087067 | 63087068 |
| AE_4x4 | 63087069 | 63087070 | 63087071 |
| AE_4x8 | 63087072 | 63087073 | 63087074 |

At submission, all six first segments were pending for priority and all
successors were pending for dependency. No new smoke test was run; the pending
2x8 smoke job 63086863 was cancelled at the user's request.

Per-epoch `training_<tag>.json` stores train and validation values for
`loss_ae`, `loss_ot`, `loss_emd`, and `loss_met_ht` separately, as well as
`loss`. In encoder mode, `loss_ae` is the sum of the three reconstruction
terms and equals `loss` because the classifier and generator branches are
disabled. The text logs print the same four loss values after each epoch.
