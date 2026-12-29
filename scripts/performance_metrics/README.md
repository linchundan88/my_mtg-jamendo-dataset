# performance_metrics

Evaluation and statistical comparison utilities for the MTG-Jamendo baseline
and the improved `scripts/my_method` model.

## Scripts

### `my_performance_metrics.py`

Computes for both baseline and new method:
- Macro ROC-AUC and macro PR-AUC on all 183 tags with 95% paired-bootstrap confidence intervals
- Top-50 (dense tag subset) macro ROC-AUC and macro PR-AUC with 95% paired-bootstrap confidence intervals
- Per-label ROC-AUC and PR-AUC with 95% bootstrap CIs and difference (new - baseline)

Predictions are aligned to the ground-truth test split by `song_list.npy`, so
different prediction orderings between methods are handled automatically.

```bash
python3 scripts/performance_metrics/my_performance_metrics.py \
  --n-bootstrap 1000 --seed 42 \
  --output-dir scripts/performance_metrics/results
```

Default inputs:
- baseline: `/disk_data_new1/data1/data_new_1/MTG-Jamendo-dataset-full/results`
- new method: `/disk_data_new1/data1/data_new_1/MTG-Jamendo-dataset-full/results_my_method`
- ground truth: `data/splits/split-0/all_test_dict.pickle`
- tags: `scripts/baseline/tag_list.npy`
- top-50 dense tags: `scripts/baseline/tag_list_50.npy`

Outputs in `--output-dir`:
- `performance_metrics.json` (includes `macro_roc_auc`, `macro_pr_auc`, `top50_roc_auc`, and `top50_pr_auc`)
- `macro_roc_auc.tsv`, `macro_pr_auc.tsv`
- `top50_roc_auc.tsv`, `top50_pr_auc.tsv`
- `per_label_roc_auc.tsv`, `per_label_pr_auc.tsv`

### `my_draw_chart.py`

Draws test-set macro-average ROC curves and a grouped bar chart of ROC-AUC
with 95% bootstrap confidence intervals for Overall, Genre, Instrument,
Mood/Theme, and Top-50 (all test tracks). Outputs are written to `results/charts/`:
`roc_curves.png`, `roc_auc_bar_chart.png`, and `roc_auc_with_ci.tsv`.

### `my_statistical_tests.py`

Tests whether macro ROC-AUC and macro PR-AUC differ between baseline and new method:
- **Paired bootstrap test** for macro ROC-AUC and PR-AUC differences on all 183 tags:
  95% CI, bootstrap SE, two-sided p-value (centered bootstrap null)
- **Top-50 dense tag subset paired bootstrap tests** for macro ROC-AUC and PR-AUC
  (same paired replicates, restricted to the official top-50 tags)
- **Per-label paired DeLong test** for ROC-AUC, with Holm-Bonferroni correction
  (applied separately for all 183 tags and for the top-50 subset)
- **Per-label paired bootstrap test** for PR-AUC, with Holm correction
  (applied separately for all 183 tags and for the top-50 subset)

```bash
python3 scripts/performance_metrics/my_statistical_tests.py \
  --n-bootstrap 2000 --seed 42 \
  --output-dir scripts/performance_metrics/results
```

Outputs:
- `statistical_tests.json` (full and `top50_*` results)
- `statistical_tests_summary.tsv`
- `per_label_delong_tests.tsv`
- `per_label_pr_auc_bootstrap_tests.tsv`
- `top50_per_label_delong_tests.tsv`
- `top50_per_label_pr_auc_bootstrap_tests.tsv`

## Current results (split-0 test, subset=all)

| Method | Macro ROC-AUC | 95% CI | Macro PR-AUC | 95% CI |
|---|---:|---:|---:|---:|
| Baseline | 0.7691 | 0.7648 - 0.7738 | 0.0964 | 0.0962 - 0.1015 |
| my_method | 0.8220 | 0.8183 - 0.8260 | 0.1378 | 0.1377 - 0.1443 |

- Macro ROC-AUC difference: **+0.0529**, 95% CI **+0.0489 to +0.0569**,
  paired bootstrap p < 0.001, statistically significant.
- Macro PR-AUC difference: **+0.0414**, 95% CI **+0.0391 to +0.0450**,
  paired bootstrap p < 0.001, statistically significant.
- (p-values are bounded below by 1/(B+1); with B=2000 this is ~0.0005.)
- Per-label DeLong ROC-AUC: new method better on 173/183 labels,
  Holm-corrected significant on 91/183 labels.
- Per-label PR-AUC: new method better on 169/183 labels; 83 nominal p<0.05;
  Holm-corrected 0/183 (limited by the 1/2001 bootstrap p-value floor with 183 tests).

### Top-50 dense tags (50 most frequent tags, test set)

| Method | Top-50 ROC-AUC | 95% CI | Top-50 PR-AUC | 95% CI |
|---|---:|---:|---:|---:|
| Baseline | 0.7939 | 0.7906 - 0.7973 | 0.2264 | 0.2236 - 0.2326 |
| my_method | 0.8308 | 0.8277 - 0.8339 | 0.2942 | 0.2902 - 0.3010 |

- Top-50 ROC-AUC difference: **+0.0369**, 95% CI **+0.0341 to +0.0397**,
  paired bootstrap p = 0.000500 (normal approximation p = 5.81e-151),
  statistically significant.
- Top-50 PR-AUC difference: **+0.0678**, 95% CI **+0.0637 to +0.0718**,
  paired bootstrap p = 0.000500 (normal approximation p = 6.97e-230),
  statistically significant.
- Top-50 per-label DeLong ROC-AUC: new method better on 48/50 tags;
  42/50 significant after Holm correction.
- Top-50 per-label PR-AUC: new method better on 47/50 tags;
  33/50 significant after Holm correction.
