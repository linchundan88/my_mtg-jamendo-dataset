# my_method Ablation Report

- Subset / split: `all` / 0 (183 classes, 11,565 test tracks)
- Train config: 100 epochs max, batch 32, seed 42, ASL loss (unless noted), 5-crop TTA (unless noted)
- Status: 13 / 13 variants finished OK
- Run window: 2026-12-25 17:21 – 2026-12-26 10:17 (2 GPUs in parallel)

| Variant | Test ROC-AUC | Test PR-AUC | Test F1 | dROC | dPR | dF1 | Best epoch | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| loss_bce | 0.8207 | 0.1412 | 0.0560 | +0.0020 | +0.0070 | -0.0665 | 47 | 189.8m |
| no_attention_pooling | 0.8199 | 0.1386 | 0.1346 | +0.0012 | +0.0043 | +0.0121 | 42 | 175.9m |
| no_se | 0.8199 | 0.1403 | 0.1330 | +0.0012 | +0.0060 | +0.0105 | 66 | 225.1m |
| **full** | **0.8187** | **0.1343** | **0.1225** | 0 | 0 | 0 | 36 | 159.3m |
| no_gru | 0.8185 | 0.1338 | 0.1193 | -0.0003 | -0.0005 | -0.0032 | 36 | 163.0m |
| freq_pooling_mean | 0.8184 | 0.1366 | 0.1238 | -0.0004 | +0.0023 | +0.0013 | 34 | 159.2m |
| no_mixup | 0.8166 | 0.1339 | 0.1320 | -0.0021 | -0.0003 | +0.0095 | 26 | 131.1m |
| loss_focal | 0.8165 | 0.1286 | 0.0351 | -0.0022 | -0.0057 | -0.0874 | 24 | 130.2m |
| no_specaug | 0.8146 | 0.1329 | 0.1221 | -0.0041 | -0.0014 | -0.0003 | 26 | 136.0m |
| no_random_crop | 0.8143 | 0.1309 | 0.1200 | -0.0044 | -0.0034 | -0.0025 | 27 | 133.9m |
| no_residual | 0.8131 | 0.1288 | 0.1166 | -0.0057 | -0.0055 | -0.0059 | 58 | 213.9m |
| no_augmentation | 0.8022 | 0.1194 | 0.1042 | -0.0165 | -0.0149 | -0.0183 | 10 | 89.2m |
| no_multicrop_tta (test-only) | 0.8015 | 0.1240 | 0.1251 | -0.0173 | -0.0103 | +0.0026 | 36 (reused full) | 0.3m |

## Conclusions (single split / single seed, deltas < ~0.003 ROC-AUC are near noise)

- **Clearly useful**: data augmentation as a whole (-0.0165 ROC / -0.0149 PR without it), 5-crop TTA (-0.0173 ROC / -0.0103 PR), residual connections (-0.0057 ROC / -0.0055 PR), random crop (-0.0044 ROC), SpecAugment (-0.0041 ROC).
- **Small / minimal effect**: BiGRU (-0.0003 ROC), frequency mean-only pooling (-0.0004 ROC, +0.0023 PR), Mixup (-0.0021 ROC, +0.0095 F1).
- **No measurable benefit here**: SE attention (+0.0012 ROC and +0.0105 F1 when removed) and attention pooling (+0.0012 ROC and +0.0121 F1 when replaced by mean+max). Could simplify the model.
- **Loss**: BCE slightly edges ASL on ROC/PR (+0.0020 / +0.0070) but F1 collapses at the default threshold (0.0560 vs 0.1225) due to calibration; Focal is worse across all metrics. ASL is the best choice for F1 at the default 0.5 threshold.
- Note: the `full` variant retrained here (0.8187) is slightly below the earlier standalone my_method run (0.8220), indicating ~0.003 run-to-run variance.
