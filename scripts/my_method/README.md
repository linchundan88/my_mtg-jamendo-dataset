# my_method: improved Jamendo baseline

Implementation lives in `scripts/my_method` and keeps compatibility with the
existing split pickles and `scripts/baseline/tag_list*.npy`.

## Improvements over `scripts/baseline`

1. **Model (residual + attention)**
   - Residual SE-CNN (`ResidualSEBlock` with squeeze-and-excitation channel
     attention), replacing the plain 5-layer VGG-like CNN.
   - Asymmetric downsampling (`(2,2)` on spatial stages, `(2,1)` on the last
     stage) preserves temporal resolution.
   - Frequency statistics pooling (mean + max over mel bands).

2. **Temporal modeling and pooling**
   - Bidirectional GRU over time frames.
   - Temporal attention pooling combined with mean and max pooling.

3. **Input multi-crop**
   - Full-length precomputed log-mel NPYs are supported directly.
   - Training: one random crop of 1364 frames (~29.1 s) per sample.
   - Validation/test: `--eval_crops` evenly spaced crops averaged in
     probability space (multi-crop TTA).
   - Already-cropped NPYs also work (short tracks are zero-padded).

4. **Data augmentation**
   - SpecAugment (frequency/time masks), random gain, Gaussian noise.
   - Mixup on normalized spectrograms/targets.

5. **Loss**
   - Default **Asymmetric Loss (ASL)** for multi-label class imbalance.
   - Optional Focal Loss or BCE (with `--auto_pos_weight`).
   - Logit-space implementation (`BCEWithLogitsLoss`-style numerical stability).

6. **Training recipe**
   - AdamW + warmup + cosine annealing.
   - AMP, gradient clipping, early stopping, best model selected by validation
     metric (`--best_metric`, default macro ROC-AUC).

## Usage

Use the full-length log-mel NPY root (recommended, enables random/multi-crop):

```bash
python3 scripts/my_method/main.py \
  --mode TRAIN --subset all --split 0 \
  --audio_path /disk_data_new1/data1/data_new_1/MTG-Jamendo-dataset-full/npy \
  --model_save_path /path/to/models/all_split0_my_method \
  --epochs 100 --batch_size 32 --num_workers 8
```

Test with multi-crop averaging:

```bash
python3 scripts/my_method/main.py \
  --mode TEST --subset all --split 0 \
  --audio_path /disk_data_new1/data1/data_new_1/MTG-Jamendo-dataset-full/npy \
  --model_save_path /path/to/models/all_split0_my_method \
  --results_dir /path/to/results_my_method --eval_crops 5
```

You can also pass the cropped root
`/disk_data_new1/data1/data_new_1/MTG-Jamendo-dataset-full/cropped`;
in that case only augmentation/TTA on the 29.1 s segment is possible.

## Useful options

- Loss: `--loss asl|focal|bce`, `--asl_gamma_neg 4`, `--asl_clip 0.05`,
  `--auto_pos_weight`, `--max_pos_weight 50`
- Augmentation: `--no-augment`, `--no-specaug`, `--mixup_alpha 0`,
  `--augment_gain_db 3`, `--augment_noise_std 0.05`
- Multi-crop: `--val_crops 1` during training, `--eval_crops 5` for test
- Model: `--base_channels 64`, `--gru_hidden 128`, `--gru_layers 1`,
  `--dropout 0.3`
- Ablation switches: `--no-use_residual`, `--no-use_se`, `--no-use_gru`,
  `--pooling mean|max|mean_max|attention|mean_max_attention`,
  `--freq_pooling mean|max|mean_max`, `--train_crop_mode random|center`
- Optimisation: `--lr 3e-4`, `--scheduler cosine`, `--warmup_epochs 3`,
  `--patience 20`, `--no-early_stopping`
- Smoke test on a few samples: `--limit_train 64 --limit_val 32`
  (and `--num_workers 0 --device cpu` if needed)

Test outputs are written to `--results_dir`:
`roc_auc_<subset>_<split>.npy`, `pr_auc_<subset>_<split>.npy`, `prd.npy`,
`song_list.npy`, and `metrics_<subset>_<split>.json`.

## Ablation experiments

`ablation.py` runs train + test for each variant under a separate directory
and collects macro ROC-AUC / PR-AUC / F1 into
`ablation_summary.json` and `ablation_summary.tsv`.

Available variants (see `--list`):

| Variant | Flag(s) | Component removed/replaced |
|---|---|---|
| `full` | none | Full improved model |
| `no_residual` | `--no-use_residual` | Residual skip connections |
| `no_se` | `--no-use_se` | SE channel attention |
| `no_gru` | `--no-use_gru` | BiGRU temporal modeling |
| `no_attention_pooling` | `--pooling mean_max` | Attention pooling |
| `freq_pooling_mean` | `--freq_pooling mean` | Frequency max pooling |
| `no_random_crop` | `--train_crop_mode center` | Random-crop training |
| `no_specaug` | `--no-specaug` | SpecAugment |
| `no_mixup` | `--mixup_alpha 0` | Mixup |
| `no_augmentation` | `--no-augment --no-specaug --mixup_alpha 0 --train_crop_mode center` | All augmentation (incl. random crop) |
| `no_multicrop_tta` | `--eval_crops 1` | Multi-crop test-time averaging (reuses full model if available) |
| `loss_bce` | `--loss bce` | ASL loss (replaced by BCE) |
| `loss_focal` | `--loss focal` | ASL loss (replaced by Focal) |

Run all variants sequentially:

```bash
python3 scripts/my_method/ablation.py \
  --audio_path /path/to/full_npy \
  --model_save_path /path/to/ablation_runs \
  --epochs 100 --batch_size 32 --num_workers 8
```

Run selected variants, or resume interrupted runs:

```bash
python3 scripts/my_method/ablation.py \
  --audio_path /path/to/full_npy \
  --model_save_path /path/to/ablation_runs \
  --variants full no_se no_gru loss_bce

python3 scripts/my_method/ablation.py \
  --audio_path /path/to/full_npy \
  --model_save_path /path/to/ablation_runs --resume
```

Run variants in parallel across two GPUs:

```bash
python3 scripts/my_method/ablation.py \
  --audio_path /path/to/full_npy \
  --model_save_path /path/to/ablation_runs \
  --epochs 100 --batch_size 32 --num_workers 8 --gpus 0 1
```

Extra options unknown to `ablation.py` (e.g. `--limit_train`, `--no-early_stopping`)
are forwarded to `main.py`. Use `--dry_run` to inspect commands, and
`--list` to print the available variants.
