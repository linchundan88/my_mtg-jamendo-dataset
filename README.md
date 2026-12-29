# The MTG-Jamendo Dataset

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.3826813.svg)](https://doi.org/10.5281/zenodo.3826813)

We present the MTG-Jamendo Dataset, a new open dataset for music auto-tagging. It is built using music available at Jamendo under Creative Commons licenses and tags provided by content uploaders. The dataset contains over 55,000 full audio tracks with 195 tags from genre, instrument, and mood/theme categories. We provide elaborated data splits for researchers and report the performance of a simple baseline approach on five different sets of tags: genre, instrument, mood/theme, top-50, and overall.

This repository is an extension of the original [MTG-Jamendo dataset repository](https://github.com/MTG/mtg-jamendo-dataset). It retains the original metadata, download scripts, official splits, and baseline, and adds a new proposed method together with its evaluation, statistical testing, ablation-study, and reporting workflow.

A subset of the dataset was used in the [Emotion and Theme Recognition in Music Task](https://multimediaeval.github.io/2021-Emotion-and-Theme-Recognition-in-Music-Task/) within [MediaEval 2019-2021](https://multimediaeval.github.io/).

<!-- TOC start (generated with https://github.com/derlin/bitdowntoc) -->
Table of contents:
* [Repository Extension and Data Scope](#repository-extension-and-data-scope)
* [Structure](#structure)
    + [Metadata files in `data`](#metadata-files-in-data)
    + [Statistics in `stats`](#statistics-in-stats)
+ [Using the dataset](#using-the-dataset)
    + [Requirements](#requirements)
    + [Downloading the data](#downloading-the-data)
    + [Loading data in python](#loading-data-in-python)
    + [Reproduce postprocessing & statistics](#reproduce-postprocessing--statistics)
    + [Recreate subsets](#recreate-subsets)
    + [Reproduce experiments](#reproduce-experiments)
* [New method, evaluation, and statistical analysis](#new-method-evaluation-and-statistical-analysis)
    + [Improved method (scripts/my_method)](#improved-method-scriptsmy_method)
    + [Training and test commands](#training-and-test-commands)
    + [Trained model checkpoints](#trained-model-checkpoints)
    + [Performance metrics and 95% confidence intervals](#performance-metrics-and-95-confidence-intervals)
    + [Hypothesis testing](#hypothesis-testing)
    + [ROC curves and ROC-AUC charts](#roc-curves-and-roc-auc-charts)
    + [Ablation study](#ablation-study)
    + [Current test-set results](#current-test-set-results)
    + [Generated figures and result files](#generated-figures-and-result-files)
* [Related Datasets](#related-datasets)
    + [Music Classification Annotations](#music-classification-annotations)
    + [Song Describer](#song-describer)
    + [MuChoMusic](#muchomusic)
    + [ManyMusic](#manymusic)
* [Research challenges using the dataset](#research-challenges-using-the-dataset)
* [Citing the dataset](#citing-the-dataset)
* [License](#license)
* [Acknowledgments](#acknowledgments)
<!-- TOC end -->


## Repository Extension and Data Scope

This repository is built on top of the original MTG-Jamendo repository at
<https://github.com/MTG/mtg-jamendo-dataset>. In addition to the original
dataset utilities and baseline, this extension adds:

- a new proposed method implemented in `scripts/my_method` (Residual SE-CNN +
  BiGRU + temporal attention pooling, with multi-crop training/testing and
  augmentation);
- performance evaluation and statistical analysis in `scripts/performance_metrics`
  (macro/per-tag ROC-AUC and PR-AUC, 95% bootstrap confidence intervals, paired
  bootstrap tests, paired DeLong tests, and Holm-Bonferroni correction);
- an ablation study runner in `scripts/my_method/ablation.py` and chart
  generation in `scripts/performance_metrics/my_draw_chart.py`;
- trained model checkpoints in `trained_models/` for the baseline, the proposed
  method, and all ablation variants;
- generated figures and evaluation result files under
  `scripts/performance_metrics/results/charts/`.

**Data scope.** All experiments in this extension use the full MTG-Jamendo
dataset: all 55,525 tracks in the official dataset splits (32,859 training,
11,101 validation, and 11,565 test tracks for split-0) and all 183 tags
(87 genre, 40 instrument, and 56 mood/theme tags). Full-length log-mel
spectrograms are used. The top-50 dense label subset is reported only as an
additional evaluation subset alongside the complete 183-tag evaluation; it does
not replace the full-data results.

## Structure

### Metadata files in [`data`](https://github.com/MTG/mtg-jamendo-dataset/tree/master/data)

Pre-processing
- `raw.tsv` (56,639) - raw file without postprocessing
- `raw_30s.tsv`(55,701) - tracks with duration more than 30s
- `raw_30s_cleantags.tsv`(55,701) - with tags merged according to `tag_map.json`
- `raw_30s_cleantags_50artists.tsv`(55,609) - with tags that have at least 50 unique artists
- `tag_map.json` - map of tags that we merged
- `tags_top50.txt` - list of top 50 tags
- `autotagging.tsv` = `raw_30sec_cleantags_50artists.tsv` - base file for autotagging (after all postprocessing, 195 tags)

Subsets
- `autotagging_top50tags.tsv` (54,380) - only top 50 tags according to tag frequency in terms of tracks
- `autotagging_genre.tsv` (55,215) - only tracks with genre tags (95 tags), and only those tags
- `autotagging_instrument.tsv` (25,135) - instrument tags (41 tags)
- `autotagging_moodtheme.tsv` (18,486) - mood/theme tags (59 tags)

Splits
- `splits` folder contains training/validation/testing sets for `autotagging.tsv` and subsets
Note on file format: in `data/splits/split-*/autotagging*.tsv`, multiple tags in the TAGS section are separated by **tabs** (the number of columns is variable-width), not by ';' — parse accordingly. The evaluation labels are also available in the aligned `*_dict.pickle` files (11,565 test tracks x 183 tags; the rarest tag has 21 positive test tracks).

Note: A few tags are discarded in the splits to guarantee the same list of tags across all splits. For `autotagging.tsv`, this results in **55,525 tracks** annotated by **87 genre tags, 40 instrument tags, and 56 mood/theme tags** available in the splits.

Splits are generated from `autotagging.tsv`, containing all tags. For each split, the related subsets (top50, genre, instrument, mood/theme) are built filtering out unrelated tags and tracks without any tags.

Some additional metadata from Jamendo (artist, album name, track title, release date, track URL) is available in `raw.meta.tsv` (56,693).

### Statistics in [`stats`](https://github.com/MTG/mtg-jamendo-dataset/tree/master/stats)

![Top 20 tags per category](stats/raw_30s_cleantags_50artists/top20.png)

Statistics of number of tracks, albums and artists per tag sorted by number of artists.
Each directory has statistics for metadata file with the same name.
[Here](stats/raw_30s_cleantags_50artists) is the statistics for the `autotagging` set.
Statistics for subsets based on categories are not kept seperated due to it already included in `autotagging`.

## Using the dataset

### Requirements

* Python 3.7+
* Download dataset repository
```bash
git clone https://github.com/MTG/mtg-jamendo-dataset.git
cd mtg-jamendo-dataset
```
* Create virtual environment and install requirements
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r scripts/requirements.txt
```

The original requirements are kept in [`reguirements-orig.txt`](scripts/requirements-orig.txt)

### Downloading the data

All audio is distributed in 320kbps MP3 format. We recommend using this version of audio by default. For smaller download sizes, we also provide a lower-bitrate mono version of the same audio (converted from the full quality version to mono LAME VBR 2 `lame -V 2`). In addition we provide precomputed mel-spectrograms which are distributed as NumPy Arrays in NPY format (see computation parameters [in the code](https://github.com/MTG/mtg-jamendo-dataset/blob/master/scripts/melspectrograms.py)). We also provide precomputed statistical features from [Essentia](https://essentia.upf.edu) (used in the [AcousticBrainz](https://acousticbrainz.org) music database) in JSON format. The audio files and the NPY/JSON files are split into folders packed into TAR archives.

We provide the following data subsets:
- `raw_30s/audio` - all available audio for `raw_30s.tsv` in full quality (508 GB)
- `raw_30s/audio-low` - all available audio for `raw_30s.tsv` in low quality (156 GB)
- `raw_30s/melspecs` - mel-spectrograms for `raw_30s.tsv` (229 GB)
- `autotagging-moodtheme/audio` - audio for the mood/theme subset `autotagging_moodtheme.tsv` in full quality (152 GB)
- `autotagging-moodtheme/audio-low` - audio for the mood/theme subset `autotagging_moodtheme.tsv` in low quality (46 GB)
- `autotagging-moodtheme/melspecs` - mel-spectrograms for the `autotagging_moodtheme.tsv` subset (68 GB)

We provide a script to download and validate all files in the dataset. See its help message for more information:

```bash
python3 scripts/download/download.py -h
```
```
usage: download.py [-h] [--dataset {raw_30s,autotagging_moodtheme}]
                   [--type {audio,audio-low,melspecs,acousticbrainz}]
                   [--from {mtg,mtg-fast}] [--unpack] [--remove]
                   outputdir

Download the MTG-Jamendo dataset

positional arguments:
  outputdir             directory to store the dataset

options:
  -h, --help            show this help message and exit
  --dataset {raw_30s,autotagging_moodtheme}
                        dataset to download (default: raw_30s)
  --type {audio,audio-low,melspecs,acousticbrainz}
                        type of data to download (audio, audio in low quality,
                        mel-spectrograms, AcousticBrainz features) (default: audio)
  --from {mtg,mtg-fast}
                        download from MTG (server in Spain, slow),
                        or fast MTG mirror (Finland) (default: mtg-fast)
  --unpack              unpack tar archives (default: False)
  --remove              remove tar archives while unpacking one by one (use to
                        save disk space) (default: False)

```

For example, to download audio for the `autotagging_moodtheme.tsv` subset, unpack and validate all tar archives:

```
mkdir /path/to/download
python3 scripts/download/download.py --dataset autotagging_moodtheme --type audio /path/to/download --unpack --remove
```


Unpacking process is run after tar archive downloads are complete and validated. In the case of download errors, re-run the script to download missing files.

Due to the large size of the dataset, it can be useful to include the `--remove` flag to save disk space: in this case, tar archive are unpacked and immediately removed one by one.


### Loading data in python
Assuming you are working in `scripts` folder
```python
import commons

input_file = '../data/autotagging.tsv'
tracks, tags, extra = commons.read_file(input_file)
```

`tracks` is a dictionary with `track_id` as key and track data as value:
```python
{
    1376256: {
    'artist_id': 490499,
    'album_id': 161779,
    'path': '56/1376256.mp3',
    'duration': 166.0,
    'tags': [
        'genre---easylistening',
        'genre---downtempo',
        'genre---chillout',
        'mood/theme---commercial',
        'mood/theme---corporate',
        'instrument---piano'
        ],
    'genre': {'chillout', 'downtempo', 'easylistening'},
    'mood/theme': {'commercial', 'corporate'},
    'instrument': {'piano'}
    }
    ...
}
```
`tags` contains mapping of tags to `track_id`:
```python
{
    'genre': {
        'easylistening': {1376256, 1376257, ...},
        'downtempo': {1376256, 1376257, ...},
        ...
    },
    'mood/theme': {...},
    'instrument': {...}
}
```
`extra` has information that is useful to format output file, so pass it to `write_file` if you are using it, otherwise you can just ignore it

### Reproduce postprocessing & statistics

* Recompute statistics for `raw` and `raw_30s`
```bash
python3 scripts/get_statistics.py data/raw.tsv stats/raw
python3 scripts/get_statistics.py data/raw_30s.tsv stats/raw_30s
```

* Clean tags and recompute statistics (`raw_30s_cleantags`)
```bash
python3 scripts/clean_tags.py data/raw_30s.tsv data/tag_map.json data/raw_30s_cleantags.tsv
python3 scripts/get_statistics.py data/raw_30s_cleantags.tsv stats/raw_30s_cleantags
```

* Filter out tags with low number of unique artists and recompute statistics (`raw_30s_cleantags_50artists`)
```bash
python3 scripts/filter_fewartists.py data/raw_30s_cleantags.tsv 50 data/raw_30s_cleantags_50artists.tsv --stats-directory stats/raw_30s_cleantags_50artists
```

* `autotagging` file in `data` and folder in `stats` is a symbolic link to `raw_30s_cleantags_50artists`

* Visualize top 20 tags per category
```bash
python3 scripts/visualize_tags.py stats/autotagging 20  # generates top20.pdf figure
```

### Recreate subsets
* Create subset with only top50 tags by number of tracks
```bash
python3 scripts/filter_toptags.py data/autotagging.tsv 50 data/autotagging_top50tags.tsv --stats-directory stats/autotagging_top50tags --tag-list data/tags/tags_top50.txt
python3 scripts/split_filter_subset.py data/splits autotagging autotagging_top50tags --subset-file data/tags/top50.txt
```

* Create subset with only mood/theme tags (or other category: genre, instrument)
```bash
python3 scripts/filter_category.py data/autotagging.tsv mood/theme data/autotagging_moodtheme.tsv --tag-list data/tags/moodtheme.txt
python3 scripts/split_filter_subset.py data/splits autotagging autotagging_moodtheme --category mood/theme
```

### Reproduce experiments
* Preprocessing
```bash
python3 scripts/baseline/get_npy.py run 'your_path_to_spectrogram_npy'
```

* Train
```bash
python3 scripts/baseline/main.py --mode 'TRAIN'
```
* Test
```bash
python3 scripts/baseline/main.py --mode 'TEST'
```
```
optional arguments:
  --batch_size                batch size (default: 32)
  --mode {'TRAIN', 'TEST'}    train or test (default: 'TRAIN')
  --model_save_path           path to save trained models (default: './models')
  --audio_path                path of the dataset (default='/home')
  --split {0, 1, 2, 3, 4}     split of data to use (default=0)
  --subset {'all', 'genre', 'instrument', 'moodtheme', 'top50tags'}
                              subset to use (default='all')
```

#### Results

* [ML4MD2019](results/ml4md2019): 5 splits, 5 tag sets (3 categories, top50, all)
* [Mediaeval2019](results/mediaeval2019): split-0, mood/theme category

## New method, evaluation, and statistical analysis

This repository includes additional code for an improved method and a complete statistical evaluation pipeline. All evaluation utilities use the test split and align predictions to the canonical test order via `song_list.npy`.

### Improved method (scripts/my_method)

The improved method (`scripts/my_method`) extends the baseline with:

- **Residual SE-CNN backbone**: ResNet-style residual blocks with identity or 1x1-convolution projection shortcuts, squeeze-and-excitation channel attention, and asymmetric downsampling ((2, 2) in stages 1-4 and (2, 1) in stage 5 to preserve temporal resolution).
- **Frequency statistics pooling**: mean + max pooling over the mel-frequency axis followed by a LayerNorm-equipped projection.
- **Bidirectional GRU temporal modeling**: one-layer BiGRU with hidden size 128 per direction over the frame sequence.
- **Multi-scale temporal pooling**: temporal mean, temporal max, and additive temporal attention pooling.
- **Two-layer MLP classifier**: hidden size 256 with dropout, producing raw logits for 183 tags.
- **Full-length log-mel input**: random 1,364-frame crops during training and 5-crop test-time averaging (TTA).
- **Augmentation**: random crop, random gain, Gaussian noise, SpecAugment, and Mixup.
- **Losses**: Asymmetric Loss (default, `gamma_neg=4`, `gamma_pos=0`, `clip=0.05`), with optional Focal Loss and BCEWithLogitsLoss.
- **Training recipe**: AdamW with linear warmup and cosine annealing, AMP, gradient clipping, early stopping, and best-checkpoint selection by validation macro ROC-AUC.

See `scripts/my_method/README.md` for all model, loss, augmentation, and optimization options.

### Training and test commands

Train the improved method on full-length log-mel spectrograms:

```bash
python3 scripts/my_method/main.py \
  --mode TRAIN --subset all --split 0 \
  --audio_path /path/to/full_npy_root \
  --model_save_path trained_models/my_method_all_split0 \
  --epochs 100 --batch_size 32 --num_workers 8
```

Evaluate on the test split with 5-crop TTA:

```bash
python3 scripts/my_method/main.py \
  --mode TEST --subset all --split 0 \
  --audio_path /path/to/full_npy_root \
  --model_save_path trained_models/my_method_all_split0 \
  --results_dir /path/to/results_my_method \
  --eval_crops 5 --batch_size 32 --num_workers 8
```

Test outputs include `metrics_all_0.json`, `prd.npy`, `song_list.npy`, `roc_auc_all_0.npy`, and `pr_auc_all_0.npy`.

### Trained model checkpoints

Trained checkpoints are stored in the `trained_models/` directory in the
repository:

- `trained_models/my_method_all_split0/best_model.pth` - best proposed-method
  checkpoint selected by validation macro ROC-AUC.
- `trained_models/all_split0/best_model.pth` - baseline checkpoint.
- `trained_models/ablation_my_method/<variant>/best_model.pth` - best checkpoint
  for each of the 13 ablation variants (`full`, `no_residual`, `no_se`,
  `no_gru`, `no_attention_pooling`, `freq_pooling_mean`, `no_random_crop`,
  `no_specaug`, `no_mixup`, `no_augmentation`, `no_multicrop_tta`, `loss_bce`,
  and `loss_focal`). Each variant directory also stores its test-set prediction
  matrix and evaluation outputs (`prd.npy`, `song_list.npy`,
  `metrics_all_0.json`, `roc_auc_all_0.npy`, and `pr_auc_all_0.npy`).

The main model directory `trained_models/my_method_all_split0/` also stores the
test-set prediction matrix and evaluation outputs (`prd.npy`, `song_list.npy`,
`metrics_all_0.json`, `roc_auc_all_0.npy`, and `pr_auc_all_0.npy`) together
with the training and test logs (`train_my_method_all.log` and
`test_my_method_all.log`). The directories also retain `last_model.pth`,
`best_metrics.json`, and the ablation summary files. When `--model_save_path`
is passed to
`scripts/my_method/main.py` or `scripts/my_method/ablation.py`, the
`best_model.pth` file is updated in that directory whenever the validation
macro ROC-AUC improves.

### Performance metrics and 95% confidence intervals

`scripts/performance_metrics/my_performance_metrics.py` computes:

- per-tag ROC-AUC and PR-AUC (average precision);
- macro ROC-AUC and macro PR-AUC (unweighted mean over valid tags);
- top-50 (dense tag) macro ROC-AUC and macro PR-AUC, using the official `scripts/baseline/tag_list_50.npy` subset (50 most frequent tags);
- 95% paired-bootstrap confidence intervals and bootstrap standard deviations for the overall, top-50, and per-tag metrics.

Predictions are aligned to the ground truth using `song_list.npy`. Resampling is performed at the track level with paired bootstrap weights shared by baseline and proposed predictions, using `B = 1000` and seed `42` by default. Tied scores are handled with weighted mid-ranks. Outputs are written to `scripts/performance_metrics/results/`:

- `performance_metrics.json` (includes `macro_roc_auc`, `macro_pr_auc`, `top50_roc_auc`, and `top50_pr_auc`)
- `macro_roc_auc.tsv`, `macro_pr_auc.tsv`
- `top50_roc_auc.tsv`, `top50_pr_auc.tsv`
- `per_label_roc_auc.tsv`, `per_label_pr_auc.tsv`

Example:

```bash
python3 scripts/performance_metrics/my_performance_metrics.py \
  --baseline-dir /path/to/results_baseline \
  --new-dir /path/to/results_my_method \
  --n-bootstrap 1000 --seed 42 \
  --output-dir scripts/performance_metrics/results
```

### Hypothesis testing

`scripts/performance_metrics/my_statistical_tests.py` tests whether the proposed method differs from the baseline:

- **Macro ROC-AUC and macro PR-AUC (all 183 tags)**: paired bootstrap test (`B = 2000` by default, seed `42`) reporting the difference (new minus baseline), 95% confidence interval of the difference, bootstrap standard error, z-statistic, centered-null paired bootstrap p-value, and normal-approximation p-value.
- **Top-50 (dense tag subset) macro ROC-AUC and macro PR-AUC**: the same paired bootstrap tests and 95% CIs restricted to the official 50 most frequent tags.
- **Per-tag ROC-AUC**: paired DeLong test across the 183 tags and across the top-50 tags, with Holm-Bonferroni correction applied separately within each tag set.
- **Per-tag PR-AUC**: paired bootstrap test across the 183 tags and across the top-50 tags, with Holm-Bonferroni correction applied separately within each tag set.

Outputs are written to `scripts/performance_metrics/results/`:

- `statistical_tests.json` (includes both full 183-tag and `top50_*` results)
- `statistical_tests_summary.tsv`
- `per_label_delong_tests.tsv`
- `per_label_pr_auc_bootstrap_tests.tsv`
- `top50_per_label_delong_tests.tsv`
- `top50_per_label_pr_auc_bootstrap_tests.tsv`

Example:

```bash
python3 scripts/performance_metrics/my_statistical_tests.py \
  --baseline-dir /path/to/results_baseline \
  --new-dir /path/to/results_my_method \
  --n-bootstrap 2000 --seed 42 --alpha 0.05 \
  --output-dir scripts/performance_metrics/results
```

The paired bootstrap p-value is bounded below by `1 / (B + 1)` (approximately `0.0005` for `B = 2000`).

### ROC curves and ROC-AUC charts

`scripts/performance_metrics/my_draw_chart.py` generates:

- test-set macro-average ROC curves for the baseline and proposed method;
- a grouped bar chart of test-set ROC-AUC for Overall, Genre, Instrument, Mood/Theme, and Top-50 (all test tracks) with 95% bootstrap confidence intervals;
- a summary TSV with the plotted values.

Example:

```bash
python3 scripts/performance_metrics/my_draw_chart.py \
  --baseline-dir /path/to/results_baseline \
  --new-dir /path/to/results_my_method \
  --output-dir scripts/performance_metrics/results/charts \
  --n-bootstrap 1000 --seed 42
```

Generated files:

- `scripts/performance_metrics/results/charts/roc_curves.png`
- `scripts/performance_metrics/results/charts/roc_auc_bar_chart.png`
- `scripts/performance_metrics/results/charts/roc_auc_with_ci.tsv`

### Ablation study

`scripts/my_method/ablation.py` trains and tests 13 variants that disable or replace one component at a time:

| Variant | Switch(es) | Component removed / replaced |
|---|---|---|
| `full` | none | Full proposed model |
| `no_residual` | `--no-use_residual` | Residual skip connections |
| `no_se` | `--no-use_se` | SE channel attention |
| `no_gru` | `--no-use_gru` | BiGRU temporal modeling |
| `no_attention_pooling` | `--pooling mean_max` | Temporal attention pooling |
| `freq_pooling_mean` | `--freq_pooling mean` | Frequency max pooling |
| `no_random_crop` | `--train_crop_mode center` | Random-crop training |
| `no_specaug` | `--no-specaug` | SpecAugment |
| `no_mixup` | `--mixup_alpha 0` | Mixup |
| `no_augmentation` | `--no-augment --no-specaug --mixup_alpha 0 --train_crop_mode center` | All augmentation (including random crop) |
| `no_multicrop_tta` | `--eval_crops 1` | Multi-crop TTA (test-only; reuses full checkpoint) |
| `loss_bce` | `--loss bce` | ASL loss (replaced by BCE) |
| `loss_focal` | `--loss focal` | ASL loss (replaced by Focal) |

Run all variants (optionally in parallel on two GPUs):

```bash
python3 scripts/my_method/ablation.py \
  --audio_path /path/to/full_npy_root \
  --model_save_path /path/to/ablation_runs \
  --epochs 100 --batch_size 32 --num_workers 8 \
  --val_crops 1 --eval_crops 5 --seed 42 \
  --gpus 0 1 --resume
```

Results are aggregated into `ablation_summary.json` and `ablation_summary.tsv` with test macro ROC-AUC, PR-AUC, F1, status, runtime, flags, and descriptions. Use `--list` to list variants, `--variants full no_se no_gru` to run selected variants, and `--dry_run` to inspect commands.

### Current test-set results

Test set: split-0, subset=all (11,565 tracks, 183 tags).

| Method | Macro ROC-AUC (95% CI) | Macro PR-AUC (95% CI) |
|---|---:|---:|
| Baseline | 0.7691 (0.7648-0.7738) | 0.0964 (0.0962-0.1015) |
| Proposed method | 0.8220 (0.8183-0.8260) | 0.1378 (0.1377-0.1443) |
| Difference (paired bootstrap) | +0.0529 (+0.0489 to +0.0569), p < 0.001 | +0.0414 (+0.0391 to +0.0450), p < 0.001 |

Top-50 dense tags (50 most frequent tags, test set):

| Method | Top-50 ROC-AUC (95% CI) | Top-50 PR-AUC (95% CI) |
|---|---:|---:|
| Baseline | 0.7939 (0.7906-0.7973) | 0.2264 (0.2236-0.2326) |
| Proposed method | 0.8308 (0.8277-0.8339) | 0.2942 (0.2902-0.3010) |
| Difference (paired bootstrap) | +0.0369 (+0.0341 to +0.0397), p < 0.001 | +0.0678 (+0.0637 to +0.0718), p < 0.001 |

Top-50 paired bootstrap tests: Macro ROC-AUC difference +0.0369, 95% CI +0.0341 to +0.0397, paired bootstrap p = 0.000500 (normal approximation p = 5.81e-151); Macro PR-AUC difference +0.0678, 95% CI +0.0637 to +0.0718, paired bootstrap p = 0.000500 (normal approximation p = 6.97e-230). Top-50 per-tag paired DeLong ROC-AUC tests favor the proposed method on 48/50 tags (42 significant after Holm correction), and top-50 per-tag paired bootstrap PR-AUC tests favor it on 47/50 tags (33 significant after Holm correction).

Per-tag paired DeLong ROC-AUC tests (Holm-corrected) favor the proposed method on 173 of 183 tags, with 91 tags significant after correction. Per-tag paired bootstrap PR-AUC tests favor the proposed method on 169 of 183 tags.

### Generated figures and result files

- `scripts/performance_metrics/results/charts/roc_curves.png` - test-set macro-average ROC curves for the baseline and proposed method.
- `scripts/performance_metrics/results/charts/roc_auc_bar_chart.png` - ROC-AUC bar chart with 95% bootstrap confidence intervals for Overall, Genre, Instrument, Mood/Theme, and Top-50 (all test tracks).
- `scripts/performance_metrics/results/charts/roc_auc_with_ci.tsv` - numeric values plotted in the ROC-AUC bar chart.
- `scripts/performance_metrics/results/performance_metrics.json` - macro, top-50, and per-tag ROC-AUC / PR-AUC results with 95% CIs.
- `scripts/performance_metrics/results/statistical_tests.json` - macro and per-tag hypothesis-test results, including the top-50 dense subset.
- `scripts/performance_metrics/results/top50_roc_auc.tsv` and `top50_pr_auc.tsv` - top-50 dense-label metrics with 95% CIs.
- Ablation results are written to `ablation_summary.json` and `ablation_summary.tsv` in the chosen ablation output directory.

## Related Datasets
The MTG-Jamendo Dataset can be linked to related datasets tailored to specific applications.


### Music Classification Annotations
The [Music Classification Annotations](derived/music-classification-annotations/README.md) contains annotations for the [split-0 test set](data/splits/split-0/autotagging-test.tsv) according to the taxonomies of 15 existing music classification datasets including genres, moods, danceability, voice/instrumental, gender, and tonal/atonal.
These labels are suitable for training individual classifiers or learning everything in a multi-label setup (auto-tagging).
Most of the taxonomies were annotated by three different annotators.
We provide the subset of annotations with perfect inter-annotator agreement ranging from 411 to 8756 tracks depending on the taxonomy.


### Song Describer
[Song Describer Dataset](https://zenodo.org/records/10072001) contains ~1.1k captions for 706 permissively licensed music recordings. It is designed for use in evaluation of models that address music-and-language tasks such as music captioning, text-to-music generation and music-language retrieval. The dataset was built using the [Song Describer](https://song-describer.streamlit.app/) platform for crowdsourcing music captions (audio-text pairs) for audio tracks in MTG-Jamendo.


### MuChoMusic
[MuChoMusic](https://mulab-mir.github.io/muchomusic/) is a benchmark dataset for evaluating music understanding in multimodal audio-language models. It comprises 1187 multiple-choice questions, all validated by human annotators, associated with 644 music tracks sourced from two publicly available music datasets, including MTG-Jamendo.


### ManyMusic
[ManyMusic Stimuli](https://manymusic.net/stim/) is a music audio dataset designed for human experiments on musical emotions. This is part of the ManyMusic project, which aims to deep-phenotype affective experience evoked by music.


## Research challenges using the dataset

- [MediaEval 2019 Emotion and Theme Recognition in Music](https://multimediaeval.github.io/2019-Emotion-and-Theme-Recognition-in-Music-Task/)
- [MediaEval 2020 Emotion and Theme Recognition in Music](https://multimediaeval.github.io/2020-Emotion-and-Theme-Recognition-in-Music-Task/)
- [MediaEval 2021 Emotion and Theme Recognition in Music](https://multimediaeval.github.io/2021-Emotion-and-Theme-Recognition-in-Music-Task/)


## Citing the dataset

Please consider citing [the following publication](https://repositori.upf.edu/handle/10230/42015) when using the dataset:

> Bogdanov, D., Won M., Tovstogan P., Porter A., & Serra X. (2019). The MTG-Jamendo Dataset for Automatic Music Tagging. Machine Learning for Music Discovery Workshop, International Conference on Machine Learning (ICML 2019).

```
@conference {bogdanov2019mtg,
    author = "Bogdanov, Dmitry and Won, Minz and Tovstogan, Philip and Porter, Alastair and Serra, Xavier",
    title = "The MTG-Jamendo Dataset for Automatic Music Tagging",
    booktitle = "Machine Learning for Music Discovery Workshop, International Conference on Machine Learning (ICML 2019)",
    year = "2019",
    address = "Long Beach, CA, United States",
    url = "http://hdl.handle.net/10230/42015"
}
```

## License

* The code in this repository is licensed under [Apache 2.0](LICENSE) 
* The metadata is licensed under a [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
* The audio files are licensed under Creative Commons licenses, see individual licenses for details in `audio_licenses.txt`.

Copyright 2019-2023 Music Technology Group

Please note that the MTG-Jamendo Dataset is made available solely for non-commercial research and academic use. Any other use, including but not limited to commercial applications, requires prior written authorization from Jamendo S.A. For any commercial use requests, please contact Jamendo’s licensing team at hello@jamendo.com to obtain a license adapted to your project. Commercial use is defined as any use that is intended for or directed toward commercial advantage or monetary compensation, including but not limited to uses generating revenue through advertising, affiliate programs, or product integration.

## Acknowledgments

This work was funded by the predoctoral grant MDM-2015-0502-17-2 from the Spanish Ministry of Economy and Competitiveness linked to the Maria de Maeztu Units of Excellence Programme (MDM-2015-0502). 

This project has received funding from the European Union's Horizon 2020 research and innovation programme under the Marie Skłodowska-Curie grant agreement No. 765068.

This work has received funding from the European Union's Horizon 2020 research and innovation programme under grant agreement No 688382 "AudioCommons".

<img src="https://upload.wikimedia.org/wikipedia/commons/b/b7/Flag_of_Europe.svg" height="64" hspace="20">
