#!/usr/bin/env python3
"""Supplementary metrics for the report: macro F1@0.5 (with 95% bootstrap CI)
and per-category (genre/instrument/mood theme) ROC-AUC / PR-AUC / F1 with CIs.

Uses the same aligned predictions, bootstrap weights (B=2000, seed=42) and
paired-bootstrap test conventions as my_performance_metrics.py and
my_statistical_tests.py.
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from my_performance_metrics import (  # noqa: E402
    DEFAULT_BASELINE_DIR,
    DEFAULT_NEW_DIR,
    DEFAULT_SPLIT_PICKLE,
    DEFAULT_TAG_LIST,
    bootstrap_per_label_auc,
    bootstrap_per_label_pr_auc,
    load_dataset,
    make_bootstrap_weights,
)
from my_statistical_tests import paired_bootstrap_macro_test  # noqa: E402

ALPHA = 0.05
N_BOOT = 2000
SEED = 42


def f1_per_label(targets, scores, threshold=0.5):
    y = (targets > 0.5).astype(np.float64)
    p = (scores >= threshold).astype(np.float64)
    tp = (y * p).sum(axis=0)
    fp = ((1.0 - y) * p).sum(axis=0)
    fn = (y * (1.0 - p)).sum(axis=0)
    denom = 2.0 * tp + fp + fn
    return np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def bootstrap_per_label_f1(targets, scores, weights, threshold=0.5):
    n, c = targets.shape
    b = weights.shape[0]
    y = (targets > 0.5).astype(np.float32)
    p = (scores >= threshold).astype(np.float32)
    tp_m = y * p
    fp_m = (1.0 - y) * p
    fn_m = y * (1.0 - p)
    w = weights.astype(np.float32)
    out = np.zeros((b, c), dtype=np.float64)
    for j in range(c):
        tp = w @ tp_m[:, j]
        fp = w @ fp_m[:, j]
        fn = w @ fn_m[:, j]
        denom = 2.0 * tp + fp + fn
        out[:, j] = np.divide(2.0 * tp, denom,
                              out=np.zeros_like(tp), where=denom > 0)
    return out


def summary_from_boot(boot_base, boot_new, base_point, new_point):
    diff_point = float(new_point - base_point)
    lo, hi = np.percentile(boot_base, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    nlo, nhi = np.percentile(boot_new, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    test = paired_bootstrap_macro_test(boot_base, boot_new, diff_point, ALPHA)
    return {
        'baseline': float(base_point),
        'baseline_ci95_low': float(lo),
        'baseline_ci95_high': float(hi),
        'new': float(new_point),
        'new_ci95_low': float(nlo),
        'new_ci95_high': float(nhi),
        'diff_new_minus_baseline': diff_point,
        'diff_ci95_low': test['ci_95_low'],
        'diff_ci95_high': test['ci_95_high'],
        'bootstrap_se': test['bootstrap_se'],
        'bootstrap_z': test['bootstrap_z'],
        'p_value_paired_bootstrap': test['p_value_paired_bootstrap'],
        'p_value_normal_approx': test['p_value_normal_approx'],
        'n_valid_bootstrap': test['n_valid_bootstrap'],
        'significant_at_alpha': test['significant_at_alpha'],
    }


def main():
    data = load_dataset(DEFAULT_BASELINE_DIR, DEFAULT_NEW_DIR,
                        DEFAULT_SPLIT_PICKLE, DEFAULT_TAG_LIST)
    targets = data['targets']
    tag_list = data['tag_list']
    base = data['scores']['baseline']
    new = data['scores']['new']
    n, c = targets.shape
    print('Loaded', n, 'samples,', c, 'labels', flush=True)

    weights = make_bootstrap_weights(n, N_BOOT, SEED)
    print('Running bootstrap for ROC-AUC / PR-AUC / F1 ...', flush=True)
    boot_roc_base = bootstrap_per_label_auc(targets, base, weights)
    boot_roc_new = bootstrap_per_label_auc(targets, new, weights)
    boot_pr_base = bootstrap_per_label_pr_auc(targets, base, weights)
    boot_pr_new = bootstrap_per_label_pr_auc(targets, new, weights)
    boot_f1_base = bootstrap_per_label_f1(targets, base, weights)
    boot_f1_new = bootstrap_per_label_f1(targets, new, weights)

    roc_base_pt = np.nanmean(np.array([np.nan] * c))  # placeholder
    # point estimates per label using sklearn-consistent definitions
    from sklearn.metrics import roc_auc_score, average_precision_score
    roc_pt_base = np.full(c, np.nan)
    roc_pt_new = np.full(c, np.nan)
    pr_pt_base = np.full(c, np.nan)
    pr_pt_new = np.full(c, np.nan)
    for j in range(c):
        y = targets[:, j]
        if 0 < y.sum() < n:
            roc_pt_base[j] = roc_auc_score(y, base[:, j])
            roc_pt_new[j] = roc_auc_score(y, new[:, j])
        if y.sum() > 0:
            pr_pt_base[j] = average_precision_score(y, base[:, j])
            pr_pt_new[j] = average_precision_score(y, new[:, j])
    f1_pt_base = f1_per_label(targets, base)
    f1_pt_new = f1_per_label(targets, new)

    macro = {
        'roc_auc': summary_from_boot(
            np.nanmean(boot_roc_base, axis=1), np.nanmean(boot_roc_new, axis=1),
            float(np.nanmean(roc_pt_base)), float(np.nanmean(roc_pt_new))),
        'pr_auc': summary_from_boot(
            np.nanmean(boot_pr_base, axis=1), np.nanmean(boot_pr_new, axis=1),
            float(np.nanmean(pr_pt_base)), float(np.nanmean(pr_pt_new))),
        'f1': summary_from_boot(
            boot_f1_base.mean(axis=1), boot_f1_new.mean(axis=1),
            float(f1_pt_base.mean()), float(f1_pt_new.mean())),
    }

    # per-category summaries
    cats = {}
    for j, tag in enumerate(tag_list):
        cats.setdefault(tag.split('---')[0], []).append(j)
    category = {}
    for cat, idx in cats.items():
        idx = np.array(idx, dtype=np.int64)
        category[cat] = {
            'n_labels': int(len(idx)),
            'roc_auc': summary_from_boot(
                np.nanmean(boot_roc_base[:, idx], axis=1),
                np.nanmean(boot_roc_new[:, idx], axis=1),
                float(np.nanmean(roc_pt_base[idx])),
                float(np.nanmean(roc_pt_new[idx]))),
            'pr_auc': summary_from_boot(
                np.nanmean(boot_pr_base[:, idx], axis=1),
                np.nanmean(boot_pr_new[:, idx], axis=1),
                float(np.nanmean(pr_pt_base[idx])),
                float(np.nanmean(pr_pt_new[idx]))),
            'f1': summary_from_boot(
                boot_f1_base[:, idx].mean(axis=1),
                boot_f1_new[:, idx].mean(axis=1),
                float(f1_pt_base[idx].mean()),
                float(f1_pt_new[idx].mean())),
        }

    # save per-label F1 tsv
    out_dir = os.path.join(HERE, 'results')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'per_label_f1.tsv'), 'w') as f:
        f.write('tag\tbaseline_f1\tbaseline_f1_ci95_low\tbaseline_f1_ci95_high\t'
                'new_f1\tnew_f1_ci95_low\tnew_f1_ci95_high\tdiff_f1_new_minus_baseline\n')
        for j, tag in enumerate(tag_list):
            lo_b, hi_b = np.percentile(boot_f1_base[:, j], [2.5, 97.5])
            lo_n, hi_n = np.percentile(boot_f1_new[:, j], [2.5, 97.5])
            f.write('%s\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%+.6f\n' % (
                tag, f1_pt_base[j], lo_b, hi_b, f1_pt_new[j], lo_n, hi_n,
                f1_pt_new[j] - f1_pt_base[j]))

    result = {
        'config': {
            'n_samples': int(n), 'n_labels': int(c), 'n_bootstrap': N_BOOT,
            'seed': SEED, 'alpha': ALPHA, 'threshold': 0.5,
        },
        'macro': macro,
        'category': category,
        'per_label_f1': [
            {
                'tag': tag,
                'baseline_f1': float(f1_pt_base[j]),
                'new_f1': float(f1_pt_new[j]),
                'diff': float(f1_pt_new[j] - f1_pt_base[j]),
            } for j, tag in enumerate(tag_list)
        ],
    }
    with open(os.path.join(out_dir, 'extra_metrics.json'), 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(macro, indent=2))
    for cat, v in category.items():
        print(cat, {k: (round(v[k]['baseline'], 4), round(v[k]['new'], 4),
                        round(v[k]['diff_new_minus_baseline'], 4))
                    for k in ('roc_auc', 'pr_auc', 'f1')})


if __name__ == '__main__':
    main()