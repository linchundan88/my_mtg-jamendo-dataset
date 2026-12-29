#!/usr/bin/env python3
"""Draw test-set ROC curves and ROC-AUC bar charts with 95% CIs.

Outputs (all labels and text in English):
  1. roc_curves.png
     Macro-average ROC curves on the test set for baseline and my_method.
  2. roc_auc_bar_chart.png
     Grouped bar chart of test-set ROC-AUC (with 95% bootstrap CIs) for:
     Overall, Genre, Instrument, Mood/Theme, and Top-50 (all test tracks).
  3. roc_auc_with_ci.tsv
     The numerical values plotted in the bar chart.

Predictions are aligned to the canonical test-split order via song_list.npy,
using the same utilities and paired bootstrap procedure as
my_performance_metrics.py.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from my_performance_metrics import (  # noqa: E402
    DEFAULT_BASELINE_DIR,
    DEFAULT_NEW_DIR,
    DEFAULT_SPLIT_PICKLE,
    DEFAULT_TAG_LIST,
    DEFAULT_TOP50_TAG_LIST,
    bootstrap_per_label_auc,
    load_dataset,
    load_top50_indices,
    macro_roc_auc,
    make_bootstrap_weights,
    per_label_roc_auc,
)


GROUPS = [
    ('Overall', None),
    ('Genre', 'genre'),
    ('Instrument', 'instrument'),
    ('Mood/Theme', 'mood/theme'),
    ('Top-50 (all test tracks)', 'top50'),
]


def group_indices(tag_list, top50_indices):
    """Return group name -> array of tag indices."""
    groups = {}
    for name, prefix in GROUPS:
        if prefix is None:
            idx = np.arange(len(tag_list), dtype=np.int64)
        elif prefix == 'top50':
            idx = np.asarray(top50_indices, dtype=np.int64)
        else:
            idx = np.array([
                i for i, tag in enumerate(tag_list)
                if str(tag).split('---')[0] == prefix
            ], dtype=np.int64)
        groups[name] = idx
    return groups


def compute_macro_roc_curve(targets, scores, n_points=1000):
    """Compute macro-average ROC curve over all valid tags."""
    fpr_grid = np.linspace(0.0, 1.0, int(n_points))
    tprs = []
    for j in range(targets.shape[1]):
        y = targets[:, j]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        fpr, tpr, _ = roc_curve(y, scores[:, j], drop_intermediate=False)
        tpr_interp = np.interp(fpr_grid, fpr, tpr)
        tpr_interp[0] = 0.0
        tprs.append(tpr_interp)
    mean_tpr = np.mean(np.vstack(tprs), axis=0) if tprs else np.zeros_like(fpr_grid)
    return fpr_grid, mean_tpr


def compute_group_stats(targets, scores, tags, groups, weights):
    """Compute point ROC-AUC and 95% bootstrap CI for each tag group."""
    per_label = per_label_roc_auc(targets, scores)
    boot = bootstrap_per_label_auc(targets, scores, weights)
    stats = {}
    for name, _ in GROUPS:
        idx = groups[name]
        point = float(np.nanmean(per_label[idx]))
        boot_values = np.nanmean(boot[:, idx], axis=1)
        valid = boot_values[np.isfinite(boot_values)]
        lo, hi = np.percentile(valid, [2.5, 97.5])
        stats[name] = {
            'n_tags': int(len(idx)),
            'auc': point,
            'ci95_low': float(lo),
            'ci95_high': float(hi),
        }
    return stats


def plot_roc_curves(targets, scores, methods, stats_by_method, out_path,
                    dpi=300, n_points=1000):
    colors = {'baseline': '#6C757D', 'my_method': '#1F77B4'}
    labels = {'baseline': 'Baseline', 'my_method': 'Proposed Method'}
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for method in ('baseline', 'my_method'):
        fpr, tpr = compute_macro_roc_curve(targets, scores[method], n_points=n_points)
        s = stats_by_method[method]['Overall']
        legend_label = (
            '%s (Macro ROC-AUC = %.4f, 95%% CI %.4f-%.4f)'
            % (labels[method], s['auc'], s['ci95_low'], s['ci95_high'])
        )
        ax.plot(fpr, tpr, color=colors[method], linewidth=2.2,
                label=legend_label)
    ax.plot([0, 1], [0, 1], linestyle='--', color='#B0B0B0',
            linewidth=1.2, label='Chance (AUC = 0.5)')
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(
        'Test-set ROC Curves: Baseline vs Proposed Method\n'
        '(Macro-average over all 183 tags)',
        fontsize=12.5, pad=10,
    )
    ax.grid(True, linestyle=':', alpha=0.4)
    ax.legend(loc='lower right', fontsize=8.5, framealpha=0.95)
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def plot_auc_bar_chart(stats_by_method, out_path, dpi=300):
    group_names = [g for g, _ in GROUPS]
    x = np.arange(len(group_names))
    width = 0.36
    colors = {'baseline': '#8C9AA8', 'my_method': '#1F77B4'}
    labels = {'baseline': 'Baseline', 'my_method': 'Proposed Method'}

    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    for offset, method in ((-width / 2.0, 'baseline'), (width / 2.0, 'my_method')):
        values = np.array([stats_by_method[method][g]['auc'] for g in group_names])
        lows = np.array([stats_by_method[method][g]['ci95_low'] for g in group_names])
        highs = np.array([stats_by_method[method][g]['ci95_high'] for g in group_names])
        yerr = np.vstack([values - lows, highs - values])
        bars = ax.bar(
            x + offset, values, width=width, label=labels[method],
            color=colors[method], edgecolor='black', linewidth=0.6,
            yerr=yerr, capsize=4,
            error_kw={'elinewidth': 1.2, 'ecolor': '#222222', 'capthick': 1.2},
        )
        for bar, value, high in zip(bars, values, highs):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(high + 0.012, 0.995),
                '%.4f' % value,
                ha='center', va='bottom', fontsize=8.0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(group_names, fontsize=10.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel('ROC-AUC (test set)', fontsize=11)
    ax.set_title(
        'Test-set ROC-AUC: Overall, Tag Categories, and Top-50 (all test tracks)\n'
        '(with 95% Bootstrap CI)',
        fontsize=12.5, pad=10,
    )
    ax.grid(True, axis='y', linestyle=':', alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=9.5, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def write_summary_tsv(stats_by_method, out_path):
    with open(out_path, 'w') as f:
        f.write('group\tn_tags\tbaseline_roc_auc\tbaseline_ci95_low\t'
                'baseline_ci95_high\tmy_method_roc_auc\tmy_method_ci95_low\t'
                'my_method_ci95_high\n')
        for group, _ in GROUPS:
            b = stats_by_method['baseline'][group]
            m = stats_by_method['my_method'][group]
            f.write('%s\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n' % (
                group, b['n_tags'], b['auc'], b['ci95_low'], b['ci95_high'],
                m['auc'], m['ci95_low'], m['ci95_high'],
            ))


def build_arg_parser():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Draw test-set ROC curves and ROC-AUC bar charts with 95% CIs.',
    )
    p.add_argument('--baseline-dir', type=str, default=DEFAULT_BASELINE_DIR)
    p.add_argument('--new-dir', type=str, default=DEFAULT_NEW_DIR)
    p.add_argument('--split-pickle', type=str, default=DEFAULT_SPLIT_PICKLE)
    p.add_argument('--tag-list', type=str, default=DEFAULT_TAG_LIST)
    p.add_argument('--top50-tag-list', type=str, default=DEFAULT_TOP50_TAG_LIST)
    p.add_argument('--output-dir', type=str,
                   default=os.path.join(HERE, 'results', 'charts'))
    p.add_argument('--n-bootstrap', type=int, default=1000,
                   help='Number of paired bootstrap replicates for 95% CIs')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--roc-points', type=int, default=1000,
                   help='Number of FPR grid points for macro-average ROC curves')
    p.add_argument('--dpi', type=int, default=300)
    return p


def main():
    args = build_arg_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    data = load_dataset(
        args.baseline_dir, args.new_dir,
        args.split_pickle, args.tag_list,
    )
    targets = data['targets']
    tag_list = data['tag_list']
    scores = data['scores']
    n_samples, n_labels = targets.shape
    print('Loaded %d test samples, %d tags' % (n_samples, n_labels), flush=True)

    top50_indices, _ = load_top50_indices(tag_list, args.top50_tag_list)
    groups = group_indices(tag_list, top50_indices)
    weights = make_bootstrap_weights(n_samples, args.n_bootstrap, args.seed)
    print('Running %d paired bootstrap replicates...' % args.n_bootstrap,
          flush=True)

    stats_by_method = {}
    for method, score_key in (('baseline', 'baseline'), ('my_method', 'new')):
        stats_by_method[method] = compute_group_stats(
            targets, scores[score_key], tag_list, groups, weights,
        )
        print('%s ROC-AUC: %.4f (overall)' % (
            method, stats_by_method[method]['Overall']['auc']), flush=True)

    roc_path = os.path.join(args.output_dir, 'roc_curves.png')
    bar_path = os.path.join(args.output_dir, 'roc_auc_bar_chart.png')
    tsv_path = os.path.join(args.output_dir, 'roc_auc_with_ci.tsv')

    plot_scores = {'baseline': scores['baseline'], 'my_method': scores['new']}
    plot_roc_curves(
        targets, plot_scores, ('baseline', 'my_method'),
        stats_by_method, roc_path,
        dpi=args.dpi, n_points=args.roc_points,
    )
    plot_auc_bar_chart(stats_by_method, bar_path, dpi=args.dpi)
    write_summary_tsv(stats_by_method, tsv_path)

    print('\nROC-AUC with 95% CI (test set):')
    print('%-12s %6s %12s %20s %12s %20s' % (
        'Group', 'Tags', 'Baseline', 'Baseline 95% CI',
        'my_method', 'my_method 95% CI'))
    for group, _ in GROUPS:
        b = stats_by_method['baseline'][group]
        m = stats_by_method['my_method'][group]
        print('%-12s %6d %12.4f [%7.4f, %7.4f] %12.4f [%7.4f, %7.4f]' % (
            group, b['n_tags'], b['auc'], b['ci95_low'], b['ci95_high'],
            m['auc'], m['ci95_low'], m['ci95_high']))
    print('\nWrote:\n  %s\n  %s\n  %s' % (roc_path, bar_path, tsv_path),
          flush=True)


if __name__ == '__main__':
    main()
