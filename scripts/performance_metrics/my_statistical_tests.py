#!/usr/bin/env python3
"""Statistical comparisons of macro ROC-AUC and PR-AUC between baseline and my_method.

Tests implemented:
1. Paired bootstrap test for the macro ROC-AUC difference (new - baseline):
   - 95% percentile CI of the paired difference
   - two-sided p-value from the centered bootstrap null distribution
   - bootstrap SE and normal-approximation p-value
2. Per-label paired DeLong test for ROC-AUC differences, with Holm-Bonferroni
   correction across labels.
3. Paired bootstrap test for the macro PR-AUC (average precision) difference
   and per-label PR-AUC differences, with Holm-Bonferroni correction.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from my_performance_metrics import (  # noqa: E402
    DEFAULT_BASELINE_DIR,
    DEFAULT_NEW_DIR,
    DEFAULT_SPLIT_PICKLE,
    DEFAULT_TAG_LIST,
    DEFAULT_TOP50_TAG_LIST,
    bootstrap_per_label_auc,
    bootstrap_per_label_pr_auc,
    load_dataset,
    load_top50_indices,
    macro_pr_auc,
    macro_roc_auc,
    make_bootstrap_weights,
    per_label_pr_auc,
    per_label_roc_auc,
)


def _midrank_1d(x):
    x = np.asarray(x)
    n = len(x)
    order = np.argsort(x, kind='mergesort')
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        # 0-based average rank of positions [i, j-1]
        ranks[i:j] = 0.5 * (i + j - 1)
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def _row_cov(v):
    """Covariance across rows (models) for array [k, n]."""
    if v.shape[1] <= 1:
        return np.zeros((v.shape[0], v.shape[0]), dtype=np.float64)
    cov = np.cov(v)
    return np.atleast_2d(cov).astype(np.float64)


def delong_paired_test(y_true, scores_a, scores_b):
    """Paired DeLong test for two correlated ROC-AUCs on one label.

    Returns dict with auc_a, auc_b, diff (b - a), z, p_value, var_diff.
    """
    y = np.asarray(y_true) > 0.5
    m = int(y.sum())
    n_neg = int(len(y) - m)
    if m == 0 or n_neg == 0:
        return {
            'auc_a': float('nan'), 'auc_b': float('nan'),
            'diff': float('nan'), 'z': float('nan'),
            'p_value': float('nan'), 'var_diff': float('nan'),
        }
    scores = np.vstack([np.asarray(scores_a, dtype=np.float64),
                        np.asarray(scores_b, dtype=np.float64)])
    pos = scores[:, y]
    neg = scores[:, ~y]
    tx = np.vstack([_midrank_1d(pos[r]) for r in range(2)])
    ty = np.vstack([_midrank_1d(neg[r]) for r in range(2)])
    tz = np.vstack([
        _midrank_1d(np.concatenate([pos[r], neg[r]])) for r in range(2)
    ])
    # _midrank_1d returns 0-based ranks, so subtract m*(m-1)/2.
    aucs = (tz[:, :m].sum(axis=1) - m * (m - 1) / 2.0) / (m * n_neg)
    v01 = (tz[:, :m] - tx) / n_neg
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = _row_cov(v01) / m + _row_cov(v10) / n_neg
    auc_a, auc_b = float(aucs[0]), float(aucs[1])
    diff = auc_b - auc_a
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-15:
        z = 0.0 if abs(diff) < 1e-15 else math.copysign(float('inf'), diff)
        p_value = 1.0 if abs(diff) < 1e-15 else 0.0
    else:
        z = diff / math.sqrt(var_diff)
        # two-sided normal p-value: 2 * (1 - Phi(|z|)) = erfc(|z| / sqrt(2))
        p_value = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        'auc_a': auc_a, 'auc_b': auc_b, 'diff': diff,
        'z': float(z), 'p_value': float(p_value),
        'var_diff': var_diff,
    }


def holm_bonferroni(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    valid_idx = np.flatnonzero(np.isfinite(p))
    if len(valid_idx) == 0:
        return out
    pv = p[valid_idx]
    order = np.argsort(pv)
    m = len(pv)
    multipliers = np.arange(m, 0, -1, dtype=np.float64)  # m, m-1, ..., 1
    adjusted = np.maximum.accumulate(pv[order] * multipliers)
    adjusted = np.clip(adjusted, 0.0, 1.0)
    out[valid_idx[order]] = adjusted
    return out


def paired_bootstrap_macro_test(boot_base_macro, boot_new_macro,
                                observed_diff, alpha=0.05):
    diff_boot = boot_new_macro - boot_base_macro
    valid = np.isfinite(diff_boot)
    if valid.sum() == 0:
        raise RuntimeError('No valid bootstrap replicates')
    diff_valid = diff_boot[valid]
    ci_low, ci_high = np.percentile(
        diff_valid, [100.0 * alpha / 2.0,
                     100.0 * (1.0 - alpha / 2.0)])
    boot_se = float(np.std(diff_valid, ddof=1))
    # Centered-null paired bootstrap two-sided p-value.
    centered = diff_valid - observed_diff
    p_boot = float((1 + np.sum(np.abs(centered) >= abs(observed_diff))) /
                   (len(diff_valid) + 1))
    p_boot = min(p_boot, 1.0)
    if boot_se > 0:
        z_boot = observed_diff / boot_se
        p_normal = math.erfc(abs(z_boot) / math.sqrt(2.0))
    else:
        z_boot = float('nan')
        p_normal = 1.0 if observed_diff == 0 else 0.0
    return {
        'diff_new_minus_baseline': float(observed_diff),
        'ci_95_low': float(ci_low),
        'ci_95_high': float(ci_high),
        'bootstrap_se': boot_se,
        'bootstrap_z': float(z_boot),
        'p_value_paired_bootstrap': p_boot,
        'p_value_normal_approx': float(p_normal),
        'n_valid_bootstrap': int(valid.sum()),
        'alpha': float(alpha),
        'significant_at_alpha': bool(
            (ci_low > 0.0 or ci_high < 0.0) and p_boot < alpha),
    }


def bootstrap_per_label_difference_tests(boot_base, boot_new, base_point,
                                         new_point, alpha=0.05):
    """Per-label paired bootstrap CI / p-value for (new - base) metric."""
    n_labels = len(base_point)
    diff_boot = boot_new - boot_base
    rows = []
    pvals = []
    for j in range(n_labels):
        obs = float(new_point[j] - base_point[j])
        d = diff_boot[:, j]
        valid = np.isfinite(d)
        if valid.sum() > 0:
            dv = d[valid]
            lo, hi = np.percentile(
                dv, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
            p = float((1 + np.sum(np.abs(dv - obs) >= abs(obs))) /
                      (len(dv) + 1))
            p = min(p, 1.0)
            lo, hi = float(lo), float(hi)
        else:
            lo = hi = p = float('nan')
        rows.append({
            'baseline_auc': float(base_point[j]),
            'new_auc': float(new_point[j]),
            'diff_new_minus_baseline': obs,
            'ci_95_low': lo,
            'ci_95_high': hi,
            'bootstrap_p_value': p,
            'n_valid_bootstrap': int(valid.sum()),
        })
        pvals.append(p)
    holm = holm_bonferroni(pvals)
    for row, hp in zip(rows, holm):
        row['holm_p_value'] = float(hp) if np.isfinite(hp) else None
        row['significant_holm_alpha'] = bool(
            np.isfinite(hp) and hp < alpha)
    return rows, pvals, holm


def build_arg_parser():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Paired statistical tests for macro ROC-AUC difference.')
    p.add_argument('--baseline-dir', type=str, default=DEFAULT_BASELINE_DIR)
    p.add_argument('--new-dir', type=str, default=DEFAULT_NEW_DIR)
    p.add_argument('--split-pickle', type=str, default=DEFAULT_SPLIT_PICKLE)
    p.add_argument('--tag-list', type=str, default=DEFAULT_TAG_LIST)
    p.add_argument('--top50-tag-list', type=str, default=DEFAULT_TOP50_TAG_LIST,
                   help='Official top-50 dense tag list (npy or txt)')
    p.add_argument('--n-bootstrap', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--output-dir', type=str,
                   default=os.path.join(HERE, 'results'))
    return p


def main():
    args = build_arg_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    data = load_dataset(args.baseline_dir, args.new_dir,
                        args.split_pickle, args.tag_list)
    targets = data['targets']
    tag_list = data['tag_list']
    top50_indices, top50_tags = load_top50_indices(tag_list, args.top50_tag_list)
    n_samples, n_labels = targets.shape
    base_scores = data['scores']['baseline']
    new_scores = data['scores']['new']

    base_auc = per_label_roc_auc(targets, base_scores)
    new_auc = per_label_roc_auc(targets, new_scores)
    base_pr = per_label_pr_auc(targets, base_scores)
    new_pr = per_label_pr_auc(targets, new_scores)
    base_macro = macro_roc_auc(base_auc)
    new_macro = macro_roc_auc(new_auc)
    base_pr_macro = macro_pr_auc(base_pr)
    new_pr_macro = macro_pr_auc(new_pr)
    observed_diff = new_macro - base_macro
    observed_pr_diff = new_pr_macro - base_pr_macro

    print('Loaded %d test samples, %d labels' % (n_samples, n_labels), flush=True)
    print('Top-50 dense tag subset: %d tags' % len(top50_indices), flush=True)
    print('Macro ROC-AUC: baseline=%.6f new=%.6f diff=%+.6f' % (
        base_macro, new_macro, observed_diff), flush=True)
    print('Macro PR-AUC:  baseline=%.6f new=%.6f diff=%+.6f' % (
        base_pr_macro, new_pr_macro, observed_pr_diff), flush=True)
    print('Running %d paired bootstrap replicates...' % args.n_bootstrap,
          flush=True)

    weights = make_bootstrap_weights(n_samples, args.n_bootstrap, args.seed)
    boot_base = bootstrap_per_label_auc(targets, base_scores, weights)
    boot_new = bootstrap_per_label_auc(targets, new_scores, weights)
    boot_base_pr = bootstrap_per_label_pr_auc(targets, base_scores, weights)
    boot_new_pr = bootstrap_per_label_pr_auc(targets, new_scores, weights)

    boot_base_macro = np.nanmean(boot_base, axis=1)
    boot_new_macro = np.nanmean(boot_new, axis=1)
    roc_test = paired_bootstrap_macro_test(
        boot_base_macro, boot_new_macro, observed_diff, args.alpha)
    macro_tests = {
        'baseline_macro_roc_auc': float(base_macro),
        'new_macro_roc_auc': float(new_macro),
        **roc_test,
    }

    boot_base_pr_macro = np.nanmean(boot_base_pr, axis=1)
    boot_new_pr_macro = np.nanmean(boot_new_pr, axis=1)
    pr_test = paired_bootstrap_macro_test(
        boot_base_pr_macro, boot_new_pr_macro, observed_pr_diff, args.alpha)
    pr_macro_tests = {
        'baseline_macro_pr_auc': float(base_pr_macro),
        'new_macro_pr_auc': float(new_pr_macro),
        **pr_test,
    }

    # Top-50 dense tag subset: macro paired bootstrap tests on the same
    # paired bootstrap replicates, restricted to the official top-50 tags.
    top50_base_auc = base_auc[top50_indices]
    top50_new_auc = new_auc[top50_indices]
    top50_base_pr = base_pr[top50_indices]
    top50_new_pr = new_pr[top50_indices]
    top50_base_macro = macro_roc_auc(top50_base_auc)
    top50_new_macro = macro_roc_auc(top50_new_auc)
    top50_base_pr_macro = macro_pr_auc(top50_base_pr)
    top50_new_pr_macro = macro_pr_auc(top50_new_pr)
    top50_observed_diff = top50_new_macro - top50_base_macro
    top50_observed_pr_diff = top50_new_pr_macro - top50_base_pr_macro

    top50_boot_base_macro = np.nanmean(boot_base[:, top50_indices], axis=1)
    top50_boot_new_macro = np.nanmean(boot_new[:, top50_indices], axis=1)
    top50_roc_test = paired_bootstrap_macro_test(
        top50_boot_base_macro, top50_boot_new_macro,
        top50_observed_diff, args.alpha)
    top50_macro_tests = {
        'n_tags': int(len(top50_indices)),
        'baseline_macro_roc_auc': float(top50_base_macro),
        'new_macro_roc_auc': float(top50_new_macro),
        **top50_roc_test,
    }

    top50_boot_base_pr_macro = np.nanmean(
        boot_base_pr[:, top50_indices], axis=1)
    top50_boot_new_pr_macro = np.nanmean(
        boot_new_pr[:, top50_indices], axis=1)
    top50_pr_test = paired_bootstrap_macro_test(
        top50_boot_base_pr_macro, top50_boot_new_pr_macro,
        top50_observed_pr_diff, args.alpha)
    top50_pr_macro_tests = {
        'n_tags': int(len(top50_indices)),
        'baseline_macro_pr_auc': float(top50_base_pr_macro),
        'new_macro_pr_auc': float(top50_new_pr_macro),
        **top50_pr_test,
    }

    # Per-label paired DeLong tests for ROC-AUC.
    per_label_auc = []
    pvals = []
    for j, tag in enumerate(tag_list):
        test = delong_paired_test(targets[:, j], base_scores[:, j], new_scores[:, j])
        # Use sklearn point AUCs for reporting; DeLong uses the same AUCs.
        if np.isfinite(test['auc_a']):
            test['auc_a'] = float(base_auc[j])
            test['auc_b'] = float(new_auc[j])
            test['diff'] = float(new_auc[j] - base_auc[j])
        per_label_auc.append({
            'tag': tag,
            'baseline_auc': float(test['auc_a']),
            'new_auc': float(test['auc_b']),
            'diff_new_minus_baseline': float(test['diff']),
            'delong_z': float(test['z']),
            'delong_p_value': float(test['p_value']),
        })
        pvals.append(test['p_value'])
    holm = holm_bonferroni(pvals)
    for row, hp in zip(per_label_auc, holm):
        row['holm_p_value'] = float(hp) if np.isfinite(hp) else None
        row['significant_holm_alpha'] = bool(
            np.isfinite(hp) and hp < args.alpha)

    valid_delong = [r for r in per_label_auc if np.isfinite(r['delong_p_value'])]
    n_nominal = sum(1 for r in valid_delong
                    if r['delong_p_value'] < args.alpha)
    n_holm = sum(1 for r in valid_delong
                 if r['holm_p_value'] is not None and
                 r['holm_p_value'] < args.alpha)
    per_label_summary = {
        'n_labels_tested': len(valid_delong),
        'n_new_better': int(np.sum(new_auc > base_auc)),
        'n_baseline_better': int(np.sum(new_auc < base_auc)),
        'n_significant_nominal_alpha': int(n_nominal),
        'n_significant_holm_alpha': int(n_holm),
        'min_delong_p_value': float(min(r['delong_p_value'] for r in valid_delong))
        if valid_delong else None,
        'min_holm_p_value': float(min(r['holm_p_value'] for r in valid_delong
                                      if r['holm_p_value'] is not None))
        if valid_delong else None,
    }

    # Per-label paired bootstrap tests for PR-AUC (with Holm correction).
    pr_rows, _, _ = bootstrap_per_label_difference_tests(
        boot_base_pr, boot_new_pr, base_pr, new_pr, args.alpha)
    per_label_pr = []
    for j, tag in enumerate(tag_list):
        row = {'tag': tag, **pr_rows[j]}
        per_label_pr.append(row)

    valid_pr = [r for r in per_label_pr
                if np.isfinite(r['bootstrap_p_value'])]
    pr_n_nominal = sum(1 for r in valid_pr
                       if r['bootstrap_p_value'] < args.alpha)
    pr_n_holm = sum(1 for r in valid_pr
                    if r['holm_p_value'] is not None and
                    r['holm_p_value'] < args.alpha)
    per_label_pr_summary = {
        'n_labels_tested': len(valid_pr),
        'n_new_better': int(np.sum(new_pr > base_pr)),
        'n_baseline_better': int(np.sum(new_pr < base_pr)),
        'n_significant_nominal_alpha': int(pr_n_nominal),
        'n_significant_holm_alpha': int(pr_n_holm),
        'min_bootstrap_p_value': float(min(
            r['bootstrap_p_value'] for r in valid_pr)) if valid_pr else None,
        'min_holm_p_value': float(min(
            r['holm_p_value'] for r in valid_pr
            if r['holm_p_value'] is not None)) if valid_pr else None,
    }

    # Top-50 per-label paired DeLong tests for ROC-AUC (Holm across 50 tags).
    top50_per_label_auc = []
    top50_pvals = []
    for j in top50_indices:
        tag = tag_list[j]
        test = delong_paired_test(
            targets[:, j], base_scores[:, j], new_scores[:, j])
        if np.isfinite(test['auc_a']):
            test['auc_a'] = float(base_auc[j])
            test['auc_b'] = float(new_auc[j])
            test['diff'] = float(new_auc[j] - base_auc[j])
        top50_per_label_auc.append({
            'tag': tag,
            'baseline_auc': float(test['auc_a']),
            'new_auc': float(test['auc_b']),
            'diff_new_minus_baseline': float(test['diff']),
            'delong_z': float(test['z']),
            'delong_p_value': float(test['p_value']),
        })
        top50_pvals.append(test['p_value'])
    top50_holm = holm_bonferroni(top50_pvals)
    for row, hp in zip(top50_per_label_auc, top50_holm):
        row['holm_p_value'] = float(hp) if np.isfinite(hp) else None
        row['significant_holm_alpha'] = bool(
            np.isfinite(hp) and hp < args.alpha)

    valid_top50_delong = [
        r for r in top50_per_label_auc
        if np.isfinite(r['delong_p_value'])]
    top50_n_nominal = sum(
        1 for r in valid_top50_delong if r['delong_p_value'] < args.alpha)
    top50_n_holm = sum(
        1 for r in valid_top50_delong
        if r['holm_p_value'] is not None and r['holm_p_value'] < args.alpha)
    top50_per_label_summary = {
        'n_labels_tested': len(valid_top50_delong),
        'n_new_better': int(np.sum(top50_new_auc > top50_base_auc)),
        'n_baseline_better': int(np.sum(top50_new_auc < top50_base_auc)),
        'n_significant_nominal_alpha': int(top50_n_nominal),
        'n_significant_holm_alpha': int(top50_n_holm),
        'min_delong_p_value': float(min(
            r['delong_p_value'] for r in valid_top50_delong))
        if valid_top50_delong else None,
        'min_holm_p_value': float(min(
            r['holm_p_value'] for r in valid_top50_delong
            if r['holm_p_value'] is not None))
        if valid_top50_delong else None,
    }

    # Top-50 per-label paired bootstrap tests for PR-AUC (Holm across 50 tags).
    top50_pr_rows, _, _ = bootstrap_per_label_difference_tests(
        boot_base_pr[:, top50_indices], boot_new_pr[:, top50_indices],
        top50_base_pr, top50_new_pr, args.alpha)
    top50_per_label_pr = []
    for k, j in enumerate(top50_indices):
        top50_per_label_pr.append({
            'tag': tag_list[j], **top50_pr_rows[k],
        })

    valid_top50_pr = [
        r for r in top50_per_label_pr
        if np.isfinite(r['bootstrap_p_value'])]
    top50_pr_n_nominal = sum(
        1 for r in valid_top50_pr
        if r['bootstrap_p_value'] < args.alpha)
    top50_pr_n_holm = sum(
        1 for r in valid_top50_pr
        if r['holm_p_value'] is not None and
           r['holm_p_value'] < args.alpha)
    top50_per_label_pr_summary = {
        'n_labels_tested': len(valid_top50_pr),
        'n_new_better': int(np.sum(top50_new_pr > top50_base_pr)),
        'n_baseline_better': int(np.sum(top50_new_pr < top50_base_pr)),
        'n_significant_nominal_alpha': int(top50_pr_n_nominal),
        'n_significant_holm_alpha': int(top50_pr_n_holm),
        'min_bootstrap_p_value': float(min(
            r['bootstrap_p_value'] for r in valid_top50_pr))
        if valid_top50_pr else None,
        'min_holm_p_value': float(min(
            r['holm_p_value'] for r in valid_top50_pr
            if r['holm_p_value'] is not None))
        if valid_top50_pr else None,
    }

    # Combined per-label JSON entries (ROC DeLong + PR bootstrap).
    per_label = []
    for roc_row, pr_row in zip(per_label_auc, per_label_pr):
        per_label.append({
            **roc_row,
            'baseline_pr_auc': pr_row['baseline_auc'],
            'new_pr_auc': pr_row['new_auc'],
            'diff_pr_auc_new_minus_baseline': pr_row['diff_new_minus_baseline'],
            'pr_auc_ci95_low': pr_row['ci_95_low'],
            'pr_auc_ci95_high': pr_row['ci_95_high'],
            'pr_auc_bootstrap_p_value': pr_row['bootstrap_p_value'],
            'pr_auc_holm_p_value': pr_row['holm_p_value'],
            'pr_auc_significant_holm_alpha': pr_row['significant_holm_alpha'],
        })

    top50_per_label = []
    for roc_row, pr_row in zip(top50_per_label_auc, top50_per_label_pr):
        top50_per_label.append({
            **roc_row,
            'baseline_pr_auc': pr_row['baseline_auc'],
            'new_pr_auc': pr_row['new_auc'],
            'diff_pr_auc_new_minus_baseline': pr_row['diff_new_minus_baseline'],
            'pr_auc_ci95_low': pr_row['ci_95_low'],
            'pr_auc_ci95_high': pr_row['ci_95_high'],
            'pr_auc_bootstrap_p_value': pr_row['bootstrap_p_value'],
            'pr_auc_holm_p_value': pr_row['holm_p_value'],
            'pr_auc_significant_holm_alpha': pr_row['significant_holm_alpha'],
        })

    result = {
        'config': {
            'baseline_dir': args.baseline_dir,
            'new_dir': args.new_dir,
            'split_pickle': args.split_pickle,
            'tag_list': args.tag_list,
            'top50_tag_list': args.top50_tag_list,
            'n_samples': int(n_samples),
            'n_labels': int(n_labels),
            'n_top50_tags': int(len(top50_indices)),
            'n_bootstrap': int(args.n_bootstrap),
            'seed': int(args.seed),
            'alpha': float(args.alpha),
        },
        'macro_roc_auc_paired_bootstrap_test': macro_tests,
        'per_label_delong_test_summary': per_label_summary,
        'macro_pr_auc_paired_bootstrap_test': pr_macro_tests,
        'per_label_pr_auc_test_summary': per_label_pr_summary,
        'top50_macro_roc_auc_paired_bootstrap_test': top50_macro_tests,
        'top50_per_label_delong_test_summary': top50_per_label_summary,
        'top50_macro_pr_auc_paired_bootstrap_test': top50_pr_macro_tests,
        'top50_per_label_pr_auc_test_summary': top50_per_label_pr_summary,
        'per_label': per_label,
        'top50_per_label': top50_per_label,
        'top50_tags': top50_tags,
    }

    json_path = os.path.join(args.output_dir, 'statistical_tests.json')
    with open(json_path, 'w') as f:
        json.dump(result, f, indent=2)

    summary_tsv = os.path.join(args.output_dir, 'statistical_tests_summary.tsv')
    with open(summary_tsv, 'w') as f:
        f.write('metric\tvalue\n')
        f.write('baseline_macro_roc_auc\t%.6f\n' % base_macro)
        f.write('new_macro_roc_auc\t%.6f\n' % new_macro)
        f.write('diff_new_minus_baseline\t%.6f\n' % observed_diff)
        f.write('ci95_low\t%.6f\n' % roc_test['ci_95_low'])
        f.write('ci95_high\t%.6f\n' % roc_test['ci_95_high'])
        f.write('bootstrap_se\t%.6f\n' % roc_test['bootstrap_se'])
        f.write('bootstrap_z\t%.6f\n' % roc_test['bootstrap_z'])
        f.write('p_value_paired_bootstrap\t%.6g\n' %
                roc_test['p_value_paired_bootstrap'])
        f.write('p_value_normal_approx\t%.6g\n' %
                roc_test['p_value_normal_approx'])
        f.write('n_bootstrap\t%d\n' % args.n_bootstrap)
        f.write('n_valid_bootstrap\t%d\n' % roc_test['n_valid_bootstrap'])
        f.write('significant_at_alpha_%.3g\t%s\n' % (
            args.alpha, roc_test['significant_at_alpha']))
        for k, v in per_label_summary.items():
            f.write('%s\t%s\n' % (k, v))

        f.write('baseline_macro_pr_auc\t%.6f\n' % base_pr_macro)
        f.write('new_macro_pr_auc\t%.6f\n' % new_pr_macro)
        f.write('pr_auc_diff_new_minus_baseline\t%.6f\n' % observed_pr_diff)
        f.write('pr_auc_ci95_low\t%.6f\n' % pr_test['ci_95_low'])
        f.write('pr_auc_ci95_high\t%.6f\n' % pr_test['ci_95_high'])
        f.write('pr_auc_bootstrap_se\t%.6f\n' % pr_test['bootstrap_se'])
        f.write('pr_auc_bootstrap_z\t%.6f\n' % pr_test['bootstrap_z'])
        f.write('pr_auc_p_value_paired_bootstrap\t%.6g\n' %
                pr_test['p_value_paired_bootstrap'])
        f.write('pr_auc_p_value_normal_approx\t%.6g\n' %
                pr_test['p_value_normal_approx'])
        f.write('pr_auc_n_valid_bootstrap\t%d\n' % pr_test['n_valid_bootstrap'])
        f.write('pr_auc_significant_at_alpha_%.3g\t%s\n' % (
            args.alpha, pr_test['significant_at_alpha']))
        for k, v in per_label_pr_summary.items():
            f.write('pr_auc_%s\t%s\n' % (k, v))

        f.write('top50_baseline_macro_roc_auc\t%.6f\n' % top50_base_macro)
        f.write('top50_new_macro_roc_auc\t%.6f\n' % top50_new_macro)
        f.write('top50_diff_new_minus_baseline\t%.6f\n' % top50_observed_diff)
        f.write('top50_ci95_low\t%.6f\n' % top50_roc_test['ci_95_low'])
        f.write('top50_ci95_high\t%.6f\n' % top50_roc_test['ci_95_high'])
        f.write('top50_bootstrap_se\t%.6f\n' % top50_roc_test['bootstrap_se'])
        f.write('top50_bootstrap_z\t%.6f\n' % top50_roc_test['bootstrap_z'])
        f.write('top50_p_value_paired_bootstrap\t%.6g\n' %
                top50_roc_test['p_value_paired_bootstrap'])
        f.write('top50_p_value_normal_approx\t%.6g\n' %
                top50_roc_test['p_value_normal_approx'])
        f.write('top50_n_valid_bootstrap\t%d\n' %
                top50_roc_test['n_valid_bootstrap'])
        f.write('top50_significant_at_alpha_%.3g\t%s\n' % (
            args.alpha, top50_roc_test['significant_at_alpha']))
        for k, v in top50_per_label_summary.items():
            f.write('top50_%s\t%s\n' % (k, v))
        f.write('top50_baseline_macro_pr_auc\t%.6f\n' %
                top50_base_pr_macro)
        f.write('top50_new_macro_pr_auc\t%.6f\n' % top50_new_pr_macro)
        f.write('top50_pr_auc_diff_new_minus_baseline\t%.6f\n' %
                top50_observed_pr_diff)
        f.write('top50_pr_auc_ci95_low\t%.6f\n' % top50_pr_test['ci_95_low'])
        f.write('top50_pr_auc_ci95_high\t%.6f\n' % top50_pr_test['ci_95_high'])
        f.write('top50_pr_auc_bootstrap_se\t%.6f\n' %
                top50_pr_test['bootstrap_se'])
        f.write('top50_pr_auc_bootstrap_z\t%.6f\n' %
                top50_pr_test['bootstrap_z'])
        f.write('top50_pr_auc_p_value_paired_bootstrap\t%.6g\n' %
                top50_pr_test['p_value_paired_bootstrap'])
        f.write('top50_pr_auc_p_value_normal_approx\t%.6g\n' %
                top50_pr_test['p_value_normal_approx'])
        f.write('top50_pr_auc_n_valid_bootstrap\t%d\n' %
                top50_pr_test['n_valid_bootstrap'])
        f.write('top50_pr_auc_significant_at_alpha_%.3g\t%s\n' % (
            args.alpha, top50_pr_test['significant_at_alpha']))
        for k, v in top50_per_label_pr_summary.items():
            f.write('top50_pr_auc_%s\t%s\n' % (k, v))

    label_tsv = os.path.join(args.output_dir, 'per_label_delong_tests.tsv')
    with open(label_tsv, 'w') as f:
        f.write('tag\tbaseline_auc\tnew_auc\tdiff_new_minus_baseline\t'
                'delong_z\tdelong_p_value\tholm_p_value\tsignificant_holm_0.05\n')
        for r in per_label_auc:
            hp = r['holm_p_value']
            f.write('%s\t%.6f\t%.6f\t%+.6f\t%.6f\t%.6g\t%s\t%s\n' % (
                r['tag'], r['baseline_auc'], r['new_auc'],
                r['diff_new_minus_baseline'], r['delong_z'],
                r['delong_p_value'],
                'nan' if hp is None else '%.6g' % hp,
                r['significant_holm_alpha']))

    pr_label_tsv = os.path.join(
        args.output_dir, 'per_label_pr_auc_bootstrap_tests.tsv')
    with open(pr_label_tsv, 'w') as f:
        f.write('tag\tbaseline_pr_auc\tnew_pr_auc\t'
                'diff_pr_auc_new_minus_baseline\tci95_low\tci95_high\t'
                'bootstrap_p_value\tholm_p_value\tsignificant_holm_0.05\n')
        for r in per_label_pr:
            hp = r['holm_p_value']
            f.write('%s\t%.6f\t%.6f\t%+.6f\t%.6f\t%.6f\t%.6g\t%s\t%s\n' % (
                r['tag'], r['baseline_auc'], r['new_auc'],
                r['diff_new_minus_baseline'], r['ci_95_low'],
                r['ci_95_high'], r['bootstrap_p_value'],
                'nan' if hp is None else '%.6g' % hp,
                r['significant_holm_alpha']))

    top50_label_tsv = os.path.join(
        args.output_dir, 'top50_per_label_delong_tests.tsv')
    with open(top50_label_tsv, 'w') as f:
        f.write('tag\tbaseline_auc\tnew_auc\tdiff_new_minus_baseline\t'
                'delong_z\tdelong_p_value\tholm_p_value\tsignificant_holm_0.05\n')
        for r in top50_per_label_auc:
            hp = r['holm_p_value']
            f.write('%s\t%.6f\t%.6f\t%+.6f\t%.6f\t%.6g\t%s\t%s\n' % (
                r['tag'], r['baseline_auc'], r['new_auc'],
                r['diff_new_minus_baseline'], r['delong_z'],
                r['delong_p_value'],
                'nan' if hp is None else '%.6g' % hp,
                r['significant_holm_alpha']))

    top50_pr_label_tsv = os.path.join(
        args.output_dir, 'top50_per_label_pr_auc_bootstrap_tests.tsv')
    with open(top50_pr_label_tsv, 'w') as f:
        f.write('tag\tbaseline_pr_auc\tnew_pr_auc\t'
                'diff_pr_auc_new_minus_baseline\tci95_low\tci95_high\t'
                'bootstrap_p_value\tholm_p_value\tsignificant_holm_0.05\n')
        for r in top50_per_label_pr:
            hp = r['holm_p_value']
            f.write('%s\t%.6f\t%.6f\t%+.6f\t%.6f\t%.6f\t%.6g\t%s\t%s\n' % (
                r['tag'], r['baseline_auc'], r['new_auc'],
                r['diff_new_minus_baseline'], r['ci_95_low'],
                r['ci_95_high'], r['bootstrap_p_value'],
                'nan' if hp is None else '%.6g' % hp,
                r['significant_holm_alpha']))

    print('\n=== Macro ROC-AUC paired bootstrap test ===')
    print('baseline: %.4f' % base_macro)
    print('new:      %.4f' % new_macro)
    print('diff:     %+.4f (95%% CI %+.4f to %+.4f)' % (
        observed_diff, roc_test['ci_95_low'], roc_test['ci_95_high']))
    print('paired bootstrap p-value: %.6g (normal approx %.6g)' % (
        roc_test['p_value_paired_bootstrap'],
        roc_test['p_value_normal_approx']))
    print('Statistically significant at alpha=%.3f: %s' % (
        args.alpha, 'YES' if roc_test['significant_at_alpha'] else 'NO'))

    print('\n=== Macro PR-AUC paired bootstrap test ===')
    print('baseline: %.4f' % base_pr_macro)
    print('new:      %.4f' % new_pr_macro)
    print('diff:     %+.4f (95%% CI %+.4f to %+.4f)' % (
        observed_pr_diff, pr_test['ci_95_low'], pr_test['ci_95_high']))
    print('paired bootstrap p-value: %.6g (normal approx %.6g)' % (
        pr_test['p_value_paired_bootstrap'],
        pr_test['p_value_normal_approx']))
    print('Statistically significant at alpha=%.3f: %s' % (
        args.alpha, 'YES' if pr_test['significant_at_alpha'] else 'NO'))

    print('\n=== Per-label paired DeLong ROC-AUC (Holm-corrected) ===')
    print('new better: %d labels; baseline better: %d labels' % (
        per_label_summary['n_new_better'],
        per_label_summary['n_baseline_better']))
    print('nominal p<%.3g: %d labels; Holm p<%.3g: %d labels' % (
        args.alpha, n_nominal, args.alpha, n_holm))
    print('\n=== Per-label paired bootstrap PR-AUC (Holm-corrected) ===')
    print('new better: %d labels; baseline better: %d labels' % (
        per_label_pr_summary['n_new_better'],
        per_label_pr_summary['n_baseline_better']))
    print('nominal p<%.3g: %d labels; Holm p<%.3g: %d labels' % (
        args.alpha, pr_n_nominal, args.alpha, pr_n_holm))
    print('\n=== Top-50 Macro ROC-AUC paired bootstrap test ===')
    print('n tags:   %d' % len(top50_indices))
    print('baseline: %.4f' % top50_base_macro)
    print('new:      %.4f' % top50_new_macro)
    print('diff:     %+.4f (95%% CI %+.4f to %+.4f)' % (
        top50_observed_diff, top50_roc_test['ci_95_low'],
        top50_roc_test['ci_95_high']))
    print('paired bootstrap p-value: %.6g (normal approx %.6g)' % (
        top50_roc_test['p_value_paired_bootstrap'],
        top50_roc_test['p_value_normal_approx']))
    print('Statistically significant at alpha=%.3f: %s' % (
        args.alpha, 'YES' if top50_roc_test['significant_at_alpha'] else 'NO'))

    print('\n=== Top-50 Macro PR-AUC paired bootstrap test ===')
    print('baseline: %.4f' % top50_base_pr_macro)
    print('new:      %.4f' % top50_new_pr_macro)
    print('diff:     %+.4f (95%% CI %+.4f to %+.4f)' % (
        top50_observed_pr_diff, top50_pr_test['ci_95_low'],
        top50_pr_test['ci_95_high']))
    print('paired bootstrap p-value: %.6g (normal approx %.6g)' % (
        top50_pr_test['p_value_paired_bootstrap'],
        top50_pr_test['p_value_normal_approx']))
    print('Statistically significant at alpha=%.3f: %s' % (
        args.alpha, 'YES' if top50_pr_test['significant_at_alpha'] else 'NO'))

    print('\n=== Top-50 per-tag paired DeLong ROC-AUC (Holm-corrected) ===')
    print('new better: %d tags; baseline better: %d tags' % (
        top50_per_label_summary['n_new_better'],
        top50_per_label_summary['n_baseline_better']))
    print('nominal p<%.3g: %d tags; Holm p<%.3g: %d tags' % (
        args.alpha, top50_n_nominal, args.alpha, top50_n_holm))
    print('\n=== Top-50 per-tag paired bootstrap PR-AUC (Holm-corrected) ===')
    print('new better: %d tags; baseline better: %d tags' % (
        top50_per_label_pr_summary['n_new_better'],
        top50_per_label_pr_summary['n_baseline_better']))
    print('nominal p<%.3g: %d tags; Holm p<%.3g: %d tags' % (
        args.alpha, top50_pr_n_nominal, args.alpha, top50_pr_n_holm))

    print('\nWrote:\n  %s\n  %s\n  %s\n  %s\n  %s\n  %s' % (
        json_path, summary_tsv, label_tsv, pr_label_tsv,
        top50_label_tsv, top50_pr_label_tsv), flush=True)


if __name__ == '__main__':
    main()
