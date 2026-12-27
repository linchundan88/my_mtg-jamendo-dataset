#!/usr/bin/env python3
"""Compute macro and per-label ROC-AUC / PR-AUC with 95% bootstrap confidence
intervals for the original baseline and the improved method (my_method),
including the overall 183-tag macro results and the top-50 dense tag subset.

Predictions are aligned to the ground-truth split using song_list.npy, so the
two methods can have different row orderings (the original baseline test
loader shuffles while my_method preserves split order).
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
DATA_BASE = '/disk_data_new1/data1/data_new_1/MTG-Jamendo-dataset-full'

DEFAULT_BASELINE_DIR = os.path.join(DATA_BASE, 'results')
DEFAULT_NEW_DIR = os.path.join(DATA_BASE, 'results_my_method')
DEFAULT_SPLIT_PICKLE = os.path.join(
    REPO_ROOT, 'data', 'splits', 'split-0', 'all_test_dict.pickle')
DEFAULT_TAG_LIST = os.path.join(
    REPO_ROOT, 'scripts', 'baseline', 'tag_list.npy')
DEFAULT_TOP50_TAG_LIST = os.path.join(
    REPO_ROOT, 'scripts', 'baseline', 'tag_list_50.npy')


def load_ground_truth(split_pickle, tag_list_path):
    with open(split_pickle, 'rb') as f:
        dictionary = pickle.load(f)
    items = list(dictionary.values())
    paths = [str(item['path']) for item in items]
    tags_by_path = {
        str(item['path']): np.asarray(item['tags'], dtype=np.float32)
        for item in items
    }
    tag_list = np.load(tag_list_path, allow_pickle=True)
    tag_list = [str(t) for t in tag_list]
    if len(tags_by_path[paths[0]]) != len(tag_list):
        raise ValueError('Tag dimension mismatch: split=%d, tag_list=%d' % (
            len(tags_by_path[paths[0]]), len(tag_list)))
    return paths, tags_by_path, tag_list


def load_method_scores(results_dir, canonical_paths, tags_by_path):
    prd_fn = os.path.join(results_dir, 'prd.npy')
    songs_fn = os.path.join(results_dir, 'song_list.npy')
    if not os.path.exists(prd_fn):
        raise FileNotFoundError('Missing predictions: %s' % prd_fn)
    if not os.path.exists(songs_fn):
        raise FileNotFoundError('Missing song list: %s' % songs_fn)

    prd = np.load(prd_fn)
    songs = np.load(songs_fn, allow_pickle=True)
    songs = [str(s) for s in songs]
    if prd.shape[0] != len(songs):
        raise ValueError('prd rows (%d) != song_list length (%d) in %s' % (
            prd.shape[0], len(songs), results_dir))
    if len(set(songs)) != len(songs):
        raise ValueError('Duplicate songs in %s' % songs_fn)

    path_to_index = {p: i for i, p in enumerate(songs)}
    missing = [p for p in canonical_paths if p not in path_to_index]
    extra = [p for p in songs if p not in tags_by_path]
    if missing:
        raise ValueError('Missing %d test songs in %s; first: %s' % (
            len(missing), results_dir, missing[0]))
    if extra:
        raise ValueError('Unexpected %d songs in %s; first: %s' % (
            len(extra), results_dir, extra[0]))

    order = np.array([path_to_index[p] for p in canonical_paths], dtype=np.int64)
    aligned = prd[order]
    targets = np.stack([tags_by_path[p] for p in canonical_paths], axis=0)
    return aligned.astype(np.float64), targets.astype(np.float64)


def load_dataset(baseline_dir, new_dir, split_pickle, tag_list_path):
    paths, tags_by_path, tag_list = load_ground_truth(split_pickle, tag_list_path)
    base_scores, base_targets = load_method_scores(
        baseline_dir, paths, tags_by_path)
    new_scores, new_targets = load_method_scores(
        new_dir, paths, tags_by_path)
    if not np.array_equal(base_targets, new_targets):
        raise ValueError('Ground truth mismatch between methods')
    return {
        'paths': paths,
        'tag_list': tag_list,
        'targets': base_targets,
        'scores': {'baseline': base_scores, 'new': new_scores},
    }


def per_label_roc_auc(targets, scores):
    n, c = targets.shape
    aucs = np.full(c, np.nan, dtype=np.float64)
    for j in range(c):
        y = targets[:, j]
        if y.sum() > 0 and y.sum() < n:
            aucs[j] = roc_auc_score(y, scores[:, j])
    return aucs


def per_label_pr_auc(targets, scores):
    n, c = targets.shape
    aucs = np.full(c, np.nan, dtype=np.float64)
    for j in range(c):
        y = targets[:, j]
        if y.sum() > 0:
            aucs[j] = average_precision_score(y, scores[:, j])
    return aucs


def load_top50_indices(tag_list, top50_tag_list_path):
    """Map the official top-50 tag list to indices in the full tag list."""
    if top50_tag_list_path.endswith('.npy'):
        top_tags = np.load(top50_tag_list_path, allow_pickle=True)
        top_tags = [str(t) for t in top_tags]
    else:
        with open(top50_tag_list_path) as f:
            top_tags = [line.strip() for line in f if line.strip()]
    if len(top_tags) != 50:
        raise ValueError('Expected 50 top tags, got %d in %s' % (
            len(top_tags), top50_tag_list_path))
    index = {str(t): i for i, t in enumerate(tag_list)}
    missing = [t for t in top_tags if t not in index]
    if missing:
        raise ValueError('Unknown top-50 tags not in tag list: %s' % missing)
    return np.array([index[t] for t in top_tags], dtype=np.int64), top_tags


def macro_roc_auc(per_label):
    return float(np.nanmean(per_label))


def macro_pr_auc(per_label):
    return float(np.nanmean(per_label))


def make_bootstrap_weights(n_samples, n_bootstrap, seed=42):
    """Generate paired bootstrap sample-count matrices [B, n_samples]."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_bootstrap, n_samples), dtype=np.int32)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_samples, size=n_samples)
        weights[b] = np.bincount(idx, minlength=n_samples)
    return weights


def bootstrap_per_label_auc(targets, scores, weights, chunk_size=128):
    """Bootstrap per-label ROC-AUC using pre-sorted scores and weighted ranks.

    This handles tied scores correctly (mid-rank / 0.5 tie contribution) and is
    much faster than calling sklearn once per label per bootstrap replicate.
    Returns an array [n_bootstrap, n_labels].
    """
    n, c = targets.shape
    b_total = weights.shape[0]
    out = np.full((b_total, c), np.nan, dtype=np.float64)

    for j in range(c):
        y = targets[:, j] > 0.5
        n_pos = int(y.sum())
        if n_pos == 0 or n_pos == n:
            continue
        s = scores[:, j]
        order = np.argsort(s, kind='mergesort')
        y_sorted = y[order].astype(np.float64)
        s_sorted = s[order]
        # Start indices of equal-score groups (ascending).
        starts = np.r_[0, np.flatnonzero(s_sorted[1:] != s_sorted[:-1]) + 1]

        for start in range(0, b_total, chunk_size):
            end = min(start + chunk_size, b_total)
            w = weights[start:end][:, order].astype(np.float64)
            pos_w = w * y_sorted
            neg_w = w * (1.0 - y_sorted)
            pos_g = np.add.reduceat(pos_w, starts, axis=1)
            neg_g = np.add.reduceat(neg_w, starts, axis=1)
            cum_neg_before = np.cumsum(neg_g, axis=1) - neg_g
            num = np.einsum('ij,ij->i', pos_g, cum_neg_before + 0.5 * neg_g)
            denom = pos_g.sum(axis=1) * neg_g.sum(axis=1)
            out[start:end, j] = np.where(denom > 0.0, num / denom, np.nan)
    return out


def bootstrap_per_label_pr_auc(targets, scores, weights, chunk_size=128):
    """Bootstrap per-label PR-AUC (average precision) using weighted ranks.

    Scores are grouped by equal value (ties) and average precision is
    computed as sum_g (TP_g / P_total) * precision_g over score groups from
    high to low, matching sklearn.metrics.average_precision_score on the
    bootstrap-expanded dataset.
    Returns an array [n_bootstrap, n_labels].
    """
    n, c = targets.shape
    b_total = weights.shape[0]
    out = np.full((b_total, c), np.nan, dtype=np.float64)

    for j in range(c):
        y = targets[:, j] > 0.5
        n_pos = int(y.sum())
        if n_pos == 0:
            continue
        s = scores[:, j]
        # Descending scores so the first groups are highest-confidence.
        order = np.argsort(-s, kind='mergesort')
        y_sorted = y[order].astype(np.float64)
        s_sorted = s[order]
        starts = np.r_[0, np.flatnonzero(s_sorted[1:] != s_sorted[:-1]) + 1]

        for start in range(0, b_total, chunk_size):
            end = min(start + chunk_size, b_total)
            w = weights[start:end][:, order].astype(np.float64)
            pos_w = w * y_sorted
            neg_w = w * (1.0 - y_sorted)
            pos_g = np.add.reduceat(pos_w, starts, axis=1)
            neg_g = np.add.reduceat(neg_w, starts, axis=1)
            cum_pos = np.cumsum(pos_g, axis=1)
            cum_neg = np.cumsum(neg_g, axis=1)
            seen = cum_pos + cum_neg
            precision = np.divide(
                cum_pos, seen, out=np.zeros_like(cum_pos), where=seen > 0.0)
            ap_num = np.einsum('ij,ij->i', pos_g, precision)
            total_pos = cum_pos[:, -1]
            out[start:end, j] = np.where(
                total_pos > 0.0, ap_num / total_pos, np.nan)
    return out


def bootstrap_summary(per_label_boot, alpha=0.05):
    macro_boot = np.nanmean(per_label_boot, axis=1)
    valid = macro_boot[np.isfinite(macro_boot)]
    if len(valid) == 0:
        raise RuntimeError('No valid bootstrap replicates')
    lo, hi = np.percentile(valid, [100.0 * alpha / 2.0,
                                   100.0 * (1.0 - alpha / 2.0)])
    label_lo, label_hi = np.nanpercentile(
        per_label_boot, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)], axis=0)
    return {
        'macro_boot': macro_boot,
        'ci_low': float(lo),
        'ci_high': float(hi),
        'bootstrap_std': float(np.std(valid, ddof=1)),
        'per_label_ci_low': label_lo,
        'per_label_ci_high': label_hi,
        'n_valid': int(len(valid)),
    }


def maybe_verify_stored_aucs(results_dir, subset, split, computed,
                             metric='roc_auc'):
    fn = os.path.join(results_dir, '%s_%s_%d.npy' % (metric, subset, split))
    if not os.path.exists(fn):
        return None
    stored = np.load(fn)
    if stored.shape != computed.shape:
        return {'file': fn, 'mismatch': 'shape %s vs %s' % (
            stored.shape, computed.shape)}
    diff = float(np.nanmax(np.abs(stored - computed)))
    return {'file': fn, 'max_abs_diff': diff,
            'matches': bool(diff < 1e-4)}


def build_arg_parser():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Macro/per-label ROC-AUC and PR-AUC with 95% bootstrap CIs.')
    p.add_argument('--baseline-dir', type=str, default=DEFAULT_BASELINE_DIR,
                   help='Directory with baseline prd.npy and song_list.npy')
    p.add_argument('--new-dir', type=str, default=DEFAULT_NEW_DIR,
                   help='Directory with my_method prd.npy and song_list.npy')
    p.add_argument('--split-pickle', type=str, default=DEFAULT_SPLIT_PICKLE,
                   help='Test split pickle defining ground-truth labels')
    p.add_argument('--tag-list', type=str, default=DEFAULT_TAG_LIST)
    p.add_argument('--top50-tag-list', type=str, default=DEFAULT_TOP50_TAG_LIST,
                   help='Official top-50 dense tag list (npy or txt)')
    p.add_argument('--subset', type=str, default='all',
                   help='Subset name used only to locate stored roc_auc/pr_auc files')
    p.add_argument('--split', type=int, default=0)
    p.add_argument('--n-bootstrap', type=int, default=1000)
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
    print('Loaded %d test samples, %d labels' % (n_samples, n_labels), flush=True)
    print('Top-50 dense tag subset: %d tags' % len(top50_indices), flush=True)
    print('Baseline results: %s' % args.baseline_dir, flush=True)
    print('New method results: %s' % args.new_dir, flush=True)

    point_metrics = {
        'roc_auc': {'baseline': None, 'new': None},
        'pr_auc': {'baseline': None, 'new': None},
    }
    for method in ('baseline', 'new'):
        scores = data['scores'][method]
        results_dir = args.baseline_dir if method == 'baseline' else args.new_dir
        point_metrics['roc_auc'][method] = per_label_roc_auc(targets, scores)
        point_metrics['pr_auc'][method] = per_label_pr_auc(targets, scores)
        for metric in ('roc_auc', 'pr_auc'):
            check = maybe_verify_stored_aucs(
                results_dir, args.subset, args.split,
                point_metrics[metric][method], metric=metric)
            if check is not None:
                print('[%s] stored per-label %s check: %s' % (
                    method, metric, check), flush=True)

    print('Generating %d paired bootstrap replicates...' % args.n_bootstrap,
          flush=True)
    weights = make_bootstrap_weights(n_samples, args.n_bootstrap, args.seed)

    boot_metrics = {'roc_auc': {}, 'pr_auc': {}}
    summaries = {'roc_auc': {}, 'pr_auc': {}}
    for method in ('baseline', 'new'):
        scores = data['scores'][method]
        print('Bootstrap ROC-AUC and PR-AUC for %s ...' % method, flush=True)
        boot_metrics['roc_auc'][method] = bootstrap_per_label_auc(
            targets, scores, weights)
        summaries['roc_auc'][method] = bootstrap_summary(
            boot_metrics['roc_auc'][method], args.alpha)
        boot_metrics['pr_auc'][method] = bootstrap_per_label_pr_auc(
            targets, scores, weights)
        summaries['pr_auc'][method] = bootstrap_summary(
            boot_metrics['pr_auc'][method], args.alpha)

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
            'confidence_level': float(1.0 - args.alpha),
            'seed': int(args.seed),
        },
        'macro_roc_auc': {},
        'macro_pr_auc': {},
        'top50_roc_auc': {},
        'top50_pr_auc': {},
        'per_label': [],
    }
    for metric, macro_fn, key in (
        ('roc_auc', macro_roc_auc, 'macro_roc_auc'),
        ('pr_auc', macro_pr_auc, 'macro_pr_auc'),
    ):
        for method in ('baseline', 'new'):
            macro = macro_fn(point_metrics[metric][method])
            s = summaries[metric][method]
            result[key][method] = {
                metric: macro,
                'ci_95': [s['ci_low'], s['ci_high']],
                'bootstrap_std': s['bootstrap_std'],
                'n_valid_bootstrap': s['n_valid'],
            }
            print('%s macro %s: %.4f (95%% CI %.4f-%.4f)' % (
                method, metric.upper().replace('_', '-'),
                macro, s['ci_low'], s['ci_high']), flush=True)
        diff = (result[key]['new'][metric] - result[key]['baseline'][metric])
        result[key]['diff_new_minus_baseline'] = float(diff)
        print('Macro %s difference (new - baseline): %+.4f' % (
            metric.upper().replace('_', '-'), diff), flush=True)

    # Top-50 dense tag subset: same paired bootstrap replicates, macro average
    # over the official 50 most frequent tags only.
    for metric, key in (('roc_auc', 'top50_roc_auc'), ('pr_auc', 'top50_pr_auc')):
        top50_result = {'n_tags': int(len(top50_indices))}
        for method in ('baseline', 'new'):
            subset_boot = boot_metrics[metric][method][:, top50_indices]
            subset_point = point_metrics[metric][method][top50_indices]
            subset_summary = bootstrap_summary(subset_boot, args.alpha)
            top50_result[method] = {
                metric: float(np.nanmean(subset_point)),
                'ci_95': [subset_summary['ci_low'], subset_summary['ci_high']],
                'bootstrap_std': subset_summary['bootstrap_std'],
                'n_valid_bootstrap': subset_summary['n_valid'],
            }
            print('Top-50 %s %s: %.4f (95%% CI %.4f-%.4f)' % (
                method, metric.upper().replace('_', '-'),
                top50_result[method][metric],
                subset_summary['ci_low'], subset_summary['ci_high']), flush=True)
        top50_result['diff_new_minus_baseline'] = float(
            top50_result['new'][metric] - top50_result['baseline'][metric])
        top50_result['tags'] = top50_tags
        result[key] = top50_result
        print('Top-50 %s difference (new - baseline): %+.4f' % (
            metric.upper().replace('_', '-'),
            top50_result['diff_new_minus_baseline']), flush=True)

    per_label_rows = []
    for j, tag in enumerate(tag_list):
        row = {
            'tag': tag,
            'baseline_roc_auc': float(point_metrics['roc_auc']['baseline'][j]),
            'baseline_roc_ci95_low': float(summaries['roc_auc']['baseline']['per_label_ci_low'][j]),
            'baseline_roc_ci95_high': float(summaries['roc_auc']['baseline']['per_label_ci_high'][j]),
            'new_roc_auc': float(point_metrics['roc_auc']['new'][j]),
            'new_roc_ci95_low': float(summaries['roc_auc']['new']['per_label_ci_low'][j]),
            'new_roc_ci95_high': float(summaries['roc_auc']['new']['per_label_ci_high'][j]),
            'diff_roc_auc_new_minus_baseline': float(
                point_metrics['roc_auc']['new'][j] - point_metrics['roc_auc']['baseline'][j]),
            'baseline_pr_auc': float(point_metrics['pr_auc']['baseline'][j]),
            'baseline_pr_ci95_low': float(summaries['pr_auc']['baseline']['per_label_ci_low'][j]),
            'baseline_pr_ci95_high': float(summaries['pr_auc']['baseline']['per_label_ci_high'][j]),
            'new_pr_auc': float(point_metrics['pr_auc']['new'][j]),
            'new_pr_ci95_low': float(summaries['pr_auc']['new']['per_label_ci_low'][j]),
            'new_pr_ci95_high': float(summaries['pr_auc']['new']['per_label_ci_high'][j]),
            'diff_pr_auc_new_minus_baseline': float(
                point_metrics['pr_auc']['new'][j] - point_metrics['pr_auc']['baseline'][j]),
        }
        result['per_label'].append(row)
        per_label_rows.append(row)

    json_path = os.path.join(args.output_dir, 'performance_metrics.json')
    with open(json_path, 'w') as f:
        json.dump(result, f, indent=2)

    macro_tsv = os.path.join(args.output_dir, 'macro_roc_auc.tsv')
    with open(macro_tsv, 'w') as f:
        f.write('method\troc_auc\tci95_low\tci95_high\tbootstrap_std\tn_boot\n')
        for method in ('baseline', 'new'):
            m = result['macro_roc_auc'][method]
            f.write('%s\t%.6f\t%.6f\t%.6f\t%.6f\t%d\n' % (
                method, m['roc_auc'], m['ci_95'][0], m['ci_95'][1],
                m['bootstrap_std'], args.n_bootstrap))
        f.write('diff_new_minus_baseline\t%.6f\t\t\t\t%d\n' % (
            result['macro_roc_auc']['diff_new_minus_baseline'], args.n_bootstrap))

    macro_pr_tsv = os.path.join(args.output_dir, 'macro_pr_auc.tsv')
    with open(macro_pr_tsv, 'w') as f:
        f.write('method\tpr_auc\tci95_low\tci95_high\tbootstrap_std\tn_boot\n')
        for method in ('baseline', 'new'):
            m = result['macro_pr_auc'][method]
            f.write('%s\t%.6f\t%.6f\t%.6f\t%.6f\t%d\n' % (
                method, m['pr_auc'], m['ci_95'][0], m['ci_95'][1],
                m['bootstrap_std'], args.n_bootstrap))
        f.write('diff_new_minus_baseline\t%.6f\t\t\t\t%d\n' % (
            result['macro_pr_auc']['diff_new_minus_baseline'], args.n_bootstrap))

    top50_roc_tsv = os.path.join(args.output_dir, 'top50_roc_auc.tsv')
    with open(top50_roc_tsv, 'w') as f:
        f.write('method\ttop50_roc_auc\tci95_low\tci95_high\tbootstrap_std\tn_boot\n')
        for method in ('baseline', 'new'):
            m = result['top50_roc_auc'][method]
            f.write('%s\t%.6f\t%.6f\t%.6f\t%.6f\t%d\n' % (
                method, m['roc_auc'], m['ci_95'][0], m['ci_95'][1],
                m['bootstrap_std'], args.n_bootstrap))
        f.write('diff_new_minus_baseline\t%.6f\t\t\t\t%d\n' % (
            result['top50_roc_auc']['diff_new_minus_baseline'], args.n_bootstrap))

    top50_pr_tsv = os.path.join(args.output_dir, 'top50_pr_auc.tsv')
    with open(top50_pr_tsv, 'w') as f:
        f.write('method\ttop50_pr_auc\tci95_low\tci95_high\tbootstrap_std\tn_boot\n')
        for method in ('baseline', 'new'):
            m = result['top50_pr_auc'][method]
            f.write('%s\t%.6f\t%.6f\t%.6f\t%.6f\t%d\n' % (
                method, m['pr_auc'], m['ci_95'][0], m['ci_95'][1],
                m['bootstrap_std'], args.n_bootstrap))
        f.write('diff_new_minus_baseline\t%.6f\t\t\t\t%d\n' % (
            result['top50_pr_auc']['diff_new_minus_baseline'], args.n_bootstrap))

    per_label_roc_tsv = os.path.join(args.output_dir, 'per_label_roc_auc.tsv')
    cols = ['tag', 'baseline_roc_auc', 'baseline_roc_ci95_low',
            'baseline_roc_ci95_high', 'new_roc_auc', 'new_roc_ci95_low',
            'new_roc_ci95_high', 'diff_roc_auc_new_minus_baseline']
    with open(per_label_roc_tsv, 'w') as f:
        f.write('\t'.join(cols) + '\n')
        for row in per_label_rows:
            f.write('%s\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%+.6f\n' % (
                row['tag'], row['baseline_roc_auc'],
                row['baseline_roc_ci95_low'], row['baseline_roc_ci95_high'],
                row['new_roc_auc'], row['new_roc_ci95_low'],
                row['new_roc_ci95_high'],
                row['diff_roc_auc_new_minus_baseline']))

    per_label_pr_tsv = os.path.join(args.output_dir, 'per_label_pr_auc.tsv')
    cols = ['tag', 'baseline_pr_auc', 'baseline_pr_ci95_low',
            'baseline_pr_ci95_high', 'new_pr_auc', 'new_pr_ci95_low',
            'new_pr_ci95_high', 'diff_pr_auc_new_minus_baseline']
    with open(per_label_pr_tsv, 'w') as f:
        f.write('\t'.join(cols) + '\n')
        for row in per_label_rows:
            f.write('%s\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%+.6f\n' % (
                row['tag'], row['baseline_pr_auc'],
                row['baseline_pr_ci95_low'], row['baseline_pr_ci95_high'],
                row['new_pr_auc'], row['new_pr_ci95_low'],
                row['new_pr_ci95_high'],
                row['diff_pr_auc_new_minus_baseline']))

    print('Wrote:\n  %s\n  %s\n  %s\n  %s\n  %s\n  %s\n  %s' % (
        json_path, macro_tsv, macro_pr_tsv, top50_roc_tsv, top50_pr_tsv,
        per_label_roc_tsv, per_label_pr_tsv), flush=True)


if __name__ == '__main__':
    main()
