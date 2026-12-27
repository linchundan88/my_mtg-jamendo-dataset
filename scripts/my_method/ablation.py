#!/usr/bin/env python3
"""Ablation experiment runner for scripts/my_method.

Each variant trains and tests the improved baseline with one component
disabled or replaced, then aggregates macro ROC-AUC / PR-AUC / F1 into
ablation_summary.json and ablation_summary.tsv.

Examples:
  # List ablation variants
  python3 scripts/my_method/ablation.py --list

  # Print commands without running
  python3 scripts/my_method/ablation.py --audio_path /path/to/npy --dry_run

  # Run all variants sequentially
  python3 scripts/my_method/ablation.py \
      --audio_path /path/to/npy \
      --model_save_path /path/to/ablation_runs \
      --epochs 100 --batch_size 32 --num_workers 8

  # Run selected variants (comma or space separated)
  python3 scripts/my_method/ablation.py \
      --audio_path /path/to/npy --variants full no_se no_gru loss_bce

  # Resume: skip variants that already have test metrics
  python3 scripts/my_method/ablation.py ... --resume
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, 'main.py')


# name -> (flags passed to main.py, description)
VARIANTS = {
    'full': ([], 'Full improved model (all components enabled)'),
    'no_residual': (['--no-use_residual'], 'Without residual skip connections'),
    'no_se': (['--no-use_se'], 'Without squeeze-and-excitation attention'),
    'no_gru': (['--no-use_gru'], 'Without BiGRU temporal modeling'),
    'no_attention_pooling': (['--pooling', 'mean_max'],
                             'Attention pooling replaced by mean+max pooling'),
    'freq_pooling_mean': (['--freq_pooling', 'mean'],
                          'Frequency pooling: mean only instead of mean+max'),
    'no_random_crop': (['--train_crop_mode', 'center'],
                       'Training uses center crop instead of random crop'),
    'no_specaug': (['--no-specaug'], 'Without SpecAugment'),
    'no_mixup': (['--mixup_alpha', '0'], 'Without Mixup'),
    'no_augmentation': (['--no-augment', '--no-specaug', '--mixup_alpha', '0',
                         '--train_crop_mode', 'center'],
                        'Without augmentation (center crop, no SpecAugMixup)'),
    'no_multicrop_tta': (['--eval_crops', '1'],
                         'Test uses 1 crop instead of 5-crop TTA'),
    'loss_bce': (['--loss', 'bce'], 'BCE loss instead of ASL'),
    'loss_focal': (['--loss', 'focal'], 'Focal loss instead of ASL'),
}

# Variants that only change test-time behavior can reuse the full model
# checkpoint instead of retraining (if the full model is available).
TEST_ONLY_VARIANTS = {'no_multicrop_tta': 'full'}


def parse_variant_names(values):
    names = []
    for v in values:
        for part in v.split(','):
            part = part.strip()
            if part:
                names.append(part)
    if not names or 'all' in names:
        return list(VARIANTS.keys())
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        raise SystemExit('Unknown variant(s): %s\nAvailable: %s' % (
            ', '.join(unknown), ', '.join(VARIANTS.keys())))
    return list(dict.fromkeys(names))  # de-duplicate while preserving order


def build_common_cmd(args, extra, mode, variant_dir, results_dir):
    cmd = [
        args.python, MAIN,
        '--mode', mode,
        '--subset', args.subset,
        '--split', str(args.split),
        '--audio_path', args.audio_path,
        '--model_save_path', variant_dir,
        '--results_dir', results_dir,
        '--epochs', str(args.epochs),
        '--batch_size', str(args.batch_size),
        '--num_workers', str(args.num_workers),
        '--val_crops', str(args.val_crops),
        '--eval_crops', str(args.eval_crops),
        '--seed', str(args.seed),
        '--device', args.device,
    ]
    if args.split_dir:
        cmd += ['--split_dir', args.split_dir]
    cmd += list(extra)
    return cmd


def load_or_init_summary(path):
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def write_summary(summary, out_dir):
    out_dir_abs = os.path.abspath(out_dir)
    os.makedirs(out_dir_abs, exist_ok=True)
    json_path = os.path.join(out_dir_abs, 'ablation_summary.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    tsv_path = os.path.join(out_dir_abs, 'ablation_summary.tsv')
    with open(tsv_path, 'w') as f:
        f.write('variant\troc_auc\tpr_auc\tf1\tstatus\telapsed_seconds\tflags\tdescription\n')
        for name in VARIANTS:
            if name not in summary or summary[name].get('status') == 'skipped_no_config':
                continue
            r = summary[name]
            f.write('%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' % (
                name,
                r.get('roc_auc', ''),
                r.get('pr_auc', ''),
                r.get('f1', ''),
                r.get('status', ''),
                r.get('elapsed_seconds', ''),
                ' '.join(VARIANTS[name][0]),
                VARIANTS[name][1],
            ))
    return json_path, tsv_path


def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Run ablation experiments for scripts/my_method.')
    p.add_argument('--variants', nargs='+', default=['all'],
                   help='"all" or a list of variant names (see --list)')
    p.add_argument('--list', action='store_true', help='List variants and exit')
    p.add_argument('--dry_run', action='store_true', help='Only print commands')
    p.add_argument('--resume', action='store_true',
                   help='Skip variants whose test metrics already exist')
    p.add_argument('--subset', type=str, default='all')
    p.add_argument('--split', type=int, default=0)
    p.add_argument('--split_dir', type=str, default=None)
    p.add_argument('--audio_path', type=str, default='/home')
    p.add_argument('--model_save_path', type=str, default='./ablation_runs',
                   help='Root directory; each variant gets its own subdirectory')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--val_crops', type=int, default=1)
    p.add_argument('--eval_crops', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--python', type=str, default=sys.executable)
    p.add_argument('--gpus', nargs='+', default=None,
                   help='GPU ids for parallel variant runs, e.g. --gpus 0 1')
    args, extra = p.parse_known_args()

    if args.list:
        for name, (flags, desc) in VARIANTS.items():
            print('%-24s %-40s %s' % (name, ' '.join(flags), desc))
        return

    variant_names = parse_variant_names(args.variants)
    out_root = os.path.abspath(args.model_save_path)
    os.makedirs(out_root, exist_ok=True)
    summary_path = os.path.join(out_root, 'ablation_summary.json')
    summary = load_or_init_summary(summary_path)
    summary_lock = threading.Lock()
    gpus = [str(g) for g in args.gpus] if args.gpus else [None]

    # Defer test-only variants until normal variants (especially 'full') finish
    # so they can reuse the trained full model checkpoint.
    normal_names = []
    deferred_test_only = []
    for name in variant_names:
        if name in TEST_ONLY_VARIANTS:
            ref_name = TEST_ONLY_VARIANTS[name]
            ref_model = os.path.join(out_root, ref_name, 'best_model.pth')
            if args.dry_run or ref_name in variant_names or os.path.exists(ref_model):
                deferred_test_only.append(name)
                continue
        normal_names.append(name)

    def run_variant(name, gpu_id=None, allow_reuse=True):
        flags, desc = VARIANTS[name]
        variant_dir = os.path.join(out_root, name)
        results_dir = os.path.join(variant_dir, 'results')
        log_dir = os.path.join(variant_dir, 'logs')
        metrics_fn = os.path.join(
            results_dir, 'metrics_%s_%d.json' % (args.subset, args.split))

        if args.resume and os.path.exists(metrics_fn):
            with open(metrics_fn) as f:
                metrics = json.load(f)
            entry = {
                'roc_auc': metrics.get('roc_auc'),
                'pr_auc': metrics.get('pr_auc'),
                'f1': metrics.get('f1'),
                'loss': metrics.get('loss'),
                'num_samples': metrics.get('num_samples'),
                'num_classes': metrics.get('num_classes'),
                'elapsed_seconds': metrics.get('elapsed_seconds'),
                'status': 'skipped_existing',
                'flags': flags,
                'description': desc,
            }
            with summary_lock:
                summary[name] = entry
            print('[resume] skipping %s (existing metrics)' % name, flush=True)
            return entry

        train_cmd = build_common_cmd(args, extra, 'TRAIN', variant_dir, results_dir) + flags
        test_cmd = build_common_cmd(args, extra, 'TEST', variant_dir, results_dir) + flags
        reused_from = None
        if allow_reuse and name in TEST_ONLY_VARIANTS:
            ref_name = TEST_ONLY_VARIANTS[name]
            ref_model = os.path.join(out_root, ref_name, 'best_model.pth')
            if os.path.exists(ref_model):
                os.makedirs(variant_dir, exist_ok=True)
                shutil.copy2(ref_model, os.path.join(variant_dir, 'best_model.pth'))
                reused_from = ref_name

        print('\n=== Variant: %s (GPU %s) ===\n%s\n%s' % (
            name, gpu_id, desc, ' '.join(train_cmd)), flush=True)
        if args.dry_run:
            print('TEST:', ' '.join(test_cmd), flush=True)
            entry = {'status': 'dry_run', 'flags': flags, 'description': desc}
            with summary_lock:
                summary[name] = entry
            write_summary(summary, out_root)
            return entry

        os.makedirs(log_dir, exist_ok=True)
        train_log = os.path.join(log_dir, 'train.log')
        test_log = os.path.join(log_dir, 'test.log')
        env = os.environ.copy()
        if gpu_id is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        t0 = time.time()
        status = 'ok'

        if reused_from is not None:
            with open(train_log, 'w') as logf:
                logf.write('Reused trained checkpoint from variant: %s\n' % reused_from)
                logf.write('Model: %s\n' % os.path.join(
                    out_root, reused_from, 'best_model.pth'))
        else:
            with open(train_log, 'w') as logf:
                logf.write('$ ' + ' '.join(train_cmd) + '\n')
                logf.flush()
                ret = subprocess.run(train_cmd, stdout=logf,
                                     stderr=subprocess.STDOUT, env=env)
            if ret.returncode != 0:
                status = 'train_failed'

        if status == 'ok':
            with open(test_log, 'w') as logf:
                logf.write('$ ' + ' '.join(test_cmd) + '\n')
                logf.flush()
                ret = subprocess.run(test_cmd, stdout=logf,
                                     stderr=subprocess.STDOUT, env=env)
            if ret.returncode != 0:
                status = 'test_failed'

        elapsed = time.time() - t0
        if status == 'ok' and os.path.exists(metrics_fn):
            with open(metrics_fn) as f:
                metrics = json.load(f)
            entry = {
                'roc_auc': metrics.get('roc_auc'),
                'pr_auc': metrics.get('pr_auc'),
                'f1': metrics.get('f1'),
                'loss': metrics.get('loss'),
                'num_samples': metrics.get('num_samples'),
                'num_classes': metrics.get('num_classes'),
                'elapsed_seconds': elapsed,
                'status': 'ok',
                'flags': flags,
                'description': desc,
                'train_log': train_log,
                'test_log': test_log,
            }
            if reused_from is not None:
                entry['reused_model_from'] = reused_from
            print('[%s] roc_auc=%.4f pr_auc=%.4f f1=%.4f (%.1fs)' % (
                name, metrics['roc_auc'], metrics['pr_auc'], metrics['f1'], elapsed),
                flush=True)
        else:
            entry = {
                'status': status,
                'elapsed_seconds': elapsed,
                'flags': flags,
                'description': desc,
                'train_log': train_log,
                'test_log': test_log,
            }
            print('[%s] FAILED: %s (see %s)' % (name, status, log_dir), flush=True)

        with summary_lock:
            summary[name] = entry
            write_summary(summary, out_root)
        return entry

    if args.dry_run or len(gpus) == 1:
        gpu = gpus[0]
        for name in normal_names:
            run_variant(name, gpu)
        for name in deferred_test_only:
            run_variant(name, gpu, allow_reuse=not args.dry_run)
    else:
        max_workers = min(len(gpus), max(len(normal_names), 1))
        print('Running %d variants on GPUs %s (parallel=%d)' % (
            len(normal_names), gpus, max_workers), flush=True)

        def gpu_worker(gpu, assigned_names):
            for name in assigned_names:
                try:
                    run_variant(name, gpu, allow_reuse=False)
                except Exception as e:
                    print('[%s] runner error: %s' % (name, e), flush=True)

        threads = []
        for i in range(max_workers):
            assigned = normal_names[i::max_workers]
            gpu = gpus[i % len(gpus)]
            t = threading.Thread(target=gpu_worker, args=(gpu, assigned))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        for name in deferred_test_only:
            run_variant(name, gpus[0], allow_reuse=True)

    json_path, tsv_path = write_summary(summary, out_root)
    print('\nSummary written to:\n  %s\n  %s' % (json_path, tsv_path), flush=True)


if __name__ == '__main__':
    main()
