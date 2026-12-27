"""Improved MTG-Jamendo baseline.

Key changes vs. scripts/baseline:
  - multi-crop training augmentation and multi-crop test-time averaging
  - residual SE-CNN with frequency/time asymmetric downsampling
  - BiGRU temporal modeling + attention/mean/max pooling
  - SpecAugment, gain/noise augmentation and Mixup
  - Asymmetric Loss / Focal Loss / weighted BCE
  - AdamW + warmup + cosine schedule, AMP, gradient clipping, early stopping
"""
import os
import sys
import random
import argparse

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))

from solver import Solver, SUBSET_CLASSES
from dataset import get_loader, CROP_FRAMES


def resolve_split_dir(config):
    if config.split_dir:
        return config.split_dir
    return os.path.join(REPO_ROOT, 'data', 'splits', 'split-%d' % config.split)


def split_pickle(split_dir, subset, tr_val):
    return os.path.join(split_dir, '%s_%s_dict.pickle' % (subset, tr_val))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loaders(config):
    split_dir = resolve_split_dir(config)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError('Split directory not found: %s' % split_dir)

    common = dict(
        audio_root=config.audio_path,
        normalize=config.normalize,
        num_workers=config.num_workers,
        seed=config.seed,
    )

    train_loader = valid_loader = test_loader = None
    if config.mode == 'TRAIN':
        if config.subset not in SUBSET_CLASSES:
            raise ValueError('Unknown subset: %s' % config.subset)
        train_loader = get_loader(
            split_pickle=split_pickle(split_dir, config.subset, 'train'),
            tr_val='train', num_crops=1,
            random_crop=(config.train_crop_mode == 'random'),
            augment=config.augment, specaug=config.specaug,
            specaug_freq_mask=config.specaug_freq_mask,
            specaug_time_mask=config.specaug_time_mask,
            specaug_num_freq_masks=config.specaug_num_freq_masks,
            specaug_num_time_masks=config.specaug_num_time_masks,
            augment_gain_db=config.augment_gain_db,
            augment_noise_std=config.augment_noise_std,
            batch_size=config.batch_size,
            limit=config.limit_train if config.limit_train > 0 else None,
            **common,
        )
        valid_loader = get_loader(
            split_pickle=split_pickle(split_dir, config.subset, 'validation'),
            tr_val='validation', num_crops=config.val_crops,
            random_crop=False, augment=False,
            batch_size=config.batch_size,
            limit=config.limit_val if config.limit_val > 0 else None,
            **common,
        )
    else:
        test_loader = get_loader(
            split_pickle=split_pickle(split_dir, config.subset, 'test'),
            tr_val='test', num_crops=config.eval_crops,
            random_crop=False, augment=False,
            batch_size=config.batch_size,
            limit=config.limit_test if config.limit_test > 0 else None,
            **common,
        )
    return train_loader, valid_loader, test_loader


def build_arg_parser():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Improved CNN+BiGRU+attention multi-label audio tagging baseline.'
    )
    p.add_argument('--mode', type=str, default='TRAIN', choices=['TRAIN', 'TEST'])
    p.add_argument('--subset', type=str, default='all',
                   choices=['all', 'genre', 'instrument', 'moodtheme', 'top50tags'])
    p.add_argument('--split', type=int, default=0)
    p.add_argument('--split_dir', type=str, default=None,
                   help='Directory containing {subset}_{train|validation|test}_dict.pickle')
    p.add_argument('--audio_path', type=str, default='/home',
                   help='Data root containing npy/ (full-length or cropped NPYs)')
    p.add_argument('--model_save_path', type=str, default='./models_my_method')
    p.add_argument('--results_dir', type=str, default=None,
                   help='Where TEST writes predictions/metrics (default: model_save_path/results)')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--log_step', type=int, default=50)

    # Model
    p.add_argument('--base_channels', type=int, default=64)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--gru_hidden', type=int, default=128)
    p.add_argument('--gru_layers', type=int, default=1)
    p.add_argument('--se_reduction', type=int, default=8)
    p.add_argument('--classifier_hidden', type=int, default=256)
    # Ablation switches (defaults enable all improvements)
    p.add_argument('--use_residual', action=argparse.BooleanOptionalAction, default=True,
                   help='Use residual skip connections in CNN blocks')
    p.add_argument('--use_se', action=argparse.BooleanOptionalAction, default=True,
                   help='Use squeeze-and-excitation channel attention')
    p.add_argument('--use_gru', action=argparse.BooleanOptionalAction, default=True,
                   help='Use BiGRU temporal modeling')
    p.add_argument('--pooling', type=str, default='mean_max_attention',
                   choices=['mean', 'max', 'mean_max', 'attention', 'mean_max_attention'],
                   help='Temporal pooling strategy')
    p.add_argument('--freq_pooling', type=str, default='mean_max',
                   choices=['mean', 'max', 'mean_max'],
                   help='Frequency pooling strategy')

    # Optimisation
    p.add_argument('--optimizer', type=str, default='adamw', choices=['adamw', 'adam'])
    p.add_argument('--lr', type=float, default=3e-4,
                   help='Default lower than baseline Adam 1e-4+transition; tune if needed')
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--min_lr', type=float, default=1e-6)
    p.add_argument('--warmup_epochs', type=int, default=3)
    p.add_argument('--scheduler', type=str, default='cosine',
                   choices=['cosine', 'none'])
    p.add_argument('--grad_clip', type=float, default=5.0)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--min_delta', type=float, default=1e-4)
    p.add_argument('--early_stopping', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--best_metric', type=str, default='roc_auc',
                   choices=['roc_auc', 'pr_auc', 'f1'])

    # Loss
    p.add_argument('--loss', type=str, default='asl',
                   choices=['bce', 'focal', 'asl'])
    p.add_argument('--focal_gamma', type=float, default=2.0)
    p.add_argument('--asl_gamma_neg', type=float, default=4.0)
    p.add_argument('--asl_gamma_pos', type=float, default=0.0)
    p.add_argument('--asl_clip', type=float, default=0.05)
    p.add_argument('--auto_pos_weight', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--max_pos_weight', type=float, default=50.0)

    # Input / augmentation
    p.add_argument('--val_crops', type=int, default=1,
                   help='Number of evenly spaced crops averaged during validation')
    p.add_argument('--eval_crops', type=int, default=5,
                   help='Number of evenly spaced crops averaged during test')
    p.add_argument('--train_crop_mode', type=str, default='random',
                   choices=['random', 'center'],
                   help='Training crop selection: random start or center crop')
    p.add_argument('--normalize', type=str, default='sample',
                   choices=['sample', 'fixed', 'none'])
    p.add_argument('--augment', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--specaug', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--specaug_freq_mask', type=int, default=16)
    p.add_argument('--specaug_time_mask', type=int, default=40)
    p.add_argument('--specaug_num_freq_masks', type=int, default=2)
    p.add_argument('--specaug_num_time_masks', type=int, default=2)
    p.add_argument('--augment_gain_db', type=float, default=3.0)
    p.add_argument('--augment_noise_std', type=float, default=0.05)
    p.add_argument('--mixup_alpha', type=float, default=0.4,
                   help='Set 0 to disable Mixup')
    p.add_argument('--mixup_prob', type=float, default=0.5)

    # Debug/limited runs
    p.add_argument('--limit_train', type=int, default=0)
    p.add_argument('--limit_val', type=int, default=0)
    p.add_argument('--limit_test', type=int, default=0)
    return p


def main():
    config = build_arg_parser().parse_args()
    seed_everything(config.seed)
    print(config, flush=True)
    os.makedirs(config.model_save_path, exist_ok=True)

    train_loader, valid_loader, test_loader = build_loaders(config)
    solver = Solver(config, train_loader, valid_loader, test_loader)
    if config.mode == 'TRAIN':
        solver.train()
    else:
        solver.test()


if __name__ == '__main__':
    main()
