"""Training / validation / test solver for the improved baseline."""
import os
import json
import math
import random
import time
import datetime

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_fscore_support)

from model import ResidualSECNN
from losses import build_loss, compute_pos_weight


SUBSET_CLASSES = {
    'all': 183,
    'genre': 87,
    'instrument': 40,
    'moodtheme': 56,
    'top50tags': 50,
}


def safe_metrics(targets, probs, threshold=0.5):
    """Compute macro ROC-AUC / PR-AUC / F1 robustly for small subsets."""
    targets = np.asarray(targets)
    probs = np.asarray(probs)
    n, c = targets.shape
    roc_per = np.full(c, np.nan, dtype=np.float64)
    pr_per = np.full(c, np.nan, dtype=np.float64)
    for j in range(c):
        y = targets[:, j]
        if y.sum() > 0 and y.sum() < n:
            try:
                roc_per[j] = roc_auc_score(y, probs[:, j])
                pr_per[j] = average_precision_score(y, probs[:, j])
            except Exception:
                pass
    macro_roc = float(np.nanmean(roc_per)) if np.isfinite(roc_per).any() else 0.0
    macro_pr = float(np.nanmean(pr_per)) if np.isfinite(pr_per).any() else 0.0

    preds = (probs >= threshold).astype(np.float32)
    try:
        _, _, f1, _ = precision_recall_fscore_support(
            targets, preds, average='macro', zero_division=0
        )
        macro_f1 = float(f1)
    except Exception:
        macro_f1 = 0.0

    return {
        'roc_auc': macro_roc,
        'pr_auc': macro_pr,
        'f1': macro_f1,
        'roc_auc_per_class': roc_per,
        'pr_auc_per_class': pr_per,
    }


class Solver:
    def __init__(self, config, train_loader=None, valid_loader=None,
                 test_loader=None):
        self.config = config
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader

        if getattr(config, 'device', 'auto') == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            device = config.device
        self.device = torch.device(device)
        self.use_amp = bool(getattr(config, 'amp', True)) and self.device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

        self.subset = config.subset
        self.split = config.split
        self.num_class = SUBSET_CLASSES[self.subset]
        self.tag_list = self._get_tag_list()
        self.model_save_path = config.model_save_path
        os.makedirs(self.model_save_path, exist_ok=True)

        self.model = ResidualSECNN(
            num_class=self.num_class,
            base_channels=getattr(config, 'base_channels', 64),
            dropout=getattr(config, 'dropout', 0.3),
            gru_hidden=getattr(config, 'gru_hidden', 128),
            gru_layers=getattr(config, 'gru_layers', 1),
            se_reduction=getattr(config, 'se_reduction', 8),
            classifier_hidden=getattr(config, 'classifier_hidden', 256),
            use_residual=getattr(config, 'use_residual', True),
            use_se=getattr(config, 'use_se', True),
            use_gru=getattr(config, 'use_gru', True),
            pooling=getattr(config, 'pooling', 'mean_max_attention'),
            freq_pooling=getattr(config, 'freq_pooling', 'mean_max'),
        ).to(self.device)

        pos_weight = None
        if getattr(config, 'auto_pos_weight', False) and train_loader is not None:
            tags = [item['tags'] for item in train_loader.dataset.items]
            tags_tensor = torch.as_tensor(np.asarray(tags, dtype=np.float32))
            pos_weight = compute_pos_weight(
                tags_tensor,
                max_weight=getattr(config, 'max_pos_weight', 50.0),
            )

        self.criterion = build_loss(
            name=getattr(config, 'loss', 'asl'),
            pos_weight=pos_weight,
            focal_gamma=getattr(config, 'focal_gamma', 2.0),
            asl_gamma_neg=getattr(config, 'asl_gamma_neg', 4.0),
            asl_gamma_pos=getattr(config, 'asl_gamma_pos', 0.0),
            asl_clip=getattr(config, 'asl_clip', 0.05),
        )

        lr = float(getattr(config, 'lr', 3e-4))
        weight_decay = float(getattr(config, 'weight_decay', 1e-4))
        if getattr(config, 'optimizer', 'adamw') == 'adam':
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr,
                                              weight_decay=weight_decay)
        else:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr,
                                               weight_decay=weight_decay)

        self.base_lr = lr
        self.min_lr = float(getattr(config, 'min_lr', 1e-6))
        self.warmup_epochs = int(getattr(config, 'warmup_epochs', 3))
        self.scheduler_name = getattr(config, 'scheduler', 'cosine')
        self.epochs = int(getattr(config, 'epochs', 100))
        self.grad_clip = float(getattr(config, 'grad_clip', 5.0))
        self.mixup_alpha = float(getattr(config, 'mixup_alpha', 0.4))
        self.mixup_prob = float(getattr(config, 'mixup_prob', 0.5))
        self.best_metric_name = getattr(config, 'best_metric', 'roc_auc')
        self.best_model_path = os.path.join(self.model_save_path, 'best_model.pth')

    def _get_tag_list(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fn = 'tag_list_50.npy' if self.subset == 'top50tags' else 'tag_list.npy'
        tag_list = np.load(os.path.join(root, 'baseline', fn), allow_pickle=True)
        if self.subset == 'genre':
            tag_list = tag_list[:87]
        elif self.subset == 'instrument':
            tag_list = tag_list[87:127]
        elif self.subset == 'moodtheme':
            tag_list = tag_list[127:]
        return list(tag_list)

    # ------------------------------------------------------------------
    # Learning rate schedule (warmup + cosine / step-free constant)
    # ------------------------------------------------------------------
    def _set_lr(self, epoch):
        if self.scheduler_name == 'none':
            lr = self.base_lr
        elif self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            lr = self.base_lr * float(epoch + 1) / float(self.warmup_epochs)
        elif self.scheduler_name == 'cosine':
            progress_epochs = max(self.epochs - self.warmup_epochs, 1)
            t = min(max(epoch - self.warmup_epochs, 0) / progress_epochs, 1.0)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * t))
        else:
            lr = self.base_lr
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
        return lr

    def _to_device(self, x):
        return x.to(self.device, non_blocking=True)

    def _load_state_dict(self, path):
        state = torch.load(path, map_location=self.device)
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        self.model.load_state_dict(state)

    def _save_model(self, path):
        torch.save(self.model.state_dict(), path)

    def _forward_probs(self, x):
        """Return tag probabilities, averaging over crops for 4-D inputs.

        x is either [B, n_mels, T] (single crop) or [B, N, n_mels, T]
        (multi-crop TTA). For multi-crop inputs, sigmoid probabilities are
        averaged across crops.
        """
        if x.dim() == 4:
            b, n_crops, n_mels, t = x.shape
            logits = self.model(x.reshape(b * n_crops, n_mels, t))
            logits = logits.view(b, n_crops, -1)
            return torch.sigmoid(logits).mean(dim=1)
        return torch.sigmoid(self.model(x))

    def _train_one_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        start_t = time.time()
        for it, (x, y, _) in enumerate(self.train_loader, start=1):
            if x.dim() == 4:
                x = x.squeeze(1)  # training uses a single random crop
            x = self._to_device(x)
            y = self._to_device(y)
            bsz = x.size(0)

            if self.mixup_alpha > 0 and random.random() < self.mixup_prob:
                lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
                perm = torch.randperm(bsz, device=self.device)
                x = lam * x + (1.0 - lam) * x[perm]
                y = lam * y + (1.0 - lam) * y[perm]

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            if self.use_amp:
                self.scaler.scale(loss).backward()
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            total_loss += float(loss.item()) * bsz
            total_samples += bsz

            log_step = int(getattr(self.config, 'log_step', 50))
            if log_step > 0 and it % log_step == 0:
                print('[%s] Epoch [%d/%d] Iter [%d/%d] train loss: %.4f Elapsed: %s' % (
                    datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    epoch + 1, self.epochs, it, len(self.train_loader),
                    loss.item(), datetime.timedelta(seconds=time.time() - start_t),
                ), flush=True)

        return total_loss / max(total_samples, 1)

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        probs_all, targets_all, songs_all = [], [], []
        for x, y, songs in loader:
            x = self._to_device(x)
            y = self._to_device(y)
            bsz = x.size(0)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                probs = self._forward_probs(x)
            # Monitoring loss only (BCE on probabilities).
            loss = F.binary_cross_entropy(
                probs.float().clamp(1e-7, 1.0 - 1e-7), y.float()
            )
            total_loss += float(loss.item()) * bsz
            total_samples += bsz
            probs_all.append(probs.float().cpu().numpy())
            targets_all.append(y.float().cpu().numpy())
            songs_all.extend(list(songs))
        probs_all = np.concatenate(probs_all, axis=0)
        targets_all = np.concatenate(targets_all, axis=0)
        metrics = safe_metrics(targets_all, probs_all)
        metrics['loss'] = total_loss / max(total_samples, 1)
        metrics['probs'] = probs_all
        metrics['targets'] = targets_all
        metrics['songs'] = songs_all
        return metrics

    def train(self):
        start_t = time.time()
        best_score = -float('inf')
        best_epoch = 0
        bad_epochs = 0
        patience = int(getattr(self.config, 'patience', 20))
        min_delta = float(getattr(self.config, 'min_delta', 1e-4))
        early_stopping = bool(getattr(self.config, 'early_stopping', True))

        for epoch in range(self.epochs):
            lr = self._set_lr(epoch)
            train_loss = self._train_one_epoch(epoch)
            val = self.evaluate(self.valid_loader)
            score = val[self.best_metric_name]
            elapsed = datetime.timedelta(seconds=time.time() - start_t)
            print('[%s] Epoch [%d/%d] lr: %.2e train_loss: %.4f '
                  'valid_loss: %.4f val_roc_auc: %.4f val_pr_auc: %.4f '
                  'val_f1: %.4f Elapsed: %s' % (
                      datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                      epoch + 1, self.epochs, lr, train_loss, val['loss'],
                      val['roc_auc'], val['pr_auc'], val['f1'], elapsed,
                  ), flush=True)

            if score > best_score + min_delta:
                best_score = score
                best_epoch = epoch + 1
                bad_epochs = 0
                self._save_model(self.best_model_path)
                meta = {
                    'epoch': epoch + 1,
                    'val_roc_auc': float(val['roc_auc']),
                    'val_pr_auc': float(val['pr_auc']),
                    'val_f1': float(val['f1']),
                    'val_loss': float(val['loss']),
                    'subset': self.subset,
                    'split': self.split,
                }
                with open(os.path.join(self.model_save_path, 'best_metrics.json'), 'w') as f:
                    json.dump(meta, f, indent=2)
                print('best model: %s=%.6f (epoch %d)' % (
                    self.best_metric_name, best_score, epoch + 1), flush=True)
            else:
                bad_epochs += 1
                if early_stopping and bad_epochs >= patience:
                    print('Early stopping at epoch %d (best epoch %d, best %s=%.6f)' % (
                        epoch + 1, best_epoch, self.best_metric_name, best_score), flush=True)
                    break

        self._save_model(os.path.join(self.model_save_path, 'last_model.pth'))
        print('[%s] Train finished. Best epoch: %d, best %s: %.6f, Elapsed: %s' % (
            datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            best_epoch, self.best_metric_name, best_score,
            datetime.timedelta(seconds=time.time() - start_t)), flush=True)

    def test(self):
        start_t = time.time()
        if not os.path.exists(self.best_model_path):
            raise FileNotFoundError('Model not found: %s' % self.best_model_path)
        self._load_state_dict(self.best_model_path)
        result = self.evaluate(self.test_loader)
        print('[%s] Test roc_auc: %.4f pr_auc: %.4f f1: %.4f loss: %.4f' % (
            datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            result['roc_auc'], result['pr_auc'], result['f1'], result['loss'],
        ), flush=True)

        results_dir = getattr(self.config, 'results_dir', None)
        if not results_dir:
            results_dir = os.path.join(self.model_save_path, 'results')
        os.makedirs(results_dir, exist_ok=True)

        np.save(os.path.join(results_dir, 'roc_auc_%s_%d.npy' % (self.subset, self.split)),
                result['roc_auc_per_class'])
        np.save(os.path.join(results_dir, 'pr_auc_%s_%d.npy' % (self.subset, self.split)),
                result['pr_auc_per_class'])
        np.save(os.path.join(results_dir, 'prd.npy'), result['probs'])
        np.save(os.path.join(results_dir, 'song_list.npy'), np.asarray(result['songs']))

        summary = {
            'subset': self.subset,
            'split': self.split,
            'num_samples': int(result['probs'].shape[0]),
            'num_classes': int(result['probs'].shape[1]),
            'roc_auc': float(result['roc_auc']),
            'pr_auc': float(result['pr_auc']),
            'f1': float(result['f1']),
            'loss': float(result['loss']),
            'roc_auc_per_class': [None if np.isnan(x) else float(x)
                                  for x in result['roc_auc_per_class']],
            'pr_auc_per_class': [None if np.isnan(x) else float(x)
                                 for x in result['pr_auc_per_class']],
            'tags': [str(t) for t in self.tag_list],
            'elapsed_seconds': time.time() - start_t,
        }
        with open(os.path.join(results_dir, 'metrics_%s_%d.json' % (self.subset, self.split)), 'w') as f:
            json.dump(summary, f, indent=2)
        return result
