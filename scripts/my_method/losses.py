"""Multi-label losses operating on raw logits."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEWithLogitsLossWithOptionalWeight(nn.Module):
    def __init__(self, pos_weight=None):
        super().__init__()
        if pos_weight is not None and not torch.is_tensor(pos_weight):
            pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32)
        self.register_buffer('pos_weight', pos_weight)

    def forward(self, logits, targets):
        # Compute in float32 for numerical stability under AMP.
        logits = logits.float()
        targets = targets.float()
        pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)


class FocalLoss(nn.Module):
    """Binary focal loss for multi-label classification."""

    def __init__(self, gamma=2.0, pos_weight=None, eps=1e-8):
        super().__init__()
        self.gamma = gamma
        self.eps = eps
        if pos_weight is not None and not torch.is_tensor(pos_weight):
            pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32)
        self.register_buffer('pos_weight', pos_weight)

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none',
            pos_weight=self.pos_weight.to(logits.device) if self.pos_weight is not None else None,
        )
        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)
        # Clamp the base to avoid 0 * inf gradients in float16/AMP.
        base = (1 - pt).clamp(min=1e-7, max=1.0)
        return (base ** self.gamma * bce).mean()


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss (ASL) for multi-label classification.

    Reference: Ridnik et al., "Asymmetric Loss For Multi-Label Classification".
    Positive and negative terms use different focusing parameters, and easy
    negatives can be probability-shifted by `clip`.
    """

    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05,
                 eps=1e-8, pos_weight=None):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        if pos_weight is not None and not torch.is_tensor(pos_weight):
            pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32)
        self.register_buffer('pos_weight', pos_weight)

    def forward(self, logits, targets):
        # Compute in float32: under AMP, float16 sigmoid can underflow to
        # exactly 0, and a float16 `eps` (1e-8) rounds to 0, which made
        # log(0) * 0 = NaN in the loss.
        logits = logits.float()
        targets = targets.float()
        prob = torch.sigmoid(logits)
        xs_pos = prob.clamp(min=self.eps, max=1.0 - self.eps)

        # Negative probability with ASL probability margin / clipping.
        xs_neg = 1.0 - prob
        if self.clip and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)
        xs_neg = xs_neg.clamp(min=self.eps, max=1.0 - self.eps)

        pos_loss = targets * torch.log(xs_pos)
        neg_loss = (1.0 - targets) * torch.log(xs_neg)
        if self.pos_weight is not None:
            pw = self.pos_weight.to(logits.device)
            pos_loss = pos_loss * pw
        loss = -(pos_loss + neg_loss)

        # Asymmetric focusing: (1 - p_t)^gamma, with separate gamma for
        # positives and negatives. Clamping the base prevents 0**0
        # derivative NaNs when gamma_pos == 0 and prob saturates.
        if self.gamma_pos > 0 or self.gamma_neg > 0:
            pt = prob * targets + xs_neg * (1.0 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            base = (1.0 - pt).clamp(min=1e-7, max=1.0)
            loss = loss * (base ** gamma)

        return loss.mean()


def compute_pos_weight(targets_tensor, max_weight=50.0):
    """Compute BCE pos_weight = #negatives / #positives per class."""
    pos = targets_tensor.sum(dim=0).clamp(min=1.0)
    neg = targets_tensor.shape[0] - pos
    return (neg / pos).clamp(max=max_weight)


def build_loss(name='asl', pos_weight=None, **kwargs):
    name = name.lower()
    if name in ('bce', 'bce_logits'):
        return BCEWithLogitsLossWithOptionalWeight(pos_weight=pos_weight)
    if name == 'focal':
        return FocalLoss(gamma=kwargs.get('focal_gamma', 2.0), pos_weight=pos_weight)
    if name == 'asl':
        return AsymmetricLoss(
            gamma_neg=kwargs.get('asl_gamma_neg', 4.0),
            gamma_pos=kwargs.get('asl_gamma_pos', 0.0),
            clip=kwargs.get('asl_clip', 0.05),
            pos_weight=pos_weight,
        )
    raise ValueError('Unknown loss: %s' % name)
