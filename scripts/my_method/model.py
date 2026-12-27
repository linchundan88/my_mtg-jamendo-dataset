"""Improved multi-label audio tagging model.

Architecture:
    log-mel spectrogram
      -> residual SE-CNN with asymmetric frequency/time downsampling
      -> frequency statistics pooling (mean + max)
      -> BiGRU temporal modeling
      -> temporal attention pooling + mean/max pooling
      -> MLP multi-label classifier

The model outputs raw logits; use a logit-space loss such as
BCEWithLogitsLoss / FocalLoss / AsymmetricLoss during training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-excitation channel attention."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean(dim=(2, 3), keepdim=True)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))
        return x * s


class ResidualSEBlock(nn.Module):
    """Two 3x3 convolutions with optional residual connection and SE attention."""

    def __init__(self, in_channels, out_channels, reduction=8, dropout=0.0,
                 use_residual=True, use_se=True):
        super().__init__()
        self.use_residual = bool(use_residual)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels, reduction=reduction) if use_se else nn.Identity()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        if self.use_residual:
            if in_channels != out_channels:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                )
            else:
                self.shortcut = nn.Identity()
        else:
            self.shortcut = None

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.drop(out)
        if self.use_residual:
            out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class FrequencyResidualStage(nn.Module):
    """Optional pooling followed by one or more residual SE blocks."""

    def __init__(self, in_channels, out_channels, num_blocks=2, pool=None,
                 reduction=8, dropout=0.0, use_residual=True, use_se=True):
        super().__init__()
        layers = []
        if pool is not None:
            layers.append(nn.MaxPool2d(pool))
        layers.append(ResidualSEBlock(
            in_channels, out_channels, reduction, dropout,
            use_residual=use_residual, use_se=use_se,
        ))
        for _ in range(num_blocks - 1):
            layers.append(ResidualSEBlock(
                out_channels, out_channels, reduction, dropout,
                use_residual=use_residual, use_se=use_se,
            ))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ResidualSECNN(nn.Module):
    """Residual SE-CNN + optional BiGRU + configurable temporal pooling.

    Ablation switches:
      - use_residual: residual skip connections on/off
      - use_se: squeeze-and-excitation channel attention on/off
      - use_gru: BiGRU temporal modeling on/off (CNN sequence used directly)
      - freq_pooling: mean | max | mean_max
      - pooling: mean | max | mean_max | attention | mean_max_attention
    """

    POOLING_CHOICES = ('mean', 'max', 'mean_max', 'attention', 'mean_max_attention')
    FREQ_POOLING_CHOICES = ('mean', 'max', 'mean_max')

    def __init__(self, num_class=183, base_channels=64, dropout=0.3,
                 gru_hidden=128, gru_layers=1, se_reduction=8,
                 classifier_hidden=256, use_residual=True, use_se=True,
                 use_gru=True, pooling='mean_max_attention',
                 freq_pooling='mean_max'):
        super().__init__()
        if pooling not in self.POOLING_CHOICES:
            raise ValueError('pooling must be one of %s' % (self.POOLING_CHOICES,))
        if freq_pooling not in self.FREQ_POOLING_CHOICES:
            raise ValueError('freq_pooling must be one of %s' % (self.FREQ_POOLING_CHOICES,))
        self.num_class = num_class
        self.pooling = pooling
        self.freq_pooling = freq_pooling
        self.use_gru = bool(use_gru)
        self.bn_input = nn.BatchNorm2d(1)

        c0 = base_channels
        self.stem = nn.Sequential(
            nn.Conv2d(1, c0, 3, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(inplace=True),
        )

        c1, c2, c3, c4 = c0 * 2, c0 * 3, c0 * 4, c0 * 4
        stage_kw = dict(reduction=se_reduction, use_residual=use_residual,
                        use_se=use_se)
        self.stage1 = FrequencyResidualStage(c0, c1, num_blocks=2, pool=(2, 2),
                                             dropout=dropout * 0.25, **stage_kw)
        self.stage2 = FrequencyResidualStage(c1, c2, num_blocks=2, pool=(2, 2),
                                             dropout=dropout * 0.25, **stage_kw)
        self.stage3 = FrequencyResidualStage(c2, c3, num_blocks=2, pool=(2, 2),
                                             dropout=dropout * 0.5, **stage_kw)
        self.stage4 = FrequencyResidualStage(c3, c4, num_blocks=2, pool=(2, 2),
                                             dropout=dropout * 0.5, **stage_kw)
        # Keep temporal resolution while finishing frequency downsampling.
        self.stage5 = FrequencyResidualStage(c4, c4, num_blocks=1, pool=(2, 1),
                                             dropout=dropout * 0.5, **stage_kw)

        freq_mult = 2 if freq_pooling == 'mean_max' else 1
        self.freq_proj = nn.Sequential(
            nn.Linear(c4 * freq_mult, c4),
            nn.LayerNorm(c4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        if self.use_gru:
            self.gru = nn.GRU(
                input_size=c4,
                hidden_size=gru_hidden,
                num_layers=gru_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if gru_layers > 1 else 0.0,
            )
            seq_dim = gru_hidden * 2
        else:
            self.gru = None
            seq_dim = c4

        attn_hidden = max(seq_dim // 4, 16)
        self.attn = nn.Sequential(
            nn.Linear(seq_dim, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )

        n_pools = len(self._pool_names(pooling))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(seq_dim * n_pools, classifier_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, num_class),
        )

    @staticmethod
    def _pool_names(pooling):
        if pooling == 'mean':
            return ['mean']
        if pooling == 'max':
            return ['max']
        if pooling == 'mean_max':
            return ['mean', 'max']
        if pooling == 'attention':
            return ['attention']
        if pooling == 'mean_max_attention':
            return ['mean', 'max', 'attention']
        raise ValueError('Unknown pooling: %s' % pooling)

    def forward(self, x):
        # x: [B, n_mels, T] (or [B, 1, n_mels, T])
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.bn_input(x)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)  # [B, C, F', T']

        # Frequency pooling: [B, C, F, T] -> [B, multiplier*C, T].
        if self.freq_pooling == 'mean':
            freq_feat = x.mean(dim=2)
        elif self.freq_pooling == 'max':
            freq_feat = x.amax(dim=2)
        else:
            freq_feat = torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1)
        freq_feat = freq_feat.transpose(1, 2)  # [B, T, C*(1 or 2)]
        seq = self.freq_proj(freq_feat)         # [B, T, C]

        if self.use_gru:
            seq, _ = self.gru(seq)              # [B, T, 2*hidden]

        pool_parts = []
        for name in self._pool_names(self.pooling):
            if name == 'mean':
                pool_parts.append(seq.mean(dim=1))
            elif name == 'max':
                pool_parts.append(seq.amax(dim=1))
            else:
                attn_logits = self.attn(seq).squeeze(-1)  # [B, T]
                attn_weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
                pool_parts.append((seq * attn_weights).sum(dim=1))

        pooled = torch.cat(pool_parts, dim=1)
        return self.classifier(pooled)


# Backwards-friendly alias used in a few scripts.
CNN = ResidualSECNN
