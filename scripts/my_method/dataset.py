"""Dataset with multi-crop augmentation, multi-crop evaluation and augmentation.

Supports both:
- full-length precomputed log-mel NPY files (random crops during training,
  evenly spaced crops during evaluation), and
- already center-cropped NPY files (padding / padding-compatible cropping).
"""
import os
import pickle
import random

import numpy as np
import torch
from torch.utils import data

CROP_FRAMES = 1364  # 29.1 s at 12 kHz with hop size 256


def _pad_or_crop(audio, start, crop_frames):
    """Take [start, start + crop_frames) from [n_mels, T], zero-padding if short."""
    n = audio.shape[-1]
    if n >= crop_frames:
        start = max(0, min(start, n - crop_frames))
        return audio[:, start:start + crop_frames]
    out = np.zeros((audio.shape[0], crop_frames), dtype=audio.dtype)
    avail = min(n, crop_frames)
    out[:, :avail] = audio[:, :avail]
    return out


def _multi_crop_starts(n_frames, crop_frames, num_crops):
    if n_frames <= crop_frames or num_crops <= 1:
        return [(max(n_frames - crop_frames, 0)) // 2] * max(num_crops, 1)
    max_start = n_frames - crop_frames
    if num_crops == 1:
        return [max_start // 2]
    starts = np.linspace(0, max_start, num=num_crops)
    return [int(round(s)) for s in starts]


def normalize_mel(audio, mode='sample'):
    audio = audio.astype(np.float32)
    if mode == 'sample':
        mean = float(audio.mean())
        std = float(audio.std())
        audio = (audio - mean) / (std + 1e-6)
    elif mode == 'fixed':
        # Approximate normalization for log-mel dB values.
        audio = (audio + 60.0) / 60.0
    elif mode == 'none':
        pass
    else:
        raise ValueError('Unknown normalize mode: %s' % mode)
    return audio


def spec_augment(audio, rng, freq_mask_param=16, time_mask_param=40,
                 num_freq_masks=2, num_time_masks=2, fill_value=0.0):
    """SpecAugment on a single normalized [n_mels, T] spectrogram."""
    n_mels, n_frames = audio.shape
    out = audio.copy()
    if freq_mask_param > 0:
        for _ in range(num_freq_masks):
            width = rng.randint(1, min(freq_mask_param, n_mels))
            f0 = rng.randint(0, n_mels - width)
            out[f0:f0 + width, :] = fill_value
    if time_mask_param > 0:
        for _ in range(num_time_masks):
            width = rng.randint(1, min(time_mask_param, n_frames))
            t0 = rng.randint(0, n_frames - width)
            out[:, t0:t0 + width] = fill_value
    return out


class MultiCropAudioDataset(data.Dataset):
    def __init__(self, audio_root, split_pickle, crop_frames=CROP_FRAMES,
                 tr_val='train', num_crops=1, random_crop=True,
                 augment=False, normalize='sample', specaug=False,
                 specaug_freq_mask=16, specaug_time_mask=40,
                 specaug_num_freq_masks=2, specaug_num_time_masks=2,
                 augment_gain_db=0.0, augment_noise_std=0.0,
                 limit=None, seed=0):
        self.audio_root = self._resolve_root(audio_root)
        self.crop_frames = int(crop_frames)
        self.tr_val = tr_val
        self.num_crops = int(num_crops)
        self.random_crop = bool(random_crop)
        self.augment = bool(augment)
        self.normalize = normalize
        self.specaug = bool(specaug)
        self.specaug_freq_mask = int(specaug_freq_mask)
        self.specaug_time_mask = int(specaug_time_mask)
        self.specaug_num_freq_masks = int(specaug_num_freq_masks)
        self.specaug_num_time_masks = int(specaug_num_time_masks)
        self.augment_gain_db = float(augment_gain_db)
        self.augment_noise_std = float(augment_noise_std)

        with open(split_pickle, 'rb') as pf:
            dictionary = pickle.load(pf)
        self.items = list(dictionary.values())
        if limit is not None and limit > 0:
            self.items = self.items[:limit]
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._np_rng = np.random.default_rng(self.seed)

    @staticmethod
    def _resolve_root(audio_root):
        if os.path.isdir(os.path.join(audio_root, 'npy')):
            return os.path.join(audio_root, 'npy')
        return audio_root

    def _npy_path(self, rel_path):
        if rel_path.endswith('.npy'):
            rel = rel_path
        else:
            rel = os.path.splitext(rel_path)[0] + '.npy'
        return os.path.join(self.audio_root, rel)

    def __len__(self):
        return len(self.items)

    def _load(self, index):
        item = self.items[index]
        fn = self._npy_path(item['path'])
        # Memory-map the full-length spectrogram so random/multi-crop reads
        # only touch the requested time frames instead of loading the entire
        # track from disk for every crop.
        try:
            audio = np.load(fn, mmap_mode='r')
        except (ValueError, OSError):
            audio = np.load(fn)
        if audio.ndim != 2:
            audio = np.atleast_2d(audio)
        return audio, item

    def _apply_augment(self, crop):
        if self.augment_gain_db > 0:
            gain = self._np_rng.uniform(-self.augment_gain_db, self.augment_gain_db)
            crop = crop + gain
        if self.augment_noise_std > 0:
            noise = self._np_rng.normal(0.0, self.augment_noise_std, crop.shape).astype(crop.dtype)
            crop = crop + noise
        crop = normalize_mel(crop, self.normalize)
        if self.specaug:
            crop = spec_augment(
                crop, self._rng,
                freq_mask_param=self.specaug_freq_mask,
                time_mask_param=self.specaug_time_mask,
                num_freq_masks=self.specaug_num_freq_masks,
                num_time_masks=self.specaug_num_time_masks,
            )
        return crop

    def __getitem__(self, index):
        audio, item = self._load(index)
        n_frames = audio.shape[-1]
        tags = np.asarray(item['tags'], dtype=np.float32)

        if self.num_crops > 1:
            starts = _multi_crop_starts(n_frames, self.crop_frames, self.num_crops)
            crops = []
            for start in starts:
                crop = _pad_or_crop(audio, start, self.crop_frames)
                if self.augment:
                    crop = self._apply_augment(crop)
                else:
                    crop = normalize_mel(crop, self.normalize)
                crops.append(crop)
            crop_tensor = torch.from_numpy(np.stack(crops, axis=0).astype(np.float32))
        else:
            if self.random_crop and n_frames > self.crop_frames:
                max_start = n_frames - self.crop_frames
                start = random.randint(0, max_start)
            else:
                start = max(n_frames - self.crop_frames, 0) // 2
            crop = _pad_or_crop(audio, start, self.crop_frames)
            if self.augment:
                crop = self._apply_augment(crop)
            else:
                crop = normalize_mel(crop, self.normalize)
            crop_tensor = torch.from_numpy(crop.astype(np.float32))

        return crop_tensor, torch.from_numpy(tags), item['path']


def get_loader(audio_root, split_pickle, batch_size=32, tr_val='train',
               num_crops=1, random_crop=True, augment=False,
               normalize='sample', specaug=False, specaug_freq_mask=16,
               specaug_time_mask=40, specaug_num_freq_masks=2,
               specaug_num_time_masks=2, augment_gain_db=0.0,
               augment_noise_std=0.0, num_workers=4, limit=None, seed=0,
               shuffle=None, pin_memory=None):
    dataset = MultiCropAudioDataset(
        audio_root, split_pickle, crop_frames=CROP_FRAMES, tr_val=tr_val,
        num_crops=num_crops, random_crop=random_crop, augment=augment,
        normalize=normalize, specaug=specaug,
        specaug_freq_mask=specaug_freq_mask,
        specaug_time_mask=specaug_time_mask,
        specaug_num_freq_masks=specaug_num_freq_masks,
        specaug_num_time_masks=specaug_num_time_masks,
        augment_gain_db=augment_gain_db,
        augment_noise_std=augment_noise_std,
        limit=limit, seed=seed,
    )
    if shuffle is None:
        shuffle = (tr_val == 'train')
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    generator = torch.Generator()
    generator.manual_seed(seed)
    return data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        generator=generator,
    )


def _worker_init_fn(worker_id):
    # Derive deterministic but different seeds per worker/process.
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)
