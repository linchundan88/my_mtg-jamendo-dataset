"""Center-crop full-length mel-spectrogram NPY files to the 29.1 s baseline segment.

The precomputed MTG-Jamendo mood/theme mel-spectrograms contain the full track.
The baseline CNN (model.py) expects a fixed 1364-frame (29.1 s at 12 kHz / 256 hop)
input, which matches the centered segment produced by scripts/melspectrograms.py
without --full. This script creates a cropped copy while preserving the folder
layout (e.g. 00/153400.npy).
"""
import os
import sys

import numpy as np

NUM_FRAMES = 1364


def center_crop(audio, num_frames=NUM_FRAMES):
    n = audio.shape[-1]
    if n > num_frames:
        start = (n - num_frames) // 2
        return audio[..., start:start + num_frames]
    if n < num_frames:
        return np.pad(audio, ((0, 0), (0, num_frames - n)))
    return audio


def main(src, dst):
    n_done = 0
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        out_dir = os.path.join(dst, rel) if rel != '.' else dst
        os.makedirs(out_dir, exist_ok=True)
        for name in files:
            if not name.endswith('.npy'):
                continue
            audio = np.load(os.path.join(root, name))
            np.save(os.path.join(out_dir, name), center_crop(audio))
            n_done += 1
            if n_done % 1000 == 0:
                print('cropped %d files' % n_done, flush=True)
    print('done: %d files' % n_done, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])