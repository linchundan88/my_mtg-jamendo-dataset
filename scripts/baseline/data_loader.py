import os
import numpy as np
import pickle
from torch.utils import data


# Number of frames in the centered 29.1 s segment used by the baseline
# (29.1 s * 12000 Hz / 256 hop == 1364 frames). The precomputed NPY files
# contain full-length mel-spectrograms, so they are center-cropped here to
# reproduce the segment used by scripts/melspectrograms.py.
NUM_FRAMES = 1364


def center_crop(audio, num_frames=NUM_FRAMES):
    n = audio.shape[-1]
    if n > num_frames:
        start = (n - num_frames) // 2
        return audio[..., start:start + num_frames]
    if n < num_frames:
        pad = num_frames - n
        return np.pad(audio, ((0, 0), (0, pad)))
    return audio


class AudioFolder(data.Dataset):
    def __init__(self, root, subset, tr_val='train', split=0):
        self.trval = tr_val
        self.root = root
        fn = '../../data/splits/split-%d/%s_%s_dict.pickle' % (split, subset, tr_val)
        self.get_dictionary(fn)

    def __getitem__(self, index):
        fn = os.path.join(self.root, 'npy', self.dictionary[index]['path'][:-3]+'npy')
        audio = center_crop(np.array(np.load(fn)))
        tags = self.dictionary[index]['tags']
        return audio.astype('float32'), tags.astype('float32'), self.dictionary[index]['path']

    def get_dictionary(self, fn):
        with open(fn, 'rb') as pf:
            dictionary = pickle.load(pf)
        self.dictionary = dictionary

    def __len__(self):
        return len(self.dictionary)


def get_audio_loader(root, subset, batch_size, tr_val='train', split=0, num_workers=0):
    data_loader = data.DataLoader(dataset=AudioFolder(root, subset, tr_val, split),
                                  batch_size=batch_size,
                                  shuffle=True,
                                  num_workers=num_workers)
    return data_loader

