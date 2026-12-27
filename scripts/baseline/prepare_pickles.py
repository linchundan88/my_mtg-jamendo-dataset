import os
import sys

from get_npy import Split

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def main(npy_path):
    s = Split()
    s.npy_path = npy_path
    tag_list = s.get_tag_list('moodtheme')
    for split in range(5):
        split_dir = os.path.join(REPO, 'data', 'splits', 'split-%d' % split)
        for tr_val in ('train', 'validation', 'test'):
            s.get_npy_array(split_dir, tag_list, 'moodtheme', tr_val)


if __name__ == '__main__':
    main(sys.argv[1])