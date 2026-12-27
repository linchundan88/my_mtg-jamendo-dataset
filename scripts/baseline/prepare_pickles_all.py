import sys

from get_npy import Split


def main(npy_path):
    s = Split()
    s.run(npy_path)


if __name__ == '__main__':
    main(sys.argv[1])