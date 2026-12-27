import csv
import hashlib
import sys
from pathlib import Path

dataset = sys.argv[2] if len(sys.argv) > 2 else 'autotagging_moodtheme'
dtype = sys.argv[3] if len(sys.argv) > 3 else 'melspecs'
base = Path(__file__).resolve().parents[2]
sha_file = base / 'data' / 'download' / f'{dataset}_{dtype}_sha256_tars.txt'
tars_dir = Path(sys.argv[1])

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

bad = []
with open(sha_file) as f:
    for digest, name in csv.reader(f, delimiter=' '):
        p = tars_dir / name
        if not p.exists():
            bad.append((name, 'missing'))
            continue
        if sha256(p) != digest:
            bad.append((name, 'checksum mismatch'))
        else:
            print('OK', name, flush=True)
if bad:
    print('PROBLEMS:', bad)
    sys.exit(1)
print('ALL TARS OK')
