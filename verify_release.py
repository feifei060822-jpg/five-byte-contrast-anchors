"""Verify the manuscript's archived case evidence. Run in a checkout of the cited commit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PANELS = {
    'primary': 'verify_evidence.py',
    'affine': 'experiments/affine/verify.py',
    'mechanism': 'experiments/mechanism/verify.py',
    'revisit': 'experiments/revisit/verify.py',
    'baselines': 'experiments/baselines/verify.py',
    'detection': 'experiments/detection/verify.py',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', choices=PANELS, action='append', help='Run selected panels. The default runs all six.')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'checksums.json').read_bytes())
    for name, expected in manifest.items():
        with (ROOT / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'File differs from release checksum: {name}')
    print(f'Checked {len(manifest)} release files.', flush=True)
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
           'PYTHONIOENCODING': 'utf-8', 'PYTHONDONTWRITEBYTECODE': '1'}
    for name in args.panel or PANELS:
        print(f'\n[{name}]', flush=True)
        subprocess.run([sys.executable, '-B', str(ROOT / PANELS[name])], cwd=ROOT, env=env, check=True)
    print('\nAll selected panels passed.')


if __name__ == '__main__':
    main()
