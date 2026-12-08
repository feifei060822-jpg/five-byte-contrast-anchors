"""Encode one frozen source scene and replay selected randomized affine fields."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from affine_alignment import estimate_ecc_affine, motion_at
from benchmark_geometry import warp_parameters
from calibrated_witness import WitnessBank
from geometry_codec import luminance
from replay_geometry import encode, receiver_maps


def main():
    protocol = json.loads((HERE / 'data/protocol.json').read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=protocol['selection'], required=True)
    parser.add_argument('--scene', required=True, help='Scene identifier in data/protocol.json')
    parser.add_argument('--image', required=True, type=Path, help='Original current-image PNG from its provider')
    parser.add_argument('--map', choices=[m['id'] for m in protocol['maps']], action='append',
                        help='Repeat for multiple fields. The default runs all 24.')
    args = parser.parse_args()
    spec = {s['scene']: s for s in protocol['selection'][args.cohort]}.get(args.scene)
    if spec is None or hashlib.sha256(args.image.read_bytes()).hexdigest() != spec['sha256']:
        parser.error('The scene or original PNG checksum differs from the frozen input manifest.')
    with gzip.open(HERE / 'data/randomized_cases.csv.gz', 'rt', encoding='utf-8', newline='') as stream:
        cases = {r['map_id']: r for r in csv.DictReader(stream) if r['cohort'] == args.cohort and r['scene'] == args.scene}
    cv2.setNumThreads(1)
    with Image.open(args.image) as image:
        current = np.array(image.convert('RGB'))
    h, w = current.shape[:2]
    geometry = protocol['geometry']
    budget = int(geometry['caps'][args.cohort] * h * w / 8)
    bank = WitnessBank.load(ROOT / 'contrast_bank.json')
    coded, full = encode(current, budget, bank)
    margin, n = geometry['margin'], geometry['grid']
    grid = np.meshgrid(np.linspace(margin, w-margin-1, n), np.linspace(margin, h-margin-1, n))
    points = np.stack(grid, axis=-1).reshape(-1, 2)
    archive_base = np.clip(255 * (current.astype(np.float32) / 255) ** 1.22 + 12, 0, 255).astype(np.uint8)
    for field in protocol['maps']:
        map_id = field['id']
        if args.map and map_id not in args.map:
            continue
        saved = cases[map_id]
        for packet, label in ((coded, 'anchor'), (full, 'ecc')):
            if len(packet) != int(saved['bytes_' + label]) or hashlib.sha256(packet).hexdigest() != saved['sha_' + label]:
                raise ValueError(f'The serialized {label} bytes differ for {args.cohort}/{args.scene}')
        center, sx, sy = field['coeff']
        transform = warp_parameters((h, w), *center, (sx, sy))
        archive = cv2.warpAffine(archive_base, transform, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        truth = points @ transform[:, :2].T + transform[:, 2] - points
        fields = receiver_maps(coded, archive, bank)
        fields['ecc'] = estimate_ecc_affine(full, (luminance(archive), None), geometry['search'])
        results = {}
        for tag, label in (('calibrated_refine', 'anchor'), ('calibrated', 'discrete'),
                           ('calibrated_no_witness', 'off'), ('ecc', 'ecc')):
            shift, residual = fields[tag]
            flow = motion_at(points, (h, w), np.asarray(shift), residual)
            epe = np.linalg.norm(flow - truth, axis=1).mean()
            np.testing.assert_allclose(epe, float(saved[label]), rtol=0, atol=.001,
                                       err_msg=f'{args.cohort}/{args.scene}/{map_id}/{label}')
            results[label] = round(float(epe), 6)
        print(f'{args.cohort}/{args.scene}/{map_id} ({len(coded)}, {len(full)} bytes) {results}')


if __name__ == '__main__':
    main()
