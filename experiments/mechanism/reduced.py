"""Encode spaced-corner native-contrast records and estimate a current-to-archive sampling map."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if (ROOT / 'geometry_codec.py').is_file():
    sys.path.insert(0, str(ROOT))
import calibrated_witness as witness
from affine_alignment import estimate_ecc_affine, motion_at
from benchmark_geometry import CONDITIONS, warp_parameters
from geometry_codec import (ANCHOR, CALIBRATED_MAGIC, HEADER, INDEXED_ANCHOR, decode_packet,
                            encode_indexed_packet, encode_packet, implied_coordinates, luminance,
                            reserve_at_preview_resolution)


def encode(current, budget, bank):
    full = encode_packet(current, budget, np.empty(0, dtype=ANCHOR))
    count, preview_bytes = reserve_at_preview_resolution(current, budget, full, .075, INDEXED_ANCHOR.itemsize)
    with Image.open(BytesIO(preview_bytes)) as preview_file:
        preview = np.array(preview_file.convert('RGB'))
    shape = current.shape[:2]
    sites = implied_coordinates(preview, shape)
    count = min(count, len(sites))
    selected = []
    if count:
        scores = cv2.cornerMinEigenVal(luminance(current) / 255, 5)
        order = np.argsort(-scores[sites[:, 1], sites[:, 0]], kind='stable')
        radius = min(shape) / (3 * np.sqrt(count))
        live = np.ones(len(sites), dtype=bool)
        for index in order:
            if live[index]:
                selected.append(index)
                live &= np.sum((sites-sites[index])**2, axis=1) >= radius**2
                if len(selected) == count:
                    break
    records = np.empty(len(selected), dtype=ANCHOR)
    if selected:
        points = sites[selected]
        bits = witness.measurements(witness.prepare(current), points, bank.ids) > 0
        records['x'], records['y'] = points.T
        records['code'] = (bits * (np.uint64(1) << np.arange(witness.N_BITS, dtype=np.uint64))).sum(axis=1, dtype=np.uint64)
    return encode_indexed_packet(current, budget, preview_bytes, records, sites, magic=CALIBRATED_MAGIC)


def estimate(frame, archive, bank):
    shape, _, _ = decode_packet(frame)
    if tuple(shape) != archive.shape[:2]:
        raise ValueError('The archive and packet must use the same nominal grid')
    ecc = estimate_ecc_affine(frame, (luminance(archive), None), 8)
    return witness.refine_from_measurements(frame, witness.prepare(archive), bank, ecc, 8)


def rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def frame_info(frame):
    _, _, _, records, preview_bytes = HEADER.unpack_from(frame)
    if len(frame) != 18 + 5*records + preview_bytes:
        raise ValueError('Invalid application frame length')
    return dict(bytes=len(frame), records=records, preview_bytes=preview_bytes, sha256=hashlib.sha256(frame).hexdigest())


def replay(cohort, scene, path, bank):
    registry = json.loads((HERE / 'cases.json').read_text(encoding='utf-8'))
    selected = registry['replay_examples'][cohort]
    if scene!=selected['scene']:
        raise ValueError(f"The representative {cohort} replay is scene {selected['scene']}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != selected['current_sha256']:
        raise ValueError('Input PNG differs from the frozen source')
    current = rgb(path)
    h, w = current.shape[:2]
    frame = encode(current, int(registry['cap_bpp'][cohort] * h*w/8), bank)
    info = frame_info(frame)
    if selected['packet_sha256']!=info['sha256']:
        raise ValueError('Generated packet differs from the representative reference')
    yy,xx = np.meshgrid(np.linspace(21,h-22,19),np.linspace(21,w-22,19),indexing='ij')
    grid = np.column_stack((xx.ravel(),yy.ravel()))
    gamma = np.clip(255*(current.astype(np.float32)/255)**1.22+12.,0,255).astype(np.uint8)
    rows = []
    for index in (3,4):
        transform = warp_parameters((h,w), *CONDITIONS[index])
        archive = cv2.warpAffine(gamma,transform,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        shift,residual = estimate(frame,archive,bank)
        truth = grid@transform[:,:2].T+transform[:,2]-grid
        epe = float(np.linalg.norm(motion_at(grid,(h,w),np.asarray(shift),residual)-truth,axis=1).mean())
        old = selected['controlled_epe_px'][str(index)]
        rows.append(dict(condition=index,mean_epe_px=epe,archived_epe_px=old,difference_px=epe-old))
    return dict(cohort=cohort,scene=scene,packet=info,conditions=rows)


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',type=Path,default=ROOT/'contrast_bank.json')
    commands = parser.add_subparsers(dest='command',required=True)
    enc=commands.add_parser('encode');enc.add_argument('current',type=Path);enc.add_argument('packet',type=Path);enc.add_argument('--bpp',type=float,required=True)
    dec=commands.add_parser('decode');dec.add_argument('packet',type=Path);dec.add_argument('archive',type=Path)
    rep=commands.add_parser('replay');rep.add_argument('cohort',choices=('FOTBCD','S2-original'));rep.add_argument('scene');rep.add_argument('current',type=Path)
    args=parser.parse_args();bank=witness.WitnessBank.load(args.bank)
    if args.command=='encode':
        if not np.isfinite(args.bpp) or args.bpp<=0:
            parser.error('--bpp must be a positive finite value')
        cur=rgb(args.current);h,w=cur.shape[:2];budget=int(args.bpp*h*w/8)
        frame=encode(cur,budget,bank)
        with args.packet.open('xb') as out:out.write(frame)
        result=dict(budget=budget,**frame_info(frame))
    elif args.command=='decode':
        frame=args.packet.read_bytes();shift,residual=estimate(frame,rgb(args.archive),bank)
        result=dict(**frame_info(frame),shift_xy=np.asarray(shift).tolist(),residual_3x2=residual.tolist())
    else:
        result=replay(args.cohort,args.scene,args.current,bank)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
