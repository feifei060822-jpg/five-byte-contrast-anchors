"""Verify contrast-sign counts directly from a pair of original archival images."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import reduced
from reference_ties import constrained_landmarks


def contrasts(image, points, bank):
    """Independent bilinear interpolation over the public Gaussian layers."""
    points=np.asarray(points,dtype='float32').astype('float64').reshape(-1,2)
    levels=reduced.witness.prepare(image)
    result=[]
    for j in bank.ids:
        layer,x1,y1,x2,y2=reduced.witness.TESTS[j]
        def at(dx,dy):
            xy=[points[:,1]+dy,points[:,0]+dx]
            return map_coordinates(levels[layer],xy,output='float64',order=1,prefilter=False,mode='nearest')
        result.append(at(x1,y1)-at(x2,y2))
    return np.asarray(result,dtype='float32').T


def verify(cohort,current_file,history_file,mask_file=None):
    examples=json.loads((reduced.HERE/'cases.json').read_text(encoding='utf-8'))['sign_examples']
    case=examples[cohort];scene=case['scene']
    if mask_file is None:mask_file=current_file.parent.parent/'label'/current_file.name
    for path,key in [(current_file,'current_sha256'),(history_file,'historical_sha256'),(mask_file,'mask_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=case[key]:raise ValueError(f'Wrong {key} input for {cohort} {scene}')
    current,history=reduced.rgb(current_file),reduced.rgb(history_file);h,w=current.shape[:2]
    if current.shape!=history.shape:raise ValueError('The images require a shared nominal grid')
    bank=reduced.witness.WitnessBank.load(reduced.ROOT/'contrast_bank.json')
    matrices=[reduced.warp_parameters((h,w),*reduced.CONDITIONS[i]) for i in (3,4)]
    with Image.open(mask_file) as image:mask=np.asarray(image)
    foreground=mask[...,:3].any(axis=2) if mask.ndim==3 else mask!=0
    ties=constrained_landmarks(history,current,foreground).astype(float);x,z=ties[:,:2],ties[:,2:]
    def transfer(points,m):return points@m[:,:2].T+m[:,2]
    def inside(points):return ((points>=21)&(points<=[w-22,h-22])).all(axis=1)
    keep=inside(x)&inside(z)
    for m in matrices:keep&=inside(transfer(x,m))&inside(transfer(z,m))
    x,z=x[keep],z[keep]
    if len(x)!=case['retained_ties']:raise ValueError('Reference coverage differs')
    source=contrasts(current,x,bank);positive=source>0
    fine=np.asarray([reduced.witness.TESTS[j][0]==0 for j in bank.ids]);offsets=np.array([[0,0],[2,0],[-2,0],[0,2],[0,-2]])
    masks=dict(all=np.ones_like(positive),fine=np.broadcast_to(fine,positive.shape),middle=np.broadcast_to(~fine,positive.shape),
               weak=abs(source)<8,strong=abs(source)>=8,positive=positive,nonpositive=~positive)
    gamma=np.clip(255*(current.astype(np.float32)/255)**1.22+12.,0,255).astype(np.uint8)
    record={}
    for condition,m in enumerate(matrices,3):
        for name,archive,origin in [('controlled',gamma,x),('historical',history,z)]:
            moved=cv2.warpAffine(archive,m,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
            points=transfer(origin,m)[:,None,:]+offsets
            hits=(contrasts(moved,points,bank).reshape(len(x),5,32)>0)==positive[:,None,:]
            for category,mask in masks.items():
                row=record.setdefault((condition,category),[condition,category,int(mask.sum())])
                row.extend([int(np.count_nonzero(hits[:,0]&mask)),int(np.count_nonzero(hits[:,1:]&mask[:,None,:]))])
    canonical=json.dumps(sorted(record.values()),separators=(',',':')).encode()
    if hashlib.sha256(canonical).hexdigest()!=case['count_table_sha256']:raise ValueError('Recomputed count-table hash differs')
    return dict(cohort=cohort,scene=scene,retained_ties=len(x),count_table_sha256=case['count_table_sha256'],verified_unique_integer_counts=5*len(record))


if __name__=='__main__':
    cv2.setNumThreads(1);p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cohort',choices=('FOTBCD','S2-original','S2-complement'));p.add_argument('current',type=Path);p.add_argument('history',type=Path)
    p.add_argument('--mask',type=Path,help='Original change mask; default is the sibling label directory')
    args=p.parse_args();print(json.dumps(verify(args.cohort,args.current,args.history,args.mask),indent=2))
