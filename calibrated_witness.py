"""Cross-date contrast tests and uncertainty-aware registration under a byte cap."""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from affine_alignment import (local_posterior, motion_at, regional_observations,
                              regularized_fit, sample_surface)
from align import displacement, regional_cost
from geometry_codec import (ANCHOR, CALIBRATED_MAGIC, CRC, HEADER, INDEXED_ANCHOR,
                            OFFSETS, ambiguity_weights, decode_packet, encode_indexed_packet,
                            implied_coordinates, luminance, reserve_at_preview_resolution)


RIVAL = np.array(OFFSETS)
SCALES = (.85, 1.65, 2.75)
RADII = (4, 8, 12)
N_BITS = 32


def contrast_tests():
    """Build a fixed overcomplete bank across three physical baselines."""
    generator = np.random.default_rng(430)
    tests = []
    for scale, radius in enumerate(RADII):
        grid = [(x,y) for y in range(-radius,radius+1) for x in range(-radius,radius+1)
                if x*x+y*y <= radius*radius]
        checked = set()
        while len(checked) < 64:
            i,j = sorted(generator.choice(len(grid),size=2,replace=False))
            first,second = grid[i],grid[j]
            length2 = (first[0]-second[0])**2+(first[1]-second[1])**2
            if (i,j) in checked or not (radius**2/4 <= length2 <= 3*radius**2):
                continue
            checked.add((i,j))
            tests.append((scale,*first,*second))
    return tuple(tests)


TESTS = contrast_tests()


@dataclass(frozen=True)
class WitnessBank:
    ids: tuple
    flips: np.ndarray

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        ids = tuple(values["selected"])
        flips = np.asarray(values["observed_flip_probability"])
        if len(set(ids)) != N_BITS or flips.shape != (N_BITS,) or np.any((flips <= 0) | (flips >= .5)):
            raise ValueError("Invalid public bit calibration")
        return cls(ids, flips)


def prepare(rgb):
    gray = luminance(rgb)
    return [cv2.GaussianBlur(gray,(0,0),sigma) for sigma in SCALES]


def measurements(scales, points, ids):
    """Read signed contrasts at integer or subpixel native positions."""
    points = np.asarray(points, dtype=np.float32).reshape(-1,2)
    h,w = scales[0].shape
    live = points.shape[0]
    if live == 0:
        return np.empty((0,len(ids)),dtype=np.float32)
    x,y = points.T
    lo_x = np.floor(x).astype(int)
    lo_y = np.floor(y).astype(int)
    alpha = x-lo_x
    beta = y-lo_y
    deltas = []
    for i in ids:
        scale,x1,y1,x2,y2 = TESTS[i]
        def read(dx,dy):
            a = np.clip(lo_x+dx,0,w-2)
            b = np.clip(lo_y+dy,0,h-2)
            v = scales[scale]
            return ((1-beta)*((1-alpha)*v[b,a]+alpha*v[b,a+1])
                    + beta*((1-alpha)*v[b+1,a]+alpha*v[b+1,a+1]))
        deltas.append(read(x1,y1)-read(x2,y2))
    return np.column_stack(deltas).astype(np.float32)


def selected_ids(information, points, shape, count):
    """Greedily maximize log determinant for the six affine parameters."""
    h,w = shape
    normalized = np.column_stack((np.ones(len(points)),2*points[:,0]/(w-1)-1,2*points[:,1]/(h-1)-1))
    design = np.stack([np.kron(axis[None,:],np.eye(2)) for axis in normalized])
    contributions = design.transpose(0,2,1) @ information @ design
    matrix = np.eye(6)
    chosen = []
    live = np.ones(len(points),dtype=bool)
    spacing = min(h,w)/(3*np.sqrt(max(1,count)))
    for _ in range(count):
        gain = np.linalg.slogdet(matrix + contributions)[1]
        j = int(np.argmax(np.where(live,gain,-np.inf)))
        if not live[j]:
            break
        chosen.append(j)
        matrix += contributions[j]
        live &= np.sum((points-points[j])**2,axis=1) >= spacing**2
    return np.asarray(chosen,dtype=int)


def make_packet(current, budget, preview_packet, bank, *, share=.025, choice="optimal", slack=False):
    if slack:
        count = min(24,(budget-len(preview_packet))//INDEXED_ANCHOR.itemsize)
        preview_bytes = preview_packet[HEADER.size:-CRC.size]
    else:
        count,preview_bytes = reserve_at_preview_resolution(current,budget,preview_packet,share,INDEXED_ANCHOR.itemsize)
    with Image.open(BytesIO(preview_bytes)) as image:
        preview = np.array(image.convert("RGB"))
    shape = current.shape[:2]
    locations = implied_coordinates(preview,shape)
    if not len(locations) or count == 0:
        records = np.empty(0,dtype=ANCHOR)
        return encode_indexed_packet(current,budget,preview_bytes,records,locations,magic=CALIBRATED_MAGIC)
    count = min(count,len(locations))
    filtered = prepare(current)
    anchor_delta = measurements(filtered,locations,bank.ids)
    bits = anchor_delta > 0
    if choice == "optimal":
        offsets = (locations[:,None,:]+RIVAL[None,:,:]).reshape(-1,2)
        neighbor = measurements(filtered,offsets,bank.ids).reshape(len(locations),len(RIVAL),-1)
        flipped = (neighbor>0) != bits[:,None,:]
        strength = np.minimum(1,np.abs(anchor_delta)/8)
        coefficient = -np.log(2*np.sqrt(bank.flips*(1-bank.flips)))
        cost = np.einsum("nkb,nb,b->nk",flipped,strength,coefficient)
        weight = ambiguity_weights(preview_bytes,shape)
        radius2 = np.einsum("ki,ki->k",RIVAL,RIVAL)
        directions = np.einsum("ki,kj,k->kij",RIVAL,RIVAL,radius2.astype(float)**-1.5)
        information = np.einsum("nk,k,kij->nij",-np.expm1(-cost),weight,directions)
        chosen = selected_ids(information,locations,shape,count)
    elif choice == "corner":
        response = cv2.cornerMinEigenVal(luminance(current)/255,5)
        chosen = np.argsort(-response[locations[:,1],locations[:,0]],kind="stable")[:count]
    else:
        raise ValueError(f"Unknown witness selector {choice}")
    payload = (bits[chosen] * (np.uint64(1)<<np.arange(N_BITS,dtype=np.uint64))).sum(axis=1,dtype=np.uint64)
    records = np.empty(len(chosen),dtype=ANCHOR)
    records["x"],records["y"] = locations[chosen].T
    records["code"] = payload
    return encode_indexed_packet(current,budget,preview_bytes,records,locations,magic=CALIBRATED_MAGIC)


def observations(anchors, filtered, bank, search):
    """Compute Bayes-factor surfaces against localized incompatible content."""
    if not len(anchors):
        return []
    radius = np.arange(-search,search+1)
    yy,xx = np.meshgrid(radius,radius,indexing="ij")
    displacement_grid = np.column_stack((xx.ravel(),yy.ravel()))
    points = np.column_stack((anchors["x"],anchors["y"]))
    native_points = (points[:,None,:]+displacement_grid[None,:,:]).reshape(-1,2)
    archive = measurements(filtered,native_points,bank.ids).reshape(len(points),len(displacement_grid),N_BITS)
    encoded = ((anchors["code"][:,None]>>np.arange(N_BITS,dtype=np.uint64))&1) != 0
    mismatch = (archive>0) != encoded[:,None,:]
    reliability = np.minimum(1, np.abs(archive)/8)
    odds = np.where(mismatch,np.log(2*bank.flips),np.log(2*(1-bank.flips))) * reliability
    evidence = np.logaddexp(np.log(.65),np.log(.35)+odds.sum(axis=2)).reshape(len(points),*xx.shape)
    result = []
    for point,surface in zip(points,evidence,strict=True):
        advantage = float(surface.max())
        if advantage > 0.35:
            result.append((tuple(point),-surface,min(1.,advantage/3)))
    return result


def scale_surface(surface):
    return (surface-surface.min()) / max(float(np.quantile(surface,.8)-surface.min()),1e-6)


def interpolated_contrasts(filters, points, bank):
    """Evaluate 32 local contrasts and their spatial derivatives at moved sites."""
    tests = np.asarray([TESTS[i] for i in bank.ids])
    layers,xa,ya,xb,yb = tests.T
    raster = np.asarray(filters)
    _,h,w = raster.shape
    contrasts = []
    for dx,dy in ((xa,ya),(xb,yb)):
        x = points[:,0,None]+dx
        y = points[:,1,None]+dy
        left = np.clip(np.floor(x).astype(int),0,w-2)
        top = np.clip(np.floor(y).astype(int),0,h-2)
        alpha,beta = x-left,y-top
        u,v = raster[layers,top,left],raster[layers,top,left+1]
        p,q = raster[layers,top+1,left],raster[layers,top+1,left+1]
        row0 = u+(v-u)*alpha
        row1 = p+(q-p)*alpha
        sample = row0+(row1-row0)*beta
        dx_sample = (v-u)*(1-beta)+(q-p)*beta
        dy_sample = row1-row0
        contrasts.append(np.stack((sample,dx_sample,dy_sample),axis=-1))
    return contrasts[0]-contrasts[1]


def refine_from_measurements(packet, archive_filters, bank, initial, search):
    """Refine supported corrections with a continuous robust bit likelihood."""
    from scipy.optimize import minimize

    shape,_,anchors = decode_packet(packet)
    if len(anchors) < 4:
        return initial
    h,w = shape
    points = np.column_stack((anchors["x"],anchors["y"]))
    axes = np.column_stack((np.ones(len(points)),2*points[:,0]/(w-1)-1,2*points[:,1]/(h-1)-1))
    shift,residual = initial
    current = motion_at(points,shape,np.asarray(shift),residual)
    if np.max(np.abs(current)) >= search-1.25:
        return initial
    bits = (anchors["code"][:,None]>>np.arange(N_BITS,dtype=np.uint64))&1
    direction = (bits.astype(float)*2-1) * (1-2*bank.flips)
    raster = np.asarray(archive_filters)
    base = points+current
    precision = np.array([.16,.16,.32,.32,.32,.32])

    def objective(raw):
        update = axes@raw.reshape(3,2)
        values = interpolated_contrasts(raster,base+update,bank)
        smooth = np.tanh(values[:,:,0]/2.75)
        ratio = 1 + direction*smooth
        joint = np.log(ratio).sum(axis=1)
        logmix = np.logaddexp(np.log(.65),np.log(.35)+joint)
        posterior = np.exp(np.log(.35)+joint-logmix)
        deriv = ((direction*(1-smooth*smooth)/2.75)/ratio)[:,:,None] * values[:,:,1:]
        jac = -(axes.T @ (deriv.sum(axis=1)*posterior[:,None])/len(axes)).ravel()
        prior = .5*float(precision @ (raw*raw))
        return prior-float(logmix.mean()), precision*raw+jac

    zero = np.zeros(6)
    original,derivative = objective(zero)
    if original > -.15 or np.linalg.norm(derivative) < 1e-3:
        return initial
    result = minimize(objective,zero,jac=True,method="L-BFGS-B",
                      bounds=[(-.75,.75)]*2+[(-.30,.30)]*4,options={"maxiter":16})
    if not np.isfinite(result.fun) or result.fun > original:
        return initial
    return shift,residual+result.x.reshape(3,2)


def estimate_field(packet, archive_gray, archive_filters, bank, search, candidates, *, sparse=True):
    """Generate a witness-informed warp and score it alongside preview-only warps."""
    shape,preview,anchors = decode_packet(packet)
    regional = list(regional_observations(preview,archive_gray,search))
    witnesses = observations(anchors,archive_filters,bank,search) if sparse else []
    if len(witnesses) >= 3:
        raster_cost = scale_surface(regional_cost(preview,archive_gray,search))
        costs = np.stack([scale_surface(o[1]) for o in witnesses])
        weights = np.asarray([o[2] for o in witnesses])
        compact_cost = np.average(np.minimum(costs,1.0),axis=0,weights=weights)
        radius = np.arange(-search,search+1)
        fused = raster_cost + .9*compact_cost + .018*np.hypot(radius[:,None],radius[None,:])
        shift = displacement(fused,search)
        sources = regional + [(point,surface,.20*weight) for point,surface,weight in witnesses]
        fit = []
        for point,surface,weight in sources:
            posterior = local_posterior(surface,shift,search)
            if posterior is not None:
                fit.append((point,posterior,weight))
        candidates = (*candidates,(shift,np.zeros((3,2))),(shift,regularized_fit(fit,np.asarray(shift),shape)))
    scores = []
    for factor,sources in ((1.0,regional),(.65*len(witnesses)/(len(witnesses)+6),witnesses)):
        if not sources:
            continue
        points = np.asarray([o[0] for o in sources])
        surfaces = np.stack([scale_surface(o[1]) for o in sources])
        weights = np.array([o[2] for o in sources])
        cost = []
        for shift,residual in candidates:
            offsets = motion_at(points,shape,np.asarray(shift),residual)
            outside = (np.abs(offsets).max(axis=1)>search)
            loss = sample_surface(surfaces,offsets,search) + outside
            cost.append(float(np.average(np.minimum(loss,1.0),weights=weights)))
        scores.append(factor*np.asarray(cost))
    if not scores:
        return candidates[0]
    centers = np.asarray([shift+residual[0] for shift,residual in candidates])
    # A weak prior resolves candidates that agree at the supported locations.
    cost = np.sum(scores,axis=0) + .008*np.linalg.norm(centers,axis=1)
    return candidates[int(np.argmin(cost))]
