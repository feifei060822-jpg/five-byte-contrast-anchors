"""Regularized affine refinement from local preview and sparse code likelihoods."""

import cv2
import numpy as np

from align import estimate, matched_preview_band
from geometry_codec import INDEXED_MAGIC, decode_packet, luminance


def regional_observations(preview, gray, search):
    predicted, archive, sigma = matched_preview_band(preview, gray)
    height, width = gray.shape
    margin = search + max(4, int(round(2*sigma)))
    ys = np.linspace(margin, height-margin, 5).round().astype(int)
    xs = np.linspace(margin, width-margin, 5).round().astype(int)
    for y, z in zip(ys[:-1], ys[1:], strict=True):
        for x, t in zip(xs[:-1], xs[1:], strict=True):
            block = np.ascontiguousarray(predicted[y:z, x:t])
            patch = np.ascontiguousarray(archive[y-search:z+search, x-search:t+search])
            if block.std() < 0.7 or patch.std() < 0.7:
                continue
            corr = cv2.matchTemplate(patch, block, cv2.TM_CCOEFF_NORMED)
            strength = max(0.0, float(corr.max()) - 0.12)**2
            if strength:
                yield ((x+t-1)/2, (y+z-1)/2), 1-corr, strength


def sparse_observations(anchors, codes, search, bits):
    offsets = np.arange(-search, search+1, dtype=np.int64)
    mask = np.uint64((1 << bits)-1)
    p = 0.23
    slope = np.log((1-p)/p)
    cutoff = bits * np.log(2*(1-p))
    for entry in anchors:
        x, y = int(entry["x"]), int(entry["y"])
        history = codes[y+offsets[:, None], x+offsets[None, :]] & mask
        errors = np.bitwise_count(history ^ entry["code"]).astype(np.float64)
        odds = cutoff - slope * errors
        likelihood = np.logaddexp(np.log(0.6), np.log(0.4) + odds)
        reliability = 1 / (1 + np.exp(-float(odds.max())))
        if reliability >= 0.4:
            yield (x, y), -likelihood, 0.12 * reliability


def local_posterior(surface, global_shift, search):
    """Use only the local component supported by the global estimate."""
    values = np.arange(-search, search+1, dtype=float)
    dy, dx = np.meshgrid(values, values, indexing="ij")
    dist2 = (dx-global_shift[0])**2 + (dy-global_shift[1])**2
    accepted = dist2 <= 3.25**2
    loss = surface[accepted]
    coordinates = np.column_stack((dx[accepted], dy[accepted]))
    contrast = float(np.quantile(loss, .85) - loss.min())
    if contrast <= 1e-7:
        return None
    energies = loss + contrast * 0.025 * dist2[accepted]
    p = np.exp(-6 * (energies-energies.min()) / contrast)
    p /= p.sum()
    center = p @ coordinates
    centered = coordinates - center
    covariance = (centered*p[:, None]).T @ centered + 0.20 * np.eye(2)
    precision = np.linalg.inv(covariance)
    return center, precision


def regularized_fit(observations, shift, shape):
    """Fit a low-dimensional field with direction-dependent local information."""
    if len(observations) < 4:
        return np.zeros((3, 2))
    height, width = shape
    residual = np.zeros((3, 2), dtype=np.float64)
    # Do not allow ambiguous individual matches to dominate a field.
    for _ in range(3):
        lhs = np.diag([0.30, 0.30, 0.55, 0.55, 0.55, 0.55])
        rhs = np.zeros(6)
        for (x, y), (motion, precision), confidence in observations:
            axis = np.array([1., 2*x/(width-1)-1, 2*y/(height-1)-1])
            target = motion - shift
            error = np.linalg.norm(axis @ residual - target)
            weight = confidence * min(1., 1.4 / max(float(error), 1e-6))
            projection = np.kron(axis[None, :], np.eye(2))
            lhs += weight * (projection.T @ precision @ projection)
            rhs += weight * (projection.T @ precision @ target)
        residual = np.linalg.solve(lhs, rhs).reshape(3, 2)
    worst = np.linalg.norm(np.abs(residual).sum(axis=0))
    return residual * min(1., 3.0 / max(float(worst), 1e-8))


def estimate_affine(packet, archive, search=8, *, sparse=True):
    shape, preview, anchors = decode_packet(packet)
    gray, codes = archive
    motion, _ = estimate(packet, archive, search=search, mode="region_hybrid" if sparse else "region",
                         robust="mixture", sparse_weight=0.25)
    observations = list(regional_observations(preview, gray, search))
    if sparse and len(anchors):
        observations += list(sparse_observations(anchors, codes, search, 32 if packet[:4] == INDEXED_MAGIC else 64))
    confirmed = []
    for point, surface, weight in observations:
        response = local_posterior(surface, motion, search)
        if response is not None:
            confirmed.append((point, response, weight))
    residual = regularized_fit(confirmed, np.asarray(motion), shape)
    return motion, residual


def gradient_signal(raster):
    x = cv2.Sobel(raster,cv2.CV_32F,1,0,ksize=3)
    y = cv2.Sobel(raster,cv2.CV_32F,0,1,ksize=3)
    length = cv2.magnitude(x,y)
    return np.log1p(length).astype(np.float32)


def estimate_ecc_affine(packet, archive, search=8, *, edges=False):
    """Run a bounded photometric affine registration on the decoded raster."""
    (h, w), preview, _ = decode_packet(packet)
    ph, pw = preview.shape[:2]
    translation, _ = estimate(packet, archive, search=search, mode="preview")
    before = cv2.resize(archive[0], (pw, ph), interpolation=cv2.INTER_AREA)
    after = luminance(preview)
    if edges:
        before = gradient_signal(before)
        after = gradient_signal(after)
    scale = np.array([w/pw, h/ph])
    initial = np.column_stack((np.eye(2), np.asarray(translation)/scale)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-6)

    def fallback():
        try:
            _, candidate = cv2.findTransformECC(after,before,initial.copy(),cv2.MOTION_TRANSLATION,criteria,None,3)
        except cv2.error:
            return translation,np.zeros((3,2))
        refined = candidate[:,2]*scale
        if np.isfinite(refined).all() and np.abs(refined).max() <= search+1:
            return tuple(refined),np.zeros((3,2))
        return translation,np.zeros((3,2))

    try:
        _, warp = cv2.findTransformECC(after, before, initial.copy(), cv2.MOTION_AFFINE, criteria, None, 3)
    except cv2.error:
        return fallback()
    linear = np.diag(scale) @ warp[:, :2] @ np.diag(1/scale) - np.eye(2)
    offset = warp[:, 2] * scale + linear @ ((1-scale)/2)
    midpoint = np.array([(w-1)/2, (h-1)/2])
    residual = np.stack([offset + linear @ midpoint - translation, linear[:,0]*midpoint[0], linear[:,1]*midpoint[1]])
    maximum = np.abs(residual[0]+translation) + np.abs(residual[1:]).sum(axis=0)
    if not np.isfinite(residual).all() or maximum.max() > search + 3:
        return fallback()
    return translation, residual


def sample_surface(surfaces, shifts, search):
    values = np.clip(shifts + search, 0, 2 * search - 1e-8)
    base = np.floor(values).astype(int)
    fx, fy = (values-base).T
    x, y = base.T
    k = np.arange(len(surfaces))
    return (surfaces[k,y,x]*(1-fx)*(1-fy) + surfaces[k,y,x+1]*fx*(1-fy)
            + surfaces[k,y+1,x]*(1-fx)*fy + surfaces[k,y+1,x+1]*fx*fy)


def motion_at(points, shape, translation, residual):
    height, width = shape
    axes = np.column_stack((np.ones(len(points)), 2*points[:,0]/(width-1)-1, 2*points[:,1]/(height-1)-1))
    return axes @ residual + translation


def correct_affine(image, translation, residual):
    height, width = image.shape[:2]
    ys, xs = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    basis_x, basis_y = 2*xs/(width-1)-1, 2*ys/(height-1)-1
    dx = translation[0] + residual[0,0] + residual[1,0]*basis_x + residual[2,0]*basis_y
    dy = translation[1] + residual[0,1] + residual[1,1]*basis_x + residual[2,1]*basis_y
    return cv2.remap(image, (xs+dx).astype(np.float32), (ys+dy).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
