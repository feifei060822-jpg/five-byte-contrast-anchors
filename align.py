"""Estimate translation from received bytes and the independently stored image."""

import cv2
import numpy as np

from geometry_codec import INDEXED_MAGIC, decode_packet, luminance


def matched_preview_band(preview, history):
    ph, pw = preview.shape[:2]
    h, w = history.shape
    sigma = max(0.65, min(h / ph, w / pw) * 0.55)
    sampled = cv2.GaussianBlur(history, (0, 0), sigma)
    reference = cv2.resize(luminance(preview), (w, h), interpolation=cv2.INTER_LINEAR)
    highpass = max(2.0, 2.5 * sigma)
    sampled -= cv2.GaussianBlur(sampled, (0, 0), highpass)
    reference -= cv2.GaussianBlur(reference, (0, 0), highpass)
    return reference, sampled, sigma


def preview_cost(preview, history, search):
    """Search bounded native-pixel translations with band-matched correlation."""
    reference, sampled, sigma = matched_preview_band(preview, history)
    h, w = reference.shape
    margin = search + max(4, round(2 * sigma))
    template = np.ascontiguousarray(reference[margin:h-margin, margin:w-margin])
    domain = np.ascontiguousarray(sampled[margin-search:h-margin+search, margin-search:w-margin+search])
    values = cv2.matchTemplate(domain, template, cv2.TM_CCOEFF_NORMED)
    if values.shape != (2 * search + 1, 2 * search + 1):
        raise ValueError("Invalid registration window")
    return 1.0 - values


def regional_cost(preview, history, search):
    """Pool bounded translation evidence while suppressing mismatched regions."""
    reference, sampled, sigma = matched_preview_band(preview, history)
    h, w = reference.shape
    margin = search + max(4, round(2 * sigma))
    ys = np.linspace(margin, h-margin, 5).round().astype(int)
    xs = np.linspace(margin, w-margin, 5).round().astype(int)
    pooled = np.zeros((2*search+1, 2*search+1), dtype=np.float64)
    weight = 0.0
    for y, z in zip(ys[:-1], ys[1:], strict=True):
        for x, t in zip(xs[:-1], xs[1:], strict=True):
            template = np.ascontiguousarray(reference[y:z, x:t])
            patch = np.ascontiguousarray(sampled[y-search:z+search, x-search:t+search])
            if template.std() < 0.7 or patch.std() < 0.7:
                continue
            rho = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
            peak = float(rho.max())
            advantage = peak - rho
            strength = max(0.0, peak - 0.15)**2 * min(1.0, float(np.median(advantage))/0.05)
            pooled += strength * np.minimum(advantage, 0.16)
            weight += strength
    dense = preview_cost(preview, history, search)
    if weight <= 1e-8:
        return dense
    return _normalized(pooled / weight) + 0.18 * _normalized(dense)


def anchor_cost(anchors, archive_codes, search, *, robust, bits=64):
    delta = np.arange(-search, search + 1, dtype=np.int64)
    dy, dx = np.meshgrid(delta, delta, indexing="ij")
    y = anchors["y"].astype(np.int64)[:, None] + dy.ravel()
    x = anchors["x"].astype(np.int64)[:, None] + dx.ravel()
    if (x.min() < 0 or y.min() < 0 or x.max() >= archive_codes.shape[1]
            or y.max() >= archive_codes.shape[0]):
        raise ValueError("Anchor search reaches beyond the archive")
    mask = np.uint64((1 << bits) - 1)
    residual = np.bitwise_count((archive_codes[y, x] & mask) ^ anchors["code"][:, None]).astype(np.float32)
    if robust == "mixture":
        p = 0.23
        prior = 0.4
        logodds = bits * np.log(2 * (1-p)) + residual * np.log(p / (1-p))
        residual = -np.logaddexp(np.log1p(-prior), np.log(prior) + logodds)
    elif robust:
        residual -= residual.min(axis=1, keepdims=True)
        residual = np.minimum(residual, 12.0)
    return residual.mean(axis=0).reshape(dy.shape)


def _normalized(cost):
    lo, hi = np.quantile(cost, [0.03, 0.80])
    return (cost - cost.min()) / max(float(hi - lo), 1e-7)


def displacement(cost, search, *, correction=True):
    """Choose the lowest cost shift and interpolate around an interior peak."""
    if not correction:
        return (0.0, 0.0)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    value = cost[i, j]

    def refine(before, after):
        curvature = before - 2 * value + after
        return float(np.clip((before - after) / (2 * curvature), -0.5, 0.5)) if curvature > 1e-8 else 0.0

    xpart = refine(cost[i, j-1], cost[i, j+1]) if 0 < j < cost.shape[1]-1 else 0.0
    ypart = refine(cost[i-1, j], cost[i+1, j]) if 0 < i < cost.shape[0]-1 else 0.0
    return (float(j-search) + xpart, float(i-search) + ypart)


def estimate(packet, archive, search=8, *, mode="hybrid", robust=True, preview_scan=None,
             sparse_weight=None):
    shape, preview, anchors = decode_packet(packet)
    gray, codes = archive
    if gray.shape != shape:
        raise ValueError("Public image raster and archive shape differ")
    if mode == "identity":
        return (0.0, 0.0), preview
    if mode == "phase":
        ph, pw = preview.shape[:2]
        before = cv2.resize(gray, (pw, ph), interpolation=cv2.INTER_AREA)
        after = luminance(preview)
        window = cv2.createHanningWindow((pw, ph), cv2.CV_32F)
        (x, y), _ = cv2.phaseCorrelate(after, before, window)
        shift = (x*shape[1]/pw, y*shape[0]/ph)
        shift = tuple(float(np.clip(v, -search, search)) for v in shift)
        return shift, preview
    if mode == "ecc":
        ph, pw = preview.shape[:2]
        before = cv2.resize(gray, (pw, ph), interpolation=cv2.INTER_AREA)
        after = luminance(preview)
        dense = preview_cost(preview, gray, search)
        x, y = displacement(dense, search)
        initial = np.array([[1, 0, x * pw / shape[1]], [0, 1, y * ph / shape[0]]], dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-6)
        try:
            _, matrix = cv2.findTransformECC(after, before, initial, cv2.MOTION_TRANSLATION, criteria,
                                             None, 3)
        except cv2.error:
            return (x, y), preview
        candidate = (matrix[0, 2] * shape[1] / pw, matrix[1, 2] * shape[0] / ph)
        return (tuple(float(v) for v in candidate) if max(map(abs, candidate)) <= search else (x, y)), preview
    if mode not in ("preview", "region", "region_hybrid", "hybrid", "anchors"):
        raise ValueError(f"Unknown registration mode {mode}")
    surface = regional_cost if mode.startswith("region") else preview_cost
    dense = preview_scan if preview_scan is not None else surface(preview, gray, search)
    if mode in ("preview", "region") or not len(anchors):
        cost = _normalized(dense)
    else:
        bits = 32 if packet[:4] == INDEXED_MAGIC else 64
        sparse = _normalized(anchor_cost(anchors, codes, search, robust=robust, bits=bits))
        if mode == "anchors":
            cost = sparse
        elif sparse_weight is None:
            cost = sparse + 0.45 * _normalized(dense)
        else:
            cost = _normalized(dense) + sparse_weight * sparse
    location = np.arange(-search, search+1)
    # A small displacement prior resolves flat or very weak matches.
    cost = cost + 0.012 * np.hypot(location[:, None], location[None, :])
    return displacement(cost, search), preview
