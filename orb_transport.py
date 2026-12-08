"""Same-cap upright ORB and same-frame 32-bit ORB prefix controls."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import zlib

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize

from affine_alignment import motion_at
from benchmark_geometry import CANDIDATES, CONDITIONS, MARGIN, SEARCH, field, warp_parameters
import calibrated_witness as witness
from geometry_codec import (
    ANCHOR, CALIBRATED_MAGIC, CRC, HEADER, ambiguity_weights, decode_packet,
    encode_indexed_packet, encode_packet, encode_preview, implied_coordinates,
)


PROJECT = Path(__file__).resolve().parent
PATTERN = PROJECT / "orb_pattern_31.json"
BANK = PROJECT / "contrast_bank.json"


CAP = 589


SIZE = (512, 512)


AFFINES = (3, 4)


MATCHED = ("orb32_matched", .075, 1.)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_pattern():
    source = load_json(PATTERN)
    offsets = np.asarray(source["pattern_xy_pairs"], dtype=np.int32).reshape(256, 2, 2)
    if cv2.__version__ != source["opencv_version"]:
        raise ValueError("Use the OpenCV release against which the ORB bits were verified")
    return offsets


def luminance(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def smooth(gray):
    kernel = cv2.getGaussianKernel(7, 2, cv2.CV_32F)
    return cv2.sepFilter2D(gray, -1, kernel, kernel, borderType=cv2.BORDER_REFLECT_101)


def contrasts(gray, positions, offsets, *, derivatives=False):
    """ORB compares the second sample minus the first, in its original bit order."""
    if np.issubdtype(positions.dtype, np.integer):
        sample = positions[:, None, None, :] + offsets
        values = gray[sample[..., 1], sample[..., 0]].astype(np.float32)
        return values[..., 1] - values[..., 0]
    sample = positions[:, None, None, :] + offsets
    x, y = np.moveaxis(sample, -1, 0)
    ix, iy = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    ax, ay = x - ix, y - iy
    s00 = gray[iy, ix].astype(np.float64)
    s01, s10, s11 = gray[iy, ix + 1], gray[iy + 1, ix], gray[iy + 1, ix + 1]
    top, bottom = s00 + ax * (s01 - s00), s10 + ax * (s11.astype(float) - s10)
    values = top + ay * (bottom - top)
    difference = values[..., 1] - values[..., 0]
    if not derivatives:
        return difference
    dx = (1 - ay) * (s01 - s00) + ay * (s11.astype(float) - s10)
    dy = bottom - top
    return difference, dx[..., 1] - dx[..., 0], dy[..., 1] - dy[..., 0]


def native_sites(gray):
    valid = np.zeros_like(gray)
    valid[28:-28, 28:-28] = 1
    corners = cv2.goodFeaturesToTrack(gray, 144, .002, 5, mask=valid, blockSize=5)
    if corners is None:
        return np.empty((0, 2), dtype=np.int32)
    return np.rint(corners.reshape(-1, 2)).astype(np.int32)


def check_orb(gray, offsets, sites, bit_words, n_bytes=32):
    if not len(sites):
        return
    orb = cv2.ORB_create(nlevels=1, WTA_K=2, edgeThreshold=20, patchSize=31)
    keypoints = [cv2.KeyPoint(float(x), float(y), 31, 0) for x, y in sites]
    _, reference = orb.compute(gray, keypoints)
    expected = np.packbits(bit_words, axis=1, bitorder="little")
    if len(offsets) != 8 * n_bytes or not np.array_equal(expected, reference[:, :n_bytes]):
        raise ValueError("Serialized bits differ from the reference OpenCV ORB descriptor")


def archive_control(current):
    return np.clip(255 * (current.astype(np.float32) / 255) ** 1.22 + 12, 0, 255).astype(np.uint8)


def warp(archive, matrix):
    return cv2.warpAffine(archive, matrix, SIZE[::-1], flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def pack_explicit(sites, bits, preview):
    words = np.packbits(bits, axis=1, bitorder="little")
    packed = sum((int(x) + 512 * int(y)) << (18 * i) for i, (x, y) in enumerate(sites))
    locations = packed.to_bytes((18 * len(sites) + 7) // 8, "little")
    body = HEADER.pack(b"ORB1", 512, 512, len(sites), len(preview)) + locations + words.tobytes() + preview
    if len(body) + CRC.size > CAP:
        raise ValueError("An ORB frame exceeds the byte cap")
    return body + CRC.pack(zlib.crc32(body))


def decode_explicit(packet):
    magic, w, h, count, length = HEADER.unpack_from(packet)
    words_start = HEADER.size + (18 * count + 7) // 8
    end = words_start + count * 32
    if (magic, w, h) != (b"ORB1", 512, 512) or len(packet) != end + length + CRC.size:
        raise ValueError("Malformed ORB frame")
    if CRC.unpack(packet[-CRC.size:])[0] != zlib.crc32(packet[:-CRC.size]):
        raise ValueError("Invalid ORB frame checksum")
    words = np.frombuffer(packet[words_start:end], dtype=np.uint8).reshape(count, 32)
    packed = int.from_bytes(packet[HEADER.size:words_start], "little")
    coords = np.fromiter(((packed >> (18 * i)) & ((1 << 18) - 1) for i in range(count)), dtype=np.int32)
    if packed >> (18 * count) or len(np.unique(coords)) != count:
        raise ValueError("Invalid native positions in the ORB frame")
    return (np.column_stack((coords % 512, coords // 512)),
            np.unpackbits(words, axis=1, bitorder="little"), packet[end:-CRC.size])


def explicit_frame(current, gray, prepared, sites, costs, offsets, specification):
    _, share, power = specification
    count = min(len(sites), (8 * int(share * CAP)) // (256 + 18))
    reserved = 32 * count + (18 * count + 7) // 8
    preview = encode_preview(current, CAP - HEADER.size - CRC.size - reserved)
    if count:
        rival = witness.RIVAL
        directions = np.einsum("ki,kj,k->kij", rival, rival, np.linalg.norm(rival, axis=1) ** -3)
        weights = ambiguity_weights(preview, SIZE)
        information = np.einsum("nk,k,kij->nij", -np.expm1(-power * costs), weights, directions)
        selected = sites[witness.selected_ids(information, sites, SIZE, count)]
    else:
        selected = sites[:0]
    bits = contrasts(prepared, selected, offsets) > 0
    check_orb(gray, offsets, selected, bits)
    data = pack_explicit(selected, bits, preview)
    decoded_sites, decoded_bits, decoded_preview = decode_explicit(data)
    if (not np.array_equal(selected, decoded_sites)
            or not np.array_equal(bits, decoded_bits) or preview != decoded_preview):
        raise ValueError("ORB frame did not round trip")
    return data, decoded_preview, decoded_sites, decoded_bits


def matched_frame(current, gray, prepared, head, offsets, bank):
    original = witness.make_packet(current, CAP, head, bank, share=MATCHED[1])
    shape, preview, records = decode_packet(original)
    sites = np.column_stack((records["x"], records["y"])).astype(np.int32)
    bits = contrasts(prepared, sites, offsets[:32]) > 0
    check_orb(gray, offsets[:32], sites, bits, n_bytes=4)
    words = np.packbits(bits, axis=1, bitorder="little")
    replacement = records.copy()
    replacement["code"] = np.frombuffer(words.tobytes(), dtype="<u4")
    preview_bytes = original[HEADER.size + 5 * len(records):-CRC.size]
    frame = encode_indexed_packet(current, CAP, preview_bytes, replacement,
                                  implied_coordinates(preview, shape), magic=CALIBRATED_MAGIC)
    _, parsed_preview, parsed_records = decode_packet(frame)
    if (len(frame) != len(original) or not np.array_equal(parsed_preview, preview)
            or not np.array_equal(parsed_records, replacement)):
        raise ValueError("The compact ORB arm must hold sites and preview fixed")
    bits = ((parsed_records["code"][:, None] >> np.arange(32, dtype=np.uint64)) & 1).astype(np.uint8)
    return frame, preview_bytes, sites, bits


def local_evidence(gray, positions, bits, offsets, flips, power):
    search = np.arange(-SEARCH, SEARCH + 1)
    yy, xx = np.meshgrid(search, search, indexing="ij")
    samples = (positions[:, None, :] + np.column_stack((xx.ravel(), yy.ravel()))).reshape(-1, 2)
    observed = contrasts(gray, samples, offsets).reshape(len(positions), xx.size, bits.shape[1])
    mismatch = (observed > 0) != bits[:, None, :]
    odds = np.where(mismatch, np.log(2 * flips), np.log(2 * (1 - flips)))
    contrast_weight = np.minimum(1, np.abs(observed) / 8)
    joint = power * np.sum(odds * contrast_weight, axis=2)
    evidence = np.logaddexp(np.log(.65), np.log(.35) + joint).reshape(len(positions), *xx.shape)
    return [(tuple(point), -surface, min(1., float(surface.max()) / 3))
            for point, surface in zip(positions, evidence, strict=True) if surface.max() > .35]


def refine(gray, positions, bits, offsets, flips, power, initial):
    """Apply the same gated, bounded refinement to the ORB sample pairs."""
    if len(positions) < 4:
        return initial
    shift, residual = initial
    base_field = motion_at(positions, SIZE, np.asarray(shift), residual)
    if np.max(np.abs(base_field)) >= SEARCH - 1.25:
        return initial
    initial_points = positions + base_field
    design = np.column_stack((np.ones(len(positions)), 2 * positions / 511 - 1))
    signs = (2 * bits.astype(float) - 1) * (1 - 2 * flips)
    precision = np.array([.16, .16, .32, .32, .32, .32])

    def objective(update):
        values, dx, dy = contrasts(gray, initial_points + design @ update.reshape(3, 2),
                                   offsets, derivatives=True)
        smooth_sign = np.tanh(values / 2.75)
        ratio = 1 + signs * smooth_sign
        joint = power * np.log(ratio).sum(axis=1)
        mix = np.logaddexp(np.log(.65), np.log(.35) + joint)
        posterior = np.exp(np.log(.35) + joint - mix)
        scale = power * signs * (1 - smooth_sign ** 2) / (2.75 * ratio)
        derivatives = np.column_stack(((scale * dx).sum(axis=1), (scale * dy).sum(axis=1)))
        derivative = -(design.T @ (derivatives * posterior[:, None]) / len(positions)).ravel()
        return .5 * np.dot(precision * update, update) - mix.mean(), precision * update + derivative

    zero = np.zeros(6)
    value, gradient = objective(zero)
    if value > -.15 or np.linalg.norm(gradient) < 1e-3:
        return initial
    optimum = minimize(objective, zero, jac=True, method="L-BFGS-B",
                       bounds=[(-.75, .75)] * 2 + [(-.30, .30)] * 4, options={"maxiter": 16})
    if not np.isfinite(optimum.fun) or optimum.fun > value:
        return initial
    return shift, residual + optimum.x.reshape(3, 2)


def run_pair(pair, specifications, flips):
    _, current, _ = pair.read()
    if current.shape[:2] != SIZE:
        raise ValueError("The fixed-width coordinate record assumes a 512-pixel tile")
    offsets = load_pattern()
    bank = witness.WitnessBank.load(BANK)
    gray = luminance(current)
    prepared = smooth(gray)
    sites = native_sites(gray)
    center = contrasts(prepared, sites, offsets)
    shifted = (sites[:, None, :] + witness.RIVAL).reshape(-1, 2)
    rival = contrasts(prepared, shifted, offsets).reshape(len(sites), len(witness.RIVAL), 256)
    bit_weights = -np.log(2 * np.sqrt(flips * (1 - flips)))
    costs = np.einsum("nkb,nb,b->nk", (rival > 0) != (center[:, None, :] > 0),
                      np.minimum(1, np.abs(center) / 8), bit_weights)
    head = encode_packet(current, CAP, np.empty(0, dtype=ANCHOR))
    sender = []
    for spec in specifications:
        mode = spec[0]
        if mode == "orb256_xy":
            data, preview, positions, bits = explicit_frame(current, gray, prepared, sites, costs, offsets, spec)
        else:
            data, preview, positions, bits = matched_frame(current, gray, prepared, head, offsets, bank)
        preview_frame = encode_packet(current, CAP, np.empty(0, dtype=ANCHOR), preview=preview)
        with Image.open(BytesIO(preview)) as image:
            dimensions = image.size
        sender.append((spec, data, preview_frame, positions, bits, dimensions, len(preview)))
    base = archive_control(current)
    axis = np.linspace(MARGIN, SIZE[0] - MARGIN - 1, 19)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel()))
    rows = []
    for condition in AFFINES:
        deformation = CONDITIONS[condition]
        matrix = warp_parameters(SIZE, *deformation)
        simulated = warp(base, matrix)
        archive = (witness.luminance(simulated), None)
        archive_smooth = smooth(luminance(simulated))
        truth = points @ matrix[:, :2].T + matrix[:, 2] - points
        candidates_cache = {}
        for spec, data, preview_frame, positions, bits, dimensions, preview_bytes in sender:
            name, share, power = spec
            for_archive = offsets[:bits.shape[1]], flips[:bits.shape[1]]
            supports = local_evidence(archive_smooth, positions, bits, *for_archive, power)
            if preview_frame not in candidates_cache:
                candidates_cache[preview_frame] = tuple(field(k, preview_frame, archive)
                                                        for k in CANDIDATES)
            candidates = candidates_cache[preview_frame]
            with patch.object(witness, "observations", return_value=supports):
                discrete = witness.estimate_field(preview_frame, archive[0], None, None, SEARCH, candidates)
            shift, residual = refine(archive_smooth, positions, bits, *for_archive, power, discrete)
            flow = motion_at(points, SIZE, np.asarray(shift), residual)
            rows.append(dict(scene=pair.id, group=pair.group, condition=condition, method=name,
                             share=share, likelihood_power=power, bytes=len(data), preview_bytes=preview_bytes,
                             preview_w=dimensions[0], preview_h=dimensions[1], records=len(positions),
                             supported=len(supports), packet_sha256=hashlib.sha256(data).hexdigest(),
                             epe_px=float(np.linalg.norm(flow - truth, axis=1).mean())))
    return rows
