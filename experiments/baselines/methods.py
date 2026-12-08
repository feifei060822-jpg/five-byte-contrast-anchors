"""Transport and ground-receiver alternatives, using the original packet framing."""

import io
import math
import sys
from pathlib import Path
import hashlib
import importlib
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
import json
from urllib.parse import urlparse
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
# Discover the repository's existing packet and ECC implementation after deployment
# in experiments/baselines. PYTHONPATH can also point to the same source tree.
for parent in HERE.parents:
    if (parent / "geometry_codec.py").is_file():
        sys.path.insert(0, str(parent))
        break
SETTINGS = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
from geometry_codec import ANCHOR, CRC, HEADER, decode_packet, encode_packet, luminance
from affine_alignment import estimate_ecc_affine, motion_at
from align import matched_preview_band

cv2.setNumThreads(1)


def search_size(rgb, codec, side, cap):
    image = Image.fromarray(rgb)
    if image.width != side:
        image = image.resize((side, side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()

    def encoded(q):
        buffer.seek(0)
        buffer.truncate()
        if codec == "AVIF":
            image.save(buffer, format="AVIF", quality=q, speed=6, codec="aom",
                       subsampling="4:2:0", max_threads=1)
        else:
            ratio = max(1.0, (3 * side * side) / q)
            image.save(buffer, format="JPEG2000", no_jp2=True, irreversible=True, mct=1,
                       quality_mode="rates", quality_layers=[ratio],
                       num_resolutions=min(6, int(math.log2(side)) + 1))
        return buffer.getvalue()

    # All trials are complete, independently decodable streams. An unsuccessful
    # smallest-quality trial triggers the public size fallback, never truncation.
    low, high = (0, 100) if codec == "AVIF" else (1, 3 * side * side)
    first = encoded(low)
    if len(first) > cap:
        return None
    best = first
    if codec == "J2K":
        high = min(high, max(cap * 3, 1024))
        while high < 3 * side * side and len(encoded(high)) <= cap:
            high = min(high * 2, 3 * side * side)
    while low <= high:
        q = (low + high) // 2
        trial = encoded(q)
        if len(trial) <= cap:
            best, low = trial, q + 1
        else:
            high = q - 1
    return best


def alternate_packet(rgb, codec, nominal_side, cap, cache=None):
    if codec not in {"J2K", "AVIF"}:
        raise ValueError(f"Unknown preview codec {codec}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] != rgb.shape[1]:
        raise ValueError("A square RGB raster is required by the frozen panels")
    if cache is None:
        cache = {}
    side = nominal_side or rgb.shape[1]
    for actual in sorted({8, 16, 32, 64, 96, 128, 256, side}, reverse=True):
        if actual > side:
            continue
        key = codec, actual
        if key not in cache:
            cache[key] = search_size(rgb, codec, actual, cap - HEADER.size - CRC.size)
        body = cache[key]
        if body is not None:
            pkt = encode_packet(rgb, cap, np.empty(0, dtype=ANCHOR), preview=body)
            shape, preview, _ = decode_packet(pkt)
            assert len(pkt) <= cap and len(pkt) == len(body) + 18
            assert tuple(shape) == rgb.shape[:2] and preview.shape[:2] == (actual, actual)
            return pkt
    raise ValueError("No valid codestream under the fixed packet cap")


def as_affine(field, shape):
    basis = np.array([[0., 0.], [shape[1]-1., 0.], [0., shape[0]-1.]])
    displaced = basis + motion_at(basis, shape, *field)
    return cv2.getAffineTransform(basis.astype(np.float32), displaced.astype(np.float32)).astype(float)


def ecc(packet, archive):
    return as_affine(estimate_ecc_affine(packet, (luminance(archive), None), 8), archive.shape[:2])


def project(points, transform):
    return points @ transform[:, :2].T + transform[:, 2]


def fit_or_fallback(source, target, shape, fallback):
    source = np.asarray(source, dtype=np.float64).reshape(-1,2)
    target = np.asarray(target, dtype=np.float64).reshape(-1,2)
    raw = len(source)
    keep = np.isfinite(target - source).all(axis=1) & (np.max(np.abs(target - source), axis=1) <= 16)
    source, target = source[keep], target[keep]
    state = {"raw": raw, "eligible": len(source), "inliers": 0, "fallback": True}
    if len(source) >= 6:
        cv2.setRNGSeed(7031)
        affine, inlier = cv2.estimateAffine2D(source, target, method=cv2.RANSAC,
            ransacReprojThreshold=2., maxIters=2000, confidence=.99, refineIters=10)
        if affine is not None and inlier is not None:
            state["inliers"] = int(inlier.sum())
            h, w = shape
            corners = np.array([[0., 0.], [w-1., 0.], [0., h-1.], [w-1., h-1.]])
            if state["inliers"] >= 6 and np.max(np.abs(project(corners, affine) - corners)) <= 11:
                state["fallback"] = False
                return affine, state
    return fallback, state


def fft_receiver(packet, archive, fallback):
    shape, preview, _ = decode_packet(packet)
    a, b, _ = matched_preview_band(preview, luminance(archive))
    h, w = shape
    wh, ww = h // 2, w // 2
    hann = cv2.createHanningWindow((ww, wh), cv2.CV_32F)
    starts, targets = [], []
    for y in np.linspace(0, h - wh, 3).astype(int):
        for x in np.linspace(0, w - ww, 3).astype(int):
            # phaseCorrelate may multiply input by the window in place.
            delta, response = cv2.phaseCorrelate(a[y:y+wh,x:x+ww].copy(), b[y:y+wh,x:x+ww].copy(), hann)
            if response > 0 and np.all(np.isfinite(delta)) and np.max(np.abs(delta)) <= 11:
                center = np.array([x + (ww-1)/2, y + (wh-1)/2])
                starts.append(center)
                targets.append(center + delta)
    return fit_or_fallback(starts, targets, shape, fallback)


class LearnedReceiver:
    """Inference with unmodified third-party modules and verified local weights."""

    def __init__(self, source_path, weights_path):
        import torch
        source_path = Path(source_path).resolve()
        weights_path = Path(weights_path).resolve()
        if (source_path / "lightglue" / "superpoint.py").is_file():
            source_path = source_path / "lightglue"
        settings = SETTINGS["lightglue"]
        for name, spec in settings["sources"].items():
            path = source_path / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
                raise ValueError(f"Upstream source digest differs for {name}")
        for name, spec in settings["weights"].items():
            path = weights_path / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
                raise ValueError(f"Upstream checkpoint digest differs for {name}")
        # Load the upstream modules in their own package namespace to preserve
        # relative imports while avoiding global framework configuration changes.
        package_name = "_remote_sensing_pinned_lightglue"
        package = module_from_spec(ModuleSpec(package_name, loader=None, is_package=True))
        package.__path__ = [str(source_path)]
        sys.modules[package_name] = package
        SuperPoint = importlib.import_module(package_name + ".superpoint").SuperPoint
        LightGlue = importlib.import_module(package_name + ".lightglue").LightGlue
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        def local_weight(url, **_):
            path = weights_path / Path(urlparse(url).path).name
            return torch.load(path, weights_only=True, map_location="cpu")
        with patch("torch.hub.load_state_dict_from_url", side_effect=local_weight):
            self.extractor = SuperPoint(max_num_keypoints=1024).eval().to(self.device)
            self.matcher = LightGlue(features="superpoint").eval().to(self.device)

    def features(self, image, size):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        mode = cv2.INTER_CUBIC if gray.shape[1] < size else cv2.INTER_AREA
        gray = cv2.resize(gray, (size, size), interpolation=mode)
        image_tensor = self.torch.from_numpy(gray).to(self.device).float()[None] / 255.
        with self.torch.inference_mode():
            return self.extractor.extract(image_tensor, resize=None)

    def source(self, packet, mode):
        shape, preview, _ = decode_packet(packet)
        ph = preview.shape[0]
        size = 512 if mode == "raw512" else max(128, min(512, ph * int(mode[-1])))
        return self.features(preview, size), size, ph, shape

    def fit(self, src, archive, mode, fallback):
        f0, size, ph, shape = src
        if mode != "raw512":
            archive = cv2.resize(archive, (ph, ph), interpolation=cv2.INTER_AREA)
        f1 = self.features(archive, size)
        if f0["keypoints"].shape[1] == 0 or f1["keypoints"].shape[1] == 0:
            return fit_or_fallback([], [], shape, fallback)
        with self.torch.inference_mode():
            matches = self.matcher({"image0": f0, "image1": f1})["matches"][0]
        p = f0["keypoints"][0][matches[:,0]].detach().cpu().numpy()
        q = f1["keypoints"][0][matches[:,1]].detach().cpu().numpy()
        scale = np.array([shape[1], shape[0]]) / size
        return fit_or_fallback((p + .5) * scale - .5, (q + .5) * scale - .5, shape, fallback)
