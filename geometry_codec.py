"""WebP previews and application frames for preview-indexed contrast anchors."""

from io import BytesIO
import struct
import zlib

import cv2
import numpy as np
from PIL import Image


HEADER = struct.Struct("<4sHHHI")


CRC = struct.Struct("<I")


ANCHOR = np.dtype([("x", "<u2"), ("y", "<u2"), ("code", "<u8")], align=False)


INDEXED_ANCHOR = np.dtype([("index", "u1"), ("code", "<u4")], align=False)


MAGIC = b"GAP1"


INDEXED_MAGIC = b"GAP2"


CALIBRATED_MAGIC = b"GAP3"


INDEXED_FORMATS = (INDEXED_MAGIC, CALIBRATED_MAGIC)


OFFSETS = tuple(
    (radius * dx, radius * dy)
    for radius in (1, 2, 4)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if (dx, dy) != (0, 0)
)


def luminance(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def implied_coordinates(preview, shape):
    """Recover a common ordered dictionary of native coordinates from the preview."""
    ph, pw = preview.shape[:2]
    h, w = shape
    score = cv2.cornerMinEigenVal(luminance(preview) / 255.0, 3)
    ny, nx = min(12, ph // 2), min(12, pw // 2)
    ys = np.linspace(0, ph, ny + 1).round().astype(int)
    xs = np.linspace(0, pw, nx + 1).round().astype(int)
    points = []
    for y, z in zip(ys[:-1], ys[1:], strict=True):
        for x, t in zip(xs[:-1], xs[1:], strict=True):
            patch = score[y:z, x:t]
            yi, xi = np.unravel_index(np.argmax(patch), patch.shape)
            yy = int(np.clip(round((y + yi + 0.5)*h/ph - 0.5), 28, h-29))
            xx = int(np.clip(round((x + xi + 0.5)*w/pw - 0.5), 28, w-29))
            points.append((xx, yy))
    return np.array(list(dict.fromkeys(points)), dtype=np.int64)


def ambiguity_weights(preview, shape):
    """Weight shifts by how little they change the decoded preview."""
    with Image.open(BytesIO(preview)) as frame:
        image = np.array(frame.convert("RGB"))
    h, w = shape
    raster = cv2.resize(luminance(image), (w, h), interpolation=cv2.INTER_LINEAR)
    cutoff = max(2.0, min(h / image.shape[0], w / image.shape[1]))
    raster -= cv2.GaussianBlur(raster, (0, 0), cutoff)
    y0 = x0 = 4
    base = np.ascontiguousarray(raster[y0:h-y0, x0:w-x0])
    similarity = cv2.matchTemplate(raster, base, cv2.TM_CCOEFF_NORMED)
    loss = np.array([max(0.0, 1.0-float(similarity[y0+dy, x0+dx])) for dx, dy in OFFSETS],
                    dtype=np.float32)
    # All nearby false shifts remain covered, with higher weight for ambiguous ones.
    weight = 0.025 + np.exp(-loss / 0.12)
    return weight / weight.mean()


def webp(frame, quality):
    buffer = BytesIO()
    frame.save(buffer, format="WEBP", quality=quality, method=2)
    return buffer.getvalue()


def webp_at_limit(frame, maximum, smallest):
    if len(smallest) > maximum:
        raise ValueError("The requested preview dimensions cannot fit the budget")
    preview = smallest
    low, high = 13, 87
    while low <= high:
        quality = (low + high) // 2
        trial = webp(frame, quality)
        if len(trial) <= maximum:
            low, preview = quality + 1, trial
        else:
            high = quality - 1
    return preview


def candidate_previews(rgb, maximum):
    """Yield feasible preview sizes in decreasing order of resolution."""
    height, width = rgb.shape[:2]
    original = Image.fromarray(rgb)
    for scale in (1.0, 0.7071, 0.5, 0.3536, 0.25, 0.1768, 0.125, 0.0884, 0.0625, 0.0442, 0.03125):
        size = max(8, round(width * scale)), max(8, round(height * scale))
        frame = original.resize(size, Image.Resampling.LANCZOS) if size != original.size else original
        smallest = webp(frame, 12)
        if len(smallest) <= maximum:
            yield webp_at_limit(frame, maximum, smallest)


def encode_preview(rgb, maximum):
    first = next(candidate_previews(rgb, maximum), None)
    if first is None:
        raise ValueError(f"No tested WebP preview fits {maximum} bytes for array {rgb.shape}")
    return first


def encode_packet(rgb, budget, anchors, *, preview=None):
    height, width = rgb.shape[:2]
    anchors = np.asarray(anchors, dtype=ANCHOR)
    limit = budget - HEADER.size - CRC.size - anchors.nbytes
    if preview is None:
        preview = encode_preview(rgb, limit)
    if len(preview) > limit:
        raise ValueError("Application packet does not fit the byte budget")
    header = HEADER.pack(MAGIC, width, height, len(anchors), len(preview))
    payload = header + anchors.tobytes() + preview
    return payload + CRC.pack(zlib.crc32(payload))


def encode_indexed_packet(rgb, budget, preview, anchors, coordinates, *, magic=INDEXED_MAGIC):
    height, width = rgb.shape[:2]
    index = {tuple(c): i for i, c in enumerate(coordinates.tolist())}
    payload = np.empty(len(anchors), dtype=INDEXED_ANCHOR)
    payload["index"] = [index[(int(a["x"]), int(a["y"]))] for a in anchors]
    payload["code"] = anchors["code"]
    if magic not in INDEXED_FORMATS:
        raise ValueError("Invalid indexed packet format")
    packet = HEADER.pack(magic, width, height, len(payload), len(preview)) + payload.tobytes() + preview
    packet += CRC.pack(zlib.crc32(packet))
    if len(packet) > budget:
        raise ValueError("Indexed frame exceeds its byte budget")
    return packet


def decode_packet(packet):
    magic, width, height, count, preview_length = HEADER.unpack_from(packet)
    dtype = INDEXED_ANCHOR if magic in INDEXED_FORMATS else ANCHOR
    preview_start = HEADER.size + count * dtype.itemsize
    if (magic not in (MAGIC, *INDEXED_FORMATS) or len(packet) != preview_start + preview_length + CRC.size
            or CRC.unpack(packet[-CRC.size:])[0] != zlib.crc32(packet[:-CRC.size])):
        raise ValueError("Invalid packet length, type, or checksum")
    with Image.open(BytesIO(packet[preview_start:-CRC.size])) as frame:
        preview = np.array(frame.convert("RGB"))
    records = np.frombuffer(packet, dtype=dtype, offset=HEADER.size, count=count)
    if magic in INDEXED_FORMATS:
        positions = implied_coordinates(preview, (height, width))
        if len(np.unique(records["index"])) != count or np.any(records["index"] >= len(positions)):
            raise ValueError("Invalid index in the preview-conditioned coordinate dictionary")
        anchors = np.empty(count, dtype=ANCHOR)
        anchors["code"] = records["code"]
        anchors["x"], anchors["y"] = positions[records["index"]].T
    else:
        anchors = records
    if np.any(anchors["x"] >= width) or np.any(anchors["y"] >= height):
        raise ValueError("Encoded coordinate lies outside the scene")
    return (height, width), preview, anchors


def reserve_at_preview_resolution(rgb, budget, packet, fraction=0.06, record_bytes=ANCHOR.itemsize):
    """Reserve anchor bytes within the resolution already bought by the preview."""
    _, preview, anchors = decode_packet(packet)
    if len(anchors) or not 0 < fraction < 1:
        raise ValueError("The input must be a preview-only packet")
    height, width = preview.shape[:2]
    frame = Image.fromarray(rgb).resize((width, height), Image.Resampling.LANCZOS)
    low = webp(frame, 12)
    requested = min(24, int(fraction * budget) // record_bytes)
    capacity = (budget - HEADER.size - CRC.size - len(low)) // record_bytes
    count = max(0, min(requested, capacity))
    if count == 0:
        return 0, packet[HEADER.size:-CRC.size]
    limit = budget - HEADER.size - CRC.size - count * record_bytes
    return count, webp_at_limit(frame, limit, low)
