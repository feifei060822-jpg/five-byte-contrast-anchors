"""Encode five-byte anchors and replay the controlled low-rate benchmark."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from affine_alignment import motion_at
from benchmark_geometry import CANDIDATES, CONDITIONS, MARGIN, SEARCH, field, warp_parameters
import calibrated_witness as witness
from geometry_codec import ANCHOR, HEADER, decode_packet, encode_packet, luminance
from verify_evidence import PROPOSED, ROOT, load_evidence, numeric_report, read_json, require, sha256


def encode(current, budget, bank):
    """Return the indexed frame and the full-budget preview-only control."""
    preview = encode_packet(current, budget, np.empty(0, dtype=ANCHOR))
    return witness.make_packet(current, budget, preview, bank, share=.075), preview


def receiver_maps(frame, archive_rgb, bank):
    """Estimate current-to-archive motion, including both same-frame controls."""
    gray = luminance(archive_rgb)
    archive = (gray, None)
    candidates = tuple(field(name, frame, archive) for name in CANDIDATES)
    filters = witness.prepare(archive_rgb)
    disabled = witness.estimate_field(frame, gray, filters, bank, SEARCH, candidates, sparse=False)
    discrete = witness.estimate_field(frame, gray, filters, bank, SEARCH, candidates)
    refined = witness.refine_from_measurements(frame, filters, bank, discrete, SEARCH)
    return {PROPOSED: refined, "calibrated": discrete, "calibrated_no_witness": disabled}


def allocation(packet):
    _, _, _, records, preview_bytes = HEADER.unpack_from(packet)
    _, preview, _ = decode_packet(packet)
    height, width = preview.shape[:2]
    return {"bytes": len(packet), "preview_bytes": preview_bytes,
            "preview_w": width, "preview_h": height, "records": records}


def known_geometry(current, spec, bank):
    frame, preview = encode(current, spec["cap_bytes"], bank)
    indexed_allocation = allocation(frame)
    preview_allocation = allocation(preview)
    h, w = current.shape[:2]
    yy, xx = np.meshgrid(np.linspace(MARGIN, h - MARGIN - 1, 19),
                         np.linspace(MARGIN, w - MARGIN - 1, 19), indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel()))
    archive_base = np.clip(255 * (current.astype(np.float32) / 255) ** 1.22 + 12., 0, 255).astype(np.uint8)
    for kind in (0, 3, 4):
        condition = CONDITIONS[kind]
        transform = warp_parameters((h, w), *condition)
        archive = (cv2.warpAffine(archive_base, transform, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101) if kind else archive_base)
        maps = receiver_maps(frame, archive, bank)
        maps["preview_ecc_affine"] = field("preview_ecc_affine", preview, (luminance(archive), None))
        truth = points @ transform[:, :2].T + transform[:, 2] - points
        for method, (shift, residual) in maps.items():
            flow = motion_at(points, (h, w), np.asarray(shift), residual)
            error = np.linalg.norm(flow - truth, axis=1).mean()
            transport = preview_allocation if method == "preview_ecc_affine" else indexed_allocation
            yield {"condition": kind, "method": method, "epe_px": float(error), **transport}


@dataclass(frozen=True)
class CurrentImage:
    id: str
    group: str
    rgb: np.ndarray

    def read(self):
        return None, self.rgb, None


def orb_geometry(current, scene):
    from orb_transport import run_pair

    frozen = read_json(ROOT / "orb_calibration.json")
    return run_pair(CurrentImage(scene, "", current), frozen["selected"], np.asarray(frozen["bit_flip_rates"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fotbcd", "s2looking"), required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing after/ or Image2/")
    cohort = parser.add_mutually_exclusive_group(required=True)
    cohort.add_argument("--scene", action="append", help="Provider image ID. Repeat for several scenes.")
    cohort.add_argument("--all", action="store_true", help="Repeat every scene in the frozen benchmark.")
    parser.add_argument("--orb", action="store_true", help="Also repeat the FOTBCD ORB comparisons.")
    parser.add_argument("--tolerance-px", type=float, default=.001, help="EPE tolerance for selected-scene replays.")
    args = parser.parse_args()
    if args.orb and args.dataset != "fotbcd":
        parser.error("The ORB contrast is available on FOTBCD.")
    if not np.isfinite(args.tolerance_px) or args.tolerance_px < 0:
        parser.error("The EPE tolerance must be finite and nonnegative.")
    cv2.setNumThreads(1)
    manifests, evidence = load_evidence()
    spec = manifests["datasets"][args.dataset]
    panel = evidence[args.dataset]
    bank = witness.WitnessBank.load(ROOT / "contrast_bank.json")
    selection = list(spec["scenes"]) if args.all else args.scene
    missing = set(selection) - spec["scenes"].keys()
    if missing:
        parser.error(f"Scene IDs absent from the frozen benchmark: {', '.join(sorted(missing))}")
    max_difference = 0.
    replayed = {}
    for i, scene in enumerate(selection, start=1):
        path = args.data_root / spec["image_subdirectory"] / f"{scene}.png"
        require(sha256(path) == spec["scenes"][scene], f"Input SHA-256 differs for scene {scene}")
        with Image.open(path) as img:
            current = np.array(img.convert("RGB"), dtype=np.uint8)
        require(current.shape == (spec["side"], spec["side"], 3), f"Unexpected image dimensions for {scene}")
        rows = list(known_geometry(current, spec, bank))
        if args.orb:
            rows.extend(orb_geometry(current, scene))
        for row in rows:
            method, kind = row["method"], row["condition"]
            saved = panel[scene, method, kind]
            context = f"{args.dataset}/{scene} condition {kind} {method}"
            for key in ("bytes", "preview_bytes", "preview_w", "preview_h", "records"):
                require(row[key] == int(saved[key]), f"{context}: {key} differs")
            if "packet_sha256" in row:
                require(row["packet_sha256"] == saved["packet_sha256"], f"{context}: ORB frame hash differs")
            delta = abs(row["epe_px"] - float(saved["epe_px"]))
            require(np.isfinite(delta), f"{context}: Nonfinite case error")
            max_difference = max(max_difference, delta)
            if args.all:
                replayed[scene, method, kind] = {**saved, "epe_px": row["epe_px"]}
            else:
                require(delta <= args.tolerance_px, f"{context}: EPE differs by {delta:.6g} px")
                print(f"{context}: {row['bytes']} B, EPE {row['epe_px']:.6f} px")
        if args.all and i % 50 == 0:
            print(f"Replayed {i}/{len(selection)} scenes", flush=True)
    if args.all:
        numeric_report(args.dataset, replayed, spec, manifests["bootstrap"], include_orb=args.orb,
                       point_tolerance=.005, interval_tolerance=.01)
    print(f"Verified {len(selection)} scene(s); largest per-case EPE difference {max_difference:.6g} px.")


if __name__ == "__main__":
    main()
