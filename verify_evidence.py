"""Recompute the paper's controlled geometry contrasts from frozen case records."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PROPOSED = "calibrated_refine"
GEOMETRY_METHODS = (PROPOSED, "preview_ecc_affine", "calibrated_no_witness", "calibrated")
ORB_METHODS = ("orb256_xy", "orb32_matched")
GEOMETRY_CONDITIONS = (0, 3, 4)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_evidence():
    path = ROOT / "geometry_evidence.csv.gz"
    manifest = read_json(ROOT / "benchmark_manifest.json")
    if sha256(path) != manifest["evidence_sha256"]:
        raise ValueError("The evidence file does not match its SHA-256 manifest")
    cases = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            panel = cases.setdefault(row["dataset"], {})
            key = (row["scene"], row["method"], int(row["condition"]))
            if key in panel:
                raise ValueError(f"Duplicate result {key}")
            panel[key] = row
    if cases.keys() != manifest["datasets"].keys():
        raise ValueError("Unexpected benchmark coverage")
    return manifest, cases


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_panel(cases, spec, *, include_orb):
    scenes = spec["scenes"]
    expected = {(scene, method, kind) for scene in scenes
                for method in GEOMETRY_METHODS for kind in GEOMETRY_CONDITIONS}
    if include_orb:
        expected.update((scene, method, kind) for scene in scenes
                        for method in ORB_METHODS for kind in (3, 4))
    require(cases.keys() == expected, "Case support differs from the manifest")
    for (scene, method, kind), row in cases.items():
        anchor = cases[scene, PROPOSED, 3]
        require((row["stratum"], row["block"]) == (anchor["stratum"], anchor["block"]),
                f"Inconsistent block for {scene}")
        # Each source scene uses one frame per method across all perturbations.
        first = cases[scene, method, 3]
        for field in ("bytes", "preview_bytes", "preview_w", "preview_h", "records", "packet_sha256"):
            require(row[field] == first[field], f"The {field} changed for {scene}, {method}, {kind}")
        count = int(row["records"])
        preview = int(row["preview_bytes"])
        rate = int(row["bytes"])
        payload = 32 * count + (18 * count + 7) // 8 if method == "orb256_xy" else 5 * count
        require(rate == 18 + preview + payload <= spec["cap_bytes"],
                f"Transport accounting differs for {scene}, {method}, {kind}")
        if method in ("calibrated", "calibrated_no_witness", "orb32_matched"):
            allocation = ("bytes", "preview_bytes", "preview_w", "preview_h", "records")
            require(all(row[k] == anchor[k] for k in allocation), f"Matched frame differs for {scene}")
        error = float(row["epe_px"])
        require(np.isfinite(error) and error >= 0, f"Invalid endpoint error for {scene}")


def paired_intervals(values, blocks, strata, draws, seed):
    """Bootstrap paired scene effects within geographic strata."""
    labels = sorted(set(blocks))
    indexes = {block: i for i, block in enumerate(labels)}
    block_index = [indexes[block] for block in blocks]
    block_sizes = np.bincount(block_index)
    block_sums = np.zeros((len(labels), values.shape[1]))
    np.add.at(block_sums, block_index, values)
    strata_by_block = dict(zip(blocks, strata, strict=True))
    groups = {}
    for i, name in enumerate(labels):
        groups.setdefault(strata_by_block[name], []).append(i)
    rng = np.random.default_rng(seed)
    selection = np.zeros((draws, len(labels)), dtype=np.int32)
    for indexes in groups.values():
        size = len(indexes)
        selection[:, indexes] = rng.multinomial(size, np.full(size, 1 / size), size=draws)
    sampled = (selection @ block_sums) / (selection @ block_sizes)[:, None]
    return np.quantile(sampled, [.025, .975], axis=0).T


def numeric_report(dataset, cases, spec, bootstrap, *, include_orb, point_tolerance=1e-12, interval_tolerance=1e-12):
    verify_panel(cases, spec, include_orb=include_orb)
    scenes = list(spec["scenes"])
    block = [cases[scene, PROPOSED, 3]["block"] for scene in scenes]
    stratum = [cases[scene, PROPOSED, 3]["stratum"] for scene in scenes]
    require(len(set(block)) == spec["blocks"], "Incorrect bootstrap block count")
    methods = GEOMETRY_METHODS + (ORB_METHODS if include_orb else ())
    errors = np.asarray([[np.mean([float(cases[scene, method, k]["epe_px"]) for k in (3, 4)])
                          for method in methods] for scene in scenes])
    # Main panel uses anchors minus baseline. The ORB panel uses baseline minus anchors.
    differences = errors[:, [0]] - errors[:, 1:]
    if include_orb:
        differences[:, -2:] *= -1
    intervals = paired_intervals(differences, block, stratum, **bootstrap)
    means = errors.mean(axis=0)
    print(f"{dataset}: {len(scenes)} scenes, {len(set(block))} blocks, {spec['cap_bytes']} B cap")
    print(f"{'Method':25s} {'Affine EPE':>10s} {'Zero EPE':>9s} {'Mean B':>8s} {'Records':>7s}   Paired delta [95% CI], px")
    for i, (method, mean) in enumerate(zip(methods, means, strict=True)):
        transport = [cases[scene, method, 3] for scene in scenes]
        mean_bytes = np.mean([int(row["bytes"]) for row in transport])
        records = np.median([int(row["records"]) for row in transport])
        zero = "-"
        effect = "-"
        if method in GEOMETRY_METHODS:
            expectation = spec["affine_mean_epe_px"][method]
            zero_mean = np.mean([float(cases[scene, method, 0]["epe_px"]) for scene in scenes])
            np.testing.assert_allclose(zero_mean, spec["zero_warp_mean_epe_px"][method],
                                       atol=point_tolerance, rtol=0)
            zero = f"{zero_mean:.6f}"
            if i:
                ci = spec["affine_candidate_minus_reference_ci95_px"][method]
        else:
            outcome = spec["orb_outcomes"][method]
            expectation, ci = outcome["mean_epe_px"], outcome["ci95_px"]
            np.testing.assert_allclose(mean_bytes, outcome["mean_bytes"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(differences[:, i - 1].mean(), outcome["difference_px"],
                                       atol=point_tolerance, rtol=0)
            require(records == outcome["median_records"], "Unexpected ORB record count")
        np.testing.assert_allclose(mean, expectation, atol=point_tolerance, rtol=0)
        if i:
            lower, upper = intervals[i - 1]
            np.testing.assert_allclose([lower, upper], ci, atol=interval_tolerance, rtol=0)
            effect = f"{differences[:, i - 1].mean():+.6f} [{lower:+.6f}, {upper:+.6f}]"
        print(f"{method:25s} {mean:10.6f} {zero:>9s} {mean_bytes:8.2f} {records:7.0f}   {effect}")
    print(f"Affine EPE reduction vs. preview ECC: {100 * (1 - means[0] / means[1]):.1f}%\n")


def main():
    manifest, cases = load_evidence()
    for dataset, spec in manifest["datasets"].items():
        numeric_report(dataset, cases[dataset], spec, manifest["bootstrap"], include_orb=dataset == "fotbcd")
    print("All frozen case, byte-accounting and paired-bootstrap checks passed.")


if __name__ == "__main__":
    main()
