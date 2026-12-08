"""Extract held-out current images from the two original FOTBCD-Binary shards."""

import argparse
import hashlib
from pathlib import Path

import pyarrow.parquet as pq

from verify_evidence import ROOT, read_json, require, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True, help="Directory containing the two test Parquet files.")
    parser.add_argument("--data-root", type=Path, required=True, help="Parent of the after/ directory to create.")
    cohort = parser.add_mutually_exclusive_group(required=True)
    cohort.add_argument("--scene", action="append", help="Provider image ID. Repeat for several scenes.")
    cohort.add_argument("--all", action="store_true", help="Extract all frozen scenes.")
    args = parser.parse_args()
    spec = read_json(ROOT / "benchmark_manifest.json")["datasets"]["fotbcd"]
    expected = spec["scenes"]
    pending = set(expected) if args.all else set(args.scene)
    if pending - expected.keys():
        parser.error(f"Scene IDs absent from the frozen benchmark: {', '.join(sorted(pending - expected.keys()))}")
    output = args.data_root / spec["image_subdirectory"]
    output.mkdir(parents=True, exist_ok=True)
    written = 0
    for member in spec["source_members"]:
        path = args.shards / Path(member["path"]).name
        require(sha256(path) == member["sha256"], f"Parquet shard hash differs: {path.name}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=12, columns=["image_id", "image_after"]):
            for row in batch.to_pylist():
                scene = str(row["image_id"])
                if scene not in pending:
                    continue
                image = row["image_after"]["bytes"]
                require(hashlib.sha256(image).hexdigest() == expected[scene], f"PNG hash differs for {scene}")
                destination = output / f"{scene}.png"
                if destination.exists():
                    require(sha256(destination) == expected[scene], f"Existing image differs: {destination.name}")
                else:
                    destination.write_bytes(image)
                pending.remove(scene)
                written += 1
            if not pending:
                break
        if not pending:
            break
    require(not pending, f"Missing input scenes: {', '.join(sorted(pending))}")
    print(f"Verified {written} current image(s) in {output}")


if __name__ == "__main__":
    main()
