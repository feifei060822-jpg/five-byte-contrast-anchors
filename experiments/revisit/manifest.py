"""Read the frozen, imagery-free revisit evidence."""
import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
COHORTS = ("maxar", "sentinel2a")
METHODS = ("anchor", "discrete", "identical_off", "ecc", "regional", "full_selector", "identity")


def read_json(path):
    return json.loads(path.read_bytes())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def evidence(cohort):
    if cohort not in COHORTS:
        raise ValueError(cohort)
    return HERE / "evidence" / cohort


def windows(cohort, selected=None):
    study = read_json(evidence(cohort) / "windows.json")
    full = [(event, window) for event in study["events"] for window in event["windows"]]
    if selected is None:
        return full
    missing = set(selected) - {window["scene"] for _, window in full}
    if missing:
        raise ValueError(f"Unknown {cohort} scene(s): {sorted(missing)}")
    return [(event, window) for event, window in full if window["scene"] in selected]


def case_records(cohort):
    directory = evidence(cohort)
    path = directory / "cases.csv"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    expected = read_json(directory / "expected.json")
    if digest(raw) != expected["cases_lf_sha256"]:
        raise ValueError("The frozen per-case values have changed.")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
