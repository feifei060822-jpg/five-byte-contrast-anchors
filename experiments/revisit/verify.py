"""Rebuild all native and real-archive injection statistics without downloading imagery."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from manifest import COHORTS, METHODS, case_records, evidence, read_json, windows


ENDPOINTS = {"native":((0,),"residual_px"), "injected":((3,4),"residual_px"),
             "response":((3,4),"response_px")}


def near(actual, expected, name):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10, err_msg=name)


def interval(values, draws):
    return np.quantile(values[draws].mean(axis=1), [.025,.975]).tolist() if len(values)>1 else None


def event_means(rows, by_scene, conditions, field):
    grouped = defaultdict(list)
    for scene, (event, ties) in sorted(by_scene.items()):
        if field == "residual_px" and ties < 8:
            continue
        # Average the two known fields within a window before grouping by location.
        grouped[event].append([np.mean([float(rows[scene, c, m][field]) for c in conditions]) for m in METHODS])
    groups = sorted(grouped)
    means = np.asarray([np.mean(grouped[g], axis=0) for g in groups])
    return groups, [len(grouped[g]) for g in groups], means


def bootstrap_draws(count):
    return np.random.default_rng(30871).integers(0, count, size=(10000, count))


def verify(cohort):
    base = evidence(cohort)
    expected = read_json(base/"expected.json")
    records = case_records(cohort)
    pairs = windows(cohort)
    by_scene={w["scene"]:(e["event"],w["ties"]) for e,w in pairs}
    rows={}
    for row in records:
        key=row["scene"],int(row["condition"]),row["method"]
        if key in rows or key[1] not in (0,3,4) or key[2] not in METHODS:
            raise ValueError(f"Duplicate or unrecognized row {key}")
        if by_scene[key[0]] != (row["event"],int(row["ties"])):
            raise ValueError(f"Window provenance or tie count mismatch for {key}")
        if bool(row["residual_px"]) != (int(row["ties"])>=8):
            raise ValueError(f"Tie eligibility mismatch for {key}")
        rows[key]=row
    if len(rows)!=expected["case_rows"] or len(rows)!=len(by_scene)*3*len(METHODS):
        raise ValueError("The complete window x field x method table is required")
    for scene in by_scene:
        for c in (0,3,4):
            for group in (METHODS[:3],METHODS[3:]):
                frames={(rows[scene,c,m]["packet_sha256"],rows[scene,c,m]["app_bytes"]) for m in group}
                if len(frames)!=1 or int(next(iter(frames))[1])>589:
                    raise ValueError(f"Shared-packet control or byte cap failed for {scene}/{c}")
    with (base/"event_means.csv").open(encoding="utf-8",newline="") as f:
        event_checks={(r["endpoint"],r["event"]):r for r in csv.DictReader(f)}
    tested=set()
    coverage=dict(events=len({e["event"] for e,_ in pairs}),windows=len(pairs),
                  eligible=sum(w["ties"]>=8 for _,w in pairs),eligible_ties=sum(w["ties"] for _,w in pairs if w["ties"]>=8))
    for k,v in coverage.items():
        near(v,expected["coverage"][k],cohort+"/"+k)
    mean_bytes={m:float(np.mean([int(rows[s,0,m]["app_bytes"]) for s in by_scene])) for m in ("anchor","ecc")}
    for m,v in mean_bytes.items():
        near(v,expected["coverage"]["mean_bytes"][m],m+" bytes")
    coverage["mean_bytes"]=mean_bytes
    endpoints={}
    for name,(conditions,field) in ENDPOINTS.items():
        groups,counts,matrix=event_means(rows,by_scene,conditions,field)
        target=expected["endpoints"][name]
        near(len(groups),target["events"],name+" event count")
        for i,event in enumerate(groups):
            entry=event_checks[name,event]
            near(matrix[i],[float(entry[m]) for m in METHODS],name+"/"+event)
            near(counts[i],int(entry["n_windows"]),event+" eligible windows")
            tested.add((name,event))
        draws=bootstrap_draws(len(groups))
        def measure(values, ref, label):
            mean=float(values.mean())
            ci=interval(values,draws)
            near(mean,ref["mean"],label+" mean")
            if ci is not None:
                near(ci,ref["ci95"],label+" CI")
            elif ref["ci95"] is not None:
                raise ValueError(label+" singleton interval")
            return dict(mean=mean,ci95=ci)
        means={m:measure(matrix[:,j],target["means"][m],m) for j,m in enumerate(METHODS)}
        diffs={}
        for j,m in enumerate(METHODS[1:],start=1):
            label="anchor_minus_"+m
            diffs[label]=measure(matrix[:,0]-matrix[:,j],target["contrasts"][label],label)
        endpoints[name]=dict(events=len(groups),means=means,contrasts=diffs)
    if tested!=set(event_checks):
        raise ValueError("Unexpected event records in evidence")
    return dict(coverage=coverage,endpoints=endpoints)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",choices=COHORTS,help="Default: verify both cohorts independently")
    p.add_argument("--json-out",type=Path,help="Write the recalculated method means and six paired contrasts per endpoint")
    args=p.parse_args()
    results={cohort:verify(cohort) for cohort in ((args.cohort,) if args.cohort else COHORTS)}
    for cohort,res in results.items():
        print(cohort,res["coverage"])
        for endpoint,stats in res["endpoints"].items():
            d=stats["contrasts"]["anchor_minus_identical_off"]
            print(f"  {endpoint}: {stats['events']} groups, identical-frame delta {d['mean']:+.6f} px; 95% CI {d['ci95']}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True,exist_ok=True)
        args.json_out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
