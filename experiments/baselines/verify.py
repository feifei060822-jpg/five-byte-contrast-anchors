"""Recalculate paired statistics from the published per-scene endpoint errors."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
S = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
METRICS = ("controlled", "native", "response", "injected_ties")


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def equal(a, b, label):
    # Individual endpoint errors are published to six decimal places in pixels.
    if not np.allclose(a, b, rtol=0., atol=1.1e-6, equal_nan=True):
        raise ValueError(f"{label}: reconstructed {a}, expected {b}")


def interval(values, indices):
    sampled = values[indices]
    n = np.isfinite(sampled).sum(axis=1)
    bootstrap = np.nansum(sampled, axis=1) / np.where(n, n, np.nan)
    return np.r_[np.nanmean(values), np.nanquantile(bootstrap, [.025,.975])]


def number(text):
    return float(text) if text else np.nan


def check_released_columns():
    columns = {
        "primary_outcomes.csv": ["panel","scene","stratum","method","bytes","controlled_px","native_px","response_px","injected_ties_px"],
        "short_outcomes.csv": ["panel","event","scene","method","bytes","native_px","response_px","injected_ties_px"],
        "receiver_fits.csv": ["panel","scene","method"]+[s+"_"+v for s in
            ("native","controlled3","controlled4","injected3","injected4") for v in ("support","accepted")],
        "validation_scores.csv": ["panel","option","validation_images","mean_controlled_epe_px"],
        "source_examples.csv": ["panel","scene","archive_sha256","current_sha256"],
        "short_sources.csv": ["panel","event","scene","column","row","archive_stac_item","current_stac_item"]
    }
    for filename, names in columns.items():
        table=rows(filename)
        if not table or list(table[0])!=names:
            raise ValueError(f"Unexpected public columns in {filename}")
        for row in table:
            for k in names:
                if k.endswith("_px") and row[k] and (not np.isfinite(float(row[k])) or float(row[k])<0):
                    raise ValueError(f"Invalid error in {filename}")


def checked_panel(rows_for_panel, methods, cap):
    grouped = defaultdict(dict)
    for row in rows_for_panel:
        scene, method = row["scene"], row["method"]
        if method in grouped[scene]:
            raise ValueError(f"Repeated outcome for {scene}, {method}")
        if not 18 < int(row["bytes"]) <= cap:
            raise ValueError(f"Invalid total bytes for {scene}, {method}")
        grouped[scene][method] = row
    for scene, measurements in grouped.items():
        if set(measurements)!=set(methods):
            raise ValueError(f"Incomplete paired panel for {scene}")
        webp = [int(r["bytes"]) for name,r in measurements.items() if name.startswith("WebP-")]
        if len(set(webp))!=1:
            raise ValueError(f"Receiver-only methods record different byte counts for {scene}")
    return grouped


def verify_primary():
    data = rows("primary_outcomes.csv")
    expected = {(r["dataset"],r["method"],r["metric"]):r for r in rows("primary_means.csv")}
    differences = rows("primary_contrasts.csv")
    for panel in ["FOTBCD","S2-original"]:
        cases = checked_panel([r for r in data if r["panel"]==panel],S["methods"],S["panels"][panel]["cap"])
        if len(cases)!=48:
            raise ValueError("Expected 48 primary pairs")
        strata=[]
        for case in cases.values():
            if len({r["stratum"] for r in case.values()})!=1:
                raise ValueError("Inconsistent resampling stratum")
            strata.append(case["Anchor"]["stratum"])
        strata=np.asarray(strata)
        rng=np.random.default_rng(S["primary_bootstrap_seed"])
        resamples=np.column_stack([rng.choice(np.flatnonzero(strata==g),size=(S["bootstrap_draws"],int(np.sum(strata==g))))
                                    for g in sorted(set(strata))])
        values={}
        for m in S["methods"]:
            for key in METRICS:
                a=np.array([number(c[m][key+"_px"]) for c in cases.values()])
                values[m,key]=a
                tab=expected[panel,m,key]
                equal(np.isfinite(a).sum(),int(tab["n"]),(panel,m,key,"n"))
                equal(interval(a,resamples),[float(tab[k]) for k in ("mean","lower","upper")],(panel,m,key))
        for r in differences:
            if r["dataset"]==panel:
                method,ref,key=r["method"],r["reference"],r["metric"]
                equal(interval(values[method,key]-values[ref,key],resamples),
                      [float(r[k]) for k in ("difference","lower","upper")],(panel,method,ref,key))
    return len(data)


def verify_receiver_coverage():
    data=rows("receiver_fits.csv")
    expected=rows("receiver_coverage.csv")
    if len(data)!=288 or len({(r["panel"],r["scene"],r["method"]) for r in data})!=len(data):
        raise ValueError("Invalid receiver coverage panel")
    for row in expected:
        panel,method,family=row["dataset"],row["method"],row["family"]
        prefixes={"controlled":["controlled3","controlled4"],"native":["native"],"real_injected":["injected3","injected4"]}[family]
        fits=[r for r in data if r["panel"]==panel and r["method"]==method]
        raw=[int(r[k+"_support"]) for r in fits for k in prefixes]
        accept=[int(r[k+"_accepted"]) for r in fits for k in prefixes]
        if len(fits)!=48 or not set(accept)<= {0,1} or min(raw)<0:
            raise ValueError("Invalid fit diagnostics")
        equal([len(accept),sum(accept),len(accept)-sum(accept),np.median(raw)],
              [float(row[k]) for k in ["attempts","affines_accepted","ecc_fallback","median_raw"]],
              (panel,method,family))


def verify_short():
    data=rows("short_outcomes.csv")
    table={(r["panel"],r["endpoint"],r["method"]):r for r in rows("short_table.csv")}
    for panel,tablename in [("Maxar","Maxar-five"),("Sentinel-2A","short_revisit_sentinel")]:
        cases=checked_panel([r for r in data if r["panel"]==panel],S["short_methods"],589)
        if len(cases)!={"Maxar":17,"Sentinel-2A":9}[panel]:
            raise ValueError("Invalid short-revisit panel")
        for key in ("native","response","injected_ties"):
            groups=defaultdict(lambda:defaultdict(list))
            for scene in cases.values():
                events={r["event"] for r in scene.values()}
                if len(events)!=1:
                    raise ValueError("Inconsistent short-revisit event labels")
                event=events.pop()
                for m,r in scene.items():
                    value=number(r[key+"_px"])
                    if np.isfinite(value):
                        groups[m][event].append(value)
            names=sorted(groups["Anchor"])
            orig=np.array([np.mean(groups["Anchor"][g]) for g in names])
            idx=np.random.default_rng(S["short_bootstrap_seed"]).integers(0,len(names),size=(S["bootstrap_draws"],len(names)))
            for m in S["short_methods"]:
                a=np.array([np.mean(groups[m][g]) for g in names])
                r=table[tablename,key,m]
                equal(len(names),int(r["eligible_events"]),(panel,m,key,"n"))
                equal(interval(a,idx),[float(r[k]) for k in ["mean_px","lower","upper"]],(panel,m,key))
                if m!="Anchor":
                    equal(interval(a-orig,idx),[float(r[k]) for k in ["method_minus_anchor","diff_lower","diff_upper"]],
                          (panel,m,key,"paired"))
    return len(data)


def verify_settings():
    data=rows("validation_scores.csv")
    for panel in ("FOTBCD","S2-original"):
        opts={r["option"]:float(r["mean_controlled_epe_px"]) for r in data if r["panel"]==panel and r["validation_images"]=="24"}
        if len(opts)!=15:
            raise ValueError("Expected 15 candidate means per validation panel")
        cfg=S["panels"][panel]
        for codec in ("J2K","AVIF"):
            options=[f"{codec}_{k}" for k in S["validation_sides"]]
            if min(options,key=opts.get)!=f"{codec}_{cfg[codec]}":
                raise ValueError("Invalid frozen codec resolution")
        if min(S["validation_lightglue_modes"],key=opts.get)!=cfg["lightglue"]:
            raise ValueError("Invalid frozen learned-receiver choice")


def main():
    check_released_columns()
    for name,expected in json.loads((DATA/"sha256.json").read_text()).items():
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Checksum mismatch for {name}")
    verify_settings()
    primary = verify_primary()
    verify_receiver_coverage()
    short = verify_short()
    print(f"Verified {primary} scene-method outcomes from 96 primary image pairs, the reported means and paired intervals.")
    print(f"Verified {short} scene-method outcomes from 26 short-revisit windows and all 36 rows of Table S18.")
    print("Verified 18 receiver-coverage rows and six operating-point choices from recorded validation means.")


if __name__=="__main__":
    main()

