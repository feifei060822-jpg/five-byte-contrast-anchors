"""Re-encode the retrieved RGB windows and compare each measurement to the published ledger."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize

from manifest import COHORTS, HERE, METHODS, case_records, digest, evidence, read_json, windows
from reference_ties import constrained_landmarks


def acquire_rgb(roots, cohort, window, side):
    name=f"{window['scene']}_{side}.png"
    for root in roots:
        for path in (root/cohort/name,root/name):
            if not path.is_file():
                continue
            with Image.open(path) as im:
                if im.size!=(512,512) or im.mode!="RGB":
                    raise ValueError(f"Unexpected RGB dimensions for {name}")
                data=np.asarray(im.convert("RGB"))
            if digest(data.tobytes())!=window[side]["rgb_sha256"]:
                raise ValueError(f"Pixel digest differs for {name}")
            return data
    raise FileNotFoundError(f"Missing {cohort}/{name}. Run fetch_windows.py first.")


def candidates(frame, gray, search):
    from affine_alignment import estimate_affine, estimate_ecc_affine
    from align import estimate

    archive=(gray,None)
    shift,_=estimate(frame,archive,search=search,mode="preview")
    translation=np.zeros((3,2))
    return (((0.,0.),translation),(shift,translation),estimate_ecc_affine(frame,archive,search),
            estimate_affine(frame,archive,search,sparse=False),estimate_ecc_affine(frame,archive,search,edges=True))


def fresh_maps(archive,coded,full,bank,search):
    from calibrated_witness import estimate_field, prepare, refine_from_measurements
    from geometry_codec import luminance

    gray=luminance(archive)
    filters=prepare(archive)
    same=candidates(coded,gray,search)
    whole=candidates(full,gray,search)
    discrete=estimate_field(coded,gray,filters,bank,search,same,sparse=True)
    calls=0
    def count_calls(frame,event,arg):
        nonlocal calls
        if event=="call" and frame.f_code is minimize.__code__:
            calls+=1
    previous=sys.getprofile()
    sys.setprofile(count_calls)
    try:
        refined=refine_from_measurements(coded,filters,bank,discrete,search)
    finally:
        sys.setprofile(previous)
    disabled=estimate_field(coded,gray,filters,bank,search,same,sparse=False)
    preferred=estimate_field(full,gray,filters,bank,search,whole,sparse=False)
    return (refined,discrete,disabled,whole[2],whole[3],preferred,whole[0]),calls


def observations(old, current, bank, recorded):
    from affine_alignment import motion_at
    from benchmark_geometry import CONDITIONS, MARGIN, SEARCH, warp_parameters
    from calibrated_witness import make_packet
    from geometry_codec import ANCHOR, HEADER, INDEXED_ANCHOR, decode_packet, encode_packet

    shape=current.shape[:2]
    h,w=shape
    budget=int(.018*h*w/8)
    full=encode_packet(current,budget,np.empty(0,dtype=ANCHOR))
    coded=make_packet(current,budget,full,bank,share=.075)
    allocations=[]
    for frame in (coded,full):
        _,preview,_=decode_packet(frame)
        _,_,_,count,payload=HEADER.unpack_from(frame)
        if len(frame)!=18+count*INDEXED_ANCHOR.itemsize+payload or len(frame)>budget:
            raise ValueError("Incorrect application-frame length")
        allocations.append((len(frame),digest(frame),count,preview.shape[:2]))
    ties=constrained_landmarks(old,current)
    yy,xx=np.meshgrid(np.linspace(MARGIN,h-1-MARGIN,10),np.linspace(MARGIN,w-1-MARGIN,10),indexing="ij")
    grid=np.column_stack((xx.ravel(),yy.ravel()))
    original={}
    for condition in (0,3,4):
        transform=warp_parameters(shape,*CONDITIONS[condition])
        if recorded is None:
            archive=old if condition==0 else cv2.warpAffine(old,transform,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
            maps,calls=fresh_maps(archive,coded,full,bank,SEARCH)
        else:
            rows=[recorded[condition,m] for m in METHODS]
            maps=[((float(r["tx"]),float(r["ty"])),np.asarray(json.loads(r["beta"]))) for r in rows]
            calls=int(rows[0]["refinement_calls"])
        for j,(method,(shift,beta)) in enumerate(zip(METHODS,maps,strict=True)):
            shift=np.asarray(shift)
            position=grid+motion_at(grid,shape,shift,beta)
            if condition==0:
                original[method]=position
            transformed=original[method]@transform[:,:2].T+transform[:,2]
            response=float(np.linalg.norm(position-transformed,axis=1).mean())
            residual=None
            if len(ties)>=8:
                source,target=ties[:,:2].astype(float),ties[:,2:].astype(float)
                measured=source+motion_at(source,shape,shift,beta)
                expected=target@transform[:,:2].T+transform[:,2]
                residual=float(np.linalg.norm(measured-expected,axis=1).mean())
            length,frame_hash,count,_=allocations[0 if j<3 else 1]
            yield dict(condition=condition,method=method,ties=len(ties),residual_px=residual,response_px=response,
                       app_bytes=length,packet_sha256=frame_hash,record_count=count,
                       refinement_calls=calls if method=="anchor" else None,
                       tx=float(shift[0]),ty=float(shift[1]),beta=json.dumps(np.asarray(beta).tolist()))


def cohort_contrasts(cohort, observations):
    from verify import ENDPOINTS, bootstrap_draws, event_means, interval

    rows = {(r["scene"], r["condition"], r["method"]):r for r in observations}
    by_scene = {r["scene"]:(r["event"], r["ties"]) for r in observations}
    submitted = read_json(evidence(cohort) / "expected.json")["endpoints"]
    anchor = METHODS.index("anchor")
    comparison = METHODS.index("identical_off")
    result = {}
    for name, (conditions, field) in ENDPOINTS.items():
        groups, _, means = event_means(rows, by_scene, conditions, field)
        differences = means[:,anchor] - means[:,comparison]
        mean = float(differences.mean())
        ci = interval(differences, bootstrap_draws(len(groups)))
        published = submitted[name]["contrasts"]["anchor_minus_identical_off"]
        result[name] = dict(groups=len(groups), mean=mean, ci95=ci, submitted=published)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",choices=COHORTS,required=True)
    p.add_argument("--data-root",type=Path,nargs="+",required=True,
                   help="Folder containing the cohort subfolder, or folder(s) with the selected RGB PNGs")
    p.add_argument("--repo-root",type=Path,default=HERE.parents[1],help="Repository containing the published receiver and contrast_bank.json")
    pick=p.add_mutually_exclusive_group(required=True)
    pick.add_argument("--scene",action="append")
    pick.add_argument("--all",action="store_true")
    p.add_argument("--tolerance-px",type=float,default=.001)
    p.add_argument("--mode",choices=("fit","recorded-maps"),default="fit",
                   help="Fit all maps again, or recalculate their endpoints using the frozen affine parameters")
    p.add_argument("--strict-fit",action="store_true",
                   help="Also fail for an optimization gate change or a fresh-fit endpoint difference above tolerance")
    p.add_argument("--csv-out",type=Path,help="Optional new file for measured rows")
    p.add_argument("--json-out",type=Path,help="Optional new file for endpoint and optimization differences")
    a=p.parse_args()
    if not np.isfinite(a.tolerance_px) or a.tolerance_px<0:
        p.error("Choose a finite non-negative error tolerance.")
    root=a.repo_root.resolve()
    if not (root/"contrast_bank.json").is_file():
        p.error("The published receiver is required. Use the repository layout or --repo-root.")
    sys.path.insert(0,str(root))
    from calibrated_witness import WitnessBank
    cv2.setNumThreads(1)
    bank=WitnessBank.load(root/"contrast_bank.json")
    saved={(r["scene"],int(r["condition"]),r["method"]):r for r in case_records(a.cohort)}
    replay=[]
    max_error=0.
    differences=[]
    gate_changes=0
    endpoint_changes=0
    for event,window in windows(a.cohort,a.scene):
        old,new=(acquire_rgb(a.data_root,a.cohort,window,s) for s in ("old","new"))
        scene=window["scene"]
        recorded={(c,m):saved[scene,c,m] for c in (0,3,4) for m in METHODS} if a.mode=="recorded-maps" else None
        for obs in observations(old,new,bank,recorded):
            ident=(scene,obs["condition"],obs["method"])
            prior=saved[ident]
            if obs["packet_sha256"]!=prior["packet_sha256"]:
                raise ValueError(f"Different serialized frame for {ident}. Check Pillow and libwebp versions.")
            for col in ("ties","app_bytes","record_count"):
                if obs[col] != (int(prior[col]) if prior[col] else None):
                    raise ValueError(f"{col} differs for {ident}")
            differing={}
            prior_calls=int(prior["refinement_calls"]) if prior["refinement_calls"] else None
            if obs["refinement_calls"]!=prior_calls:
                gate_changes+=1
                differing["refinement_calls"]=[prior_calls,obs["refinement_calls"]]
            for col in ("residual_px","response_px"):
                value=obs[col]
                if value is None and not prior[col]:
                    continue
                delta=abs(value-float(prior[col]))
                if not np.isfinite(delta):
                    raise ValueError(f"Nonfinite endpoint for {ident}, {col}")
                if delta>a.tolerance_px:
                    differing[col]=float(value)-float(prior[col])
                    endpoint_changes+=1
                max_error=max(max_error,delta)
            if differing:
                differences.append(dict(scene=scene,condition=obs["condition"],method=obs["method"],changes=differing))
            replay.append(dict(event=event["event"],scene=scene,**obs))
        print(f"{a.cohort}/{scene}: 21 case rows",flush=True)
    if a.csv_out:
        a.csv_out.parent.mkdir(parents=True,exist_ok=True)
        with a.csv_out.open("x",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=replay[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(replay)
    summary=dict(mode=a.mode,cohort=a.cohort,rows=len(replay),endpoint_tolerance_px=a.tolerance_px,
                 largest_endpoint_difference_px=max_error,endpoint_values_above_tolerance=endpoint_changes,
                 refinement_gate_changes=gate_changes if a.mode=="fit" else None,case_differences=differences)
    if a.all:
        contrasts = cohort_contrasts(a.cohort, replay)
        summary["anchor_minus_identical_off"] = contrasts
        for endpoint, stats in contrasts.items():
            lo, hi = stats["ci95"]
            print(f"{endpoint} paired difference {stats['mean']:+.6f} px [{lo:+.6f}, {hi:+.6f}], "
                  f"submitted {stats['submitted']['mean']:+.6f} px", flush=True)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x",encoding="utf-8") as handle:
            json.dump(summary,handle,indent=2,allow_nan=False)
    gates=f"{gate_changes} optimization gate changes" if a.mode=="fit" else "evaluated at the saved affine maps"
    print(f"{a.mode}: {len(replay)} case rows; packet digests and tie counts verified; "
          f"largest endpoint difference {max_error:.7g} px, {endpoint_changes} endpoint values above "
          f"{a.tolerance_px:g} px, {gates}")
    if differences and (a.mode=="recorded-maps" or a.strict_fit):
        raise ValueError(f"Strict replay differed at {len(differences)} case rows: {differences[0]}")


if __name__=="__main__":
    main()
