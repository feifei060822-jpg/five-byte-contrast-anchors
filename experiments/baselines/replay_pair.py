"""Encode a researcher-supplied current raster and register it to a supplied archive."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from reference_points import constrained_landmarks
from methods import (SETTINGS, LearnedReceiver, alternate_packet, as_affine, decode_packet, ecc,
                     fft_receiver, project)
import geometry_codec
from calibrated_witness import WitnessBank
from replay_geometry import encode, receiver_maps
from verify import rows


def known_affine(size, k):
    dx, dy, slopes = SETTINGS["conditions"][str(k)]
    x, y = np.asarray(slopes)
    step = 2 / (size - 1)
    return np.array([[1+step*x[0],step*y[0],dx-x[0]-y[0]],
                     [step*x[1],1+step*y[1],dy-x[1]-y[1]]])


def apply(a,xy):
    return project(xy,np.asarray(a))


def distance(a,b):
    return float(np.linalg.norm(a-b,axis=1).mean())


def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def execute(args):
    cfg = SETTINGS["panels"][args.panel]
    current, old = read_rgb(args.current), read_rgb(args.archive)
    if current.shape != (cfg["size"],cfg["size"],3) or old.shape != current.shape:
        raise ValueError(f"Both {args.panel} rasters must be RGB and {cfg['size']} pixels per side")
    short = args.panel in {"Sentinel-2A","Maxar"}
    if args.example:
        match = [x for x in rows("source_examples.csv") if x["panel"]==args.panel and x["scene"]==args.example]
        if len(match)!=1:
            raise ValueError("The --example ID must be a representative case listed in data/source_examples.csv")
        for path,key in [(args.current,"current_sha256"),(args.archive,"archive_sha256")]:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=match[0][key]:
                raise ValueError(f"Example source digest differs for {key}")

    ties = np.empty((0,4))
    if short:
        ties = constrained_landmarks(old,current)
    elif args.change_mask:
        with Image.open(args.change_mask) as im:
            mask = np.asarray(im)
        changed = (mask[:,:,:3]!=0).any(axis=2) if mask.ndim==3 else mask!=0
        if changed.shape!=current.shape[:2]:
            raise ValueError("Change mask and source images must share their native geometry")
        ties = constrained_landmarks(old,current,changed)

    cap = cfg["cap"]
    bank = WitnessBank.load(Path(geometry_codec.__file__).with_name("contrast_bank.json"))
    named = list(dict.fromkeys(args.methods))
    if short and "WebP-FFT" in named:
        raise ValueError("The FFT comparator was evaluated in the primary panels")
    packets = {}
    if "Anchor" in named:
        packets["Anchor"], webp = encode(current,cap,bank)
    else:
        webp = geometry_codec.encode_packet(current,cap,np.empty(0,dtype=geometry_codec.ANCHOR))
    for m in named:
        if m in {"J2K-ECC","AVIF-ECC"}:
            codec = m.split("-")[0]
            packets[m] = alternate_packet(current,codec,cfg[codec],cap)
        elif m!="Anchor":
            packets[m] = webp
    lg = None
    if "WebP-LightGlue" in named:
        if args.lightglue_source is None or args.weights is None:
            raise ValueError("Supply --lightglue-source and --weights to run the pinned pretrained receiver")
        lg = LearnedReceiver(args.lightglue_source,args.weights)
        f0 = lg.source(webp,cfg["lightglue"])
    if "WebP-AROSICS" in named:
        import arosics_receiver

    def estimate(im):
        out = {}
        fallback = ecc(webp,im) if any(m.startswith("WebP-") for m in named) else None
        for m in named:
            if m=="Anchor":
                a = as_affine(receiver_maps(packets[m],im,bank)["calibrated_refine"],im.shape[:2])
                out[m] = a, {}
            elif m=="WebP-ECC":
                out[m] = fallback, {}
            elif m in {"J2K-ECC","AVIF-ECC"}:
                out[m] = ecc(packets[m],im), {}
            elif m=="WebP-FFT":
                out[m] = fft_receiver(webp,im,fallback)
            elif m=="WebP-LightGlue":
                out[m] = lg.fit(f0,im,cfg["lightglue"],fallback)
            else:
                _, preview, _ = decode_packet(webp)
                out[m] = arosics_receiver.estimate(preview,im,fallback)
        return out

    size = cfg["size"]
    axis = np.linspace(21,size-22,cfg["grid"])
    y,x = np.meshgrid(axis,axis,indexing="ij")
    pts = np.c_[x.ravel(),y.ravel()]
    native = estimate(old)
    results = {}
    for m,(a,diag) in native.items():
        pkt = packets[m]
        _,preview,_ = decode_packet(pkt)
        sha = hashlib.sha256(pkt).hexdigest()
        results[m] = {"packet_bytes":len(pkt),"packet_sha256":sha,"preview_width":preview.shape[1],
                      "native":{"reference_residual_px":distance(apply(a,ties[:,:2]),ties[:,2:]) if len(ties)>=8 else None,
                                "fit":diag},"injected_historical":{}}
        if not short:
            results[m]["controlled"]={}
    def warp(im,t):
        return cv2.warpAffine(im,t,(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    base = np.clip(255.*(current.astype(np.float32)/255.)**1.22+12.,0,255).astype(np.uint8) if not short else None
    for k in ("3","4"):
        t = known_affine(size,k)
        for m,(a,diag) in estimate(warp(old,t)).items():
            results[m]["injected_historical"][k] = {"fit":diag,
                "response_px":distance(apply(a,pts),apply(t,apply(native[m][0],pts))),
                "reference_residual_px":distance(apply(a,ties[:,:2]),apply(t,ties[:,2:])) if len(ties)>=8 else None}
        if not short:
            for m,(a,diag) in estimate(warp(base,t)).items():
                results[m]["controlled"][k]={"fit":diag,"epe_px":distance(apply(a,pts),apply(t,pts))}
    return {"panel":args.panel,"example":args.example,"cap_bytes":cap,"native_reference_ties":len(ties),"methods":results}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel",required=True,choices=sorted(SETTINGS["panels"]))
    parser.add_argument("--current",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--example",help="Optional ID from data/source_examples.csv for source digest verification")
    parser.add_argument("--change-mask",type=Path,help="Published change mask for measuring primary-panel reference residuals")
    parser.add_argument("--methods",nargs="+",choices=SETTINGS["methods"],default=["WebP-ECC","J2K-ECC","AVIF-ECC"])
    parser.add_argument("--lightglue-source",type=Path)
    parser.add_argument("--weights",type=Path)
    args = parser.parse_args()
    print(json.dumps(execute(args),indent=2,allow_nan=False))
