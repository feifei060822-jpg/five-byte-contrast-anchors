"""Retrieve the selected source-provider RGB windows and verify pixel-level identity."""
import argparse
import os
from pathlib import Path
from urllib.parse import urlparse

from manifest import COHORTS, digest, windows


def source(url):
    # Both names below resolve to the same AWS regional S3 object.
    url = url.replace("https://sentinel-cogs.s3.us-west-2.amazonaws.com/",
                      "https://s3.us-west-2.amazonaws.com/sentinel-cogs/")
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.netloc not in ("maxar-opendata.s3.amazonaws.com", "s3.us-west-2.amazonaws.com"):
        raise ValueError(f"Unexpected imagery source {url}")
    return "/vsicurl/" + url


def fetch(cohort, root, selection):
    import certifi
    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.windows import Window

    output = root / cohort if root is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_CONNECTTIMEOUT=12,
                      GDAL_HTTP_TIMEOUT=45, GDAL_HTTP_MAX_RETRY=3, GDAL_HTTP_RETRY_DELAY=1,
                      GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", CURL_CA_BUNDLE=certifi.where()):
        for event, w in windows(cohort, selection):
            for i, side in enumerate(("old", "new")):
                info, check = event["dates"][i], w[side]
                x, y = w["x"], w["y"]
                name = f"{w['scene']}_{side}.png"
                dest = output / name if output is not None else None
                if dest is not None and dest.is_file():
                    with Image.open(dest) as image:
                        if image.mode == "RGB" and image.size == (512,512) and digest(image.tobytes()) == check["rgb_sha256"]:
                            continue
                    raise ValueError(f"Existing image has a different pixel digest: {dest}")
                if cohort == "sentinel2a":
                    with rasterio.open(source(info["scl"])) as ds:
                        if ds.transform[0]!=20 or ds.transform[2]!=info["transform"][2] or ds.transform[5]!=info["transform"][5]:
                            raise ValueError("SCL grid differs from the locked grid")
                        quality = ds.read(1, window=Window(x//2,y//2,256,256))
                    clear = float(np.isin(quality,(4,5,6,7)).mean())
                    if clear < .98 or clear != w["scl_clear"][i]:
                        raise ValueError(f"Local scene-class support changed: {w['scene']}/{side}")
                with rasterio.open(source(info["visual"])) as ds:
                    if (ds.crs.to_epsg() != info["epsg"] or [ds.height,ds.width] != info["shape"]
                            or not np.allclose(ds.transform[:6],info["transform"][:6],rtol=0,atol=1e-7)):
                        raise ValueError("The visual asset's grid differs from the frozen product")
                    arr = ds.read((1,2,3),window=Window(x,y,512,512),masked=True)
                valid = float((~np.ma.getmaskarray(arr).any(axis=0)).mean())
                rgb = np.ascontiguousarray(np.moveaxis(arr.data,0,2))
                if valid != w["valid"][i] or rgb.dtype != np.uint8 or rgb.shape != (512,512,3):
                    raise ValueError(f"RGB shape, sample type or provider validity changed: {name}")
                if digest(rgb.tobytes()) != check["rgb_sha256"]:
                    raise ValueError(f"Source pixel digest differs: {name}")
                if dest is None:
                    print(f"{cohort}/{name}: remote source pixels verified",flush=True)
                    continue
                tmp = dest.with_name(dest.name+f".{os.getpid()}.tmp")
                try:
                    Image.fromarray(rgb).save(tmp,format="PNG")
                    os.replace(tmp,dest)
                finally:
                    if tmp.is_file():
                        tmp.unlink()
                print(f"{cohort}/{dest.name}  RGB verified; source PNG encoder match: "
                      f"{digest(dest.read_bytes()) == check['png_sha256']}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",choices=COHORTS,required=True)
    target=p.add_mutually_exclusive_group(required=True)
    target.add_argument("--data-root",type=Path)
    target.add_argument("--check-only",action="store_true",help="Verify the remote pixels in memory without saving imagery")
    choose=p.add_mutually_exclusive_group(required=True)
    choose.add_argument("--scene",action="append")
    choose.add_argument("--all",action="store_true")
    a=p.parse_args()
    fetch(a.cohort,a.data_root,a.scene)
