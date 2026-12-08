"""Nine local translations from official AROSICS COREG, with the frozen affine fit."""
import math
import warnings
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import osgeo
from osgeo import osr
from arosics import COREG
from geoarray import GeoArray
from shapely.geometry import box
from methods import fit_or_fallback, luminance

# Standard GDAL installations configure PROJ themselves. Some Windows wheels
# bundle a private data tree alongside osgeo; select that tree if present.
bundled_proj = Path(osgeo.__file__).resolve().parent / "data" / "proj"
if (bundled_proj / "proj.db").is_file():
    osr.SetPROJSearchPaths([str(bundled_proj)])
CRS = osr.SpatialReference()
CRS.ImportFromEPSG(32632)
WKT = CRS.ExportToWkt()


def window_shifts(archive, preview, native_side):
    n = preview.shape[0]
    factor = native_side / n
    reference = cv2.resize(luminance(archive), (n,n), interpolation=cv2.INTER_AREA)
    current = luminance(preview)
    # Metric origins give the library a conventional north-up local grid.
    # Its origin cancels when expressing pixel-to-pixel displacements.
    ox, oy = 500000, 4100000
    gt = (float(ox),1.,0.,float(oy),0.,-1.)
    extent = box(ox,oy-n,ox+n,oy)
    im0, im1 = [GeoArray(a, gt, WKT, nodata=-9999, progress=False, q=True) for a in [reference,current]]
    width = 2**int(math.floor(math.log2(n/2)))
    start, end, reasons = [], [], Counter()
    for y in [.25*n, .5*n, .75*n]:
        for x in [.25*n, .5*n, .75*n]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    match = COREG(im0,im1,fmt_out="GTiff",wp=(ox+x,oy-y),ws=(width,width), max_iter=5, max_shift=5,
                        footprint_poly_ref=extent, footprint_poly_tgt=extent, nodata=(-9999,-9999),
                        calc_corners=False, CPUs=1, q=True, progress=False, ignore_errors=True)
                    status = match.calculate_spatial_shifts()
                    if status != "success":
                        reasons["package_match_failed"] += 1
                        continue
                    shift = factor*np.array([match.x_shift_px,match.y_shift_px],dtype=float)
                except (ValueError,RuntimeError,AssertionError,IndexError,TypeError) as exc:
                    reasons[type(exc).__name__ + ": "+str(exc).splitlines()[0][:160]] += 1
                    continue
            if not np.isfinite(shift).all() or np.abs(shift).max() > 11:
                reasons["outside_native_bound"] += 1
                continue
            # World position x is measured from the native raster edge (pixel 0
            # has its centre at .5); a constant translation is origin-invariant.
            p = np.array([x,y])*factor-.5
            start.append(p)
            end.append(p+shift)
    return start, end, dict(reasons)


def estimate(preview, archive, fallback):
    start, end, reasons = window_shifts(archive, preview, archive.shape[1])
    affine, diagnostics = fit_or_fallback(start, end, archive.shape[:2], fallback)
    diagnostics["window_issues"] = reasons
    return affine, diagnostics
