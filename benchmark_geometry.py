"""Geometry and preview candidates shared by the transport comparisons."""

import numpy as np

from affine_alignment import estimate_affine, estimate_ecc_affine
from align import estimate


MARGIN = 21
SEARCH = 8
CANDIDATES = ("identity", "preview_ncc", "preview_ecc_affine", "preview_affine", "preview_ecc_gradient")


DEFORMATIONS = ((0., 0., ((0., 0.), (0., 0.))),
                (2.25, -2.75, ((2.5, 0.9), (-1.8, 2.5))),
                (-2.75, 2.0, ((-2.4, -2.3), (2.1, -2.2))))


def warp_parameters(shape, dx, dy, slopes):
    h, w = shape
    x, y = np.array(slopes, dtype=float)
    return np.array([[1+2*x[0]/(w-1), 2*y[0]/(h-1), dx-x[0]-y[0]],
                     [2*x[1]/(w-1), 1+2*y[1]/(h-1), dy-x[1]-y[1]]])


CONDITIONS = (DEFORMATIONS[0], (1.25,-2.25,((0.,0.),(0.,0.))),
              (-4.25,2.50,((0.,0.),(0.,0.))), *DEFORMATIONS[1:])


def field(method, packet, archive):
    """Return the displacement and residual affine for a preview candidate."""
    if method == "identity":
        return (0., 0.), np.zeros((3, 2))
    if method == "preview_ncc":
        translation, _ = estimate(packet, archive, search=SEARCH, mode="preview")
        return translation, np.zeros((3, 2))
    if method in ("preview_ecc_affine", "preview_ecc_gradient"):
        return estimate_ecc_affine(packet, archive, SEARCH, edges=method.endswith("gradient"))
    if method == "preview_affine":
        return estimate_affine(packet, archive, SEARCH, sparse=False)
    raise ValueError(f"Unknown preview candidate {method}")
