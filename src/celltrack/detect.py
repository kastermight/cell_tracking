"""Cell detection in a single 3D volume.

Strategy (classical, training-free so it generalises to unseen embryos):
1. Optionally downsample nothing; work at native resolution.
2. Denoise lightly (Gaussian) accounting for anisotropic voxels (z coarser).
3. Threshold using a global intensity quantile to find foreground.
4. Distance-transform + local-maxima seeded watershed to split touching cells.
5. Return integer centroids (z, y, x) in voxel coordinates.

We express spatial sigmas in micrometers and convert to voxels using the
physical scale so the effective smoothing is isotropic in real space.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .io import SCALE_ZYX


def _sigma_voxels(sigma_um: float) -> np.ndarray:
    return float(sigma_um) / SCALE_ZYX


def detect_cells(
    vol: np.ndarray,
    smooth_um: float = 1.5,
    fg_quantile: float = 0.90,
    min_distance_um: float = 1.5,
    min_intensity: float | None = None,
) -> np.ndarray:
    """Detect cell centroids in a (Z, Y, X) volume.

    Returns an (M, 3) array of integer (z, y, x) centroids.
    """
    vol = vol.astype(np.float32)

    sig = _sigma_voxels(smooth_um)
    sm = ndi.gaussian_filter(vol, sigma=sig)

    # Foreground threshold from a high intensity quantile of the smoothed image.
    thr = np.quantile(sm, fg_quantile)
    if min_intensity is not None:
        thr = max(thr, min_intensity)
    fg = sm > thr
    if not fg.any():
        return np.zeros((0, 3), dtype=np.int64)

    # Remove tiny specks.
    fg = ndi.binary_opening(fg, iterations=1)
    if not fg.any():
        return np.zeros((0, 3), dtype=np.int64)

    # Seed detection: local maxima of the smoothed intensity within foreground.
    # Use a separable box maximum filter (much faster than an ellipsoidal
    # footprint) sized per-axis to respect voxel anisotropy.
    r = np.maximum(np.round(_sigma_voxels(min_distance_um)).astype(int), 1)
    size = tuple(2 * r + 1)
    mx = ndi.maximum_filter(sm, size=size)
    peak_mask = (sm == mx) & fg
    peaks = np.argwhere(peak_mask)
    if len(peaks) == 0:
        # Fall back to connected-component centroids.
        lbl, n = ndi.label(fg)
        if n == 0:
            return np.zeros((0, 3), dtype=np.int64)
        cents = ndi.center_of_mass(fg, lbl, range(1, n + 1))
        return np.rint(np.array(cents)).astype(np.int64)

    return np.rint(peaks).astype(np.int64)


def _ellipsoid_footprint(radius_vox: np.ndarray) -> np.ndarray:
    """Build an ellipsoidal boolean footprint given per-axis radii in voxels."""
    r = np.maximum(np.round(radius_vox).astype(int), 1)
    zz, yy, xx = np.ogrid[
        -r[0]: r[0] + 1, -r[1]: r[1] + 1, -r[2]: r[2] + 1
    ]
    ell = (zz / r[0]) ** 2 + (yy / r[1]) ** 2 + (xx / r[2]) ** 2 <= 1.0
    return ell
