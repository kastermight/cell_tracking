"""Cellpose-3D detector: pretrained instance segmentation -> centroids.

Uses the pretrained Cellpose (cpsam) model, no training required. Runs 3D
segmentation with anisotropy matching the physical voxel scale, then returns
mask centroids as (z, y, x) integer voxel coordinates -- a drop-in for
celltrack.detect.detect_cells.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from ..io import SCALE_ZYX
from .dataset import _normalize

# z is coarser than xy: anisotropy = z_scale / xy_scale.
ANISOTROPY = float(SCALE_ZYX[0] / SCALE_ZYX[1])


class CellposeDetector:
    def __init__(self, gpu: bool = True, diameter: float | None = 12.0,
                 cellprob_threshold: float = 0.0, flow_threshold: float = 0.4,
                 norm_clip_pct: float = 99.7):
        from cellpose import models
        self.model = models.CellposeModel(gpu=gpu)
        self.diameter = diameter
        self.cellprob_threshold = cellprob_threshold
        self.flow_threshold = flow_threshold
        self.norm_clip_pct = norm_clip_pct

    def detect_cells(self, vol: np.ndarray) -> np.ndarray:
        vn = _normalize(vol, self.norm_clip_pct).astype(np.float32)
        masks, flows, styles = self.model.eval(
            vn, do_3D=True, z_axis=0, anisotropy=ANISOTROPY, diameter=self.diameter,
            cellprob_threshold=self.cellprob_threshold,
            flow_threshold=self.flow_threshold, normalize=False,
        )
        n = int(masks.max())
        if n == 0:
            return np.zeros((0, 3), np.int64)
        cents = ndi.center_of_mass(np.ones_like(masks), masks, range(1, n + 1))
        return np.rint(np.array(cents)).astype(np.int64)
