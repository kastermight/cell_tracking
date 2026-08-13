"""Learned detector: 3D U-Net heatmap + peak extraction.

Provides a drop-in replacement for celltrack.detect.detect_cells that uses a
trained UNet3D. Predicts the heatmap over a full (Z,Y,X) volume by tiling with
overlap, then extracts local maxima above a threshold as (z,y,x) centroids.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi

from ..io import SCALE_ZYX
from .model import UNet3D, remap_legacy_state_dict
from .dataset import _normalize


def predict_heatmap(model, vol_norm, patch_zyx=(32, 96, 96), overlap=(8, 24, 24),
                    device="cuda", amp=True):
    """Tile the volume and return a stitched heatmap in [0,1] with same shape."""
    model.eval()
    pz, py, px = patch_zyx
    Z, Y, X = vol_norm.shape
    acc = np.zeros((Z, Y, X), dtype=np.float32)
    cnt = np.zeros((Z, Y, X), dtype=np.float32)

    def starts(size, patch, ov):
        step = max(1, patch - ov)
        s = list(range(0, max(1, size - patch + 1), step))
        if not s or s[-1] != size - patch:
            s.append(max(0, size - patch))
        return sorted(set(s))

    zs, ys, xs = (starts(Z, pz, overlap[0]),
                  starts(Y, py, overlap[1]),
                  starts(X, px, overlap[2]))
    autocast = torch.autocast(device_type="cuda", enabled=(amp and device == "cuda"))
    with torch.no_grad(), autocast:
        for oz in zs:
            for oy in ys:
                for ox in xs:
                    patch = vol_norm[oz:oz + pz, oy:oy + py, ox:ox + px]
                    ps = patch.shape
                    if ps != (pz, py, px):
                        patch = np.pad(patch, [(0, pz - ps[0]), (0, py - ps[1]), (0, px - ps[2])])
                    t = torch.from_numpy(patch[None, None]).float().to(device)
                    out = model(t)[0, 0].float().cpu().numpy()
                    acc[oz:oz + ps[0], oy:oy + ps[1], ox:ox + ps[2]] += out[:ps[0], :ps[1], :ps[2]]
                    cnt[oz:oz + ps[0], oy:oy + ps[1], ox:ox + ps[2]] += 1.0
    cnt[cnt == 0] = 1.0
    return acc / cnt


def peaks_from_heatmap(hm, threshold=0.5, min_distance_um=3.0):
    """Local maxima above `threshold`, separated by ~min_distance in physical space."""
    r = np.maximum(np.round(min_distance_um / SCALE_ZYX).astype(int), 1)
    size = tuple(2 * r + 1)
    mx = ndi.maximum_filter(hm, size=size)
    mask = (hm == mx) & (hm >= threshold)
    peaks = np.argwhere(mask)
    return peaks.astype(np.int64) if len(peaks) else np.zeros((0, 3), np.int64)


def peaks_from_heatmap_scored(hm, threshold=0.5, min_distance_um=3.0, top_k=None):
    """Like peaks_from_heatmap but also returns the heatmap value (confidence)
    at each peak, and optionally keeps only the ``top_k`` most confident peaks.

    Returns (peaks (M,3) int, scores (M,) float).
    """
    r = np.maximum(np.round(min_distance_um / SCALE_ZYX).astype(int), 1)
    size = tuple(2 * r + 1)
    mx = ndi.maximum_filter(hm, size=size)
    mask = (hm == mx) & (hm >= threshold)
    peaks = np.argwhere(mask)
    if len(peaks) == 0:
        return np.zeros((0, 3), np.int64), np.zeros((0,), np.float32)
    scores = hm[peaks[:, 0], peaks[:, 1], peaks[:, 2]]
    order = np.argsort(-scores)
    if top_k is not None and len(order) > top_k:
        order = order[:top_k]
    return peaks[order].astype(np.int64), scores[order].astype(np.float32)


class LearnedDetector:
    def __init__(self, ckpt_path: str, device: str | None = None, base: int = 16,
                 depth: int = 3, threshold: float = 0.2, min_distance_um: float = 3.0):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(ckpt_path, map_location=self.device)
        sd = state["model"] if "model" in state else state
        # Infer base/depth from checkpoint config when available.
        cfg = state.get("cfg", {}) if isinstance(state, dict) else {}
        base = cfg.get("base", base)
        self.model = UNet3D(base=base, depth=depth).to(self.device)
        self.model.load_state_dict(remap_legacy_state_dict(sd, depth=depth))
        self.threshold = threshold
        self.min_distance_um = min_distance_um
        self.norm_clip_pct = 99.7

    def detect_cells(self, vol: np.ndarray) -> np.ndarray:
        vn = _normalize(vol, self.norm_clip_pct)
        hm = predict_heatmap(self.model, vn, device=self.device)
        return peaks_from_heatmap(hm, self.threshold, self.min_distance_um)
