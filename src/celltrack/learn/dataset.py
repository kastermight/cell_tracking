"""Point-supervised 3D heatmap dataset for cell detection.

The GT is *sparse* (~2.8% of cells labeled) and sometimes spatially/temporally
partial. So we train a heatmap regressor with a positive-unlabeled (PU) mask:

- For each GT centroid we render a small anisotropic 3D Gaussian into a target
  heatmap. Voxels near a GT point are POSITIVE (target ~1 at the peak).
- Everywhere else is UNLABELED, not hard-negative: we down-weight the background
  loss so the model is not forced to erase the (unlabeled) real cells.

We sample patches centered on GT points (guarantees signal) plus a fraction of
random patches (gives some background context).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from ..io import SCALE_ZYX, open_image, read_timepoint, load_geff


@dataclass
class PatchConfig:
    patch_zyx: tuple[int, int, int] = (32, 96, 96)
    sigma_um: float = 2.0          # heatmap blob radius in physical units
    pos_radius_um: float = 4.0     # radius of the "positive" (fully-weighted) region
    bg_weight: float = 0.05        # loss weight for unlabeled background voxels
    frac_random: float = 0.25      # fraction of patches that are random (not GT-centered)
    norm_clip_pct: float = 99.7    # intensity normalization upper percentile


def _normalize(vol: np.ndarray, clip_pct: float) -> np.ndarray:
    """Robust per-volume standardization that preserves dim-cell contrast.

    The GT-tracked cells are often DIM (near the volume median), so a
    ``(v-min)/(p99.7-min)`` min-max scaling compresses them into a tiny value
    range near 0. Instead we z-score by the median and a robust spread (IQR),
    which keeps contrast around the median where the dim cells live, then map
    to a bounded non-negative range for the network.

    ``clip_pct`` is retained for API compatibility but no longer used as the
    scaling anchor; the output is clipped to a symmetric robust-sigma range.
    """
    vol = vol.astype(np.float32)
    med = float(np.median(vol))
    q25, q75 = np.percentile(vol, [25, 75])
    iqr = float(q75 - q25)
    scale = iqr / 1.349 if iqr > 1e-6 else (float(vol.std()) or 1.0)
    z = (vol - med) / scale
    # Keep ~[-2, +6] sigma: dim cells sit slightly above median, bright
    # structures saturate. Shift to [0, 1] so the network sees non-negative input.
    z = np.clip(z, -2.0, 6.0)
    return ((z + 2.0) / 8.0).astype(np.float32)


def _gaussian_patch(shape, center_zyx, sigma_vox):
    """Render a single anisotropic Gaussian into an array of `shape`.

    Returns the max-combined contribution for one point (peak = 1.0).
    """
    zc, yc, xc = center_zyx
    zz = np.arange(shape[0])[:, None, None]
    yy = np.arange(shape[1])[None, :, None]
    xx = np.arange(shape[2])[None, None, :]
    d2 = (
        ((zz - zc) / sigma_vox[0]) ** 2
        + ((yy - yc) / sigma_vox[1]) ** 2
        + ((xx - xc) / sigma_vox[2]) ** 2
    )
    return np.exp(-0.5 * d2)


class HeatmapPatchDataset(Dataset):
    """Yields (image_patch, target_heatmap, weight_mask) tensors of shape (1,Z,Y,X).

    Each dataset item is one (sample, timepoint) with >=1 GT node; we draw one
    random patch per __getitem__ call (either GT-centered or random).
    """

    def __init__(self, sample_paths: list[str], cfg: PatchConfig | None = None,
                 rng_seed: int = 0, cache_dir: str | None = None):
        self.cfg = cfg or PatchConfig()
        self.rng = np.random.default_rng(rng_seed)
        self.sigma_vox = self.cfg.sigma_um / SCALE_ZYX
        self.pos_radius_vox = self.cfg.pos_radius_um / SCALE_ZYX
        # Optional on-disk cache of normalized (sample,t) volumes. This removes
        # the per-getitem zarr decompression + median/IQR normalization that was
        # the CPU bottleneck (GPU sat at ~15% util). Pre-warm with warm_cache().
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        # Index every (sample, t) that has at least one GT node.
        self.items = []  # list of (img_path, geff coords dict per t)
        self._cache = {}  # img_path -> lazy zarr array
        for zarr_path in sample_paths:
            geff_path = zarr_path.replace(".zarr", ".geff")
            if not os.path.isdir(geff_path):
                continue
            gt = load_geff(geff_path)
            if gt.num_nodes == 0:
                continue
            by_t: dict[int, list] = {}
            for tt, zz, yy, xx in zip(gt.t, gt.z, gt.y, gt.x):
                by_t.setdefault(int(tt), []).append((float(zz), float(yy), float(xx)))
            for tt, pts in by_t.items():
                self.items.append((zarr_path, tt, np.array(pts, dtype=np.float32)))

    def __len__(self):
        return len(self.items)

    def _arr(self, path):
        if path not in self._cache:
            self._cache[path] = open_image(path)
        return self._cache[path]

    def _norm_volume(self, zarr_path, t):
        """Return the normalized (Z,Y,X) volume for (sample, t), using the
        on-disk cache when configured."""
        if self.cache_dir:
            key = os.path.basename(zarr_path).replace(".zarr", "")
            path = os.path.join(self.cache_dir, f"{key}_t{t}.npy")
            if os.path.exists(path):
                return np.load(path)
            vol = _normalize(read_timepoint(self._arr(zarr_path), t), self.cfg.norm_clip_pct)
            np.save(path, vol.astype(np.float32))
            return vol
        return _normalize(read_timepoint(self._arr(zarr_path), t), self.cfg.norm_clip_pct)

    def warm_cache(self):
        """Pre-compute and store all normalized (sample,t) volumes to disk.

        Run once before training on a many-CPU box; afterwards __getitem__ just
        loads a small .npy, keeping the GPU fed. No-op if cache_dir is unset.
        """
        if not self.cache_dir:
            return
        seen = set()
        for zarr_path, t, _ in self.items:
            k = (zarr_path, t)
            if k in seen:
                continue
            seen.add(k)
            self._norm_volume(zarr_path, t)

    def _sample_origin(self, vol_shape, pts):
        pz, py, px = self.cfg.patch_zyx
        Z, Y, X = vol_shape
        if self.rng.random() < self.cfg.frac_random or len(pts) == 0:
            oz = self.rng.integers(0, max(1, Z - pz + 1))
            oy = self.rng.integers(0, max(1, Y - py + 1))
            ox = self.rng.integers(0, max(1, X - px + 1))
        else:
            c = pts[self.rng.integers(0, len(pts))]
            oz = int(np.clip(round(c[0]) - pz // 2, 0, max(0, Z - pz)))
            oy = int(np.clip(round(c[1]) - py // 2, 0, max(0, Y - py)))
            ox = int(np.clip(round(c[2]) - px // 2, 0, max(0, X - px)))
        return int(oz), int(oy), int(ox)

    def __getitem__(self, idx):
        cfg = self.cfg
        pz, py, px = cfg.patch_zyx
        zarr_path, t, pts = self.items[idx]
        vol = self._norm_volume(zarr_path, t)  # (Z, Y, X), normalized

        oz, oy, ox = self._sample_origin(vol.shape, pts)
        patch = vol[oz:oz + pz, oy:oy + py, ox:ox + px]
        # Pad if near border.
        if patch.shape != (pz, py, px):
            pad = [(0, pz - patch.shape[0]), (0, py - patch.shape[1]), (0, px - patch.shape[2])]
            patch = np.pad(patch, pad, mode="constant")

        target = np.zeros((pz, py, px), dtype=np.float32)
        weight = np.full((pz, py, px), cfg.bg_weight, dtype=np.float32)

        # Points falling inside this patch.
        for (zc, yc, xc) in pts:
            lz, ly, lx = zc - oz, yc - oy, xc - ox
            if -3 <= lz <= pz + 3 and -3 <= ly <= py + 3 and -3 <= lx <= px + 3:
                g = _gaussian_patch((pz, py, px), (lz, ly, lx), self.sigma_vox)
                np.maximum(target, g, out=target)
                # Full weight in a physical-radius ball around the point.
                zz = np.arange(pz)[:, None, None]
                yy = np.arange(py)[None, :, None]
                xx = np.arange(px)[None, None, :]
                ball = (
                    ((zz - lz) / self.pos_radius_vox[0]) ** 2
                    + ((yy - ly) / self.pos_radius_vox[1]) ** 2
                    + ((xx - lx) / self.pos_radius_vox[2]) ** 2
                ) <= 1.0
                weight[ball] = 1.0

        x = torch.from_numpy(patch[None]).float()
        y = torch.from_numpy(target[None]).float()
        w = torch.from_numpy(weight[None]).float()
        return x, y, w
