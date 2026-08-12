"""End-to-end pipeline: image .zarr -> detections per frame -> tracking graph."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import detect, track
from .io import TrackingGraph, open_image, read_timepoint


@dataclass
class PipelineConfig:
    smooth_um: float = 1.5
    fg_quantile: float = 0.90
    min_distance_um: float = 1.5
    max_link_um: float = 8.0
    allow_division: bool = True
    division_max_um: float = 6.0
    min_intensity: float | None = None


def detect_all_frames(zarr_path: str, cfg: PipelineConfig, verbose: bool = False):
    arr = open_image(zarr_path)
    T = arr.shape[0]
    detections = {}
    for t in range(T):
        vol = read_timepoint(arr, t)
        pts = detect.detect_cells(
            vol,
            smooth_um=cfg.smooth_um,
            fg_quantile=cfg.fg_quantile,
            min_distance_um=cfg.min_distance_um,
            min_intensity=cfg.min_intensity,
        )
        detections[t] = pts
        if verbose:
            print(f"  t={t:03d} detections={len(pts)}")
    return detections


def run_sample(zarr_path: str, cfg: PipelineConfig | None = None, verbose: bool = False) -> TrackingGraph:
    cfg = cfg or PipelineConfig()
    detections = detect_all_frames(zarr_path, cfg, verbose=verbose)
    graph = track.link_frames(
        detections,
        max_link_um=cfg.max_link_um,
        allow_division=cfg.allow_division,
        division_max_um=cfg.division_max_um,
    )
    return graph
