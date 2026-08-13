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
    # Divisions are extremely rare (~0.12% of edges) and predicting them on noisy
    # detections mostly creates false positives, so default to clean 1-in-1-out
    # chains. Post-filter short spurious tracks. Both were net wins on held-out.
    allow_division: bool = False
    division_max_um: float = 6.0
    min_intensity: float | None = None
    min_track_len: int = 3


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
    return link_detections(detections, cfg)


def link_detections(detections: dict, cfg: PipelineConfig | None = None) -> TrackingGraph:
    """Link precomputed detections into a tracking graph, with post-filtering.

    Separated from run_sample so a learned detector's detections can be linked
    with the same tuned defaults (no-division + short-track filtering).
    """
    from .postprocess import filter_short_tracks

    cfg = cfg or PipelineConfig()
    graph = track.link_frames(
        detections,
        max_link_um=cfg.max_link_um,
        allow_division=cfg.allow_division,
        division_max_um=cfg.division_max_um,
    )
    if cfg.min_track_len and cfg.min_track_len > 1:
        graph = filter_short_tracks(graph, cfg.min_track_len)
    return graph
