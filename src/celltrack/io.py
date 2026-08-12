"""Loaders for competition data.

Image volumes are OME-Zarr v3 arrays at path ``0/`` with shape (T, Z, Y, X).
Ground truth is a ``.geff`` directory (a graph on Zarr v3) with:

- ``nodes/ids``                     -> (N,) node ids
- ``nodes/props/{t,z,y,x}/values``  -> (N,) integer centroid coords (voxels)
- ``edges/ids``                     -> (E, 2) (source_id, target_id)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import zarr

# Physical voxel scale (micrometers per voxel), from the competition metric.
SCALE_ZYX = np.array([1.625, 0.40625, 0.40625], dtype=np.float64)


def open_image(zarr_path: str):
    """Open the image array (T, Z, Y, X) inside a ``.zarr`` sample directory.

    Returns a lazy zarr array; index into it to pull individual timepoints so
    we never hold the whole movie in memory.
    """
    grp = zarr.open_group(zarr_path, mode="r")
    return grp["0"]


def read_timepoint(arr, t: int) -> np.ndarray:
    """Return the (Z, Y, X) volume for a single timepoint as a numpy array."""
    return np.asarray(arr[t])


@dataclass
class TrackingGraph:
    """A tracking graph: nodes (with t,z,y,x) and directed temporal edges."""

    node_ids: np.ndarray  # (N,) int
    t: np.ndarray  # (N,) int
    z: np.ndarray  # (N,) float
    y: np.ndarray  # (N,) float
    x: np.ndarray  # (N,) float
    edges: np.ndarray  # (E, 2) int  (source_id, target_id)
    meta: dict = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def coords_by_id(self) -> dict:
        """Map node_id -> (t, z, y, x)."""
        return {
            int(nid): (int(tt), float(zz), float(yy), float(xx))
            for nid, tt, zz, yy, xx in zip(
                self.node_ids, self.t, self.z, self.y, self.x
            )
        }


def _read_geff_array(geff_path: str, rel: str) -> np.ndarray:
    """Read one zarr array inside a .geff directory by relative path."""
    arr = zarr.open_array(os.path.join(geff_path, rel), mode="r")
    return np.asarray(arr[:])


def read_geff_meta(geff_path: str) -> dict:
    """Read the geff metadata and surface useful fields at the top level.

    The estimated total node count lives at
    ``attributes.geff.extra.estimated_number_of_nodes``.
    """
    root = os.path.join(geff_path, "zarr.json")
    meta: dict = {}
    if os.path.exists(root):
        with open(root) as f:
            data = json.load(f)
        geff = data.get("attributes", {}).get("geff", {})
        meta.update(geff)
        extra = geff.get("extra") or {}
        if "estimated_number_of_nodes" in extra:
            meta["estimated_number_of_nodes"] = extra["estimated_number_of_nodes"]
    return meta


def load_geff(geff_path: str) -> TrackingGraph:
    """Load a ground-truth ``.geff`` directory into a TrackingGraph."""
    node_ids = _read_geff_array(geff_path, "nodes/ids").astype(np.int64)
    t = _read_geff_array(geff_path, "nodes/props/t/values").astype(np.int64)
    z = _read_geff_array(geff_path, "nodes/props/z/values").astype(np.float64)
    y = _read_geff_array(geff_path, "nodes/props/y/values").astype(np.float64)
    x = _read_geff_array(geff_path, "nodes/props/x/values").astype(np.float64)

    try:
        edges = _read_geff_array(geff_path, "edges/ids").astype(np.int64)
        if edges.ndim == 1:
            edges = edges.reshape(-1, 2)
    except Exception:
        edges = np.zeros((0, 2), dtype=np.int64)

    return TrackingGraph(
        node_ids=node_ids, t=t, z=z, y=y, x=x, edges=edges,
        meta=read_geff_meta(geff_path),
    )
