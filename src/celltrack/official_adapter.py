"""Adapter to score our TrackingGraph predictions with the OFFICIAL metric.

Builds a tracksdata InMemoryGraph from our prediction and evaluates it against
the ground-truth .geff using tracking_cellmot.metrics.evaluate.
"""
from __future__ import annotations

import polars as pl
import tracksdata as td

from .io import TrackingGraph


def to_tracksdata(graph: TrackingGraph) -> td.graph.InMemoryGraph:
    """Convert our TrackingGraph to a tracksdata InMemoryGraph.

    Node ids are reassigned by tracksdata; we remap our edge endpoints
    accordingly (matching is spatial, not id-based).
    """
    g = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        g.add_node_attr_key(key, pl.Float64, -999999.0)

    node_dicts = [
        {"t": int(t), "z": float(z), "y": float(y), "x": float(x)}
        for t, z, y, x in zip(graph.t, graph.z, graph.y, graph.x)
    ]
    assigned = g.bulk_add_nodes(node_dicts)
    id_map = {int(nid): a for nid, a in zip(graph.node_ids, assigned)}

    if graph.num_edges:
        g.bulk_add_edges(
            [
                {"source_id": id_map[int(s)], "target_id": id_map[int(t)]}
                for s, t in graph.edges
            ]
        )
    return g


def load_gt_tracksdata(geff_path: str):
    res = td.graph.IndexedRXGraph.from_geff(geff_path)
    return res[0] if isinstance(res, tuple) else res
