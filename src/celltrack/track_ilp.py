"""Global tracking via tracksdata's ILP solver.

Drop-in alternative to celltrack.track.link_frames. Instead of greedy
frame-to-frame Hungarian assignment, this builds a candidate-edge graph
(DistanceEdges over one or more frames) and solves a single global
integer-linear-program that jointly chooses links, appearances,
disappearances, and divisions with flow-conservation constraints.

This is the class of tracker (min-cost flow / ILP, e.g. Ultrack / motile)
that competitive solutions use, and it directly targets the failure modes of
greedy linking: long-term trajectory consistency, gap closing (delta_t > 1),
and principled division handling.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import tracksdata as td
from tracksdata.constants import DEFAULT_ATTR_KEYS
from tracksdata.edges import DistanceEdges
from tracksdata.solvers import ILPSolver

from .io import SCALE_ZYX, TrackingGraph


@dataclass
class ILPConfig:
    max_link_um: float = 8.0     # candidate-edge distance gate (physical um)
    n_neighbors: int = 5         # candidate neighbors per node
    delta_t: int = 1             # allow gap-closing across up to delta_t frames
    # Node selection reward: negative so the ILP is incentivized to include
    # detections and build tracks (otherwise the trivial all-zero solution wins).
    # Magnitude is relative to edge distances (um).
    node_weight: float = -10.0
    appearance_weight: float = 1.0
    disappearance_weight: float = 1.0
    division_weight: float = 1.0
    timeout: float | None = 60.0
    num_threads: int = 4


def _build_graph(detections: dict[int, np.ndarray]) -> tuple[td.graph.InMemoryGraph, list, list]:
    """Build an InMemoryGraph with nodes at scaled (um) coordinates.

    Returns (graph, td_ids, node_records) where node_records aligns each
    tracksdata node id with its (t, z, y, x) in *voxel* coordinates so we can
    emit a TrackingGraph in the original coordinate system.
    """
    g = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        g.add_node_attr_key(key, pl.Float64, -1.0)

    node_dicts = []
    node_records = []  # (t, z_vox, y_vox, x_vox)
    for t in sorted(detections.keys()):
        pts = detections[t]
        for (z, y, x) in pts:
            zf, yf, xf = float(z), float(y), float(x)
            node_dicts.append({
                "t": int(t),
                # store physical um coords so Euclidean distance is in um
                "z": zf * SCALE_ZYX[0],
                "y": yf * SCALE_ZYX[1],
                "x": xf * SCALE_ZYX[2],
            })
            node_records.append((int(t), zf, yf, xf))

    td_ids = g.bulk_add_nodes(node_dicts) if node_dicts else []
    return g, list(td_ids), node_records


def link_frames_ilp(detections: dict[int, np.ndarray],
                    cfg: ILPConfig | None = None) -> TrackingGraph:
    cfg = cfg or ILPConfig()
    g, td_ids, node_records = _build_graph(detections)
    n = len(td_ids)

    # Empty / trivial graphs: return nodes with no edges.
    if n == 0:
        return TrackingGraph(
            node_ids=np.zeros(0, np.int64), t=np.zeros(0, np.int64),
            z=np.zeros(0), y=np.zeros(0), x=np.zeros(0),
            edges=np.zeros((0, 2), np.int64))

    edge_op = DistanceEdges(
        distance_threshold=cfg.max_link_um,
        n_neighbors=cfg.n_neighbors,
        delta_t=cfg.delta_t,
    )
    edge_op.add_edges(g)

    solver = ILPSolver(
        edge_weight=DEFAULT_ATTR_KEYS.EDGE_DIST,
        node_weight=cfg.node_weight,
        appearance_weight=cfg.appearance_weight,
        disappearance_weight=cfg.disappearance_weight,
        division_weight=cfg.division_weight,
        num_threads=cfg.num_threads,
        timeout=cfg.timeout,
    )
    solver.solve(g)

    # Map tracksdata node id -> our 1-based output id, and gather coords.
    out_id_of = {int(tid): i + 1 for i, tid in enumerate(td_ids)}
    rows_id, rows_t, rows_z, rows_y, rows_x = [], [], [], [], []
    for i, (tid, rec) in enumerate(zip(td_ids, node_records)):
        rows_id.append(i + 1)
        rows_t.append(rec[0]); rows_z.append(rec[1])
        rows_y.append(rec[2]); rows_x.append(rec[3])

    # Read chosen edges (solution == True).
    edges = []
    edf = g.edge_attrs(attr_keys=[DEFAULT_ATTR_KEYS.EDGE_SOURCE,
                                  DEFAULT_ATTR_KEYS.EDGE_TARGET,
                                  DEFAULT_ATTR_KEYS.SOLUTION])
    if edf.height:
        sol = edf.filter(pl.col(DEFAULT_ATTR_KEYS.SOLUTION))
        for s, d in zip(sol[DEFAULT_ATTR_KEYS.EDGE_SOURCE].to_list(),
                        sol[DEFAULT_ATTR_KEYS.EDGE_TARGET].to_list()):
            si, di = out_id_of.get(int(s)), out_id_of.get(int(d))
            if si is not None and di is not None:
                edges.append((si, di))

    return TrackingGraph(
        node_ids=np.array(rows_id, dtype=np.int64),
        t=np.array(rows_t, dtype=np.int64),
        z=np.array(rows_z, dtype=np.float64),
        y=np.array(rows_y, dtype=np.float64),
        x=np.array(rows_x, dtype=np.float64),
        edges=np.array(edges, dtype=np.int64) if edges else np.zeros((0, 2), np.int64),
    )
