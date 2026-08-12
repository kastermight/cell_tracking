"""Link per-timepoint detections into a tracking graph.

Approach: greedy/optimal nearest-neighbour linking between consecutive frames in
physical (micrometer) space, with a gating distance. Divisions are allowed by
letting a parent in frame t connect to up to two children in frame t+1 when a
second child is close and otherwise unmatched.

This is a training-free baseline that produces a valid graph for every sample.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .io import SCALE_ZYX, TrackingGraph


def link_frames(
    detections: dict[int, np.ndarray],
    max_link_um: float = 6.0,
    allow_division: bool = True,
    division_max_um: float = 6.0,
) -> TrackingGraph:
    """Link detections across frames.

    Parameters
    ----------
    detections : dict t -> (M_t, 3) integer (z, y, x) centroids.
    max_link_um : gating distance for a temporal link (micrometers).

    Returns a TrackingGraph with globally-unique node ids.
    """
    times = sorted(detections.keys())

    node_id = {}  # (t, local_idx) -> global id
    rows_t, rows_z, rows_y, rows_x, rows_id = [], [], [], [], []
    next_id = 1
    for t in times:
        pts = detections[t]
        for i, (z, y, x) in enumerate(pts):
            node_id[(t, i)] = next_id
            rows_id.append(next_id)
            rows_t.append(t)
            rows_z.append(float(z))
            rows_y.append(float(y))
            rows_x.append(float(x))
            next_id += 1

    edges = []
    for a, b in zip(times[:-1], times[1:]):
        if b != a + 1:
            # Only link consecutive timepoints.
            continue
        pa = detections[a]
        pb = detections[b]
        if len(pa) == 0 or len(pb) == 0:
            continue
        _link_pair(
            pa, pb, a, b, node_id, edges, max_link_um, allow_division, division_max_um
        )

    return TrackingGraph(
        node_ids=np.array(rows_id, dtype=np.int64),
        t=np.array(rows_t, dtype=np.int64),
        z=np.array(rows_z, dtype=np.float64),
        y=np.array(rows_y, dtype=np.float64),
        x=np.array(rows_x, dtype=np.float64),
        edges=np.array(edges, dtype=np.int64) if edges else np.zeros((0, 2), np.int64),
    )


def _link_pair(pa, pb, a, b, node_id, edges, max_link_um, allow_division, division_max_um):
    sa = pa.astype(np.float64) * SCALE_ZYX
    sb = pb.astype(np.float64) * SCALE_ZYX

    # Optimal assignment on gated distance.
    cost = np.full((len(sa), len(sb)), 1e6, dtype=np.float64)
    tree = cKDTree(sb)
    for i, p in enumerate(sa):
        idx = tree.query_ball_point(p, max_link_um)
        if idx:
            d = np.linalg.norm(sb[idx] - p, axis=1)
            cost[i, idx] = d
    ri, ci = linear_sum_assignment(cost)
    matched_b = set()
    matched_a = set()
    for i, j in zip(ri, ci):
        if cost[i, j] <= max_link_um:
            edges.append((node_id[(a, i)], node_id[(b, j)]))
            matched_a.add(i)
            matched_b.add(j)

    if not allow_division:
        return

    # Division: for each unmatched child in b, attach to the nearest matched
    # parent in a within division_max_um (parent gains a 2nd outgoing edge).
    unmatched_b = [j for j in range(len(sb)) if j not in matched_b]
    if not unmatched_b or not matched_a:
        return
    parents = sorted(matched_a)
    ptree = cKDTree(sa[parents])
    for j in unmatched_b:
        d, k = ptree.query(sb[j], k=1)
        if d <= division_max_um:
            pi = parents[k]
            edges.append((node_id[(a, pi)], node_id[(b, j)]))
            matched_b.add(j)
