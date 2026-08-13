"""Motion-aware greedy linker.

Extends the distance-only greedy linker with a velocity-continuity term: each
active track predicts its next position from its recent velocity, and the
assignment cost penalizes deviation from that prediction. This helps the true
next-frame cell win over nearby static noise detections -- the dominant
remaining error once detection recall is high.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .io import SCALE_ZYX, TrackingGraph


def link_frames_motion(detections: dict[int, np.ndarray],
                       max_link_um: float = 8.0,
                       motion_weight: float = 0.5,
                       max_motion_um: float = 12.0) -> TrackingGraph:
    """Link detections with a motion-continuity cost.

    cost(i,j) = ||b_j - a_i|| + motion_weight * ||b_j - predicted_i||
    where predicted_i = a_i + velocity_i (velocity from the track's last step).
    Gated by max_link_um on raw distance.
    """
    times = sorted(detections.keys())

    node_id = {}
    rows_id, rows_t, rows_z, rows_y, rows_x = [], [], [], [], []
    next_id = 1
    for t in times:
        for i, (z, y, x) in enumerate(detections[t]):
            node_id[(t, i)] = next_id
            rows_id.append(next_id); rows_t.append(t)
            rows_z.append(float(z)); rows_y.append(float(y)); rows_x.append(float(x))
            next_id += 1

    # velocity[(t, i)] = last-step velocity (um) of the track ending at det i in frame t
    velocity: dict[tuple[int, int], np.ndarray] = {}
    edges = []
    for a, b in zip(times[:-1], times[1:]):
        if b != a + 1:
            continue
        pa, pb = detections[a], detections[b]
        if len(pa) == 0 or len(pb) == 0:
            continue
        sa = pa.astype(np.float64) * SCALE_ZYX
        sb = pb.astype(np.float64) * SCALE_ZYX

        cost = np.full((len(sa), len(sb)), 1e6, dtype=np.float64)
        tree = cKDTree(sb)
        for i, p in enumerate(sa):
            idx = tree.query_ball_point(p, max_link_um)
            if not idx:
                continue
            d = np.linalg.norm(sb[idx] - p, axis=1)
            v = velocity.get((a, i))
            if v is not None:
                pred = p + v
                dm = np.linalg.norm(sb[idx] - pred, axis=1)
                dm = np.minimum(dm, max_motion_um)
                cost[i, idx] = d + motion_weight * dm
            else:
                cost[i, idx] = d

        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            if cost[i, j] <= max_link_um + motion_weight * max_motion_um:
                if np.linalg.norm(sb[j] - sa[i]) > max_link_um:
                    continue
                edges.append((node_id[(a, i)], node_id[(b, j)]))
                velocity[(b, j)] = sb[j] - sa[i]

    return TrackingGraph(
        node_ids=np.array(rows_id, np.int64), t=np.array(rows_t, np.int64),
        z=np.array(rows_z), y=np.array(rows_y), x=np.array(rows_x),
        edges=np.array(edges, np.int64) if edges else np.zeros((0, 2), np.int64),
    )
