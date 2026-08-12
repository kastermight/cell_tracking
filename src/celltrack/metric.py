"""Local implementation of the competition metric.

score = adjusted_edge_jaccard + 0.1 * division_jaccard

Matching (per the competition description):
- Predicted nodes are matched to ground-truth nodes *per timepoint* via optimal
  bipartite assignment on scaled centroid distance, with a max match distance of
  7.0 um (physical scale z=1.625, y=x=0.40625 um/voxel).
- A predicted edge is a TP when both endpoints match GT nodes that are connected
  by a GT edge. edge_jaccard = TP / (TP + FP + FN), then adjusted by a penalty on
  over-predicting the total number of nodes.
- A division is a node with >= 2 outgoing edges. For each GT division we check the
  predicted graph for a connected component covering the pre-split node and
  touching both daughter lineages. Division TP/FP/FN -> micro Jaccard.

Ground truth is sparse: only GT nodes participate in matching, so predicted nodes
that don't match any GT node are not penalized as FP in the edge count (they only
feed the node-count over-prediction penalty).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .io import SCALE_ZYX, TrackingGraph

MAX_MATCH_UM = 7.0


def _match_timepoint(gt_zyx: np.ndarray, pr_zyx: np.ndarray, max_dist: float):
    """Optimal bipartite match within max_dist. Returns (gt_idx, pr_idx) arrays."""
    if len(gt_zyx) == 0 or len(pr_zyx) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    # Prune candidate pairs with a KD-tree to keep the cost matrix sparse-ish.
    tree = cKDTree(pr_zyx)
    # Build full cost only over gt points that have a neighbor within max_dist.
    cost = np.full((len(gt_zyx), len(pr_zyx)), max_dist * 10.0, dtype=np.float64)
    any_pair = False
    for gi, g in enumerate(gt_zyx):
        idx = tree.query_ball_point(g, max_dist)
        if idx:
            any_pair = True
            d = np.linalg.norm(pr_zyx[idx] - g, axis=1)
            cost[gi, idx] = d
    if not any_pair:
        return np.array([], dtype=int), np.array([], dtype=int)

    r, c = linear_sum_assignment(cost)
    keep = cost[r, c] <= max_dist
    return r[keep], c[keep]


def match_nodes(gt: TrackingGraph, pr: TrackingGraph, max_dist_um: float = MAX_MATCH_UM):
    """Match predicted nodes to GT nodes per timepoint.

    Returns dict gt_node_id -> pr_node_id for matched pairs.
    """
    gt_by_t = defaultdict(list)
    for nid, tt, zz, yy, xx in zip(gt.node_ids, gt.t, gt.z, gt.y, gt.x):
        gt_by_t[int(tt)].append((int(nid), zz, yy, xx))
    pr_by_t = defaultdict(list)
    for nid, tt, zz, yy, xx in zip(pr.node_ids, pr.t, pr.z, pr.y, pr.x):
        pr_by_t[int(tt)].append((int(nid), zz, yy, xx))

    matches = {}
    for t, gt_list in gt_by_t.items():
        pr_list = pr_by_t.get(t, [])
        if not pr_list:
            continue
        gt_ids = np.array([g[0] for g in gt_list])
        pr_ids = np.array([p[0] for p in pr_list])
        gt_zyx = np.array([g[1:] for g in gt_list], dtype=np.float64) * SCALE_ZYX
        pr_zyx = np.array([p[1:] for p in pr_list], dtype=np.float64) * SCALE_ZYX
        gi, pi = _match_timepoint(gt_zyx, pr_zyx, max_dist_um)
        for a, b in zip(gi, pi):
            matches[int(gt_ids[a])] = int(pr_ids[b])
    return matches


def _edge_set(edges: np.ndarray):
    return {(int(s), int(d)) for s, d in edges}


def edge_jaccard(gt: TrackingGraph, pr: TrackingGraph, matches: dict):
    """Compute edge TP/FP/FN and the adjusted edge Jaccard (sparse GT rule).

    Sparse rule (from the official metric):
    - TP: predicted edge whose both endpoints match GT nodes joined by a GT edge.
    - FN: every GT edge without such a match  =>  FN = |GT edges| - TP.
    - FP: a predicted edge is FP only when there is GT *evidence against* it:
        * its target matches a GT node connected to a different source, or
        * its source matches a GT node connected to a different target.
      All other predicted edges are ignored (not penalised) because GT is sparse.

    Adjustment: adjusted = max(0, jaccard * (1 - a*(T_pred - T_true)/T_true)),
    with a = 0.1 and T_true the estimated total node count.
    """
    gt_edges = _edge_set(gt.edges)
    # GT adjacency for evidence checks.
    gt_out = defaultdict(set)  # gt source -> {gt targets}
    gt_in = defaultdict(set)   # gt target -> {gt sources}
    for s, d in gt.edges:
        gt_out[int(s)].add(int(d))
        gt_in[int(d)].add(int(s))

    pr_to_gt = {v: k for k, v in matches.items()}

    tp = 0
    fp = 0
    tp_gt_edges = set()
    for s, d in pr.edges:
        gs = pr_to_gt.get(int(s))
        gd = pr_to_gt.get(int(d))
        if gs is not None and gd is not None and (gs, gd) in gt_edges:
            tp += 1
            tp_gt_edges.add((gs, gd))
            continue
        # FP only with GT evidence against this predicted edge.
        evidence = False
        if gd is not None and gt_in.get(gd):
            # target matches a GT node connected to a (different) source
            if gs is None or gs not in gt_in[gd]:
                evidence = True
        if not evidence and gs is not None and gt_out.get(gs):
            if gd is None or gd not in gt_out[gs]:
                evidence = True
        if evidence:
            fp += 1

    fn = len(gt_edges) - len(tp_gt_edges)
    denom = tp + fp + fn
    raw = tp / denom if denom else 0.0

    est = gt.meta.get("estimated_number_of_nodes")
    t_true = float(est) if est else float(gt.num_nodes)
    t_pred = float(pr.num_nodes)
    a = 0.1
    penalty = max(0.0, 1.0 - a * (t_pred - t_true) / t_true) if t_true > 0 else 1.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "raw_jaccard": raw,
        "penalty": penalty,
        "adjusted_jaccard": max(0.0, raw * penalty),
        "weight": denom,
    }


def _out_neighbors(edges: np.ndarray):
    out = defaultdict(list)
    for s, d in edges:
        out[int(s)].append(int(d))
    return out


def _divisions(edges: np.ndarray):
    """Return set of node ids that have >= 2 outgoing edges."""
    out = _out_neighbors(edges)
    return {n for n, ds in out.items() if len(ds) >= 2}


def division_stats(gt: TrackingGraph, pr: TrackingGraph, matches: dict):
    """Compute division TP/FP/FN for micro-averaged division Jaccard.

    For each GT division node with two daughter lineages, it's a TP if the
    matched predicted node also divides toward both daughters (i.e. the matched
    predicted node has >=2 outgoing edges whose targets match the GT daughters).
    """
    gt_out = _out_neighbors(gt.edges)
    pr_out = _out_neighbors(pr.edges)
    gt_div = _divisions(gt.edges)
    pr_div = _divisions(pr.edges)
    pr_to_gt = {v: k for k, v in matches.items()}

    tp = 0
    fn = 0
    for gd in gt_div:
        pd = matches.get(gd)
        ok = False
        if pd is not None and pd in pr_div:
            # Check that predicted daughters map back to GT daughters of gd.
            gt_daughters = set(gt_out[gd])
            pred_daughter_gts = {pr_to_gt.get(x) for x in pr_out[pd]}
            if len(gt_daughters & {x for x in pred_daughter_gts if x is not None}) >= 2:
                ok = True
        if ok:
            tp += 1
        else:
            fn += 1

    # FP: predicted divisions whose node matches a GT node that is NOT a division.
    fp = 0
    for pd in pr_div:
        gd = pr_to_gt.get(pd)
        if gd is not None and gd not in gt_div:
            fp += 1

    return {"tp": tp, "fp": fp, "fn": fn}


def score_sample(gt: TrackingGraph, pr: TrackingGraph):
    """Return per-sample components used for aggregation."""
    matches = match_nodes(gt, pr)
    ej = edge_jaccard(gt, pr, matches)
    ds = division_stats(gt, pr, matches)
    return {"edge": ej, "div": ds, "n_matches": len(matches)}


def aggregate(results: list[dict]) -> dict:
    """Aggregate per-sample results into the final competition score.

    - adjusted edge jaccards are weight-averaged by (TP+FP+FN)
    - division jaccard is micro-averaged across all samples
    """
    wsum = sum(r["edge"]["weight"] for r in results)
    if wsum > 0:
        edge = sum(r["edge"]["adjusted_jaccard"] * r["edge"]["weight"] for r in results) / wsum
    else:
        edge = 0.0

    dtp = sum(r["div"]["tp"] for r in results)
    dfp = sum(r["div"]["fp"] for r in results)
    dfn = sum(r["div"]["fn"] for r in results)
    ddenom = dtp + dfp + dfn
    div = dtp / ddenom if ddenom else 0.0

    return {
        "edge_jaccard": edge,
        "division_jaccard": div,
        "score": edge + 0.1 * div,
    }
