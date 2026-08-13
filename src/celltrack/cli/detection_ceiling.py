"""Diagnose the detection ceiling: what edge Jaccard is even achievable given
the current detections, regardless of linker quality.

For each GT node, check if some detection matches it within MAX_MATCH_UM per
timepoint (optimal assignment). A GT edge is 'recoverable' only if BOTH its
endpoints have a matched detection. The fraction of recoverable GT edges is the
upper bound on edge-recall for ANY linker on these detections.
"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ..io import SCALE_ZYX, load_geff
from ..metric import MAX_MATCH_UM


def detection_recall(gt, dets):
    """Return (matched_gt_node_ids set, per-t stats)."""
    gt_by_t = {}
    for nid, tt, zz, yy, xx in zip(gt.node_ids, gt.t, gt.z, gt.y, gt.x):
        gt_by_t.setdefault(int(tt), []).append((int(nid), zz, yy, xx))

    matched = set()
    for t, gl in gt_by_t.items():
        pts = dets.get(t)
        if pts is None or len(pts) == 0:
            continue
        gt_ids = [g[0] for g in gl]
        gt_zyx = np.array([g[1:] for g in gl], float) * SCALE_ZYX
        pr_zyx = pts.astype(float) * SCALE_ZYX
        tree = cKDTree(pr_zyx)
        cost = np.full((len(gt_zyx), len(pr_zyx)), MAX_MATCH_UM * 10, float)
        any_pair = False
        for gi, g in enumerate(gt_zyx):
            idx = tree.query_ball_point(g, MAX_MATCH_UM)
            if idx:
                any_pair = True
                cost[gi, idx] = np.linalg.norm(pr_zyx[idx] - g, axis=1)
        if not any_pair:
            continue
        r, c = linear_sum_assignment(cost)
        for a, b in zip(r, c):
            if cost[a, b] <= MAX_MATCH_UM:
                matched.add(gt_ids[a])
    return matched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/train")
    ap.add_argument("--val-embryo", default="44b6")
    ap.add_argument("--num-samples", type=int, default=3)
    ap.add_argument("--det-cache", default=".cache/dets")
    args = ap.parse_args()

    from ..pipeline import PipelineConfig
    cfg = PipelineConfig()
    val = sorted(n for n in os.listdir(args.data_dir)
                 if n.endswith(".zarr") and n.startswith(args.val_embryo))[: args.num_samples]

    tot_edges = tot_recoverable = 0
    for name in val:
        key = name.replace(".zarr", "")
        cache = os.path.join(args.det_cache, f"{key}_q{cfg.fg_quantile}_md{cfg.min_distance_um}.pkl")
        if not os.path.exists(cache):
            print(f"  (no cached detections for {key}; run compare_linkers first)")
            continue
        with open(cache, "rb") as f:
            dets = pickle.load(f)
        gt = load_geff(os.path.join(args.data_dir, name.replace(".zarr", ".geff")))
        matched = detection_recall(gt, dets)
        node_recall = len(matched) / max(1, gt.num_nodes)
        recoverable = sum(1 for s, d in gt.edges
                          if int(s) in matched and int(d) in matched)
        tot_edges += gt.num_edges; tot_recoverable += recoverable
        print(f"{name}: GT nodes={gt.num_nodes} node_recall={node_recall:.3f} "
              f"| GT edges={gt.num_edges} recoverable={recoverable} "
              f"({recoverable/max(1,gt.num_edges):.3f})")

    print(f"\n=== DETECTION CEILING ===")
    print(f"max achievable edge recall (any linker): "
          f"{tot_recoverable}/{tot_edges} = {tot_recoverable/max(1,tot_edges):.3f}")


if __name__ == "__main__":
    main()
