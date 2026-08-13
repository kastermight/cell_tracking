"""Cheap post-processing tricks to boost tracking precision/score.

These operate on a TrackingGraph after linking and are designed to remove
false-positive edges (which hurt the sparse-GT edge Jaccard) without losing
true detections of the tracked cells.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .io import TrackingGraph


def _adjacency(edges):
    out = defaultdict(list)
    inc = defaultdict(list)
    for s, d in edges:
        out[int(s)].append(int(d))
        inc[int(d)].append(int(s))
    return out, inc


def filter_short_tracks(graph: TrackingGraph, min_len: int = 3) -> TrackingGraph:
    """Remove connected components (tracks) spanning fewer than ``min_len`` nodes.

    Real tracked cells persist over many frames; spurious detections tend to
    form short, isolated fragments. Dropping short components removes many
    false-positive edges/nodes cheaply.
    """
    if graph.num_edges == 0:
        return graph
    # Undirected connected components over the edge set.
    adj = defaultdict(set)
    for s, d in graph.edges:
        adj[int(s)].add(int(d))
        adj[int(d)].add(int(s))
    id_to_idx = {int(n): i for i, n in enumerate(graph.node_ids)}

    seen = set()
    keep_nodes = set()
    for n in graph.node_ids:
        n = int(n)
        if n in seen:
            continue
        # BFS component.
        comp = []
        stack = [n]
        seen.add(n)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        # Component temporal span = number of distinct nodes (proxy for length).
        if len(comp) >= min_len:
            keep_nodes.update(comp)

    keep_mask = np.array([int(n) in keep_nodes for n in graph.node_ids], dtype=bool)
    kept_ids = set(int(n) for n in graph.node_ids[keep_mask])
    new_edges = np.array([[int(s), int(d)] for s, d in graph.edges
                          if int(s) in kept_ids and int(d) in kept_ids], dtype=np.int64)
    if new_edges.size == 0:
        new_edges = np.zeros((0, 2), np.int64)
    return TrackingGraph(
        node_ids=graph.node_ids[keep_mask], t=graph.t[keep_mask],
        z=graph.z[keep_mask], y=graph.y[keep_mask], x=graph.x[keep_mask],
        edges=new_edges, meta=graph.meta,
    )


def prune_redundant_edges(graph: TrackingGraph, max_children: int = 2) -> TrackingGraph:
    """Cap out-degree; keep at most ``max_children`` outgoing edges per node.

    (Kept simple: no geometric criterion; just bounds fan-out to reduce FP.)
    """
    if graph.num_edges == 0:
        return graph
    out = defaultdict(list)
    for s, d in graph.edges:
        out[int(s)].append(int(d))
    new_edges = []
    for s, ds in out.items():
        for d in ds[:max_children]:
            new_edges.append((s, d))
    ne = np.array(new_edges, np.int64) if new_edges else np.zeros((0, 2), np.int64)
    return TrackingGraph(
        node_ids=graph.node_ids, t=graph.t, z=graph.z, y=graph.y, x=graph.x,
        edges=ne, meta=graph.meta,
    )
