"""Write a TrackingGraph (per dataset) to the competition submission CSV.

Submission columns:
  id, dataset, row_type, node_id, t, z, y, x, source_id, target_id

- node rows: row_type=node with node_id,t,z,y,x; source_id/target_id = -1
- edge rows: row_type=edge with source_id,target_id; node_id,t,z,y,x = -1
- id is a consecutive throwaway index across the whole file.
- dataset must match the test folder name (without .zarr).
- every test dataset must appear.
"""
from __future__ import annotations

import csv

from .io import TrackingGraph

HEADER = [
    "id", "dataset", "row_type", "node_id",
    "t", "z", "y", "x", "source_id", "target_id",
]


class SubmissionWriter:
    def __init__(self, path: str):
        self._f = open(path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(HEADER)
        self._id = 0

    def add(self, dataset: str, graph: TrackingGraph) -> None:
        w = self._w
        for nid, t, z, y, x in zip(
            graph.node_ids, graph.t, graph.z, graph.y, graph.x
        ):
            w.writerow([
                self._id, dataset, "node", int(nid),
                int(t), int(round(z)), int(round(y)), int(round(x)), -1, -1,
            ])
            self._id += 1
        for s, d in graph.edges:
            w.writerow([
                self._id, dataset, "edge", -1, -1, -1, -1, -1, int(s), int(d),
            ])
            self._id += 1

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
