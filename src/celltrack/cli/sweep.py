"""Sweep detection + linking params against the OFFICIAL metric, with caching."""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import pickle

from celltrack import detect, track
from celltrack.io import open_image, read_timepoint, load_geff
from celltrack.official_adapter import to_tracksdata, load_gt_tracksdata
from tracking_cellmot.metrics import evaluate, per_sample_metrics, node_recall, summarise

SCALE = (1.625, 0.40625, 0.40625)


def detect_cached(zpath, smooth_um, fg_q, min_dist_um):
    key = f"{os.path.basename(zpath)}|box|{smooth_um}|{fg_q}|{min_dist_um}"
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    os.makedirs(".cache", exist_ok=True)
    cpath = os.path.join(".cache", f"det_{h}.pkl")
    if os.path.exists(cpath):
        return pickle.load(open(cpath, "rb"))
    arr = open_image(zpath)
    det = {}
    for t in range(arr.shape[0]):
        det[t] = detect.detect_cells(
            read_timepoint(arr, t), smooth_um=smooth_um,
            fg_quantile=fg_q, min_distance_um=min_dist_um,
        )
    pickle.dump(det, open(cpath, "wb"))
    return det


def find_samples(data_dir):
    out = []
    for z in sorted(glob.glob(os.path.join(data_dir, "*.zarr"))):
        base = z[: -len(".zarr")]
        if os.path.isdir(base + ".geff"):
            out.append((os.path.basename(base), z, base + ".geff"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/train")
    ap.add_argument("--smooth-um", type=float, default=1.5)
    ap.add_argument("--fg-quantiles", type=float, nargs="+", default=[0.90])
    ap.add_argument("--min-dists", type=float, nargs="+", default=[1.5])
    ap.add_argument("--link-dists", type=float, nargs="+", default=[8.0])
    ap.add_argument("--div-max", type=float, default=6.0)
    args = ap.parse_args()

    samples = find_samples(args.data_dir)
    gts = {n: load_geff(g) for n, _, g in samples}
    gt_graphs = {n: load_gt_tracksdata(g) for n, _, g in samples}

    for fg_q in args.fg_quantiles:
        for md in args.min_dists:
            dets = {n: detect_cached(z, args.smooth_um, fg_q, md) for n, z, _ in samples}
            for ld in args.link_dists:
                rows = []
                detail = []
                for n, _, _ in samples:
                    pred = track.link_frames(dets[n], max_link_um=ld,
                                             allow_division=True, division_max_um=args.div_max)
                    pg = to_tracksdata(pred)
                    er = evaluate(pg, gt_graphs[n], scale=SCALE)
                    rec = node_recall(pg, gt_graphs[n])
                    est = gts[n].meta.get("estimated_number_of_nodes") or gts[n].num_nodes
                    row = per_sample_metrics(er, float(est), rec)
                    rows.append(row)
                    detail.append(f"{n}:adj={row['adj_edge_jaccard']:.3f},rec={rec:.2f},np={er.num_pred_nodes}")
                s = summarise(rows)
                print(f"fg_q={fg_q} min_dist={md} link={ld} | SCORE={s['score']:.4f} "
                      f"adj={s['adj_edge_jaccard']:.4f} recall={s['node_recall']:.3f} | " + " ".join(detail),
                      flush=True)


if __name__ == "__main__":
    main()
