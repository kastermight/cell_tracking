"""Run the pipeline on downloaded train samples and score with the local metric."""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import pickle
import time

from celltrack import metric, track
from celltrack.io import load_geff
from celltrack.pipeline import PipelineConfig, detect_all_frames


def _detect_cached(zpath, cfg):
    """Detect all frames, caching by (sample, detection params)."""
    key = f"{os.path.basename(zpath)}|{cfg.smooth_um}|{cfg.fg_quantile}|{cfg.min_distance_um}|{cfg.min_intensity}"
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    os.makedirs(".cache", exist_ok=True)
    cpath = os.path.join(".cache", f"det_{h}.pkl")
    if os.path.exists(cpath):
        with open(cpath, "rb") as f:
            return pickle.load(f)
    det = detect_all_frames(zpath, cfg)
    with open(cpath, "wb") as f:
        pickle.dump(det, f)
    return det


def find_samples(data_dir: str):
    out = []
    for z in sorted(glob.glob(os.path.join(data_dir, "*.zarr"))):
        base = z[: -len(".zarr")]
        g = base + ".geff"
        if os.path.isdir(g):
            out.append((os.path.basename(base), z, g))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/train")
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--fg-quantile", type=float, default=0.90)
    ap.add_argument("--smooth-um", type=float, default=1.5)
    ap.add_argument("--min-distance-um", type=float, default=1.5)
    ap.add_argument("--max-link-um", type=float, default=8.0)
    ap.add_argument("--division-max-um", type=float, default=6.0)
    ap.add_argument("--no-division", action="store_true")
    ap.add_argument("--official", action="store_true", help="Also score with the official metric.")
    args = ap.parse_args()

    cfg = PipelineConfig(
        smooth_um=args.smooth_um,
        fg_quantile=args.fg_quantile,
        min_distance_um=args.min_distance_um,
        max_link_um=args.max_link_um,
        division_max_um=args.division_max_um,
        allow_division=not args.no_division,
    )

    samples = find_samples(args.data_dir)
    if args.samples:
        samples = [s for s in samples if s[0] in set(args.samples)]

    results = []
    official_rows = []
    for name, zpath, gpath in samples:
        t0 = time.time()
        det = _detect_cached(zpath, cfg)
        pred = track.link_frames(
            det,
            max_link_um=cfg.max_link_um,
            allow_division=cfg.allow_division,
            division_max_um=cfg.division_max_um,
        )
        gt = load_geff(gpath)
        res = metric.score_sample(gt, pred)
        results.append(res)
        ej = res["edge"]
        line = (
            f"{name}: pred_nodes={pred.num_nodes} pred_edges={pred.num_edges} "
            f"| GT nodes={gt.num_nodes} edges={gt.num_edges} est={gt.meta.get('estimated_number_of_nodes')} "
            f"| matches={res['n_matches']} "
            f"edge TP/FP/FN={ej['tp']}/{ej['fp']}/{ej['fn']} raw={ej['raw_jaccard']:.3f} "
            f"pen={ej['penalty']:.3f} adj={ej['adjusted_jaccard']:.3f}"
        )
        if args.official:
            from celltrack.official_adapter import to_tracksdata, load_gt_tracksdata
            from tracking_cellmot.metrics import evaluate, per_sample_metrics, node_recall as nr
            SCALE = (1.625, 0.40625, 0.40625)
            pg = to_tracksdata(pred)
            gg = load_gt_tracksdata(gpath)
            er = evaluate(pg, gg, scale=SCALE)
            recall = nr(pg, gg)
            row = per_sample_metrics(er, float(gt.meta.get("estimated_number_of_nodes") or gt.num_nodes), recall)
            official_rows.append(row)
            line += (
                f" || OFFICIAL edge TP/FP/FN={er.edge_tp}/{er.edge_fp}/{er.edge_fn} "
                f"J={row['edge_jaccard']:.3f} adj={row['adj_edge_jaccard']:.3f} recall={recall:.3f}"
            )
        line += f" | {time.time()-t0:.1f}s"
        print(line, flush=True)

    agg = metric.aggregate(results)
    print("=" * 60)
    print(f"[MINE] Edge Jaccard:     {agg['edge_jaccard']:.4f}")
    print(f"[MINE] Division Jaccard: {agg['division_jaccard']:.4f}")
    print(f"[MINE] FINAL SCORE:      {agg['score']:.4f}")
    if args.official and official_rows:
        from tracking_cellmot.metrics import summarise
        s = summarise(official_rows)
        print(f"[OFFICIAL] edge_jaccard={s['edge_jaccard']:.4f} adj_edge_jaccard={s['adj_edge_jaccard']:.4f} "
              f"node_recall={s['node_recall']:.3f} score={s['score']:.4f}")


if __name__ == "__main__":
    main()
