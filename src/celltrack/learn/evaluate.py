"""Evaluate a trained detector vs the classical baseline on held-out samples.

Runs both detectors through the same linking + scoring pipeline and reports the
competition score per sample and aggregated.

Usage:
    python -m celltrack.learn.evaluate --ckpt .cache/unet.pt --val-embryo 44b6 \
        --num-samples 3 --threshold 0.5
"""
from __future__ import annotations

import argparse
import os
import time

from .. import detect as classical_detect
from .. import track
from ..io import open_image, read_timepoint, load_geff
from ..metric import score_sample, aggregate
from ..pipeline import PipelineConfig
from .infer import LearnedDetector


def _graph_from_detections(dets, cfg):
    return track.link_frames(dets, max_link_um=cfg.max_link_um,
                             allow_division=cfg.allow_division,
                             division_max_um=cfg.division_max_um)


def run_classical(zarr_path, cfg):
    arr = open_image(zarr_path)
    dets = {}
    for t in range(arr.shape[0]):
        vol = read_timepoint(arr, t)
        dets[t] = classical_detect.detect_cells(
            vol, smooth_um=cfg.smooth_um, fg_quantile=cfg.fg_quantile,
            min_distance_um=cfg.min_distance_um)
    return _graph_from_detections(dets, cfg)


def run_learned(zarr_path, detector, cfg):
    arr = open_image(zarr_path)
    dets = {}
    for t in range(arr.shape[0]):
        vol = read_timepoint(arr, t)
        dets[t] = detector.detect_cells(vol)
    return _graph_from_detections(dets, cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=".cache/unet.pt")
    ap.add_argument("--data-dir", default="data/train")
    ap.add_argument("--val-embryo", default="44b6")
    ap.add_argument("--num-samples", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-distance-um", type=float, default=3.0)
    ap.add_argument("--base", type=int, default=16)
    args = ap.parse_args()

    cfg = PipelineConfig()
    val = sorted(n for n in os.listdir(args.data_dir)
                 if n.endswith(".zarr") and n.startswith(args.val_embryo))
    val = val[: args.num_samples]
    print(f"evaluating on {len(val)} held-out '{args.val_embryo}' samples: {val}")

    detector = LearnedDetector(args.ckpt, base=args.base, threshold=args.threshold,
                               min_distance_um=args.min_distance_um)

    cls_res, lrn_res = [], []
    for name in val:
        zp = os.path.join(args.data_dir, name)
        gt = load_geff(zp.replace(".zarr", ".geff"))

        t0 = time.time()
        g_cls = run_classical(zp, cfg)
        s_cls = score_sample(gt, g_cls)
        t1 = time.time()
        g_lrn = run_learned(zp, detector, cfg)
        s_lrn = score_sample(gt, g_lrn)
        t2 = time.time()
        cls_res.append(s_cls); lrn_res.append(s_lrn)
        print(f"\n{name}: GT nodes={gt.num_nodes} edges={gt.num_edges}")
        print(f"  classical: nodes={g_cls.num_nodes:6d} "
              f"adj_edge_jac={s_cls['edge']['adjusted_jaccard']:.4f} "
              f"(tp={s_cls['edge']['tp']} fp={s_cls['edge']['fp']} fn={s_cls['edge']['fn']}) "
              f"[{t1-t0:.1f}s]")
        print(f"  learned  : nodes={g_lrn.num_nodes:6d} "
              f"adj_edge_jac={s_lrn['edge']['adjusted_jaccard']:.4f} "
              f"(tp={s_lrn['edge']['tp']} fp={s_lrn['edge']['fp']} fn={s_lrn['edge']['fn']}) "
              f"[{t2-t1:.1f}s]")

    a_cls = aggregate(cls_res)
    a_lrn = aggregate(lrn_res)
    print("\n=== AGGREGATE ===")
    print(f"classical: score={a_cls['score']:.4f} edge={a_cls['edge_jaccard']:.4f} "
          f"div={a_cls['division_jaccard']:.4f}")
    print(f"learned  : score={a_lrn['score']:.4f} edge={a_lrn['edge_jaccard']:.4f} "
          f"div={a_lrn['division_jaccard']:.4f}")


if __name__ == "__main__":
    main()
