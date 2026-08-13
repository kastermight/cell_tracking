"""End-to-end evaluation: learned detector + (greedy | ILP) linker, scored.

Caches the learned detector's detections per sample (GPU inference is the slow
part), then links with both the greedy linker and the ILP global tracker and
reports the competition score for each.

Usage:
    python -m celltrack.cli.eval_full --ckpt .cache/unet_dim.pt --threshold 0.3 \
        --val-embryo 44b6 --num-samples 3 --node-weight -50 --appearance-weight 5
"""
from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np

from .. import track
from ..io import open_image, read_timepoint, load_geff
from ..metric import score_sample, aggregate
from ..pipeline import PipelineConfig
from ..track_ilp import link_frames_ilp, ILPConfig


def cached_learned_dets(zarr_path, ckpt, threshold, min_dist, cache_dir=".cache/dets_learned"):
    os.makedirs(cache_dir, exist_ok=True)
    key = os.path.basename(zarr_path).replace(".zarr", "")
    tag = os.path.basename(ckpt).replace(".pt", "")
    cache = os.path.join(cache_dir, f"{key}_{tag}_t{threshold}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    from ..learn.infer import LearnedDetector
    det = LearnedDetector(ckpt, threshold=threshold, min_distance_um=min_dist)
    arr = open_image(zarr_path)
    dets = {t: det.detect_cells(read_timepoint(arr, t)) for t in range(arr.shape[0])}
    with open(cache, "wb") as f:
        pickle.dump(dets, f)
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=".cache/unet_dim.pt")
    ap.add_argument("--data-dir", default="data/train")
    ap.add_argument("--val-embryo", default="44b6")
    ap.add_argument("--num-samples", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--min-distance-um", type=float, default=3.0)
    ap.add_argument("--node-weight", type=float, default=-50.0)
    ap.add_argument("--appearance-weight", type=float, default=5.0)
    ap.add_argument("--division-weight", type=float, default=1.0)
    ap.add_argument("--max-link-um", type=float, default=8.0)
    ap.add_argument("--delta-t", type=int, default=1)
    ap.add_argument("--n-neighbors", type=int, default=5)
    ap.add_argument("--ilp-timeout", type=float, default=60.0)
    ap.add_argument("--skip-ilp", action="store_true")
    ap.add_argument("--skip-greedy", action="store_true")
    args = ap.parse_args()

    cfg = PipelineConfig()
    ilp_cfg = ILPConfig(max_link_um=args.max_link_um, delta_t=args.delta_t,
                        n_neighbors=args.n_neighbors,
                        node_weight=args.node_weight,
                        appearance_weight=args.appearance_weight,
                        disappearance_weight=args.appearance_weight,
                        division_weight=args.division_weight,
                        timeout=args.ilp_timeout)

    val = sorted(n for n in os.listdir(args.data_dir)
                 if n.endswith(".zarr") and n.startswith(args.val_embryo))[: args.num_samples]
    print(f"eval on {len(val)} held-out '{args.val_embryo}' | ckpt={args.ckpt} thr={args.threshold}")
    print(f"ILP: node_w={args.node_weight} appear={args.appearance_weight} "
          f"div={args.division_weight} delta_t={args.delta_t}\n")

    greedy_res, ilp_res = [], []
    for name in val:
        zp = os.path.join(args.data_dir, name)
        gt = load_geff(zp.replace(".zarr", ".geff"))
        dets = cached_learned_dets(zp, args.ckpt, args.threshold, args.min_distance_um)
        n_det = sum(len(v) for v in dets.values())

        g_greedy = track.link_frames(dets, max_link_um=cfg.max_link_um,
                                     allow_division=cfg.allow_division,
                                     division_max_um=cfg.division_max_um)
        s_greedy = score_sample(gt, g_greedy)
        greedy_res.append(s_greedy)
        print(f"{name}: GT edges={gt.num_edges} dets={n_det}")
        if not args.skip_greedy:
            print(f"  greedy: score_edge={s_greedy['edge']['adjusted_jaccard']:.4f} "
                  f"(tp={s_greedy['edge']['tp']} fp={s_greedy['edge']['fp']} fn={s_greedy['edge']['fn']} "
                  f"raw={s_greedy['edge']['raw_jaccard']:.3f} pen={s_greedy['edge']['penalty']:.3f}) "
                  f"edges={g_greedy.num_edges}")

        if not args.skip_ilp:
            t0 = time.time()
            g_ilp = link_frames_ilp(dets, ilp_cfg)
            dt = time.time() - t0
            s_ilp = score_sample(gt, g_ilp)
            ilp_res.append(s_ilp)
            print(f"  ILP   : score_edge={s_ilp['edge']['adjusted_jaccard']:.4f} "
                  f"(tp={s_ilp['edge']['tp']} fp={s_ilp['edge']['fp']} fn={s_ilp['edge']['fn']} "
                  f"raw={s_ilp['edge']['raw_jaccard']:.3f} pen={s_ilp['edge']['penalty']:.3f}) "
                  f"edges={g_ilp.num_edges} div_tp={s_ilp['div']['tp']} [{dt:.1f}s]")
        print()

    a_g = aggregate(greedy_res)
    print("=== AGGREGATE ===")
    print(f"greedy: score={a_g['score']:.4f} edge={a_g['edge_jaccard']:.4f} div={a_g['division_jaccard']:.4f}")
    if ilp_res:
        a_i = aggregate(ilp_res)
        print(f"ILP   : score={a_i['score']:.4f} edge={a_i['edge_jaccard']:.4f} div={a_i['division_jaccard']:.4f}")
    print("\n(prior best: greedy+classical = 0.402)")


if __name__ == "__main__":
    main()
