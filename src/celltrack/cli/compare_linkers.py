"""Compare greedy vs ILP linker on the SAME cached detections.

Isolates the effect of the linker: detects once per sample (classical detector,
cached to .cache/), then links with both celltrack.track.link_frames (greedy)
and celltrack.track_ilp.link_frames_ilp (global ILP), scoring each.

Usage:
    python -m celltrack.cli.compare_linkers --val-embryo 44b6 --num-samples 3
"""
from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np

from .. import detect as classical_detect
from .. import track
from ..io import open_image, read_timepoint, load_geff
from ..metric import score_sample, aggregate
from ..pipeline import PipelineConfig
from ..track_ilp import link_frames_ilp, ILPConfig


def cached_detections(zarr_path, cfg, cache_dir=".cache/dets"):
    os.makedirs(cache_dir, exist_ok=True)
    key = os.path.basename(zarr_path).replace(".zarr", "")
    cache = os.path.join(cache_dir, f"{key}_q{cfg.fg_quantile}_md{cfg.min_distance_um}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    arr = open_image(zarr_path)
    dets = {}
    for t in range(arr.shape[0]):
        vol = read_timepoint(arr, t)
        dets[t] = classical_detect.detect_cells(
            vol, smooth_um=cfg.smooth_um, fg_quantile=cfg.fg_quantile,
            min_distance_um=cfg.min_distance_um)
    with open(cache, "wb") as f:
        pickle.dump(dets, f)
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/train")
    ap.add_argument("--val-embryo", default="44b6")
    ap.add_argument("--num-samples", type=int, default=3)
    ap.add_argument("--node-weight", type=float, default=-10.0)
    ap.add_argument("--division-weight", type=float, default=1.0)
    ap.add_argument("--appearance-weight", type=float, default=1.0)
    ap.add_argument("--max-link-um", type=float, default=8.0)
    ap.add_argument("--delta-t", type=int, default=1)
    ap.add_argument("--n-neighbors", type=int, default=5)
    args = ap.parse_args()

    cfg = PipelineConfig()
    ilp_cfg = ILPConfig(max_link_um=args.max_link_um, n_neighbors=args.n_neighbors,
                        delta_t=args.delta_t, node_weight=args.node_weight,
                        division_weight=args.division_weight,
                        appearance_weight=args.appearance_weight,
                        disappearance_weight=args.appearance_weight)

    val = sorted(n for n in os.listdir(args.data_dir)
                 if n.endswith(".zarr") and n.startswith(args.val_embryo))[: args.num_samples]
    print(f"comparing linkers on {len(val)} held-out '{args.val_embryo}' samples")
    print(f"ILP cfg: {ilp_cfg}\n")

    greedy_res, ilp_res = [], []
    for name in val:
        zp = os.path.join(args.data_dir, name)
        gt = load_geff(zp.replace(".zarr", ".geff"))
        dets = cached_detections(zp, cfg)
        n_det = sum(len(v) for v in dets.values())

        g_greedy = track.link_frames(dets, max_link_um=cfg.max_link_um,
                                     allow_division=cfg.allow_division,
                                     division_max_um=cfg.division_max_um)
        s_greedy = score_sample(gt, g_greedy)

        t0 = time.time()
        g_ilp = link_frames_ilp(dets, ilp_cfg)
        dt = time.time() - t0
        s_ilp = score_sample(gt, g_ilp)

        greedy_res.append(s_greedy); ilp_res.append(s_ilp)
        print(f"{name}: GT edges={gt.num_edges} dets={n_det}")
        print(f"  greedy: adj_edge_jac={s_greedy['edge']['adjusted_jaccard']:.4f} "
              f"(tp={s_greedy['edge']['tp']} fp={s_greedy['edge']['fp']} fn={s_greedy['edge']['fn']}) "
              f"edges={g_greedy.num_edges}")
        print(f"  ILP   : adj_edge_jac={s_ilp['edge']['adjusted_jaccard']:.4f} "
              f"(tp={s_ilp['edge']['tp']} fp={s_ilp['edge']['fp']} fn={s_ilp['edge']['fn']}) "
              f"edges={g_ilp.num_edges} div_tp={s_ilp['div']['tp']} [{dt:.1f}s]\n")

    a_g = aggregate(greedy_res); a_i = aggregate(ilp_res)
    print("=== AGGREGATE ===")
    print(f"greedy: score={a_g['score']:.4f} edge={a_g['edge_jaccard']:.4f} div={a_g['division_jaccard']:.4f}")
    print(f"ILP   : score={a_i['score']:.4f} edge={a_i['edge_jaccard']:.4f} div={a_i['division_jaccard']:.4f}")


if __name__ == "__main__":
    main()
