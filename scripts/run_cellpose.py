"""Standalone Cellpose-3x detection runner (runs in .venv_cellpose).

Reads image zarr, runs Cellpose in fast 2D+stitch mode over Z per timepoint,
and saves per-sample detections dict {t: (M,3) zyx} to a pickle that the main
celltrack env consumes for linking / ceiling analysis.

Run with the cellpose venv:
    .venv_cellpose/bin/python scripts/run_cellpose.py --sample 44b6_0b24845f \
        --frames 0-99 --out .cache/dets_cellpose
"""
from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np
import zarr
from scipy import ndimage as ndi
from cellpose import models


def parse_frames(spec, T):
    if spec is None:
        return list(range(T))
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), min(T, int(b) + 1)))
    return [int(x) for x in spec.split(",")]


def normalize(vol, clip_pct=99.7):
    vol = vol.astype(np.float32)
    hi = np.percentile(vol, clip_pct)
    lo = float(vol.min())
    return np.clip((vol - lo) / (hi - lo + 1e-6), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/train")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--frames", default=None, help="e.g. 0-99 or 10,20,30")
    ap.add_argument("--diameter", type=float, default=12.0)
    ap.add_argument("--stitch-threshold", type=float, default=0.3)
    ap.add_argument("--cellprob-threshold", type=float, default=0.0)
    ap.add_argument("--model", default="cyto3")
    ap.add_argument("--out", default=".cache/dets_cellpose")
    args = ap.parse_args()

    zp = os.path.join(args.data_dir, args.sample + ".zarr")
    arr = zarr.open_group(zp, mode="r")["0"]
    T = arr.shape[0]
    frames = parse_frames(args.frames, T)

    m = models.CellposeModel(gpu=True, model_type=args.model)
    dets = {}
    t_start = time.time()
    for t in frames:
        vol = normalize(np.asarray(arr[t]))
        masks, _, _ = m.eval(vol, do_3D=False, stitch_threshold=args.stitch_threshold,
                             z_axis=0, diameter=args.diameter, channels=[0, 0],
                             cellprob_threshold=args.cellprob_threshold, normalize=False)
        n = int(masks.max())
        if n == 0:
            dets[t] = np.zeros((0, 3), np.int64)
        else:
            cents = ndi.center_of_mass(np.ones_like(masks), masks, range(1, n + 1))
            dets[t] = np.rint(np.array(cents)).astype(np.int64)
        print(f"  t={t:03d} cells={len(dets[t])}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{args.sample}_d{args.diameter}_st{args.stitch_threshold}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(dets, f)
    tot = sum(len(v) for v in dets.values())
    print(f"saved {out_path}: {len(frames)} frames, {tot} total dets, "
          f"{time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
