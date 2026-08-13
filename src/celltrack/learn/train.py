"""Train the 3D U-Net cell-center detector (point-supervised, PU-masked loss).

Usage (T4 / light):
    python -m celltrack.learn.train --data-dir data/train --val-embryo 44b6 \
        --epochs 15 --steps-per-epoch 200 --out .cache/unet.pt --max-train-samples 30

Big-GPU recipe (A100/H100 + 16-32 CPU cores) -- bigger model, larger patches,
and a warmed normalized-volume cache so the GPU isn't starved by CPU I/O:
    python -m celltrack.learn.train --data-dir data/train --val-embryo 44b6 \
        --max-train-samples 128 --epochs 40 --steps-per-epoch 400 \
        --base 48 --depth 4 --patch 64,160,160 --batch-size 8 \
        --num-workers 24 --cache-dir .cache/normvol --warm-cache \
        --out .cache/unet_big.pt

Notes:
- On the T4 the GPU sat at ~15% util (CPU/zarr-bound). --warm-cache + more
  --num-workers removes that bottleneck; then a faster GPU + larger --base/
  --depth/--patch/--batch-size actually pay off.
- --base scales width (16->32->48...), --depth scales down/up levels (3->4).
  Params: base16/d3=1.4M, base32/d3=5.6M, base32/d4=22.6M, base48/d4=50.8M.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import HeatmapPatchDataset, PatchConfig
from .model import UNet3D


def masked_loss(pred, target, weight, pos_frac: float = 0.5):
    """Balanced positive-unlabeled loss for recall of DIM cells.

    The GT-tracked cells are rare (few points per patch) and dim, so a single
    weighted-MSE is dominated by the vast background even at a small bg weight,
    and the network under-predicts the dim positives. We instead compute the
    positive-region error and the background error SEPARATELY, each normalized
    by its own mass, then combine with a fixed positive fraction. This
    guarantees the (few, dim) positives always contribute a strong gradient
    regardless of how few of them there are, driving recall up.

    Background is still only weakly supervised (positive-unlabeled): we don't
    hard-force unlabeled real cells to zero.
    """
    se = (pred - target) ** 2
    pos_mask = (weight >= 1.0).float()
    bg_w = weight * (1.0 - pos_mask)  # background weights only

    pos_loss = (se * pos_mask).sum() / (pos_mask.sum() + 1e-6)
    bg_loss = (se * bg_w).sum() / (bg_w.sum() + 1e-6)
    return pos_frac * pos_loss + (1.0 - pos_frac) * bg_loss


def list_samples(data_dir, embryo_prefix=None, exclude_prefix=None):
    out = []
    for n in sorted(os.listdir(data_dir)):
        if not n.endswith(".zarr"):
            continue
        if embryo_prefix and not n.startswith(embryo_prefix):
            continue
        if exclude_prefix and n.startswith(exclude_prefix):
            continue
        out.append(os.path.join(data_dir, n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/train")
    ap.add_argument("--val-embryo", default="44b6",
                    help="embryo prefix held out for validation (train on the rest)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--steps-per-epoch", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--depth", type=int, default=3,
                    help="U-Net down/up levels; increase on bigger GPUs")
    ap.add_argument("--patch", type=str, default="32,96,96",
                    help="training patch size z,y,x")
    ap.add_argument("--max-train-samples", type=int, default=30)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out", default=".cache/unet.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pos-frac", type=float, default=0.5,
                    help="loss weight on positive regions; lower = higher precision")
    ap.add_argument("--cache-dir", default=None,
                    help="dir to cache normalized volumes (fixes CPU data bottleneck)")
    ap.add_argument("--warm-cache", action="store_true",
                    help="precompute all normalized volumes to --cache-dir before training")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_paths = list_samples(args.data_dir, exclude_prefix=args.val_embryo)
    val_paths = list_samples(args.data_dir, embryo_prefix=args.val_embryo)
    if args.max_train_samples:
        train_paths = train_paths[: args.max_train_samples]
        val_paths = val_paths[: max(2, args.max_train_samples // 6)]
    print(f"train samples: {len(train_paths)} | val samples: {len(val_paths)} "
          f"(val embryo prefix='{args.val_embryo}')")

    patch_zyx = tuple(int(v) for v in args.patch.split(","))
    cfg = PatchConfig(patch_zyx=patch_zyx)
    train_ds = HeatmapPatchDataset(train_paths, cfg, rng_seed=args.seed, cache_dir=args.cache_dir)
    val_ds = HeatmapPatchDataset(val_paths, cfg, rng_seed=args.seed + 1, cache_dir=args.cache_dir)
    if args.warm_cache:
        print("warming normalized-volume cache...", flush=True)
        import time as _t
        _c0 = _t.time()
        train_ds.warm_cache(); val_ds.warm_cache()
        print(f"cache warmed in {_t.time()-_c0:.0f}s", flush=True)
    print(f"train (sample,t) items: {len(train_ds)} | val items: {len(val_ds)}")

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, drop_last=True,
                          persistent_workers=args.num_workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=max(1, args.num_workers // 2))

    model = UNet3D(base=args.base, depth=args.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f}M | device: {device}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    best_val = float("inf")
    train_iter = iter(train_dl)

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        run = 0.0
        for step in range(args.steps_per_epoch):
            try:
                x, y, w = next(train_iter)
            except StopIteration:
                train_iter = iter(train_dl)
                x, y, w = next(train_iter)
            x, y, w = x.to(device), y.to(device), w.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                pred = model(x)
                loss = masked_loss(pred, y, w, pos_frac=args.pos_frac)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item()
        train_loss = run / args.steps_per_epoch

        # Validation.
        model.eval()
        vrun, vn = 0.0, 0
        with torch.no_grad():
            for x, y, w in val_dl:
                x, y, w = x.to(device), y.to(device), w.to(device)
                with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                    pred = model(x)
                    vloss = masked_loss(pred, y, w, pos_frac=args.pos_frac)
                vrun += vloss.item(); vn += 1
        val_loss = vrun / max(1, vn)
        dt = time.time() - t0
        print(f"epoch {epoch+1:02d}/{args.epochs} | train {train_loss:.5f} | "
              f"val {val_loss:.5f} | {dt:.1f}s")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "cfg": vars(args),
                        "epoch": epoch, "val_loss": val_loss}, args.out)
            print(f"  saved checkpoint -> {args.out} (val {val_loss:.5f})")

    print(f"done. best val loss {best_val:.5f}. checkpoint: {args.out}")


if __name__ == "__main__":
    main()
