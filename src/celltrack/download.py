"""Download specific competition samples (image .zarr + optional .geff) via the
Kaggle API, one file at a time, with retry/backoff.

Zarr image layout is deterministic:
  {sample}.zarr/zarr.json
  {sample}.zarr/0/zarr.json
  {sample}.zarr/0/c/{t}/0/0/0        for t in 0..T-1

The .geff layout (small) is:
  {sample}.geff/zarr.json
  {sample}.geff/nodes/ids/{zarr.json, c/*}
  {sample}.geff/nodes/props/{t,z,y,x}/values/{zarr.json, c/*}
  {sample}.geff/edges/ids/{zarr.json, c/*}
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
import zipfile

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "biohub-cell-tracking-during-development"


def _api():
    api = KaggleApi()
    api.authenticate()
    return api


def download_one(api, remote: str, out_root: str, force: bool = False) -> bool:
    """Download a single competition file to out_root/<remote>. Returns success."""
    dest = os.path.join(out_root, remote)
    if os.path.exists(dest) and not force:
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(6):
        try:
            api.competition_download_file(
                COMP, remote, path=os.path.dirname(dest), force=True, quiet=True
            )
            # Kaggle may deliver a .zip if the file is large; unzip in place.
            zpath = dest + ".zip"
            if os.path.exists(zpath):
                with zipfile.ZipFile(zpath) as zf:
                    zf.extractall(os.path.dirname(dest))
                os.remove(zpath)
            return os.path.exists(dest)
        except Exception as e:
            msg = str(e)
            if "404" in msg or "Not Found" in msg:
                return False
            time.sleep(8 * (attempt + 1))
    return False


def list_prefix(api, prefix: str) -> list[str]:
    """List all remote file names under a prefix, paginating with backoff."""
    names = []
    token = None
    while True:
        for _ in range(8):
            try:
                res = api.competition_list_files(COMP, page_token=token, page_size=200)
                break
            except Exception:
                time.sleep(20)
        else:
            break
        fl = res.files if hasattr(res, "files") else res
        for f in fl:
            if f.name.startswith(prefix):
                names.append(f.name)
        token = getattr(res, "next_page_token", None)
        if not token:
            break
        time.sleep(3)
    return names


def download_geff(api, split: str, sample: str, out_root: str) -> int:
    """Download a .geff by trying its deterministic array layout."""
    base = f"{split}/{sample}.geff"
    rels = ["zarr.json"]
    # Group-level markers are required by the geff validator.
    for grp in ["nodes", "edges", "nodes/props",
                "nodes/props/t", "nodes/props/z", "nodes/props/y", "nodes/props/x"]:
        rels.append(f"{grp}/zarr.json")
    # 1-D arrays -> chunk key c/{i}; 2-D edges/ids -> chunk key c/{i}/{j}.
    for grp in ["nodes/ids"]:
        rels.append(f"{grp}/zarr.json")
        for i in range(6):
            rels.append(f"{grp}/c/{i}")
    rels.append("edges/ids/zarr.json")
    for i in range(6):
        rels.append(f"edges/ids/c/{i}/0")
    for prop in ["t", "z", "y", "x"]:
        rels.append(f"nodes/props/{prop}/values/zarr.json")
        for i in range(6):
            rels.append(f"nodes/props/{prop}/values/c/{i}")
    ok = 0
    for rel in rels:
        if download_one(api, f"{base}/{rel}", out_root):
            ok += 1
    return ok


def download_sample(api, split: str, sample: str, out_root: str, n_t: int = 100) -> None:
    base = f"{split}/{sample}.zarr"
    files = [f"{base}/zarr.json", f"{base}/0/zarr.json"]
    for t in range(n_t):
        files.append(f"{base}/0/c/{t}/0/0/0")
    n_ok = 0
    for rem in files:
        if download_one(api, rem, out_root):
            n_ok += 1
    print(f"[{sample}] image files downloaded: {n_ok}/{len(files)}")
    if split == "train":
        g = download_geff(api, split, sample, out_root)
        print(f"[{sample}] geff files downloaded: {g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data")
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--n-t", type=int, default=100)
    args = ap.parse_args()
    api = _api()
    for s in args.samples:
        download_sample(api, args.split, s, args.out, args.n_t)


if __name__ == "__main__":
    main()
