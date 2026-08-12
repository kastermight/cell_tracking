# Biohub — Cell Tracking During Development

Solution for the Kaggle competition [Biohub - Cell Tracking During Development](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development): detect and link zebrafish cells across 3D+time microscopy volumes.

## Problem summary

- Each sample is a `(T=100, Z=64, Y=256, X=256)` `uint16` OME-Zarr v3 volume of fluorescently labelled cells. Physical voxel scale `z=1.625, y=x=0.40625` µm/voxel.
- Output is a tracking graph: **nodes** (cell detections `t,z,y,x`) and **edges** (temporal links). Divisions = a node with two outgoing edges.
- Ground truth (`.geff`) is **sparse** — only a subset of cells are labelled. `estimated_number_of_nodes` (in geff `extra`) gives the true total, used for the node over-prediction penalty.
- **Code competition**: submit an internet-disabled notebook that runs on a hidden, embryo-disjoint test set (≈ train size) within 12h and writes `submission.csv`.
- Metric: `score = adjusted_edge_jaccard + 0.1 * division_jaccard` (see the official [`metrics.md`](https://github.com/royerlab/kaggle-cell-tracking-competition/blob/main/metrics.md)).

## Approach (training-free classical baseline)

`src/celltrack/`:
- **`detect.py`** — per-frame 3D detection: anisotropic Gaussian smoothing → high-quantile foreground threshold → binary opening → local maxima via a fast separable box max-filter (anisotropy-aware). Returns integer `(z,y,x)` centroids.
- **`track.py`** — link detections between consecutive frames with optimal (Hungarian) assignment on centroid distance in physical µm space, gated at `max_link_um`; unmatched children near a matched parent create division edges.
- **`metric.py`** — local reimplementation of the sparse edge/division Jaccard; validated to match the official evaluator exactly (per-sample TP/FP/FN).
- **`io.py`, `submission.py`, `pipeline.py`, `download.py`, `official_adapter.py`** — data loading, CSV writing, end-to-end pipeline, sample downloader, and a bridge to the official `tracksdata`-based evaluator.
- **`cli/`** — thin argparse wrappers exposed as console scripts (`celltrack-eval`, `celltrack-sweep`, `celltrack-submit`); `celltrack-download` maps to `download.main`.

Training-free (no labels needed at inference) → generalises to unseen embryos and needs only `numpy/scipy/scikit-image/zarr`, all preinstalled on Kaggle.

## Results (local, official evaluator)

Validated on one downloaded sample per embryo (`44b6`, `6bba`):

| config | edge jaccard | node recall | score | speed |
|---|---|---|---|---|
| initial (`fg_q=0.985, md=3.0`) | 0.72 | 0.89 | **0.748** | ~135 s/sample |
| tuned + fast box filter (`fg_q=0.90, md=1.5, link=8.0`) | 0.86 | 0.96 | **0.877** | ~28 s/sample |

(Public reference baseline: ~0.505 edge jaccard.)

> **Caveat:** these numbers are measured on only 2 downloaded movies from the
> same 2 embryos as the public test examples. The hidden test set is
> **embryo-disjoint**, so this is a sanity signal, not a leaderboard estimate,
> and the tuned params risk overfitting to these 2 samples.

## Reproduce

Dependency management uses [`uv`](https://docs.astral.sh/uv/). `uv sync` creates
the environment (`.venv`), resolves everything in `pyproject.toml` / `uv.lock`
(including `torch`, `tracksdata`, and the official `tracking-cellmot` evaluator
from git), and installs `celltrack` as an editable package with console scripts.

```bash
uv sync

# download a couple of paired train samples for local dev
uv run celltrack-download --split train --out data --samples 6bba_43fea39d 44b6_95029e92

# run + score locally (add --official to also use the reference evaluator)
uv run celltrack-eval --data-dir data/train --official

# sweep detection/linking params against the official metric
uv run celltrack-sweep --data-dir data/train --fg-quantiles 0.90 --min-dists 1.5 --link-dists 8.0

# generate a submission over a directory of .zarr volumes
uv run celltrack-submit --test-dir data/train --out submission.csv
```

Console scripts (all under `uv run`): `celltrack-download`, `celltrack-eval`,
`celltrack-sweep`, `celltrack-submit`.

## Submission

`kaggle_notebook/biohub-cell-tracking-submission.ipynb` is the self-contained,
internet-free notebook (all pipeline code inlined). Push with the Kaggle CLI:

```bash
cd kaggle_notebook && kaggle kernels push -p .
```
