"""Generate a self-contained HTML report of the training process + model config.

Parses the training logs in .cache/*.log, introspects the UNet3D architecture
(layers + parameter counts), and writes a single HTML file with inline SVG
charts and CSS (no external dependencies, opens offline in any browser).

Usage:
    python scripts/make_training_report.py --out training_report.html
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "src"))

EPOCH_RE = re.compile(
    r"epoch\s+(\d+)/(\d+)\s+\|\s+train\s+([\d.]+)\s+\|\s+val\s+([\d.]+)\s+\|\s+([\d.]+)s"
)
HEADER_RE = re.compile(r"train samples:\s*(\d+)\s*\|\s*val samples:\s*(\d+)")
ITEMS_RE = re.compile(r"train \(sample,t\) items:\s*(\d+)\s*\|\s*val items:\s*(\d+)")


def parse_log(path):
    if not os.path.exists(path):
        return None
    epochs = []
    meta = {}
    with open(path) as f:
        for line in f:
            m = EPOCH_RE.search(line)
            if m:
                epochs.append({
                    "epoch": int(m.group(1)), "total": int(m.group(2)),
                    "train": float(m.group(3)), "val": float(m.group(4)),
                    "secs": float(m.group(5)),
                })
            h = HEADER_RE.search(line)
            if h:
                meta["train_samples"] = int(h.group(1))
                meta["val_samples"] = int(h.group(2))
            it = ITEMS_RE.search(line)
            if it:
                meta["train_items"] = int(it.group(1))
                meta["val_items"] = int(it.group(2))
    if not epochs:
        return None
    best = min(epochs, key=lambda e: e["val"])
    meta["best_val"] = best["val"]
    meta["best_epoch"] = best["epoch"]
    meta["n_epochs"] = len(epochs)
    meta["avg_secs"] = sum(e["secs"] for e in epochs) / len(epochs)
    return {"epochs": epochs, "meta": meta}


def model_layers():
    """Return per-layer parameter counts for UNet3D(base=16)."""
    try:
        from celltrack.learn.model import UNet3D
        m = UNet3D(base=16)
        rows = []
        for name, mod in m.named_children():
            p = sum(pp.numel() for pp in mod.parameters())
            if p:
                rows.append((name, mod.__class__.__name__, p))
        total = sum(pp.numel() for pp in m.parameters())
        return rows, total
    except Exception as e:
        return [], 0


def svg_line_chart(series, width=720, height=340, pad=54, title=""):
    """series: list of (label, color, [(x,y),...])."""
    all_x = [x for _, _, pts in series for x, _ in pts]
    all_y = [y for _, _, pts in series for _, y in pts]
    if not all_x:
        return "<p>no data</p>"
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    yspan = (ymax - ymin) or 1.0
    ymin -= yspan * 0.08
    ymax += yspan * 0.08
    xspan = (xmax - xmin) or 1.0

    def sx(x): return pad + (x - xmin) / xspan * (width - 2 * pad)
    def sy(y): return height - pad - (y - ymin) / (ymax - ymin) * (height - 2 * pad)

    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart">']
    # grid + y labels
    for i in range(5):
        gy = ymin + (ymax - ymin) * i / 4
        yy = sy(gy)
        parts.append(f'<line x1="{pad}" y1="{yy:.1f}" x2="{width-pad}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{pad-8}" y="{yy+4:.1f}" class="ylab">{gy:.4f}</text>')
    # x labels
    for i in range(6):
        gx = xmin + (xmax - xmin) * i / 5
        xx = sx(gx)
        parts.append(f'<text x="{xx:.1f}" y="{height-pad+20}" class="xlab">{gx:.0f}</text>')
    parts.append(f'<text x="{width/2}" y="{height-12}" class="axistitle">epoch</text>')
    # series
    for label, color, pts in series:
        d = " ".join(f"{'M' if i==0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.5" fill="{color}"/>')
    # legend
    lx = width - pad - 150
    for i, (label, color, _) in enumerate(series):
        ly = pad + 6 + i * 20
        parts.append(f'<rect x="{lx}" y="{ly-9}" width="14" height="4" fill="{color}"/>')
        parts.append(f'<text x="{lx+20}" y="{ly-4}" class="legend">{label}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_bar_chart(rows, width=720, height=340, pad=54):
    """rows: list of (label, value)."""
    if not rows:
        return "<p>no data</p>"
    vmax = max(v for _, v in rows)
    n = len(rows)
    bw = (width - 2 * pad) / n * 0.68
    gap = (width - 2 * pad) / n
    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart">']
    for i in range(5):
        gy = vmax * i / 4
        yy = height - pad - gy / vmax * (height - 2 * pad)
        parts.append(f'<line x1="{pad}" y1="{yy:.1f}" x2="{width-pad}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{pad-8}" y="{yy+4:.1f}" class="ylab">{int(gy/1000)}k</text>')
    for i, (label, v) in enumerate(rows):
        x = pad + i * gap + (gap - bw) / 2
        h = v / vmax * (height - 2 * pad)
        y = height - pad - h
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" '
                     f'fill="#6366f1" rx="3"><title>{label}: {v:,}</title></rect>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{y-6:.1f}" class="barval">{v/1000:.1f}k</text>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{height-pad+18:.1f}" class="xlab">{label}</text>')
    parts.append("</svg>")
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=".cache")
    ap.add_argument("--out", default="training_report.html")
    args = ap.parse_args()

    runs = [
        ("Proof-of-concept", "unet.pt", os.path.join(args.cache, "train.log"), "#94a3b8"),
        ("Full data (v1)", "unet_full.pt", os.path.join(args.cache, "train_full.log"), "#38bdf8"),
        ("Dim-tuned (BEST)", "unet_dim.pt", os.path.join(args.cache, "train_dim.log"), "#22c55e"),
        ("Precision (failed)", "unet_prec.pt", os.path.join(args.cache, "train_prec.log"), "#f43f5e"),
    ]
    parsed = []
    for name, ckpt, path, color in runs:
        r = parse_log(path)
        if r:
            parsed.append((name, ckpt, color, r))

    layers, total = model_layers()

    # Build charts.
    best_run = next((p for p in parsed if "Dim" in p[0]), parsed[-1] if parsed else None)
    loss_series = []
    if best_run:
        eps = best_run[3]["epochs"]
        loss_series = [
            ("train loss", "#22c55e", [(e["epoch"], e["train"]) for e in eps]),
            ("val loss", "#f59e0b", [(e["epoch"], e["val"]) for e in eps]),
        ]
    loss_chart = svg_line_chart(loss_series, title="Dim-tuned training")

    # Val-loss comparison across runs.
    cmp_series = []
    palette = {n: c for n, _, c, _ in parsed}
    for name, ckpt, color, r in parsed:
        cmp_series.append((name, color, [(e["epoch"], e["val"]) for e in r["epochs"]]))
    cmp_chart = svg_line_chart(cmp_series)

    param_chart = svg_bar_chart([(n, p) for n, _, p in layers]) if layers else ""

    # Progress milestones (the score journey).
    milestones = [
        ("Classical detector + greedy linker", 0.402, "baseline"),
        ("Dim-tuned U-Net + greedy", 0.684, "detection breakthrough"),
        ("+ disable false divisions", 0.700, "post-processing"),
        ("+ filter short tracks (min_len=3)", 0.722, "BEST"),
    ]

    layer_rows = "".join(
        f"<tr><td>{n}</td><td>{cls}</td><td>{p:,}</td></tr>" for n, cls, p in layers
    )

    run_rows = ""
    for name, ckpt, color, r in parsed:
        m = r["meta"]
        run_rows += (
            f"<tr><td><span class='dot' style='background:{color}'></span>{name}</td>"
            f"<td><code>{ckpt}</code></td><td>{m['n_epochs']}</td>"
            f"<td>{m.get('train_samples','?')}</td>"
            f"<td>{m.get('train_items','?'):,}</td>"
            f"<td>{m['best_val']:.5f} (ep {m['best_epoch']})</td>"
            f"<td>{m['avg_secs']:.0f}s</td></tr>"
        )

    ms_rows = ""
    for label, score, tag in milestones:
        pct = score / 0.95 * 100
        badge = "best" if tag == "BEST" else ("break" if "break" in tag else "")
        ms_rows += (
            f"<tr><td>{label}</td>"
            f"<td><div class='barwrap'><div class='bar' style='width:{pct:.1f}%'></div>"
            f"<span class='barnum'>{score:.3f}</span></div></td>"
            f"<td><span class='tag {badge}'>{tag}</span></td></tr>"
        )

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cell Tracking — Training Report</title>
<style>
  :root {{ --bg:#0b1020; --card:#131a2e; --ink:#e5e9f0; --muted:#94a3b8; --line:#243049; --accent:#22c55e; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:linear-gradient(180deg,#0b1020,#0e1428); color:var(--ink);
         font:15px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; }}
  .wrap {{ max-width:1000px; margin:0 auto; padding:40px 24px 80px; }}
  h1 {{ font-size:30px; margin:0 0 4px; letter-spacing:-.5px; }}
  h2 {{ font-size:20px; margin:38px 0 14px; letter-spacing:-.3px; }}
  .sub {{ color:var(--muted); margin:0 0 8px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:22px; margin:16px 0; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:18px 0; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; text-align:center; }}
  .kpi .v {{ font-size:26px; font-weight:700; color:var(--accent); }}
  .kpi .l {{ color:var(--muted); font-size:12px; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
  th,td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); }}
  th {{ color:var(--muted); font-weight:600; }}
  code {{ background:#0b1226; padding:2px 6px; border-radius:5px; color:#a5b4fc; font-size:12px; }}
  .chart {{ width:100%; height:auto; }}
  .grid {{ stroke:#22304a; stroke-width:1; }}
  .ylab {{ fill:var(--muted); font-size:10px; text-anchor:end; }}
  .xlab {{ fill:var(--muted); font-size:10px; text-anchor:middle; }}
  .axistitle {{ fill:var(--muted); font-size:11px; text-anchor:middle; }}
  .legend {{ fill:var(--ink); font-size:11px; }}
  .barval {{ fill:var(--muted); font-size:9px; text-anchor:middle; }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:7px; }}
  .barwrap {{ position:relative; background:#0b1226; border-radius:6px; height:22px; min-width:220px; }}
  .bar {{ background:linear-gradient(90deg,#6366f1,#22c55e); height:100%; border-radius:6px; }}
  .barnum {{ position:absolute; right:8px; top:2px; font-size:12px; font-weight:600; }}
  .tag {{ font-size:11px; color:var(--muted); }}
  .tag.best {{ color:#22c55e; font-weight:700; }}
  .tag.break {{ color:#38bdf8; font-weight:600; }}
  .flow {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  .node {{ background:#0b1226; border:1px solid var(--line); border-radius:8px; padding:8px 12px; font-size:12.5px; }}
  .arrow {{ color:var(--muted); }}
  .foot {{ color:var(--muted); font-size:12px; margin-top:30px; text-align:center; }}
  @media(max-width:720px){{ .grid2,.kpis{{grid-template-columns:1fr;}} }}
</style></head>
<body><div class="wrap">
  <h1>Cell Tracking — Training Report</h1>
  <p class="sub">Biohub "Cell Tracking During Development" · 3D+time zebrafish microscopy · generated {now}</p>

  <div class="kpis">
    <div class="kpi"><div class="v">3D U-Net</div><div class="l">architecture</div></div>
    <div class="kpi"><div class="v">{total/1e6:.2f}M</div><div class="l">parameters</div></div>
    <div class="kpi"><div class="v">0.402→0.722</div><div class="l">held-out score</div></div>
    <div class="kpi"><div class="v">Tesla T4</div><div class="l">GPU</div></div>
  </div>

  <h2>Is it a neural network? Yes — a 3D U-Net heatmap regressor</h2>
  <div class="card">
    <p style="margin-top:0">The detector is a fully-convolutional <b>3D U-Net</b> that takes a normalized
    <code>(Z=64, Y=256, X=256)</code> volume (one timepoint) and regresses a per-voxel
    <b>cell-center heatmap</b> in <code>[0,1]</code>. Cell detections are the local maxima of that heatmap;
    they are then linked across time into a tracking graph. It is trained <b>point-supervised</b> (only cell
    centroids are labeled) with a balanced positive-unlabeled loss designed for the competition's
    <b>dim, sparsely-labeled</b> cells.</p>
    <div class="flow">
      <span class="node">input 1×64×256×256</span><span class="arrow">→</span>
      <span class="node">enc 16</span><span class="arrow">→</span>
      <span class="node">enc 32</span><span class="arrow">→</span>
      <span class="node">enc 64</span><span class="arrow">→</span>
      <span class="node">bottleneck 128</span><span class="arrow">→</span>
      <span class="node">dec 64</span><span class="arrow">→</span>
      <span class="node">dec 32</span><span class="arrow">→</span>
      <span class="node">dec 16</span><span class="arrow">→</span>
      <span class="node">1×1×1 conv + sigmoid → heatmap</span>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2 style="margin-top:0">Configuration</h2>
      <table>
        <tr><th>Setting</th><th>Value</th></tr>
        <tr><td>Architecture</td><td>3D U-Net, 3 down/up levels</td></tr>
        <tr><td>Base channels</td><td>16 (→32→64→128)</td></tr>
        <tr><td>Conv blocks</td><td>2× (Conv3d 3³ + GroupNorm + ReLU)</td></tr>
        <tr><td>Downsample</td><td>MaxPool3d(2); Up: ConvTranspose3d</td></tr>
        <tr><td>Output</td><td>1-channel sigmoid heatmap</td></tr>
        <tr><td>Parameters</td><td>{total:,}</td></tr>
        <tr><td>Input patch</td><td>32×96×96 (train), tiled full vol (infer)</td></tr>
        <tr><td>Loss</td><td>balanced positive-unlabeled MSE</td></tr>
        <tr><td>Optimizer</td><td>AdamW, lr 1e-3, wd 1e-4</td></tr>
        <tr><td>Precision</td><td>AMP (mixed) on CUDA</td></tr>
        <tr><td>Norm</td><td>robust median/IQR (dim-cell preserving)</td></tr>
        <tr><td>Split</td><td>embryo-disjoint (train 6bba / val 44b6)</td></tr>
      </table>
    </div>
    <div class="card">
      <h2 style="margin-top:0">Parameters by module</h2>
      {param_chart}
      <table style="margin-top:10px">
        <tr><th>Module</th><th>Type</th><th>Params</th></tr>
        {layer_rows}
      </table>
    </div>
  </div>

  <h2>Training curves — best model (dim-tuned)</h2>
  <div class="card">{loss_chart}
    <p class="sub" style="margin-bottom:0">Balanced PU loss; embryo-disjoint validation. Best checkpoint saved on lowest val loss.</p>
  </div>

  <h2>Validation loss — all training runs</h2>
  <div class="card">{cmp_chart}</div>

  <h2>Training runs</h2>
  <div class="card"><table>
    <tr><th>Run</th><th>Checkpoint</th><th>Epochs</th><th>Train samples</th><th>Patch items</th><th>Best val</th><th>Epoch time</th></tr>
    {run_rows}
  </table></div>

  <h2>Score progression (held-out 44b6 embryo)</h2>
  <div class="card"><table>
    <tr><th>Pipeline</th><th>Competition score (bar scaled to 0.95 = leaderboard top)</th><th></th></tr>
    {ms_rows}
  </table>
  <p class="sub" style="margin-bottom:0">Score = adjusted edge Jaccard + 0.1·division Jaccard. Leaderboard top ≈ 0.949.</p>
  </div>

  <p class="foot">Self-contained report · no external dependencies · celltrack pipeline</p>
</div></body></html>"""

    with open(args.out, "w") as f:
        f.write(html)
    print(f"wrote {args.out} ({len(html)/1024:.1f} KB) with {len(parsed)} runs, "
          f"{len(layers)} modules, {total:,} params")


if __name__ == "__main__":
    main()
