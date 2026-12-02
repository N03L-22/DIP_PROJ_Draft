"""Run the DIP_PROJ_Draft plastic restoration methods and pipelines on data/Manual
in parallel (Windows-compatible ProcessPoolExecutor + JSONL checkpoints),
saving all outputs in MANUAL/.
"""
import concurrent.futures
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
CODE = REPO / "code"
MANUAL_DATA = REPO / "data" / "Manual"
OUT_RESULTS = ROOT / "results"
OUT_TABLES = OUT_RESULTS / "tables"
OUT_FIGURES = OUT_RESULTS / "figures"
CHECKPOINT_FILE = OUT_RESULTS / "checkpoints" / "manual_plastic.jsonl"

os.environ.setdefault("MPLCONFIGDIR", str(OUT_RESULTS / ".mplcache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(CODE))

from common.imageio import load_image  # noqa: E402
from metrics.full_reference import full_reference_scores  # noqa: E402
from metrics.no_reference import no_reference_scores  # noqa: E402
from restore.methods import build_method, build_sequence  # noqa: E402

PIPELINES = [
    "none",
    "dcp_guided",
    "wb_dcp",
    "richardson_lucy > unsharp > dcp_guided",
    "unsharp > richardson_lucy > dcp_guided",
    "wiener > unsharp > dcp_guided",
    "gray_world > wiener > dcp_guided",
    "unsharp > dcp_guided",
    "wiener > dcp_guided",
    "stretch_rgb > wiener",
    "wiener > stretch_rgb",
    "stretch > wiener",
    "stretch_rgb > richardson_lucy",
]


def discover_pairs():
    """Build the list of pairs for data/Manual."""
    pairs = []

    # 1. Control_1_layer_2_layers
    g1 = MANUAL_DATA / "Control_1_layer_2_layers"
    for ptype in ["Plastic_type_1", "Plastic_type_2", "Plastic_type_3", "Plastic_type_4"]:
        ctrl = g1 / f"{ptype}_Control.jpeg"
        if not ctrl.exists():
            ctrl = g1 / f"{ptype}_control.jpeg"
        for cond in ["1_layer", "2_layers"]:
            deg = g1 / f"{ptype}_{cond}.jpeg"
            if deg.exists() and ctrl.exists():
                pairs.append({
                    "group": "layers",
                    "condition": cond,
                    "id": ptype,
                    "degraded": str(deg),
                    "reference": str(ctrl),
                })

    # 2. Control_Half_covered_Full_covered
    g2 = MANUAL_DATA / "Control_Half_covered_Full_covered"
    for idx in range(1, 9):
        ctrl = g2 / "control" / f"{idx}.jpg"
        for cond in ["half_covered", "full_covered"]:
            deg = next((g2 / cond).glob(f"{idx}.*"), None)
            if deg is not None and ctrl.exists():
                pairs.append({
                    "group": "coverage",
                    "condition": cond,
                    "id": f"scene_{idx}",
                    "degraded": str(deg),
                    "reference": str(ctrl),
                })

    return pairs


def work(job):
    """Worker job: run all single methods and pipelines on one image pair."""
    degraded = load_image(job["degraded"], max_side=job["max_side"])
    reference = load_image(job["reference"], max_side=job["max_side"])
    if reference.shape != degraded.shape:
        resized = Image.fromarray(np.round(reference * 255).astype(np.uint8)).resize(degraded.shape[1::-1])
        reference = np.asarray(resized, dtype=np.float64) / 255.0

    rows = []
    for spec in job["methods"]:
        fn = build_method(spec)
        t0 = time.time()
        restored = fn(degraded)
        dt = round(time.time() - t0, 3)
        row = {
            "kind": "method",
            "group": job["group"],
            "condition": job["condition"],
            "id": job["id"],
            "name": spec["name"],
            "seconds": dt,
        }
        row.update(full_reference_scores(restored, reference))
        row.update(no_reference_scores(restored))
        rows.append(row)

    for pname in job["pipelines"]:
        fn = build_sequence(pname.split(" > "))
        t0 = time.time()
        restored = fn(degraded)
        dt = round(time.time() - t0, 3)
        row = {
            "kind": "pipeline",
            "group": job["group"],
            "condition": job["condition"],
            "id": job["id"],
            "name": pname,
            "seconds": dt,
        }
        row.update(full_reference_scores(restored, reference))
        row.update(no_reference_scores(restored))
        rows.append(row)

    return job["key"], rows


def save_montage(panels, out_path):
    """Save a strip/grid montage of (caption, float_rgb_image) panels."""
    tiles = []
    for caption, picture in panels:
        tile = Image.fromarray(np.round(np.clip(picture, 0, 1) * 255).astype(np.uint8))
        tile.thumbnail((220, 220))
        framed = Image.new("RGB", (tile.width, tile.height + 18), (30, 30, 30))
        framed.paste(tile, (0, 18))
        ImageDraw.Draw(framed).text((4, 3), caption[:32], fill=(220, 220, 220))
        tiles.append(framed)
    per_row = 6
    rows = [tiles[i:i + per_row] for i in range(0, len(tiles), per_row)]
    width = max(sum(t.width for t in r) for r in rows)
    height = sum(max(t.height for t in r) for r in rows)
    montage = Image.new("RGB", (width, height), (30, 30, 30))
    y = 0
    for row in rows:
        x = 0
        for t in row:
            montage.paste(t, (x, y))
            x += t.width
        y += max(t.height for t in row)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(out_path, quality=92)


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    config_text = (REPO / "configs" / "plastic.json").read_text()
    config = json.loads(config_text)
    max_side = config["max_side"]
    pairs = discover_pairs()

    jobs = [
        {
            "key": f"{p['group']}|{p['condition']}|{p['id']}",
            "methods": config["methods"],
            "pipelines": PIPELINES,
            "max_side": max_side,
            **p,
        }
        for p in pairs
    ]

    done = {}
    if CHECKPOINT_FILE.exists():
        for line in CHECKPOINT_FILE.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["key"]] = rec["rows"]

    todo = [j for j in jobs if j["key"] not in done]
    print(f"Found {len(pairs)} Manual pairs (max_side={max_side}): {len(done)} cached, {len(todo)} to run", flush=True)

    if todo:
        CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
        workers = min(8, len(todo), os.cpu_count() or 4)
        print(f"Running with {workers} worker processes...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex, open(CHECKPOINT_FILE, "a") as ckpt:
            for i, (key, rows) in enumerate(ex.map(work, todo), 1):
                done[key] = rows
                ckpt.write(json.dumps({"key": key, "rows": rows}) + "\n")
                ckpt.flush()
                print(f"  [{i}/{len(todo)}] finished {key}", flush=True)

    all_rows = [r for j in jobs for r in done[j["key"]]]
    method_rows = [{k: v for k, v in r.items() if k != "kind"} for r in all_rows if r["kind"] == "method"]
    pipeline_rows = [{k: v for k, v in r.items() if k != "kind"} for r in all_rows if r["kind"] == "pipeline"]
    write_csv(method_rows, OUT_TABLES / "manual_plastic_methods.csv")
    write_csv(pipeline_rows, OUT_TABLES / "manual_plastic_pipelines.csv")

    # Summary table across conditions and overall
    summary_rows = []
    for kind, rows in [("method", method_rows), ("pipeline", pipeline_rows)]:
        conditions = sorted({r["condition"] for r in rows}) + ["ALL"]
        names = list(dict.fromkeys(r["name"] for r in rows))
        for cond in conditions:
            for name in names:
                sub = [r for r in rows if r["name"] == name and (cond == "ALL" or r["condition"] == cond)]
                if not sub:
                    continue
                summary_rows.append({
                    "kind": kind,
                    "condition": cond,
                    "name": name,
                    "count": len(sub),
                    "psnr": round(float(np.mean([r["psnr"] for r in sub])), 3),
                    "ssim": round(float(np.mean([r["ssim"] for r in sub])), 4),
                    "ciede2000": round(float(np.mean([r["ciede2000"] for r in sub])), 3),
                    "uciqe": round(float(np.mean([r["uciqe"] for r in sub])), 4),
                    "dark_channel": round(float(np.mean([r["dark_channel"] for r in sub])), 4),
                })
    write_csv(summary_rows, OUT_TABLES / "manual_plastic_summary.csv")

    # Generate one example montage per (group, condition)
    methods = [(spec["name"], build_method(spec)) for spec in config["methods"]]
    pipeline_fns = [(name, build_sequence(name.split(" > "))) for name in PIPELINES]
    seen_cond = set()
    for pair in pairs:
        key = (pair["group"], pair["condition"])
        if key in seen_cond:
            continue
        seen_cond.add(key)
        degraded = load_image(pair["degraded"], max_side=max_side)
        reference = load_image(pair["reference"], max_side=max_side)
        if reference.shape != degraded.shape:
            resized = Image.fromarray(np.round(reference * 255).astype(np.uint8)).resize(degraded.shape[1::-1])
            reference = np.asarray(resized, dtype=np.float64) / 255.0
        save_montage(
            [("degraded", degraded)] + [(n, fn(degraded)) for n, fn in methods] + [("control", reference)],
            OUT_FIGURES / f"methods_{pair['group']}_{pair['condition']}_{pair['id']}.jpg",
        )
        save_montage(
            [("degraded", degraded)] + [(n, fn(degraded)) for n, fn in pipeline_fns] + [("control", reference)],
            OUT_FIGURES / f"pipelines_{pair['group']}_{pair['condition']}_{pair['id']}.jpg",
        )

    # Bar chart for overall PSNR
    overall = [r for r in summary_rows if r["condition"] == "ALL"]
    seen = set()
    uniq = []
    for r in overall:
        if r["name"] not in seen:
            seen.add(r["name"])
            uniq.append(r)
    uniq.sort(key=lambda r: -r["psnr"])

    fig, ax = plt.subplots(figsize=(10, 0.35 * len(uniq) + 1.5))
    colors = ["#888888" if r["name"] == "none" else ("#b05d0c" if r["kind"] == "pipeline" else "#3d6299") for r in uniq]
    ax.barh(range(len(uniq)), [r["psnr"] for r in uniq], color=colors)
    ax.set_yticks(range(len(uniq)))
    ax.set_yticklabels([r["name"] for r in uniq], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean PSNR (dB) vs. Control across all 23 Manual pairs")
    ax.set_title("Manual Plastic Degradation Dataset: Methods (blue) & Pipelines (orange) vs. None (grey)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    OUT_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIGURES / "manual_plastic_summary.png", dpi=120)
    plt.close(fig)

    print("\n=== OVERALL SUMMARY (ALL 23 PAIRS) ===")
    print(f"{'kind':10}{'name':40}{'psnr':>8}{'ssim':>8}{'ciede':>8}{'uciqe':>8}")
    for r in uniq:
        print(f"{r['kind']:10}{r['name']:40}{r['psnr']:8.3f}{r['ssim']:8.4f}{r['ciede2000']:8.3f}{r['uciqe']:8.4f}")


if __name__ == "__main__":
    main()
