"""Our second set of plastic photographs: does a SECOND layer of plastic change which restoration works?

Data: data/real/plastic/Control_1_layer_2_layers/, one indoor room photographed with a hand-held phone through four kinds of
plastic sheet: Plastic_type_<k>_Control (no plastic, the reference), _1_layer and _2_layers (type 3 has no 2-layer shot).
That gives 7 pairs: 4 with one layer, 3 with two.

Steps:
  1. align each reference onto its plastic shot with the SIFT + RANSAC routine of code/data_tools/register_plastic.py, crop both to
     the area they share, save them in data/curated/plastic_layers/ and list them in data/curated/manifest_plastic_layers.csv.
     A 2-layer shot is often too smeared to match the sharp control directly; it is then matched to the 1-layer shot of the same
     type (similar blur, many more matches) and the two transforms are chained (control -> 1 layer -> 2 layers);
  2. run every plastic method on the whole picture (the earlier photographs showed tiles change nothing on average, F75),
     plus our adaptive sharpening and the fitted Wiener deblur from restore/derived.py;
  3. score with PSNR, SSIM and the two alignment-tolerant scores of run_plastic_real.py (PSNR after a gain and offset per colour,
     PSNR of blurred pictures) and the amount of fine detail against the reference.

Honest limits: 7 pairs of one room, so a difference smaller than its standard error means nothing. A pair the aligner cannot
trust (fewer than 80 agreeing matches) is left out and reported, not forced.

Output:  results/tables/plastic_layers.csv  plastic_layers_summary.csv   results/figures/plastic_layers_examples.jpg
Run from the project root:  .venv/bin/python code/experiments/run_plastic_layers.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.transform import ProjectiveTransform, warp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.imageio import load_image, save_image  # noqa: E402
from common.parallel import fingerprint, run_stage  # noqa: E402
from data_tools.register_plastic import MIN_INLIERS, fit_reference_to_shot, psnr, shared_rectangle  # noqa: E402
from experiments.run_plastic_real import SIDE, affine_psnr, detail_ratio, lowpass_psnr, method_specs  # noqa: E402
from metrics.full_reference import full_reference_scores  # noqa: E402
from restore.methods import build_method  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
RAW = PROJECT / "data" / "real" / "plastic" / "Control_1_layer_2_layers"
CURATED = PROJECT / "data" / "curated"
OUT = CURATED / "plastic_layers"
TABLES, FIGURES = PROJECT / "results" / "tables", PROJECT / "results" / "figures"
TYPES = (1, 2, 3, 4)
LAYERS = ("1_layer", "2_layers")
# the designed operations that worked on the first photographs (F79), added to the plastic methods
DESIGNED = [{"name": "adaptive_sharpen", "label": "adaptive_sharpen"}, {"name": "wiener_fitted", "label": "wiener_fitted"}]


def raw_picture(plastic_type, condition):
    """The file for one plastic type and condition; the photographer wrote 'Control' for types 1-2 and 'control' for 3-4."""
    matches = [p for p in RAW.glob(f"Plastic_type_{plastic_type}_*") if p.stem.lower() == f"plastic_type_{plastic_type}_{condition}".lower()]
    return matches[0] if matches else None


def register_all():
    """Align every plastic shot to its control; save the cropped pairs and the manifest. Returns the manifest rows."""
    rows = []
    for plastic_type in TYPES:
        reference = load_image(raw_picture(plastic_type, "control"))
        to_one_layer = None  # the control -> 1-layer transform, kept for chaining
        for layers in LAYERS:
            path = raw_picture(plastic_type, layers)
            if path is None:
                continue
            shot = load_image(path)
            transform, inliers, matches = fit_reference_to_shot(reference, shot)
            identifier, route = f"type{plastic_type}_{layers}", "direct"
            if layers == "1_layer" and transform is not None and inliers >= MIN_INLIERS:
                to_one_layer = transform
            if (transform is None or inliers < MIN_INLIERS) and layers == "2_layers" and to_one_layer is not None:
                step, step_inliers, step_matches = fit_reference_to_shot(load_image(raw_picture(plastic_type, "1_layer")), shot)
                if step is not None and step_inliers >= MIN_INLIERS:
                    transform = ProjectiveTransform(matrix=step.params @ to_one_layer.params)  # control -> 1 layer, then 1 layer -> 2 layers
                    inliers, matches, route = step_inliers, step_matches, "via 1_layer"
            if transform is None or inliers < MIN_INLIERS:
                print(f"{identifier}: NOT aligned ({inliers} agreeing of {matches} matches), left out")
                continue
            aligned = np.clip(warp(reference, transform.inverse, output_shape=shot.shape[:2], order=3, mode="edge"), 0, 1)
            x0, y0, x1, y1 = shared_rectangle(transform, reference.shape, shot.shape)
            if (x1 - x0) * (y1 - y0) < 0.4 * shot.shape[0] * shot.shape[1]:
                print(f"{identifier}: NOT used (the shared area is under 40% of the picture)")
                continue
            shot_crop, aligned_crop = shot[y0:y1, x0:x1], aligned[y0:y1, x0:x1]
            OUT.mkdir(parents=True, exist_ok=True)
            save_image(OUT / f"{identifier}_shot.png", shot_crop)
            save_image(OUT / f"{identifier}_reference.png", aligned_crop)
            row = {"id": identifier, "plastic_type": plastic_type, "layers": layers, "route": route, "inliers": inliers, "matches": matches,
                   "shared_share": round((x1 - x0) * (y1 - y0) / (shot.shape[0] * shot.shape[1]), 3),
                   "psnr_unaligned": round(psnr(shot_crop, reference[y0:y1, x0:x1]), 2), "psnr_aligned": round(psnr(shot_crop, aligned_crop), 2),
                   "degraded_path": f"plastic_layers/{identifier}_shot.png", "reference_path": f"plastic_layers/{identifier}_reference.png"}
            print(f"{identifier}: {inliers:4d} of {matches:4d} matches agree ({route}), PSNR {row['psnr_unaligned']:.2f} -> {row['psnr_aligned']:.2f} dB")
            rows.append(row)
    write_csv(rows, CURATED / "manifest_plastic_layers.csv")
    return rows


def work(job):
    """One aligned pair: every method on the whole picture, with all scores."""
    shot, reference = load_image(job["degraded"], SIDE), load_image(job["reference"], SIDE)
    everywhere = np.ones(shot.shape[:2], dtype=bool)
    rows = []
    for spec in job["methods"]:
        restored = np.clip(build_method(spec)(shot), 0, 1)
        rows.append({"picture": job["id"], "plastic_type": job["plastic_type"], "layers": job["layers"], "method": spec["label"],
                     **full_reference_scores(restored, reference), "psnr_affine": affine_psnr(restored, reference),
                     "psnr_lowpass": lowpass_psnr(restored, reference), "detail": detail_ratio(restored, reference, everywhere)})
    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def summarise(rows):
    """Per number of layers and method: mean scores, the gain over doing nothing (paired by picture) with its standard error."""
    summary = []
    for layers in LAYERS:
        chosen = [r for r in rows if r["layers"] == layers]
        none = {r["picture"]: r for r in chosen if r["method"] == "none"}
        for method in dict.fromkeys(r["method"] for r in chosen):
            mine = [r for r in chosen if r["method"] == method]
            gains = np.array([r["psnr"] - none[r["picture"]]["psnr"] for r in mine])
            affine_gains = np.array([r["psnr_affine"] - none[r["picture"]]["psnr_affine"] for r in mine])
            summary.append({"layers": layers, "method": method, "pictures": len(mine),
                            **{k: float(np.mean([r[k] for r in mine])) for k in ("psnr", "ssim", "psnr_affine", "psnr_lowpass", "detail")},
                            "gain_over_none": float(gains.mean()), "gain_se": float(gains.std(ddof=1) / np.sqrt(len(gains))) if len(gains) > 1 else 0.0,
                            "better_than_none": f"{int((gains > 0).sum())}/{len(gains)}", "affine_gain_over_none": float(affine_gains.mean())})
    return summary


def make_examples(manifest, summary):
    """For each pair: shot, best existing method, adaptive sharpening, reference."""
    def best_existing(layers):
        candidates = [r for r in summary if r["layers"] == layers and r["method"] not in ("none", "adaptive_sharpen", "wiener_fitted")]
        return max(candidates, key=lambda r: r["psnr"])["method"]
    specs = {s["label"]: s for s in method_specs() + DESIGNED}
    side, label_h = 220, 16
    sheet = Image.new("RGB", (side * 4, (side + label_h) * len(manifest)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, row in enumerate(manifest):
        shot, reference = load_image(CURATED / row["degraded_path"], SIDE), load_image(CURATED / row["reference_path"], SIDE)
        best = best_existing(row["layers"])
        panels = [(shot, f"{row['id']}: shot"), (np.clip(build_method(specs[best])(shot), 0, 1), best),
                  (np.clip(build_method(specs["adaptive_sharpen"])(shot), 0, 1), "adaptive_sharpen (ours)"), (reference, "reference (aligned)")]
        for c, (picture, caption) in enumerate(panels):
            tile = Image.fromarray(np.round(picture * 255).astype(np.uint8))
            tile.thumbnail((side, side))
            sheet.paste(tile, (c * side, r * (side + label_h) + label_h))
            draw.text((c * side + 3, r * (side + label_h) + 2), caption, fill="black")
    FIGURES.mkdir(parents=True, exist_ok=True)
    sheet.save(FIGURES / "plastic_layers_examples.jpg", quality=88)


def main(workers=None, resume=True):
    manifest = register_all()
    specs = method_specs() + DESIGNED
    jobs = [{"key": f"layers|{row['id']}", "id": row["id"], "plastic_type": row["plastic_type"], "layers": row["layers"], "methods": specs,
             "degraded": str(CURATED / row["degraded_path"]), "reference": str(CURATED / row["reference_path"])} for row in manifest]
    rows = run_stage("plastic_layers", fingerprint(specs, SIDE, [j["id"] for j in jobs]), jobs, work, workers=workers, memory_per_worker_gb=1.5, resume=resume)
    write_csv(rows, TABLES / "plastic_layers.csv")
    summary = summarise(rows)
    write_csv(summary, TABLES / "plastic_layers_summary.csv")
    make_examples(manifest, summary)
    for layers in LAYERS:
        chosen = sorted([r for r in summary if r["layers"] == layers], key=lambda r: -r["psnr"])
        none = next(r for r in chosen if r["method"] == "none")
        print(f"\n{layers}: doing nothing {none['psnr']:.2f} dB, SSIM {none['ssim']:.3f}, detail {none['detail']:.2f}")
        for r in chosen[:6]:
            print(f"   {r['method']:18} {r['psnr']:6.2f} dB  gain {r['gain_over_none']:+.2f} (se {r['gain_se']:.2f}) better on {r['better_than_none']}"
                  f"  affine gain {r['affine_gain_over_none']:+.2f}  SSIM {r['ssim']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--fresh", action="store_true", help="ignore saved progress and start again")
    arguments = parser.parse_args()
    main(arguments.workers, resume=not arguments.fresh)
