"""STAGE 4n - our own plastic photographs: which restoration works, and does applying it LOCALLY beat applying it to the whole picture?

Data: 8 outdoor scenes, each photographed through plastic over HALF the lens ("half") and over the WHOLE lens ("full"), plus a no-plastic
reference of the same scene (code/data_tools/register_plastic.py lines them up; manifest data/curated/manifest_plastic.csv).

Why local: with plastic over only part of the lens, the damage differs from place to place (smeared on one side, crisp on the other), so one
global decision (a stretch range, a deblur strength) is wrong for part of the picture. Each method is therefore run in several ways:
  global    the method on the whole picture
  tiles2/4/8  tile by tile on a 2x2, 4x4, 8x8 grid, blended without seams                       (restore/local.py)
  dark3     three regions found FROM THE PICTURE by its dark channel, one run per region
  sharp2    two regions found FROM THE PICTURE by local sharpness (smeared against crisp), one run per region
  oracle2   two regions found with the help of the REFERENCE (where detail was really lost): an UPPER BOUND on what a perfect region finder gives
Scores: PSNR, SSIM, CIEDE2000 against the aligned reference, the five reference-free scores, and PSNR on the smeared part and on the crisp part
separately (from the reference-based regions), so we can see whether a method harms the side that was already fine.

Honest limits: 8 scenes, one phone, outdoors only; hand-held shots, so the reference differs in exposure and the leaves moved; the dB values are
NOT comparable with the exact-reference sets (haze, glass). Picking the best of 23 methods x 7 ways from 8 scenes is optimistic, so the summary
also reports a leave-one-scene-out check: choose the best setting on 7 scenes, score it on the 8th.

Output:  results/tables/plastic_real.csv  plastic_real_summary.csv  plastic_real_heldout.csv
         results/figures/plastic_real_local_vs_global.png  plastic_real_examples.jpg
Run from the project root, after register_plastic.py:  .venv/bin/python code/experiments/run_plastic_real.py
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.filters import gaussian_blur  # noqa: E402
from common.imageio import load_image  # noqa: E402
from common.parallel import fingerprint, run_stage  # noqa: E402
from experiments.run_local_vs_global import apply_variant  # noqa: E402
from metrics.full_reference import full_reference_scores  # noqa: E402
from metrics.no_reference import no_reference_scores  # noqa: E402
from restore import local  # noqa: E402
from restore.methods import REGISTRY, build_method  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
CURATED = PROJECT / "data" / "curated"
TABLES, FIGURES = PROJECT / "results" / "tables", PROJECT / "results" / "figures"
SIDE = 384  # longest side in pixels; the photographs are about 1200 tall, and tile-by-tile runs of 23 methods would be slow at full size
VARIANTS = ("global", "tiles2", "tiles4", "tiles8", "dark3", "sharp2", "oracle2")
CONDITIONS = ("half", "full")

# the methods: everything in configs/plastic.json, plus tools made for an uneven or tinted veil, plus a Wiener deblur for a wider blur
# (the config's Wiener assumes the synthetic blur of 0.6% of the picture; a real smear is much wider)
EXTRA_METHODS = [{"name": n} for n in ("stretch_rgb", "dcp_guided", "flat_field", "local_stats", "lowfreq_subtract", "gray_world", "von_kries")]
EXTRA_METHODS.append({"name": "wiener", "label": "wiener_wide", "params": {"blur_sigma": 0.02, "noise_to_signal": 0.01}})


def method_specs():
    """The list of method specs: the plastic config's methods followed by the extra ones. Each gets a unique `label`."""
    with open(PROJECT / "configs" / "plastic.json") as handle:
        specs = json.load(handle)["methods"] + EXTRA_METHODS
    for spec in specs:
        spec["label"] = spec.get("label", spec["name"])
        assert spec["name"] in REGISTRY, spec["name"]
    return specs


def detail_map(image):
    """How much fine detail each place has: blurred size of (picture minus a lightly blurred copy). Plastic smear lowers it."""
    grey = image.mean(axis=2)
    return gaussian_blur(np.abs(grey - gaussian_blur(grey, 1.5)), 4.0)


def oracle_labels(shot, reference):
    """Two regions from the reference: 1 where the shot lost the most detail compared with the reference (smeared), 0 elsewhere (crisp)."""
    loss = np.log((detail_map(reference) + 1e-3) / (detail_map(shot) + 1e-3))
    return local.quantile_labels(loss, 2)


def region_psnr(restored, reference, mask):
    """PSNR (dB) over the pixels where `mask` is True only."""
    return float(10 * np.log10(1.0 / max(np.mean(((restored - reference) ** 2)[mask]), 1e-12)))


def lowpass_psnr(restored, reference):
    """PSNR of the two pictures after blurring both (sigma = 2% of the longer side). A leaf that moved a few pixels is invisible after the blur,
    while a veil, a tint or a brightness error is not, so this scores the slow part of the picture and ignores hand-held misalignment."""
    sigma = 0.02 * max(reference.shape[:2])
    return float(10 * np.log10(1.0 / max(np.mean((gaussian_blur(restored, sigma) - gaussian_blur(reference, sigma)) ** 2), 1e-12)))


def affine_psnr(restored, reference):
    """PSNR after the best gain and offset per colour (least squares) is applied to the restored picture. The phone chose a different exposure and
    white balance for each shot, which is not the plastic's fault; this removes that difference and keeps what a gain and offset cannot fix."""
    fitted = np.empty_like(restored)
    for colour in range(3):
        gain, offset = np.polyfit(restored[:, :, colour].ravel(), reference[:, :, colour].ravel(), 1)
        fitted[:, :, colour] = gain * restored[:, :, colour] + offset
    return float(10 * np.log10(1.0 / max(np.mean((np.clip(fitted, 0, 1) - reference) ** 2), 1e-12)))


def detail_ratio(restored, reference, mask):
    """Fine detail of the restored picture divided by that of the reference, inside `mask`. 1 = as detailed as the reference, below 1 = still smeared,
    above 1 = more than the reference (noise or ringing added). Needs no alignment, because it compares amounts of detail, not pixels."""
    return float(detail_map(restored)[mask].mean() / max(detail_map(reference)[mask].mean(), 1e-9))


def work(job):
    """One job (in a worker): every method in every way on one aligned pair. Returns one row per method and variant."""
    shot, reference = load_image(job["degraded"], SIDE), load_image(job["reference"], SIDE)
    labels = oracle_labels(shot, reference)
    smeared, crisp = labels == 1, labels == 0
    rows = []
    for spec in job["methods"]:
        function = build_method(spec)
        for variant in (("global",) if spec["name"] == "none" else VARIANTS):  # tiling "do nothing" would only repeat it
            if variant == "oracle2":
                restored = local.segmented(function, shot, labels)
            else:
                restored = apply_variant(variant, function, shot, None)
            restored = np.clip(restored, 0, 1)
            rows.append({"condition": job["level"], "picture": job["id"], "scene": job["scene"], "method": spec["label"], "variant": variant,
                         **full_reference_scores(restored, reference),
                         "psnr_smeared": region_psnr(restored, reference, smeared), "psnr_crisp": region_psnr(restored, reference, crisp),
                         "psnr_lowpass": lowpass_psnr(restored, reference), "psnr_affine": affine_psnr(restored, reference),
                         "detail_smeared": detail_ratio(restored, reference, smeared), "detail_crisp": detail_ratio(restored, reference, crisp),
                         **no_reference_scores(restored)})
    return rows


def read_manifest():
    with open(CURATED / "manifest_plastic.csv") as handle:
        return list(csv.DictReader(handle))


def build_jobs(specs):
    return [{"key": f"plastic|{row['id']}", "id": row["id"], "level": row["level"], "scene": int(row["scene"]), "methods": specs,
             "degraded": str(CURATED / row["degraded_path"]), "reference": str(CURATED / row["reference_path"])} for row in read_manifest()]


def write_csv(rows, path):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), restval="")
        writer.writeheader()
        writer.writerows(rows)


def round_row(row):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}


def table_by_scene(rows, condition, score="psnr"):
    """{(method, variant): {scene: score}} for one condition."""
    table = {}
    for r in rows:
        if r["condition"] == condition:
            table.setdefault((r["method"], r["variant"]), {})[r["scene"]] = float(r[score])
    return table


def summarise(rows):
    """Per condition, method and variant: mean scores, paired gain over doing nothing, paired gain over the same method global, how many scenes improved."""
    summary = []
    for condition in CONDITIONS:
        table = table_by_scene(rows, condition)
        none = table[("none", "global")]
        scenes = sorted(none)
        for (method, variant), by_scene in table.items():
            own = [r for r in rows if r["condition"] == condition and r["method"] == method and r["variant"] == variant]
            gain_none = np.array([by_scene[s] - none[s] for s in scenes])
            glob = table[(method, "global")]
            gain_global = np.array([by_scene[s] - glob[s] for s in scenes])
            summary.append({"condition": condition, "method": method, "variant": variant, "scenes": len(scenes),
                            "psnr": np.mean([by_scene[s] for s in scenes]), "ssim": np.mean([float(r["ssim"]) for r in own]),
                            "ciede2000": np.mean([float(r["ciede2000"]) for r in own]),
                            "psnr_smeared": np.mean([float(r["psnr_smeared"]) for r in own]), "psnr_crisp": np.mean([float(r["psnr_crisp"]) for r in own]),
                            "psnr_lowpass": np.mean([float(r["psnr_lowpass"]) for r in own]), "psnr_affine": np.mean([float(r["psnr_affine"]) for r in own]),
                            "detail_smeared": np.mean([float(r["detail_smeared"]) for r in own]), "detail_crisp": np.mean([float(r["detail_crisp"]) for r in own]),
                            "uciqe": np.mean([float(r["uciqe"]) for r in own]), "entropy": np.mean([float(r["entropy"]) for r in own]),
                            "gain_over_none": gain_none.mean(), "gain_over_none_se": gain_none.std(ddof=1) / np.sqrt(len(scenes)),
                            "scenes_better_than_none": int((gain_none > 0).sum()),
                            "gain_over_global": gain_global.mean(), "scenes_better_than_global": int((gain_global > 0).sum())})
    return [round_row(r) for r in summary]


HELDOUT_SCORES = ("psnr", "psnr_affine", "psnr_lowpass", "ssim")  # higher is better for all four


def heldout_check(rows):
    """Leave-one-scene-out: pick the best (method, variant) on 7 scenes, score it on the 8th, for three kinds of choice:
    any setting, global settings only, local settings only. Done once per score. Returns rows (one per score, condition and kind) with the
    mean held-out gain over doing nothing (dB for the PSNRs, plain units for SSIM)."""
    out = []
    for score in HELDOUT_SCORES:
        for condition in CONDITIONS:
            table = table_by_scene(rows, condition, score)
            none = table[("none", "global")]
            scenes = sorted(none)
            kinds = {"any": lambda key: True, "global_only": lambda key: key[1] == "global", "local_only": lambda key: key[1] != "global"}
            for kind, allowed in kinds.items():
                keys = [k for k in table if allowed(k) and len(table[k]) == len(scenes)]
                held, chosen = [], []
                for left_out in scenes:
                    rest = [s for s in scenes if s != left_out]
                    best = max(keys, key=lambda k: np.mean([table[k][s] for s in rest]))
                    held.append(table[best][left_out] - none[left_out])
                    chosen.append(f"{best[0]}/{best[1]}")
                out.append({"score": score, "condition": condition, "choice_among": kind, "heldout_gain_over_none": round(float(np.mean(held)), 3),
                            "se": round(float(np.std(held, ddof=1) / np.sqrt(len(held))), 3), "scenes_improved": int((np.array(held) > 0).sum()),
                            "settings_chosen": "; ".join(sorted(set(chosen)))})
    return out


def make_figure(summary, specs):
    """Heat map per condition: rows are methods, columns the ways of applying them, colour = PSNR gain over doing nothing (dB)."""
    labels = [s["label"] for s in specs if s["name"] != "none"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 8.5), sharey=True)
    for axis, condition in zip(axes, CONDITIONS):
        grid = np.full((len(labels), len(VARIANTS)), np.nan)
        for r in summary:
            if r["condition"] == condition and r["method"] in labels:
                grid[labels.index(r["method"]), VARIANTS.index(r["variant"])] = r["gain_over_none"]
        # one shared colour scale (saturating at +-6 dB, so a single outlier such as Retinex does not wash out the rest); the numbers are exact
        image = axis.imshow(np.clip(grid, -6, 6), cmap="RdBu", vmin=-6, vmax=6, aspect="auto")
        axis.set_xticks(range(len(VARIANTS)), VARIANTS, rotation=45, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        axis.set_title(f"plastic over the {condition} lens", fontsize=10)
        for i in range(len(labels)):
            for j in range(len(VARIANTS)):
                if not np.isnan(grid[i, j]):
                    axis.text(j, i, f"{grid[i, j]:+.1f}", ha="center", va="center", fontsize=6.5)
        figure.colorbar(image, ax=axis, fraction=0.04)
    figure.tight_layout()
    figure.savefig(FIGURES / "plastic_real_local_vs_global.png", dpi=130)
    plt.close(figure)


def best_setting(summary, condition, local_wanted):
    """The (method, variant) with the highest mean PSNR for a condition, among global-only or local-only settings."""
    own = [r for r in summary if r["condition"] == condition and r["method"] != "none" and (r["variant"] != "global") == local_wanted]
    return max(own, key=lambda r: r["psnr"])


def make_examples(summary, specs):
    """For each condition, two scenes: shot | best global setting | best local setting | reference (the setting is the best on the mean)."""
    by_label = {s["label"]: s for s in specs}
    manifest = {r["id"]: r for r in read_manifest()}
    tiles = []
    for condition in CONDITIONS:
        chosen = [("global", best_setting(summary, condition, False)), ("local", best_setting(summary, condition, True))]
        for scene in (4, 8):  # a field with a clear half-smeared edge, and a detailed mural; two scenes keep the figure on one page
            row = manifest[f"{condition}_{scene}"]
            shot, reference = load_image(CURATED / row["degraded_path"], SIDE), load_image(CURATED / row["reference_path"], SIDE)
            labels = oracle_labels(shot, reference)
            panels = [(f"{condition} {scene}: shot", shot)]
            for kind, setting in chosen:
                function = build_method(by_label[setting["method"]])
                restored = local.segmented(function, shot, labels) if setting["variant"] == "oracle2" else apply_variant(setting["variant"], function, shot, None)
                panels.append((f"best {kind}: {setting['method']}/{setting['variant']}", np.clip(restored, 0, 1)))
            panels.append(("reference", reference))
            tiles.append(panels)
    width, height = tiles[0][0][1].shape[1], tiles[0][0][1].shape[0]
    sheet = Image.new("RGB", (width * 4, (height + 16) * len(tiles)), (30, 30, 30))
    for r, panels in enumerate(tiles):
        for c, (caption, picture) in enumerate(panels):
            sheet.paste(Image.fromarray(np.round(picture * 255).astype(np.uint8)), (c * width, r * (height + 16) + 16))
            ImageDraw.Draw(sheet).text((c * width + 3, r * (height + 16) + 2), caption, fill=(220, 220, 220))
    sheet.save(FIGURES / "plastic_real_examples.jpg", quality=90)


def make_photo_figure(scenes=(1, 4, 6, 8)):
    """The raw photographs for the report: one row per scene, columns no plastic | plastic over half the lens | plastic over the whole lens."""
    raw = PROJECT / "data" / "real" / "plastic" / "DIP_Images"
    width, height = 210, 280
    sheet = Image.new("RGB", (width * 3 + 4, (height + 16) * len(scenes)), (30, 30, 30))
    for r, scene in enumerate(scenes):
        for c, (folder, caption) in enumerate((("normal", "no plastic"), ("half_transperant", "plastic over half the lens"), ("full_transperant", "plastic over the whole lens"))):
            picture = Image.open(sorted((raw / folder).glob(f"{scene}.*"))[0]).convert("RGB").resize((width, height), Image.LANCZOS)
            sheet.paste(picture, (c * (width + 2), r * (height + 16) + 16))
            ImageDraw.Draw(sheet).text((c * (width + 2) + 3, r * (height + 16) + 2), f"scene {scene}: {caption}", fill=(220, 220, 220))
    sheet.save(FIGURES / "plastic_photos.jpg", quality=90)


def run(workers=None, resume=True):
    specs = method_specs()
    jobs = build_jobs(specs)
    started = time.time()
    # "scores-v2" is bumped whenever the set of scores in work() changes, so an old checkpoint is never mixed with new columns
    rows = run_stage("plastic_real", fingerprint(specs, SIDE, VARIANTS, [j["id"] for j in jobs], "scores-v2"), jobs, work, workers=workers, memory_per_worker_gb=1.5, resume=resume)
    print(f"{len(rows)} rows in {time.time() - started:.0f}s")
    write_csv([round_row(r) for r in rows], TABLES / "plastic_real.csv")
    summary = summarise(rows)
    write_csv(summary, TABLES / "plastic_real_summary.csv")
    write_csv(heldout_check(rows), TABLES / "plastic_real_heldout.csv")
    FIGURES.mkdir(parents=True, exist_ok=True)
    make_figure(summary, specs)
    make_examples(summary, specs)
    make_photo_figure()
    for condition in CONDITIONS:
        none = next(r for r in summary if r["condition"] == condition and r["method"] == "none")
        print(f"\n{condition}: doing nothing = {none['psnr']:.2f} dB, SSIM {none['ssim']:.3f}")
        for r in sorted([r for r in summary if r["condition"] == condition and r["method"] != "none"], key=lambda r: -r["psnr"])[:8]:
            print(f"   {r['method']:18}{r['variant']:9} {r['psnr']:6.2f} dB  gain {r['gain_over_none']:+.2f} (se {r['gain_over_none_se']:.2f}) better on {r['scenes_better_than_none']}/8 scenes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--fresh", action="store_true", help="ignore saved progress and start again")
    parser.add_argument("--time-one", action="store_true", help="time one picture pair (all methods and ways) and stop")
    arguments = parser.parse_args()
    if arguments.time_one:
        started = time.time()
        job = build_jobs(method_specs())[0]
        result = work(job)
        print(f"{len(result)} rows for {job['id']} in {time.time() - started:.0f}s")
    else:
        run(arguments.workers, resume=not arguments.fresh)
