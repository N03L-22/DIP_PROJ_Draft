"""STAGE 2j - does our synthetic plastic look like the real plastic photographs? (The haze and glass models got this check in validate_models.py.)

Two checks on the 16 aligned real pairs (8 scenes x half and full coverage; see register_plastic.py):

  A. SIGNATURE  the same five numbers as for haze and glass (dark-channel shift, contrast ratio, brightness shift, share of pixels changed by more
     than 0.1, sharpness ratio), measured on the real pairs and on synthetic pairs made from NYU scenes with the mild / medium / heavy presets.
     The real numbers include the phone's different exposure and any leftover misalignment; the sharpness and contrast ratios are the safest.
  B. FIT  try to reproduce each real shot from its reference with nested models, scored by PSNR against the real shot:
        none          the reference itself
        exposure      one gain and offset per colour (the phone's different exposure and white balance; no plastic)
        uniform       the model in degrade/plastic.py: blur(J) x tint x t + A (1 - t) over the WHOLE picture = a Gaussian blur, then one gain
                      and offset per colour; the blur width is searched
        two-region    the plastic model on the smeared part of the picture and the exposure-only model on the crisp part, joined with a soft
                      edge. The regions come from where the shot lost detail relative to the reference (run_plastic_real.oracle_labels).
     'uniform' against 'exposure' says whether blur plus veil explain the plastic at all. 'two-region' against 'uniform' says whether the
     model must be allowed to cover only PART of the picture. The two-region fit has more free numbers, so it must win by a lot to count.

Output:  results/tables/plastic_model_signature.csv  plastic_model_fit.csv  plastic_model_validation_summary.csv
         results/figures/plastic_model_fit.png
Run from the project root, after register_plastic.py:  .venv/bin/python code/experiments/validate_plastic_model.py
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.datasets import load_clear_scenes  # noqa: E402
from common.filters import gaussian_blur  # noqa: E402
from common.imageio import load_image  # noqa: E402
from degrade import plastic  # noqa: E402
from degrade.presets import LEVELS, PRESETS  # noqa: E402
from experiments.run_plastic_real import CONDITIONS, oracle_labels, read_manifest, round_row, write_csv  # noqa: E402
from experiments.validate_models import signature  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
CURATED = PROJECT / "data" / "curated"
TABLES, FIGURES = PROJECT / "results" / "tables", PROJECT / "results" / "figures"
SIDE = 384
SYNTHETIC_SCENES = 12
BLUR_GRID = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24]  # blur widths tried, in pixels of the 384-pixel picture


def psnr(picture, target):
    return float(10 * np.log10(1.0 / max(np.mean((np.clip(picture, 0, 1) - target) ** 2), 1e-12)))


def fit_affine(source, target, mask):
    """Per colour, the gain and offset that bring `source` closest to `target` over the pixels in `mask` (least squares)."""
    return [np.polyfit(source[:, :, c][mask], target[:, :, c][mask], 1) for c in range(3)]


def apply_affine(picture, parameters):
    return np.stack([parameters[c][0] * picture[:, :, c] + parameters[c][1] for c in range(3)], axis=2)


def fit_plastic(reference, shot, mask):
    """Best blur width and per-colour gain and offset so that blur(reference) matches `shot` over `mask`. Returns (picture, width in pixels)."""
    best = None
    for width in BLUR_GRID:
        blurred = gaussian_blur(reference, width) if width > 0 else reference
        predicted = apply_affine(blurred, fit_affine(blurred, shot, mask))
        error = float(np.mean(((np.clip(predicted, 0, 1) - shot) ** 2)[mask]))
        if best is None or error < best[0]:
            best = (error, predicted, width)
    return best[1], best[2]


def fit_pair(reference, shot):
    """PSNR of the four nested models against the real shot, plus the blur widths found (as a share of the longer side)."""
    everywhere = np.ones(shot.shape[:2], dtype=bool)
    exposure = apply_affine(reference, fit_affine(reference, shot, everywhere))
    uniform, uniform_width = fit_plastic(reference, shot, everywhere)
    labels = oracle_labels(shot, reference)
    smeared, crisp = labels == 1, labels == 0
    smeared_model, smeared_width = fit_plastic(reference, shot, smeared)
    crisp_model = apply_affine(reference, fit_affine(reference, shot, crisp))  # the crisp part: only the exposure differs
    weight = np.clip(gaussian_blur(smeared.astype(np.float64), 0.02 * max(shot.shape[:2])), 0, 1)[:, :, None]  # soft edge between the regions
    two_region = weight * smeared_model + (1 - weight) * crisp_model
    longer = max(shot.shape[:2])
    return {"psnr_none": psnr(reference, shot), "psnr_exposure": psnr(exposure, shot), "psnr_uniform": psnr(uniform, shot), "psnr_two_region": psnr(two_region, shot),
            "blur_uniform": uniform_width / longer, "blur_smeared_part": smeared_width / longer, "smeared_share": float(smeared.mean())}


def real_rows():
    """Signature and fit for every real pair."""
    signatures, fits = [], []
    for row in read_manifest():
        shot, reference = load_image(CURATED / row["degraded_path"], SIDE), load_image(CURATED / row["reference_path"], SIDE)
        signatures.append({"world": "real", "group": row["level"], "picture": row["id"], **signature(shot, reference)})
        fits.append({"condition": row["level"], "picture": row["id"], **fit_pair(reference, shot)})
        print(f"  fitted {row['id']}", flush=True)
    return signatures, fits


def synthetic_rows():
    """Signature of synthetic plastic at each severity on NYU scenes."""
    rows = []
    scenes = load_clear_scenes(SYNTHETIC_SCENES, SIDE)
    for level in LEVELS:
        for clear, depth, identifier in scenes:
            degraded = np.clip(plastic.apply(clear, depth, PRESETS["plastic"][level]), 0, 1)
            rows.append({"world": "synthetic", "group": level, "picture": identifier, **signature(degraded, clear)})
    return rows


def summarise(signatures, fits):
    """One row per group: mean and spread of each signature number, and mean PSNR of each model."""
    summary = []
    fields = ("dark_shift", "contrast_ratio", "brightness_shift", "changed_share", "sharpness_ratio")
    for world, groups in (("real", CONDITIONS), ("synthetic", LEVELS)):
        for group in groups:
            own = [r for r in signatures if r["world"] == world and r["group"] == group]
            row = {"world": world, "group": group, "pictures": len(own)}
            for f in fields:
                row[f + "_mean"], row[f + "_sd"] = float(np.mean([r[f] for r in own])), float(np.std([r[f] for r in own]))
            if world == "real":
                own_fits = [r for r in fits if r["condition"] == group]
                for f in ("psnr_none", "psnr_exposure", "psnr_uniform", "psnr_two_region", "blur_uniform", "blur_smeared_part", "smeared_share"):
                    row[f] = float(np.mean([r[f] for r in own_fits]))
            summary.append(round_row(row))
    return summary


def make_figure(fits):
    """Bars: mean PSNR of each nested model against the real shot, for half and full."""
    names = ("psnr_none", "psnr_exposure", "psnr_uniform", "psnr_two_region")
    labels = ("none", "exposure only", "uniform plastic model", "two-region")
    figure, axis = plt.subplots(figsize=(7, 4))
    for k, condition in enumerate(CONDITIONS):
        values = [np.mean([r[n] for r in fits if r["condition"] == condition]) for n in names]
        bars = axis.bar(np.arange(4) + 0.38 * (k - 0.5), values, 0.36, label=f"plastic over the {condition} lens")
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.2, f"{value:.1f}", ha="center", fontsize=8)
    axis.set_xticks(range(4), labels)
    axis.set_ylabel("PSNR against the real plastic shot (dB)")
    axis.set_title("How well each model reproduces the real photographs (mean of 8)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES / "plastic_model_fit.png", dpi=130)
    plt.close(figure)


def main():
    print("fitting the real pairs ...")
    real_signatures, fits = real_rows()
    signatures = real_signatures + synthetic_rows()
    summary = summarise(signatures, fits)
    write_csv([round_row(r) for r in signatures], TABLES / "plastic_model_signature.csv")
    write_csv([round_row(r) for r in fits], TABLES / "plastic_model_fit.csv")
    write_csv(summary, TABLES / "plastic_model_validation_summary.csv")
    FIGURES.mkdir(parents=True, exist_ok=True)
    make_figure(fits)
    print("\nSIGNATURE (mean +- sd)            dark_shift   contrast_ratio  brightness_shift  changed_share  sharpness_ratio")
    for r in summary:
        print(f"  {r['world']:9}{r['group']:7}({r['pictures']:2}) " + "  ".join(f"{r[f + '_mean']:+7.3f}+-{r[f + '_sd']:.3f}" for f in ("dark_shift", "contrast_ratio", "brightness_shift", "changed_share", "sharpness_ratio")))
    print("\nFIT (PSNR dB against the real shot; blur as a share of the longer side)")
    for r in summary:
        if r["world"] == "real":
            print(f"  {r['group']:5} none {r['psnr_none']:.2f}  exposure {r['psnr_exposure']:.2f}  uniform {r['psnr_uniform']:.2f}  two-region {r['psnr_two_region']:.2f}   "
                  f"blur uniform {r['blur_uniform']:.4f}, smeared part {r['blur_smeared_part']:.4f}, smeared share {r['smeared_share']:.2f}")
    print("  synthetic presets use blur 0.003 / 0.006 / 0.012 of the longer side")


if __name__ == "__main__":
    main()
