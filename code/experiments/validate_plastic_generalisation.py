"""Does our plastic model, and the pipeline built on it, carry over to BOTH kinds of real plastic photograph, and does it match theory?

Two real scenarios:
  coverage  8 outdoor scenes, plastic over half / the whole lens            (register_plastic.py -> manifest_plastic.csv)
  layers    one indoor room, 4 plastic types, 1 or 2 layers over the lens   (run_plastic_layers.py -> manifest_plastic_layers.csv)

A. MODEL FIT. The nested fits of validate_plastic_model.py (exposure only, uniform plastic, two regions) on every layer pair, so the
   layers can be set beside the coverage photographs already fitted there.
B. THEORY. Our model is a Gaussian blur, a per-colour gain and a veil, so in the frequency domain the share of detail kept at
   frequency f (the spectral ratio, common/spectra.py) should be
        uniform plastic          R(f) = a exp(-2 pi^2 sigma^2 f^2)
        plastic over a share c   R(f) = c a exp(-2 pi^2 sigma^2 f^2) + (1 - c)       (the uncovered part keeps everything)
        two identical layers     R2(f) = R1(f)^2, sigma2 = sqrt(2) sigma1             (two blurs in a row add their variances)
   Each formula is fitted to the measured R(f) of every real pair and its error reported; the last one is checked by predicting the
   2-layer curve from the 1-layer curve of the same plastic type (types 2 and 4; no fitting at all).
C. RANKING. Does a made-up world rank the 16 plastic methods like each real scenario? Made-up worlds: the existing uniform and
   half-coverage worlds (plastic_coverage_synthetic.csv) plus a new 'mild, 2 layers' world (the mild preset applied twice).
D. PIPELINE. The gain of the recommended steps (unsharp mask; our adaptive sharpening) over doing nothing in every real scenario.

Honest limits: 3 + 2 aligned layer pairs (3 of 7 could not be aligned), one room, one phone. Spearman over 16 methods with 2 or 3
pictures has a wide interval; the intervals are reported, read them before the point values.

Output:  results/tables/plastic_generalisation_fit.csv  plastic_generalisation_theory.csv  plastic_generalisation_ranking.csv
         plastic_generalisation_pipeline.csv   results/figures/plastic_generalisation.png
Run from the project root, after run_plastic_layers.py and check_plastic_coverage.py:
         .venv/bin/python code/experiments/validate_plastic_generalisation.py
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
from common.imageio import load_image  # noqa: E402
from common.parallel import fingerprint, run_stage  # noqa: E402
from common.spectra import amplitude_ratio, ring_edges  # noqa: E402
from common.stats import luminance  # noqa: E402
from degrade import plastic  # noqa: E402
from degrade.presets import PRESETS  # noqa: E402
from experiments.check_plastic_coverage import RESAMPLES, agreement, matrix, methods  # noqa: E402
from experiments.run_plastic_real import round_row, write_csv  # noqa: E402
from experiments.validate_plastic_model import fit_pair  # noqa: E402
from metrics.full_reference import full_reference_scores  # noqa: E402
from restore.methods import build_method  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
CURATED = PROJECT / "data" / "curated"
TABLES, FIGURES = PROJECT / "results" / "tables", PROJECT / "results" / "figures"
SIDE = 384
SCENES = 12
EDGES = ring_edges(36, 0.5)
CENTRES = 0.5 * (EDGES[:-1] + EDGES[1:])
FIT_BAND = (CENTRES > 0.02) & (CENTRES < 0.35)  # leave out the lowest rings (veil and exposure live there) and the noisiest top rings
SIGMAS = np.linspace(0.0, 6.0, 121)             # blur widths tried for the theory curves, in pixels of the 384-pixel picture


def real_pairs():
    """Every aligned real pair: (scenario, condition, id, plastic type or scene, shot, reference)."""
    pairs = []
    with open(CURATED / "manifest_plastic.csv") as handle:
        for row in csv.DictReader(handle):
            pairs.append(("coverage", row["level"], row["id"], row["scene"], row["degraded_path"], row["reference_path"]))
    with open(CURATED / "manifest_plastic_layers.csv") as handle:
        for row in csv.DictReader(handle):
            pairs.append(("layers", row["layers"], row["id"], row["plastic_type"], row["degraded_path"], row["reference_path"]))
    return [(s, c, i, k, load_image(CURATED / d, SIDE), load_image(CURATED / r, SIDE)) for s, c, i, k, d, r in pairs]


def gaussian_curve(sigma):
    return np.exp(-2 * np.pi ** 2 * sigma ** 2 * CENTRES ** 2)


def fit_uniform(ratio):
    """Best a and sigma for R = a g(sigma) over the fit band (a by least squares for each sigma). Returns (rms error, a, sigma)."""
    best = None
    for sigma in SIGMAS:
        g = gaussian_curve(sigma)[FIT_BAND]
        a = float(np.dot(g, ratio[FIT_BAND]) / max(np.dot(g, g), 1e-12))
        error = float(np.sqrt(np.mean((a * g - ratio[FIT_BAND]) ** 2)))
        if best is None or error < best[0]:
            best = (error, a, sigma)
    return best


def fit_partial(ratio):
    """Best c, a, sigma for R = c a g(sigma) + (1 - c): for each sigma, (c a) and (1 - c) by least squares, c kept in [0, 1]."""
    best = None
    for sigma in SIGMAS:
        g = gaussian_curve(sigma)[FIT_BAND]
        design = np.stack([g, np.ones_like(g)], axis=1)
        (ca, rest), *_ = np.linalg.lstsq(design, ratio[FIT_BAND], rcond=None)
        c = float(np.clip(1 - rest, 0, 1))
        a = float(ca / c) if c > 1e-6 else 0.0
        prediction = c * a * g + (1 - c)
        error = float(np.sqrt(np.mean((prediction - ratio[FIT_BAND]) ** 2)))
        if best is None or error < best[0]:
            best = (error, a, sigma, c)
    return best


def model_and_theory(pairs):
    """A and B: nested model fits and spectral-theory fits for every real pair, plus the layer-stacking prediction."""
    fits, theory, ratios = [], [], {}
    for scenario, condition, identifier, key, shot, reference in pairs:
        fits.append({"scenario": scenario, "condition": condition, "picture": identifier, **fit_pair(reference, shot)})
        ratio = amplitude_ratio(luminance(shot), luminance(reference), EDGES)
        ratios[identifier] = ratio
        uniform_error, a, sigma = fit_uniform(ratio)
        partial_error, pa, psigma, c = fit_partial(ratio)
        theory.append({"scenario": scenario, "condition": condition, "picture": identifier, "check": "shape",
                       "uniform_rms": uniform_error, "uniform_a": a, "uniform_sigma_px": sigma,
                       "partial_rms": partial_error, "partial_a": pa, "partial_sigma_px": psigma, "partial_coverage": c})
    for plastic_type in ("1", "2", "3", "4"):  # stacking: predict the 2-layer curve from the 1-layer curve, nothing fitted
        one, two = ratios.get(f"type{plastic_type}_1_layer"), ratios.get(f"type{plastic_type}_2_layers")
        if one is None or two is None:
            continue
        _, _, sigma_one = fit_uniform(one)
        _, _, sigma_two = fit_uniform(two)
        theory.append({"scenario": "layers", "condition": "2 from 1", "picture": f"type{plastic_type}", "check": "stacking",
                       "squared_rms": float(np.sqrt(np.mean((one[FIT_BAND] ** 2 - two[FIT_BAND]) ** 2))),
                       "unchanged_rms": float(np.sqrt(np.mean((one[FIT_BAND] - two[FIT_BAND]) ** 2))),
                       "sigma_1_px": sigma_one, "sigma_2_px": sigma_two, "sigma_2_predicted_px": float(np.sqrt(2) * sigma_one)})
    return fits, theory, ratios


def two_layer_work(job):
    """One NYU scene through two mild sheets (the model applied twice): every plastic method, scored against the clear scene."""
    clear, depth, _ = load_clear_scenes(SCENES, SIDE, only=job["scene"])[0]
    once = plastic.apply(clear, depth, PRESETS["plastic"]["mild"])
    degraded = np.clip(plastic.apply(once, depth, PRESETS["plastic"]["mild"]), 0, 1)
    rows = []
    for spec in job["methods"]:
        scores = full_reference_scores(np.clip(build_method(spec)(degraded), 0, 1), clear)
        rows.append({"world": "mild-2layers", "scene": job["scene"], "method": spec["name"], "psnr": scores["psnr"], "ssim": scores["ssim"]})
    return rows


def ranking(workers):
    """C: Spearman between every made-up world and every real scenario, on PSNR and on exposure-matched PSNR."""
    specs = methods()
    names = [s["name"] for s in specs]
    jobs = [{"key": f"mild-2layers|{scene}", "scene": scene, "methods": specs} for scene in range(SCENES)]
    synthetic = run_stage("plastic_two_layers", fingerprint(specs, SIDE, SCENES, "mild x2"), jobs, two_layer_work, workers=workers, memory_per_worker_gb=1.0)
    with open(TABLES / "plastic_coverage_synthetic.csv") as handle:
        synthetic += [{**r, "scene": int(r["scene"])} for r in csv.DictReader(handle)]
    with open(TABLES / "plastic_real.csv") as handle:
        real = [{**r, "scene": int(r["scene"])} for r in csv.DictReader(handle) if r["variant"] == "global" and r["method"] in names]
    with open(TABLES / "plastic_layers.csv") as handle:
        real += [{**r, "condition": r["layers"], "scene": int(r["plastic_type"])} for r in csv.DictReader(handle) if r["method"] in names]
    generator = np.random.default_rng(0)
    output = []
    for condition in ("half", "full", "1_layer", "2_layers"):
        own = [r for r in real if r["condition"] == condition]
        for real_score in ("psnr", "psnr_affine"):
            real_matrix = matrix(own, names, real_score)
            for world in ("uniform-mild", "uniform-medium", "half-mild", "mild-2layers"):
                synthetic_matrix = matrix([r for r in synthetic if r["world"] == world], names, "psnr")
                (spearman, _), low, high = agreement(synthetic_matrix, real_matrix, generator)
                output.append({"real": condition, "real_pictures": len(real_matrix), "real_score": real_score, "synthetic_world": world,
                               "spearman": spearman, "spearman_low": low[0], "spearman_high": high[0],
                               "best_on_synthetic": names[int(np.argmax(synthetic_matrix.mean(0)))], "best_on_real": names[int(np.argmax(real_matrix.mean(0)))]})
    return output


def pipeline():
    """D: gain over doing nothing of unsharp masking and adaptive sharpening in each real scenario (PSNR and exposure-matched PSNR)."""
    rows = []
    with open(TABLES / "designed_operations_summary.csv") as handle:
        for r in csv.DictReader(handle):
            if r["world"].startswith("real") and r["method"] in ("unsharp", "adaptive_sharpen"):
                rows.append({"scenario": r["world"], "method": r["method"], "pictures": int(r["pictures"]), "psnr_gain": float(r["psnr_gain"]),
                             "psnr_gain_se": float(r["psnr_gain_se"]), "better_on": f"{r['psnr_scenes_better']}/{r['pictures']}",
                             "affine_gain": float(r["psnr_affine_gain"])})
    with open(TABLES / "plastic_layers_summary.csv") as handle:
        for r in csv.DictReader(handle):
            if r["method"] in ("unsharp", "adaptive_sharpen"):
                rows.append({"scenario": f"real {r['layers'].replace('_', ' ')}", "method": r["method"], "pictures": int(r["pictures"]),
                             "psnr_gain": float(r["gain_over_none"]), "psnr_gain_se": float(r["gain_se"]), "better_on": r["better_than_none"],
                             "affine_gain": float(r["affine_gain_over_none"])})
    return rows


def make_figure(ratios, theory, ranking_rows):
    """Left: measured R(f) with the uniform and partial theory curves for one picture per condition. Middle: the stacking prediction.
    Right: rank agreement of each made-up world with each real scenario."""
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    colours = {"half": "#3b6ea8", "full": "#2e7d4f", "1_layer": "#b5651d", "2_layers": "#8e3b8e"}
    for row in theory:
        if row["check"] != "shape" or row["picture"] not in ("half_4", "full_4", "type4_1_layer", "type4_2_layers"):
            continue
        colour = colours[row["condition"]]
        axes[0].plot(CENTRES, ratios[row["picture"]], color=colour, lw=2, label=f"{row['picture']} measured")
        axes[0].plot(CENTRES, row["uniform_a"] * gaussian_curve(row["uniform_sigma_px"]), color=colour, ls="--", lw=1)
        axes[0].plot(CENTRES, row["partial_coverage"] * row["partial_a"] * gaussian_curve(row["partial_sigma_px"]) + 1 - row["partial_coverage"], color=colour, ls=":", lw=1.5)
    axes[0].set(title="Detail kept per frequency: measured (solid),\nuniform theory (dashed), partial theory (dotted)", xlabel="frequency (cycles per pixel)", ylabel="spectral ratio R(f)", ylim=(0, 1.3))
    axes[0].legend(fontsize=7)
    for plastic_type, colour in (("2", "#3b6ea8"), ("4", "#b5651d")):
        one, two = ratios.get(f"type{plastic_type}_1_layer"), ratios.get(f"type{plastic_type}_2_layers")
        if one is None or two is None:
            continue
        axes[1].plot(CENTRES, one, color=colour, lw=1, alpha=0.6, label=f"type {plastic_type}: 1 layer")
        axes[1].plot(CENTRES, two, color=colour, lw=2, label=f"type {plastic_type}: 2 layers, measured")
        axes[1].plot(CENTRES, one ** 2, color=colour, lw=2, ls="--", label=f"type {plastic_type}: 2 layers, theory R1 squared")
    axes[1].set(title="Two layers: theory says R2 = R1 squared", xlabel="frequency (cycles per pixel)", ylim=(0, 1.3))
    axes[1].legend(fontsize=7)
    conditions, worlds = ("half", "full", "1_layer", "2_layers"), ("uniform-mild", "uniform-medium", "half-mild", "mild-2layers")
    grid = np.array([[next(r["spearman"] for r in ranking_rows if r["real"] == c and r["synthetic_world"] == w and r["real_score"] == "psnr") for w in worlds] for c in conditions])
    image = axes[2].imshow(grid, cmap="RdBu", vmin=-1, vmax=1)
    for i in range(len(conditions)):
        for j in range(len(worlds)):
            axes[2].text(j, i, f"{grid[i, j]:+.2f}", ha="center", va="center", fontsize=9)
    axes[2].set(xticks=range(len(worlds)), yticks=range(len(conditions)), title="Rank agreement, made-up world vs real (Spearman, PSNR)")
    axes[2].set_xticklabels(worlds, rotation=20, fontsize=8)
    axes[2].set_yticklabels([f"real {c}" for c in conditions], fontsize=8)
    figure.colorbar(image, ax=axes[2], fraction=0.046)
    figure.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "plastic_generalisation.png", dpi=130)


def main(workers=None):
    pairs = real_pairs()
    fits, theory, ratios = model_and_theory(pairs)
    write_csv([round_row(r) for r in fits], TABLES / "plastic_generalisation_fit.csv")
    write_csv([round_row(r) for r in theory if r["check"] == "shape"], TABLES / "plastic_generalisation_theory.csv")
    write_csv([round_row(r) for r in theory if r["check"] == "stacking"], TABLES / "plastic_generalisation_stacking.csv")
    ranking_rows = [round_row(r) for r in ranking(workers)]
    write_csv(ranking_rows, TABLES / "plastic_generalisation_ranking.csv")
    pipeline_rows = [round_row(r) for r in pipeline()]
    write_csv(pipeline_rows, TABLES / "plastic_generalisation_pipeline.csv")
    make_figure(ratios, theory, ranking_rows)

    print("\nA. model fit (PSNR of the model against the real shot, dB), mean per condition")
    for condition in ("half", "full", "1_layer", "2_layers"):
        own = [r for r in fits if r["condition"] == condition]
        print(f"   {condition:9} n={len(own)}  none {np.mean([r['psnr_none'] for r in own]):.2f}  exposure {np.mean([r['psnr_exposure'] for r in own]):.2f}"
              f"  uniform {np.mean([r['psnr_uniform'] for r in own]):.2f}  two-region {np.mean([r['psnr_two_region'] for r in own]):.2f}"
              f"  blur {np.mean([r['blur_uniform'] for r in own]):.4f}")
    print("\nB. theory: RMS error of the theoretical R(f), mean per condition")
    for condition in ("half", "full", "1_layer", "2_layers"):
        own = [r for r in theory if r["check"] == "shape" and r["condition"] == condition]
        print(f"   {condition:9} uniform {np.mean([r['uniform_rms'] for r in own]):.3f}  partial {np.mean([r['partial_rms'] for r in own]):.3f}"
              f"  coverage fitted {np.mean([r['partial_coverage'] for r in own]):.2f}  sigma {np.mean([r['uniform_sigma_px'] for r in own]):.2f} px")
    for r in theory:
        if r["check"] == "stacking":
            print(f"   stacking {r['picture']}: R2 vs R1^2 rms {r['squared_rms']:.3f} (vs R1 unchanged {r['unchanged_rms']:.3f});"
                  f" sigma1 {r['sigma_1_px']:.2f}, sigma2 {r['sigma_2_px']:.2f}, predicted {r['sigma_2_predicted_px']:.2f} px")
    print("\nC. rank agreement (Spearman on PSNR, 95% interval)")
    for r in ranking_rows:
        if r["real_score"] == "psnr":
            print(f"   real {r['real']:9}(n={r['real_pictures']}) vs {r['synthetic_world']:15} {r['spearman']:+.2f} [{r['spearman_low']:+.2f}, {r['spearman_high']:+.2f}]"
                  f"  best made-up {r['best_on_synthetic']:15} best real {r['best_on_real']}")
    print("\nD. recommended steps, gain over doing nothing (dB)")
    for r in pipeline_rows:
        print(f"   {r['scenario']:22} {r['method']:17} {r['psnr_gain']:+.2f} (se {r['psnr_gain_se']:.2f}) better on {r['better_on']}  exposure-matched {r['affine_gain']:+.2f}")


if __name__ == "__main__":
    main()
