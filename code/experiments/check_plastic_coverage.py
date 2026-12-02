"""STAGE 5c - does letting the synthetic plastic cover only PART of the picture make it rank the methods more like our real photographs?

validate_plastic_model.py found that real half-covered photographs are explained much better by a model with a covered and an uncovered
part (+2.1 dB) than by the whole-picture model, so degrade/plastic.py now has a `coverage` setting. This is the check that the change helps
where it matters, the ranking of the restoration methods (the same question Stage 5 asks of haze and glass):

  synthetic worlds   uniform  (coverage 1, the old model)  and  half  (coverage 0.5)   x   mild and medium preset, on NYU scenes
  real worlds        our half-covered and fully covered photographs (the 'global' rows of plastic_real.csv)
  question           Spearman and Kendall rank agreement of the mean score of each method (the 16 methods of configs/plastic.json, "none" included)
Scores: PSNR and SSIM; for the real photographs also PSNR after the best gain and offset per colour (the phone's exposure removed), which is
the fairer partner of a synthetic picture whose exposure is exact. 95% intervals come from resampling scenes in BOTH worlds (1000 times),
because 8 real scenes and 16 methods make a single correlation number very uncertain.

Output:  results/tables/plastic_coverage_synthetic.csv  plastic_coverage_agreement.csv
Run from the project root, after run_plastic_real.py:  .venv/bin/python code/experiments/check_plastic_coverage.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.datasets import load_clear_scenes  # noqa: E402
from common.parallel import fingerprint, run_stage  # noqa: E402
from degrade import plastic  # noqa: E402
from degrade.presets import PRESETS  # noqa: E402
from experiments.run_plastic_real import round_row, write_csv  # noqa: E402
from metrics.full_reference import full_reference_scores  # noqa: E402
from restore.methods import build_method  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
TABLES = PROJECT / "results" / "tables"
SIDE = 384
SCENES = 12
WORLDS = {"uniform-mild": ("mild", 1.0), "uniform-medium": ("medium", 1.0), "half-mild": ("mild", 0.5), "half-medium": ("medium", 0.5)}
RESAMPLES = 1000


def methods():
    with open(PROJECT / "configs" / "plastic.json") as handle:
        return json.load(handle)["methods"]


def work(job):
    """One job (in a worker): one synthetic world and one NYU scene, every method, scored against the clear scene."""
    clear, depth, identifier = load_clear_scenes(SCENES, SIDE, only=job["scene"])[0]
    level, coverage = WORLDS[job["world"]]
    degraded = np.clip(plastic.apply(clear, depth, {**PRESETS["plastic"][level], "coverage": coverage}), 0, 1)
    rows = []
    for spec in job["methods"]:
        scores = full_reference_scores(np.clip(build_method(spec)(degraded), 0, 1), clear)
        rows.append({"world": job["world"], "scene": job["scene"], "method": spec["name"], "psnr": scores["psnr"], "ssim": scores["ssim"]})
    return rows


def matrix(rows, names, score):
    """Array (scenes, methods) of one score, columns in the order of `names`."""
    scenes = sorted({r["scene"] for r in rows})
    lookup = {(r["scene"], r["method"]): float(r[score]) for r in rows}
    return np.array([[lookup[(s, n)] for n in names] for s in scenes])


def agreement(a, b, generator):
    """Spearman and Kendall between the method means of two (scenes, methods) arrays, with 95% bootstrap intervals over scenes in both."""
    point = (spearmanr(a.mean(0), b.mean(0)).statistic, kendalltau(a.mean(0), b.mean(0)).statistic)
    boots = []
    for _ in range(RESAMPLES):
        ra, rb = a[generator.integers(0, len(a), len(a))].mean(0), b[generator.integers(0, len(b), len(b))].mean(0)
        boots.append((spearmanr(ra, rb).statistic, kendalltau(ra, rb).statistic))
    low, high = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return point, low, high


def main(workers=None, resume=True):
    specs = methods()
    names = [s["name"] for s in specs]
    jobs = [{"key": f"{world}|{scene}", "world": world, "scene": scene, "methods": specs} for world in WORLDS for scene in range(SCENES)]
    rows = run_stage("plastic_coverage", fingerprint(specs, SIDE, SCENES, WORLDS), jobs, work, workers=workers, memory_per_worker_gb=1.0, resume=resume)
    write_csv([round_row(r) for r in rows], TABLES / "plastic_coverage_synthetic.csv")

    with open(TABLES / "plastic_real.csv") as handle:
        real_all = [r for r in csv.DictReader(handle) if r["variant"] == "global" and r["method"] in names]
    generator = np.random.default_rng(0)
    output = []
    for real_condition in ("half", "full"):
        real = [r for r in real_all if r["condition"] == real_condition]
        for real_score, synthetic_score in (("psnr", "psnr"), ("psnr_affine", "psnr"), ("ssim", "ssim")):
            real_matrix = matrix([{**r, "scene": int(r["scene"])} for r in real], names, real_score)
            best_real = names[int(np.argmax(real_matrix.mean(0)))]
            for world in WORLDS:
                synthetic_matrix = matrix([r for r in rows if r["world"] == world], names, synthetic_score)
                (spearman, kendall), low, high = agreement(synthetic_matrix, real_matrix, generator)
                best_synthetic = names[int(np.argmax(synthetic_matrix.mean(0)))]
                output.append({"real": real_condition, "real_score": real_score, "synthetic_world": world, "methods": len(names), "spearman": spearman, "spearman_low": low[0],
                               "spearman_high": high[0], "kendall": kendall, "kendall_low": low[1], "kendall_high": high[1],
                               "best_on_synthetic": best_synthetic, "best_on_real": best_real})
    output = [round_row(r) for r in output]
    write_csv(output, TABLES / "plastic_coverage_agreement.csv")
    print("rank agreement of the methods, synthetic world against real photographs (Spearman, 95% interval over scenes)")
    for r in output:
        print(f"  real {r['real']:4} on {r['real_score']:11} vs {r['synthetic_world']:15} {r['spearman']:+.2f} [{r['spearman_low']:+.2f}, {r['spearman_high']:+.2f}]  Kendall {r['kendall']:+.2f}   "
              f"best synthetic: {r['best_on_synthetic']:15} best real: {r['best_on_real']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--fresh", action="store_true")
    arguments = parser.parse_args()
    main(arguments.workers, resume=not arguments.fresh)
