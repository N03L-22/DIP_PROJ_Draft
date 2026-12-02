"""STAGE 4p - do the operations we DESIGNED (restore/derived.py) beat the ones we already had, for plastic?

Two kinds of pictures, so that a result on one can be checked on the other:
  real   our 8 half-covered and 8 whole-lens plastic photographs, scored with every score of run_plastic_real.py (PSNR, SSIM, and the three that
         tolerate hand-held misalignment and exposure: PSNR after gain and offset, PSNR of blurred pictures, fine-detail ratio), also on the
         smeared and the crisp part separately;
  made-up  NYU scenes seen through plastic of the medium preset covering the whole picture (coverage 1) or half of it (coverage 0.5, the part under
         the sheet is known exactly), scored against the exact clear picture.
Compared: nothing, unsharp, Wiener, CLS (the existing methods that did best or most instructively) and the designed ones:
  wiener_fitted (blur width fitted on our photographs), deblur_smeared (deblur only the smeared part), adaptive_sharpen (boost detail only as much as it was lost).
adaptive_sharpen is also run with other settings. Those runs show how sensitive it is, they are NOT used to pick its default (chosen beforehand).

Output:  results/tables/designed_operations.csv (one row per picture and method)  designed_operations_summary.csv (means and paired gains)
Run from the project root, after run_plastic_real.py:  .venv/bin/python code/experiments/evaluate_designed_operations.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.datasets import load_clear_scenes  # noqa: E402
from common.imageio import load_image  # noqa: E402
from common.parallel import fingerprint, run_stage  # noqa: E402
from degrade import plastic  # noqa: E402
from degrade.presets import PRESETS  # noqa: E402
from experiments.run_plastic_real import CURATED, affine_psnr, detail_ratio, lowpass_psnr, oracle_labels, read_manifest, region_psnr  # noqa: E402
from metrics.full_reference import full_reference_scores  # noqa: E402
from restore.methods import build_method  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
TABLES = PROJECT / "results" / "tables"
SIDE = 384
SCENES = 12
METHODS = [{"name": "none"}, {"name": "unsharp"}, {"name": "wiener"}, {"name": "cls"}, {"name": "wiener_fitted"}, {"name": "deblur_smeared"}, {"name": "adaptive_sharpen"},
           {"name": "adaptive_sharpen", "label": "adaptive_sharpen_q75", "params": {"quantile": 0.75}}, {"name": "adaptive_sharpen", "label": "adaptive_sharpen_q95", "params": {"quantile": 0.95}},
           {"name": "adaptive_sharpen", "label": "adaptive_sharpen_gain2", "params": {"max_gain": 2.0}}, {"name": "adaptive_sharpen", "label": "adaptive_sharpen_gain5", "params": {"max_gain": 5.0}},
           {"name": "blur_guided_um"}, {"name": "polesel_aum"},
           {"name": "match_covered"}, {"name": "match_then_sharpen"}, {"name": "wiener_regularised"}]
for _spec in METHODS:
    _spec["label"] = _spec.get("label", _spec["name"])
MADE_UP_WORLDS = {"made-up whole picture": 1.0, "made-up half covered": 0.5}


def real_jobs():
    return [{"key": f"real|{r['id']}", "world": "real " + ("whole lens" if r["level"] == "full" else "half lens"), "picture": r["id"], "degraded": str(CURATED / r["degraded_path"]),
             "reference": str(CURATED / r["reference_path"])} for r in read_manifest()]


def made_up_jobs():
    return [{"key": f"made|{world}|{scene}", "world": world, "picture": f"scene{scene}", "scene": scene, "coverage": coverage} for world, coverage in MADE_UP_WORLDS.items() for scene in range(SCENES)]


def work(job):
    """One picture (in a worker): every method, scored. Real photographs get every score; made-up ones the exact ones plus the covered and uncovered part."""
    if job["world"].startswith("real"):
        shot, reference = load_image(job["degraded"], SIDE), load_image(job["reference"], SIDE)
        labels = oracle_labels(shot, reference)
        smeared = labels == 1
    else:
        clear, depth, _ = load_clear_scenes(SCENES, SIDE, only=job["scene"])[0]
        shot = np.clip(plastic.apply(clear, depth, {**PRESETS["plastic"]["medium"], "coverage": job["coverage"]}), 0, 1)
        reference = clear
        smeared = np.broadcast_to(plastic.coverage_mask(*shot.shape[:2], job["coverage"], 0.03)[:, :, 0] > 0.5, shot.shape[:2]) if job["coverage"] < 1.0 else np.ones(shot.shape[:2], bool)
    crisp = ~smeared
    rows = []
    for spec in METHODS:
        restored = np.clip(np.nan_to_num(build_method(spec)(shot), nan=0.0), 0, 1)
        scores = full_reference_scores(restored, reference)
        row = {"world": job["world"], "picture": job["picture"], "method": spec["label"], "psnr": scores["psnr"], "ssim": scores["ssim"],
               "psnr_smeared": region_psnr(restored, reference, smeared), "psnr_crisp": region_psnr(restored, reference, crisp) if crisp.any() else ""}
        if job["world"].startswith("real"):
            row.update({"psnr_affine": affine_psnr(restored, reference), "psnr_lowpass": lowpass_psnr(restored, reference),
                        "detail_smeared": detail_ratio(restored, reference, smeared), "detail_crisp": detail_ratio(restored, reference, crisp)})
        rows.append(row)
    return rows


def write_csv(rows, path):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), restval="")
        writer.writeheader()
        writer.writerows(rows)


def summarise(rows):
    """Per world and method: the mean of every score, and the paired gain in PSNR and SSIM over doing nothing (mean and standard error over pictures)."""
    summary = []
    for world in dict.fromkeys(r["world"] for r in rows):
        own = [r for r in rows if r["world"] == world]
        none = {r["picture"]: r for r in own if r["method"] == "none"}
        for label in dict.fromkeys(r["method"] for r in own):
            mine = [r for r in own if r["method"] == label]
            row = {"world": world, "method": label, "pictures": len(mine)}
            for score in ("psnr", "ssim", "psnr_smeared", "psnr_crisp", "psnr_affine", "psnr_lowpass", "detail_smeared", "detail_crisp"):
                values = [float(r[score]) for r in mine if r.get(score, "") != ""]
                if values:
                    row[score] = round(float(np.mean(values)), 4)
            for score in ("psnr", "ssim", "psnr_affine", "psnr_lowpass"):
                gains = [float(r[score]) - float(none[r["picture"]][score]) for r in mine if r.get(score, "") != ""]
                if gains:
                    row[score + "_gain"] = round(float(np.mean(gains)), 4)
                    row[score + "_gain_se"] = round(float(np.std(gains, ddof=1) / np.sqrt(len(gains))), 4) if len(gains) > 1 else ""
                    row[score + "_scenes_better"] = int(sum(g > 0 for g in gains))
            summary.append(row)
    return summary


def main(workers=None, resume=True):
    jobs = real_jobs() + made_up_jobs()
    rows = run_stage("designed_operations", fingerprint(METHODS, SIDE, SCENES, [j["key"] for j in jobs]), jobs, work, workers=workers, memory_per_worker_gb=1.5, resume=resume)
    write_csv([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows], TABLES / "designed_operations.csv")
    summary = summarise(rows)
    write_csv(summary, TABLES / "designed_operations_summary.csv")
    for world in dict.fromkeys(r["world"] for r in summary):
        print(f"\n{world}")
        print(f"  {'method':24}{'PSNR':>8}{'gain':>8}{'SSIM':>8}{'gain':>8}{'smeared':>9}{'crisp':>8}" + ("   affine  lowpass  detail(smeared/crisp)" if world.startswith("real") else ""))
        for r in [r for r in summary if r["world"] == world]:
            line = f"  {r['method']:24}{r['psnr']:8.2f}{r.get('psnr_gain', 0):+8.2f}{r['ssim']:8.3f}{r.get('ssim_gain', 0):+8.3f}{r.get('psnr_smeared', float('nan')):9.2f}{r.get('psnr_crisp', float('nan')):8.2f}"
            if world.startswith("real"):
                line += f"  {r.get('psnr_affine_gain', 0):+6.2f}  {r.get('psnr_lowpass_gain', 0):+6.2f}   {r.get('detail_smeared', float('nan')):.2f} / {r.get('detail_crisp', float('nan')):.2f}"
            print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--fresh", action="store_true")
    arguments = parser.parse_args()
    main(arguments.workers, resume=not arguments.fresh)
