"""STAGE 4o - how many steps does each medium's pipeline need? The score after every step, on every picture of every kind.

A pipeline is an ordered list of methods (a "step" is one method, e.g. guided DCP counts as ONE step although it has several internal stages).
For each medium we run the pipeline shown in the report one step at a time and record the PSNR and SSIM after each step, on all the pictures:
  real haze (185 pairs), made-up haze, made-up water, real tank water (120 pairs), real raindrops (58 pairs), made-up plastic,
  our real plastic photographs (whole lens and half lens, 8 pairs each).
Then we try every step of the medium's pool as an extra step after the pipeline, to see whether a longer pipeline (a 4th step, or a 2nd where the
pipeline has one) would help. Picking the best of seven extra steps is optimistic, so if even that does not help, a longer pipeline is not needed.

Output:  results/tables/pipeline_steps.csv (one row per picture and chain)  pipeline_steps_summary.csv (mean per chain, and the gain of each step)
The made-up haze must use the calibrated presets (as in the report): DIP_PRESETS=calibrated (water and plastic are the same in both sets).
Run from the project root:  DIP_PRESETS=calibrated .venv/bin/python code/experiments/analyse_pipeline_steps.py
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.imageio import load_image  # noqa: E402
from common.parallel import fingerprint, run_stage  # noqa: E402
from experiments.run_experiments import list_pairs  # noqa: E402
from metrics.full_reference import full_reference_scores  # noqa: E402
from restore.methods import build_method  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
CURATED = PROJECT / "data" / "curated"
TABLES = PROJECT / "results" / "tables"
with open(PROJECT / "configs" / "pipelines.json") as handle:
    POOLS = {medium: [s if isinstance(s, str) else s["name"] for s in spec["pool"]] for medium, spec in json.load(handle).items() if isinstance(spec, dict) and "pool" in spec}

# the pipelines shown in the report (the chains are the best found on the search sets; the first one of each set is the report's pipeline)
CHAINS = {
    "haze_real":       [("dcp_guided",), ("dcp_guided", "clahe"), ("dcp_guided", "gray_world"), ("dcp_guided", "gray_world", "clahe")],
    "haze_made_up":    [("hist_eq",), ("hist_eq", "clahe"), ("hist_eq", "clahe", "dcp_guided"), ("dcp_guided",), ("dcp_guided", "clahe")],
    "water_made_up":   [("red_comp",), ("red_comp", "von_kries"), ("red_comp", "von_kries", "unsharp")],
    "water_tank_real": [("red_comp",), ("red_comp", "von_kries"), ("red_comp", "von_kries", "unsharp")],
    "glass_real":      [("flat_field",), ("flat_field", "unsharp"), ("flat_field", "unsharp", "stretch")],
    "plastic_made_up": [("richardson_lucy",), ("richardson_lucy", "unsharp"), ("richardson_lucy", "unsharp", "dcp_guided"), ("stretch",)],
    "plastic_whole":   [("unsharp",)],
    "plastic_half":    [("unsharp",)],
}
# chains DESIGNED from the damage models (restore/derived.py): glow, blur width and coverage are measured constants, not searched
DESIGNED = {
    "haze_real":       [("dcp_prior_glow",), ("dcp_prior_glow", "stretch_rgb"), ("dcp_prior_glow", "clahe"), ("dcp_prior_glow", "stretch_rgb", "clahe"), ("dcp_prior_glow", "gray_world", "clahe")],
    "haze_made_up":    [("dcp_prior_glow",), ("dcp_prior_glow", "stretch_rgb"), ("dcp_prior_glow", "clahe"), ("dcp_prior_glow", "stretch_rgb", "clahe"), ("dcp_prior_glow", "gray_world", "clahe")],
    "water_made_up":   [("stretch_rgb",), ("stretch_rgb", "von_kries"), ("red_comp", "stretch_rgb")],
    "water_tank_real": [("dcp_milky_glow",), ("dcp_milky_glow", "stretch_rgb"), ("stretch_rgb",)],
    "plastic_made_up": [("wiener_fitted",), ("wiener_fitted", "stretch_rgb"), ("deblur_smeared",), ("deblur_smeared", "stretch_rgb")],
    "plastic_whole":   [("wiener_fitted",), ("deblur_smeared",), ("deblur_smeared", "unsharp")],
    "plastic_half":    [("wiener_fitted",), ("deblur_smeared",), ("deblur_smeared", "unsharp")],
}
# published pipelines close to ours, for the comparison (orders from the papers; restore/literature.py)
LITERATURE = {
    "haze_real":       [("gray_world", "clahe", "dcp_guided"), ("gray_world", "dcp_guided", "clahe"), ("dcp_guided", "clahe", "gray_world")],
    "haze_made_up":    [("gray_world", "clahe", "dcp_guided"), ("gray_world", "dcp_guided", "clahe"), ("dcp_guided", "gray_world", "clahe")],
    "water_made_up":   [("red_comp", "gray_world"), ("ancuti2018",)],
    "water_tank_real": [("red_comp", "gray_world"), ("ancuti2018",)],
}
# better inverses (restore/derived.py, second round)
BETTER = {
    "haze_real":       [("dcp_tikhonov",), ("dcp_tikhonov", "gray_world"), ("dcp_tikhonov", "gray_world", "clahe"), ("dcp_tikhonov", "clahe")],
    "haze_made_up":    [("dcp_tikhonov",), ("dcp_tikhonov", "gray_world"), ("dcp_tikhonov", "gray_world", "clahe"), ("dcp_tikhonov", "clahe")],
    "plastic_made_up": [("wiener_regularised",), ("wiener_regularised", "stretch_rgb")],
}
for _name, _chains in BETTER.items():
    DESIGNED[_name] = DESIGNED[_name] + _chains
for _name, _chains in LITERATURE.items():
    DESIGNED[_name] = DESIGNED[_name] + _chains
for _name, _chains in DESIGNED.items():
    CHAINS[_name] = CHAINS[_name] + _chains
# which pool gives the extra steps, and the longest chain that gets extensions
POOL_OF = {"haze_real": "haze", "haze_made_up": "haze", "water_made_up": "water", "water_tank_real": "water", "glass_real": "glass", "plastic_made_up": "plastic",
           "plastic_whole": "plastic", "plastic_half": "plastic"}
EXTEND = {"haze_real": ("dcp_guided", "gray_world", "clahe"), "haze_made_up": ("hist_eq", "clahe", "dcp_guided"), "water_made_up": ("red_comp", "von_kries", "unsharp"),
          "water_tank_real": ("red_comp", "von_kries", "unsharp"), "glass_real": ("flat_field", "unsharp", "stretch"),
          "plastic_made_up": ("richardson_lucy", "unsharp", "dcp_guided"), "plastic_whole": ("unsharp",), "plastic_half": ("unsharp",)}
_methods = {}


def method(name):
    if name not in _methods:
        _methods[name] = build_method({"name": name})
    return _methods[name]


def pictures():
    """The picture sets: a list of dicts with the set name, the degraded and the reference file, an id and the size to load at."""
    sets = {"haze_real": list_pairs("haze", "real", 100), "haze_made_up": list_pairs("haze", "matched", 12), "water_made_up": list_pairs("water", "matched", 12),
            "water_tank_real": list_pairs("water", "tub", 40), "glass_real": list_pairs("glass", "real", 100), "plastic_made_up": list_pairs("plastic", "matched", 12)}
    jobs = [{"set": name, "id": p["id"], "level": p["level"], "degraded": p["degraded"], "reference": p["reference"], "side": 512} for name, pairs in sets.items() for p in pairs]
    with open(CURATED / "manifest_plastic.csv") as handle:
        for row in csv.DictReader(handle):
            jobs.append({"set": "plastic_whole" if row["level"] == "full" else "plastic_half", "id": row["id"], "level": row["level"], "degraded": str(CURATED / row["degraded_path"]),
                         "reference": str(CURATED / row["reference_path"]), "side": 384})
    for job in jobs:
        job["key"] = f"{job['set']}|{job['level']}|{job['id']}"  # the same scene appears at three severities, so the level is part of the key
    return jobs


def work(job):
    """One picture (in a worker): every chain of its set, plus the extension of the full pipeline by each step of the pool. One row per chain."""
    degraded, reference = load_image(job["degraded"], job["side"]), load_image(job["reference"], job["side"])
    chains = list(CHAINS[job["set"]])
    base = EXTEND[job["set"]]
    chains += [base + (step,) for step in POOLS[POOL_OF[job["set"]]]]
    cache = {(): degraded}

    def result_after(chain):  # each prefix is computed once and reused
        if chain not in cache:
            cache[chain] = np.clip(np.nan_to_num(method(chain[-1])(result_after(chain[:-1])), nan=0.0, posinf=1.0, neginf=0.0), 0, 1)  # a method may leave a NaN: clean it
        return cache[chain]
    rows = []
    for chain in dict.fromkeys([()] + chains):
        scores = full_reference_scores(result_after(chain), reference)
        rows.append({"set": job["set"], "picture": f"{job['level']}|{job['id']}", "chain": " > ".join(chain) if chain else "none", "steps": len(chain), "psnr": scores["psnr"], "ssim": scores["ssim"]})
    return rows


def summarise(rows):
    """Per set and chain: mean PSNR and SSIM, the gain over doing nothing, and the gain of the last step over the chain without it."""
    summary = []
    for name in CHAINS:
        own = [r for r in rows if r["set"] == name]
        by_chain = {}
        for r in own:
            by_chain.setdefault(r["chain"], []).append(r)
        mean = {c: float(np.mean([r["psnr"] for r in v])) for c, v in by_chain.items()}
        for chain, values in by_chain.items():
            steps = values[0]["steps"]
            parent = " > ".join(chain.split(" > ")[:-1]) if steps > 1 else ("none" if steps == 1 else "")
            pictures = {r["picture"]: r["psnr"] for r in values}
            parent_by_picture = {r["picture"]: r["psnr"] for r in by_chain.get(parent, [])}
            step_gain = [pictures[p] - parent_by_picture[p] for p in pictures if p in parent_by_picture]
            summary.append({"set": name, "chain": chain, "steps": steps, "pictures": len(values), "psnr": round(mean[chain], 3), "ssim": round(float(np.mean([r["ssim"] for r in values])), 4),
                            "gain_over_none": round(mean[chain] - mean["none"], 3), "last_step_gain": round(float(np.mean(step_gain)), 3) if step_gain else "",
                            "last_step_gain_se": round(float(np.std(step_gain, ddof=1) / np.sqrt(len(step_gain))), 3) if len(step_gain) > 1 else ""})
    return summary


def write_csv(rows, path):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(workers=None, resume=True):
    jobs = pictures()
    rows = [row for job_rows in [run_stage("pipeline_steps", fingerprint(CHAINS, POOLS, [j["key"] for j in jobs], os.environ.get("DIP_PRESETS", "original")), jobs, work, workers=workers, memory_per_worker_gb=1.0, resume=resume)] for row in job_rows]
    write_csv(rows, TABLES / "pipeline_steps.csv")
    summary = summarise(rows)
    write_csv(summary, TABLES / "pipeline_steps_summary.csv")
    for name in CHAINS:
        print(f"\n{name}: {sum(1 for r in rows if r['set'] == name and r['chain'] == 'none')} pictures")
        shown = [r for r in summary if r["set"] == name and (r["chain"] in {" > ".join(c) for c in CHAINS[name]} or r["steps"] == 0)]
        for r in sorted(shown, key=lambda r: (r["steps"], r["chain"])):
            print(f"   {r['steps']} step(s)  {r['chain']:50} PSNR {r['psnr']:6.2f}  gain {r['gain_over_none']:+6.2f}  last step {r['last_step_gain']!s:>7} (se {r['last_step_gain_se']!s})")
        extensions = [r for r in summary if r["set"] == name and r["steps"] == len(EXTEND[name]) + 1]
        if extensions:
            best = max(extensions, key=lambda r: r["psnr"])
            parent = next(r for r in summary if r["set"] == name and r["chain"] == " > ".join(EXTEND[name]))
            print(f"   best extra step on top of the {len(EXTEND[name])}-step pipeline: {best['chain'].split(' > ')[-1]} -> {best['psnr']:.2f} ({best['psnr'] - parent['psnr']:+.2f} dB; "
                  f"{sum(1 for r in extensions if r['psnr'] > parent['psnr'])} of {len(extensions)} extra steps help)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--fresh", action="store_true")
    arguments = parser.parse_args()
    main(arguments.workers, resume=not arguments.fresh)
