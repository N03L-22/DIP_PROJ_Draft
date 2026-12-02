"""STAGE 7b - turn the result tables (CSV) into LaTeX tables for the report, so no number is copied by hand.

Every table the report shows is written to report/journey/tables/<name>.tex and pulled in with \\input. Re-run this after any
experiment is re-run, then recompile the report.
Run from the project root:  .venv/bin/python code/experiments/make_report_tables.py
"""
import csv
import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
TABLES = PROJECT / "results" / "tables"
OUT = PROJECT / "report" / "final" / "tables"
MEDIA = ("haze", "water", "glass", "plastic")


BEFORE = PROJECT / "results_original_presets" / "tables"  # the same tables from the run with the original presets


def read(name, folder=None):
    with open((folder or TABLES) / name) as handle:
        return list(csv.DictReader(handle))


def tex(text):
    return str(text).replace("_", r"\_").replace(">", r"$>$").replace("&", r"\&").replace("%", r"\%")


def write_table(name, header, rows, spec):
    """header: list of column titles; rows: list of lists of strings; spec: tabular column spec."""
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines))


def mean_by(rows, key, fields):
    """{key value: [mean of each field]} over the rows."""
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append([float(r[f]) for f in fields])
    return {k: np.mean(v, axis=0) for k, v in groups.items()}


def method_table(name, rows, top=6):
    """Top methods by mean PSNR next to 'none', with SSIM and CIEDE2000."""
    means = mean_by(rows, "method", ["psnr", "ssim", "ciede2000"])
    order = sorted(means, key=lambda m: -means[m][0])
    shown = order[:top] + (["none"] if "none" not in order[:top] else [])
    body = [[tex(m), f"{means[m][0]:.2f}", f"{means[m][0] - means['none'][0]:+.2f}", f"{means[m][1]:.3f}", f"{means[m][2]:.1f}"] for m in shown]
    write_table(name, ["method", "PSNR dB", "vs none", "SSIM", r"CIEDE2000 $\downarrow$"], body, "lrrrr")


def plastic_tables():
    """Tables for our own plastic photographs (run_plastic_real.py, validate_plastic_model.py, check_plastic_coverage.py)."""
    summary = read("plastic_real_summary.csv")
    value = lambda cond, method, variant, field: float(next(r for r in summary if r["condition"] == cond and r["method"] == method and r["variant"] == variant)[field])  # noqa: E731
    gain = lambda cond, method, variant, field="psnr": value(cond, method, variant, field) - value(cond, "none", "global", field)  # noqa: E731
    methods = sorted((m for m in dict.fromkeys(r["method"] for r in summary) if m != "none"), key=lambda m: -gain("half", m, "global"))
    variants = ("global", "tiles4", "tiles8")

    # per method: PSNR change against doing nothing, applied globally, on 4x4 tiles and on 8x8 tiles, for both coverages
    body = [[r"\textit{doing nothing: PSNR (dB)}"] + [f"{value(c, 'none', 'global', 'psnr'):.2f}" if v == "global" else "" for c in ("half", "full") for v in variants]]
    body += [[tex(m)] + [f"{gain(c, m, v):+.2f}" for c in ("half", "full") for v in variants] for m in methods]
    write_table("plastic_real_methods", ["method", "half: global", "4x4 tiles", "8x8 tiles", "full: global", "4x4 tiles", "8x8 tiles"], body, "lrrrrrr")

    # leave-one-scene-out: choose the best setting on 7 scenes, score it on the 8th
    held = read("plastic_real_heldout.csv")
    names = {"psnr": "PSNR (dB)", "psnr_affine": "PSNR after gain and offset (dB)", "psnr_lowpass": "PSNR of blurred pictures (dB)", "ssim": "SSIM"}
    body = []
    for score in names:
        cells = []
        for condition in ("half", "full"):
            for kind in ("any", "global_only", "local_only"):
                r = next(x for x in held if x["score"] == score and x["condition"] == condition and x["choice_among"] == kind)
                digits = 3 if score == "ssim" else 2
                cells.append(f"{float(r['heldout_gain_over_none']):+.{digits}f} ({r['scenes_improved']}/8)")
        body.append([names[score]] + cells)
    write_table("plastic_real_heldout", ["score", "half: any setting", "global only", "local only", "full: any setting", "global only", "local only"], body, "lrrrrrr")

    # signature of real against synthetic plastic, and the nested fits
    validation = read("plastic_model_validation_summary.csv")
    shift_or_ratio = lambda f, r: f"{float(r[f + '_mean']):{'+' if f.endswith('shift') else ''}.2f} $\\pm$ {float(r[f + '_sd']):.2f}"  # noqa: E731  (shifts are signed, ratios are not)
    body = [[f"{r['world']} {r['group']}", r["pictures"]] + [shift_or_ratio(f, r) for f in ("dark_shift", "contrast_ratio", "brightness_shift", "sharpness_ratio")] for r in validation]
    write_table("plastic_signature", ["pictures", "n", "dark shift", "contrast ratio", "brightness shift", "sharpness ratio"], body, "lrrrrr")
    body = [[f"over the {r['group']} lens"] + [f"{float(r[f]):.2f}" for f in ("psnr_none", "psnr_exposure", "psnr_uniform", "psnr_two_region")] + [f"{float(r['blur_uniform']):.4f}", f"{float(r['blur_smeared_part']):.4f}"]
            for r in validation if r["world"] == "real"]
    write_table("plastic_model_fit", ["real photographs", "none", "exposure only", "uniform plastic model", "two-region model", "blur, uniform fit", "blur, smeared part"], body, "lrrrrrr")

    # rank agreement of the methods: synthetic worlds against the real photographs
    agreement = [r for r in read("plastic_coverage_agreement.csv") if r["real_score"] == "psnr"]
    body = []
    for world in dict.fromkeys(r["synthetic_world"] for r in agreement):
        cells = []
        for condition in ("half", "full"):
            r = next(x for x in agreement if x["synthetic_world"] == world and x["real"] == condition)
            cells.append(f"{float(r['spearman']):+.2f} ({float(r['spearman_low']):+.2f} to {float(r['spearman_high']):+.2f})")
        body.append([world.replace("-", " ")] + cells + [tex(next(x for x in agreement if x["synthetic_world"] == world)["best_on_synthetic"])])
    best_real = {c: next(x for x in agreement if x["real"] == c)["best_on_real"] for c in ("half", "full")}
    body.append([r"\textit{best method on the real photographs}", tex(best_real["half"]), tex(best_real["full"]), ""])
    write_table("plastic_coverage_agreement", ["synthetic plastic", "rank agreement with real half (95\\% interval)", "with real full (95\\% interval)", "best method there"], body, "lrrl")


def main():
    plastic_tables()
    for medium in MEDIA:
        method_table(f"matched_{medium}", read(f"{medium}_matched.csv"))
    for medium in ("haze", "glass"):
        method_table(f"real_{medium}", read(f"{medium}_real.csv"))
    method_table("real_water_tub", read("water_tub.csv"), top=4)
    method_table("real_water_tub_hazemethods", read("water_tub_hazemethods.csv"), top=4)
    # real tank water against synthetic water: do the 17 water methods rank alike? (per turbidity band and overall)
    from scipy.stats import spearmanr
    body = []
    for band in ("all", "mild", "medium", "heavy"):
        real_rows = [r for r in read("water_tub.csv") if band == "all" or r["level"] == band]
        syn_rows = [r for r in read("water_matched.csv") if band == "all" or r["level"] == band]
        real_means, syn_means = mean_by(real_rows, "method", ["psnr"]), mean_by(syn_rows, "method", ["psnr"])
        names = list(real_means)
        body.append([band, str(len({r["id"] for r in real_rows})), f"{real_means['none'][0]:.2f}", f"{max(real_means, key=lambda m: real_means[m][0]).replace('_', chr(92) + '_')}",
                     f"{spearmanr([real_means[n][0] for n in names], [syn_means[n][0] for n in names])[0]:+.2f}"])
    write_table("water_tub_agreement", ["turbidity band", "pairs", "none (PSNR)", "best method on real", "rank agreement with synthetic"], body, "lrrlr")

    # held-out verification of the searched pipelines: best sequence, DCP, nothing
    body = []
    for medium in MEDIA:
        rows = read(f"pipelines_{medium}_verify.csv")
        means = mean_by(rows, "pipeline", ["psnr", "ssim"])
        best = max(means, key=lambda p: means[p][0])
        single = {p: v for p, v in means.items() if " > " not in p}
        dcp = single.get("dcp_guided")
        base = single.get("none")
        body.append([medium, tex(best), f"{means[best][0]:.2f}", f"{means[best][1]:.3f}",
                     "--" if dcp is None else f"{dcp[0]:.2f}", "--" if base is None else f"{base[0]:.2f}"])
    write_table("pipelines_verify", ["medium", "best sequence (held-out)", "PSNR", "SSIM", "DCP alone", "no restoration"], body, "llrrrr")

    # before (original presets) against after (calibrated presets): best method, DCP and doing nothing on the matched pairs, and the searched chain
    body = []
    for medium in ("haze", "glass"):
        for tag, folder in (("original", BEFORE), ("calibrated", TABLES)):
            means = mean_by(read(f"{medium}_matched.csv", folder), "method", ["psnr"])
            best = max(means, key=lambda m: means[m][0])
            chain = mean_by(read(f"pipelines_{medium}_verify.csv", folder), "pipeline", ["psnr"])
            best_chain = max(chain, key=lambda p: chain[p][0])
            # rank agreement of this run's synthetic results with the SAME real results (all real pairs), so the two rows are comparable
            real_means = mean_by(read(f"{medium}_real.csv"), "method", ["psnr"])
            common = [m for m in means if m in real_means]
            from scipy.stats import spearmanr as _rho
            agreement = {"spearman": _rho([means[m][0] for m in common], [real_means[m][0] for m in common])[0]}
            dcp = means.get("dcp_guided", [float("nan")])[0] if medium == "haze" else float("nan")
            body.append([medium, tag, tex(best), f"{means[best][0]:.2f}", "--" if dcp != dcp else f"{dcp:.2f}", f"{means['none'][0]:.2f}",
                         tex(best_chain), f"{chain[best_chain][0]:.2f}", f"{float(agreement['spearman']):+.2f}"])
    write_table("before_after_presets", ["medium", "presets", "best single", "PSNR", "guided DCP", "none", "best chain (held-out)", "PSNR", "rank agreement"], body, "llllrrlrr")

    # signature of the degradation: real pictures against original and calibrated synthetic pictures, per severity (dark shift, contrast ratio, brightness shift, sharpness ratio)
    fields = ("dark_shift", "contrast_ratio", "brightness_shift", "sharpness_ratio")
    original = {}
    for r in read("model_signature.csv", BEFORE):
        if r["world"] == "synthetic":
            original.setdefault((r["medium"], r["group"]), []).append([float(r[f]) for f in fields])
    body = []
    for r in read("tuning_best.csv"):
        if r["medium"] == "glass" or (r["medium"] == "haze" and r["structure"] == "scene"):
            old = np.mean(original[(r["medium"], r["level"])], axis=0)
            for tag, values in (("real", [r["real_" + f] for f in fields]), ("synthetic, original", old), ("synthetic, calibrated", [r["synthetic_" + f] for f in fields])):
                body.append([r["medium"], r["level"], tag] + [f"{float(v):.2f}" for v in values])
    write_table("signature_compare", ["medium", "level", "pictures", "dark shift", "contrast ratio", "brightness shift", "sharpness ratio"], body, "lllrrrr")

    rows = [r for r in read("outdoor_haze_summary.csv") if (r["level"] == "all") != (r["world"] == "reside")]
    names = {"nyu_original": "indoor rooms, original haze (synthetic)", "nyu": "indoor rooms, calibrated haze (synthetic)", "nyu_refined": "indoor rooms, refined haze: per-colour t and glow, blur (synthetic)", "nyu_flat": "indoor rooms, uniform fog, no depth (synthetic)", "reside": "outdoor, RESIDE-made haze (synthetic)", "diode": "outdoor, DIODE depth, our haze (synthetic)"}
    write_table("outdoor_haze", ["pictures", "n", "Spearman vs real haze", "best method", "PSNR", "guided DCP", "none"],
                [[names[r["world"]], r["pictures"], f"{float(r['spearman']):+.2f}", tex(r["best_method"]), r["best_psnr"], r["dcp_guided"], r["none"]] for r in rows], "lrrlrrr")

    rows = read("agreement_stability.csv")
    write_table("agreement_stability", ["comparison", "scenes / pairs", "first estimate (90\\% interval)", "with 90 synthetic scenes (90\\% interval)"],
                [[r["comparison"], (f"{r['synthetic_scenes_before']} / {r['real_pairs']}"), f"{float(r['point_before']):+.2f} ({r['ci_before']})",
                  (f"{float(r['point_now']):+.2f} ({r['ci_now']})" if r["point_now"] else "--")] for r in rows], "lrll")

    # which pictures are used: available against scored (counts read from the manifests and from the result tables)
    curated = PROJECT / "data" / "curated"
    count = lambda name, **where: sum(all(r[k] == v for k, v in where.items()) for r in csv.DictReader(open(curated / name)))  # noqa: E731
    scored = lambda table: len({r["id"] for r in read(table)})  # noqa: E731
    body = [["NYU indoor scenes", "clear scenes with depth (we degrade them)", "--", str(count("manifest_depth.csv")), f"{scored('haze_matched.csv')} scenes x 3 severities", "up to 90 scenes"],
            ["O-HAZE", "real haze pairs", "clear photo", str(count("manifest_haze.csv", source="O-HAZE")), "in the 185", "all"],
            ["I-HAZE", "real haze pairs", "clear photo", str(count("manifest_haze.csv", source="I-HAZE")), "in the 185", "all"],
            ["Dense-Haze", "real haze pairs", "clear photo", str(count("manifest_haze.csv", source="Dense-Haze")), "in the 185", "all"],
            ["NH-Haze", "real haze pairs", "clear photo", str(count("manifest_haze.csv", source="NH-Haze")), "in the 185", "all"],
            ["all real haze", "", "clear photo", str(sum(count("manifest_haze.csv", source=x) for x in ("O-HAZE", "I-HAZE", "Dense-Haze", "NH-Haze"))), str(scored("haze_real.csv")), "23 to 46 per chain test"],
            ["RainDrop test\\_a", "real raindrops", "clean pane", str(count("manifest_glass.csv")), str(scored("glass_real.csv")), "58 (same-scene twins)"],
            ["UIEB", "real ocean photos", "none", f"{count('manifest_water.csv')} (of 890)", f"{scored('water_real.csv')} (no-reference scores)", "150 (figures)"],
            ["TUB tank", "real turbid water pairs", "least-turbid view", str(count("manifest_water_tub.csv")), str(scored("water_tub.csv")), "228 (chain tests)"],
            ["RESIDE-SOTS outdoor", "haze made by RESIDE", "clear photo", "492", "--", "100 (outdoor-haze test)"],
            ["Own plastic photos", "real plastic over half or all of the lens", "no-plastic shot, aligned", f"{count('manifest_plastic.csv')} pairs (8 scenes x 2)", f"{count('manifest_plastic.csv')} pairs", "model fit, rank agreement"]]
    write_table("data_matrix", ["source", "kind", "reference", "available", "scored in the main comparison", "other analyses"], body, "llcrrl")

    rows = read("model_refinement_summary.csv")
    write_table("model_refinement", ["pictures", "n", "one t and A", "per colour", "+ blur", "+ local maps", "blur width", "t (R/G/B)", "glow A (R/G/B)"],
                [[r["set"].split(" (")[0], r["pairs"], r["M1"], r["M2"], r["M3"], r["M4"], r["mean_blur_sigma"], r["t_rgb"], r["A_rgb"]] for r in rows], "lrrrrrrll")
    rows = read("gap_haze.csv")
    keys = ["none", "L1_dcp", "L2_true_A", "L3_true_t_est_A", "L4_true_t_true_A_floor", "L5_true_inverse"]
    write_table("gap_haze", ["severity", "none", "DCP", "DCP, true glow", "true t, estimated glow", "true t and glow, t floor 0.1", "true inverse"],
                [[lv] + [f"{np.mean([float(r[k]) for r in rows if lv == 'all' or r['level'] == lv]):.1f}" for k in keys] for lv in ("mild", "medium", "heavy", "all")], "lrrrrrr")
    rows = read("tune_chain_summary.csv") if (TABLES / "tune_chain_summary.csv").exists() else []
    if rows:
        write_table("tune_chain", ["pictures", "set", "default settings", "tuned settings", "gain (dB)"],
                    [[{"haze": "real haze", "water": "real tank water"}[r["medium"]], s_, r[f"default_{s_}"], r[f"tuned_{s_}"], f"{float(r['gain_' + s_]):+.2f} $\\pm$ {r['se_' + s_]}"] for r in rows for s_ in ("A", "B", "C")], "llrrr")

    # why the gaps: classes of the synthetic pictures, and what is left on the real ones
    rows = read("beyond_repair_synthetic.csv")
    classes = ["beyond repair", "nearly as good as the theory", "in between", "estimation-limited (large gap)"]
    body = []
    for medium in ("haze", "water"):
        for level in ("mild", "medium", "heavy"):
            own = [r for r in rows if r["medium"] == medium and r["level"] == level]
            body.append([medium, level, f"{100 * np.mean([float(r['share_unrecoverable']) for r in own]):.0f}\\%"] + [str(sum(r["class"] == c for r in own)) for c in classes])
    write_table("beyond_repair_synthetic", ["medium", "severity", "pixels unrecoverable", "beyond repair", "near the theory", "in between", "estimation-limited (gap 10 dB or more)"], body, "llrrrrr")
    rows = read("beyond_repair_real_summary.csv")
    write_table("beyond_repair_real", ["pictures", "detail left (sharpness ratio)", "n", "mean best gain (dB)", "share with no gain above 0.5 dB"],
                [[r["world"], r["sharpness_ratio"], r["pictures"], r["mean_best_gain_dB"], f"{100 * float(r['share_with_no_gain_over_0.5dB']):.0f}\\%"] for r in rows], "llrrr")

    # chains derived from the inverse equations: were they in the pools of the earlier searches?
    pools = json.loads((PROJECT / "configs" / "pipelines.json").read_text())
    subtraction_pool = {"blind_veil_local", "lowfreq_subtract", "dcp_guided", "clahe", "hist_eq", "unsharp", "gamma_auto", "tarel", "gray_world"}

    def tested_before(medium, chain):
        steps = chain.split(" > ")
        pool = set(pools[medium]["pool"])
        if all(x in pool for x in steps) and len(steps) <= 3:
            return "yes"
        if medium == "haze" and all(x in subtraction_pool for x in steps):
            return "yes (subtraction search)"
        return "no"

    rows = read("theory_chains_summary.csv")
    body = []
    for world, medium in (("synthetic", "haze"), ("synthetic", "water"), ("synthetic", "plastic"), ("synthetic", "glass"), ("real", "haze"), ("real", "water")):
        part = [r for r in rows if r["world"] == world and r["medium"] == medium]
        for r in part:
            if r["kind"] in ("theory", "earlier") or r["chain"] == "none":
                theory = r["kind"] == "theory"
                gain = "" if r["gain_vs_best_earlier"] in ("", None) else f"{float(r['gain_vs_best_earlier']):+.2f} $\\pm$ {r['se']}"
                body.append([f"{world} {medium}", tex(r["chain"]), "derived from the inverse" if theory else ("earlier search" if r["kind"] == "earlier" else "--"),
                             tested_before(medium, r["chain"]) if theory else "--", f"{float(r['psnr']):.2f}", gain])
        ceilings = {r["chain"]: r["psnr"] for r in part if r["kind"] == "ceiling"}
        if ceilings:
            body.append([f"{world} {medium}", "ceilings: oracle LUT / true inverse", "", "", f"{float(ceilings.get('oracle_lut', 'nan')):.1f} / " + (f"{float(ceilings['true_inverse']):.1f}" if 'true_inverse' in ceilings else "--"), ""])
    write_table("theory_chains", ["pictures", "chain", "origin", "tried before?", "PSNR", "vs best earlier chain"], body, "llllrr")
    # the same rows as a long table that may break across pages (the report includes this one)
    header = " & ".join(["pictures", "chain", "origin", "tried before?", "PSNR", "vs best earlier chain"]) + r" \\"
    lines = [r"\begin{longtable}{llllrr}", r"\toprule", header, r"\midrule", r"\endhead"] + [" & ".join(r) + r" \\" for r in body] + [r"\bottomrule", r"\end{longtable}", ""]
    (OUT / "theory_chains_long.tex").write_text("\n".join(lines))

    # chain-length analysis: ceilings (Stage 4g) and the curve of the best chain per length (Stage 4h)
    rows = read("chain_limits_summary.csv")
    f = lambda r, k, d=2: "--" if r[k] in ("nan", "") else f"{float(r[k]):.{d}f}"  # noqa: E731
    write_table("chain_limits", ["medium", "none", "1 step", "2 steps", "3 steps", "oracle LUT", "oracle affine", "true inverse", "predicted inverse"],
                [[r["medium"]] + [f(r, k) for k in ("none", "chain1", "chain2", "chain3", "oracle_lut", "oracle_affine", "true_inverse", "predicted_inverse")] for r in rows], "lrrrrrrrr")
    rows = read("longer_summary.csv")
    write_table("longer_chains", ["medium", "set", "0", "1", "2", "3", "4", "5", "length chosen on B"],
                [[r["medium"], s] + [f"{float(r[s + str(n)]):.2f}" for n in range(6)] + [r["chosen_length"] if s == "B" else ""] for r in rows for s in ("B", "C")], "llrrrrrrr")

    rows = read("longer_real_summary.csv")
    write_table("longer_chains_real", ["pictures", "set", "0", "1", "2", "3", "4", "5", "length chosen on B"],
                [[{"haze": "real haze", "water": "real tank water"}[r["medium"]], s] + [f"{float(r[s + str(n)]):.2f}" for n in range(6)] + [r["chosen_length"] if s == "B" else ""] for r in rows for s in ("B", "C")], "llrrrrrrr")

    # synthetic MILKY water (calibrated to the tank photos) and the INK what-if
    for cloud in ("milk", "ink"):
        means = mean_by([r for r in read("milky_test.csv") if r["cloud"] == cloud], "method", ["psnr"])
        order = sorted(means, key=lambda m: -means[m][0])[:4] + ["none"]
        write_table(f"milky_{cloud}", ["method", "PSNR dB", "vs none"], [[tex(m), f"{means[m][0]:.2f}", f"{means[m][0] - means['none'][0]:+.2f}"] for m in dict.fromkeys(order)], "lrr")
    rows = read("milky_best.csv")
    body = []
    for r in rows:
        body.append([r["level"], "real tank", "--", "--"] + [f"{float(r['real_' + f]):.2f}" for f in ("contrast_ratio", "brightness_shift", "sharpness_ratio")])
        body.append([r["level"], "synthetic milky", r["beta"], r["blur"]] + [f"{float(r['synthetic_' + f]):.2f}" for f in ("contrast_ratio", "brightness_shift", "sharpness_ratio")])
    write_table("milky_signature", ["band", "pictures", "beta", "blur", "contrast ratio", "brightness shift", "sharpness ratio"], body, "llrrrrr")
    rows = read("milky_agreement.csv")
    body = [[r["methods"], r["band"], r.get("spearman_original_vs_real") or "--", r["spearman_milky_vs_real"], tex(r["best_real"]), tex(r["best_milky"])] for r in rows]
    write_table("milky_agreement", ["method list", "band", "original water", "milky water", "best on real", "best on milky"], body, "llrrll")

    rows = read("ranking_agreement.csv")
    body = [[r["medium"], r["level"], r["score"], r["methods"], f"{float(r['spearman']):+.2f}", f"{float(r['kendall']):+.2f}", tex(r["best_on_synthetic"]), tex(r["best_on_real"])]
            for r in rows if r["score"] == "psnr" and r["level"] == "all"]
    write_table("ranking_agreement", ["medium", "level", "score", "methods", "Spearman", "Kendall", "best on synthetic", "best on real"], body, "llllrrll")

    rows = read("model_validation_summary.csv")
    body = [[r["source"], r["pairs"], f"{float(r['median_tau']):.1f}", f"{float(r['median_airlight']):.2f}", f"{float(r['psnr_no_model']):.1f}",
             f"{float(r['psnr_affine']):.1f}", f"{float(r['heldout_no_model']):.1f}", f"{float(r['heldout_calibrated']):.1f}"] for r in rows]
    write_table("model_validation", ["dataset", "pairs", r"median $\tau$", "median $A$", "none", "affine fit", "held-out none", "held-out ramp"], body, "lrrrrrrr")

    rows = read("scene_matched_summary.csv")
    body = [[r["medium"], r["pictures"], f"{float(r['spearman']):+.2f}", f"{float(r['kendall']):+.2f}", f"{float(r['gain_correlation_per_picture']):+.2f}",
             tex(r["best_on_real"]), tex(r["best_on_synthetic_twin"]), r["mean_abs_psnr_difference_dB"]] for r in rows]
    write_table("scene_matched", ["medium", "pictures", "Spearman", "Kendall", "gain corr.", "best on real", "best on twin", r"$|\Delta$PSNR$|$ dB"], body, "lrrrrllr")

    rows = read("frequency_subtraction_summary.csv")
    body = [[r["world"], tex(r["method"]), r["pictures"], r["psnr"], r["ssim"]] for r in rows]
    write_table("frequency_subtraction", ["data", "method", "pictures", "PSNR dB", "SSIM"], body, "llrrr")

    rows = read("theory_checks.csv")
    write_table("theory_checks", [tex(k) for k in rows[0]], [[tex(v) for v in r.values()] for r in rows], "l" * len(rows[0]))

    rows = read("stacked_summary.csv")
    write_table("stacked_summary", [tex(k) for k in rows[0]], [[tex(v[:8] if v.replace('.', '', 1).replace('-', '', 1).isdigit() else v) for v in r.values()] for r in rows], "l" * len(rows[0]))
    print("wrote LaTeX tables to", OUT)


if __name__ == "__main__":
    main()
