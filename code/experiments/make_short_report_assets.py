"""STAGE 7c - the tables and figures of the SHORT report (report/short/), made from the result CSVs so that no number is typed by hand.

The short report is a compressed, plain-language version of report/final/. This script makes what it needs:
  report/short/tables/overview.tex       best method, DCP and doing nothing for every medium, made-up against real (from the result tables)
  report/short/tables/top_methods.tex    the five best methods and doing nothing, for every medium, made-up next to real (nine small tables)
  report/short/tables/                   plus copies of three tables made for the full report (chain length, plastic held-out check, plastic signature)
  report/short/figures/agreement.png     how well made-up pictures rank the methods like real ones (rank correlation, with intervals)
  report/short/figures/plastic_photos_small.jpg   two of our plastic scenes: no plastic | half the lens | the whole lens
  report/short/figures/media_strip.jpg   one clear room and the same room through haze, water, raindrops and plastic (a crop of the data gallery)
  report/short/figures/plastic_full_example.jpg   our whole-lens plastic photos: shot | best global repair | best local repair | reference (a crop)
  report/short/figures/                  plus copies of figures already made for the full report (kept here so the folder is self-contained)
Run from the project root, after the experiments and make_report_figures.py:  .venv/bin/python code/experiments/make_short_report_assets.py
"""
import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
TABLES, FIGURES = PROJECT / "results" / "tables", PROJECT / "results" / "figures"
OUT = PROJECT / "report" / "short"
INK, SOFT, BLUE, RED, GRID = "#0b0b0b", "#52514e", "#2a64ad", "#c4402f", "#e4e3df"  # text, secondary text, positive pole, negative pole, grid


def read(name):
    with open(TABLES / name) as handle:
        return list(csv.DictReader(handle))


def tex(text):
    return str(text).replace("_", r"\_")


def method_means(rows, score="psnr"):
    """{method: mean score over the pictures} from a per-picture result table."""
    groups = {}
    for r in rows:
        groups.setdefault(r["method"], []).append(float(r[score]))
    return {m: float(np.mean(v)) for m, v in groups.items()}


def overview_row(label, means):
    """One table row: label | doing nothing (dB) | best method (gain) | DCP (gain), from {method: mean PSNR}."""
    nothing = means["none"]
    best = max((m for m in means if m != "none"), key=means.get)
    dcp = next(m for m in ("dcp", "wb_dcp") if m in means)  # plain DCP where the medium's method list has it, else the white-balanced DCP (water)
    return [label, f"{nothing:.2f}", f"{tex(best)} ({means[best] - nothing:+.2f})", f"{tex(dcp)} ({means[dcp] - nothing:+.2f})"]


def make_overview():
    """Best method, DCP and doing nothing for every medium on made-up and on real pictures."""
    plastic_real = read("plastic_real_summary.csv")
    plastic = lambda condition: {r["method"]: float(r["psnr"]) for r in plastic_real if r["condition"] == condition and r["variant"] == "global"}  # noqa: E731
    made_up = [overview_row(f"{name} (12 scenes x 3 strengths)", method_means(read(f"{medium}_matched.csv")))
               for name, medium in (("haze", "haze"), ("water", "water"), ("raindrops", "glass"), ("plastic", "plastic"))]
    tank = method_means(read("water_tub.csv"))
    tank["dcp"] = method_means(read("water_tub_hazemethods.csv"))["dcp"]  # the water method list has no plain DCP; the same 120 pairs were also run with the haze methods
    real = [overview_row("haze (185 pairs)", method_means(read("haze_real.csv"))), overview_row("tank water (120 pairs)", tank),
            overview_row("raindrops (58 pairs)", method_means(read("glass_real.csv"))), overview_row("plastic, half the lens (8 scenes)", plastic("half")),
            overview_row("plastic, whole lens (8 scenes)", plastic("full"))]
    lines = [r"\begin{tabular}{lrll}", r"\toprule", r"Pictures & Doing nothing (PSNR dB) & Best method (gain, dB) & DCP (gain, dB) \\", r"\midrule",
             r"\multicolumn{4}{l}{\textbf{\textcolor{orange!85!black}{[SYNTHETIC]}} made by us, exact answer known} \\"]
    lines += [" & ".join(row) + r" \\" for row in made_up]
    lines += [r"\midrule", r"\multicolumn{4}{l}{\textbf{\textcolor{teal!80!black}{[REAL]}} photographed, with a clean reference} \\"]
    lines += [" & ".join(row) + r" \\" for row in real]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "tables" / "overview.tex").write_text("\n".join(lines))


def top_table(title, means, count=5):
    """One small table (inside a minipage): the best methods and doing nothing (in its true rank), with PSNR and the gain over nothing. means = {method: mean PSNR}."""
    nothing = means["none"]
    ranked = sorted(means, key=lambda m: -means[m])  # "none" is ranked like any method, so a table shows plainly where doing nothing is the best
    shown = ranked[:count + 1] if "none" in ranked[:count + 1] else ranked[:count] + ["none"]
    rows = "\n".join(f"{tex(m)} & {means[m]:.2f} & {means[m] - nothing:+.2f} \\\\" for m in shown)
    return ("\\begin{minipage}[t]{0.325\\textwidth}\\centering\\scriptsize\\textbf{" + title + "}\\\\[1pt]\n"
            "\\begin{tabular}{lrr}\\toprule\nmethod & PSNR & vs none \\\\\\midrule\n" + rows + "\n\\bottomrule\n\\end{tabular}\n\\end{minipage}")


def make_top_methods():
    """The nine small tables of the five best methods, in three rows: made-up haze, water, raindrops | plastic made-up and real | real haze, tank, raindrops."""
    plastic_real = read("plastic_real_summary.csv")
    plastic = lambda condition: {r["method"]: float(r["psnr"]) for r in plastic_real if r["condition"] == condition and r["variant"] == "global"}  # noqa: E731
    syn = lambda medium: method_means(read(f"{medium}_matched.csv"))  # noqa: E731
    rows = [
        [(r"\SYN\ haze", syn("haze")), (r"\SYN\ water", syn("water")), (r"\SYN\ raindrops", syn("glass"))],
        [(r"\SYN\ plastic", syn("plastic")), (r"\REAL\ plastic, half lens", plastic("half")), (r"\REAL\ plastic, whole lens", plastic("full"))],
        [(r"\REAL\ haze, 185 pairs", method_means(read("haze_real.csv"))), (r"\REAL\ tank water, 120 pairs", method_means(read("water_tub.csv"))),
         (r"\REAL\ raindrops, 58 pairs", method_means(read("glass_real.csv")))],
    ]
    lines = []
    for row in rows:
        lines.append("\\noindent" + "\\hfill".join(top_table(title, means) for title, means in row) + "\\\\[5pt]")
    (OUT / "tables" / "top_methods.tex").write_text("\n".join(lines) + "\n")


def make_pipeline_numbers():
    """LaTeX macros with the score after every step of each pipeline (analyse_pipeline_steps.py) and of the designed operations
    (evaluate_designed_operations.py), so the pipeline figure of the short report carries no number typed by hand."""
    steps = {(r["set"], r["chain"]): r for r in read("pipeline_steps_summary.csv")}
    designed = {(r["world"], r["method"]): r for r in read("designed_operations_summary.csv")}
    macros = {}

    def psnr(name, world, chain):
        macros[name] = f"{float(steps[(world, chain)]['psnr']):.2f}"
    for name, world, chain in [("HazeN", "haze_real", "none"), ("HazeA", "haze_real", "dcp_guided"), ("HazeB", "haze_real", "dcp_guided > gray_world"),
                               ("HazeC", "haze_real", "dcp_guided > gray_world > clahe"), ("HazeAC", "haze_real", "dcp_guided > clahe"),
                               ("WmN", "water_made_up", "none"), ("WmA", "water_made_up", "red_comp"), ("WmB", "water_made_up", "red_comp > von_kries"),
                               ("WmC", "water_made_up", "red_comp > von_kries > unsharp"),
                               ("WtN", "water_tank_real", "none"), ("WtA", "water_tank_real", "red_comp"), ("WtB", "water_tank_real", "red_comp > von_kries"),
                               ("GN", "glass_real", "none"), ("GA", "glass_real", "flat_field"), ("GB", "glass_real", "flat_field > unsharp"),
                               ("GC", "glass_real", "flat_field > unsharp > stretch"),
                               ("PmN", "plastic_made_up", "none"), ("PmA", "plastic_made_up", "wiener_fitted"), ("PmB", "plastic_made_up", "wiener_fitted > stretch_rgb"),
                               ("PmS", "plastic_made_up", "stretch"), ("PmR", "plastic_made_up", "richardson_lucy > unsharp > dcp_guided"),
                               ("HazeG", "haze_real", "dcp_prior_glow"), ("WtM", "water_tank_real", "dcp_milky_glow")]:
        psnr(name, world, chain)
    # the best extra (4th) step on top of the 3-step haze pipeline, as a change in dB
    base = float(steps[("haze_real", "dcp_guided > gray_world > clahe")]["psnr"])
    extra = max(float(r["psnr"]) for (w, c), r in steps.items() if w == "haze_real" and c.startswith("dcp_guided > gray_world > clahe > "))
    macros["HazeX"] = f"{extra - base:+.2f}"
    for name, world, method in [("PhAs", "real half lens", "adaptive_sharpen"), ("PwAs", "real whole lens", "adaptive_sharpen"), ("PwUn", "real whole lens", "unsharp"),
                                ("PhUn", "real half lens", "unsharp"), ("PmhAs", "made-up half covered", "adaptive_sharpen")]:
        r = designed[(world, method)]
        macros[name + "g"] = f"{float(r['psnr_gain']):+.2f}"
        macros[name + "se"] = f"{float(r['psnr_gain_se']):.2f}"
        macros[name + "n"] = f"{r['psnr_scenes_better']}/{r['pictures']}"
        macros[name + "s"] = f"{float(r['ssim_gain']):+.3f}"
        macros[name + "sn"] = f"{r['ssim_scenes_better']}/{r['pictures']}"
    for name, world in [("PhN", "real half lens"), ("PwN", "real whole lens")]:
        macros[name] = f"{float(designed[(world, 'none')]['psnr']):.2f}"
    for name, world in [("PhAsP", "real half lens"), ("PwAsP", "real whole lens")]:
        macros[name] = f"{float(designed[(world, 'adaptive_sharpen')]['psnr']):.2f}"
    macros["PwUnP"] = f"{float(designed[('real whole lens', 'unsharp')]['psnr']):.2f}"
    lines = [f"\\newcommand{{\\pn{k}}}{{{v}}}" for k, v in macros.items()]
    for folder in (OUT / "tables", PROJECT / "report" / "final" / "tables"):  # the full report shows the same figure and table
        (folder / "pipeline_numbers.tex").write_text("\n".join(lines) + "\n")


def make_comparison_tables():
    """Two tables for both reports, with paired differences (same pictures) computed here from the per-picture result tables:
    ours against the closest published methods (restore/literature.py), and the theoretically better inverses (restore/derived.py, second round)."""
    steps = read("pipeline_steps.csv")
    ops = read("designed_operations.csv")

    def paired(rows, group_key, group, a, b, key):
        first = {r["picture"]: float(r["psnr"]) for r in rows if r[group_key] == group and r[key] == a}
        second = {r["picture"]: float(r["psnr"]) for r in rows if r[group_key] == group and r[key] == b}
        d = np.array([first[p] - second[p] for p in first if p in second])
        return f"${d.mean():+.2f}\\pm{d.std(ddof=1) / np.sqrt(len(d)):.2f}$ ({int((d > 0).sum())}/{len(d)})"
    st = lambda group, a, b: paired(steps, "set", group, a, b, "chain")  # noqa: E731
    op = lambda group, a, b: paired(ops, "world", group, a, b, "method")  # noqa: E731
    ours_haze, ours_water = "dcp_guided > gray_world > clahe", "red_comp > von_kries"
    rows = [
        ("Haze, real 185", "DCP $>$ CLAHE (common)", st("haze_real", ours_haze, "dcp_guided > clahe")),
        ("Haze, real 185", "gray-world $>$ CLAHE $>$ DCP (Narla et al. 2025 order)", st("haze_real", ours_haze, "gray_world > clahe > dcp_guided")),
        ("Haze, real 185", "gray-world $>$ DCP $>$ CLAHE", st("haze_real", ours_haze, "gray_world > dcp_guided > clahe")),
        ("Water, made-up 36", "red comp. $>$ gray-world (Ancuti et al. 2018 front end)", st("water_made_up", ours_water, "red_comp > gray_world")),
        ("Water, made-up 36", "Ancuti et al. 2018 with fusion", st("water_made_up", ours_water, "ancuti2018")),
        ("Water, real tank 120", "red comp. $>$ gray-world (Ancuti front end)", st("water_tank_real", ours_water, "red_comp > gray_world")),
        ("Plastic, real half 8", "blur-guided sharpening (Ye and Ma idea)", op("real half lens", "adaptive_sharpen", "blur_guided_um")),
        ("Plastic, real half 8", "Polesel-style adaptive unsharp masking", op("real half lens", "adaptive_sharpen", "polesel_aum")),
        ("Plastic, made-up half 12", "blur-guided sharpening", op("made-up half covered", "adaptive_sharpen", "blur_guided_um")),
        ("Plastic, real whole 8", "blur-guided sharpening", op("real whole lens", "adaptive_sharpen", "blur_guided_um")),
        ("Plastic, made-up whole 12", "plain unsharp masking", op("made-up whole picture", "adaptive_sharpen", "unsharp")),
    ]
    lines = [r"\begin{tabular}{p{3.3cm}p{7.6cm}p{3.6cm}}", r"\toprule", r"Pictures & Ours against & Ours minus theirs, dB (better on) \\", r"\midrule"]
    lines += [f"{a} & {b} & {c} \\\\" for a, b, c in rows] + [r"\bottomrule", r"\end{tabular}", ""]
    comparison = "\n".join(lines)

    rows = [
        ("Haze: glow per colour, regularised inverse $t/(t^2+\\varepsilon)$", "made-up 36", st("haze_made_up", "dcp_tikhonov > gray_world > clahe", ours_haze), "real 185", st("haze_real", "dcp_tikhonov > gray_world > clahe", ours_haze), "3-step pipeline, against ours"),
        ("Haze: same, as a single step", "made-up 36", st("haze_made_up", "dcp_tikhonov", "dcp_guided"), "real 185", st("haze_real", "dcp_tikhonov", "dcp_guided"), "against guided DCP"),
        ("Plastic, part covered: match the covered part's colours, then sharpen", "made-up half 12", op("made-up half covered", "match_then_sharpen", "adaptive_sharpen"), "real half 8", op("real half lens", "match_then_sharpen", "adaptive_sharpen"), "against adaptive sharpening"),
        ("Plastic, whole lens: regularised Wiener, fitted width", "made-up whole 12", op("made-up whole picture", "wiener_regularised", "unsharp"), "real whole 8", op("real whole lens", "wiener_regularised", "unsharp"), "against unsharp masking"),
    ]
    lines = [r"\begin{tabular}{p{5.2cm}p{3.6cm}p{3.6cm}p{3.2cm}}", r"\toprule", r"Better inverse & Made-up (exact model) & Real & Compared with \\", r"\midrule"]
    lines += [f"{a} & {c} & {e} & {f} \\\\" for a, b, c, d, e, f in rows] + [r"\bottomrule", r"\end{tabular}", ""]
    better = "\n".join(lines)
    for folder in (OUT / "tables", PROJECT / "report" / "final" / "tables"):
        (folder / "literature_comparison.tex").write_text(comparison)
        (folder / "better_inverses.tex").write_text(better)


def interval(text):
    """'+0.80 to +0.90' -> (0.80, 0.90)."""
    low, high = text.replace("+", "").split(" to ")
    return float(low), float(high)


def make_agreement_figure():
    """Horizontal bars of rank correlation (-1 opposite order, 0 unrelated, +1 same order) between made-up and real pictures."""
    stability = {r["comparison"]: r for r in read("agreement_stability.csv")}
    haze90 = {r["world"]: float(r["spearman"]) for r in read("outdoor_haze_summary.csv") if r["level"] == "all"}
    plastic = {r["synthetic_world"]: r for r in read("plastic_coverage_agreement.csv") if r["real"] == "half" and r["real_score"] == "psnr"}
    glass, tank, milky = stability["glass against real raindrops"], stability["water (original) against real tank"], stability["water (milky) against real tank"]
    twins_haze, twins_glass = stability["same-scene twins, haze"], stability["same-scene twins, glass"]
    rows = [  # (label, value, low, high); intervals where we have them (95% or 90% from resampling, see the full report)
        ("raindrops, 90 scenes", float(glass["point_now"]), *interval(glass["ci_now"])),
        ("haze, original presets, 90 scenes", haze90["nyu_original"], None, None),
        ("haze, calibrated presets, 90 scenes", haze90["nyu"], None, None),
        ("tank water, open-sea model", float(tank["point_now"]), *interval(tank["ci_now"])),
        ("tank water, milky model", float(milky["point_now"]), *interval(milky["ci_now"])),
        ("plastic, mild preset", float(plastic["uniform-mild"]["spearman"]), float(plastic["uniform-mild"]["spearman_low"]), float(plastic["uniform-mild"]["spearman_high"])),
        ("plastic, medium preset", float(plastic["uniform-medium"]["spearman"]), float(plastic["uniform-medium"]["spearman_low"]), float(plastic["uniform-medium"]["spearman_high"])),
        ("haze, same scene as the real photo", float(twins_haze["point_before"]), *interval(twins_haze["ci_before"])),
        ("raindrops, same scene as the real photo", float(twins_glass["point_before"]), *interval(twins_glass["ci_before"])),
    ]
    figure, axis = plt.subplots(figsize=(7.2, 3.3))
    for y, (label, value, low, high) in enumerate(rows):
        axis.barh(y, value, height=0.5, color=BLUE if value >= 0 else RED)
        if low is not None:
            axis.plot([low, high], [y, y], color=INK, lw=1.1)
            axis.plot([low, low], [y - 0.14, y + 0.14], color=INK, lw=1.1)
            axis.plot([high, high], [y - 0.14, y + 0.14], color=INK, lw=1.1)
        edge = (high if low is not None else value) if value >= 0 else (low if low is not None else value)
        axis.text(edge + (0.03 if value >= 0 else -0.03), y, f"{value:+.2f}", va="center", ha="left" if value >= 0 else "right", fontsize=8, color=INK)
    axis.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8, color=INK)
    axis.invert_yaxis()
    axis.axvline(0, color=INK, lw=0.8)
    axis.set_xlim(-1.0, 1.25)
    axis.set_xticks([-1, -0.5, 0, 0.5, 1])  # a correlation cannot pass +-1; the space beyond +1 is only room for the value labels
    axis.set_xlabel("rank correlation of the methods, made-up against real\n(-1 opposite order, 0 unrelated, +1 same order)", fontsize=8, color=SOFT)
    axis.tick_params(axis="x", labelsize=8, colors=SOFT, length=0)
    axis.tick_params(axis="y", length=0)
    axis.grid(axis="x", color=GRID, lw=0.7)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / "figures" / "agreement.png", dpi=200)
    plt.close(figure)


def make_plastic_photos():
    """Scenes 4 and 8 (rows 2 and 4 of the full report's photo figure): no plastic | half the lens | the whole lens."""
    sheet = Image.open(FIGURES / "plastic_photos.jpg")
    row_height = sheet.height // 4
    out = Image.new("RGB", (sheet.width, 2 * row_height), (30, 30, 30))
    for k, row in enumerate((1, 3)):
        out.paste(sheet.crop((0, row * row_height, sheet.width, (row + 1) * row_height)), (0, k * row_height))
    out.save(OUT / "figures" / "plastic_photos_small.jpg", quality=90)


def make_media_strip():
    """The bottom row of the data gallery: one clear room, then the same room through haze, water, raindrops and plastic (made-up)."""
    gallery = Image.open(FIGURES / "data_gallery.jpg")
    gallery.crop((0, 765, gallery.width, gallery.height)).save(OUT / "figures" / "media_strip.jpg", quality=92)


def make_plastic_full_example():
    """The two whole-lens rows (last two) of the plastic examples figure: shot | best global | best local | reference."""
    sheet = Image.open(FIGURES / "plastic_real_examples.jpg")
    row = sheet.height // 4
    sheet.crop((0, 2 * row, sheet.width, sheet.height)).save(OUT / "figures" / "plastic_full_example.jpg", quality=92)


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    make_overview()
    make_top_methods()
    make_pipeline_numbers()
    make_comparison_tables()
    make_agreement_figure()
    make_plastic_photos()
    make_media_strip()
    make_plastic_full_example()
    for name in ("data_gallery.jpg", "pipeline_haze.jpg", "pipeline_haze_chain.jpg", "report_ba_water.jpg", "report_ba_real_haze.jpg", "pipeline_water.jpg", "theory_haze.jpg", "local_vs_global.png",
                 "plastic_model_fit.png", "plastic_real_local_vs_global.png"):
        shutil.copy(FIGURES / name, OUT / "figures" / name)
    for name in ("longer_chains_real.tex", "plastic_real_heldout.tex", "plastic_signature.tex"):  # tables already generated for the full report
        shutil.copy(PROJECT / "report" / "final" / "tables" / name, OUT / "tables" / name)
    print("wrote", OUT.relative_to(PROJECT), "tables and figures")


if __name__ == "__main__":
    main()
