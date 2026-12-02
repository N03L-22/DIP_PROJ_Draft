"""Before / after pictures for the presentation: for each medium, the degraded picture, the result of the recommended pipeline,
and the clean reference, side by side with large labels and the PSNR of each.

Which picture: where the pipeline helps (haze, made-up water, plastic) the picture where it gains the MOST over doing nothing, so the
change is easy to see; where nothing helps (real tank water, raindrops) a TYPICAL picture (the median loss), so the slide is honest.
The scores come from results/tables/pipeline_steps.csv, designed_operations.csv and plastic_layers.csv; the pictures are recomputed here.

Output:  slides/web/img/ba_<name>.jpg
Run from the project root, after analyse_pipeline_steps.py:  .venv/bin/python code/experiments/make_presentation_figures.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.imageio import load_image  # noqa: E402
from experiments.analyse_pipeline_steps import pictures  # noqa: E402
from metrics.full_reference import full_reference_scores  # noqa: E402
from restore.methods import build_sequence  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
TABLES, CURATED = PROJECT / "results" / "tables", PROJECT / "data" / "curated"
OUT = PROJECT / "slides" / "web" / "img"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
PANEL_HEIGHT = 520
COLOURS = {"before": (110, 116, 126), "after": (31, 111, 127), "worse": (180, 88, 26), "reference": (70, 120, 80)}


def per_picture(table, set_name, chain):
    """{picture: psnr} for one set and chain of a per-picture table."""
    with open(TABLES / table) as handle:
        return {r["picture"]: float(r["psnr"]) for r in csv.DictReader(handle) if r["set"] == set_name and r["chain"] == chain}


def choose(set_name, chain, mode, only=None):
    """The picture with the largest gain of `chain` over doing nothing ('best'), or the one with the median gain ('typical').
    `only`: keep pictures whose name contains one of these strings (outdoor haze reads more easily than a dark indoor room)."""
    none, after = per_picture("pipeline_steps.csv", set_name, "none"), per_picture("pipeline_steps.csv", set_name, chain)
    gains = sorted((after[p] - none[p], p) for p in after if p in none and (not only or any(o in p for o in only)))
    return gains[-1][1] if mode == "best" else gains[len(gains) // 2][1]


def panel(picture, title, score, kind, width):
    """One labelled panel: a coloured title bar, the picture, the score underneath."""
    image = Image.fromarray(np.round(np.clip(picture, 0, 1) * 255).astype(np.uint8))
    image = image.resize((width, PANEL_HEIGHT))
    canvas = Image.new("RGB", (width, PANEL_HEIGHT + 120), (255, 253, 248))
    draw = ImageDraw.Draw(canvas)
    def fitted(text, size):  # the largest font up to `size` that fits the panel width
        while size > 14 and draw.textlength(text, font=ImageFont.truetype(FONT, size)) > width - 24:
            size -= 1
        return ImageFont.truetype(FONT, size)
    big, small = fitted(title, 30), fitted(score, 28)
    draw.rectangle([0, 0, width, 56], fill=COLOURS[kind])
    draw.text((12, 12), title, font=big, fill=(255, 255, 255))
    canvas.paste(image, (0, 56))
    if score:
        draw.text((12, PANEL_HEIGHT + 70), score, font=small, fill=(40, 40, 40))
    return canvas


def figure(name, degraded, reference, steps, after_title, after_kind="after"):
    """Write slides/web/img/ba_<name>.jpg: before | after | reference, with PSNR and SSIM against the reference."""
    restored = np.clip(build_sequence(steps)(degraded), 0, 1)
    before_s, after_s = full_reference_scores(degraded, reference), full_reference_scores(restored, reference)
    width = int(PANEL_HEIGHT * degraded.shape[1] / degraded.shape[0])
    gain = after_s["psnr"] - before_s["psnr"]
    panels = [panel(degraded, "Before", f"{before_s['psnr']:.1f} dB · SSIM {before_s['ssim']:.2f}", "before", width),
              panel(restored, after_title, f"{after_s['psnr']:.1f} dB ({gain:+.1f}) · SSIM {after_s['ssim']:.2f}", after_kind, width),
              panel(reference, "Reference", "", "reference", width)]
    sheet = Image.new("RGB", (sum(p.width for p in panels) + 40, panels[0].height), (255, 253, 248))
    x = 0
    for p in panels:
        sheet.paste(p, (x, 0))
        x += p.width + 20
    OUT.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT / f"ba_{name}.jpg", quality=88)
    print(f"ba_{name}.jpg  {gain:+.2f} dB")


def main():
    jobs = {(j["set"], f"{j['level']}|{j['id']}"): j for j in pictures()}

    def pair(set_name, picture, side=640):
        job = jobs[(set_name, picture)]
        return load_image(job["degraded"], side), load_image(job["reference"], side)

    haze_chain = ["dcp_guided", "gray_world", "clahe"]
    figure("haze", *pair("haze_real", choose("haze_real", " > ".join(haze_chain), "best", only=("O-HAZE", "NH-Haze"))), haze_chain, "After: DCP > gray-world > CLAHE")
    water_chain = ["red_comp", "von_kries"]
    figure("water_madeup", *pair("water_made_up", choose("water_made_up", " > ".join(water_chain), "best")), water_chain, "After: red comp. > von Kries")
    figure("water_tank", *pair("water_tank_real", choose("water_tank_real", "red_comp > von_kries", "typical")), ["dcp"], "DCP: worse", "worse")
    glass_chain = ["flat_field", "unsharp"]
    figure("raindrops", *pair("glass_real", choose("glass_real", " > ".join(glass_chain), "typical")), glass_chain, "Flat-field > unsharp: worse", "worse")
    figure("plastic_whole", *pair("plastic_whole", choose("plastic_whole", "unsharp", "best"), 512), ["unsharp"], "After: unsharp mask")
    # half-covered lens: the designed operation is scored in designed_operations.csv
    with open(TABLES / "designed_operations.csv") as handle:
        rows = [r for r in csv.DictReader(handle) if r["world"] == "real half lens"]
    none = {r["picture"]: float(r["psnr"]) for r in rows if r["method"] == "none"}
    best = max((float(r["psnr"]) - none[r["picture"]], r["picture"]) for r in rows if r["method"] == "adaptive_sharpen")[1]
    figure("plastic_half", load_image(CURATED / "plastic" / f"{best}_shot.png", 512), load_image(CURATED / "plastic" / f"{best}_reference.png", 512),
           ["adaptive_sharpen"], "Adaptive sharpening (ours)")
    figure("plastic_layers", load_image(CURATED / "plastic_layers" / "type4_2_layers_shot.png", 512),
           load_image(CURATED / "plastic_layers" / "type4_2_layers_reference.png", 512), ["unsharp"], "After: unsharp mask")


if __name__ == "__main__":
    main()
