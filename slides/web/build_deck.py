"""Build the presentation (slides/presentation.pdf, slides/web/presentation.html) and the speaker guide
(slides/speaker_guide.pdf and .md) from the slide sources in slides/web/src/ and the slides defined below.

Light theme only. 19 slides, timed for about 14 minutes at about 125 spoken words per minute.
The before/after pictures in img/ba_*.jpg come from code/experiments/make_presentation_figures.py.
Run from anywhere:  python3 slides/web/build_deck.py   (needs chromium for the PDFs)
"""
import html as htmllib
import pathlib
import re
import subprocess

WEB = pathlib.Path(__file__).resolve().parent
SLIDES = WEB.parent
SRC = WEB / "src"
BLOBS = {"fced5bb62849616990c9ec1cb8ffb688": "plastic_photos_small.jpg", "568a47256051582fab2d7bc7cb633656": "agreement.png",
         "ac8e1c33ff11b4267054ba07434c0899": "plastic_generalisation.png"}
# order required by the course: title, individual contributions, problem, motivation, background, comparison with the original papers, results
# each block is presented by the member who owns that work: Noel (data, haze), Areesh (water, glass), Harshit (plastic)
ORDER = ["cover", "contributions", "problem", "motivation", "equation", "definitions", "comparison", "haze",
         "results", "water", "raindrops", "pipelines", "plastic", "layers", "generalise", "conclusions", "thanks"]
PART = {s: 1 for s in ORDER[:8]} | {s: 2 for s in ORDER[8:12]} | {s: 3 for s in ORDER[12:]}
PRESENTER = {1: "Noel Alex Jacob", 2: "Shaik Areesh", 3: "Sri Harshit K"}

# ---------------------------------------------------------------- building blocks
def box(title, sub="", kind=""):
    return f'<div class="pbox {kind}"><p class="pt">{title}</p>' + (f'<p class="ps">{sub}</p>' if sub else "") + "</div>"

ARROW = '<div class="parrow"><p>→</p></div>'

def chain(*boxes):
    return ARROW.join(boxes)

def cards(physics, data, result):
    return (f'<div class="mcards"><div class="mcard"><p class="mh">What it does to light</p><p class="mt">{physics}</p></div>'
            f'<div class="mcard"><p class="mh">Our data</p><p class="mt">{data}</p></div>'
            f'<div class="mcard res"><p class="mh">Result on real pictures</p><p class="mt">{result}</p></div></div>')

def medium_slide(sid, eyebrow, title, figures, physics, data, result):
    figs = "".join(f'<div class="bafig"><img src="img/{f}" alt="{a}"><p class="cap">{a}</p></div>' for f, a in figures)
    return f'<section id="{sid}"><p class="eyebrow">{eyebrow}</p><h2>{title}</h2><div class="barow">{figs}</div>{cards(physics, data, result)}</section>'

# ---------------------------------------------------------------- slides written here
NEW = {}
NEW["method"] = f"""<section id="method"><p class="eyebrow">HOW WE TESTED IT</p>
<h2>Model, try every method, check on real photos</h2>
<div class="pflow">{chain(box('Model the damage','one equation per medium'), box('Make pictures','made-up pairs + real photo pairs'), box('About 40 methods','contrast, colour, veil removal, deblur; DCP is the baseline'), box('Score','PSNR (dB), SSIM; gain over doing nothing'))}</div>
<div class="pdown"><p>↓</p></div>
<div class="pflow">{chain(box('Every method, every medium','whole picture and tile by tile','good'), box('Same ranking?','made-up against real','good'), box('Look inside','order, steps, theory limits','good'), box('Fill the gaps','our own plastic photographs','good'))}</div>
<div class="loop"><p style="font-size:28px">↺ <b>The loop that drove the work:</b> when made-up and real pictures disagreed, we changed the made-up model and tested again.</p></div>
</section>"""
NEW["haze"] = medium_slide("haze", "MEDIUM 1 · HAZE AND FOG", "Haze: the one medium we can clearly repair",
    [("ba_haze.jpg", "Real fog (NH-HAZE): before, after our 3-step pipeline, reference")],
    "Light fades with distance, t = e<sup>−βd</sup>, and a bright grey glow A is added. Far objects look grey and flat.",
    "185 real pairs: O-HAZE, I-HAZE, Dense-Haze, NH-HAZE (fog machine; same scene with and without fog).",
    "DCP → gray-world → CLAHE: <b>12.00 → 15.15 dB</b> on average. DCP alone +1.75 dB but leaves it dark and blue; a 4th step never helps.")
NEW["water"] = medium_slide("water", "MEDIUM 2 · MURKY WATER", "Water: fixed when made up, not when real",
    [("ba_water_madeup.jpg", "Made-up sea water: colour correction works"), ("ba_water_tank.jpg", "Real milky tank: DCP makes it worse")],
    "Each colour fades at its own rate (red first), giving a blue-green cast. Milk in a tank scatters light instead, like fog.",
    "36 made-up sea pictures; 120 real tank pairs (TUB: milk added step by step, camera fixed).",
    "Made-up: red compensation → von Kries <b>+2.7 dB</b>. Real tank: best method only <b>+0.10 dB</b>, DCP <b>−7.2 dB</b>. Do nothing.")
NEW["raindrops"] = medium_slide("raindrops", "MEDIUM 3 · RAIN ON GLASS", "Raindrops: every global filter makes it worse",
    [("ba_raindrops.jpg", "Real raindrops: before, flat-field then unsharp, reference")],
    "Each drop acts like a tiny lens and <i>replaces</i> a small patch of the scene. The rest of the picture is almost unchanged.",
    "58 real pairs (RainDrop dataset: the same pane with and without drops).",
    "Every step loses <b>1.3 to 3.5 dB</b>; working tile by tile is worse (up to −9 dB). Keep the photo; it needs inpainting.")
NEW["plastic"] = medium_slide("plastic", "MEDIUM 4 · PLASTIC OVER THE LENS, PART COVERED", "Half-covered lens: only our sharpening helps",
    [("ba_plastic_half.jpg", "Our photo, plastic over half the lens: before, adaptive sharpening, aligned reference")],
    "Dims, tints and <b>blurs</b>: I = t·κ·(h ∗ J) + A(1−t). Here only part of the picture is behind the sheet.",
    "Our own: 8 outdoor scenes, phone held by hand; reference aligned with SIFT + RANSAC. No public set exists.",
    "None of 23 existing methods beats doing nothing. Ours sharpens each place only as much as it lost: <b>+0.25 dB, 6 of 8 scenes</b> (+1.4 here).")
NEW["layers"] = medium_slide("layers", "MEDIUM 4 · PLASTIC OVER THE WHOLE LENS, 1 OR 2 LAYERS", "Whole lens or two layers: unsharp mask works",
    [("ba_plastic_whole.jpg", "Whole lens covered (outdoor)"), ("ba_plastic_layers.jpg", "Two layers of sheet (indoor)")],
    "The blur is everywhere, so one sharpening strength suits the whole picture. A second layer roughly doubles the blur.",
    "8 outdoor scenes (whole lens) + a new indoor set: 4 plastic sheets, 1 or 2 layers (5 of 7 shots aligned).",
    "Unsharp mask: <b>+0.30</b> whole lens, <b>+1.06</b> one layer, <b>+0.84 dB</b> two layers; our adaptive sharpening also gains on every pair.")
def prow(label, sub, *boxes):
    return f'<div class="prow"><div class="plab"><p class="pt">{label}</p><p class="ps">{sub}</p></div><div class="pflow">{chain(*boxes)}</div></div>'
NEW["pipelines"] = f"""<section id="pipelines"><p class="eyebrow">THE PIPELINE FOR EACH MEDIUM · MEAN PSNR AFTER EVERY STEP</p>
<h2>Never more than three steps</h2><div class="pgrid">
{prow('Haze','real, 185 pairs', box('Hazy photo','12.00 dB'), box('Guided DCP','13.75'), box('Gray-world','14.27'), box('CLAHE','<b>15.15 dB</b>','good'), box('4th step?','none of 7 helps','note'))}
{prow('Water','made-up sea, 36', box('Blue-green picture','14.08 dB'), box('Red compensation','15.21'), box('von Kries','<b>16.82 dB</b>','good'), box('Unsharp (optional)','16.92','note'))}
{prow('Water','real tank, 120', box('Milky tank photo','18.72 dB'), box('Red compensation','<b>18.82</b>, then stop','good'), box('von Kries','16.53: worse','bad'))}
{prow('Raindrops','real, 58 pairs', box('Raindrop photo: keep it','<b>24.02 dB</b>','good'), box('Flat-field','20.49','bad'), box('Unsharp','19.18','bad'), box('Stretch','17.50','bad'))}
{prow('Plastic','part covered, 8', box('Half covered','20.20 dB'), box('Adaptive sharpening (ours)','<b>20.45 dB</b>, 6 of 8','ours'))}
{prow('Plastic','whole lens / layers', box('Whole lens covered','18.28 dB'), box('Unsharp mask','<b>18.58</b>; layers +1.06, +0.84','good'))}
</div>
<div class="legend"><div class="key"><div class="swatch" style="background:#DCEFE3;border:2px solid #4E9A6B"></div><p class="small">where to stop</p></div><div class="key"><div class="swatch" style="background:#F8E1DC;border:2px solid #C0634F"></div><p class="small">makes it worse</p></div><div class="key"><div class="swatch" style="background:#ECE6F7;border:2px solid #6B58B0"></div><p class="small">our own operation</p></div><div class="key"><div class="swatch" style="background:#FFFDF8;border:2px dashed #9A948A"></div><p class="small">optional / checked</p></div></div>
</section>"""


def card(title, text, kind=""):
    return f'<div class="icard {kind}"><p class="it">{title}</p><p class="ix">{text}</p></div>'

def person(name, roll, owns, items):
    li = "".join(f"<li>{i}</li>" for i in items)
    return f'<div class="person"><p class="pn">{name}</p><p class="pr">{roll}</p><p class="po">Owns: {owns}</p><ul class="pl">{li}</ul></div>'

NEW["contributions"] = f"""<section id="contributions"><p class="eyebrow">INDIVIDUAL CONTRIBUTIONS</p>
<h2>Shared phases, one owner per medium</h2>
<div class="together"><p><b>All three, together:</b> planned the made-up (synthetic) damage models · photographed the plastic sets · planned and reviewed the real-data experiments</p></div>
<div class="people">
{person("Noel Alex Jacob", "2025201085", "data, and haze end to end", ["Collected and curated most datasets: 4 real haze sets, NYU depth, TUB tank water, UIEB, RainDrop, RESIDE", "Haze model, DCP baseline, the 3-step haze pipeline, real-haze tests", "Code integration and the reports"])}
{person("Shaik Areesh", "2026909008", "water and glass end to end", ["Water and milky-water models, tank (TUB) experiments, colour-correction pipeline", "Raindrop model and raindrop experiments", "Code clean-up: pruned the noisy sweeps and chains"])}
{person("Sri Harshit K", "2024102022", "plastic end to end", ["Plastic photographs: outdoor half / whole lens, indoor 1 and 2 layers", "Evaluation script for the photographs, alignment and scoring", "Partial-coverage model, adaptive sharpening, generalisation check"])}
</div>
<div class="ailine"><p><b>Claude Code (AI assistant):</b> implemented most of the code, analysis and writing at our request. We chose the data, the pipelines, the synthetic and real experiments, and tested every result. Logs: chat_history/ in the repository.</p></div>
</section>"""

NEW["problem"] = f"""<section id="problem"><p class="eyebrow">PROBLEM STATEMENT</p>
<h2>Undo what stands in front of the camera</h2>
<img class="strip" src="img/problem_strip.jpg" alt="Four degraded photos: haze, murky water, rain on glass, plastic over the lens">
<div class="icards two">{card("The task", "Given <b>one</b> degraded photo, recover the clean scene using only <b>classical</b> (non-learning) image processing, and find which method works for which medium.")}
{card("The second question", "Do <b>computer-made</b> (synthetic) degradations rank the methods the same way <b>real</b> photographs do? If not, tests on synthetic data mislead.")}</div>
</section>"""

NEW["motivation"] = f"""<section id="motivation"><p class="eyebrow">MOTIVATION</p>
<h2>Why this problem matters</h2>
<div class="icards grid2">{card("Safety-critical cameras", "Cars, drones and CCTV must keep seeing in fog and rain.")}
{card("Underwater imaging", "Inspection and marine surveys work in murky, coloured water.")}
{card("Everyday covers", "Dirty phone cases, plastic camera domes, scratched car-camera covers.")}
{card("Cheap and explainable", "Classical methods need no training data, run on small devices, and every step can be explained.")}</div>
<div class="loop"><p style="font-size:28px"><b>A research gap:</b> most methods are tuned and ranked on synthetic pictures. If those do not predict real photographs, published rankings can mislead.</p></div>
</section>"""

NEW["definitions"] = f"""<section id="definitions"><p class="eyebrow">BACKGROUND · DEFINITIONS</p>
<h2>The baseline, the scores and the data</h2>
<div class="icards grid2">{card("Dark Channel Prior (DCP)", "In a clear outdoor photo almost every patch has a pixel that is dark in one colour; haze lifts it. So t ≈ 1 − min<sub>patch</sub> min<sub>colour</sub> I/A, then invert the equation. Our baseline.")}
{card("PSNR and SSIM", "PSNR: closeness to the clean photo in dB, higher is better, +1 dB is a small visible gain. SSIM: structure, 0 to 1. Always compared with <b>doing nothing</b>.")}
{card("Made-up and real pairs", "Made-up: clean NYU rooms damaged by our models, exact answer known. Real: photo + clean twin: 185 haze, 120 tank water, 58 raindrop pairs, our 21 plastic photos.")}
{card("Rank agreement", "Spearman correlation between the method rankings on made-up and on real pictures: +1 same order, 0 unrelated, −1 opposite.")}</div>
</section>"""

def bar1(label, value, width, kind="b-teal", shown=None):
    return f'<div class="row1"><p class="lab">{label}</p><div class="track"><div class="bar {kind}" style="width:{width}%"></div></div><p class="val">{shown or value}</p></div>'
def bar2(label, value, scale):
    w = abs(value) / scale * 100
    neg = f'<div class="bar b-violet" style="width:{w:.1f}%"></div>' if value < 0 else ""
    pos = f'<div class="bar b-violet" style="width:{w:.1f}%"></div>' if value >= 0 else ""
    return f'<div class="row" style="grid-template-columns:270px 1fr 1fr 90px"><p class="lab">{label}</p><div class="neg">{neg}</div><div class="pos">{pos}</div><p class="val">{value:+.2f}</p></div>'
NEW["comparison"] = f"""<section id="comparison"><p class="eyebrow">COMPARISON WITH THE ORIGINAL PAPERS</p>
<h2>Where our results differ from the published ones</h2>
<div class="cols" style="grid-template-columns:1fr 1fr;gap:64px">
<div class="chart" style="gap:12px"><p class="it">DCP's assumption (He et al., 2011)</p><p class="small">% of pixels of clear photos with dark channel below 0.1</p>
{bar1("He et al. (paper)", 90, 90, "b-orange")}{bar1("NH-Haze", 62.4, 62.4)}{bar1("I-HAZE", 51.0, 51)}{bar1("O-HAZE", 45.7, 45.7)}{bar1("Dense-Haze", 40.7, 40.7)}
<p class="ix">On our clear photos the prior holds for only 41 to 62% of pixels, not 90%: DCP sees fog that is not there, so a brightness step must follow.</p></div>
<div class="chart" style="gap:12px"><p class="it">Our pipelines against published ones</p><p class="small">ours minus theirs, dB, same pictures (re-implemented)</p>
{bar2("Haze vs DCP + CLAHE", 0.54, 1.2)}{bar2("Haze vs Narla 2025", 0.34, 1.2)}{bar2("Sea vs Ancuti 2018", 0.80, 1.2)}{bar2("Tank vs Ancuti 2018", -0.82, 1.2)}{bar2("Half lens vs Ye & Ma", 0.21, 1.2)}{bar2("Whole lens vs Ye & Ma", -0.16, 1.2)}
<p class="ix">Better on real haze, made-up sea water and half-covered plastic; worse on the milky tank and whole-lens plastic.</p></div>
</div></section>"""

# ---------------------------------------------------------------- on-slide takeaways
PLAIN = {
 "contributions": "",
 "comparison": "We agree with the papers on the method, not on the assumption: DCP needs help on real scenes, and our step orders gain a little where the scene matches.",
 "problem": "",
 "motivation": "",
 "definitions": "",
 "question": "We only use textbook tools, and we check every result on real photographs, not just on computer-made ones.",
 "equation": "Every medium lets only part of the light through (t) and adds its own glow (A). Undoing it is easy if you know t and A; the hard part is guessing them from one photo.",
 "method": "We made the damage on the computer (so we know the right answer), tested about 40 repair methods, and kept checking against real photos.",
 "pictures": "Real photo pairs (spoiled and clean) are the judge. For plastic no such set existed, so we took our own.",
 "results": "Right of the line = better than leaving the picture alone; left = worse. Only haze really improves, and DCP hurts every medium except haze.",
 "haze": "DCP removes the fog, gray-world removes the blue cast, CLAHE brings back contrast.",
 "water": "The computer-made water was the wrong kind of water: real milky water behaves like fog, and no colour fix helps.",
 "raindrops": "A drop hides what is behind it. A filter cannot invent the hidden part, so leaving the photo alone is best.",
 "plastic": "One side blurred, the other sharp: ordinary sharpening ruins the sharp side, so we sharpen each place only as much as it lost.",
 "layers": "When the whole picture is equally blurred, one gentle sharpening fixes it; more layers just mean more blur.",
 "pipelines": "One to three steps per medium, never more; the order of the steps matters more than their settings.",
 "prior": "The literature says clear photos are almost all dark in the dark channel (90%). Ours are only about half, so DCP sees fog that is not there.",
 "theory": "Where our equations are exactly right (computer-made pictures), theory predicts the measurements perfectly; on real ones it needs small corrections.",
 "generalise": "Set to mild strength, our plastic model picks the right repair for both kinds of photo. It misses one thing: real plastic lets some light through unblurred.",
 "agreement": "Computer-made pictures are a good stand-in only when they copy the real mechanism (drops that hide patches, a mild blur).",
 "conclusions": "Fix haze with DCP plus a contrast step; leave milky water and raindrops alone; sharpen plastic, gently everywhere or adaptively when only part is covered.",
 "ceiling": "Even perfect steps stay far from the best possible, because t and A must be guessed from one photo. Better guesses, not more steps, would close the gap.",
}

# ---------------------------------------------------------------- speaker notes (about 125 words a minute)
NOTES = {
 "cover": (8, "Good morning. Our project is: seeing through haze, water, glass and plastic."),
 "contributions": (35, "First, who did what. All three of us planned the synthetic models together, took the plastic photos together, and planned the real experiments together. Then each of us owned media end to end. Noel collected most datasets and did haze. Areesh did water and raindrops, and cleaned up the code. Harshit did plastic: the photos, their evaluation, and our adaptive sharpening. Most of the code and writing was done by Claude, an AI assistant, at our request; we chose the data, the pipelines and the experiments, and tested the results. The logs are in our repository."),
 "problem": (35, "The problem. A photo is spoiled by something in front of the camera: fog, muddy water, rain on a window, or a plastic sheet. Given just one such photo, can we restore it using only classical image processing, no deep learning, and which method suits which medium? And second: do computer-made test pictures rank the methods the same way real photos do?"),
 "motivation": (30, "Why does it matter? Cars, drones and CCTV must see in fog and rain. Underwater inspection works in murky water. Everyday cameras sit behind dirty or scratched plastic. Classical methods are cheap, need no training data, and are explainable. And most methods are only tested on synthetic pictures, so we wanted to check if that is trustworthy."),
 "equation": (45, "One equation covers all four media. The picture we see is part of the clean scene, t times J, plus some glow from the medium, A times one minus t. For haze, t falls with distance. For water, each colour has its own t, and red disappears first. Raindrops hide small patches. Plastic also blurs. If we knew t and A we could simply reverse it. The real difficulty is that t and A are unknown and must be guessed from one photo."),
 "definitions": (35, "A few definitions. DCP, the dark channel prior, is our baseline: in clear photos most patches have a very dark pixel, so haze shows up as a lifted dark channel. We score with PSNR in decibels, higher is better, and SSIM for structure, always compared with doing nothing. We use made-up pairs where the answer is exact, and real pairs, and we compare their rankings with a rank correlation."),
 "comparison": (45, "Now, how do we compare with the original papers? On the left, the DCP paper says about ninety percent of pixels in clear outdoor photos are dark. On our clear photos it is only forty to sixty percent, so DCP sees fog that is not there; that is why it needs a brightness step after it. On the right, our pipelines against published ones on the same pictures: better on real haze, on sea water and on half-covered plastic, worse on the milky tank and whole-lens plastic."),
 "results": (40, "Thank you. Here are the results on real photos for all four media. Right of the line is better than doing nothing, left is worse. Only haze is clearly repairable. For tank water, raindrops and half-covered plastic, nothing beats leaving the photo alone. And DCP, in orange, loses three to ten decibels wherever its assumption fails."),
 "haze": (40, "Haze, which I worked on: a real foggy photo, our result, and the clean photo. Three steps: DCP removes the fog, gray-world removes the blue cast, CLAHE brings back contrast. Over 185 pairs this goes from 12 to 15.15 decibels, and a fourth step never helps. Now Areesh will show the other media."),
 "water": (35, "Water. Our computer-made sea water is fixed nicely by colour correction, plus 2.7 decibels. But the real tank is milky: it scatters light like fog. There the best method gains only 0.1 decibel, and DCP makes it clearly worse. Our first water model was the wrong kind of water."),
 "raindrops": (20, "Raindrops hide the scene behind them. A filter cannot invent what is hidden, so every step loses one to three decibels. Keep the photo as it is."),
 "plastic": (40, "Thank you. Plastic over half the lens: one side blurred, one side sharp. Normal sharpening ruins the sharp side, so none of 23 methods beat doing nothing. Our adaptive sharpening adds back only the detail each place lost. It is the only step that helps: plus 0.25 decibels on average, better on six of eight scenes."),
 "layers": (30, "When the whole lens is covered, the blur is the same everywhere, so plain unsharp masking works. Our new indoor photos with one and two layers show the same: plus 1.06 and 0.84 decibels."),
 "pipelines": (40, "So, the practical answer: the steps for each medium, with the score after every step. Green means stop here, red makes it worse, violet is our own operation. Never more than three steps, and the order of the steps matters more than their settings. Harshit will now cover plastic."),
 "generalise": (40, "Does our plastic model generalise to both kinds of photos? At mild strength it ranks the methods almost like all four real sets, 0.75 to 0.86. Theory says two sheets should square the effect: this held for one sheet type, not the other. And real plastic always lets some light through unblurred, which our model is missing."),
 "conclusions": (35, "To conclude: for haze, DCP then a contrast step. For milky water and raindrops, leave the photo alone. For plastic, gentle unsharp masking, or our adaptive sharpening when only part is covered. Synthetic pictures help only when they copy the real mechanism, and the real limit is guessing t and A from one photo."),
 "thanks": (5, "Thank you. We are happy to take questions."),
}

# ---------------------------------------------------------------- styles
EXTRA = """
html,body{margin:0;background:#E9E6DE}
section{position:relative;width:1920px;height:1080px;box-sizing:border-box;overflow:hidden;margin:0 auto;padding:90px 128px 84px;gap:26px}
section::after{bottom:22px;right:40px;width:60px}
#cover,#thanks{background:#EAF2F1}
#ceiling{background:#F3ECE3}
.plain{margin-top:auto;background:#EAF2F1;border-left:8px solid var(--teal);border-radius:10px;padding:16px 26px}
.plain p{font-size:28px;line-height:1.4;color:#1F2937}
#ceiling .plain{background:#FBEFE4;border-left-color:var(--orange)}
table{border-collapse:collapse;font-size:28px}
th{background:#E6E1D5;font-weight:600;text-align:left;padding:12px 18px;border-bottom:2px solid #B9B2A2}
td{padding:11px 18px;border-bottom:1px solid #DDD7CA;vertical-align:top}
tr:nth-child(even) td{background:#FBFAF6}
.row .lab.sub{font-size:22px;color:var(--soft);padding-left:24px}
.withaxis::after{content:'\\2190  worse than doing nothing   |   better \\2192';font-size:22px;color:var(--soft);text-align:center;margin-top:6px}
#equation h2{background:var(--paper);border:2px solid var(--line);border-radius:16px;padding:22px 32px;font-size:56px;text-align:center}
.pflow{display:flex;align-items:stretch}
.pbox{flex:1;background:var(--paper);border:2px solid var(--line);border-radius:12px;padding:12px 16px;display:flex;flex-direction:column;justify-content:center;gap:4px}
.pbox.good{background:#DCEFE3;border-color:#4E9A6B}.pbox.bad{background:#F8E1DC;border-color:#C0634F}
.pbox.ours{background:#ECE6F7;border-color:#6B58B0;border-width:3px}.pbox.note{border-style:dashed;border-color:#9A948A}
.pt{font-size:26px;font-weight:600;color:var(--dark);line-height:1.2}.ps{font-size:22px;color:var(--soft);line-height:1.25}
.parrow{display:flex;align-items:center;justify-content:center;width:44px;flex:none}.parrow p{font-size:36px;color:var(--teal);font-weight:600}
.pdown{display:flex;justify-content:flex-end;padding-right:12%}.pdown p{font-size:36px;color:var(--teal);font-weight:600;line-height:1}
#method .pbox{min-height:110px}
.pgrid{display:flex;flex-direction:column;gap:10px}
.prow{display:grid;grid-template-columns:180px 1fr;gap:16px;align-items:stretch}.plab{display:flex;flex-direction:column;justify-content:center}
#pipelines .pbox{flex:0 0 250px;padding:8px 14px}#pipelines .parrow{width:34px}#pipelines{gap:20px}
.barow{display:flex;gap:28px;justify-content:center;align-items:flex-start}
.bafig{display:flex;flex-direction:column;gap:6px;align-items:center}
.bafig img{max-height:500px;max-width:1664px;border-radius:10px;border:2px solid var(--line)}
#layers .bafig img{max-height:430px;max-width:810px}
#water .barow{flex-direction:column;align-items:center;gap:6px}
#water .bafig{flex-direction:row;gap:18px;align-items:center}
#water .bafig img{max-height:300px}
#water .cap{width:300px}
.cap{font-size:22px;color:var(--soft)}
img.figure{width:auto!important;max-width:100%;align-self:center;background:none;border:2px solid var(--line)}
#generalise img.figure{height:400px!important}
#question .card .lab{font-size:28px}
#question .card .tit{font-size:36px}
.mcards{display:grid;grid-template-columns:1fr 1fr 1.2fr;gap:20px;margin-top:auto}
.mcard{background:var(--paper);border:2px solid var(--line);border-radius:12px;padding:14px 20px}
.mcard.res{background:#EAF2F1;border-color:#A9CFC9}
.mh{font-size:22px;font-weight:600;color:var(--teal);letter-spacing:1px}
.mt{font-size:25px;line-height:1.35;color:#1F2937}
.ailine{background:#F3EEFA;border-left:8px solid #6B58B0;border-radius:10px;padding:12px 24px}.ailine p{font-size:26px;line-height:1.35}
.together{background:#EAF2F1;border-left:8px solid var(--teal);border-radius:10px;padding:14px 24px}.together p{font-size:28px}
.people{display:grid;grid-template-columns:1fr 1fr 1fr;gap:24px;flex:1}
.person{background:var(--paper);border:2px solid var(--line);border-radius:14px;padding:22px 26px;display:flex;flex-direction:column;gap:6px}
.pn{font-family:'Space Grotesk',Arial,sans-serif;font-size:38px;font-weight:600;color:var(--dark)}.pr{font-size:24px;color:var(--soft)}
.po{font-size:28px;font-weight:600;color:var(--teal);margin-top:6px}.pl{font-size:26px;line-height:1.4;padding-left:30px;margin:0}.pl li{margin-bottom:8px}
.icards{display:grid;gap:24px}.icards.two{grid-template-columns:1fr 1fr}.icards.grid2{grid-template-columns:1fr 1fr;flex:1}
.icard{background:var(--paper);border:2px solid var(--line);border-radius:14px;padding:22px 28px;display:flex;flex-direction:column;gap:10px}
.it{font-family:'Space Grotesk',Arial,sans-serif;font-size:36px;font-weight:600;color:var(--dark)}.ix{font-size:28px;line-height:1.4;color:#1F2937}
img.strip{width:1664px;max-width:100%;height:auto;align-self:center;border-radius:10px}
.icards.grid2 .ix{font-size:32px}.icards.grid2 .icard{justify-content:center}
#comparison .row1{grid-template-columns:260px 1fr 80px}
.screen section{display:none;position:absolute;left:50%;top:50%}.screen section.on{display:flex}
@media print{@page{size:1920px 1080px;margin:0} body{background:none} section{break-after:page;display:flex!important;position:relative!important;transform:none!important;left:0!important;top:0!important} .rise{animation:none!important}}
"""
SCRIPT = """<script>
const S=[...document.querySelectorAll('section')];let i=0;
function fit(){const k=Math.min(innerWidth/1920,innerHeight/1080);S.forEach(s=>s.style.transform=`translate(-50%,-50%) scale(${k})`)}
function show(n){i=Math.max(0,Math.min(S.length-1,n));S.forEach((s,j)=>s.classList.toggle('on',j===i));history.replaceState(null,'','#'+(i+1))}
if(!matchMedia('print').matches){document.body.classList.add('screen');fit();show((parseInt(location.hash.slice(1))||1)-1);addEventListener('resize',fit)}
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key))show(i+1);if(['ArrowLeft','PageUp'].includes(e.key))show(i-1);if(e.key==='f')document.documentElement.requestFullscreen()});
addEventListener('click',e=>show(i+(e.clientX>innerWidth/2?1:-1)));
</script>"""
FONTS = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;600&display=swap">'


def slide(sid):
    """The HTML of one slide: written above, or read from src/ and adapted to the light local build."""
    if sid in NEW:
        h = NEW[sid]
    else:
        h = (SRC / f"{sid}.html").read_text()
        for k, v in BLOBS.items():
            h = h.replace(f"/_blob/{k}", f"img/{v}")
        h = h.replace(' class="dark"', "").replace('class="dark" ', "")
        for a, b in [("#E9EEF5", "#1F2937"), ("#B9C4D6", "#4A5568"), ("#D5DEEA", "#4A5568"), ("#22335A", "#ECE8DE"), ("#4FA3B3", "#1F6F7F")]:
            h = h.replace(a, b)
        h = h.replace('<p class="lab"></p>', '<p class="lab sub">DCP</p>')
        h = re.sub(r"<aside>.*?</aside>", "", h, flags=re.S)
        if sid == "ceiling":
            h = h.replace('<p class="hi" style="font-size:36px">', '<p style="font-size:28px">Our pipelines still beat the published orders on real haze by 0.2 to 0.5 dB; mathematically better inverses help only made-up pictures.</p>\n<p class="hi" style="font-size:36px">')
        if sid in ("results", "prior", "ceiling"):
            h = h.replace('<div class="chart"', '<div class="chart withaxis"' if sid == "results" else '<div class="chart"', 1)
    if PLAIN.get(sid) and sid not in ("haze", "water", "raindrops", "plastic", "layers"):
        h = h.replace("</section>", f'<div class="plain"><p><b>In plain words.</b> {PLAIN[sid]}</p></div>\n</section>')
    return h


def chromium_pdf(html_path, pdf_path):
    subprocess.run(["chromium-browser", "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=8000",
                    f"--print-to-pdf={pdf_path}", f"file://{html_path}"], capture_output=True, timeout=240)


def build_deck():
    css = (SRC / "deck.css").read_text()
    body = "\n".join(slide(s) for s in ORDER)
    page = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Seeing Through Haze, Water, Glass and Plastic</title>{FONTS}<style>{css}{EXTRA}</style></head><body>\n{body}\n{SCRIPT}</body></html>'
    (WEB / "presentation.html").write_text(page)
    chromium_pdf(WEB / "presentation.html", SLIDES / "presentation.pdf")


def build_guide():
    titles = {s: re.sub("<[^>]+>", "", re.search(r"<h[12][^>]*>(.*?)</h[12]>", slide(s), re.S).group(1)).strip() for s in ORDER}
    total = sum(t for t, _ in NOTES.values())
    words = sum(len(n.split()) for _, n in NOTES.values())
    parts = {p: sum(NOTES[s][0] for s in ORDER if PART[s] == p) for p in (1, 2, 3)}
    mmss = lambda s: f"{s // 60}:{s % 60:02d}"
    md = [f"# Speaker guide: Seeing Through Haze, Water, Glass and Plastic\n",
          f"**Total: {mmss(total)} for {len(ORDER)} slides, {words} spoken words.** At a typical Indian-English presenting pace of about 120 to 130 words a minute "
          f"the words take about {round(words / 125)} minutes; the rest of the {mmss(total)} is for pointing at pictures, pauses and slide changes. "
          "The script uses short sentences and everyday words; say it in your own words rather than reading it.\n",
          "**The slot is strictly 10 minutes;** this script runs about 9 minutes, leaving a margin. Each member presents the work they own; the slides themselves do not say who presents what.\n",
          "| Part | Slides | Topic | Time |\n|---|---|---|---|",
          f"| Noel Alex Jacob (data, haze) | 1 to 8 | title, contributions, problem, motivation, background, comparison with the DCP paper, haze | {mmss(parts[1])} |",
          f"| Shaik Areesh (water, glass) | 9 to 12 | overall result, water, raindrops, the pipelines | {mmss(parts[2])} |",
          f"| Sri Harshit K (plastic) | 13 to 17 | plastic, layers, generalisation, conclusions | {mmss(parts[3])} |\n",
          "**Tips.** Speak to the picture: point at before, after and reference. Say numbers once, slowly (\"twelve to fifteen decibels\"). "
          "PSNR: higher is better, +1 dB is a small visible gain. If time runs short, shorten the background slides (5 and 6), not the results.\n"]
    clock = 0
    for n, s in enumerate(ORDER, 1):
        seconds, note = NOTES[s]
        md.append(f"## Slide {n} · {titles[s]}  \n*{PRESENTER[PART[s]]} · {mmss(clock)} to {mmss(clock + seconds)} ({seconds} s, {len(note.split())} words)*\n\n{note}\n")
        clock += seconds
    md.append("## Likely questions, short answers\n"
              "- **Why no deep learning?** The course is about classical tools; the question is how far they go, and where they stop.\n"
              "- **Why is PSNR low even after repair?** The clean photo was taken separately; exposure and moving leaves differ. We compare methods on the same picture, and also use SSIM and alignment-tolerant scores.\n"
              "- **Why does DCP fail on water?** It takes the brightest pixels as the water colour and assumes dark pixels exist; milky water breaks both.\n"
              "- **Is adaptive sharpening new?** It is a variant of blurriness-guided unsharp masking (Ye and Ma 2018); ours sets the target from the sharp part of the same picture, which only exists with partial coverage.\n"
              "- **How sure are the plastic results?** 8 scenes and 5 layer pairs from one phone: the direction is consistent, the exact dB are uncertain (we report standard errors and a leave-one-scene-out check).\n")
    text = "\n".join(md)
    (SLIDES / "speaker_guide.md").write_text(text)
    # a simple light HTML version for the PDF
    body = []
    for line in text.split("\n"):
        esc = htmllib.escape(line)
        esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
        esc = re.sub(r"\*(.+?)\*", r"<i>\1</i>", esc)
        if line.startswith("# "): body.append(f"<h1>{esc[2:]}</h1>")
        elif line.startswith("## "): body.append(f"<h2>{esc[3:]}</h2>")
        elif line.startswith("|---"): continue
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            body.append("<tr>" + "".join(f"<td>{re.sub(r'[*]{2}(.+?)[*]{2}', r'<b>\\1</b>', htmllib.escape(c))}</td>" for c in cells) + "</tr>")
        elif line.startswith("- "): body.append(f"<li>{esc[2:]}</li>")
        elif line.strip(): body.append(f"<p>{esc}</p>")
    joined = "\n".join(body)
    joined = re.sub(r"((?:<tr>.*?</tr>\n?)+)", r"<table>\1</table>", joined, flags=re.S)
    joined = re.sub(r"((?:<li>.*?</li>\n?)+)", r"<ul>\1</ul>", joined, flags=re.S)
    page = (f'<!doctype html><html><head><meta charset="utf-8">{FONTS}<style>@page{{size:A4;margin:16mm}} body{{font-family:Inter,Arial,sans-serif;color:#1F2937;font-size:11.5pt;line-height:1.5}}'
            "h1{font-family:'Space Grotesk',Arial;color:#14213D;font-size:20pt;margin:0 0 6pt} h2{font-family:'Space Grotesk',Arial;color:#1F6F7F;font-size:13pt;margin:14pt 0 2pt;break-after:avoid}"
            "table{border-collapse:collapse;margin:6pt 0} td{border-bottom:1px solid #DDD7CA;padding:4pt 8pt} tr:first-child td{background:#E6E1D5;font-weight:600} p{margin:3pt 0}</style></head>"
            f"<body>{joined}</body></html>")
    (WEB / "speaker_guide.html").write_text(page)
    chromium_pdf(WEB / "speaker_guide.html", SLIDES / "speaker_guide.pdf")
    print(f"deck {len(ORDER)} slides, talk {mmss(total)}, {words} words")


if __name__ == "__main__":
    build_deck()
    build_guide()
