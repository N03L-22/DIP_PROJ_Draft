# Presentation brief for Claude on the web

## Directions (paste this file into claude.ai and ask: "Build this slide deck")

- Make a **16:9 slide deck, 20 slides, for a 15-minute talk by three presenters**. Do **not** write who presents which slide on any slide.
- Style: clean academic. Headings in Space Grotesk, text in Inter. Palette: navy `#14213D`, warm off-white `#F6F4EF`, teal `#1F6F7F` for "ours / good", orange `#B4581A` for DCP and the literature, violet `#5B4B9A` for comparisons. The cover, the "ceiling" slide and the closing slide are dark (navy); the rest are light.
- One idea per slide. Draw the charts as **horizontal bar charts** from the numbers given (a zero line where values can be negative). Every number below is measured; do not change or round them differently.
- Attach these figures (from the project folder) when uploading and place them where a slide says **[figure: name]**:
  - `report/main/figures/plastic_photos_small.jpg`
  - `report/main/figures/pipeline_haze.jpg`
  - `report/main/figures/pipeline_water.jpg`
  - `report/main/figures/plastic_full_example.jpg`
  - `results/figures/plastic_layers_examples.jpg`
  - `report/main/figures/agreement.png`
  - `results/figures/plastic_generalisation.png`
- Put the text under "Notes" into the speaker notes of each slide.
- Sections: Part 1 = slides 1–6 (problem and method), Part 2 = slides 7–12 (what works), Part 3 = slides 13–18 (approximations against theory and the literature), Close = slides 19–20. Each part is about 5 minutes.

---

## 1. Cover (dark)
- Eyebrow: CS7.404 Digital Image Processing · Project · IIIT Hyderabad, Monsoon 2026
- Title: **Seeing Through Haze, Water, Glass and Plastic**
- Subtitle: Which classical methods restore visibility, and can made-up pictures predict real ones?
- Shaik Areesh (2026909008) · Noel Alex Jacob (2025201085) · Sri Harshit K (2024102022)
- Code: github.com/N03L-22/DIP_PROJ_Draft

## 2. The question
**Can first-course image tools undo haze, murky water, rain on glass and plastic over the lens?**
Three cards:
- *Classical only*: contrast, histograms, filters, deblurring, white balance. No machine learning, no learned depth.
- *One baseline*: the Dark Channel Prior (He, Sun and Tang, 2011), written from scratch.
- *A second question*: made-up pictures have an exact answer. Do they rank the methods the way real photographs do?

Footer line: a hazy photo is grey and flat; rain-spotted glass gives blurry blobs; underwater turns blue-green; plastic softens and clouds.
Notes: frame the two questions.

## 3. One equation behind all four media
**I = t·J + A·(1 − t); restoring means J = (I − A)/t + A**
(J clean scene, I the picture, t share of light that gets through, A the glow the medium adds; Koschmieder, Narasimhan and Nayar.)

| Medium | What it does to light | Difference from plain haze |
|---|---|---|
| Haze | t = e^(−βd) falls with distance; bright grey glow | the base case |
| Water | a different t per colour (red dies first); dark blue-green glow | per-colour t; a real tank is milky, like fog |
| Glass | raindrops replace small patches of the scene | patches, not a smooth veil |
| Plastic | dims, tints and blurs: t·κ·(h∗J) + A(1 − t) | the blur; often covers only part of the lens |

Statement: **The catch: t and A are unknown. Every method has to guess them from the spoiled picture alone.**

## 4. How we tested it
Two rows of four boxes (flow left to right, then the second row):
Model the damage → Make pictures (made-up + real pairs) → Toolbox (DCP + ~40 methods) → Score (PSNR, SSIM, colour error, as gain over doing nothing)
Every method on every medium → Same ranking on made-up and real? → Look inside (order, steps, theory limits) → Fill the gaps (our own plastic photographs)
Dashed loop box: when made-up and real pictures disagreed, we changed the made-up model and tested again.
Notes: +1 dB PSNR is a small visible gain; negative gain means worse than leaving the picture alone.

## 5. The pictures
- Made up: NYU indoor rooms with measured depth (24, later 90 scenes), four damage models, three strengths; exact answer known.
- Real with a clean twin: haze (O-HAZE, I-HAZE, Dense-Haze, NH-HAZE) 185 pairs; water (TUB milky tank) 120 pairs; raindrops (RainDrop) 58 pairs; plastic: our own, 8 outdoor scenes (half / whole lens) + 4 sheets indoors (1 and 2 layers).
- [figure: plastic_photos_small.jpg] caption: no plastic · half the lens · the whole lens; hand-held, aligned with SIFT + RANSAC before scoring.

## 6. The toolbox: about 40 methods in five families
Tone and contrast (stretch, histogram equalisation/specification, CLAHE, gamma) · Colour (gray-world, white-patch, von Kries, red-channel compensation) · Veil removal (DCP plain/guided/underwater, flat-field, Tarel) · Deblur and sharpen (Wiener, Richardson–Lucy, CLS, unsharp mask) · Combined (Retinex, pyramid fusion, chains of 2–5 steps).
Card "DCP in one line": in a clear outdoor picture almost every patch has a pixel dark in one colour; haze lifts it, so t ≈ 1 − min over patch and colour of I/A.

## 7. What works (real pictures)
**Only haze is clearly repairable; DCP fails wherever its assumption fails.**
Bar chart, gain over doing nothing in dB (two bars per medium: best single method, DCP):

| Medium | Best method | DCP |
|---|---|---|
| Haze, 185 | +2.76 (fusion after DCP) | +1.58 |
| Tank water, 120 | +0.10 (red compensation) | −7.22 |
| Raindrops, 58 | −0.11 | −9.53 |
| Plastic, half lens, 8 | −0.27 | −4.33 |
| Plastic, whole lens, 8 | +0.30 (unsharp) | −3.02 |

## 8. Haze: three steps, then stop (185 real pairs)
Bars, mean PSNR: hazy 12.00 → + guided DCP 13.75 → + gray-world 14.27 → + CLAHE 15.15; best of 7 possible 4th steps 15.14 (−0.01).
[figure: pipeline_haze.jpg] caption: hazy · dark channel · transmission · DCP · DCP then CLAHE · fusion · local-glow subtraction · clear.
Line: DCP alone leaves a dark picture with a blue cast; the contrast step brings the brightness back.

## 9. Water and raindrops: what works on made-up pictures fails on real ones
[figure: pipeline_water.jpg]
- Water: open-sea model crowned colour correction (+2.5 dB). The real tank is milky scattering, like fog: best method +0.10 dB, DCP −7.2 dB.
- Raindrops: drops replace patches; every global step loses 1.3 to 3.5 dB; tile by tile is worse (up to −9 dB).
- Raindrops need inpainting, outside a classical global toolbox.

## 10. Plastic, our outdoor photographs (8 scenes)
**Half the lens covered: only our adaptive sharpening beats doing nothing.**
[figure: plastic_full_example.jpg] caption: whole lens: shot · unsharp mask · best local repair · reference.
- Half lens: none of 23 existing methods beats doing nothing; leave-one-scene-out picks "nothing" every time.
- Why: a deblur strong enough for the smeared half over-sharpens the crisp half (1.53 × the reference's detail).
- Our adaptive sharpening (boost fine detail by crisp detail ÷ local detail, at most 3×): **+0.25 dB, better on 6 of 8 scenes**.
- Whole lens: mild unsharp masking, SSIM +0.068 on 8 of 8.

## 11. Plastic, new indoor photographs (4 sheets, 1 or 2 layers)
**More layers, more smear: the same two steps still help.**
[figure: plastic_layers_examples.jpg] caption: shot · best existing method · adaptive sharpening (ours) · aligned reference.
Four number cards (dB over doing nothing): unsharp, 1 layer **+1.06** (3/3) · unsharp, 2 layers **+0.84** (2/2) · adaptive sharpening, 1 layer **+0.23** (3/3) · adaptive sharpening, 2 layers **+0.15** (2/2).
Small print: 5 of 7 shots aligned; two were too smeared for SIFT (one 2-layer shot was aligned through its 1-layer shot).

## 12. The pipeline for each medium: never more than three steps

| Medium | Steps, mean PSNR before → after (dB) | Steps |
|---|---|---|
| Haze, real | guided DCP → gray-world → CLAHE: 12.00 → 15.15 | 3 |
| Water, made-up sea | red compensation → von Kries: 14.08 → 16.82 | 2 |
| Water, real tank | red compensation, then stop: 18.72 → 18.82 | 1 |
| Raindrops, real | keep the photo: 24.02; every step loses | 0 |
| Plastic, part covered | adaptive sharpening (ours): 20.20 → 20.45 | 1 |
| Plastic, whole lens or layers | unsharp mask: 18.28 → 18.58; 1 layer +1.06; 2 layers +0.84 | 1 |

Two lines: order matters more than settings (up to 3.1 dB; tuning gains only 0.1–0.5). Why so few steps: blur + per-colour affine map compose into one map; a 4th/5th step never helped.

## 13. DCP's prior holds on only about half of each clear picture
Bars, % of pixels whose dark channel is below 0.1 (25/255), clear pictures, 15×15 patch as in the paper: **He et al. 2011: 90** (orange) · NH-Haze 62.4 · NYU indoor 58.8 · I-HAZE 51.0 · O-HAZE 45.7 · Dense-Haze 40.7 · Raindrop pane 40.7 (20 pictures each).
Text: expected about 90%; measured 41–62%, mean dark channel 0.12–0.19. So DCP over-estimates haze on bright or colourful scenes, and the next step must restore brightness: why DCP then CLAHE beats DCP alone.

## 14. On made-up pictures theory is exact; real damage needs refinement
Line: spectral ratio R(f) = share of detail kept at frequency f. Theory: haze × t at every f; water × t per colour; plastic × t·e^(−2π²σ²f²); stacked media multiply.

| Check | Predicted | Measured | Verdict |
|---|---|---|---|
| Uniform haze, made-up | 0.301 | 0.301 | exact |
| Water, three colours, made-up | 0.259 · 0.592 · 0.799 | the same | exact |
| Haze with depth, made-up | 0.47 → 0.553 refined | 0.561 | error 0.103 → 0.029 |
| Raindrops, made-up | 0.727 → 0.812 refined | 0.913 | error 0.176 → 0.097 |
| Real haze, 185 pairs: t two ways | spectral t | spatial t | r = +0.79 |
| Haze glow A on real pairs | 0.92 first preset | 0.61 to 0.69 | recalibrated |

## 15. Plastic: does the model generalise to both real scenarios?
**The mild model ranks methods right everywhere; real sheets keep an unscattered share.**
[figure: plastic_generalisation.png] (left: measured R(f) with uniform and partial theory; middle: two layers vs theory R₁²; right: rank agreement grid)
Three cards:
- A floor in R(f): a single Gaussian blur misses it; adding an unscattered share cuts the error about 40% in all four cases (share 0.69 half, 0.37 whole, 0.22 one layer, 0.12 two layers).
- Stacking R₂ = R₁²: holds for sheet type 2 (error 0.016; blur 0.90 vs 0.92 px predicted), fails for type 4 (0.135).
- Ranking: mild preset vs real +0.77 half, +0.86 whole, +0.82 one layer, +0.75 two layers; the medium preset is wrong everywhere (−0.26 to −0.04).

## 16. Can made-up pictures stand in for real ones? Only where the model captures the mechanism
[figure: agreement.png]
- Raindrops +0.85 once the model became droplets only.
- Haze +0.30 to +0.57; +0.81 on the same scene (calibration matched statistics, not ranking).
- Water +0.32 open sea, +0.45 milky.
- Plastic +0.77 at the mild preset, **−0.26** at medium: earlier "stretch wins" results described the model, not plastic.

## 17. On real pictures the limit is the model, not the inverse
Left bar chart, ours minus the published method (dB, re-implemented, same pictures): Haze vs DCP+CLAHE +0.54 · Haze vs Narla 2025 +0.34 · Sea vs Ancuti 2018 +0.80 · Tank vs Ancuti 2018 −0.82 · Half lens vs Ye and Ma +0.21 · Whole lens vs Ye and Ma −0.16.
Right paired bars, theoretically better inverse gain (made-up vs real): Haze 3 steps +0.68 / −0.05 · Haze 1 step +1.11 / +0.32 · Plastic part +1.38 / −3.03 · Plastic whole +0.33 / −0.41.

## 18. How far from the best possible? (dark)
**13 to 26 dB separate our best chains from the true inverse.**
Bars (PSNR dB, made-up pictures where t and A are known): Haze true inverse 30.9 vs our best 13.5 · Water 46.1 vs 18.0 · Plastic 30.8 vs 17.2.
Text: the ceiling formula is exact where the damage is affine (water predicted 45.9, measured 46.1 dB). The inverse multiplies every glow error by 1/t; in 6 of 18 heavy hazes half the pixels have t < 0.0055. **The limit is estimating t and A, not the number of steps.**

## 19. Conclusions

| Medium | Recommendation (real pictures first) |
|---|---|
| Haze | DCP, then a contrast step (CLAHE), or fusion after DCP. Never stop at DCP alone. |
| Water | Milky tank: do nothing, never DCP. Open-sea colour cast: red compensation, then von Kries. |
| Raindrops | Do nothing: global methods and tiles cannot help; it needs inpainting. |
| Plastic | Whole lens or stacked layers: mild unsharp masking. Partial or unknown coverage: our adaptive sharpening. |

- Made-up pictures predict real rankings only where the model captures the mechanism.
- Theory is exact on made-up pictures; real plastic needs an unscattered share, and DCP's prior holds on about half of each picture.
- Next: more plastic scenes and sheets, recalibrated plastic presets, own captures of glass and stacked media.

## 20. Thank you (dark)
Questions? · Code, result tables and the log of findings: github.com/N03L-22/DIP_PROJ_Draft
