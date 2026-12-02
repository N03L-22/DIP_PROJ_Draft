# Seeing Through Haze, Water, Glass and Plastic

**CS7.404 Digital Image Processing, IIIT Hyderabad, Monsoon 2026** · Shaik Areesh (2026909008), Noel Alex Jacob (2025201085), Sri Harshit K (2024102022)

Which **classical (non-learning)** image-processing methods restore pictures spoiled by haze, murky water, rain on glass or plastic over
the lens, and can pictures we make by computer predict what happens on real ones? One equation, $I = tJ + A(1-t)$, models all four media;
about 40 methods (the Dark Channel Prior as baseline) are tested on 185 real haze pairs, 120 real tank-water pairs, 58 raindrop pairs and
our own plastic photographs.

## Start here

| What | Where |
|---|---|
| **Report** (main, 11 pages, plain language with the technical details) | `report/main/report.pdf` |
| Journey report (every experiment, including the ones that did not work, 51 pages) | `report/journey/journey.pdf` |
| **Presentation** (19 slides, about 14 minutes; the same deck as a browser page: `slides/web/presentation.html`, rebuilt by `slides/web/build_deck.py`) | `slides/presentation.pdf` |
| Speaker guide (script per slide with timing, three presenters) | `slides/speaker_guide.pdf` |
| **Demo notebook on real pictures** (runs in about a minute, outputs saved) | `notebooks/project_demo.ipynb` with `samples/` |
| Code (models, methods, metrics, experiments) and how to run everything | `code/README.md` |
| Results (CSV tables and figures behind every number) | `results/` |
| Findings F1 to F85 with their evidence, problems and negative results | `log.md` |
| Equations of every medium, spatial and frequency domain | `docs/model-equations.md` |
| Model chat history (AI-assistant sessions) | `chat_history/` |
| **Individual contributions** | `CONTRIBUTIONS.md` (and Section 12 of the report) |

## Results in one table

| Medium | What to do (real pictures) |
|---|---|
| Haze | guided DCP → gray-world → CLAHE: 12.00 → 15.15 dB on 185 pairs; never stop at DCP alone |
| Water | milky tank: do nothing (best method +0.10 dB, DCP −7.2); open-sea colour cast: red compensation → von Kries |
| Raindrops on glass | do nothing: drops replace patches, no global method helps |
| Plastic | whole lens or stacked layers: mild unsharp masking (+0.30, +1.06, +0.84 dB); partial or unknown coverage: our adaptive sharpening (the only step that gains in all four real sets) |

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install numpy scipy scikit-image pillow matplotlib nbconvert ipykernel
.venv/bin/python -m nbconvert --to notebook --execute notebooks/project_demo.ipynb   # the demo on samples/
.venv/bin/python code/tests/test_degrade.py && .venv/bin/python code/tests/test_restore.py  # 21 + 90 checks
```
The full datasets are not in the repository (`data/` is git-ignored; sources in `data/README.md` of a local copy and in the report).
The complete pre-lean code base, with every exploratory experiment, is on the branch `full`.
