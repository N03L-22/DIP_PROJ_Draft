# Individual contributions

The phases were shared: all three members planned the made-up (synthetic) damage models, photographed the plastic sets,
and planned and reviewed the real-data experiments. Each member then owned media from start to finish.

| Member | Owned | Work | Report sections | Slides |
|---|---|---|---|---|
| **Noel Alex Jacob** (2025201085, GitHub `N03L-22`) | data, haze | Collected and curated most datasets (O-HAZE, I-HAZE, Dense-Haze, NH-HAZE, RESIDE, NYU depth, TUB, UIEB, RainDrop) and the data pipeline; haze model, Dark Channel Prior baseline, the three-step haze pipeline and the real-haze experiments; code integration, parallel stage runner, reports | 1, 2, 3, haze parts of 5–6, 10 | 1–8 |
| **Shaik Areesh** (2026909008, GitHub `Areesh66`) | water, glass | Open-sea and milky-water models, tank (TUB) experiments, colour-correction pipeline; raindrop model and experiments; the code clean-up the submitted `main` is built on (branch `lean-cleanup`, merged) | 4, water and raindrop parts of 5–6, 9 | 9–12 |
| **Sri Harshit K** (2024102022, GitHub `azu-dev`) | plastic | The plastic photographs (outdoor half / whole lens, indoor one and two layers) and their evaluation script (`MANUAL/`); alignment and scoring, partial-coverage plastic model, adaptive sharpening, generalisation and theory check | plastic parts of 5, 7, 8 | 13–17 |

**Shared:** the made-up models, the plastic photographs, the real-data experiment plan, the conclusions and the presentation.

**Implementation and AI assistance:** the team chose the data, the pipelines to try, the made-up and real experiments, and
tested every result; Claude Code (Anthropic) implemented most of the code, analyses and text at the team's request. The commit
history records this: Claude is the author of most commits, each member is the author of the commits that are mainly theirs
(Areesh's clean-up branch, Harshit's photographs and their evaluation, Noel's data set-up and real-data runs), and every commit
lists the others as co-authors; Noel's account committed them all, since the sessions ran on his machine.
The session logs are in [`chat_history/`](chat_history/).
