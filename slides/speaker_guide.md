# Speaker guide: Seeing Through Haze, Water, Glass and Plastic

**Total: 9:48 for 17 slides, 937 spoken words.** At a typical Indian-English presenting pace of about 120 to 130 words a minute the words take about 7 minutes; the rest of the 9:48 is for pointing at pictures, pauses and slide changes. The script uses short sentences and everyday words; say it in your own words rather than reading it.

**The slot is strictly 10 minutes;** this script runs 9:48, leaving a small margin for slide changes. Each member presents the work they own; the slides themselves do not say who presents what.

| Part | Slides | Topic | Time |
|---|---|---|---|
| Noel Alex Jacob (data, haze) | 1 to 8 | title, contributions, problem, motivation, background, comparison with the DCP paper, haze | 4:23 |
| Shaik Areesh (water, glass) | 9 to 12 | overall result, water, raindrops, the pipelines | 2:45 |
| Sri Harshit K (plastic) | 13 to 17 | plastic, layers, generalisation, conclusions | 2:40 |

**Tips.** Speak to the picture: point at before, after and reference. Say numbers once, slowly ("twelve to fifteen decibels"). PSNR: higher is better, +1 dB is a small visible gain. If time runs short, shorten the background slides (5 and 6), not the results.

## Slide 1 · Seeing Through Haze, Water, Glass and Plastic  
*Noel Alex Jacob · 0:00 to 0:08 (8 s, 12 words)*

Good morning. Our project is: seeing through haze, water, glass and plastic.

## Slide 2 · Shared phases, one owner per medium  
*Noel Alex Jacob · 0:08 to 0:43 (35 s, 61 words)*

First, who did what. All three of us planned the synthetic models together, took the plastic photos together, and planned the real experiments together. Then each of us owned media end to end. Noel collected most datasets and did haze. Areesh did water and raindrops, and cleaned up the code. Harshit did plastic: the photos, their evaluation, and our adaptive sharpening.

## Slide 3 · Undo what stands in front of the camera  
*Noel Alex Jacob · 0:43 to 1:18 (35 s, 62 words)*

The problem. A photo is spoiled by something in front of the camera: fog, muddy water, rain on a window, or a plastic sheet. Given just one such photo, can we restore it using only classical image processing, no deep learning, and which method suits which medium? And second: do computer-made test pictures rank the methods the same way real photos do?

## Slide 4 · Why this problem matters  
*Noel Alex Jacob · 1:18 to 1:48 (30 s, 57 words)*

Why does it matter? Cars, drones and CCTV must see in fog and rain. Underwater inspection works in murky water. Everyday cameras sit behind dirty or scratched plastic. Classical methods are cheap, need no training data, and are explainable. And most methods are only tested on synthetic pictures, so we wanted to check if that is trustworthy.

## Slide 5 · I = t·J + A·(1 − t), and restoring means J = (I − A)/t + A  
*Noel Alex Jacob · 1:48 to 2:28 (40 s, 83 words)*

One equation covers all four media. The picture we see is part of the clean scene, t times J, plus some glow from the medium, A times one minus t. For haze, t falls with distance. For water, each colour has its own t, and red disappears first. Raindrops hide small patches. Plastic also blurs. If we knew t and A we could simply reverse it. The real difficulty is that t and A are unknown and must be guessed from one photo.

## Slide 6 · The baseline, the scores and the data  
*Noel Alex Jacob · 2:28 to 3:03 (35 s, 69 words)*

A few definitions. DCP, the dark channel prior, is our baseline: in clear photos most patches have a very dark pixel, so haze shows up as a lifted dark channel. We score with PSNR in decibels, higher is better, and SSIM for structure, always compared with doing nothing. We use made-up pairs where the answer is exact, and real pairs, and we compare their rankings with a rank correlation.

## Slide 7 · Where our results differ from the published ones  
*Noel Alex Jacob · 3:03 to 3:43 (40 s, 87 words)*

Now, how do we compare with the original papers? On the left, the DCP paper says about ninety percent of pixels in clear outdoor photos are dark. On our clear photos it is only forty to sixty percent, so DCP sees fog that is not there; that is why it needs a brightness step after it. On the right, our pipelines against published ones on the same pictures: better on real haze, on sea water and on half-covered plastic, worse on the milky tank and whole-lens plastic.

## Slide 8 · Haze: the one medium we can clearly repair  
*Noel Alex Jacob · 3:43 to 4:23 (40 s, 53 words)*

Haze, which I worked on: a real foggy photo, our result, and the clean photo. Three steps: DCP removes the fog, gray-world removes the blue cast, CLAHE brings back contrast. Over 185 pairs this goes from 12 to 15.15 decibels, and a fourth step never helps. Now Areesh will show the other media.

## Slide 9 · Only haze is clearly repairable; DCP often hurts  
*Shaik Areesh · 4:23 to 5:08 (45 s, 60 words)*

Thank you. Here are the results on real photos for all four media, averaged over every pair. Right of the line is better than doing nothing, left is worse. Only haze is clearly repairable. For tank water, raindrops and half-covered plastic, nothing beats leaving the photo alone. And DCP, in orange, loses three to ten decibels wherever its assumption fails.

## Slide 10 · Water: fixed when made up, not when real  
*Shaik Areesh · 5:08 to 5:53 (45 s, 70 words)*

Water, which I worked on. Our computer-made sea water is fixed nicely by colour correction, plus 2.7 decibels. But the real tank is milky: it scatters light like fog. There the best method gains only 0.1 decibel, and DCP makes it clearly worse. Our first water model was the wrong kind of water, so we built a milky-water model; it gave the same verdict and matched the real ranking better.

## Slide 11 · Raindrops: every global filter makes it worse  
*Shaik Areesh · 5:53 to 6:23 (30 s, 42 words)*

Raindrops hide the scene behind them: each drop works like a tiny lens and shows a blurred copy of something else. A filter cannot invent what is hidden, so every step loses one to three decibels. Keep the photo as it is.

## Slide 12 · Never more than three steps  
*Shaik Areesh · 6:23 to 7:08 (45 s, 52 words)*

So, the practical answer of the project: the steps for each medium, with the score after every step. Green means stop here, red makes it worse, violet is our own operation. Never more than three steps, and the order of the steps matters more than their settings. Harshit will now cover plastic.

## Slide 13 · Half-covered lens: only our sharpening helps  
*Sri Harshit K · 7:08 to 7:48 (40 s, 56 words)*

Thank you. Plastic over half the lens: one side blurred, one side sharp. Normal sharpening ruins the sharp side, so none of 23 methods beat doing nothing. Our adaptive sharpening adds back only the detail each place lost. It is the only step that helps: plus 0.25 decibels on average, better on six of eight scenes.

## Slide 14 · Whole lens or two layers: unsharp mask works  
*Sri Harshit K · 7:48 to 8:23 (35 s, 54 words)*

When the whole lens is covered, the blur is the same everywhere, so plain unsharp masking works. Our new indoor photos with one and two layers show the same: plus 1.06 and 0.84 decibels. Two of the seven layer shots were too blurred to align, so we left them out rather than force them.

## Slide 15 · Plastic model: right ranking, one missing term  
*Sri Harshit K · 8:23 to 9:08 (45 s, 57 words)*

Does our plastic model generalise to both kinds of photos? At mild strength it ranks the methods almost like all four real sets, 0.75 to 0.86. Theory says two sheets should square the effect: this held for one sheet type, not the other. And real plastic always lets some light through unblurred, which our model is missing.

## Slide 16 · What to do, medium by medium  
*Sri Harshit K · 9:08 to 9:43 (35 s, 54 words)*

To conclude: for haze, DCP then a contrast step. For milky water and raindrops, leave the photo alone. For plastic, gentle unsharp masking, or our adaptive sharpening when only part is covered. Synthetic pictures help only when they copy the real mechanism, and the real limit is guessing t and A from one photo.

## Slide 17 · Thank you  
*Sri Harshit K · 9:43 to 9:48 (5 s, 8 words)*

Thank you. We are happy to take questions.

## Likely questions, short answers
- **Why no deep learning?** The course is about classical tools; the question is how far they go, and where they stop.
- **Why is PSNR low even after repair?** The clean photo was taken separately; exposure and moving leaves differ. We compare methods on the same picture, and also use SSIM and alignment-tolerant scores.
- **Why does DCP fail on water?** It takes the brightest pixels as the water colour and assumes dark pixels exist; milky water breaks both.
- **Is adaptive sharpening new?** It is a variant of blurriness-guided unsharp masking (Ye and Ma 2018); ours sets the target from the sharp part of the same picture, which only exists with partial coverage.
- **How sure are the plastic results?** 8 scenes and 5 layer pairs from one phone: the direction is consistent, the exact dB are uncertain (we report standard errors and a leave-one-scene-out check).
