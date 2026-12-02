# Speaker guide: Seeing Through Haze, Water, Glass and Plastic

**Total: 14:00 for 19 slides, 1365 spoken words.** At a typical Indian-English presenting pace of about 120 to 130 words a minute the words take about 11 minutes; the rest of the 14:00 is for pointing at pictures, pauses and slide changes. The script uses short sentences and everyday words; say it in your own words rather than reading it.

Three parts, about equal. The slides do not say who presents what; agree on it with the table below.

| Part | Slides | Topic | Time |
|---|---|---|---|
| Presenter 1 | 1 to 6 | the problem, the equation, how we tested, data, overall result | 4:10 |
| Presenter 2 | 7 to 12 | each medium with before/after pictures, and the pipelines | 4:55 |
| Presenter 3 | 13 to 19 | our approximations against the literature and theory, conclusions | 4:55 |

**Tips.** Speak to the picture: point at before, after and reference. Say numbers once, slowly ("twelve to fifteen decibels"). PSNR: higher is better, +1 dB is a small visible gain. If time runs short, shorten slides 14 and 16, not the medium slides.

## Slide 1 · Seeing Through Haze, Water, Glass and Plastic  
*Presenter 1 · 0:00 to 0:15 (15 s, 18 words)*

Good morning everyone. We are presenting our Digital Image Processing project: seeing through haze, water, glass and plastic.

## Slide 2 · Can first-course image tools undo haze, murky water, rain on glass and plastic over the lens?  
*Presenter 1 · 0:15 to 0:55 (40 s, 91 words)*

So, the question is simple. When a photo is spoiled by fog, by muddy water, by rain on a window, or by a plastic sheet in front of the camera, can we fix it using only the tools we learnt in this course? That means contrast stretching, histograms, filters, deblurring and white balance. No deep learning. Our baseline is the Dark Channel Prior, the standard haze removal method. And there is a second question: if we create spoiled pictures on the computer, do they tell us the truth about real photos?

## Slide 3 · I = t·J + A·(1 − t), and restoring means J = (I − A)/t + A  
*Presenter 1 · 0:55 to 1:50 (55 s, 109 words)*

All four media follow one simple equation. The picture we see, I, is part of the clean scene, t times J, plus some glow from the medium, A times one minus t. t is how much light gets through, A is the colour of the fog or water. For haze, t falls with distance. For water, each colour has its own t, and red disappears first. Drops on glass hide small patches. Plastic also adds blur. If we knew t and A, we could just reverse the equation. The real problem is that t and A are unknown, and every method has to guess them from one single photo.

## Slide 4 · Model the damage, try every method, check on real photographs  
*Presenter 1 · 1:50 to 2:40 (50 s, 91 words)*

This is how we worked. First, we wrote a model of the damage for each medium. Then we made pictures, both on the computer, where we know the exact answer, and real photo pairs. We built about forty repair methods and scored every method on every medium, using PSNR and SSIM, always compared with doing nothing. Then we checked whether the computer pictures rank the methods in the same order as the real ones. Whenever the two disagreed, we went back and corrected our model. That loop drove the whole project.

## Slide 5 · Made-up pairs for control, real pairs for the verdict  
*Presenter 1 · 2:40 to 3:20 (40 s, 66 words)*

For real data we used public sets with a clean twin of every spoiled photo: 185 haze pairs, 120 tank water pairs where milk is added step by step, and 58 raindrop pairs. For plastic, no public data exists, so we photographed it ourselves: eight outdoor scenes with the sheet over half or the whole lens, and later an indoor set with one and two layers.

## Slide 6 · Only haze is clearly repairable; DCP fails wherever its assumption fails  
*Presenter 1 · 3:20 to 4:10 (50 s, 73 words)*

Here is the overall result on real pictures. Bars to the right mean better than doing nothing, bars to the left mean worse. Only haze is clearly repairable: the best method gains nearly 2.8 decibels. For tank water, raindrops and half-covered plastic, nothing beats simply leaving the photo alone. And the orange bars show DCP: it loses three to ten decibels wherever its assumption fails. Now my teammate will go through each medium.

## Slide 7 · Haze: the one medium we can clearly repair  
*Presenter 2 · 4:10 to 5:10 (60 s, 97 words)*

Thank you. Let us start with haze. On the left is a real foggy photo, in the middle our result, and on the right the clean photo of the same scene. Our pipeline has three steps. First DCP estimates how thick the fog is at every pixel and removes it. But DCP leaves the picture dark with a blue cast, so second, gray-world white balance fixes the colour, and third, CLAHE brings back the contrast. Over all 185 pairs this goes from 12 to 15.15 decibels. We also tried a fourth step: none of seven options helped.

## Slide 8 · Water: fixed when made up, not when real  
*Presenter 2 · 5:10 to 6:05 (55 s, 81 words)*

Now water. Our computer-made sea water has a blue-green cast, and the top row shows that colour correction fixes it very well, plus 2.7 decibels. But the real tank in the bottom row is different. Milk does not just change the colour, it scatters light, exactly like fog. So the colour fixes do nothing, the best method gains only 0.1 decibel, and DCP makes it clearly worse, minus 7 decibels. Lesson: our first water model was the wrong kind of water.

## Slide 9 · Raindrops: every global filter makes it worse  
*Presenter 2 · 6:05 to 6:40 (35 s, 55 words)*

Raindrops on glass are even simpler to explain. Each drop works like a tiny lens and hides the patch behind it. A filter cannot invent what is hidden. Every method we tried lost between 1.3 and 3.5 decibels, and working tile by tile was even worse. So for raindrops, keep the photo as it is.

## Slide 10 · Half the lens covered: our adaptive sharpening is the only step that helps  
*Presenter 2 · 6:40 to 7:35 (55 s, 91 words)*

Plastic was the hardest case. When the sheet covers only half the lens, one side is blurred and the other side is still sharp. Normal sharpening strong enough for the blurred side over-sharpens the sharp side. So none of the 23 existing methods beat doing nothing. From this we designed our own adaptive sharpening: it measures how much detail each place lost, compared with the sharp part, and adds back only that much. It is the only step that helped, plus 0.25 decibels on average, better on six of eight scenes.

## Slide 11 · Whole lens or stacked sheets: plain unsharp masking works  
*Presenter 2 · 7:35 to 8:20 (45 s, 63 words)*

When the plastic covers the whole lens, the blur is the same everywhere. Then plain unsharp masking works well, as you can see in both examples. We also tested a new indoor set with one and two layers of sheet. A second layer roughly doubles the blur, but the same step still helps: plus 1.06 decibels with one layer and 0.84 with two.

## Slide 12 · Never more than three steps  
*Presenter 2 · 8:20 to 9:05 (45 s, 86 words)*

This slide is the practical answer of our project. For each medium, the steps to apply, with the score after every step. Green is where to stop, red is a step that makes it worse, and violet is our own operation. Haze needs three steps, sea water two, the tank one, raindrops zero, and plastic one. Never more than three. We also found that the order of the steps matters more than their settings. Now my teammate will compare our approximations with theory and the literature.

## Slide 13 · DCP’s prior holds on only about half of each clear picture  
*Presenter 3 · 9:05 to 9:50 (45 s, 73 words)*

Thank you. First, we checked the key assumption from the literature. He and others, in 2011, reported that in clear outdoor photos about 90 percent of pixels have a dark channel below 0.1. On our clear photos it is only 41 to 62 percent. So DCP sees fog that is not really there and darkens the picture. This explains why DCP alone is not enough and why the brightness step after it helps.

## Slide 14 · On made-up pictures theory is exact; real damage needs refinement  
*Presenter 3 · 9:50 to 10:35 (45 s, 70 words)*

Next, theory. Looking at the frequencies of a picture, our equations predict exactly how much detail survives: haze multiplies every frequency by t, water does it per colour, plastic removes fine detail first. On computer-made pictures the predictions match the measurements exactly. For haze with depth and for raindrops, we needed a refined formula. On 185 real haze pairs, two different ways of estimating t agree well, with correlation 0.79.

## Slide 15 · The mild model ranks methods right everywhere; real sheets keep an unscattered share  
*Presenter 3 · 10:35 to 11:30 (55 s, 88 words)*

We also asked: does our plastic model work for both kinds of photos, half-covered and layered? Three checks. First, the frequency curve: real plastic never loses all the fine detail. Part of the light passes through the sheet without blur, and our model does not have that term. Second, theory says two identical sheets should square the effect. This held for one sheet type and not for the other. Third, at mild strength our model ranks the methods almost like all four real sets, between 0.75 and 0.86.

## Slide 16 · Only where the model captures the mechanism  
*Presenter 3 · 11:30 to 12:15 (45 s, 64 words)*

So, can computer-made pictures replace real ones? Only when they copy the real mechanism. Once our raindrop model became droplets only, the ranking matched real photos very well, 0.85. For haze it is only fair, and on the same scene very good. For plastic, the mild model agrees, but the medium one gives the opposite order. So results on computer-made pictures alone can mislead.

## Slide 17 · 13 to 26 dB separate our best chains from the true inverse  
*Presenter 3 · 12:15 to 13:00 (45 s, 73 words)*

How far are we from the best possible? On computer-made pictures, where t and A are known, the perfect inverse reaches 31 to 46 decibels, but our best chains reach only 13 to 18. Our pipelines are still slightly better than the published ones on real haze, and even mathematically better inverses help only on computer-made pictures. So the limit is guessing t and A from one photo, not the number of steps.

## Slide 18 · What to do, medium by medium  
*Presenter 3 · 13:00 to 13:50 (50 s, 67 words)*

To conclude. For haze, use DCP and then a contrast step. For milky water, do nothing, and never DCP. For raindrops, do nothing; it needs inpainting. For plastic, unsharp masking when the whole lens is covered, and our adaptive sharpening when only part is covered. Computer-made pictures help only when they copy the real mechanism. Next, we would like more plastic scenes and our own glass captures.

## Slide 19 · Thank you  
*Presenter 3 · 13:50 to 14:00 (10 s, 9 words)*

Thank you. We are happy to take your questions.

## Likely questions, short answers
- **Why no deep learning?** The course is about classical tools; the question is how far they go, and where they stop.
- **Why is PSNR low even after repair?** The clean photo was taken separately; exposure and moving leaves differ. We compare methods on the same picture, and also use SSIM and alignment-tolerant scores.
- **Why does DCP fail on water?** It takes the brightest pixels as the water colour and assumes dark pixels exist; milky water breaks both.
- **Is adaptive sharpening new?** It is a variant of blurriness-guided unsharp masking (Ye and Ma 2018); ours sets the target from the sharp part of the same picture, which only exists with partial coverage.
- **How sure are the plastic results?** 8 scenes and 5 layer pairs from one phone: the direction is consistent, the exact dB are uncertain (we report standard errors and a leave-one-scene-out check).
