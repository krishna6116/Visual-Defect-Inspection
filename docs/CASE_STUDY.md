# Case study: an inspector that only ever sees good parts

*Krishnakumar Balasundaram · [live demo](https://krishna6116.github.io/Visual-Defect-Inspection/) · [code](https://github.com/krishna6116/Visual-Defect-Inspection) · [all results](RESULTS.md)*

## In short

I built a visual inspector that learns from good parts only and tested it under conditions closer to a real line: many angles, decisions with consequences, and real photos. It missed 1.05% of defects for a target of 1%, but only by rejecting 81.2% of good parts, and its thresholds did not survive the move from renders to photos. The useful result is knowing where and why it fails, because every rule was fixed before the data was opened.

## The problem

On a production line, good parts are everywhere and defects are rare and varied. Anomaly detection fits that: learn what good looks like, then flag what does not. On the standard benchmark, MVTec AD, this is close to solved. But there each part is photographed from a fixed position. I wanted to know what happens when it is not.

## Step 1: earn the right to compare

PatchCore turns each small patch of an image into a list of numbers using a pretrained network, remembers the patches of good parts, and scores a new patch by its distance to the closest remembered one. I wrote it from the paper and its published settings, and fixed a tolerance first. Mean image AUROC over 15 categories: 99.02, against 99.0 in the paper. Without this step, a low score later could simply have been a bug.

## Step 2: what many angles do

MAD-Sim has 20 toy assemblies, each with 210 good training views. PatchCore falls to 77.5 (74.2 to 80.6). The dataset's authors report 78.5 for their own run, so the drop is not specific to my code.

Two things can go wrong. A good patch seen from a new angle can be far from everything in memory, which raises a false alarm. And a part with a piece missing can still look normal patch by patch, because some other angle had a similar patch. By defect type, stains are found well (90.4), missing pieces (75.8) and burrs (71.4) are not.

## Step 3: four ideas, no winner

I wrote down the candidates, the metric and the decision rule before scoring any of them:

| Method | Image AUROC (95% interval) | Difference from PatchCore (95% interval) | Holm-adjusted p |
|---|---|---|---|
| Naive: difference from the most similar good image | 51.6 (47.0 to 56.1) | | |
| **PatchCore (kept)** | **77.5** (74.2 to 80.6) | reference | |
| DINOv2 features instead of WideResNet-50 (C1) | 76.3 (73.4 to 79.2) | -1.1 (-4.3 to +2.0) | 1.00 |
| Memory also holds rotated training views (C2) | 73.0 (69.6 to 76.2) | -4.5 (-6.5 to -2.5) | 1.00 |
| Compare only with training views from a similar angle (C3) | 78.9 (75.8 to 81.8) | +1.4 (-0.6 to +3.3) | 0.33 |
| C1 and C3 combined (C4) | 77.5 (74.7 to 80.4) | +0.1 (-3.2 to +3.4) | 1.00 |

![Each candidate against PatchCore, with intervals](figures/phase4/candidates.png)

Some ideas helped a particular defect. DINOv2 features raised burrs from 71.4 to 87.5, and comparing with similar angles raised missing pieces from 75.8 to 78.9. Both lost ground elsewhere. The best candidate was ahead by +1.4 points with an interval of -0.6 to +3.3. It would have been easy to call that an improvement. The rule said no, so PatchCore stayed.

## Step 4: from a score to a decision

A score is not a decision. Two thresholds split parts into accept, send to a person, and reject. The low one matters most, because a defective part below it gets shipped. I set it with conformal risk control on 988 defective calibration images, a method that keeps the average miss rate at or below a chosen level as long as new parts resemble the calibration parts. The level was 1%.

Then I opened the test images, once:

- **Detection:** 78.9 image AUROC (76.4 to 81.4).
- **Missed defects:** 26 of 2,481, or 1.05% (95% interval 0.69% to 1.53%). That is slightly above the 1% target and consistent with it.
- **Good parts:** only 5.6% accepted and 81.2% rejected.
- **Human review:** 12.7% of parts, over the 10% capacity. Only 125 good calibration images were available to set that threshold.

I priced it with assumed costs (a missed defect 100, a scrapped good part 10, one review 1) at an assumed 5% defect share:

| Policy | Cost per 1,000 parts (95% interval) |
|---|---|
| Accept / person / reject (this project) | 7,892 (7,516 to 8,284) |
| One threshold, no person | 9,016 (8,754 to 9,249) |
| A person checks every part | 1,000 |

The rule beats a single threshold, but checking every part by hand is far cheaper. A guarantee does not make a weak detector useful; it moves the errors from the customer to the scrap bin.

## Step 5: real photos

The last test used 50 good and 221 defective real photos of 10 of the toys. The model and thresholds were frozen and the protocol was committed before the archive was unpacked.

| | Renders, same toys | Real photos |
|---|---|---|
| Pooled image AUROC (95% interval) | 83.8 (80.8 to 86.7) | 59.5 (50.5 to 67.8) |

No real photo shows burrs, so burrs are left out of the render score as well.

Every photo, good or defective, scored above the reject threshold. No defect was missed, but only because nothing was accepted.

![Score shift from renders to real photos](figures/phase6/score_shift.png)

The photos look unusual to a memory that holds only renders, whether or not the part is defective. A drift check on good parts separated photos from renders completely (Kolmogorov-Smirnov D = 1.00), so a simple monitor would have raised the alarm. Rebuilding the memory from real good photos gave 62.7 (55.2 to 69.3). That overlaps the first result, so the move from renders to photos explains the broken thresholds but not the weak ranking.

## Step 6: shipping it

The whole inspector, network and nearest-patch search, became one ONNX file.

| Version | Network file | Time per image (one thread, laptop on battery) |
|---|---|---|
| PyTorch | | 647 ms |
| ONNX, full precision (shipped) | 99.4 MB | 448 ms |
| ONNX, INT8 | 25.3 MB | 338 ms |

INT8 was smaller and faster, but it changed 17 of 1,113 decisions (1.53%). My limit was 1%, set before any export, so the full-precision model shipped.

The demo runs that file on the visitor's own device: no server and no upload. On 39 checked images the page and Python agreed on every decision, with scores at most 0.000011 apart.

## What I would do with a factory's own camera

1. **Collect good images from the real line first,** across shifts and lighting, and build the memory from those.
2. **Fix the angle where possible.** The same method is near perfect on fixed views, so a simple fixture may be worth more than a better model.
3. **Calibrate on real defects,** and count them first. A 1% target needs at least 99 defective examples.
4. **Start beside the inspectors,** ranking parts for attention instead of rejecting them.
5. **Monitor the scores of good parts** from day one and recalibrate when they drift.

## Limitations

- **It rejects most good parts.** Keeping missed defects near 1% with this detector means 81.2% of good parts are rejected. The ranking underneath the thresholds is not good enough yet.
- **It learned from computer renders only.** On real photos of the same toys the thresholds do not transfer. A real line would need its own good images and a fresh calibration.
- **The real-photo test set is small:** 50 good and 221 defective photos, so its interval is wide.
- **The miss-rate target is pooled over all toys,** not promised for each one: 14.5% of the defects of one toy (Pheonix) were accepted. It is an average, and it assumes new parts look like the calibration parts.
- **Human review went over capacity:** 12.7% of parts on the test images against a planned 10%. Only the miss rate has a statistical guarantee.
- **Costs and the 5% defect share are assumptions,** not factory data, and reviewers are assumed to be always right.
- **The datasets are non-commercial** (CC BY-NC-SA 4.0), so this is a study project, not a product or a certified inspection system.

## What I learned

- Reproducing a published number first is what makes every later comparison believable.
- A rule written in advance matters most when a result is tempting but not quite good enough.
- A statistical guarantee is only as useful as the model under it, and only lasts while new data looks like the calibration data.
