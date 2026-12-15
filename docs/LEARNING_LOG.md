# Learning log

## 2026-11-27 - Phase 0: setup and data

**Concept: data you can trust.** Every later number depends on the exact files we start from. A SHA-256 checksum is a fingerprint of a file: change one byte and it changes completely, so a matching checksum proves the data is byte-for-byte the same as when it was pinned. File counts prove nothing is missing. Same idea as the NASA files in Predictive-Maintenance-OEE.

What we did and why:

- **New repo, package `vdi/`.** Not `inspect/`: Python already has a standard-library module called `inspect`, and a local folder with the same name would hide it and break imports (pytest and torch use it). A test checks the real `inspect` still loads.
- **`.venv` on Python 3.14** with CPU-only PyTorch, torchvision, timm (pretrained vision models), scikit-learn, NumPy, SciPy, Pillow, onnx and onnxruntime (later: model export and in-browser inference), pytest. All ten install on 3.14. `requirements-lock.txt` pins the exact versions so CI and a future rerun get the same libraries.
- **`scripts/download_data.py`.** Downloads the three archives, checks each against `data/checksums.sha256`, unpacks MVTec AD and MAD-Sim, and counts images per class / split / defect type from the archive's file list. Archives from the internet are untrusted, so extraction refuses paths that would escape `data/raw/` (a "path traversal" attack). Google Drive serves big files behind a "can't scan for viruses" page; the script handles that page instead of saving it as if it were the data.
- **MAD-Real kept packed.** It is the final exam (Phase 6). We only read its zip's table of contents to count files and hash the archive; no image was opened. Looking at test data early quietly shapes your choices, which makes the final test optimistic.
- **Two independent counts.** The download script counts from the archive listing; the verifier counts by walking the folders on disk, and for MAD-Real it parses the zip's central directory by hand. If both routes agree, a bug in one is unlikely to be hiding.
- **Published reference.** MVTec AD's paper (Table 1) gives per-class counts and image sizes; they went into `prereg/phase0_expected.json` from the paper, not from our files, and the verifier compares our recount with them.
- **CI.** The datasets are ~8 GB and non-commercial, so CI does not download them. It runs the unit tests and the verifier checks that need no data (checksum file complete, counts consistent, `docs/DATASETS.md` matches the counts, MVTec counts match the paper).

Results: see `docs/DATASETS.md` (generated) and the Phase 0 summary in `CLAUDE.md`.

What the data showed: MVTec AD matches its paper exactly (15 classes, 3,629 / 467 / 1,258). MAD-Sim has 210 good training views per toy and 4,951 defective test images. MAD-Real (file names only) has 490 good real training photos, but only 5 good test photos per toy and one defect type per toy, so the Phase 6 rules must pool toys. The verifier passed 17/17 and failed, as it should, when we planted a missing image and a wrong hash.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Repo, `.gitignore`, `vdi/` package | Clean start; data and weights never enter git; avoid the stdlib `inspect` clash | A folder name can shadow a standard-library module | All code goes in `vdi/`; scripts run as `python -m scripts.x` |
| `.venv` + `requirements-lock.txt` | Same library versions on the laptop, in CI and in a rerun | All ten libraries install on Python 3.14 (torch 2.15.0 CPU) | CI installs CPU torch first, then the lock |
| pytest + GitHub Actions | Catch broken code on every push | The data is too big and licensed to put in CI, so CI checks everything that needs no data | Each phase adds tests and a no-data verifier mode |
| `download_data.py` with checksums | Every later number depends on the exact files | All three links worked; Google Drive needs its confirmation page handled | Re-downloads are checked byte for byte against `data/checksums.sha256` |
| MAD-Real kept packed | Looking at the final test early biases choices | Its file names show 490 good real training photos, 5 good test photos per toy, no Burrs | Phase 6 rules must pool toys and only cover Missing and Stains |
| `docs/DATASETS.md` (generated) + licenses | Credit the authors and state what the data allows | All three are CC BY-NC-SA 4.0; MAD-Sim ships without its own license file | Public demo uses MAD-Sim images with attribution, no brand name |
| `verify_phase0.py` | An independent second count proves the first is right | Archive listing, disk walk, hand-parsed zip index and the paper all agree | Phase 1 can trust the counts; its verifier follows the same pattern |

## 2026-11-30 - Phase 1: explore the data

**Concept: look before you model.** Exploring the data shows why a fixed-angle method will struggle and which defects are hardest, before any model exists. The catch: looking at test images can quietly shape later choices. So the test split was fixed first and only part of it was opened.

What we did and why:

- **Split first, then look.** The guide puts the MAD-Sim test split in Phase 3, but Phase 1 needs test images and masks. We moved the split here: per toy and defect type, 30% selection, 20% calibration, 50% test, from a fixed seed, committed (dfa8914) before any test pixel was read. Phase 1 opened only the selection part.
- **A guard that keeps a log.** Every image goes through `GuardedReader`, which refuses calibration and test images (and MAD-Real) and records each file it opens. "We did not look" becomes something a script can check: 8,636 reads, none forbidden.
- **Definitions before numbers.** `prereg/phase1_plan.json` fixed how each quantity is measured (for example, mask pixels > 127, 64 x 64 grayscale distance), so the numbers cannot be nudged after seeing them.
- **Camera poses.** `transforms.json` holds each training camera's position. Converting it to elevation and azimuth showed one shared grid of 210 cameras with a 40° blind gap. The plot found this; a summary statistic (360/15 = 24°) had hidden it.
- **Nearest training image.** A simple pixel comparison shows test views sit between training views, and good parts look as "far" as defective ones. That is why a smarter, patch-level method is needed.
- **Defect areas from masks.** Defects are tiny (median 0.30% of the image), so image resolution matters. Four masks were empty, a data-quality issue to handle by rule in Phase 3.
- **Findings generated and asserted.** `docs/EDA_FINDINGS.md` is written by code that checks each claim, so a sentence cannot drift away from its number.
- **Second route.** The verifier recomputed everything differently (Pillow instead of torchvision, `math` instead of NumPy, brute-force distances, a different sphere grid) and failed, as it should, on three planted errors.

Problems met: Windows blocked a torch DLL once ("Application Control policy"); a rerun worked. NumPy floats were first written as `np.float64(...)` text; fixed by converting to plain floats.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Split MAD-Sim test images first, read through a guard | Look at test images without spoiling the calibration and test parts | 8,636 reads, none outside train and selection | Phase 3 reuses this split; all later reads go through the guard |
| Pre-register definitions | Numbers cannot be bent after seeing data | It made every number checkable | Phase 3 criteria follow the same pattern |
| Camera poses | Angles are the core problem | One 210-camera grid with a 40° blind gap (azimuth 80-120°) | Check whether PatchCore's false alarms cluster in the gap |
| Nearest training image | How far test views are from training | 1.42x farther than training neighbours; good and defective equally far | B0 is a floor; matching must be patch-level |
| Defect areas | Resolution needed to see defects | Median 0.30%, Stains 0.07%, 5x smaller than MVTec; 4 empty masks | Phase 2 records resolution; Phase 3 rules for empty masks; consider cropping |
| Balance and calibration size | A 1% guarantee needs about 99 defective calibration images | 988 overall, at least 39 per toy | Pooled 1% guarantee; report per defect type |
| Render check | Know what else the model sees | White background, toy fills 18% | Cropping is cheap on renders; real photos differ |
| `verify_phase1.py` | A second route catches bugs | 11/11, planted errors caught | Phase 2's verifier follows the pattern |

## 2026-12-01 - Phase 2: reproduce PatchCore on MVTec AD

**Concept: how PatchCore works.** A network pretrained on ImageNet (WideResNet-50) turns every small patch of a good image into 1,024 numbers. All of them go into a memory bank; a greedy coreset keeps a well-spread 10% so search stays fast. A test patch's score is its distance to the nearest stored vector: far means "never seen anything like this". The heatmap is the patch scores; the image score is the highest one.

**Why reproduce before anything new.** MVTec AD has published PatchCore scores, so it is an answer key. If our code matches it, a later low score on the toys means "angles are hard", not "my code is broken".

What we did and why:

- **Read the paper and the authors' code, then pre-registered.** Targets came from the paper's supplement tables (PatchCore-10%: image AUROC 99.0, pixel AUROC 98.1, PRO 93.5); settings the paper leaves open came from the authors' released command. Targets, settings and the 1-point tolerance were committed (53b2cdf) before any score existed.
- **Wrote it ourselves**: feature extraction (`vdi/features.py`), coreset and scoring (`vdi/patchcore.py`), metrics (`vdi/metrics.py`). Unit tests used hand-worked cases; one of my own hand calculations was wrong (PRO interpolation), the code was right, and the test was corrected.
- **Planted defect.** A plain texture with one bright blob must produce a heatmap peaking on the blob. It did, before any real data was scored.
- **Two categories first.** Bottle and screw matched the paper and their heatmaps sat on the defects, so nothing was changed before the full run.
- **Result: PASS.** Mean image AUROC 99.02 against 99.0; pixel AUROC 98.14 against 98.1; PRO 92.92 against 93.5. No category was more than 2 points off.
- **A PRO puzzle, explained.** Tile's PRO was 5.7 points low. Resizing the masks the way the authors' code does (bilinear, then keeping only pixels exactly 1) shrinks every defect to its interior and raises PRO; with that convention tile is 91.7 and the mean is 93.28. PRO depends on evaluation details, so it is reported with that caveat.
- **Timing, honestly.** The laptop went into standby on battery during the run, which inflated wall-clock times. A second timing pass measured CPU time instead and reproduced every coreset and score exactly: about 71 CPU minutes for all 15 categories.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Copy the paper's targets and settings into `prereg/` first | A tolerance chosen after seeing the score proves nothing | The paper leaves some values open; the authors' code fills them | Phase 3 criteria are written the same way, before any MAD-Sim score |
| Write PatchCore ourselves | Writing it teaches it; matching the paper proves it right | Image AUROC 99.02 vs 99.0 | PatchCore is now the trusted baseline B1 for the toys |
| Hand-worked metric tests and a planted defect | A metric bug would silently shift every later number | My own hand calculation can be wrong; tests must be checked too | Every new metric gets a hand-worked test first |
| Two categories first, heatmaps by eye | Catch a broken pipeline cheaply | Heatmaps sat on defects; one false alarm was a dust speck | No settings changed after seeing scores |
| PRO sensitivity check | Explain the tile gap instead of hiding it | Mask resizing alone moves PRO by up to 10 points | Phase 3 fixes the mask rule in advance and reports PRO with its caveat |
| Timing pass in CPU time | Standby made wall-clock times meaningless | About 71 CPU minutes; coreset time grows with the square of the training set | MAD-Sim (210 views per toy) costs about one MVTec category per toy; keep the laptop plugged in |
| `verify_phase2.py` | A second route catches bugs | Rank-formula AUROC, float64 distances and a threshold-grid PRO agree | Phase 3 reuses the independent AUROC for its baselines |

## 2026-12-03 - Phase 3: baselines on MAD-Sim and pre-registration

**Concept: fix the rules before you see results.** If the metric, the comparison or the pass mark is chosen after seeing scores, any result can be argued for. So every rule for Phases 3-7 went into `prereg/phase3_criteria.json` and was committed (6b6c8ef) before the first toy was scored.

What we did and why:

- **Rules for the rest of the project.** Primary metric (mean over toys of per-toy image AUROC); the four Phase 4 candidates and their small tuning grids; the comparison (paired bootstrap within toys, Holm over four); a practicality limit (2 seconds per image); Phase 5's 1% miss-rate target and 10% review capacity (at an assumed 5% defect mix, labelled as an assumption); the Phase 6 final-test protocol; the Phase 7 INT8 rule.
- **A quick crop check first.** Our 224-pixel centre crop cuts some defects; on the selection split only 22 of 1,478 masks lost pixels, so B1 could stay exactly as reproduced.
- **B0, a naive floor:** 51.6%, no better than guessing. Comparing whole images pixel by pixel measures the viewing angle, not defects.
- **B1, PatchCore as reproduced:** 77.5% (95% interval 74.2 to 80.6), against 99% on MVTec AD. The MAD authors report 78.5%; our gap (-1.0) is inside the 10-point bug limit.
- **Hardest defects:** Burrs (71.4) and Missing (75.8); Stains are easy (90.4). My early read from two toys said Missing was hardest; the full set changed that, and the report text now follows the data.
- **False alarms and the camera gap:** no link (Spearman 0.04). The heatmaps explain why: a good toy at a new angle glows along its whole outline, so the problem is everywhere, not only in the 40-degree gap.
- **A verifier failure, and the fix.** The pixel-metric check failed by 0.26 points. The cause was my storage shortcut: heatmaps saved at half precision (float16) round B0's small difference values into ties. The stored results were right (computed at full precision). The heatmaps were re-saved in float32 (B1 from saved patch scores, B0 rerun with identical scores), and the check was *tightened* to an exact match rather than loosened. Lesson: never loosen a check to make it pass; find out why it fails.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Commit all rules for Phases 3-7 first | Rules chosen after seeing scores prove nothing | It forced concrete numbers (1%, 10%, 5% mix, 2 s) | Phase 4 tunes only inside its grids |
| Crop check | The crop could silently remove defects | 22 of 1,478 masks lose pixels; 1 fully | B1 stays as reproduced; fully cut masks leave pixel metrics |
| B0 naive | Is a smart method needed? | Guessing level | Whole-image comparison is out |
| B1 PatchCore | The method to beat | 77.5% vs 99% on MVTec | Reference for every candidate |
| Sanity check vs the MAD authors | A big gap means a bug | -1.0 points; same toy ranking | Proceed to Phase 4 |
| Per defect type | Means hide hard cases | Burrs and Missing are hard | Report candidates per type |
| False alarms vs the camera gap | Test the Phase 1 idea | No link; whole outlines glow | Fixes must act on patches (C1-C3) |
| `verify_phase3.py` | Second route | It caught my float16 shortcut; fixed by saving float32 and tightening the check | Save evaluation arrays at full precision |

## 2026-12-04 - Getting ready for Phase 4

- **Closed a loose end (post hoc).** Elephant's low pixel AUROC comes only from Missing parts. A Missing mask outlines where the absent piece would have been; for parts that stick out, that is empty white background, which looks normal to PatchCore. Across toys, Missing masks lie a median 57% on background (Elephant 85%), and more background means worse localisation (Spearman -0.47). Labelled post hoc in docs/BASELINES.md: it explains a result, it does not change any rule.
- **DINOv2 weights** (85 MB) downloaded with the user's OK and timed on training views only: 0.15 s per image at 224 px, 0.73 s at 448 px, on one thread.
- **Phase 4 addendum** (`prereg/phase4_addendum.json`), committed before any candidate is scored: exact implementation of C1-C4, how the 2-second rule is measured (a separate timing pass in CPU time), and a compute plan. The estimate is 10-12 CPU hours, mostly C2 (eight rotated copies of every training view); C2's enlarged memory bank is streamed through a temporary file because only about 2 GB of RAM is free.
- **Why an addendum and not a change.** The criteria say later phases may add detail before the data they govern is used. Grids, comparison and decision rule stay exactly as committed in Phase 3.

## 2026-12-04 (later) - Phase 4 started, then paused

- Candidates scored so far on the selection split (mean image AUROC; B1 PatchCore is 77.5): **C3 angle-matched memory** 77.6 / 78.4 / 78.9 for k = 5 / 10 / 20, better on Missing parts (+3) and worse on Stains; **C1 DINOv2 at 224 px** 69.0, because its 16 x 16 grid is too coarse for tiny stains; C1 at 448 px and C2 rotations are partly done. Early C2 results are poor (Gorilla 45.5 and 34.0): the renders are always upright, so rotated copies fill the memory bank with poses that never occur.
- **Lesson: memory, not CPU, set the pace.** C2 scans a 1.3-million-row table 16,464 times; with about 2 GB of RAM free and the laptop on battery, a toy used 17 CPU minutes but took over an hour. Long runs need the charger and closed apps.
- **A Windows bug, fixed:** a memory-mapped temporary file cannot be deleted while any view of it is open; the cleanup now closes every view first.
- Paused at the user's request. Finished toys are saved; the exact resume commands are in CLAUDE.md. No rule changes: every candidate will still be fully scored before the pre-registered comparison.

## 2026-12-05 - Phase 4 continued, paused again

- **C1 (DINOv2) at 448 px is a specialist:** overall 76.3 (PatchCore 77.5), but **87.5 on Burrs against 71.4**, the defect type PatchCore found hardest. It is weaker on Missing parts and Stains. The finer 32 x 32 grid fixed most of the 224-px version's problem with tiny stains (63 -> 78).
- **C3 is best on Missing parts and C1-448 on Burrs**, so the pre-registered combination C4 may get the best of both; it is defined only after C2 finishes.
- **C2 (rotations) is worse than PatchCore on every toy so far.** The renders always stand upright, so rotated copies add poses that never occur.
- **Free repeatability check:** after the first pause, Unicorn's C2 result was recomputed from scratch and came out identical (78.28).
- Paused while the laptop charges; resume commands updated in CLAUDE.md.

## 2026-12-07 - Phase 4 finished: PatchCore is kept

**Concept: why angles break PatchCore.** The memory bank mixes patches from every viewing angle, so a good patch at a new angle can look unusual (false alarm), and a missing part can still look normal patch by patch (miss).

What happened:

- **All four pre-registered ideas were scored on the selection split** (about 16 CPU hours across four days, with three pauses; toys recomputed after a pause came out identical every time).
- **C1 DINOv2 at 448 px:** 76.3 overall, but **87.5 on Burrs** against PatchCore's 71.4. A different backbone sees different things.
- **C2 rotations:** 73.0, significantly worse. The renders always stand upright; rotated copies add poses that never happen and give defects close matches.
- **C3 angle-matched memory:** 78.9, the best point estimate (+1.4), and better on Missing parts as designed, but the 95% interval includes zero and the Holm-adjusted p is 0.33.
- **C4 (C1 + C3):** 77.5. The gains did not add up: it kept DINOv2's Burrs strength but lost C3's Missing gain.
- **Decision by the rule committed in Phase 3: no candidate qualifies, PatchCore stays.** This is a real result, not a failure: "a method wins only if its lower 95% bound beats PatchCore after Holm" is exactly what stops a lucky +1.4 from being called an improvement.
- **Lesson about compute:** memory, sleep and battery set the pace, not the CPU. Plan long runs plugged in with free memory; measure speed in CPU time.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Addendum with implementation details and the timing rule, before any score | The criteria fixed the ideas; details could still bend | Nothing had to be adjusted after seeing results | Phase 5 gets its own addendum before calibration opens |
| C1 DINOv2 (224, 448) | Viewpoint-stable features | Burrs 87.5 vs 71.4; weaker on Stains; 224 px too coarse | Resolution matters as much as the backbone |
| C2 rotation augmentation | Parts turned in the image plane | Significantly worse: augment only with variation the camera can produce | Do not augment beyond real-world variation |
| C3 angle-matched memory | Missing parts hidden by other angles | Best estimate (+1.4), Missing improved, not significant | The idea is promising but unproven on 1,676 images |
| C4 combination | Do gains add up? | No | — |
| Paired bootstrap + Holm + 2 s limit | Four comparisons: control lucky wins; stay deployable | PatchCore kept | Phase 5 calibrates the frozen PatchCore; its test-split comparison (a) has nothing to compare, and any test-split look at C3 would be labelled post hoc |
| Timing pass and freeze | Must run on a CPU and be pinned down | All under 1 s/image; PatchCore 0.61 s | Phases 5-7 must match the frozen checksums |
| `verify_phase4.py` | A second route | 10/10; same winner by independent code | Phase 5 verifier redoes thresholds by a sort-based route |

## 2026-12-08 - Phase 4 completed: breakdown by angle coverage

- The guide asks to break results down by toy, defect type **and angle coverage**; the last one had been deferred. Each selection image's angle coverage is its Phase 1 distance to the nearest training view; images were split into near / middle / far thirds.
- **Detection** of defective images shows no clear dependence on angle for any idea (C2 is worse everywhere).
- **False alarms are where angle matters:** DINOv2 (C1, and C4 which contains it) has fewer false alarms than PatchCore on good parts seen from far-off angles (+7.0, interval +2.2 to +12.1) but more on near views (-6.2); angle-matched memory (C3) is the reverse (+3.6 on middle views, -4.7 on far views). Each idea's gain in one angle range is cancelled by a loss in another, which is why none wins overall.
- **Read with care:** 24 comparisons, no correction, and different toys in each cell (only toys with images of that kind). It is descriptive and was added after the decision, so it cannot change it; it is a lead for future work (for example, choosing the method by how far a view is from the training views), not a finding.
- A new verifier check (V11) recomputes the cut points and all 30 cell values by a second route.

## 2026-12-08 - Phase 5: trust layer

**Concept: two thresholds and a guarantee.** Below the low threshold a part is accepted, above the high threshold rejected, in between a person decides. Conformal risk control sets the low threshold from the calibration split so that, on average, at most 1% of defective parts are accepted, provided new parts resemble the calibration parts.

What we did and why:

- **Rules first, and a correction made in the open.** An addendum fixed every procedure before any calibration image was read. A unit test then showed the pre-registered high-threshold wording ("the smallest value within capacity") always equals the low threshold, so no part would ever reach a human. It was corrected in a separate, dated erratum before any data was read, so the change is visible rather than hidden.
- **One scale for all toys.** Each toy's scores were standardised with held-out good training views (5 folds).
- **Thresholds frozen in a commit before the test split was opened** (low z -5.47, high z -4.00). The coverage simulation gave a mean miss rate of 0.92%, as promised (the guarantee is on the average: 61% of single runs were at or below 1%).
- **The test split, opened once:** 26 of 2,481 defects accepted = 1.05% (exact interval 0.69 to 1.53%): consistent with the 1% guarantee. But it is pooled: one toy (Pheonix) lost 14.5% of its defects, and Stains 2.4%.
- **The price:** to keep misses at 1%, only about 6% of good parts are accepted; 77% of all parts are good parts scrapped, and the review share (12.7%) exceeded the 10% capacity, which has no guarantee. Under the assumed costs, checking every part by hand (1,000 per 1,000 parts) is about 8 times cheaper than the three-way rule (7,892).
- **Lesson:** a statistical guarantee is only as useful as the detector behind it. With about 79% AUROC, the honest recommendation is human inspection; better detection, not cleverer thresholds, is what would make automation pay.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Addendum and erratum before reading calibration images | Exact rules before any score | A unit test caught a rule that could never send a part to a human | Test every rule on toy cases before using it |
| Per-toy normalisation | One pair of thresholds for all toys | Works; held-out banks make good parts' z negative, harmless | Phase 6 uses the same scale on real photos |
| Conformal low threshold | A miss rate a manager can sign off | Mean miss 0.92% in simulation, 1.05% on test | The guarantee is on the average, pooled over toys |
| High threshold within capacity | People are the scarce resource | Capacity exceeded on test (12.7%): no guarantee there | Add a buffer or re-check the band in deployment |
| Test split opened once | The honest check | Guarantee held; worst toy 14.5% | Phase 6 asks whether it survives real photos |
| Cost model, three policies | Turn rates into a decision | All-by-hand is cheapest at this detector quality | Better detection is the lever |
| `verify_phase5.py` | A second route | 10/10 | Phase 6's verifier reuses these routes |

## 2026-12-12 - Phase 6: from renders to real photos

**Concept: sim-to-real transfer.** Renders have perfect lighting and clean backgrounds; real photos have glare, shadows and clutter. A model that has only seen renders may treat those differences as defects. The final test runs the frozen model and the Phase 5 thresholds once, unchanged, on real photos of the 10 toys that have them.

What we did and why:

- **Rules, then the unpack, then the scores, in that order on the record.** An addendum fixed how photos and masks are prepared, which scale and thresholds apply and every metric, before MAD-Real existed on disk. The unpack script refused to run unless the model was frozen, the thresholds unchanged and the archive matched its checksum; it wrote a log that was committed before any photo was scored. The verifier checks this order with git.
- **Primary run (bank from renders):** pooled image AUROC 59.5 (50.5 to 67.8), against 83.8 on renders of the same toys. Every real photo, good or defective, scored above the reject threshold (good photos' median z 5.6, against -2.9 for good renders).
- **The guarantee "held" in a useless way:** 0 of 221 defects were accepted, because nothing was accepted. A line would scrap every part.
- **Reference run (bank from 490 real good photos):** pooled AUROC 62.7. Real training photos do not fix the ranking, so the gap in ranking is mostly that MAD-Real is hard for PatchCore; the gap in thresholds is the render-to-photo shift.
- **Drift check:** a two-sample KS test of good photos against good renders gives D = 1.00 (no overlap at all), p 1e-44. A simple monitor would have warned before the first part was scrapped.
- **Odd case, noted not tested:** Parrot's reference AUROC is 4.3: its 5 good test photos look less like the training photos than the defective ones do, which suggests they were taken differently.
- **Lesson:** a guarantee is a promise about parts that resemble the calibration parts. Change the camera and the promise is void; recalibrate on the real camera and keep a drift monitor running.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Addendum and unpack script before unpacking | The final test only counts if nothing was tuned on it | git log proves the order | Every real-photo claim rests on it |
| Unpack once, logged | One look, on the record | Counts match Phase 0 | MAD-Real is spent as a test set |
| Primary run | Measures what survives a real camera | AUROC 59.5; all photos rejected; scrap 95% | Render thresholds cannot be used on photos |
| Reference run | Separates the camera shift from how hard the photos are | AUROC 62.7: real photos alone do not fix it | Better features or more real data are needed |
| Drift check | Would a monitor have warned? | Yes, at once (D = 1.00) | A score monitor belongs in any deployment |
| `verify_phase6.py` | A second route | 11/11 | Phase 7 (ONNX INT8) is checked against these scores |

### Completing Phase 6 (same day)

A check against the guide and our own rules found three bookkeeping gaps, closed without re-reading any photo:

- **Per defect type**, as the rules promised: from the saved scores. With a bank of real photos, stains are found well (AUROC 92.5) but missing parts score below chance (39.4); with the render bank both are near 60. Each type is a different set of toys, so this is descriptive.
- **The results file** now has the guide's name, `results/phase6_madreal.json`. It was rebuilt from the saved per-image scores and matches the original value for value.
- **The verifier** now also redraws the bootstrap intervals, recomputes the reference-run scaling (and with `--full` refits it), the MAD-Sim comparison column and the per-type table: 15/15.

## 2026-12-13 - Phase 7: fast and small

**Concept: what has to ship.** The inspector is a feature network plus a memory bank searched for nearest neighbours. Both go into one ONNX graph so they run outside Python (and later in a browser). INT8 stores the weights as small integers: about 4 times smaller and faster, but every number is rounded.

What we did and why:

- **Rules first.** The addendum fixed the export, the INT8 settings, the evaluation and the timing protocol before any ONNX file existed. The INT8 rule itself dates from Phase 3.
- **An exact rewrite.** PatchCore's pooling of a 3 x 3 patch (4,608 numbers to 1,024) uses uneven 4.5-wide windows that ONNX cannot express. Working through the window arithmetic, it collapses to 0.9 x (3 x 3 average) + 0.1 x (centre) for layer2 and a pair-of-channels average for layer3. The graph matches PyTorch to 0.00015 (limit 0.001).
- **The rule decided:** INT8 changed 17 of 1,113 calibration decisions (1.53%), over the 1% limit, although its AUROC was slightly higher. The changed parts all sat right next to a threshold. So the float model ships, as pre-registered.
- **Speed (one thread, on battery, a recorded deviation):** PyTorch 647 ms, ONNX float 448 ms, INT8 338 ms per image. Searching the 16,464-vector bank is a big part of the time.
- **Demo:** best, median and worst toys (Sabertooth, Bird, Mallard); the float download is 302 MB, heavy for a web page. That is Phase 8's problem to solve honestly.
- **Lesson:** a smaller model can rank parts just as well and still flip borderline decisions; the decision rule, not AUROC, is what a factory feels.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Addendum before export | Fix the INT8 decision before seeing INT8 | The rule was applied as written | The demo model is chosen by rule |
| Exact export-friendly embedding | ONNX cannot do 4.5-wide pooling | It simplifies to two simple averages | One small, exact graph |
| Scoring in the graph | One file from image to scores | Bank search dominates time | A smaller bank would be a new model |
| INT8 | 4x smaller, faster | 1.53% decisions changed: fails | Float ships; 302 MB demo |
| Timing | What a user waits | 448 ms float, 338 ms INT8 (battery) | Phase 8 measures the browser |
| `verify_phase7.py` | A second route | 9/9; scores reproduce exactly | Phase 8 checks the page against these |

## 2026-12-13 - Phase 8: the browser demo

**Concept: running the model where the user is.** The Phase 7 ONNX graph runs inside the visitor's browser with onnxruntime-web (WebAssembly). The page downloads the model once, checks its fingerprint (SHA-256) and scores images on the device; nothing is uploaded. The risk is that the browser computes something different from Python, so the page is tested against Python.

What we did and why:

- **Plan first.** Hosting, the sample choice, the heatmap maths, the tolerances (0.001) and the five test images were fixed before any page code.
- **Hosting tested, not assumed.** A browser may only download from another site if that site allows it (CORS). GitHub release files do not; Hugging Face does. So the page lives on GitHub Pages and the model files on Hugging Face.
- **Integrity.** Every model file is hashed in the browser and must match the Phase 7 manifest, so a corrupted or swapped file never runs.
- **Same answers.** On the live page, Playwright ran the five fixed images: scores match Python to 0.000003 and heatmaps to 0.00003, same decisions. Every number on the page is generated from the results files and was checked on the live page.
- **What the first live check found.** All five images were rejected, including two good ones. The page was right: to keep misses near 1%, Phase 5's thresholds accept only 5.6% of good parts. The page did not say so; now it does (post hoc, no model change).
- **Phones and slow networks.** First model load 9-13 s on a phone-sized screen over Wi-Fi, 71 s at 20 Mbit/s. Uploaded photos are resized by the browser, not Pillow: scores shift by about 0.17 z, decisions the same on 15/15.
- **Lesson:** a demo can be numerically perfect and still mislead; showing the price of the decision rule matters as much as matching the scores.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Plan before page code | Fix tolerances before any browser score | Applied as written; one post hoc change, labelled | Phase 9 cites the plan |
| Host test | Browsers block cross-site downloads without CORS | GitHub releases fail, Hugging Face works | Files on Hugging Face |
| SHA-256 in the page | Never run a wrong model | Web Crypto does it natively | Safe to cache files |
| JS heatmap | Display steps outside the graph | Matches Python to 3e-5 | One model for both |
| Playwright verifier | Second route on the real page | 11/11; 3e-6 score difference | Page changes re-checked the same way |
| Good-parts note | Good samples showed Reject | Phase 5 accepts only 5.6% of good parts | Honest demo; Phase 9 explains the trade-off |
| Phone and throttled runs | Most visitors use phones | 9-13 s Wi-Fi, 71 s at 20 Mbit/s | Size stated up front |

## 2026-12-15 - Phase 9: the write-up

**Concept: a write-up is a result too.** It can be wrong, out of date or too generous. So it got the same treatment as a model: ten pass marks committed first (`prereg/phase9_scorecard.json`), one source for every number (`writeup/facts.py`), and a check that calculates the numbers again by another route (`scripts/verify_phase9.py`).

What we did and why:

- **Rewrote the promise.** The old README said "robust to angle" and "guaranteed maximum miss rate". The results do not support either, so the new first lines give the price (81.2% of good parts rejected) and the weak real-photo result next to the good news. The verifier now refuses those phrases.
- **Generated documents.** README, case study, results table and release notes come from one renderer. Editing a number by hand fails CI.
- **The second route paid off.** It got 82.3 where the report said 83.8 for the renders. Neither was a mistake: Phase 6 leaves out burrs, because no real photo shows them. But no document said so. Now they do.
- **A gap in the Phase 8 check.** For the 17 toys added to the demo, the random picker chose the same position each time, and that was always a good part. No defective image of those toys had been compared. One per toy was added.
- **Recorded the mistake on purpose.** The demo shows a good part rejected, because an honest demo starts a better conversation than a perfect one.
- **Lesson:** a second route finds not only wrong numbers but also missing explanations.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Scorecard before writing | It is easy to call a write-up finished because it looks finished | Ten checks, including a ban on overclaims | The old first line promised a "guaranteed" miss rate; it was rewritten |
| `writeup/facts.py` | One place for every published number, with its source | 92 facts feed five documents | A changed result updates every document at once |
| Generated README and case study | Hand-typed numbers go stale | The text can stay plain because the numbers are safe | Edit the renderer, never the README |
| Independent verifier | The renderer could be wrong in the same way as the facts file | It recomputes scores from per-image results. It found that the render score of 83.8 leaves out burrs, which no document said | The rule is now stated where the number appears |
| Planted errors | A check that never fails proves nothing | Six deliberate errors, each caught | The verifier can be trusted on real edits |
| Second look at the Phase 8 check | Its claim was about to be published | The added toys had been checked on good parts only | One defective image per toy was added: 22 images now agree |
| Recorded demo | Many readers will not wait for a 167 MB download | The recording shows a good part rejected by mistake | The mistake opens the best interview question |
| README commands in CI | "Run locally" sections are rarely run | CI now types exactly what the README says | A broken instruction fails the build |

## 2026-12-15 - After the release: a moved download link

- **What happened.** Eighteen days after the first download, the MVTec AD link returned "not found". MVTec had moved its files to a new site.
- **What changed.** The script uses the new link from MVTec's official page. The file name and size are the same; the checksum is checked at the next full download. If a link breaks again, the script names the official page and where to save the file.
- **Local data deleted.** The datasets and saved calculations (83 GB) were removed from the laptop. The demo's model files are on Hugging Face, and the checksums stay in the repository.
- **Lesson:** a link is not a backup. A pinned checksum is what lets anyone prove they found the same file elsewhere.
