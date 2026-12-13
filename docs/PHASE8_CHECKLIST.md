# Phase 8 checklist (manual items)

Automated checks: `python -m scripts.verify_phase8` (see `docs/DEMO.md`). These items need a person.

## Author's phone check

Open https://krishna6116.github.io/Visual-Defect-Inspection/ on a phone (Wi-Fi recommended: about 170 MB on first load).

- [ ] The page fits the screen without sideways scrolling.
- [ ] "Load model" for Sabertooth finishes (progress bar moves, status says "Ready").
- [ ] A defective sample shows a red heatmap, a score, z and a decision badge.
- [ ] A good sample gives a result too.
- [ ] Reloading the page and loading the same toy is fast (files come from the browser cache).
- [ ] Optional: upload a photo from the camera roll; a result appears (expect "reject": the model was trained on renders).

Phone model and browser: ______  First load time: ______  Time per image: ______

## Publishing (done)

- [x] Model files on Hugging Face, uploaded by the author's account (`Krishnakumar6/visual-defect-inspection-demo`, commit cef9eee); SHA-256 headers match the Phase 7 manifest.
- [x] GitHub Pages switched on (workflow `.github/workflows/pages.yml` publishes `web/`).
