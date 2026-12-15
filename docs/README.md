# Documentation

Reports are generated from the results files, so their numbers match the code.

## Start here

- [CASE_STUDY.md](CASE_STUDY.md): The whole project as one story, for a technical reader
- [RESULTS.md](RESULTS.md): Every published number with its unit and source file
- [RELEASE_NOTES.md](RELEASE_NOTES.md): What version 1.0.0 contains and its known limits

## One report per phase

- [DATASETS.md](DATASETS.md): Phase 0: the three datasets, their licenses, counts and checksums
- [EDA_FINDINGS.md](EDA_FINDINGS.md): Phase 1: camera angles, defect sizes and what they predict
- [REPRODUCTION.md](REPRODUCTION.md): Phase 2: my PatchCore against the paper, category by category
- [BASELINES.md](BASELINES.md): Phase 3: naive baseline and PatchCore on many angles
- [MODEL_SELECTION.md](MODEL_SELECTION.md): Phase 4: the ideas for handling angles, and why none was adopted
- [DECISIONS.md](DECISIONS.md): Phase 5: thresholds, missed defects, human review and cost
- [SIM_TO_REAL.md](SIM_TO_REAL.md): Phase 6: the single test on real photos
- [DEPLOYMENT.md](DEPLOYMENT.md): Phase 7: ONNX export, INT8 check and speed
- [DEMO.md](DEMO.md): Phase 8: the browser demo checked against Python

## Working notes

- [LEARNING_LOG.md](LEARNING_LOG.md): Dated diary of what was done and learned each session
- [PHASE8_CHECKLIST.md](PHASE8_CHECKLIST.md): Phase 8 items that a person has to check
- [PHASE9_CHECKLIST.md](PHASE9_CHECKLIST.md): Release items that a person has to check
- [VIDEO_SCRIPT.md](VIDEO_SCRIPT.md): Captions and talking points for the demo video
- [app_url.txt](app_url.txt): The demo's address, read by the scripts

## Notebooks

Each ends with a table of what was done, why, and what it changed.

- [01_eda.ipynb](../notebooks/01_eda.ipynb): Explore the data: angles, coverage and defect sizes
- [02_reproduce.ipynb](../notebooks/02_reproduce.ipynb): PatchCore explained and compared with the paper
- [03_baselines.ipynb](../notebooks/03_baselines.ipynb): Baselines, the data split and the rules fixed early
- [04_pose.ipynb](../notebooks/04_pose.ipynb): The angle ideas and the decision rule
- [05_trust.ipynb](../notebooks/05_trust.ipynb): Conformal thresholds, human review and what they cost
- [06_sim_to_real.ipynb](../notebooks/06_sim_to_real.ipynb): Why render-trained thresholds fail on real photos
- [07_deployment.ipynb](../notebooks/07_deployment.ipynb): Exporting to ONNX and why INT8 was rejected
- [08_demo.ipynb](../notebooks/08_demo.ipynb): Running and checking the model in a browser
- [09_writeup.ipynb](../notebooks/09_writeup.ipynb): How the write-up is generated, checked and released
