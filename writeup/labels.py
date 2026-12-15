"""Plain-English names for the facts in docs/RESULTS.md, and the descriptions in the docs index."""

_IDEAS = (("C1", "DINOv2 features (C1)"), ("C2", "Rotated training views (C2)"), ("C3", "Similar-angle memory (C3)"),
          ("C4", "C1 and C3 combined (C4)"))

LABELS = {
    "toys": "Toy assemblies in MAD-Sim", "train_views": "Good training views",
    "mvtec": "My PatchCore, mean", "mvtec_paper": "PatchCore paper, mean", "mvtec_classes": "Categories",
    "b0": "Naive baseline", "b0_ci": "Naive baseline, interval", "b1": "PatchCore", "b1_ci": "PatchCore, interval",
    "authors": "PatchCore as reported by the dataset's authors", "b1_Burrs": "PatchCore on burrs",
    "b1_Missing": "PatchCore on missing pieces", "b1_Stains": "PatchCore on stains",
    "C1_Burrs": "DINOv2 features on burrs", "C3_Missing": "Similar-angle memory on missing pieces",
    "n_candidates": "Ideas compared with PatchCore",
    "cal_defects": "Defective calibration images", "cal_good": "Good calibration images",
    "min_cal": "Fewest defective images a 1% target allows",
    "test_good": "Good test images", "test_defects": "Defective test images", "test_auroc": "PatchCore",
    "test_auroc_ci": "PatchCore, interval", "alpha": "Target for missed defects", "misses": "Defective parts accepted",
    "miss": "Miss rate", "miss_ci": "Miss rate, interval", "worst_toy_miss": "Miss rate of the worst toy (Pheonix, the dataset's spelling)",
    "good_accept": "Good parts accepted", "good_reject": "Good parts rejected", "review": "Parts sent to a person",
    "capacity": "Planned review capacity",
    "cost_miss": "Cost of a missed defect", "cost_scrap_good": "Cost of a scrapped good part", "cost_review": "Cost of one review",
    "mix": "Defect share", "cost1000_three_way": "Accept / person / reject",
    "cost1000_three_way_ci": "Accept / person / reject, interval", "cost1000_single_threshold": "One threshold, no person",
    "cost1000_single_threshold_ci": "One threshold, no person, interval", "cost1000_human_all": "A person checks every part",
    "real_toys": "Toys with real photos", "real_good": "Good photos", "real_defects": "Defective photos",
    "render": "Renders of the same toys, without burrs (no photo shows them)", "render_ci": "Renders, interval", "real": "Real photos", "real_ci": "Real photos, interval",
    "real_reject": "Good photos rejected", "real_defect_reject": "Defective photos rejected", "real_misses": "Defective photos accepted",
    "real_bank": "Real photos, memory built from real photos", "real_bank_ci": "Same, interval",
    "ks": "Drift between good renders and good photos",
    "int8_changed": "Decisions changed by INT8", "int8_count": "Decisions changed by INT8, count", "int8_limit": "Limit set in advance",
    "onnx_diff": "ONNX against PyTorch", "ms_torch": "PyTorch", "ms_float": "ONNX, full precision (shipped)", "ms_int8": "ONNX, INT8",
    "mb_float": "Network, full precision", "mb_int8": "Network, INT8",
    "mb_first": "Network and one toy's memory", "demo_images": "Images checked, page against Python", "demo_same": "Same decision",
    "demo_diff": "Page against Python", "demo_phone_s": "Phone-sized screen, fast connection", "demo_slow_s": "Slow connection"}
for _c, _n in _IDEAS:
    LABELS.update({_c: _n, f"{_c}_ci": f"{_n}, interval", f"{_c}_diff": f"{_n}, difference from PatchCore",
                   f"{_c}_diff_ci": f"{_n}, difference, interval", f"{_c}_holm": f"{_n}, Holm-adjusted p"})

GROUPS = (
    ("Data", ("toys", "train_views")),
    ("Reproducing PatchCore on MVTec AD", ("mvtec", "mvtec_paper", "mvtec_classes")),
    ("Baselines on MAD-Sim (selection images)", ("b0", "b0_ci", "b1", "b1_ci", "authors", "b1_Burrs", "b1_Missing", "b1_Stains")),
    ("Ideas for handling angles (selection images)",
     ("n_candidates",) + tuple(f"{c}{s}" for c, _ in _IDEAS for s in ("", "_ci", "_diff", "_diff_ci", "_holm")) + ("C1_Burrs", "C3_Missing")),
    ("Decisions (test images, opened once)",
     ("cal_defects", "cal_good", "min_cal", "test_good", "test_defects", "test_auroc", "test_auroc_ci", "alpha", "misses", "miss", "miss_ci",
      "worst_toy_miss", "good_accept", "good_reject", "review", "capacity")),
    ("Cost per 1,000 parts (assumed costs)",
     ("cost_miss", "cost_scrap_good", "cost_review", "mix", "cost1000_three_way", "cost1000_three_way_ci", "cost1000_single_threshold",
      "cost1000_single_threshold_ci", "cost1000_human_all")),
    ("Real photos (MAD-Real, opened once)",
     ("real_toys", "real_good", "real_defects", "render", "render_ci", "real", "real_ci", "real_reject", "real_defect_reject",
      "real_misses", "real_bank", "real_bank_ci", "ks")),
    ("Deployment", ("int8_changed", "int8_count", "int8_limit", "onnx_diff", "ms_torch", "ms_float", "ms_int8", "mb_float", "mb_int8")),
    ("Browser demo", ("mb_first", "demo_images", "demo_same", "demo_diff", "demo_phone_s", "demo_slow_s")))

DOCS = (
    ("Start here", (("CASE_STUDY.md", "The whole project as one story, for a technical reader"),
                    ("RESULTS.md", "Every published number with its unit and source file"),
                    ("RELEASE_NOTES.md", "What version 1.0.0 contains and its known limits"))),
    ("One report per phase", (
        ("DATASETS.md", "Phase 0: the three datasets, their licenses, counts and checksums"),
        ("EDA_FINDINGS.md", "Phase 1: camera angles, defect sizes and what they predict"),
        ("REPRODUCTION.md", "Phase 2: my PatchCore against the paper, category by category"),
        ("BASELINES.md", "Phase 3: naive baseline and PatchCore on many angles"),
        ("MODEL_SELECTION.md", "Phase 4: the ideas for handling angles, and why none was adopted"),
        ("DECISIONS.md", "Phase 5: thresholds, missed defects, human review and cost"),
        ("SIM_TO_REAL.md", "Phase 6: the single test on real photos"),
        ("DEPLOYMENT.md", "Phase 7: ONNX export, INT8 check and speed"),
        ("DEMO.md", "Phase 8: the browser demo checked against Python"))),
    ("Working notes", (
        ("LEARNING_LOG.md", "Dated diary of what was done and learned each session"),
        ("PHASE8_CHECKLIST.md", "Phase 8 items that a person has to check"),
        ("PHASE9_CHECKLIST.md", "Release items that a person has to check"),
        ("VIDEO_SCRIPT.md", "Captions and talking points for the demo video"),
        ("app_url.txt", "The demo's address, read by the scripts"))))

NOTEBOOKS = (
    ("01_eda.ipynb", "Explore the data: angles, coverage and defect sizes"),
    ("02_reproduce.ipynb", "PatchCore explained and compared with the paper"),
    ("03_baselines.ipynb", "Baselines, the data split and the rules fixed early"),
    ("04_pose.ipynb", "The angle ideas and the decision rule"),
    ("05_trust.ipynb", "Conformal thresholds, human review and what they cost"),
    ("06_sim_to_real.ipynb", "Why render-trained thresholds fail on real photos"),
    ("07_deployment.ipynb", "Exporting to ONNX and why INT8 was rejected"),
    ("08_demo.ipynb", "Running and checking the model in a browser"),
    ("09_writeup.ipynb", "How the write-up is generated, checked and released"))
