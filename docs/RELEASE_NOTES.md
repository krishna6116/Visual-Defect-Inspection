# Visual Defect Inspection v1.0.0

First release: a visual inspector trained on good parts only, tested across angles and on real photos, with a [browser demo](https://krishna6116.github.io/Visual-Defect-Inspection/).

## What is in it

- **PatchCore reproduced:** 99.02 mean image AUROC on MVTec AD (paper 99.0).
- **4 pre-registered ideas for handling angles:** none beat PatchCore (77.5 on 20 multi-angle toys) after Holm correction, so it was kept.
- **Accept / send to a person / reject decisions:** 1.05% of defective test parts missed for a target of 1%, while 81.2% of good parts were rejected.
- **One test on real photos:** 59.5 image AUROC against 83.8 on renders of the same toys; every photo was rejected.
- **Browser demo of all 20 toys:** the full-precision model on the visitor's device. INT8 changed 1.53% of decisions (limit 1%) and was not shipped.
- **An independent verification script for every phase.**

## Known limitations

- **It rejects most good parts.** Keeping missed defects near 1% with this detector means 81.2% of good parts are rejected. The ranking underneath the thresholds is not good enough yet.
- **It learned from computer renders only.** On real photos of the same toys the thresholds do not transfer. A real line would need its own good images and a fresh calibration.
- **The real-photo test set is small:** 50 good and 221 defective photos, so its interval is wide.
- **The miss-rate target is pooled over all toys,** not promised for each one: 14.5% of the defects of one toy (Pheonix) were accepted. It is an average, and it assumes new parts look like the calibration parts.
- **Human review went over capacity:** 12.7% of parts on the test images against a planned 10%. Only the miss rate has a statistical guarantee.
- **Costs and the 5% defect share are assumptions,** not factory data, and reviewers are assumed to be always right.
- **The datasets are non-commercial** (CC BY-NC-SA 4.0), so this is a study project, not a product or a certified inspection system.

## Files

- `demo.webm`: a captioned screen recording of the live demo, about 90 seconds, no sound.
- Model files are on [Hugging Face](https://huggingface.co/Krishnakumar6/visual-defect-inspection-demo), not in this release.

Code is MIT. Sample images and model files are derived from MAD-Sim and stay under CC BY-NC-SA 4.0.
