# Demo video

A captioned screen recording of the live page, about 90 seconds and silent. Made by `scripts/record_demo.py`, saved to `data/phase9/demo.webm` (not committed) and attached to the GitHub release. The captions take their numbers from the page's own data.

## What it shows

1. The problem: many images of good parts, very few of defects.
2. Choosing a toy. The model downloads once and runs on the device.
3. A part with a missing piece: the heatmap, the ring and a reject.
4. A good part of the same toy, rejected by mistake, and why that happens often.
5. A good part of another toy, accepted.
6. A part the model is unsure about, sent to a person.
7. How it was built, the results, and the fall on real photos.

## If you present it live

- Load one toy before the meeting. The first load is large; the browser keeps it afterwards.
- Show the mistake on purpose. It leads to the best question: why not just loosen the threshold?
- Short answer to that: the two kinds of error trade against each other. Loosening it ships more defects. Only a better detector, a fixed camera angle or real calibration images improves both.
