# Aerial vehicle detection: test task

## Note from the author

In order to achive needed in this task performance and cover all requested task parts with the most possible effectiness Anthropic's Claude was widely used to automate processes like clips framing or Label Stidio - YOLO labels migration as well as during investigation of approaches for frames pre-labeling with the model (the last one kept the main focus as manual labeling is a mandatory part which can't be even hafly accomplished mannually in 4 hours). Claude also drafted this README with every statement being reviewed afterwards. The only fully handwritted text is the note you are reading now. I did enjoy it though.

## Summary

**The detector is not usable yet. This is what fit into about 8 hours.**

- **Done:** a full pipeline from raw video to scored detector: frame extraction,
  pre-labeling with YOLO11x + SAHI, automatic label checks, motion proposals for
  the tiny cars YOLO misses, review in Label Studio with edit counts (Rule 2),
  a 403k-parameter detector (Rule 5), and scoring by distance band on two eval
  clips (Rule 4).
- **Labels:** all 356 eval frames were reviewed and corrected (1,394 boxes, 35% drawn
  by hand), but only 29 of 277 training frames, the ones with the most suspected
  errors.
- **Results:** two runs, one on the 29 reviewed frames and one adding 183 frames
  with unreviewed pre-labels. At 0–200 m the first finds 2% of vehicles and the
  second 51%, with about 8 false alarms per frame. At 200–400 m both find under
  10%, at 90–98% precision.
- **Why:** too few reviewed training frames, and those few miss the large, close
  vehicles of the eval clip. Unreviewed pre-labels help at close range, where the
  pre-labeler is good, and hurt at far range, where it misses most cars.
- **Next:** review clips B and C (close range) and more of clip A (far range), then
  retrain. The pipeline is ready for that; the missing piece is labeling time.

## How to run

Needs Python 3.12 and ffmpeg. The videos are not in the repo (about 290 MB): download
each from its Pexels page in the largest size and save it under exactly this name
(the clip name sets every frame and label file name):

| File | Pexels page |
|---|---|
| `videos/training/train_A_highway_interchange_8968356.mp4` | pexels.com/video/8968356 |
| `videos/training/train_B_rural_highway_5382494.mp4` | pexels.com/video/5382494 |
| `videos/training/train_C_simple_highway_8457857.mp4` | pexels.com/video/8457857 |
| `videos/training/train_D_urban_intersection_3405804.mp4` | pexels.com/video/3405804 |
| `videos/evaluation/eval_city_highway_13722965.mp4` | pexels.com/video/32179597 (file `13722965_2160_3840_30fps.mp4`) |
| `videos/evaluation/eval_cloverleaf_4167183.mp4` | pexels.com/video/4167183 (file `4167183-hd_1920_1080_30fps.mp4`) |

Then extract the frames (about 1.2 GB; this also rewrites `data/frames/manifest.csv`
identically):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/extract_frames.py
```

Score the included weights and redraw the demo (no training needed):

```bash
.venv/bin/python scripts/evaluate.py --model models/labels_29f.pt
.venv/bin/python scripts/evaluate.py --model models/mixed_29f.pt
.venv/bin/python scripts/demo.py --runs labels_29f mixed_29f
```

Retrain both runs (54 min and 2.5 h on an M1):

```bash
.venv/bin/python scripts/build_dataset.py
.venv/bin/python scripts/train.py --name labels_29f
.venv/bin/python scripts/build_dataset.py --labels mixed
.venv/bin/python scripts/train.py --data data/dataset/mixed/data.yaml --epochs 50 --name mixed_29f
```

Labeling steps. Their outputs are included, so the steps above do not need them.
`prelabel.py` writes `data/labels_raw/` (YOLO11x + SAHI, about 80 min);
`check_labels.py` and `motion_proposals.py` write the review aids to `data/review/`.
Review was done in Label Studio, whose setup scripts are not included;
`ls_export.py` read its database to write `data/labels_final/` and the edit counts.

```bash
.venv/bin/python scripts/prelabel.py
.venv/bin/python scripts/check_labels.py
.venv/bin/python scripts/motion_proposals.py
```

## 1. Data

| Role | Scene | Pexels id | Resolution | Length | Frames used |
|---|---|---|---|---|---|
| train A | highway interchange, far | 8968356 | 1920×1080 | 19.2 s | 58 (3 fps) |
| train B | rural highway, angled | 5382494 | 3840×2160 | 31.3 s | 94 (3 fps) |
| train C | highway, close | 8457857 | 3840×2160 | 16.9 s | 51 (3 fps) |
| train D | urban intersection | 3405804 | 3840×2160 | 24.5 s | 74 (3 fps) |
| eval 1 | city road, low altitude | 32179597 | 2160×3840 portrait | 30.6 s | 306 (10 fps) |
| eval 2 | cloverleaf interchange, high | 4167183 | 1920×1080 | 24.9 s | 50 (2 fps) |

- **Two eval clips.**
  In addition to proposed video for evalution I've found a clip for 200-400 m band evaluation, according to Rule 4 from the task description. Eval 1 has 1–3 cars at a time, about 370 px long (≈ 30 m), so it has nothing in 200–400 m. Eval 2 was added for that band: 12–15 cars per frame, 18–25 px long (≈ 230–330 m). It was chosen only by
  how large and how many the vehicles look, never by how a model does on it (Rule 1)!
- **Framing (`scripts/extract_frames.py`).** Frames at full resolution: far cars
  are 10–20 px, and halving the resolution would empty the far band. Training clips
  at 3 fps. Eval 1 at 10 fps, so time to first detection has 0.1 s resolution;
  eval 2 at 2 fps, because the camera hovers and neighbouring frames barely differ.
  `manifest.csv` stores each frame's source index and timestamp.

  Near-duplicate removal was tried and turned off: on clip A, where the camera is nearly still, it
  dropped 43 of 58 frames although the cars had moved.

## 2. Labels

The labels are made by a model and corrected by me (Rule 2). The work went
into making the model's suggestions good enough that review means accepting and
fixing boxes rather than drawing them, which allowed me to review and adjust all evaluation frames in apprx. 2 hours.

### Pre-labeling: what was tried

| Approach | Result |
|---|---|
| **YOLO11x (COCO) with SAHI tiling** (`prelabel.py`): 640 px tiles at native resolution + one full-frame pass; car, motorcycle, bus, truck → `vehicle`; confidence 0.15 | Good on close and mid-range vehicles (clip C median score 0.83). Weak on tiny top-down cars: in clip A it found 12 per frame where review found 44; in eval 2, none. 583 frames in 76 min on the M1. |
| Smaller tiles (320, 256 px) to upscale small cars | Worse on clip A (7 and 10 boxes vs 15). The model fails on the viewing angle, not the pixel count. |
| SAHI merge: GREEDYNMM (v1) vs **NMS by intersection-over-smaller (v2)** | GREEDYNMM joined rows of cars in clip D into one box; NMS keeps one box per car. Compared on 5 frames, then all frames re-labelled. |
| **Automatic checks** (`check_labels.py`): isolated box, odd size for its image row, static box; frames aligned by homography (ORB + RANSAC) | 2,681 flags. They set the review order; a person decides. In random samples, about 1 in 3 flagged boxes was a real error (cones, rooftops, merged boxes). |
| **Track-gap proposals**: a box in frames t−1 and t+1 but not t | 115 boxes proposed. |
| **Motion proposals** (`motion_proposals.py`), see below | 2,867 boxes proposed; on clip A, 71% of the final boxes came from them. |
| Re-running YOLO11x on 2× crops of motion blobs, to filter them | Kept 2 of 44 real cars. These are exactly the objects YOLO already missed. Dropped. |
| **Relative-motion filter** on clip D's proposals: optical flow inside the blob must exceed the flow around it by 2 px | On 72 hand-checked proposals: kept 40 of 44 real, 4 of 28 false (rooftops and trees moving by parallax). D: 1,866 → 775 proposals. Not used on A, where it dropped real fast-moving tiny cars. |

Rule 3 allows COCO weights, and COCO has the four vehicle classes. Besides, the 500k limit applies to the shipped detector, not to the
labeler, so the largest YOLO11 (57M parameters) was used offline. SAHI supports it
directly, it runs on the Mac's GPU, and it outputs YOLO format, the same family as
the small detector. 

Open-vocabulary detectors (OWLv2, Grounding DINO) were not
benchmarked: slower per tile, and without ground truth there was nothing to
compare them on.

**Motion proposals.** The cars move while the camera is nearly still, so frame
differences show them however small. Approach: for each frame t takes the source frames
0.2 s before and after, aligns both onto t with a homography, and keeps pixels that
differ from *both* (so only the car's position at t remains). Keeps blobs of
vehicle size and shape, not touching the border and not already inside a YOLO box.
Proposals enter Label Studio as boxes at score 0.05 marked "PROPOSAL: motion".
It was not used used on clips B, C and eval 1, whose camera moves too much. Stopped cars make no proposal,
so I had to add them.

### Review (Label Studio) and edit counts

Train and eval are separate Label Studio projects, so eval labels cannot leak into
training. Frames were reviewed in order of a priority score (flags + proposals per
frame), so the frames with the most suspected errors come first. Label Studio was
chosen over CVAT because it installs with pip, and CVAT's box interpolation helps
little on 3 fps samples.

`scripts/ls_export.py` reads Label Studio's database read-only and compares each
submitted annotation with the prediction it started from. Boxes are matched by
region id, then IoU ≥ 0.5: *kept* if IoU ≥ 0.98, else *fixed*; unmatched
suggestions were *removed*; unmatched final boxes were *added* by hand (just to report of what was done manually).

| Clip | Frames | YOLO kept | YOLO fixed | YOLO removed | Proposals accepted | Proposals fixed | Proposals rejected | Added by hand | Final boxes |
|---|---|---|---|---|---|---|---|---|---|
| A | 18 | 203 | 10 | 6 | 474 | 84 | 33 | 16 | 787 |
| B | 1 | 7 | 0 | 1 | 1 | 0 | 0 | 2 | 10 |
| C | 2 | 17 | 4 | 8 | 0 | 0 | 0 | 0 | 21 |
| D | 8 | 140 | 45 | 25 | 62 | 40 | 267 | 293 | 580 |
| **Train** | **29** | **367** | **59** | **40** | **537** | **124** | **300** | **311** | **1,398** |
| eval 1 | 306 | 318 | 177 | 5 | 7 | 9 | 0 | 356 | 867 |
| eval 2 | 50 | 0 | 0 | 0 | 42 | 358 | 5 | 127 | 527 |
| **Eval** | **356** | **318** | **177** | **5** | **49** | **367** | **5** | **483** | **1,394** |

- **Training:** I only had time to review 29 of 277 frames, the highest-priority ones. Of
  1,398 boxes, 311 (22%) were drawn by hand. In clip A, 71% came from motion
  proposals and only 2% were drawn. All 267 rejected proposals in D come from
  frames reviewed before the relative-motion filter existed. Most boxes added in D
  are scooters. They were placed very closely one to another so evventually it was the hardest task for model pre-labeling.
- **Eval ground truth:** all 356 eval frames were reviewed.
  As can be seen on the table, of 1,394 boxes, 483 (35%) were drawn by hand and 544 (39%) corrected; 367 (26%)
  were accepted unchanged. In eval 2 every box started as a motion proposal or was
  drawn: YOLO found none. Almost every proposal needed its box adjusted (motion
  blobs are rough outlines), and stopped cars were added by hand.
- Scooters and motorcycles count as `vehicle` (a COCO vehicle class; clip D is full
  of them). Their distance is overestimated by the car-length formula.

## 3. Training

**Model (`models/cfg/vehicle_p34.yaml`): 403,170 parameters**. YOLO11
layers with outputs at stride 8 and 16 only:

| Variant | Parameters |
|---|---|
| YOLO11n (width 0.25, outputs P3–P5) | 2,590,035 |
| width 0.125, P3–P5 | 810,451 |
| **width 0.25, channels capped at 256, P3–P4 (chosen)** | **403,170** |

Narrowing alone stops paying off around 800k, because the detection head keeps at
least 64 channels per level; dropping a whole level saves more. The stride-32 level
(for large objects) is dropped, and the early layers keep YOLO11n's width, which
matters most for small objects. Layers 0–3 have YOLO11n's exact shapes and start
from its COCO weights (Rule 3).

**Data (`scripts/build_dataset.py`):** training clips only, reviewed frames only.
640×640 tiles at native resolution (stride 512), because shrinking a 4K frame to
640 px would turn 20 px cars into 3 px dots. Validation is the last 20% of each
training clip, with a 1 s gap before it. The checkpoint and the confidence
threshold are chosen on it, never on eval (Rule 1).

**Run `labels_29f`:** the 29 reviewed frames (26 train, 3 val; 317 tiles, 2,154
boxes). Ultralytics defaults plus vertical flips (the views are top-down), batch
16, 150 epochs, 54 min on a MacBook Air M1. Validation mAP@0.5 0.64, best at epoch
115; it rose little after epoch 100.

**Run `mixed_29f`:** the same plus the 183 unreviewed training frames with their
YOLO11x pre-labels (`build_dataset.py --labels mixed`): 3,119 tiles, 8,218 boxes.
Validation stays on the reviewed frames only. 50 epochs (about 3 min each), 149 min;
validation mAP@0.5 0.61, best at epoch 48.

## 4. Eval setup

**Distance from box size:** `d = f × 4.5 m / L`, with L = the box's long side in
pixels and f = (frame long side / 2) / tan(36.5°), assuming a 73° field of view
across the long side (typical for DJI-class drones; the real value is not
published). f ≈ 2600 px at 3840, ≈ 1300 px at 1920. 200–400 m is 29–58 px at 4K and
15–29 px at 1080p.

**Scoring (`scripts/evaluate.py`):**
- Inference on the same 640 px tiles the model was trained on; tile results are
  merged, and a box cut by a tile edge yields to the whole box.
- Threshold: the best F1 on the training validation frames (Rule 1).
- Matching: IoU ≥ 0.5, greedy in score order. Per band, as COCO does for size
  ranges: ground truth outside the band is ignored, and an unmatched detection
  counts against the band its own size gives.
- False alarms per minute: FP × 60 / N_frames, as the task defines it (N_frames =
  scored frames: 306 for eval 1, 50 for eval 2).
- Time to first detection: ground-truth boxes are linked into vehicle tracks
  (nearest centre, constant-velocity prediction); per vehicle, the time from its
  first frame to its first detected frame.

## 5. Results

Two runs, the same model, both scored on all 356 reviewed eval frames:

| Run | Training labels | Train frames | Tiles | Epochs | Time (M1) | Val mAP@0.5 | Threshold (best F1 on train val) |
|---|---|---|---|---|---|---|---|
| `labels_29f` | reviewed only | 26 | 317 | 150 | 54 min | 0.65 | 0.40 |
| `mixed_29f` | 26 reviewed + 183 unreviewed YOLO11x pre-labels | 209 | 3,119 | 50 | 149 min | 0.61 | 0.10 |

Both use the same 3 reviewed validation frames (clips A and D) to choose the
checkpoint and threshold (Rule 1). `mixed_29f` gets about 4× as many training steps.
Unreviewed frames carry YOLO boxes only (no motion proposals), so the cars YOLO
missed are labelled as background there.

| Band (clip) | Run | Detection rate | Precision | False alarms / min | Vehicles detected | Time to first det. (median) | AP@0.5 |
|---|---|---|---|---|---|---|---|
| 0–200 m (eval 1, 867 boxes) | `labels_29f` | 2% | 5% | 53 | 5 / 15 | 0.0 s | 0.00 |
| | `mixed_29f` | **51%** | 15% | 501 | **15 / 15** | 0.0 s | **0.12** |
| 200–400 m (eval 2, 518 boxes) | `labels_29f` | 8% | **98%** | **1.2** | 6 / 37 | 3.3 s | **0.46** |
| | `mixed_29f` | 9% | 90% | 6.0 | 8 / 37 | 0.8 s | 0.33 |

**0–200 m: the unreviewed frames fix the size gap, and bring false alarms.**
- `labels_29f` almost never fires on eval 1. Eval 1's cars are 211–475 px long
  (median 372 px). The reviewed training cars are much smaller: median 14 px in
  clip A, 73 px in clip D. Only clip C has vehicles that big, and only 2 of its
  frames were reviewed, because the review order favoured frames with many flags
  and proposals (far, dense clips A and D).
- `mixed_29f` sees clips B and C's large vehicles through their pre-labels, which
  YOLO11x gets mostly right at that size (median score 0.83 on C). It finds every
  one of the 15 vehicles (median time to first detection 0.0 s, i.e. in the frame
  where it appears) and half of all boxes.
- But it fires 8 times per frame where nothing is matched. Of these 2,557 false
  alarms, 635 (25%) sit on a real car (a second, partial box on the same car,
  IoU < 0.5) and 1,922 on background: traffic bollards, drain grates, a road sign,
  lamp posts. Its threshold, 0.10, is low: its scores are lower overall, and the
  training-val frames hold no such objects to penalise them.

**200–400 m: the reviewed labels win.**
- Both runs find under 10% of eval 2's cars at their threshold. `labels_29f` is
  more precise (98% vs 90%) and ranks better (AP 0.46 vs 0.33).
- That matches the training data: far cars come from clip A, where the reviewed
  frames hold 44 cars per frame and the unreviewed YOLO pre-labels about 12. The
  extra frames add far cars mostly as background, and the model learns to stay
  quiet on them.

**What this says.** Unreviewed pre-labels help where the pre-labeler is good
(large, close vehicles) and hurt where it is weak (tiny far cars). Neither run is
usable yet: the next labels to review are clips B and C (close range), and more of
clip A with motion proposals (far range). The reviewed set should also cover more
than 3 validation frames, so the threshold is less noisy.

**Demo and weights.** `scripts/demo.py` makes both:
- `demo/frames/`: 5 reviewed frames per eval clip, taken at 1/6 … 5/6 of the clip
  (by position, not by result), both runs side by side at their thresholds.
  Ground truth: green = found, yellow = missed. Detections: blue = matched,
  red = false alarm.
- `demo/eval_city_highway_13722965.mp4`, `demo/eval_cloverleaf_4167183.mp4`: the
  whole eval clips, both runs side by side, every source frame. Boxes are coloured
  by estimated distance: green 0–200 m, orange 200–400 m, grey beyond.
- Weights: `models/labels_29f.pt` and `models/mixed_29f.pt` (1 MB each). Chosen on
  training data, the one to ship is `labels_29f` (val mAP@0.5 0.65 vs 0.61); the
  eval numbers above favour neither across both bands.
