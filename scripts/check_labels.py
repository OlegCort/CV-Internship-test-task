"""Automatic checks on the pre-labels, to decide what a person reviews first.

Nothing here changes a label. Every check only flags boxes (or proposes boxes),
and a person decides in Label Studio.

Per clip, frames are taken in time order. Consecutive sampled frames are aligned
with a homography (ORB + RANSAC), so drone motion does not look like vehicle motion.

Box flags (data/review/flags.csv, one row per pre-label box):
  isolated   no box near it in the previous AND next sampled frame (after alignment).
             Real vehicles persist; one-frame boxes are often false positives.
             "Near" = centre within 3 x box length (a highway car covers ~2 car
             lengths in 1/3 s).
  static     the same box (IoU > 0.5 after alignment) is there ~1 s earlier AND
             ~1 s later. Usually a parked car, a car at a red light, or a non-vehicle
             (cone, rooftop unit). The reviewer decides which.
  size       box length is > 2.5x off the clip's typical length at that image row
             (perspective makes far rows smaller; 5x allowed upward for trucks/buses),
             or the box is very elongated (> 5:1).
             Catches merged multi-vehicle boxes and tiny noise boxes.
  low_score  YOLO score < 0.3.

Proposals (data/review/gap_proposals.csv): a vehicle seen in frames t-1 and t+1
but not in t -> a box at the average of its two aligned positions in t
(the "track gap" check).

Usage:
    .venv/bin/python scripts/check_labels.py
"""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "data" / "frames"
OUT = ROOT / "data" / "review"
SCALE = 0.25          # resolution for frame alignment
NEAR = 3.0            # "near" radius in box lengths
STATIC_SEC = 1.0
SIZE_FACTOR = 2.5
MAX_ASPECT = 5.0
LOW_SCORE = 0.3


def homography(a, b, orb, matcher):
    """H mapping full-res points of frame a onto frame b."""
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return np.eye(3)
    m = sorted(matcher.match(da, db), key=lambda x: x.distance)[:1500]
    if len(m) < 20:
        return np.eye(3)
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    H, _ = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)
    if H is None:
        return np.eye(3)
    S = np.diag([SCALE, SCALE, 1.0])
    return np.linalg.inv(S) @ H @ S


def warp_boxes(boxes, H):
    """Map (x1,y1,x2,y2) boxes through H; returns an axis-aligned box per input."""
    if not boxes:
        return []
    out = []
    for x1, y1, x2, y2 in boxes:
        pts = cv2.perspectiveTransform(np.float32([[[x1, y1]], [[x2, y1]], [[x1, y2]], [[x2, y2]]]), H)[:, 0]
        out.append((pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()))
    return out


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def length(b):
    return max(b[2] - b[0], b[3] - b[1])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def nearest(b, others):
    """(index, distance in box lengths) of the nearest box centre in `others`."""
    if not others:
        return None, math.inf
    cx, cy = centre(b)
    L = max(length(b), 1.0)
    d = [math.hypot(cx - centre(o)[0], cy - centre(o)[1]) / L for o in others]
    i = int(np.argmin(d))
    return i, d[i]


def size_flags(boxes_by_frame, H_img):
    """Flag boxes whose length is far from the clip's typical length at that image row."""
    rows = [(centre(b)[1], length(b)) for bs in boxes_by_frame.values() for b in bs]
    if len(rows) < 20:
        return lambda b: False
    edges = np.linspace(0, H_img, 9)  # 8 horizontal bands
    med = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ls = [L for y, L in rows if lo <= y < hi]
        med.append(np.median(ls) if len(ls) >= 5 else np.median([L for _, L in rows]))

    def flag(b, coco_class="car"):
        y = centre(b)[1]
        m = med[min(7, max(0, int(y / H_img * 8)))]
        L = length(b)
        w, h = b[2] - b[0], b[3] - b[1]
        big = SIZE_FACTOR * m * (2.0 if coco_class in ("truck", "bus") else 1.0)  # trucks/buses are legitimately long
        return (L > big or L < m / SIZE_FACTOR) or max(w, h) > MAX_ASPECT * max(1.0, min(w, h))
    return flag


def main():
    with open(FRAMES / "manifest.csv") as f:
        manifest = list(csv.DictReader(f))
    pred = defaultdict(list)
    with open(ROOT / "data" / "labels_raw" / "predictions.csv") as f:
        for r in csv.DictReader(f):
            pred[r["file"]].append(r)

    by_clip = defaultdict(list)
    for r in manifest:
        by_clip[r["clip"]].append(r)

    orb = cv2.ORB_create(3000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    flag_rows, gap_rows, summary = [], [], []

    for clip, frames in by_clip.items():
        frames.sort(key=lambda r: int(r["frame_idx"]))
        n = len(frames)
        split = frames[0]["split"]
        times = [float(r["time_s"]) for r in frames]
        step = max(1, round(STATIC_SEC / max(1e-6, times[1] - times[0]))) if n > 1 else 1
        boxes = [[tuple(float(b[k]) for k in ("x1", "y1", "x2", "y2")) for b in pred[r["file"]]] for r in frames]

        # homography between consecutive sampled frames, H[i]: frame i -> frame i+1
        small = []
        for r in frames:
            g = cv2.imread(str(FRAMES / split / clip / r["file"]), cv2.IMREAD_GRAYSCALE)
            small.append(cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA))
        H_img = int(frames[0]["height"])
        Hs = [homography(small[i], small[i + 1], orb, matcher) for i in range(n - 1)]

        def H_between(i, j):
            """Homography mapping frame i onto frame j."""
            H = np.eye(3)
            if j > i:
                for k in range(i, j):
                    H = Hs[k] @ H
            else:
                for k in range(i - 1, j - 1, -1):
                    H = np.linalg.inv(Hs[k]) @ H
            return H

        too_odd = size_flags({i: b for i, b in enumerate(boxes)}, H_img)
        counts = Counter()

        for i in range(n):
            prev = warp_boxes(boxes[i - 1], H_between(i - 1, i)) if i > 0 else None
            nxt = warp_boxes(boxes[i + 1], H_between(i + 1, i)) if i < n - 1 else None
            far_prev = warp_boxes(boxes[i - step], H_between(i - step, i)) if i - step >= 0 else None
            far_next = warp_boxes(boxes[i + step], H_between(i + step, i)) if i + step < n else None

            for j, b in enumerate(boxes[i]):
                flags = []
                near_prev = prev is not None and nearest(b, prev)[1] <= NEAR
                near_next = nxt is not None and nearest(b, nxt)[1] <= NEAR
                if (prev is None or not near_prev) and (nxt is None or not near_next) and (prev is not None or nxt is not None):
                    flags.append("isolated")
                if far_prev is not None and far_next is not None and \
                        max((iou(b, o) for o in far_prev), default=0) > 0.5 and max((iou(b, o) for o in far_next), default=0) > 0.5:
                    flags.append("static")
                if too_odd(b, pred[frames[i]["file"]][j]["coco_class"]):
                    flags.append("size")
                if float(pred[frames[i]["file"]][j]["score"]) < LOW_SCORE:
                    flags.append("low_score")
                counts.update(flags)
                counts["boxes"] += 1
                if flags:
                    flag_rows.append((split, clip, frames[i]["file"], j, *(round(v, 1) for v in b), ";".join(flags)))

            # track gap: a box in i-1 with a partner in i+1 but nothing in i
            if prev is not None and nxt is not None:
                for p in prev:
                    k, d_next = nearest(p, nxt)
                    if d_next > 2 * NEAR or nearest(p, boxes[i])[1] <= NEAR:
                        continue
                    q = nxt[k]
                    if nearest(q, boxes[i])[1] <= NEAR:
                        continue
                    g = tuple((a + c) / 2 for a, c in zip(p, q))
                    if length(g) > 0 and not too_odd(g):
                        gap_rows.append((split, clip, frames[i]["file"], *(round(v, 1) for v in g)))
                        counts["gap_proposals"] += 1

        summary.append((clip, counts))
        print(f"{clip}: {counts['boxes']} boxes | isolated {counts['isolated']} | static {counts['static']} | "
              f"size {counts['size']} | low_score {counts['low_score']} | gap proposals {counts['gap_proposals']}")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "flags.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "clip", "file", "box_idx", "x1", "y1", "x2", "y2", "flags"])
        w.writerows(flag_rows)
    with open(OUT / "gap_proposals.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "clip", "file", "x1", "y1", "x2", "y2"])
        w.writerows(gap_rows)
    with open(OUT / "check_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = ["boxes", "isolated", "static", "size", "low_score", "gap_proposals"]
        w.writerow(["clip", *keys])
        for clip, c in summary:
            w.writerow([clip, *(c[k] for k in keys)])
    print(f"-> {(OUT / 'flags.csv').relative_to(ROOT)}, gap_proposals.csv, check_summary.csv")


if __name__ == "__main__":
    main()
