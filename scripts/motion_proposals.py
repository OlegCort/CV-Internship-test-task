"""Propose boxes for moving vehicles that the pre-labeler missed, from frame differencing.

Why: YOLO11x (COCO) misses most of the tiny top-down cars in the far clips (A, B).
Those cars move and the camera is nearly still, so motion finds them. Every proposal
is still an algorithm's output that a person accepts or deletes in review (Rule 2).

Method, for each sampled frame t of a clip (source video read at full frame rate):
  1. take the source frames t-k and t+k (k = --gap seconds, default 0.2 s, so a far
     car moves more than its own length and the differences separate cleanly),
  2. register both onto t with a homography (ORB features + RANSAC), which removes
     the slow drift of the drone in clip D,
  3. three-frame difference: a pixel is "moving at t" if it differs from BOTH
     registered neighbours. This keeps the object where it is at time t and drops
     the ghosts where it was before and after,
  4. clean the mask (morphology), take connected components, keep blobs whose size
     is plausible for a vehicle in this clip (relative to the clip's median YOLO box),
  5. drop blobs already covered by a pre-label box,
  6. relative-motion check: dense optical flow (Farneback) between t and each
     registered neighbour, in a patch around the blob. Keep the blob only if the
     flow inside it (80th percentile) exceeds the flow in the ring around it
     (median) by --min-rel px for at least one neighbour. A vehicle moves against
     a still road; a rooftop, tree or kiosk that shows up only because of
     parallax (it is above the road plane the homography aligns) moves together
     with its surroundings. Tested on 72 hand-checked proposals: false ones kept
     28 -> 4, real ones kept 44 -> 40 (the 4 lost were scooters standing in a jam).
     Used on clip D only (--rel-clips): clip A is a flat, near-vertical view with
     no parallax, its proposals were nearly all real cars, and there the check
     dropped real ones, because a 15-px car moves more than its own length in
     0.2 s, which the flow cannot follow. The value is saved as rel_motion
     (empty where the check is off), so review can sort by it.

Stopped vehicles are invisible to this method, and big vehicles can split into
several blobs. Both are limits to note, not things to fix here.

Output: data/review/motion_proposals.csv (split, clip, file, x1, y1, x2, y2, w_px, h_px, area_px, rel_motion)
        data/review/motion_preview/<frame>.jpg with --preview (proposals red, pre-labels green)

Usage:
    .venv/bin/python scripts/motion_proposals.py                       # clips A, D and eval 2
    .venv/bin/python scripts/motion_proposals.py --clips train_A --limit 2 --preview
"""

import argparse
import csv
import statistics
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "data" / "frames"
OUT = ROOT / "data" / "review"
DEFAULT_CLIPS = ["train_A", "train_D", "eval_cloverleaf"]
# Fixed size range per clip (--len-range overrides it), for clips whose pre-labels cannot set it:
# YOLO11x finds no box at all in eval_cloverleaf, whose cars are ~18-25 px (1080p, ~230-330 m).
CLIP_LEN_RANGE = {"eval_cloverleaf": (10, 45)}
# Not used on: C and eval (camera flies 28-45 px per 0.1 s), B (oblique view while flying forward:
# buildings, poles and trees show parallax that one homography cannot remove -> ~73 false blobs/frame).


def register(src_gray, dst_gray, orb, matcher, scale=0.5):
    """Homography that maps src onto dst (estimated at reduced resolution)."""
    s = cv2.resize(src_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    d = cv2.resize(dst_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    k1, d1 = orb.detectAndCompute(s, None)
    k2, d2 = orb.detectAndCompute(d, None)
    if d1 is None or d2 is None:
        return np.eye(3)
    m = sorted(matcher.match(d1, d2), key=lambda x: x.distance)[:1500]
    if len(m) < 20:
        return np.eye(3)
    p1 = np.float32([k1[x.queryIdx].pt for x in m]) / scale
    p2 = np.float32([k2[x.trainIdx].pt for x in m]) / scale
    H, _ = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    return H if H is not None else np.eye(3)


def moving_blobs(prev, cur, nxt, orb, matcher, thr):
    h, w = cur.shape
    a = cv2.warpPerspective(prev, register(prev, cur, orb, matcher), (w, h), borderMode=cv2.BORDER_REPLICATE)
    b = cv2.warpPerspective(nxt, register(nxt, cur, orb, matcher), (w, h), borderMode=cv2.BORDER_REPLICATE)
    d = np.minimum(cv2.absdiff(cur, a), cv2.absdiff(cur, b))
    mask = (d > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [tuple(int(v) for v in stats[i]) for i in range(1, n)], (a, b)  # [x, y, w, h, area], warped neighbours


def rel_motion(cur, neighbours, box):
    """How much faster the blob moves than its surroundings (px per neighbour gap); max over neighbours."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = max(48, 1.5 * max(w, h))
    a, b = int(max(0, cx - s)), int(max(0, cy - s))
    c, d = int(min(cur.shape[1], cx + s)), int(min(cur.shape[0], cy + s))
    yy, xx = np.mgrid[b:d, a:c]
    inner = (abs(xx - cx) <= w / 2) & (abs(yy - cy) <= h / 2)
    ring = ~((abs(xx - cx) <= 0.8 * w) & (abs(yy - cy) <= 0.8 * h))
    best = -1.0
    for nb in neighbours:
        flow = cv2.calcOpticalFlowFarneback(cur[b:d, a:c], nb[b:d, a:c], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.linalg.norm(flow, axis=2)
        if inner.any() and ring.any():
            best = max(best, float(np.percentile(mag[inner], 80) - np.median(mag[ring])))
    return best


def covered(box, prelabels, pad=0.5):
    """True if the blob centre lies inside a pre-label box (grown by `pad` of its size)."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    for x1, y1, x2, y2 in prelabels:
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        if x1 - px <= cx <= x2 + px and y1 - py <= cy <= y2 + py:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=DEFAULT_CLIPS, help="clip name prefixes")
    ap.add_argument("--gap", type=float, default=0.2, help="seconds between t and its neighbours")
    ap.add_argument("--thr", type=int, default=25, help="grey-level difference threshold")
    ap.add_argument("--min-rel", type=float, default=2.0, help="min relative motion (px) to keep a blob")
    ap.add_argument("--rel-clips", nargs="*", default=["train_D"], help="clips the relative-motion check is used on")
    ap.add_argument("--len-range", nargs=2, type=float, metavar=("LO", "HI"),
                    help="blob length range in px; default 0.25-3x the clip's median pre-label length. "
                         "Overrides CLIP_LEN_RANGE")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    with open(FRAMES / "manifest.csv") as f:
        manifest = [r for r in csv.DictReader(f) if any(r["clip"].startswith(c) for c in args.clips)]
    pre = defaultdict(list)
    with open(ROOT / "data" / "labels_raw" / "predictions.csv") as f:
        for r in csv.DictReader(f):
            pre[r["file"]].append(tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")))

    OUT.mkdir(parents=True, exist_ok=True)
    rows, n_dropped = [], 0
    orb = cv2.ORB_create(4000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    by_clip = defaultdict(list)
    for r in manifest:
        by_clip[r["clip"]].append(r)
    for clip, frames in by_clip.items():
        frames.sort(key=lambda r: int(r["frame_idx"]))
        if args.limit:
            frames = frames[: args.limit]
        video = next((ROOT / "videos").rglob(f"{clip}.mp4"))
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        k = max(1, round(args.gap * fps))

        # vehicle size range for this clip, from the pre-labels (longer box side)
        lens = [max(x2 - x1, y2 - y1) for r in frames for (x1, y1, x2, y2) in pre[r["file"]]]
        med = statistics.median(lens) if lens else 30.0
        fixed = args.len_range or next((v for k, v in CLIP_LEN_RANGE.items() if clip.startswith(k)), None)
        lo, hi = fixed if fixed else (0.25 * med, 3.0 * med)

        wanted = {int(r["frame_idx"]): r for r in frames}
        need = set()
        for t in wanted:
            # at the clip's ends use the one neighbour that exists on both sides of the mirror
            tp, tn = (t - k, t + k)
            if tp < 0:
                tp = t + 2 * k
            if tn >= n_src:
                tn = t - 2 * k
            wanted[t]["_nb"] = (tp, tn)
            need |= {tp, t, tn}

        buf, idx, n_clip = {}, 0, 0
        last_needed = max(need)
        while idx <= last_needed:
            ok, fr = cap.read()
            if not ok:
                break
            if idx in need:
                buf[idx] = cv2.GaussianBlur(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
            # process every sampled frame whose neighbours are now all in the buffer
            for t in [t for t in wanted if "_done" not in wanted[t] and all(j in buf for j in (t, *wanted[t]["_nb"]))]:
                r = wanted[t]
                tp, tn = r["_nb"]
                blobs, nbs = moving_blobs(buf[tp], buf[t], buf[tn], orb, matcher, args.thr)
                props = []
                for x, y, w, h, area in blobs:
                    L = max(w, h)
                    if not (lo <= L <= hi) or area < 0.15 * w * h:
                        continue
                    if max(w, h) > 4 * min(w, h):  # poles, wires, kerbs
                        continue
                    H_img, W_img = buf[t].shape
                    if x <= 2 or y <= 2 or x + w >= W_img - 2 or y + h >= H_img - 2:  # warp artefacts at the border
                        continue
                    if covered((x, y, w, h), pre[r["file"]]):
                        continue
                    rel = ""
                    if any(clip.startswith(c) for c in args.rel_clips):
                        rel = round(rel_motion(buf[t], nbs, (x, y, w, h)), 2)
                        if rel < args.min_rel:
                            n_dropped += 1
                            continue
                    props.append((x, y, x + w, y + h, w, h, area, rel))
                rows += [(r["split"], clip, r["file"], *p) for p in props]
                n_clip += len(props)
                r["_done"] = True
                if args.preview:
                    img = cv2.imread(str(FRAMES / r["split"] / clip / r["file"]))
                    for x1, y1, x2, y2 in pre[r["file"]]:
                        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
                    for x1, y1, x2, y2, *_ in props:
                        cv2.rectangle(img, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 0, 255), 2)
                    (OUT / "motion_preview").mkdir(exist_ok=True)
                    cv2.imwrite(str(OUT / "motion_preview" / r["file"]), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            # free frames nobody needs any more
            for j in [j for j in buf if all(j not in (t, *wanted[t]["_nb"]) or "_done" in wanted[t] for t in wanted)]:
                del buf[j]
            idx += 1
        cap.release()
        print(f"{clip}: {len(frames)} frames, gap {k} src frames, size range {lo:.0f}-{hi:.0f}px -> {n_clip} proposals "
              f"({n_clip / max(1, len(frames)):.1f}/frame)")

    out = OUT / "motion_proposals.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "clip", "file", "x1", "y1", "x2", "y2", "w_px", "h_px", "area_px", "rel_motion"])
        w.writerows(rows)
    print(f"{len(rows)} proposals -> {out.relative_to(ROOT)} ({n_dropped} dropped by the relative-motion check)")


if __name__ == "__main__":
    main()
