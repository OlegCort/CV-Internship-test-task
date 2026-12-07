"""Score a trained detector on the eval clips, by distance band (Rule 4).

Rule 1: the eval clips decide nothing. The confidence threshold is chosen on the
*training* validation frames (the same held-out time block build_dataset.py uses):
the one with the best F1. The eval clips are only scored with it.

Inference: the same 640x640 tiles at native resolution the model was trained on
(stride 512). Boxes from all tiles are merged greedily: a box is dropped if half of
it (intersection / smaller area) lies in a box already kept. Boxes that touch an
inner tile edge (likely cut off) rank after whole ones, so a vehicle keeps its
whole box.

Distance: d = f * 4.5 m / L, L = the box's long side in px,
f = (frame long side / 2) / tan(73 deg / 2). Bands: 0-200 m, 200-400 m (and > 400 m,
reported as a count only).

Matching: per frame, detections in score order each take the unmatched ground-truth
box with the highest IoU >= --iou (default 0.5). Per band, as COCO does for its size
ranges: ground truth outside the band is ignored, a detection matched to it is
ignored, and an unmatched detection counts against the band its own size gives.

Metrics per clip and band, at the chosen threshold:
  detection rate      matched ground-truth boxes / ground-truth boxes
  precision           matched detections / detections
  false alarms / min  FP x 60 / N_frames, the task's definition (as if one scored
                      frame were one second); fp_per_video_min in metrics.json
                      gives FP / minutes of video the scored frames cover instead
  time to first det.  ground-truth boxes are linked into tracks across consecutive
                      scored frames (nearest centre, constant-velocity prediction);
                      per track, time from its first frame to its first matched
                      frame. Band = the track's distance when it first appears.
                      Tracks never detected are reported separately.
  AP@0.5              all-point interpolated, detections with score >= 0.01.

Only reviewed eval frames (with a file in data/labels_final/eval/) are scored.

Output: runs/<name>/eval/{predictions.csv, metrics.json}, and a table printed.

Usage:
    .venv/bin/python scripts/evaluate.py --model models/labels_29f.pt
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "data" / "frames"
LABELS = ROOT / "data" / "labels_final"
TILE, STRIDE = 640, 512
VAL_FRAC, GAP_S = 0.2, 1.0  # same as build_dataset.py
CAR_M, HFOV_DEG = 4.5, 73.0
BANDS = {"0-200 m": (0, 200), "200-400 m": (200, 400)}
MIN_CONF = 0.01


def starts(size):
    if size <= TILE:
        return [0]
    return list(range(0, size - TILE, STRIDE)) + [size - TILE]


def distance(box, W, H):
    f = (max(W, H) / 2) / math.tan(math.radians(HFOV_DEG / 2))
    L = max(box[2] - box[0], box[3] - box[1])
    return f * CAR_M / max(L, 1e-6)


def band_of(d):
    for name, (lo, hi) in BANDS.items():
        if lo <= d < hi:
            return name
    return "> 400 m"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def ios(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def predict_frame(model, img, device):
    H, W = img.shape[:2]
    tiles = [(x0, y0) for y0 in starts(H) for x0 in starts(W)]
    crops = [img[y0:y0 + TILE, x0:x0 + TILE] for x0, y0 in tiles]
    dets = []
    for i in range(0, len(crops), 32):
        res = model.predict(crops[i:i + 32], imgsz=TILE, conf=MIN_CONF, iou=0.6, device=device,
                            verbose=False, max_det=300)
        for (x0, y0), r in zip(tiles[i:i + 32], res):
            th, tw = r.orig_shape
            for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                cut = ((x1 < 2 and x0 > 0) or (y1 < 2 and y0 > 0)
                       or (x2 > tw - 2 and x0 + tw < W) or (y2 > th - 2 and y0 + th < H))
                dets.append((float(x1 + x0), float(y1 + y0), float(x2 + x0), float(y2 + y0), float(s), cut))
    dets.sort(key=lambda d: (not d[5], d[4]), reverse=True)  # whole boxes first, then by score
    kept = []
    for d in dets:
        if all(ios(d, k) <= 0.5 for k in kept):
            kept.append(d)
    return [d[:5] for d in kept]


def read_gt(path, W, H):
    out = []
    for line in path.read_text().split("\n"):
        if line.strip():
            _, xc, yc, w, h = map(float, line.split())
            out.append(((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H))
    return out


def match(preds, gts, thr):
    """Greedy in score order. Returns, per prediction, the matched GT index or -1."""
    used, out = set(), []
    for p in sorted(range(len(preds)), key=lambda i: -preds[i][4]):
        best, bi = thr, -1
        for g, gb in enumerate(gts):
            if g not in used:
                v = iou(preds[p][:4], gb)
                if v >= best:
                    best, bi = v, g
        if bi >= 0:
            used.add(bi)
        out.append((p, bi))
    return dict(out)


def link_tracks(frames):
    """frames: list of (time, [gt boxes]) for consecutive scored frames (None = gap).
    Returns per frame a list of track ids aligned with its gt boxes."""
    next_id, active, ids = 0, {}, []  # active: id -> (centre, velocity, long side)
    for fr in frames:
        if fr is None:
            active, ids = {}, ids + [None]
            continue
        _, boxes = fr
        cs = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])) for b in boxes]
        pairs = []
        for tid, (c, v, L) in active.items():
            px, py = c[0] + v[0], c[1] + v[1]
            gate = max(L, 8.0) * (1.5 if v != (0.0, 0.0) else 4.0)
            for j, (x, y, _) in enumerate(cs):
                dd = math.hypot(x - px, y - py)
                if dd <= gate:
                    pairs.append((dd, tid, j))
        pairs.sort()
        got, taken, new_active = {}, set(), {}
        for dd, tid, j in pairs:
            if tid in taken or j in got:
                continue
            got[j] = tid
            taken.add(tid)
        frame_ids = []
        for j, (x, y, L) in enumerate(cs):
            if j in got:
                tid = got[j]
                c = active[tid][0]
                new_active[tid] = ((x, y), (x - c[0], y - c[1]), L)
            else:
                tid, next_id = next_id, next_id + 1
                new_active[tid] = ((x, y), (0.0, 0.0), L)
            frame_ids.append(tid)
        active = new_active
        ids.append(frame_ids)
    return ids


def ap(scores_tp, n_gt):
    if n_gt == 0:
        return None
    scores_tp.sort(key=lambda x: -x[0])
    tp = np.cumsum([t for _, t in scores_tp])
    fp = np.cumsum([1 - t for _, t in scores_tp])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def score(frames, thr_conf, iou_thr):
    """frames: list of dicts {time, W, H, gt, preds} in time order (None = gap). -> metrics by band."""
    out = {}
    real = [f for f in frames if f is not None]
    times = sorted(f["time"] for f in real)
    dt = statistics.median(np.diff(times)) if len(times) > 1 else 0.1
    minutes = len(real) * dt / 60
    tracks = link_tracks([None if f is None else (f["time"], f["gt"]) for f in frames])
    for band in list(BANDS) + ["all"]:
        n_gt = det_gt = n_pred = tp_pred = 0
        ap_list, n_gt_ap = [], 0
        first_seen, first_hit, track_band = {}, {}, {}
        for f, tids in zip(frames, tracks):
            if f is None:
                continue
            W, H = f["W"], f["H"]
            gband = [band_of(distance(g, W, H)) for g in f["gt"]]
            in_b = [band == "all" or b == band for b in gband]
            m = f["match"]
            matched_gt = {}
            for p, g in m.items():
                pr = f["preds"][p]
                if g >= 0 and not in_b[g]:
                    continue  # matched to ground truth outside the band: ignored
                if g < 0 and not (band == "all" or band_of(distance(pr, W, H)) == band):
                    continue  # unmatched, but its size puts it in another band
                ap_list.append((pr[4], int(g >= 0)))
                if pr[4] >= thr_conf:
                    n_pred += 1
                    if g >= 0:
                        tp_pred += 1
                        matched_gt[g] = True
            n_gt_ap += sum(in_b)
            for g, tid in enumerate(tids):
                if tid not in first_seen:
                    first_seen[tid] = f["time"]
                    track_band[tid] = gband[g]
                if in_b[g]:
                    n_gt += 1
                    if matched_gt.get(g):
                        det_gt += 1
                if matched_gt.get(g) and tid not in first_hit:
                    first_hit[tid] = f["time"]
        sel = [t for t in first_seen if band == "all" or track_band[t] == band]
        ttfd = [first_hit[t] - first_seen[t] for t in sel if t in first_hit]
        out[band] = {
            "gt_boxes": n_gt, "detections": n_pred,
            "detection_rate": det_gt / n_gt if n_gt else None,
            "precision": tp_pred / n_pred if n_pred else None,
            "false_alarms": n_pred - tp_pred,
            "false_alarms_per_min": (n_pred - tp_pred) * 60 / len(real) if real else None,
            "fp_per_video_min": (n_pred - tp_pred) / minutes if minutes else None,
            "tracks": len(sel), "tracks_detected": len(ttfd),
            "ttfd_median_s": statistics.median(ttfd) if ttfd else None,
            "ttfd_mean_s": statistics.mean(ttfd) if ttfd else None,
            "ap50": ap(ap_list, n_gt_ap),
        }
    out["_meta"] = {"frames": len(real), "minutes": minutes, "frame_interval_s": dt}
    return out


def load_frames(model, device, split, clip, rows, cache):
    """Scored frames of one clip in time order; a None marks a gap (unreviewed frame)."""
    frames, prev_gap = [], False
    for r in sorted(rows, key=lambda r: float(r["time_s"])):
        lab = LABELS / split / clip / (Path(r["file"]).stem + ".txt")
        if not lab.exists():
            if frames and frames[-1] is not None:
                frames.append(None)
            continue
        W, H = int(r["width"]), int(r["height"])
        if r["file"] not in cache:
            img = cv2.imread(str(FRAMES / split / clip / r["file"]))
            if img is None:
                raise SystemExit(f"missing frame data/frames/{split}/{clip}/{r['file']}. Put the videos in "
                                 "videos/ and run scripts/extract_frames.py first.")
            cache[r["file"]] = predict_frame(model, img, device)
        preds = cache[r["file"]]
        gt = read_gt(lab, W, H)
        frames.append({"time": float(r["time_s"]), "W": W, "H": H, "gt": gt, "preds": preds,
                       "file": r["file"], "clip": clip})
    for f in frames:
        if f is not None:
            f["match"] = match(f["preds"], f["gt"], ARGS.iou)
    return frames


def fmt(v, kind):
    if v is None:
        return "–"
    return {"pct": f"{100 * v:.0f}%", "f1": f"{v:.1f}", "f2": f"{v:.2f}", "int": f"{v}"}[kind]


def main():
    global ARGS
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--model", type=Path, required=True)
    ap_.add_argument("--name", default=None, help="run name (default: the model file's stem)")
    ap_.add_argument("--iou", type=float, default=0.5)
    ap_.add_argument("--conf", type=float, default=None, help="fixed threshold (default: best F1 on training val)")
    ARGS = ap_.parse_args()
    name = ARGS.name or ARGS.model.stem
    out = ROOT / "runs" / name / "eval"
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(ARGS.model))

    with open(FRAMES / "manifest.csv") as f:
        manifest = list(csv.DictReader(f))
    by_clip = defaultdict(list)
    for r in manifest:
        by_clip[(r["split"], r["clip"])].append(r)

    cache_path = out / "predictions.csv"
    cache = defaultdict(list)
    if cache_path.exists():
        with open(cache_path) as f:
            for r in csv.DictReader(f):
                if r["x1"]:
                    cache[r["file"]].append(tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2", "score")))
                else:
                    cache[r["file"]]  # frame with no detections
    cache = dict(cache)

    # 1. Threshold, on the training validation block only
    val_frames = []
    for (split, clip), rows in sorted(by_clip.items()):
        if split != "train":
            continue
        dur = max(float(r["time_s"]) for r in rows)
        val_rows = [r for r in rows if float(r["time_s"]) >= (1 - VAL_FRAC) * dur]
        val_frames += [f for f in load_frames(model, device, split, clip, val_rows, cache) if f is not None]
    if ARGS.conf is None:
        best = (-1, None)
        for t in np.arange(0.05, 0.95, 0.05):
            tp = sum(1 for f in val_frames for p, g in f["match"].items() if g >= 0 and f["preds"][p][4] >= t)
            npred = sum(1 for f in val_frames for p in f["preds"] if p[4] >= t)
            ngt = sum(len(f["gt"]) for f in val_frames)
            f1 = 2 * tp / (npred + ngt) if npred + ngt else 0
            if f1 > best[0]:
                best = (f1, float(round(t, 2)))
        conf, val_f1 = best[1], best[0]
        print(f"threshold {conf} (best F1 {val_f1:.3f} on {len(val_frames)} training-val frames)")
    else:
        conf, val_f1 = ARGS.conf, None

    # 2. Eval clips
    results = {"model": str(ARGS.model), "conf": conf, "val_f1": val_f1, "val_frames": len(val_frames),
               "iou": ARGS.iou, "clips": {}}
    for (split, clip), rows in sorted(by_clip.items()):
        if split != "eval":
            continue
        frames = load_frames(model, device, split, clip, rows, cache)
        results["clips"][clip] = score(frames, conf, ARGS.iou)

    with open(cache_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "x1", "y1", "x2", "y2", "score"])
        for file, ps in sorted(cache.items()):
            if not ps:
                w.writerow([file, "", "", "", "", ""])
            for p in ps:
                w.writerow([file, *(f"{v:.2f}" for v in p[:4]), f"{p[4]:.4f}"])
    (out / "metrics.json").write_text(json.dumps(results, indent=2))

    print(f"\nmodel {ARGS.model}, threshold {conf}, IoU >= {ARGS.iou}")
    print("| Clip | Band | GT boxes | Detection rate | Precision | False alarms / min | Tracks detected "
          "| Time to first det. (median) | AP@0.5 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for clip, res in results["clips"].items():
        for band in list(BANDS) + ["all"]:
            m = res[band]
            print(f"| {clip} | {band} | {m['gt_boxes']} | {fmt(m['detection_rate'], 'pct')} | "
                  f"{fmt(m['precision'], 'pct')} | {fmt(m['false_alarms_per_min'], 'f1')} | "
                  f"{m['tracks_detected']} / {m['tracks']} | {fmt(m['ttfd_median_s'], 'f2')} s | "
                  f"{fmt(m['ap50'], 'f2')} |")
        print(f"|  | ({res['_meta']['frames']} frames, {res['_meta']['minutes']:.2f} min) |||||||")
    print(f"-> {out.relative_to(ROOT)}/metrics.json")


if __name__ == "__main__":
    main()
