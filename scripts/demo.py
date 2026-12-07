"""Demo material for the eval clips: frames with predictions vs ground truth, and videos.

Both runs are shown side by side, each at the threshold evaluate.py chose for it on
training data (read from runs/<name>/eval/metrics.json).

Frames (demo/frames/): reviewed eval frames at 1/6, 2/6 ... 5/6 of each clip's
duration (picked by position, not by result). Uses the same predictions as the
metrics (runs/<name>/eval/predictions.csv).
    green   ground truth matched by a detection
    yellow  ground truth missed
    blue    detection matched to ground truth (IoU >= 0.5)
    red     false alarm

Videos (demo/<clip>.mp4): every source frame, detector run live with the same tiling
as evaluate.py. Boxes coloured by estimated distance: green 0-200 m, orange 200-400 m,
grey > 400 m.

Usage:
    .venv/bin/python scripts/demo.py --runs labels_29f mixed_29f
    .venv/bin/python scripts/demo.py --runs labels_29f mixed_29f --no-video
"""

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo"
VIDEOS = {"eval_city_highway_13722965": ROOT / "videos" / "evaluation" / "eval_city_highway_13722965.mp4",
          "eval_cloverleaf_4167183": ROOT / "videos" / "evaluation" / "eval_cloverleaf_4167183.mp4"}
BAND_COLOR = {"0-200 m": (80, 200, 60), "200-400 m": (0, 150, 255), "> 400 m": (160, 160, 160)}


def load_run(name):
    m = json.loads((ROOT / "runs" / name / "eval" / "metrics.json").read_text())
    preds = defaultdict(list)
    with open(ROOT / "runs" / name / "eval" / "predictions.csv") as f:
        for r in csv.DictReader(f):
            if r["x1"]:
                preds[r["file"]].append(tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2", "score")))
    return m["conf"], preds


def box(img, b, color, t):
    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, t)


def header(img, text, scale):
    h = int(40 * scale)
    cv2.rectangle(img, (0, 0), (img.shape[1], h), (0, 0, 0), -1)
    cv2.putText(img, text, (int(10 * scale), int(28 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)


def frame_panel(img, gt, preds, conf, title):
    img = img.copy()
    H, W = img.shape[:2]
    s = max(W, H) / 1920
    t = max(2, int(2 * s))
    preds = [p for p in preds if p[4] >= conf]
    m = E.match(preds, gt, 0.5)
    hit = {g for g in m.values() if g >= 0}
    for g, b in enumerate(gt):
        box(img, [b[0] - 3 * t, b[1] - 3 * t, b[2] + 3 * t, b[3] + 3 * t], (60, 200, 60) if g in hit else (0, 230, 255), t)
    for p, g in m.items():
        box(img, preds[p], (255, 120, 0) if g >= 0 else (0, 0, 255), t)
    fa = sum(1 for g in m.values() if g < 0)
    header(img, f"{title} (thr {conf:.2f}) | GT {len(gt)}  found {len(hit)}  missed {len(gt) - len(hit)}  "
                f"false alarms {fa}", s)
    return img


def make_frames(runs):
    OUT.joinpath("frames").mkdir(parents=True, exist_ok=True)
    data = {n: load_run(n) for n in runs}
    with open(E.FRAMES / "manifest.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "eval"]
    by_clip = defaultdict(list)
    for r in rows:
        by_clip[r["clip"]].append(r)
    written = []
    for clip, rs in sorted(by_clip.items()):
        rs = [r for r in sorted(rs, key=lambda r: float(r["time_s"]))
              if (E.LABELS / "eval" / clip / (Path(r["file"]).stem + ".txt")).exists()]
        for k in range(1, 6):
            r = rs[int(k * len(rs) / 6)]
            img = cv2.imread(str(E.FRAMES / "eval" / clip / r["file"]))
            H, W = img.shape[:2]
            gt = E.read_gt(E.LABELS / "eval" / clip / (Path(r["file"]).stem + ".txt"), W, H)
            panels = [frame_panel(img, gt, data[n][1].get(r["file"], []), data[n][0], n) for n in runs]
            sep = np.full((H, 20, 3), 255, np.uint8) if W < H else np.full((20, W, 3), 255, np.uint8)
            parts = []
            for p in panels:
                parts += [p, sep]
            out = np.hstack(parts[:-1]) if W < H else np.vstack(parts[:-1])
            if max(out.shape[:2]) > 2600:  # 4K composites: half size is enough to see the boxes
                out = cv2.resize(out, (out.shape[1] // 2, out.shape[0] // 2), interpolation=cv2.INTER_AREA)
            f = OUT / "frames" / f"{clip}_t{float(r['time_s']):05.1f}s.jpg"
            cv2.imwrite(str(f), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
            written.append(f)
    for f in written:
        print(f.relative_to(ROOT))


def make_video(runs, clip, device):
    models = {n: (YOLO(str(ROOT / "models" / f"{n}.pt")), load_run(n)[0]) for n in runs}
    cap = cv2.VideoCapture(str(VIDEOS[clip]))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    portrait = H > W
    pw = 720 if portrait else 1280  # panel width
    ph = int(H * pw / W)
    size = (pw * len(runs), ph) if portrait else (pw, ph * len(runs))
    raw = OUT / f"{clip}_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        panels = []
        for name, (model, conf) in models.items():
            dets = [d for d in E.predict_frame(model, img, device) if d[4] >= conf]
            p = img.copy()
            t = max(2, int(3 * max(W, H) / 1920))
            for d in dets:
                band = E.band_of(E.distance(d, W, H))
                box(p, d, BAND_COLOR[band], t)
            p = cv2.resize(p, (pw, ph), interpolation=cv2.INTER_AREA)
            header(p, f"{name} thr {conf:.2f} | t {n / fps:4.1f}s | {len(dets)} det", pw / 1280 * (1.4 if portrait else 1))
            panels.append(p)
        vw.write(np.hstack(panels) if portrait else np.vstack(panels))
        n += 1
        if n % 100 == 0:
            print(f"{clip}: {n} frames", flush=True)
    vw.release()
    out = OUT / f"{clip}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-crf", "28",
                    "-preset", "medium", "-pix_fmt", "yuv420p", str(out)], check=True)
    raw.unlink()
    print(f"-> {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["labels_29f", "mixed_29f"])
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    make_frames(args.runs)
    if not args.no_video:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        for clip in VIDEOS:
            make_video(args.runs, clip, device)


if __name__ == "__main__":
    main()
