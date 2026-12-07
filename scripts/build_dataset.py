"""Build a YOLO training set from labelled training frames: native-resolution tiles.

Only training clips are used (Rule 1: the eval clip stays out of every decision,
including checkpoint and threshold choice). Validation = a held-out time block at
the end of each training clip, so the checkpoint is chosen on training data.

Why tiles: frames are up to 4K and far vehicles are 10-30 px. Shrinking a whole 4K
frame to 640 px would leave them at 2-5 px. Tiles of 640x640 at native resolution
keep them at their real size, and the detector later runs on the full-resolution
frame (it is fully convolutional, so the same pixel scale applies).

Tiling: 640x640, stride 512 (128 px overlap). A box is kept in a tile if at least
50% of its area is inside, clipped to the tile. Empty tiles: 1 in 4 kept for
training (seeded), all kept for validation.

Split, per clip: frames in the last 20% of the clip's duration -> val, with the
1 s before that dropped, so no val frame has a near-duplicate in train.

Label sources:
    --labels final   data/labels_final/ (reviewed frames only; the real training set)
    --labels raw     data/labels_raw/ (unreviewed YOLO11x pre-labels; for testing the pipeline)
    --labels mixed   training part: the reviewed label where there is one, else the
                     unreviewed YOLO11x pre-label (motion proposals not included);
                     validation part: reviewed frames only, as with --labels final,
                     so the checkpoint and threshold are chosen on the same frames.

Output: data/dataset/<name>/{images,labels}/{train,val}/ and data.yaml

Usage:
    .venv/bin/python scripts/build_dataset.py --labels final
    .venv/bin/python scripts/build_dataset.py --labels raw --name smoke
"""

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "data" / "frames"
TILE, STRIDE = 640, 512
MIN_VISIBLE = 0.5
VAL_FRAC, GAP_S = 0.2, 1.0
KEEP_EMPTY = 0.25


def read_yolo(path, W, H):
    boxes = []
    for line in path.read_text().split("\n"):
        if line.strip():
            _, xc, yc, w, h = map(float, line.split())
            boxes.append(((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H))
    return boxes


def starts(size):
    if size <= TILE:
        return [0]
    s = list(range(0, size - TILE, STRIDE))
    return s + [size - TILE]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", choices=["final", "raw", "mixed"], default="final")
    ap.add_argument("--name", default=None, help="dataset folder name (default: the label source)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    final_dir = ROOT / "data" / "labels_final" / "train"
    raw_dir = ROOT / "data" / "labels_raw" / "train"
    src = raw_dir if args.labels == "raw" else final_dir
    out = ROOT / "data" / "dataset" / (args.name or args.labels)
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(args.seed)

    with open(FRAMES / "manifest.csv") as f:
        frames = [r for r in csv.DictReader(f) if r["split"] == "train"]  # never the eval clip
    missing = [r["file"] for r in frames if not (FRAMES / "train" / r["clip"] / r["file"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(frames)} training frames are missing from data/frames/train/ "
                         f"(e.g. {missing[0]}). Put the videos in videos/ and run scripts/extract_frames.py first.")
    by_clip = defaultdict(list)
    for r in frames:
        by_clip[r["clip"]].append(r)

    stats = defaultdict(lambda: defaultdict(int))
    for clip, rows in sorted(by_clip.items()):
        dur = max(float(r["time_s"]) for r in rows)
        val_from = (1 - VAL_FRAC) * dur
        for r in rows:
            lab = src / clip / (Path(r["file"]).stem + ".txt")
            t = float(r["time_s"])
            part = "val" if t >= val_from else ("train" if t < val_from - GAP_S else None)
            if args.labels == "mixed" and part == "train" and not lab.exists():
                lab = raw_dir / clip / (Path(r["file"]).stem + ".txt")
                stats[clip]["raw_frames"] += 1
            if not lab.exists():
                continue  # frame not labelled (not reviewed yet)
            if part is None:
                stats[clip]["dropped_gap"] += 1
                continue
            img = cv2.imread(str(FRAMES / "train" / clip / r["file"]))
            H, W = img.shape[:2]
            boxes = read_yolo(lab, W, H)
            stats[clip][f"{part}_frames"] += 1
            for y0 in starts(H):
                for x0 in starts(W):
                    lines = []
                    for x1, y1, x2, y2 in boxes:
                        cx1, cy1 = max(x1, x0), max(y1, y0)
                        cx2, cy2 = min(x2, x0 + TILE), min(y2, y0 + TILE)
                        if cx2 <= cx1 or cy2 <= cy1:
                            continue
                        if (cx2 - cx1) * (cy2 - cy1) < MIN_VISIBLE * (x2 - x1) * (y2 - y1):
                            continue
                        lines.append(f"0 {((cx1 + cx2) / 2 - x0) / TILE:.6f} {((cy1 + cy2) / 2 - y0) / TILE:.6f} "
                                     f"{(cx2 - cx1) / TILE:.6f} {(cy2 - cy1) / TILE:.6f}")
                    if not lines and part == "train" and rng.random() > KEEP_EMPTY:
                        continue
                    name = f"{Path(r['file']).stem}_x{x0}_y{y0}"
                    (out / "images" / part).mkdir(parents=True, exist_ok=True)
                    (out / "labels" / part).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out / "images" / part / f"{name}.jpg"), img[y0:y0 + TILE, x0:x0 + TILE],
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                    (out / "labels" / part / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                    stats[clip][f"{part}_tiles"] += 1
                    stats[clip][f"{part}_boxes"] += len(lines)

    out.mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n")
    keys = ["train_frames", "raw_frames", "val_frames", "dropped_gap", "train_tiles", "val_tiles", "train_boxes", "val_boxes"]
    print(f"{'clip':38} " + " ".join(f"{k:>12}" for k in keys))
    for clip, s in sorted(stats.items()):
        print(f"{clip:38} " + " ".join(f"{s[k]:>12}" for k in keys))
    tot = {k: sum(s[k] for s in stats.values()) for k in keys}
    print(f"{'total':38} " + " ".join(f"{tot[k]:>12}" for k in keys))
    print(f"-> {out.relative_to(ROOT)}/data.yaml")


if __name__ == "__main__":
    main()
