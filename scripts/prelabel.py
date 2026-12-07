"""Pre-label extracted frames with a COCO detector run on overlapping tiles (SAHI).

Model: YOLO11x, COCO weights (general pretrained weights, allowed by rule 3).
COCO classes car, motorcycle, bus, truck are merged into one class: vehicle (id 0).

Why tiling: frames are 4K and far vehicles are ~10-20 px. Feeding the whole frame
to a 640-px detector shrinks them ~6x and they disappear. SAHI cuts the frame into
640x640 tiles at native resolution, runs the detector on each tile plus one
full-frame pass (for big, close vehicles cut by tile borders), and combines the
results class-agnostically (a vehicle seen as "car" in one tile and "truck" in
another becomes one box).

Combining uses NMS with the IOS metric (v2). v1 used GREEDYNMM, which *merges*
overlapping boxes into their union and so joined neighbouring vehicles in dense
traffic into one box. Tested on 5 frames: NMS/IOS removed those merged boxes with
the same box count; NMS/IOU kept duplicate half-car boxes from tile borders
(79 -> 106 boxes); dropping the full-frame pass split big trucks into pieces.

The confidence threshold is deliberately low (0.15): missed vehicles are harder
to find during review than false boxes are to delete. The score is kept so the
review step can sort by it.

Outputs:
    data/labels_raw/<split>/<clip>/<frame>.txt   YOLO format: 0 xc yc w h (normalised)
    data/labels_raw/predictions.csv              one row per box, with score and COCO class
    data/labels_raw/preview/<frame>.jpg          only with --preview

Usage:
    .venv/bin/python scripts/prelabel.py                      # all frames in the manifest
    .venv/bin/python scripts/prelabel.py --limit 3 --preview  # quick check
    .venv/bin/python scripts/prelabel.py --clips eval_interchange   # one clip; other clips' rows are kept
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "data" / "frames"
COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--split", choices=["train", "eval", "all"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames per clip (0 = all)")
    ap.add_argument("--files", nargs="+", help="only these frame file names")
    ap.add_argument("--clips", nargs="+", help="only clips whose name starts with one of these")
    ap.add_argument("--postprocess", default="NMS", choices=["NMS", "GREEDYNMM", "NMM"],
                    help="how overlapping boxes from tiles are combined (see README: GREEDYNMM merged neighbouring vehicles)")
    ap.add_argument("--match-metric", default="IOS", choices=["IOS", "IOU"])
    ap.add_argument("--match-thr", type=float, default=0.5)
    ap.add_argument("--no-full-frame", action="store_true", help="skip the extra whole-frame pass (tiles only)")
    ap.add_argument("--preview", action="store_true", help="also save frames with boxes drawn")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "labels_raw")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=str(ROOT / "models" / args.model) if (ROOT / "models" / args.model).exists() else args.model,
        confidence_threshold=args.conf, device=device,
    )

    with open(FRAMES / "manifest.csv") as f:
        rows = [r for r in csv.DictReader(f) if args.split in ("all", r["split"])]
    if args.files:
        rows = [r for r in rows if r["file"] in set(args.files)]
    if args.clips:
        rows = [r for r in rows if any(r["clip"].startswith(c) for c in args.clips)]
    if args.limit:
        per_clip = {}
        rows = [r for r in rows if per_clip.setdefault(r["clip"], []).append(r) or len(per_clip[r["clip"]]) <= args.limit]

    args.out.mkdir(parents=True, exist_ok=True)
    # Keep the rows of frames not processed in this run, so a run on a subset updates
    # predictions.csv instead of wiping the other clips.
    header = ["split", "clip", "file", "x1", "y1", "x2", "y2", "w_px", "h_px", "score", "coco_class"]
    keep, todo = [], {r["file"] for r in rows}
    if (args.out / "predictions.csv").exists():
        with open(args.out / "predictions.csv") as f:
            keep = [r for r in csv.DictReader(f) if r["file"] not in todo]
    pred_csv = open(args.out / "predictions.csv", "w", newline="")
    pw = csv.writer(pred_csv)
    pw.writerow(header)
    pw.writerows([r[k] for k in header] for r in keep)

    t0, n_boxes = time.time(), 0
    for i, r in enumerate(rows):
        img_path = FRAMES / r["split"] / r["clip"] / r["file"]
        img = cv2.imread(str(img_path))
        H, W = img.shape[:2]
        res = get_sliced_prediction(
            img[:, :, ::-1].copy(), model,  # SAHI expects RGB
            slice_height=args.slice, slice_width=args.slice,
            overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
            perform_standard_pred=not args.no_full_frame,
            postprocess_type=args.postprocess, postprocess_match_metric=args.match_metric,
            postprocess_match_threshold=args.match_thr, postprocess_class_agnostic=True,
            exclude_classes_by_id=[c for c in range(80) if c not in COCO_VEHICLES],
            verbose=0,
        )

        lines = []
        for p in res.object_prediction_list:
            x1, y1, x2, y2 = (max(0.0, p.bbox.minx), max(0.0, p.bbox.miny), min(W, p.bbox.maxx), min(H, p.bbox.maxy))
            w, h = x2 - x1, y2 - y1
            if w < 2 or h < 2:
                continue
            lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {w / W:.6f} {h / H:.6f}")
            pw.writerow([r["split"], r["clip"], r["file"], round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                         round(w, 1), round(h, 1), round(p.score.value, 4), COCO_VEHICLES.get(p.category.id, p.category.id)])
            if args.preview:
                c = (0, 255, 0) if p.score.value >= 0.4 else (0, 165, 255)  # green = confident, orange = low score
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
                cv2.putText(img, f"{p.score.value:.2f}", (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)

        lab_dir = args.out / r["split"] / r["clip"]
        lab_dir.mkdir(parents=True, exist_ok=True)
        (lab_dir / (Path(r["file"]).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_boxes += len(lines)

        if args.preview:
            (args.out / "preview").mkdir(exist_ok=True)
            cv2.imwrite(str(args.out / "preview" / r["file"]), img, [cv2.IMWRITE_JPEG_QUALITY, 85])

        el = time.time() - t0
        print(f"[{i + 1}/{len(rows)}] {r['file']}: {len(lines)} boxes  ({el / (i + 1):.1f}s/frame, "
              f"ETA {el / (i + 1) * (len(rows) - i - 1) / 60:.1f} min)", flush=True)

    pred_csv.close()
    print(f"done: {len(rows)} frames, {n_boxes} boxes, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
