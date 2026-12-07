"""Extract frames from the training and evaluation clips.

Training clips: sampled at a low rate (default 3 fps). Near-duplicate dropping
(--dedup) is off by default: whole-frame difference misses small moving cars
under a near-static camera (it dropped 43 of 58 frames of clip A), and the
training footage is only ~92 s in total.
Eval clip: sampled densely (default 10 fps) with no deduplication, because
"time to first detection" and "false alarms / min" depend on frame timing.
Exception (CLIP_FPS): the second eval clip, eval_cloverleaf_4167183, added for
the 200-400 m band (Rule 4), is sampled at 2 fps (~50 frames). The camera hovers,
and every frame is reviewed by hand.

Frames are saved at full resolution: far vehicles (200-400 m) are only a few
pixels wide, so downscaling here would destroy the far band.

Outputs:
    data/frames/{train,eval}/<clip_name>/<clip_name>_f<frame_idx>.jpg
    data/frames/manifest.csv   (split, clip, file, frame_idx, time_s, width, height)

Usage:
    .venv/bin/python scripts/extract_frames.py
    .venv/bin/python scripts/extract_frames.py --train-fps 2 --eval-fps 30
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEOS = {"train": ROOT / "videos" / "training", "eval": ROOT / "videos" / "evaluation"}
CLIP_FPS = {"eval_cloverleaf_4167183": 2.0}  # per-clip override of --train-fps / --eval-fps


def thumb(frame: np.ndarray) -> np.ndarray:
    """Small grayscale version used only for the near-duplicate check."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)


def extract(video: Path, out_dir: Path, target_fps: float, dedup_thresh: float, quality: int):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, idx, last_slot, last_thumb, skipped = [], 0, -1, None, 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = idx / src_fps
        slot = int(t * target_fps)  # one frame per 1/target_fps window
        if slot != last_slot:
            last_slot = slot
            ok, frame = cap.retrieve()
            if not ok:
                break
            th = thumb(frame)
            if dedup_thresh > 0 and last_thumb is not None and np.abs(th - last_thumb).mean() < dedup_thresh:
                skipped += 1
            else:
                last_thumb = th
                name = f"{video.stem}_f{idx:05d}.jpg"
                cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                h, w = frame.shape[:2]
                rows.append((video.stem, name, idx, round(t, 4), w, h))
        idx += 1
    cap.release()
    return rows, skipped, src_fps, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-fps", type=float, default=3.0)
    ap.add_argument("--eval-fps", type=float, default=10.0)
    ap.add_argument("--dedup", type=float, default=0.0,
                    help="mean abs grey-level diff (0-255) below which a training frame counts as a duplicate; 0 disables")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "frames")
    args = ap.parse_args()

    manifest = []
    for split, vdir in VIDEOS.items():
        fps = args.train_fps if split == "train" else args.eval_fps
        dedup = args.dedup if split == "train" else 0.0  # never thin the eval clip
        for video in sorted(vdir.glob("*.mp4")):
            rows, skipped, src_fps, n = extract(video, args.out / split / video.stem, CLIP_FPS.get(video.stem, fps),
                                                dedup, args.quality)
            manifest += [(split, *r) for r in rows]
            print(f"[{split}] {video.name}: {n} src frames @ {src_fps:.2f} fps -> "
                  f"{len(rows)} saved, {skipped} near-duplicates dropped")

    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "clip", "file", "frame_idx", "time_s", "width", "height"])
        w.writerows(manifest)
    print(f"total {len(manifest)} frames, manifest at {args.out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
