"""Train the small vehicle detector (models/cfg/vehicle_p34.yaml, ~403k parameters).

Initialisation (--init):
    coco   layers whose shapes match YOLO11n (the first four: stem and early
           backbone) start from its COCO weights (Rule 3 allows COCO weights);
           everything else is random. Default.
    none   all random.
The parameter count is checked before training and must be under 500k (Rule 5).

Augmentation: Ultralytics defaults (mosaic, HSV, scale 0.5, translate) plus
vertical flips: the views are top-down, so up/down has no meaning.

Checkpoint choice: Ultralytics keeps best.pt by fitness on the validation set,
which is a held-out time block of the *training* clips (scripts/build_dataset.py).
The eval clip is never seen here.

Output: runs/<name>/ (Ultralytics logs, curves, weights) and models/<name>.pt (best).

Usage:
    .venv/bin/python scripts/train.py --data data/dataset/final/data.yaml --epochs 150
    .venv/bin/python scripts/train.py --data data/dataset/smoke/data.yaml --epochs 1 --fraction 0.25 --name smoke   # pipeline test
"""

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / "models" / "cfg" / "vehicle_p34.yaml"
MAX_PARAMS = 500_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "dataset" / "final" / "data.yaml")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)  # 32 used 8.3 GB of unified memory on a 16 GB M1 and swapped
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--init", choices=["coco", "none"], default="coco")
    ap.add_argument("--name", default="vehicle_p34")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fraction", type=float, default=1.0, help="use this share of the training tiles (for quick tests)")
    args = ap.parse_args()

    model = YOLO(str(CFG))
    n = sum(p.numel() for p in model.model.parameters())
    print(f"parameters: {n:,}")
    assert n < MAX_PARAMS, f"{n:,} parameters, limit is {MAX_PARAMS:,} (Rule 5)"
    if args.init == "coco":
        weights = ROOT / "models" / "yolo11n.pt"
        if not weights.exists():
            YOLO("yolo11n.pt")  # official Ultralytics release download
            shutil.move("yolo11n.pt", weights)
        model.load(str(weights))  # copies only tensors whose names and shapes match

    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=device,
        workers=args.workers, fraction=args.fraction, project=str(ROOT / "runs"), name=args.name, exist_ok=True,
        flipud=0.5, fliplr=0.5, single_cls=True, patience=40, plots=True, seed=0,
    )
    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    shutil.copy(best, ROOT / "models" / f"{args.name}.pt")
    print(f"best checkpoint -> models/{args.name}.pt")


if __name__ == "__main__":
    main()
