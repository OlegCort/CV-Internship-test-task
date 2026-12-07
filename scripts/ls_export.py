"""Export reviewed frames from Label Studio to YOLO labels, and count the edits (Rule 2).

Source: Label Studio's local SQLite database, opened read-only (works while the
server runs, needs no API token, changes nothing).

Only submitted annotations count (drafts and skipped tasks are ignored). If a frame
has several, the latest one is used. Tasks whose frame is not in
data/frames/manifest.csv (a clip that was dropped, such as the first second eval
clip) are skipped.

Edit counts. Each annotation is compared with the prediction it was started from:
  - the parent prediction Label Studio recorded, or, where it recorded none, the
    task's prediction that shares the most unchanged boxes with the annotation
    (ties go to the latest one created before the annotation);
  - regions are matched by region id first (Label Studio keeps the id of a
    prediction box the reviewer accepts or edits), then by IoU >= 0.5 for any
    left over;
  - a matched box is "kept" if IoU with the prediction is >= 0.98, else "fixed";
  - unmatched prediction boxes were deleted; unmatched annotation boxes were added.
Prediction boxes are of two kinds: YOLO pre-labels (ids p*) and proposals from
motion / track gaps (ids q*), counted separately.

Outputs:
    data/labels_final/<split>/<clip>/<frame>.txt    YOLO: 0 xc yc w h (normalised), reviewed frames only
    data/labels_final/reviewed.csv                  one row per reviewed frame, with its edit counts
    data/labels_final/edit_counts.csv               totals per clip and split

Usage:
    .venv/bin/python scripts/ls_export.py
"""

import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = Path.home() / "Library" / "Application Support" / "label-studio" / "label_studio.sqlite3"
OUT = ROOT / "data" / "labels_final"
KEEP_IOU = 0.98
MATCH_IOU = 0.5
COUNTS = ["yolo_kept", "yolo_fixed", "yolo_removed", "prop_accepted", "prop_fixed", "prop_rejected",
          "added", "final_boxes"]


def boxes(result):
    """{region id: (x1, y1, x2, y2) in percent of the image} for rectangle regions."""
    out = {}
    for r in result or []:
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]
        if v.get("rotation", 0):
            raise ValueError(f"rotated box {r['id']}: not supported")
        out[r["id"]] = (v["x"], v["y"], v["x"] + v["width"], v["y"] + v["height"])
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def pick_parent(ann_boxes, created_at, parent_id, preds):
    """The prediction this annotation started from (see module docstring)."""
    if parent_id is not None and parent_id in preds:
        return parent_id, "recorded"
    best, best_key = None, None
    for pid, (mv, p_created, p_boxes) in preds.items():
        same = sum(1 for rid, b in ann_boxes.items() if rid in p_boxes and iou(b, p_boxes[rid]) >= KEEP_IOU)
        key = (same, p_created <= created_at, p_created)
        if best_key is None or key > best_key:
            best, best_key = pid, key
    return best, "inferred"


def compare(ann, pred):
    """Edit counts for one annotation against its parent prediction (both {id: box})."""
    c = dict.fromkeys(COUNTS, 0)
    used_pred, matched_ann = set(), {}
    for rid, b in ann.items():  # 1. same region id
        if rid in pred:
            matched_ann[rid] = rid
            used_pred.add(rid)
    # 2. IoU for the rest, best pairs first
    pairs = sorted(((iou(b, pb), rid, pid) for rid, b in ann.items() if rid not in matched_ann
                    for pid, pb in pred.items() if pid not in used_pred), reverse=True)
    for v, rid, pid in pairs:
        if v < MATCH_IOU:
            break
        if rid in matched_ann or pid in used_pred:
            continue
        matched_ann[rid] = pid
        used_pred.add(pid)
    for rid, b in ann.items():
        pid = matched_ann.get(rid)
        if pid is None:
            c["added"] += 1
            continue
        same = iou(b, pred[pid]) >= KEEP_IOU
        if pid.startswith("q"):
            c["prop_accepted" if same else "prop_fixed"] += 1
        else:
            c["yolo_kept" if same else "yolo_fixed"] += 1
    for pid in pred:
        if pid not in used_pred:
            c["prop_rejected" if pid.startswith("q") else "yolo_removed"] += 1
    c["final_boxes"] = len(ann)
    return c


def main():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    projects = dict(con.execute("select id, title from project"))
    preds_by_task = defaultdict(dict)
    for pid, task_id, mv, created, result in con.execute(
            "select id, task_id, model_version, created_at, result from prediction"):
        preds_by_task[task_id][pid] = (mv, created, boxes(json.loads(result or "[]")))

    latest = {}  # task id -> latest submitted annotation
    for row in con.execute(
            "select a.id, a.task_id, a.result, a.created_at, a.updated_at, a.parent_prediction_id, t.data, t.project_id "
            "from task_completion a join task t on t.id = a.task_id where a.was_cancelled = 0 order by a.updated_at"):
        latest[row[1]] = row

    with open(ROOT / "data" / "frames" / "manifest.csv") as f:
        in_manifest = {r["file"] for r in csv.DictReader(f)}

    rows, totals, skipped = [], defaultdict(lambda: dict.fromkeys(COUNTS, 0)), 0
    for ann_id, task_id, result, created, updated, parent, data, project_id in latest.values():
        data = json.loads(data)
        if data["file"] not in in_manifest:
            skipped += 1
            continue
        split = projects[project_id].split(" - ")[-1]
        result = json.loads(result or "[]")
        ann = boxes(result)
        preds = preds_by_task[task_id]
        pid, how = pick_parent(ann, created, parent, preds)
        c = compare(ann, preds[pid][2] if pid else {})

        # YOLO label file
        lines = []
        for x1, y1, x2, y2 in ann.values():
            x1, y1, x2, y2 = (min(100.0, max(0.0, v)) / 100 for v in (x1, y1, x2, y2))
            if x2 - x1 > 0 and y2 - y1 > 0:
                lines.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        d = OUT / split / data["clip"]
        d.mkdir(parents=True, exist_ok=True)
        (d / (Path(data["file"]).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))

        rows.append({"split": split, "clip": data["clip"], "file": data["file"], "annotation_id": ann_id,
                     "parent_prediction": preds[pid][0] if pid else "", "parent_found": how, **c})
        for key in ((split, data["clip"]), (split, "ALL")):
            for k in COUNTS:
                totals[key][k] += c[k]
            totals[key]["frames"] = totals[key].get("frames", 0) + 1

    OUT.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r["split"], r["clip"], r["file"]))
    with open(OUT / "reviewed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["split"])
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "edit_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "clip", "frames", *COUNTS])
        for (split, clip), c in sorted(totals.items(), key=lambda kv: (kv[0][0], kv[0][1] == "ALL", kv[0][1])):
            w.writerow([split, clip, c["frames"], *(c[k] for k in COUNTS)])

    print(f"{len(rows)} reviewed frames -> {OUT.relative_to(ROOT)}/")
    print(f"{'split':6} {'clip':38} {'frames':>6} " + " ".join(f"{k:>13}" for k in COUNTS))
    for (split, clip), c in sorted(totals.items(), key=lambda kv: (kv[0][0], kv[0][1] == "ALL", kv[0][1])):
        print(f"{split:6} {clip:38} {c['frames']:>6} " + " ".join(f"{c[k]:>13}" for k in COUNTS))
    if skipped:
        print(f"skipped {skipped} annotations of frames not in the manifest (dropped clips)")
    inferred = sum(r["parent_found"] == "inferred" for r in rows)
    if inferred:
        print(f"note: {inferred} annotations had no recorded parent prediction; it was inferred from unchanged boxes")


if __name__ == "__main__":
    main()
