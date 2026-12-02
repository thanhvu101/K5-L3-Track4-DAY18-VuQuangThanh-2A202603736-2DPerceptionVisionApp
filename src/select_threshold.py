"""Quét ngưỡng confidence trên tập validation để chốt ngưỡng tối ưu cho an toàn.

Ưu tiên lớp no_helmet: chọn ngưỡng đạt Recall(no_helmet) >= 0.85 với Precision cao nhất
(hoặc tối ưu F2-score nếu chưa ngưỡng nào đạt 0.85), rồi lưu vào models/conf.txt.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

CLASSES = ["helmet", "no_helmet"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load_gt_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, float, float, float, float]]:
    """Load YOLO ground-truth boxes as (cls_id, x1, y1, x2, y2) in pixel coordinates."""
    boxes: list[tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = (xc - bw / 2.0) * width
        y1 = (yc - bh / 2.0) * height
        x2 = (xc + bw / 2.0) * width
        y2 = (yc + bh / 2.0) * height
        boxes.append((cid, x1, y1, x2, y2))
    return boxes


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Compute IoU between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def evaluate_predictions_at_conf(
    records: list[dict], conf_thr: float, iou_thr: float = 0.50
) -> dict:
    """Evaluate greedy IoU-matched Precision, Recall, F1, F2 at a confidence threshold."""
    counts = {0: {"tp": 0, "fp": 0, "fn": 0}, 1: {"tp": 0, "fp": 0, "fn": 0}}
    for rec in records:
        gt_by_cls = {0: [], 1: []}
        for cid, x1, y1, x2, y2 in rec["gt"]:
            if cid in gt_by_cls:
                gt_by_cls[cid].append((x1, y1, x2, y2))

        pred_by_cls = {0: [], 1: []}
        for cid, score, x1, y1, x2, y2 in rec["preds"]:
            if score >= conf_thr and cid in pred_by_cls:
                pred_by_cls[cid].append((score, x1, y1, x2, y2))

        for cid in (0, 1):
            gts = gt_by_cls[cid]
            preds = sorted(pred_by_cls[cid], key=lambda p: p[0], reverse=True)
            matched_gt: set[int] = set()
            tp = 0
            fp = 0
            for _, x1, y1, x2, y2 in preds:
                best_iou = 0.0
                best_idx = -1
                for gi, gbox in enumerate(gts):
                    if gi in matched_gt:
                        continue
                    iou = box_iou((x1, y1, x2, y2), gbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = gi
                if best_idx >= 0 and best_iou >= iou_thr:
                    matched_gt.add(best_idx)
                    tp += 1
                else:
                    fp += 1
            fn = len(gts) - len(matched_gt)
            counts[cid]["tp"] += tp
            counts[cid]["fp"] += fp
            counts[cid]["fn"] += fn

    def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float, float]:
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        f2 = (5 * p * r / (4 * p + r)) if (4 * p + r) > 0 else 0.0
        return p, r, f1, f2

    p0, r0, f1_0, _ = prf(counts[0]["tp"], counts[0]["fp"], counts[0]["fn"])
    p1, r1, f1_1, f2_1 = prf(counts[1]["tp"], counts[1]["fp"], counts[1]["fn"])
    tp_all = counts[0]["tp"] + counts[1]["tp"]
    fp_all = counts[0]["fp"] + counts[1]["fp"]
    fn_all = counts[0]["fn"] + counts[1]["fn"]
    p_all, r_all, f1_all, _ = prf(tp_all, fp_all, fn_all)

    return {
        "conf": round(conf_thr, 2),
        "p_helmet": round(p0, 4),
        "r_helmet": round(r0, 4),
        "f1_helmet": round(f1_0, 4),
        "p_no_helmet": round(p1, 4),
        "r_no_helmet": round(r1, 4),
        "f1_no_helmet": round(f1_1, 4),
        "f2_no_helmet": round(f2_1, 4),
        "p_overall": round(p_all, 4),
        "r_overall": round(r_all, 4),
        "f1_overall": round(f1_all, 4),
        "tp_no_helmet": counts[1]["tp"],
        "fp_no_helmet": counts[1]["fp"],
        "fn_no_helmet": counts[1]["fn"],
    }


def collect_predictions(model: YOLO, img_dir: Path, lbl_dir: Path, imgsz: int) -> list[dict]:
    """Run model once at low conf=0.10 to collect candidate predictions for threshold sweeping."""
    records: list[dict] = []
    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    for img_path in images:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt = load_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)
        res = model.predict(source=im, conf=0.10, iou=0.45, imgsz=imgsz, device="cpu", verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, sc, cid in zip(xyxy, confs, clss):
                preds.append((int(cid), float(sc), float(box[0]), float(box[1]), float(box[2]), float(box[3])))
        records.append({"path": img_path, "shape": (h, w), "gt": gt, "preds": preds})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Chọn ngưỡng confidence tối ưu trên tập val.")
    parser.add_argument("--weights", type=Path, default=Path("models/final.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--out-csv", type=Path, default=Path("docs/val-threshold-sweep.csv"))
    parser.add_argument("--out-conf", type=Path, default=Path("models/conf.txt"))
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    records = collect_predictions(
        model,
        args.dataset / "images" / "val",
        args.dataset / "labels" / "val",
        args.imgsz,
    )

    thresholds = [round(0.15 + 0.05 * i, 2) for i in range(12)]  # 0.15 .. 0.70
    rows = [evaluate_predictions_at_conf(records, thr) for thr in thresholds]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    eligible = [r for r in rows if r["r_no_helmet"] >= 0.85]
    if eligible:
        best = max(eligible, key=lambda r: (r["p_no_helmet"], r["f1_overall"], -r["conf"]))
        reason = "Recall(no_helmet) >= 0.85 với Precision cao nhất"
    else:
        best = max(rows, key=lambda r: (r["f2_no_helmet"], r["r_no_helmet"], r["f1_overall"]))
        reason = "F2(no_helmet) cao nhất (ưu tiên Recall lớp vi phạm)"

    args.out_conf.parent.mkdir(parents=True, exist_ok=True)
    args.out_conf.write_text(f"{best['conf']:.2f}\n", encoding="utf-8")

    print(f"Đã quét {len(thresholds)} ngưỡng trên {len(records)} ảnh val -> {args.out_csv}")
    print(f"Ngưỡng đã chốt: {best['conf']:.2f} ({reason})")
    print(
        f"Val tại conf={best['conf']:.2f}: "
        f"no_helmet P={best['p_no_helmet']:.3f}, R={best['r_no_helmet']:.3f}, F1={best['f1_no_helmet']:.3f} | "
        f"overall F1={best['f1_overall']:.3f}"
    )


if __name__ == "__main__":
    main()
