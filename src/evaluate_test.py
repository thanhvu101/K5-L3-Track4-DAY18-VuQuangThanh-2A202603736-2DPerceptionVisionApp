"""Đo lường trung thực 1 lần duy nhất trên tập test và xuất ảnh phân tích lỗi.

Sử dụng đúng mô hình đã chốt (models/final.pt) và ngưỡng đã chốt trên val (models/conf.txt).
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from select_threshold import box_iou, evaluate_predictions_at_conf, load_gt_boxes

CLASSES = ["helmet", "no_helmet"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def draw_dashed_rect(img, pt1: tuple[int, int], pt2: tuple[int, int], color: tuple[int, int, int], thickness: int = 2) -> None:
    """Draw a dashed rectangle for Ground Truth boxes."""
    x1, y1 = pt1
    x2, y2 = pt2
    dash = 8
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def analyze_image_errors(gt: list, preds: list, conf_thr: float, iou_thr: float = 0.50) -> dict:
    """Return error summary (fn, fp, misclassified) for a single test image."""
    kept = [p for p in preds if p[1] >= conf_thr]
    fn_list = []
    fp_list = []
    matched_preds: set[int] = set()

    for cid, gx1, gy1, gx2, gy2 in gt:
        best_iou = 0.0
        best_pi = -1
        for pi, (pcid, psc, px1, py1, px2, py2) in enumerate(kept):
            if pcid == cid and pi not in matched_preds:
                iou = box_iou((gx1, gy1, gx2, gy2), (px1, py1, px2, py2))
                if iou > best_iou:
                    best_iou = iou
                    best_pi = pi
        if best_pi >= 0 and best_iou >= iou_thr:
            matched_preds.add(best_pi)
        else:
            fn_list.append((cid, gx1, gy1, gx2, gy2))

    for pi, (pcid, psc, px1, py1, px2, py2) in enumerate(kept):
        if pi not in matched_preds:
            fp_list.append((pcid, psc, px1, py1, px2, py2))

    return {
        "fn": fn_list,
        "fp": fp_list,
        "kept": kept,
        "total_errors": len(fn_list) + len(fp_list),
    }


def render_error_image(img_path: Path, gt: list, kept_preds: list, err_info: dict, out_path: Path) -> None:
    """Render side-by-side / overlay comparison of GT (dashed blue) vs Prediction (solid green/red)."""
    img = cv2.imread(str(img_path))
    canvas = img.copy()

    # Ground Truth: dashed blue
    for cid, x1, y1, x2, y2 in gt:
        p1, p2 = (max(0, int(x1)), max(0, int(y1))), (min(canvas.shape[1] - 1, int(x2)), min(canvas.shape[0] - 1, int(y2)))
        draw_dashed_rect(canvas, p1, p2, (255, 160, 40), thickness=2)
        cv2.putText(canvas, f"GT:{CLASSES[cid]}", (p1[0], min(canvas.shape[0] - 6, p2[1] + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 60), 1)

    # Prediction: solid green (helmet) / red (no_helmet)
    for cid, score, x1, y1, x2, y2 in kept_preds:
        color = (34, 197, 94) if cid == 0 else (68, 68, 239)
        p1, p2 = (max(0, int(x1)), max(0, int(y1))), (min(canvas.shape[1] - 1, int(x2)), min(canvas.shape[0] - 1, int(y2)))
        cv2.rectangle(canvas, p1, p2, color, 2)
        cv2.putText(canvas, f"P:{CLASSES[cid]} {score:.2f}", (p1[0], max(14, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)

    header = f"{img_path.name} | FN={len(err_info['fn'])} FP={len(err_info['fp'])} (Dashed Blue=GT, Solid=Pred)"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 24), (20, 20, 24), -1)
    cv2.putText(canvas, header, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 245), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá 1 lần trên tập test và lưu phân tích lỗi.")
    parser.add_argument("--weights", type=Path, default=Path("models/final.pt"))
    parser.add_argument("--conf-file", type=Path, default=Path("models/conf.txt"))
    parser.add_argument("--data", type=Path, default=Path("dataset/data.yaml"))
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--out-metrics", type=Path, default=Path("docs/test-metrics.txt"))
    parser.add_argument("--errors-dir", type=Path, default=Path("docs/errors"))
    parser.add_argument("--max-errors", type=int, default=6)
    args = parser.parse_args()

    conf_thr = float(args.conf_file.read_text(encoding="utf-8").strip())
    model = YOLO(str(args.weights))

    # 1. Ultralytics official mAP on split='test'
    val_res = model.val(
        data=str(args.data),
        split="test",
        imgsz=args.imgsz,
        conf=conf_thr,
        iou=0.45,
        device="cpu",
        plots=False,
        verbose=False,
    )
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)

    # 2. Per-image inference latency + greedy IoU metrics at exact conf_thr + error cases
    img_dir = args.dataset / "images" / "test"
    lbl_dir = args.dataset / "labels" / "test"
    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    records = []
    latencies_ms = []
    error_candidates = []

    for img_path in images:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt = load_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)
        t0 = time.perf_counter()
        res = model.predict(source=im, conf=0.10, iou=0.45, imgsz=args.imgsz, device="cpu", verbose=False)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, sc, cid in zip(xyxy, confs, clss):
                preds.append((int(cid), float(sc), float(box[0]), float(box[1]), float(box[2]), float(box[3])))

        records.append({"path": img_path, "gt": gt, "preds": preds})
        err_info = analyze_image_errors(gt, preds, conf_thr)
        if err_info["total_errors"] > 0:
            error_candidates.append((err_info["total_errors"], img_path, gt, err_info))

    metrics = evaluate_predictions_at_conf(records, conf_thr)
    avg_lat = sum(latencies_ms) / max(1, len(latencies_ms))

    # Save error images sorted by most informative errors first
    if args.errors_dir.exists():
        shutil.rmtree(args.errors_dir)
    args.errors_dir.mkdir(parents=True, exist_ok=True)
    error_candidates.sort(key=lambda x: (-x[0], x[1].name))
    saved_errors = []
    for idx, (_, img_path, gt, err_info) in enumerate(error_candidates[: args.max_errors], start=1):
        out_img = args.errors_dir / f"err-{idx:02d}_{img_path.stem}.jpg"
        render_error_image(img_path, gt, err_info["kept"], err_info, out_img)
        saved_errors.append((out_img.name, img_path.name, len(err_info["fn"]), len(err_info["fp"]), err_info["fn"], err_info["fp"]))

    report_lines = [
        "=== KET QUA DO TREN TAP TEST (1-SHOT FINAL EVALUATION) ===",
        f"Weights         : {args.weights}",
        f"Test images     : {len(records)}",
        f"Image size      : {args.imgsz}",
        f"Chosen conf     : {conf_thr:.2f} (from {args.conf_file})",
        f"mAP50           : {map50:.4f}",
        f"mAP50-95        : {map50_95:.4f}",
        f"Overall         : Precision={metrics['p_overall']:.4f}, Recall={metrics['r_overall']:.4f}, F1={metrics['f1_overall']:.4f}",
        f"Class helmet    : Precision={metrics['p_helmet']:.4f}, Recall={metrics['r_helmet']:.4f}, F1={metrics['f1_helmet']:.4f}",
        f"Class no_helmet : Precision={metrics['p_no_helmet']:.4f}, Recall={metrics['r_no_helmet']:.4f}, F1={metrics['f1_no_helmet']:.4f}",
        f"no_helmet counts: TP={metrics['tp_no_helmet']}, FP={metrics['fp_no_helmet']}, FN={metrics['fn_no_helmet']}",
        f"CPU latency     : {avg_lat:.1f} ms/img",
        f"Images w/ error : {len(error_candidates)} / {len(records)}",
        "",
        "=== TOP ERROR IMAGES ===",
    ]
    for err_name, orig_name, n_fn, n_fp, fn_l, fp_l in saved_errors:
        fn_cls = [CLASSES[x[0]] for x in fn_l]
        fp_cls = [f"{CLASSES[x[0]]}({x[1]:.2f})" for x in fp_l]
        report_lines.append(f"- {err_name} ({orig_name}): FN={n_fn} {fn_cls}, FP={n_fp} {fp_cls}")

    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
