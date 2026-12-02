"""Export mô hình đã chốt sang ONNX và kiểm chứng tương đồng với PyTorch.

Tạo:
- docs/model/final.onnx
- docs/model/config.json (chứa imgsz, conf_threshold, output_format, classes, samples)
- docs/samples/*.jpg (6 ảnh mẫu đại diện từ tập test để bấm thử 1-click trên web)
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

CLASSES = ["helmet", "no_helmet"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def letterbox(img_bgr: np.ndarray, new_size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize and pad image with stride-aligned 114 gray border matching Ultralytics."""
    h, w = img_bgr.shape[:2]
    scale = min(new_size / h, new_size / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (new_size - nw) / 2.0
    pad_h = (new_size - nh) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if padded.shape[0] != new_size or padded.shape[1] != new_size:
        padded = cv2.resize(padded, (new_size, new_size), interpolation=cv2.INTER_LINEAR)
    return padded, scale, left, top


def preprocess_onnx(img_bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, int, int, int, int]:
    """Convert BGR image to NCHW float32 [0, 1] RGB tensor with letterbox metadata."""
    orig_h, orig_w = img_bgr.shape[:2]
    padded, scale, pad_x, pad_y = letterbox(img_bgr, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
    return tensor, scale, pad_x, pad_y, orig_w, orig_h


def decode_end2end(
    output: np.ndarray, conf_thr: float, scale: float, pad_x: int, pad_y: int, orig_w: int, orig_h: int
) -> list[tuple[int, float, float, float, float, float]]:
    """Decode [1, 300, 6] end-to-end YOLO26 ONNX output to original image pixel boxes."""
    rows = output[0]
    dets = []
    for x1, y1, x2, y2, score, cid in rows:
        if float(score) < conf_thr:
            continue
        bx1 = max(0.0, min(float(orig_w), (float(x1) - pad_x) / scale))
        by1 = max(0.0, min(float(orig_h), (float(y1) - pad_y) / scale))
        bx2 = max(0.0, min(float(orig_w), (float(x2) - pad_x) / scale))
        by2 = max(0.0, min(float(orig_h), (float(y2) - pad_y) / scale))
        if bx2 > bx1 and by2 > by1:
            dets.append((int(round(float(cid))), float(score), bx1, by1, bx2, by2))
    return dets


def nms_boxes(boxes: list[tuple[float, float, float, float]], scores: list[float], iou_thr: float) -> list[int]:
    """Simple class-wise greedy NMS."""
    if not boxes:
        return []
    arr = np.array(boxes, dtype=np.float32)
    sc = np.array(scores, dtype=np.float32)
    order = np.argsort(-sc)
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(arr[i, 0], arr[rest, 0])
        yy1 = np.maximum(arr[i, 1], arr[rest, 1])
        xx2 = np.minimum(arr[i, 2], arr[rest, 2])
        yy2 = np.minimum(arr[i, 3], arr[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = (arr[i, 2] - arr[i, 0]) * (arr[i, 3] - arr[i, 1])
        area_r = (arr[rest, 2] - arr[rest, 0]) * (arr[rest, 3] - arr[rest, 1])
        iou = inter / np.maximum(1e-6, area_i + area_r - inter)
        order = rest[iou <= iou_thr]
    return keep


def decode_raw_xywh(
    output: np.ndarray, conf_thr: float, iou_thr: float, scale: float, pad_x: int, pad_y: int, orig_w: int, orig_h: int
) -> list[tuple[int, float, float, float, float, float]]:
    """Decode [1, 4+nc, N] raw YOLO ONNX output with per-class NMS."""
    preds = output[0].T  # (N, 4+nc)
    by_cls: dict[int, tuple[list, list]] = {0: ([], []), 1: ([], [])}
    for row in preds:
        cx, cy, w, h = row[:4]
        cls_scores = row[4:]
        cid = int(np.argmax(cls_scores))
        score = float(cls_scores[cid])
        if score < conf_thr or cid not in by_cls:
            continue
        x1 = max(0.0, min(float(orig_w), (float(cx - w / 2) - pad_x) / scale))
        y1 = max(0.0, min(float(orig_h), (float(cy - h / 2) - pad_y) / scale))
        x2 = max(0.0, min(float(orig_w), (float(cx + w / 2) - pad_x) / scale))
        y2 = max(0.0, min(float(orig_h), (float(cy + h / 2) - pad_y) / scale))
        if x2 > x1 and y2 > y1:
            by_cls[cid][0].append((x1, y1, x2, y2))
            by_cls[cid][1].append(score)
    dets = []
    for cid, (boxes, scores) in by_cls.items():
        for idx in nms_boxes(boxes, scores, iou_thr):
            x1, y1, x2, y2 = boxes[idx]
            dets.append((cid, scores[idx], x1, y1, x2, y2))
    return dets


def select_sample_images(dataset_dir: Path, samples_dir: Path, max_samples: int = 6) -> list[dict]:
    """Copy representative test images (compliant + violation + mixed) into docs/samples/."""
    if samples_dir.exists():
        shutil.rmtree(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)
    img_dir = dataset_dir / "images" / "test"
    lbl_dir = dataset_dir / "labels" / "test"

    compliant, violation, mixed = [], [], []
    for p in sorted(img_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl = lbl_dir / f"{p.stem}.txt"
        lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()] if lbl.exists() else []
        cids = [int(float(ln.split()[0])) for ln in lines]
        n0, n1 = cids.count(0), cids.count(1)
        if n0 > 0 and n1 > 0:
            mixed.append((p, n0, n1))
        elif n1 > 0:
            violation.append((p, n0, n1))
        elif n0 > 0:
            compliant.append((p, n0, n1))

    chosen = mixed[:2] + compliant[:2] + violation[:2]
    if len(chosen) < max_samples:
        pool = mixed[2:] + compliant[2:] + violation[2:]
        chosen.extend(pool[: max_samples - len(chosen)])

    out = []
    for idx, (src_path, n0, n1) in enumerate(chosen[:max_samples], start=1):
        dst_name = f"sample-{idx:02d}{src_path.suffix.lower()}"
        shutil.copy2(src_path, samples_dir / dst_name)
        tag = "Hỗn hợp" if (n0 > 0 and n1 > 0) else ("An toàn" if n1 == 0 else "Vi phạm")
        out.append({"label": f"Mẫu {idx}: {tag}", "path": f"./samples/{dst_name}"})
    return out


def verify_parity(pt_path: Path, onnx_path: Path, output_format: str, dataset_dir: Path, imgsz: int, conf_thr: float) -> None:
    """Compare PyTorch vs ONNXRuntime predictions on 5 validation images."""
    pt_model = YOLO(str(pt_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    val_imgs = sorted((dataset_dir / "images" / "val").iterdir())[:5]

    max_count_diff = 0
    max_score_diff = 0.0
    for img_path in val_imgs:
        bgr = cv2.imread(str(img_path))
        pt_res = pt_model.predict(source=bgr, conf=conf_thr, iou=0.45, imgsz=imgsz, device="cpu", verbose=False)[0]
        pt_dets = []
        if pt_res.boxes is not None and len(pt_res.boxes) > 0:
            for box, sc, cid in zip(pt_res.boxes.xyxy.cpu().numpy(), pt_res.boxes.conf.cpu().numpy(), pt_res.boxes.cls.cpu().numpy()):
                pt_dets.append((int(cid), float(sc), *map(float, box)))

        tensor, scale, px, py, ow, oh = preprocess_onnx(bgr, imgsz)
        ort_out = sess.run(None, {input_name: tensor})[0]
        if output_format == "end2end":
            ort_dets = decode_end2end(ort_out, conf_thr, scale, px, py, ow, oh)
        else:
            ort_dets = decode_raw_xywh(ort_out, conf_thr, 0.45, scale, px, py, ow, oh)

        max_count_diff = max(max_count_diff, abs(len(pt_dets) - len(ort_dets)))
        if pt_dets and ort_dets:
            pt_top = max(d[1] for d in pt_dets)
            ort_top = max(d[1] for d in ort_dets)
            max_score_diff = max(max_score_diff, abs(pt_top - ort_top))
        print(f"  Parity {img_path.name}: PT={len(pt_dets)} dets | ONNX={len(ort_dets)} dets")

    print(f"Kiểm chứng đối chiếu PyTorch vs ONNX: max_count_diff={max_count_diff}, max_top_score_diff={max_score_diff:.5f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export models/final.pt sang docs/model/final.onnx.")
    parser.add_argument("--weights", type=Path, default=Path("models/final.pt"))
    parser.add_argument("--conf-file", type=Path, default=Path("models/conf.txt"))
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/model"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    conf_thr = float(args.conf_file.read_text(encoding="utf-8").strip())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dst = args.out_dir / "final.onnx"

    model = YOLO(str(args.weights))
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True, dynamic=False))
    shutil.move(str(exported), str(onnx_dst))

    sess = ort.InferenceSession(str(onnx_dst), providers=["CPUExecutionProvider"])
    out_meta = sess.get_outputs()[0]
    out_shape = list(out_meta.shape)
    output_format = "end2end" if (len(out_shape) == 3 and out_shape[2] == 6) else "raw_xywh"

    samples = select_sample_images(args.dataset, Path("docs/samples"))
    config = {
        "model_path": "./model/final.onnx",
        "imgsz": args.imgsz,
        "conf_threshold": conf_thr,
        "iou_threshold": 0.45,
        "classes": CLASSES,
        "output_format": output_format,
        "output_shape": out_shape,
        "samples": samples,
    }
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    size_mb = onnx_dst.stat().st_size / 1e6
    print(f"Đã export {onnx_dst} ({size_mb:.2f} MB), output_format={output_format}, shape={out_shape}")

    if args.verify:
        verify_parity(args.weights, onnx_dst, output_format, args.dataset, args.imgsz, conf_thr)


if __name__ == "__main__":
    main()
