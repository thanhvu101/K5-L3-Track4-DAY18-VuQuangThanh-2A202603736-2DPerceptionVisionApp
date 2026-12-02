"""Vẽ lưới ảnh kèm bounding box nhãn YOLO để soát nhãn bằng mắt thường."""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import cv2
import numpy as np

CLASS_NAMES = {0: "helmet", 1: "no_helmet"}
CLASS_COLORS = {0: (34, 197, 94), 1: (59, 68, 239)}  # BGR: green / red
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def draw_yolo_boxes(img: np.ndarray, label_path: Path) -> np.ndarray:
    """Draw YOLO normalized boxes onto a copy of img."""
    canvas = img.copy()
    h, w = canvas.shape[:2]
    if not label_path.exists():
        return canvas
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = max(0, int((xc - bw / 2) * w))
        y1 = max(0, int((yc - bh / 2) * h))
        x2 = min(w - 1, int((xc + bw / 2) * w))
        y2 = min(h - 1, int((yc + bh / 2) * h))
        color = CLASS_COLORS.get(cls_id, (255, 255, 0))
        label = CLASS_NAMES.get(cls_id, str(cls_id))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return canvas


def make_grid(dataset_dir: Path, split: str, output_path: Path, max_images: int = 12, seed: int = 42) -> None:
    """Create a 4-column contact sheet of labeled images for a dataset split."""
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    rng = random.Random(seed)
    if len(images) > max_images:
        images = rng.sample(images, max_images)

    cell_w, cell_h = 320, 240
    cols = 4
    rows = max(1, (len(images) + cols - 1) // cols)
    grid = np.full((rows * cell_h, cols * cell_w, 3), 24, dtype=np.uint8)

    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        annotated = draw_yolo_boxes(img, lbl_dir / f"{img_path.stem}.txt")
        resized = cv2.resize(annotated, (cell_w, cell_h))
        cv2.putText(resized, img_path.name[:24], (8, cell_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1)
        r, c = divmod(idx, cols)
        grid[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = resized

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)
    print(f"Đã lưu lưới kiểm tra nhãn ({len(images)} ảnh {split}): {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo ảnh lưới kiểm tra nhãn YOLO.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", type=Path, default=Path("docs/label-check-test.jpg"))
    parser.add_argument("--max-images", type=int, default=12)
    args = parser.parse_args()
    make_grid(args.dataset, args.split, args.output, args.max_images)


if __name__ == "__main__":
    main()
