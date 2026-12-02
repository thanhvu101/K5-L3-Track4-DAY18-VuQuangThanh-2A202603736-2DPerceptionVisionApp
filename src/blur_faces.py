"""Làm mờ khuôn mặt tự động trong ảnh tự chụp bằng OpenCV Haar Cascade.

Dùng để bảo vệ quyền riêng tư theo RULES.md trước khi đưa ảnh minh họa lên repo.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def blur_faces_in_image(image_path: Path, output_path: Path, scale_factor: float = 1.1, min_neighbors: int = 5) -> int:
    """Detect and Gaussian-blur faces in a single image; returns number of faces blurred."""
    img = cv2.imread(str(image_path))
    if img is None:
        return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    faces = face_cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=(24, 24))
    for (x, y, w, h) in faces:
        roi = img[y : y + h, x : x + w]
        ksize = max(15, (min(w, h) // 3) | 1)
        img[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (ksize, ksize), 0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img)
    return len(faces)


def main() -> None:
    parser = argparse.ArgumentParser(description="Làm mờ khuôn mặt trong thư mục ảnh.")
    parser.add_argument("--input", type=Path, required=True, help="Thư mục chứa ảnh đầu vào")
    parser.add_argument("--output", type=Path, default=None, help="Thư mục lưu ảnh (mặc định ghi đè tại chỗ)")
    args = parser.parse_args()

    out_dir = args.output or args.input
    images = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    total_faces = 0
    for img_path in images:
        count = blur_faces_in_image(img_path, out_dir / img_path.name)
        total_faces += count
        print(f"{img_path.name}: {count} khuôn mặt đã làm mờ")
    print(f"Hoàn tất: {len(images)} ảnh, tổng {total_faces} vùng khuôn mặt đã làm mờ.")


if __name__ == "__main__":
    main()
