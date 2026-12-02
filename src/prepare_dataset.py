"""Chuẩn bị, làm sạch, khử trùng lặp (dHash) và chia tập dữ liệu theo nguồn.

Nguồn công khai:
- keremberke/hard-hat-detection (Roboflow Hard Hats, CC BY 4.0)
  https://huggingface.co/datasets/keremberke/hard-hat-detection
  https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5

Hỗ trợ đọc thêm ảnh tự chụp đặt tại raw_data/self_captured/ để đưa vào tập test.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image
import yaml

REPO_ID = "keremberke/hard-hat-detection"
ZIP_FILENAME = "data/test.zip"
RAW_DIR = Path("raw_data/keremberke_hardhat")
SELF_CAPTURED_DIR = Path("raw_data/self_captured")
DATASET_DIR = Path("dataset")
CLASSES = ["helmet", "no_helmet"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# Lọc riêng tập con SHWD (00xxxx) có quy chuẩn gán nhãn đồng nhất (full-head / head+helmet),
# chia tách rạch ròi theo cụm ID tuần tự để tránh rò rỉ dữ liệu giữa train / val / test.
SPLIT_BY_SOURCE = {
    "train": {"shwd_batch_0001_4000"},
    "val": {"shwd_batch_4001_5500"},
    "test": {"shwd_batch_5501_plus", "self_captured"},
}

TARGET_COUNTS = {"train": 350, "val": 90, "test": 90}


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(gray.get_flattened_data() if hasattr(gray, "get_flattened_data") else gray.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit dHash integers."""
    return (a ^ b).bit_count()


def infer_source_group(filename: str) -> str | None:
    """Select SHWD 00xxxx images and group them into disjoint sequential batch sources."""
    if not (filename.startswith("00") and filename[:6].isdigit()):
        return None
    img_id = int(filename[:6])
    if img_id <= 4000:
        return "shwd_batch_0001_4000"
    if img_id <= 5500:
        return "shwd_batch_4001_5500"
    return "shwd_batch_5501_plus"


def ensure_raw_zip(raw_dir: Path) -> Path:
    """Ensure raw_data/keremberke_hardhat/test.zip exists locally."""
    zip_path = raw_dir / "test.zip"
    if zip_path.exists() and zip_path.stat().st_size > 1_000_000:
        return zip_path
    raw_dir.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(REPO_ID, ZIP_FILENAME, repo_type="dataset")
    shutil.copy2(cached, zip_path)
    return zip_path


def coco_to_yolo_lines(anns: list[dict], width: int, height: int, min_box_px: int = 12) -> list[str]:
    """Convert COCO bbox annotations to normalized YOLO format for 2 classes."""
    lines: list[str] = []
    for a in anns:
        cat_id = int(a["category_id"])
        if cat_id not in (0, 1):
            continue
        x, y, bw, bh = map(float, a["bbox"])
        if bw < min_box_px or bh < min_box_px:
            continue
        xc = min(max((x + bw / 2.0) / width, 0.0), 1.0)
        yc = min(max((y + bh / 2.0) / height, 0.0), 1.0)
        nw = min(max(bw / width, 0.0), 1.0)
        nh = min(max(bh / height, 0.0), 1.0)
        if nw <= 0.0 or nh <= 0.0:
            continue
        lines.append(f"{cat_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
    return lines


def load_self_captured(self_dir: Path) -> list[dict]:
    """Load optional user-captured images and YOLO .txt labels into test pool."""
    items: list[dict] = []
    if not self_dir.exists():
        return items
    for img_path in sorted(p for p in self_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
        lbl_path = img_path.with_suffix(".txt")
        if not lbl_path.exists():
            continue
        raw_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        valid_lines: list[str] = []
        cls_counts = Counter()
        for ln in raw_lines:
            parts = ln.split()
            if len(parts) != 5:
                continue
            cid = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:])
            if cid in (0, 1) and 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0:
                valid_lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                cls_counts[cid] += 1
        if not valid_lines:
            continue
        img_bytes = img_path.read_bytes()
        with Image.open(io.BytesIO(img_bytes)) as im:
            dhash = compute_dhash(im)
        items.append({
            "filename": f"self_{img_path.name}",
            "source": "self_captured",
            "split": "test",
            "dhash": dhash,
            "bytes": img_bytes,
            "yolo_lines": valid_lines,
            "num_helmet": cls_counts[0],
            "num_no_helmet": cls_counts[1],
            "origin": "self_captured",
        })
    return items


def select_balanced(candidates: list[dict], target: int, rng: random.Random) -> list[dict]:
    """Select up to target samples while preserving both helmet and no_helmet representation."""
    if len(candidates) <= target:
        return list(candidates)
    with_violation = [c for c in candidates if c["num_no_helmet"] > 0]
    helmet_only = [c for c in candidates if c["num_no_helmet"] == 0]
    rng.shuffle(with_violation)
    rng.shuffle(helmet_only)
    # Prioritize images containing no_helmet so both classes stay balanced
    take_viol = min(len(with_violation), max(target // 2, target - len(helmet_only)))
    chosen = with_violation[:take_viol] + helmet_only[: max(0, target - take_viol)]
    if len(chosen) < target:
        chosen.extend(with_violation[take_viol : take_viol + (target - len(chosen))])
    rng.shuffle(chosen)
    return chosen[:target]


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuẩn bị dataset PPE (chia theo nguồn + dHash).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dedup-dist", type=int, default=8, help="Ngưỡng Hamming dHash khử trùng lặp")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    zip_path = ensure_raw_zip(RAW_DIR)

    # Clear previous generated split files while keeping dataset dir clean
    for sub in ("images", "labels"):
        target_dir = DATASET_DIR / sub
        if target_dir.exists():
            shutil.rmtree(target_dir)
        for split in ("train", "val", "test"):
            (target_dir / split).mkdir(parents=True, exist_ok=True)

    source_to_split = {src: split for split, srcs in SPLIT_BY_SOURCE.items() for src in srcs}
    pool_by_split: dict[str, list[dict]] = defaultdict(list)

    # 1. Load optional self-captured images (highest priority for test)
    self_items = load_self_captured(SELF_CAPTURED_DIR)
    seen_hashes: list[int] = []
    for item in self_items:
        seen_hashes.append(item["dhash"])
        pool_by_split["test"].append(item)

    # 2. Load and filter public COCO annotations from zip
    with zipfile.ZipFile(zip_path) as zf:
        coco = json.loads(zf.read("_annotations.coco.json"))
        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for a in coco["annotations"]:
            anns_by_img[int(a["image_id"])].append(a)

        images_meta = list(coco["images"])
        rng.shuffle(images_meta)

        for im_meta in images_meta:
            fn = im_meta["file_name"]
            src = infer_source_group(fn)
            split = source_to_split.get(src)
            if split is None:
                continue
            yolo_lines = coco_to_yolo_lines(anns_by_img[int(im_meta["id"])], im_meta["width"], im_meta["height"])
            if not yolo_lines:
                continue
            img_bytes = zf.read(fn)
            with Image.open(io.BytesIO(img_bytes)) as im:
                dhash = compute_dhash(im)
            if any(hamming_distance(dhash, h) <= args.dedup_dist for h in seen_hashes):
                continue
            seen_hashes.append(dhash)
            cls_counts = Counter(int(ln.split()[0]) for ln in yolo_lines)
            pool_by_split[split].append({
                "filename": fn,
                "source": src,
                "split": split,
                "dhash": dhash,
                "bytes": img_bytes,
                "yolo_lines": yolo_lines,
                "num_helmet": cls_counts[0],
                "num_no_helmet": cls_counts[1],
                "origin": "keremberke/hard-hat-detection (CC BY 4.0)",
            })

    # 3. Curate balanced counts per split
    final_rows: list[dict] = []
    split_hashes: dict[str, list[int]] = defaultdict(list)
    split_sources: dict[str, set[str]] = defaultdict(set)

    for split in ("train", "val", "test"):
        chosen = select_balanced(pool_by_split[split], TARGET_COUNTS[split], rng)
        for idx, item in enumerate(chosen):
            stem = f"{split}_{idx:04d}_{item['source']}"
            ext = Path(item["filename"]).suffix.lower() or ".jpg"
            out_img_name = f"{stem}{ext}"
            out_lbl_name = f"{stem}.txt"
            (DATASET_DIR / "images" / split / out_img_name).write_bytes(item["bytes"])
            (DATASET_DIR / "labels" / split / out_lbl_name).write_text(
                "\n".join(item["yolo_lines"]) + "\n", encoding="utf-8"
            )
            split_hashes[split].append(item["dhash"])
            split_sources[split].add(item["source"])
            final_rows.append({
                "filename": out_img_name,
                "original_name": item["filename"],
                "source": item["source"],
                "origin": item["origin"],
                "split": split,
                "dhash": f"{item['dhash']:016x}",
                "num_helmet": item["num_helmet"],
                "num_no_helmet": item["num_no_helmet"],
            })

    # Assert zero source leakage across splits
    assert split_sources["train"].isdisjoint(split_sources["val"]), "Rò rỉ nguồn giữa train và val!"
    assert split_sources["train"].isdisjoint(split_sources["test"]), "Rò rỉ nguồn giữa train và test!"
    assert split_sources["val"].isdisjoint(split_sources["test"]), "Rò rỉ nguồn giữa val và test!"

    # Write manifest.csv and data.yaml
    manifest_path = DATASET_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "original_name", "source", "origin", "split", "dhash", "num_helmet", "num_no_helmet"],
        )
        writer.writeheader()
        writer.writerows(final_rows)

    data_yaml = {
        "path": "dataset",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASSES),
        "names": CLASSES,
    }
    (DATASET_DIR / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    # Summary print
    for split in ("train", "val", "test"):
        rows = [r for r in final_rows if r["split"] == split]
        h_cnt = sum(r["num_helmet"] for r in rows)
        nh_cnt = sum(r["num_no_helmet"] for r in rows)
        srcs = sorted(split_sources[split])
        print(f"{split:5s}: {len(rows):3d} ảnh | helmet={h_cnt:4d}, no_helmet={nh_cnt:4d} | nguồn={srcs}")
    print(f"Đã ghi {manifest_path} và {DATASET_DIR / 'data.yaml'}")


if __name__ == "__main__":
    main()
