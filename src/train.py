"""Huấn luyện (fine-tune) mô hình phát hiện mũ bảo hộ YOLO26n trên CPU.

Hỗ trợ chạy các thí nghiệm so sánh công bằng (cùng seed, epochs, dữ liệu; chỉ đổi imgsz)
và tự động lưu trọng số tốt nhất + log ra khỏi runs/ khi truyền --save-final.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

from ultralytics import YOLO


def train_model(
    data_yaml: Path,
    weights: str,
    imgsz: int,
    epochs: int,
    batch: int,
    seed: int,
    exp_name: str,
    save_final: bool,
) -> dict:
    """Fine-tune YOLO on CPU and return summary validation metrics."""
    model = YOLO(weights)
    start = time.perf_counter()
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        seed=seed,
        patience=10,
        project="runs/detect",
        name=exp_name,
        exist_ok=True,
        plots=False,
        verbose=True,
    )
    elapsed_sec = time.perf_counter() - start
    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    results_csv = save_dir / "results.csv"

    # Đọc dòng có mAP50 cao nhất từ results.csv hoặc metrics từ kết quả val cuối cùng
    metrics = getattr(results, "results_dict", {})
    summary = {
        "exp_name": exp_name,
        "weights": weights,
        "imgsz": imgsz,
        "epochs": epochs,
        "seed": seed,
        "elapsed_sec": round(elapsed_sec, 1),
        "precision": round(float(metrics.get("metrics/precision(B)", 0.0)), 4),
        "recall": round(float(metrics.get("metrics/recall(B)", 0.0)), 4),
        "map50": round(float(metrics.get("metrics/mAP50(B)", 0.0)), 4),
        "map50_95": round(float(metrics.get("metrics/mAP50-95(B)", 0.0)), 4),
        "best_pt": str(best_pt),
        "results_csv": str(results_csv),
    }

    if save_final:
        Path("models").mkdir(parents=True, exist_ok=True)
        Path("docs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, Path("models/final.pt"))
        shutil.copy2(results_csv, Path("docs/train-log.csv"))
        print(f"Đã lưu models/final.pt ({Path('models/final.pt').stat().st_size / 1e6:.2f} MB) và docs/train-log.csv")

    return summary


def append_experiment_row(summary: dict, out_csv: Path = Path("docs/val-experiments.csv")) -> None:
    """Append or update an experiment row in docs/val-experiments.csv."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["exp_name", "weights", "imgsz", "epochs", "seed", "elapsed_sec", "precision", "recall", "map50", "map50_95"]
    rows: list[dict] = []
    if out_csv.exists():
        with out_csv.open("r", encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("exp_name") != summary["exp_name"]]
    rows.append({k: summary[k] for k in fieldnames})
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26n trên CPU.")
    parser.add_argument("--data", type=Path, default=Path("dataset/data.yaml"))
    parser.add_argument("--weights", type=str, default="yolo26n.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exp-name", type=str, default="exp_imgsz320")
    parser.add_argument("--save-final", action="store_true", help="Chép best.pt -> models/final.pt và results.csv -> docs/train-log.csv")
    args = parser.parse_args()

    summary = train_model(
        data_yaml=args.data,
        weights=args.weights,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        seed=args.seed,
        exp_name=args.exp_name,
        save_final=args.save_final,
    )
    append_experiment_row(summary)
    print("Kết quả val:", summary)


if __name__ == "__main__":
    main()
