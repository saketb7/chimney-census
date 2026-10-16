"""
train_baseline.py: Fast YOLO-OBB Baseline Training and Validation Script
for Chimney Census Hackathon (Stage 1).
"""

import os
import argparse
from pathlib import Path


def train_yolo_obb(
    data_yaml: str = "configs/data.yaml",
    model_name: str = "yolov8n-obb.pt",
    epochs: int = 15,
    imgsz: int = 128,
    batch: int = 32,
    device: str = "0",
    workers: int = 4,
    project: str = "runs/train",
    name: str = "baseline_yolo_obb"
):
    """
    Trains a lightweight YOLO-OBB baseline model on the Chimney Census dataset.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("ultralytics is not installed. Run 'pip install ultralytics' first.")

    print(f"[*] Initializing model: {model_name}")
    model = YOLO(model_name)

    print(f"[*] Starting training on {data_yaml} with imgsz={imgsz}, epochs={epochs}, batch={batch}, workers={workers}...")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        project=project,
        name=name,
        save=True,
        save_period=1,
        cos_lr=True,
        plots=True,
        verbose=True
    )

    print("[+] Baseline training complete!")
    print(f"[+] Best weights saved at: {os.path.join(project, name, 'weights', 'best.pt')}")

    # Run validation
    print("[*] Running validation...")
    val_results = model.val()
    if hasattr(val_results, "obb") and val_results.obb is not None:
        print(f"[+] Validation OBB mAP50-95: {val_results.obb.map:.4f}")
        print(f"[+] Validation OBB mAP50: {val_results.obb.map50:.4f}")
    elif hasattr(val_results, "box") and val_results.box is not None:
        print(f"[+] Validation Box mAP50-95: {val_results.box.map:.4f}")
        print(f"[+] Validation Box mAP50: {val_results.box.map50:.4f}")
    if hasattr(val_results, "results_dict"):
        print(f"[+] Validation Summary: {val_results.results_dict}")

    return model, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chimney Census YOLO-OBB Baseline Training")
    parser.add_argument("--data", type=str, default="configs/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n-obb.pt", help="Pretrained model weights")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=128, help="Image size (128 for baseline, 256/384 for Stage 3)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device ID ('0') or 'cpu'")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--project", type=str, default="runs/train", help="Save directory")
    parser.add_argument("--name", type=str, default="baseline_yolo_obb", help="Run name")
    args = parser.parse_args()

    train_yolo_obb(
        data_yaml=args.data,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name
    )
