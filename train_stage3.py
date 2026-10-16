"""
train_stage3.py: Stage 3 Training Runner with Rare-Class Oversampling,
Resolution Upscaling (imgsz=256), and Full Rotational Invariance.
"""

import os
import argparse
from pathlib import Path


def train_stage3(
    data_yaml: str = "configs/data_stage3.yaml",
    hyp_yaml: str = "configs/hyp_stage3.yaml",
    model_name: str = "runs/obb/runs/train/yolov8n_obb_20epochs/weights/best.pt",
    epochs: int = 15,
    imgsz: int = 256,
    batch: int = 32,
    device: str = "0",
    workers: int = 2,
    project: str = "runs/train",
    name: str = "stage3_upscaled_oversampled"
):
    """
    Executes Stage 3 training:
    - Oversampled CFCBK rare class representation
    - 256x256 resolution upscaling for small kilns
    - Rotational and flip geometric invariance
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("ultralytics is not installed.")

    print(f"[*] Initializing model: {model_name}")
    model = YOLO(model_name)

    print(f"[*] Starting Stage 3 training: imgsz={imgsz}, batch={batch}, epochs={epochs}...")
    print(f"    Data: {data_yaml}")
    print(f"    Hyp:  {hyp_yaml}")

    results = model.train(
        data=data_yaml,
        cfg=hyp_yaml,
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

    print("[+] Stage 3 Training Complete!")
    best_weights = os.path.join(project, name, "weights", "best.pt")
    print(f"[+] Best checkpoint saved at: {best_weights}")

    # Evaluate validation
    print("[*] Running validation...")
    val_results = model.val()
    if hasattr(val_results, "obb") and val_results.obb is not None:
        print(f"[+] Validation OBB mAP50-95: {val_results.obb.map:.4f}")
        print(f"[+] Validation OBB mAP50: {val_results.obb.map50:.4f}")

    return model, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3: Class Imbalance & Resolution Upscaling Training")
    parser.add_argument("--data", type=str, default="configs/data_stage3.yaml", help="Path to data yaml")
    parser.add_argument("--hyp", type=str, default="configs/hyp_stage3.yaml", help="Path to hyperparameters yaml")
    parser.add_argument("--model", type=str, default="runs/obb/runs/train/yolov8n_obb_20epochs/weights/best.pt", help="Initial weights")
    parser.add_argument("--epochs", type=int, default=15, help="Number of epochs")
    parser.add_argument("--imgsz", type=int, default=256, help="Upscaled image size (256 or 384)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device ('0') or 'cpu'")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--project", type=str, default="runs/train", help="Save directory")
    parser.add_argument("--name", type=str, default="stage3_upscaled_oversampled", help="Run name")
    args = parser.parse_args()

    train_stage3(
        data_yaml=args.data,
        hyp_yaml=args.hyp,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name
    )
