import argparse
import time
from pathlib import Path
import torch
from ultralytics import YOLO

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="outputs/yolo_det/data.yaml")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--project", default="outputs/yolo_det")
    p.add_argument("--name", default="train")
    return p.parse_args()

def main():
    args = parsear_args()
    print(f"device: {args.device}")
    print(f"model: {args.model} imgsz={args.imgsz} epochs={args.epochs} patience={args.patience} batch={args.batch} seed={args.seed}")

    modelo = YOLO(args.model)
    inicio = time.perf_counter()
    resultados = modelo.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        seed=args.seed,
        workers=args.workers,
        device=args.device,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        deterministic=True,
        degrees=10.0,
        translate=0.1,
        scale=0.3,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        fliplr=0.0,
        flipud=0.0,
    )
    duracion = time.perf_counter() - inicio
    print(f"tiempo_segundos: {duracion:.2f}")
    print(f"save_dir: {resultados.save_dir}")

if __name__ == "__main__":
    main()
