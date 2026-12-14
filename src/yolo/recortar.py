import argparse
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

EXT_IMG = {".jpg", ".jpeg", ".png", ".bmp"}

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("entrada")
    p.add_argument("--weights", default="outputs/yolo_det/train/weights/best.pt")
    p.add_argument("--salida", default="outputs/yolo_det/recortes")
    p.add_argument("--conf", type=float, default=0.44)
    p.add_argument("--iou_nms", type=float, default=0.7)
    p.add_argument("--imgsz", type=int, default=640)
    return p.parse_args()

def main():
    args = parsear_args()
    entrada = Path(args.entrada)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    if entrada.is_file():
        imagenes = [entrada]
    elif entrada.is_dir():
        imagenes = sorted(p for p in entrada.iterdir() if p.is_file() and p.suffix.lower() in EXT_IMG)
    else:
        raise FileNotFoundError(f"no existe {entrada}")

    modelo = YOLO(args.weights)
    total_recortes = 0
    for img_path in imagenes:
        res = modelo.predict(
            source=str(img_path),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou_nms,
            verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        cajas = list(zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()))
        cajas.sort(key=lambda x: x[1], reverse=True)
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            for idx, (caja, _) in enumerate(cajas):
                x1 = max(0, int(round(caja[0])))
                y1 = max(0, int(round(caja[1])))
                x2 = min(w, int(round(caja[2])))
                y2 = min(h, int(round(caja[3])))
                if x2 <= x1 or y2 <= y1:
                    continue
                recorte = rgb.crop((x1, y1, x2, y2))
                recorte.save(salida / f"{img_path.stem}_p{idx}.jpg")
                total_recortes += 1

    print(f"imagenes procesadas: {len(imagenes)}")
    print(f"recortes guardados: {total_recortes}")
    print(f"carpeta salida: {salida.as_posix()}")

if __name__ == "__main__":
    main()
