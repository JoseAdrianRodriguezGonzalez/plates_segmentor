import argparse
import csv
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

from classic.evaluar import cargar_autos_split
from common.datos import a_pixeles, leer_yolo
from common.metricas import ap50, precision_recall_f1
from yolo.nms import filtrar_detecciones_nms

UMBRALES_NMS = (0.5, 0.6, 0.7)

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="outputs/yolo_det/train/weights/best.pt")
    p.add_argument("--csv", default="data/plates/plates.csv")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf_min", type=float, default=0.001)
    p.add_argument("--conf_f1", type=float, default=0.44)
    p.add_argument("--iou_sin_nms", type=float, default=0.999)
    p.add_argument("--max_det", type=int, default=1000)
    p.add_argument("--salida", default="outputs/yolo_det/ablacion_nms_val.csv")
    return p.parse_args()

# predice cajas (x1, y1, x2, y2, conf) para cada imagen de lista_val
def _predecir_lista(modelo, lista_val, imgsz, conf_min, iou_nms, max_det):
    preds = []
    for car_img, _, _ in lista_val:
        res = modelo.predict(
            source=str(car_img),
            imgsz=imgsz,
            conf=conf_min,
            iou=iou_nms,
            max_det=max_det,
            verbose=False,
        )[0]
        img_preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for caja, conf in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()):
                img_preds.append((caja[0], caja[1], caja[2], caja[3], float(conf)))
        preds.append(img_preds)
    return preds

# calcula AP50 y P/R/F1 en con_repetidas y sin_repetidas
def _medir(metodo, umbral_nms, preds_todas, reales_todas, idx_sin, conf_f1):
    filas = []
    for sub, indices in (("con_repetidas", list(range(len(reales_todas)))), ("sin_repetidas", idx_sin)):
        ps_raw = [preds_todas[i] for i in indices]
        rs = [reales_todas[i] for i in indices]
        ps_f1 = [[p for p in ps if p[4] >= conf_f1] for ps in ps_raw]
        ap = ap50(ps_raw, rs)
        prec, rec, f1 = precision_recall_f1(ps_f1, rs)
        fila = {
            "metodo": metodo,
            "iou_nms": umbral_nms,
            "subconjunto": sub,
            "imagenes": len(indices),
            "ap50": round(ap, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        filas.append(fila)
        print(
            f"metodo={metodo} iou_nms={umbral_nms:.1f} {sub} "
            f"ap50={ap:.4f} precision={prec:.4f} recall={rec:.4f} f1={f1:.4f}"
        )
    return filas

def main():
    args = parsear_args()
    # solo se evalua en val
    lista_val = cargar_autos_split(args.csv, "val")
    reales_todas = []
    for car_img, car_txt, _ in lista_val:
        with Image.open(car_img) as im:
            w, h = im.size
        reales_todas.append([a_pixeles(c, w, h) for c in leer_yolo(car_txt)])
    idx_sin = [i for i, (_, _, rep) in enumerate(lista_val) if not rep]

    modelo = YOLO(args.weights)
    # prediccion base con NMS desactivado (iou alto)
    preds_sin_nms = _predecir_lista(modelo, lista_val, args.imgsz, args.conf_min, args.iou_sin_nms, args.max_det)
    print(f"val_imagenes={len(lista_val)} sin_repetidas={len(idx_sin)} conf_f1={args.conf_f1} iou_sin_nms={args.iou_sin_nms}")

    filas = []
    for u in UMBRALES_NMS:
        preds_propio = [filtrar_detecciones_nms(ps, u) for ps in preds_sin_nms]
        filas.extend(_medir("propio", u, preds_propio, reales_todas, idx_sin, args.conf_f1))

        preds_ultra = _predecir_lista(modelo, lista_val, args.imgsz, args.conf_min, u, 300)
        filas.extend(_medir("ultralytics", u, preds_ultra, reales_todas, idx_sin, args.conf_f1))

    out_path = Path(args.salida)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    campos = ["metodo", "iou_nms", "subconjunto", "imagenes", "ap50", "precision", "recall", "f1"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)
    print(f"guardado: {out_path.as_posix()}")

if __name__ == "__main__":
    main()
