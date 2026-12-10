import argparse
import csv
import shutil
from pathlib import Path
from PIL import Image, ImageDraw
from ultralytics import YOLO

from common.datos import a_pixeles, leer_yolo
from common.metricas import ap50, iou, precision_recall_f1

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="outputs/yolo_det/train/weights/best.pt")
    p.add_argument("--csv", default="data/plates/plates.csv")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf_min", type=float, default=0.001)
    p.add_argument("--iou_nms", type=float, default=0.7)
    p.add_argument("--salida", default="outputs/yolo_det/ejemplos")
    return p.parse_args()

# cuenta tp, fp y fn para una imagen con IoU > 0.5
def analizar_imagen(preds_img, reales_img):
    ordenadas = sorted(preds_img, key=lambda p: p[4], reverse=True)
    usadas = set()
    tp = 0
    fp = 0
    for pred in ordenadas:
        mejor_iou = 0.0
        mejor_idx = -1
        for idx, real in enumerate(reales_img):
            if idx in usadas:
                continue
            val = iou(pred[:4], real)
            if val > mejor_iou:
                mejor_iou = val
                mejor_idx = idx
        if mejor_iou > 0.5:
            usadas.add(mejor_idx)
            tp += 1
        else:
            fp += 1
    fn = len(reales_img) - len(usadas)
    return tp, fp, fn

# dibuja cajas reales en verde y predicciones en rojo
def dibujar_cajas(img_path, reales_img, preds_img, destino):
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
    dib = ImageDraw.Draw(rgb)
    for x1, y1, x2, y2 in reales_img:
        dib.rectangle([x1, y1, x2, y2], outline=(0, 220, 0), width=3)
    for x1, y1, x2, y2, conf in preds_img:
        dib.rectangle([x1, y1, x2, y2], outline=(230, 30, 30), width=2)
        dib.text((x1 + 2, max(0, y1 - 12)), f"{conf:.2f}", fill=(230, 30, 30))
    destino.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(destino)

def main():
    args = parsear_args()
    salida = Path(args.salida)

    # cargar solo imagenes unicas del split solicitado y su bandera repeated
    val_items = {}
    with Path(args.csv).open("r", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["split"] != args.split:
                continue
            car_img = fila["image_path"].strip()
            if not car_img:
                continue
            rep = fila.get("repeated", "False").strip().lower() in ("true", "1")
            if car_img not in val_items:
                val_items[car_img] = [car_img, fila["annotation_path"].strip(), rep]
            else:
                val_items[car_img][2] = val_items[car_img][2] or rep
    lista_val = sorted(val_items.values(), key=lambda x: x[0])

    modelo = YOLO(args.weights)
    reales_todas = []
    preds_todas = []
    tamanos = []
    repetidas = []

    for car_img, car_txt, rep in lista_val:
        img_path = Path(car_img)
        with Image.open(img_path) as im:
            ancho, alto = im.size
        tamanos.append((ancho, alto))
        repetidas.append(rep)
        reales_img = [a_pixeles(c, ancho, alto) for c in leer_yolo(car_txt)]
        reales_todas.append(reales_img)

        res = modelo.predict(
            source=str(img_path),
            imgsz=args.imgsz,
            conf=args.conf_min,
            iou=args.iou_nms,
            verbose=False,
        )[0]
        preds_img = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            for caja, conf in zip(xyxy, confs):
                preds_img.append((caja[0], caja[1], caja[2], caja[3], float(conf)))
        preds_todas.append(preds_img)

    ap_all = ap50(preds_todas, reales_todas)
    mejor_umbral = 0.05
    mejor_f1 = -1.0
    mejor_pr = (0.0, 0.0, 0.0)
    for paso in range(1, 100):
        umbral = paso / 100.0
        filtradas = [[p for p in ps if p[4] >= umbral] for ps in preds_todas]
        prec, rec, f1 = precision_recall_f1(filtradas, reales_todas)
        if f1 > mejor_f1:
            mejor_f1 = f1
            mejor_umbral = umbral
            mejor_pr = (prec, rec, f1)

    preds_opt = [[p for p in ps if p[4] >= mejor_umbral] for ps in preds_todas]

    # metricas sin repetidas usando el mismo umbral elegido en val
    idx_sin = [i for i, r in enumerate(repetidas) if not r]
    preds_sin_raw = [preds_todas[i] for i in idx_sin]
    reales_sin = [reales_todas[i] for i in idx_sin]
    preds_sin_opt = [preds_opt[i] for i in idx_sin]
    ap_sin = ap50(preds_sin_raw, reales_sin)
    pr_sin = precision_recall_f1(preds_sin_opt, reales_sin)

    if salida.exists():
        shutil.rmtree(salida)
    salida.mkdir(parents=True, exist_ok=True)

    fallos = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    for idx, ((car_img, _, rep), reales_img, preds_img, (w, h)) in enumerate(
        zip(lista_val, reales_todas, preds_opt, tamanos)
    ):
        tp, fp, fn = analizar_imagen(preds_img, reales_img)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        img_path = Path(car_img)
        if idx < 20:
            dibujar_cajas(img_path, reales_img, preds_img, salida / f"ejemplo_{idx + 1:02d}_{img_path.stem}.png")
        if fp > 0 or fn > 0:
            dibujar_cajas(img_path, reales_img, preds_img, salida / f"fallo_{img_path.stem}.png")
            fallos.append((car_img, rep, len(reales_img), len(preds_img), tp, fp, fn))

    print(f"imagenes_val: {len(lista_val)} sin_repetidas: {len(idx_sin)}")
    print(f"nms_iou: {args.iou_nms} conf_min_ap50: {args.conf_min} umbral_optimo: {mejor_umbral:.2f}")
    print(f"con_repetidas ap50={ap_all:.4f} precision={mejor_pr[0]:.4f} recall={mejor_pr[1]:.4f} f1={mejor_pr[2]:.4f}")
    print(f"sin_repetidas ap50={ap_sin:.4f} precision={pr_sin[0]:.4f} recall={pr_sin[1]:.4f} f1={pr_sin[2]:.4f}")
    print(f"tp: {total_tp} fp: {total_fp} fn: {total_fn} imagenes_fallo: {len(fallos)}")
    for car_img, rep, n_gt, n_pr, tp, fp, fn in fallos:
        print(f"fallo {car_img} rep={rep} gt={n_gt} pred={n_pr} tp={tp} fp={fp} fn={fn}")

if __name__ == "__main__":
    main()
