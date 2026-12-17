import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
import torch
from PIL import Image
from ultralytics import YOLO

from common.datos import a_pixeles, asociar_caja_real, leer_yolo
from common.metricas import ap50, iou, lprr, precision_recall_f1
from ocr.evaluar import edicion_y_confusiones
from ocr.mejoras import leer_placa_mejorada
from ocr.modelo import cargar_modelo_ocr

SEMILLAS_V2 = (42, 43, 44)
CONF_YOLO = 0.44
CONF_MIN_AP50 = 0.001
IOU_NMS_YOLO = 0.7
IMGSZ_YOLO = 640

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--confirmar", action="store_true")
    p.add_argument("--csv", default="data/plates/plates.csv")
    p.add_argument("--det_weights", default="outputs/yolo_det/train/weights/best.pt")
    p.add_argument("--ocr_exp_dir", default="outputs/ocr/exp")
    p.add_argument("--salida", default="outputs/final")
    return p.parse_args()

# carga autos unicos y placas anotadas del split pedido desde csv_path
def cargar_split(csv_path, split):
    assert split in ("train", "val", "test"), "split no valido"
    autos = {}
    placas = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["split"] != split:
                continue
            car_img = fila["image_path"].strip()
            car_txt = fila["annotation_path"].strip()
            lp_img = fila["lp_image_path"].strip()
            lp_txt = fila["lp_annotation_path"].strip()
            texto = fila["text"].strip()
            n_filas = int(fila["rows"]) if fila["rows"].strip() else 1
            rep = fila.get("repeated", "False").strip().lower() in ("true", "1")
            if car_img:
                if car_img not in autos:
                    autos[car_img] = [car_img, car_txt, rep]
                else:
                    autos[car_img][2] = autos[car_img][2] or rep
            if lp_img and lp_txt and texto:
                placas.append({
                    "image_path": car_img,
                    "annotation_path": car_txt,
                    "lp_image_path": lp_img,
                    "lp_annotation_path": lp_txt,
                    "text": texto,
                    "rows": n_filas,
                    "repeated": rep,
                })
    return sorted(autos.values(), key=lambda x: x[0]), placas

def _exactitud_caracter(preds, reales):
    ed = 0
    chars = 0
    for p, r in zip(preds, reales):
        d, _ = edicion_y_confusiones(r, p)
        ed += d
        chars += len(r)
    return max(0.0, 1.0 - ed / max(chars, 1))

# evalua yolo_crnn_v2 (YOLO11n + ensamble V2 s42/s43/s44 + TTA 5 vistas)
def evaluar_yolo_crnn_v2(lista_autos, placas, args):
    det_modelo = YOLO(args.det_weights)
    reales_det = []
    preds_raw = []
    reps_auto = []
    dets_fijas_por_auto = {}

    for car_img, car_txt, rep in lista_autos:
        img_path = Path(car_img)
        with Image.open(img_path) as im:
            w, h = im.size
        reales_det.append([a_pixeles(c, w, h) for c in leer_yolo(car_txt)])
        reps_auto.append(rep)

        res = det_modelo.predict(
            source=str(img_path),
            imgsz=IMGSZ_YOLO,
            conf=CONF_MIN_AP50,
            iou=IOU_NMS_YOLO,
            verbose=False,
        )[0]
        preds_img = []
        if res.boxes is not None and len(res.boxes) > 0:
            for caja, conf in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()):
                preds_img.append((caja[0], caja[1], caja[2], caja[3], float(conf)))
        preds_raw.append(preds_img)
        dets_fijas_por_auto[car_img] = sorted(
            [p for p in preds_img if p[4] >= CONF_YOLO],
            key=lambda x: x[4],
            reverse=True,
        )

    preds_opt = [[p for p in ps if p[4] >= CONF_YOLO] for ps in preds_raw]
    idx_auto_sin = [i for i, r in enumerate(reps_auto) if not r]

    por_auto = defaultdict(list)
    for pl in placas:
        if pl["image_path"]:
            por_auto[pl["image_path"]].append(pl)

    emparejamientos_e2e = []
    for car_img in sorted(por_auto):
        items = por_auto[car_img]
        car_txt = items[0]["annotation_path"]
        with Image.open(car_img) as im:
            car_rgb = im.convert("RGB")
            w, h = car_rgb.size
        cajas_gt = [a_pixeles(c, w, h) for c in leer_yolo(car_txt)]
        anotadas = {}
        for pl in items:
            idx_gt = asociar_caja_real(car_rgb, cajas_gt, pl["lp_image_path"])
            anotadas[idx_gt] = (pl["text"], pl["repeated"])

        dets = dets_fijas_por_auto.get(car_img, [])
        recortes_emp = {}
        for det in dets:
            mejor_iou = 0.0
            mejor_idx = -1
            for idx_gt, gt_box in enumerate(cajas_gt):
                if idx_gt in recortes_emp:
                    continue
                val = iou(det[:4], gt_box)
                if val > mejor_iou:
                    mejor_iou = val
                    mejor_idx = idx_gt
            if mejor_iou > 0.5:
                x1 = max(0, int(round(det[0])))
                y1 = max(0, int(round(det[1])))
                x2 = min(w, int(round(det[2])))
                y2 = min(h, int(round(det[3])))
                recortes_emp[mejor_idx] = car_rgb.crop((x1, y1, x2, y2)) if x2 > x1 and y2 > y1 else None

        for idx_gt, (gt_texto, rep) in anotadas.items():
            emparejamientos_e2e.append((gt_texto, rep, recortes_emp.get(idx_gt)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelos = []
    for semilla in SEMILLAS_V2:
        peso = Path(args.ocr_exp_dir) / f"V2_s{semilla}" / "best.pt"
        if not peso.exists():
            raise FileNotFoundError(f"falta peso CRNN V2: {peso.as_posix()}")
        modelos.append(cargar_modelo_ocr(peso, device))

    preds_real = []
    for pl in placas:
        with Image.open(pl["lp_image_path"]) as im:
            preds_real.append(leer_placa_mejorada(modelos, im.convert("RGB"), device, usar_tta=True, doble_lectura=False))
    reales_txt = [pl["text"] for pl in placas]
    filas_n = [pl["rows"] for pl in placas]
    reps_pl = [pl["repeated"] for pl in placas]

    preds_e2e = [
        leer_placa_mejorada(modelos, rec, device, usar_tta=True, doble_lectura=False) if rec is not None else ""
        for _, _, rec in emparejamientos_e2e
    ]
    reales_e2e = [t for t, _, _ in emparejamientos_e2e]
    reps_e2e = [r for _, r, _ in emparejamientos_e2e]

    idx_pl_sin = [i for i, r in enumerate(reps_pl) if not r]
    idx_e2e_sin = [i for i, r in enumerate(reps_e2e) if not r]

    filas_out = []
    for sub, idx_a, idx_p, idx_e in (
        ("con_repetidas", list(range(len(lista_autos))), list(range(len(placas))), list(range(len(emparejamientos_e2e)))),
        ("sin_repetidas", idx_auto_sin, idx_pl_sin, idx_e2e_sin),
    ):
        ap = ap50([preds_raw[i] for i in idx_a], [reales_det[i] for i in idx_a])
        prec, rec, f1 = precision_recall_f1([preds_opt[i] for i in idx_a], [reales_det[i] for i in idx_a])
        for nom, val in (("det_ap50", ap), ("det_precision", prec), ("det_recall", rec), ("det_f1", f1)):
            filas_out.append({
                "split": args.split,
                "pipeline": "yolo_crnn_v2",
                "subconjunto": sub,
                "metrica": nom,
                "valor": round(val, 4),
                "std": 0.0,
                "n": len(idx_a),
            })

        pr = [preds_real[i] for i in idx_p]
        rr = [reales_txt[i] for i in idx_p]
        fn = [filas_n[i] for i in idx_p]
        idx_f1 = [i for i, f in enumerate(fn) if f == 1]
        idx_f2 = [i for i, f in enumerate(fn) if f == 2]
        pe = [preds_e2e[i] for i in idx_e]
        re_t = [reales_e2e[i] for i in idx_e]

        metricas_ocr = (
            ("ocr_lprr_real", lprr(pr, rr)),
            ("ocr_acc_caracter", _exactitud_caracter(pr, rr)),
            ("ocr_lprr_filas1", lprr([pr[i] for i in idx_f1], [rr[i] for i in idx_f1]) if idx_f1 else 0.0),
            ("ocr_lprr_filas2", lprr([pr[i] for i in idx_f2], [rr[i] for i in idx_f2]) if idx_f2 else 0.0),
            ("e2e_lprr", lprr(pe, re_t)),
        )
        for nom, val in metricas_ocr:
            filas_out.append({
                "split": args.split,
                "pipeline": "yolo_crnn_v2",
                "subconjunto": sub,
                "metrica": nom,
                "valor": round(val, 4),
                "std": 0.0,
                "n": len(idx_p),
            })
    return filas_out

def main():
    args = parsear_args()
    if args.split == "test" and not args.confirmar:
        print("evaluacion en test bloqueada: usa --split test --confirmar")
        sys.exit(1)

    lista_autos, placas = cargar_split(args.csv, args.split)
    print(f"split={args.split} autos={len(lista_autos)} placas={len(placas)}")

    filas = evaluar_yolo_crnn_v2(lista_autos, placas, args)
    for f in filas:
        print(f"{f['pipeline']} {f['subconjunto']} {f['metrica']}={f['valor']:.4f} n={f['n']}")

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    csv_out = salida / f"metricas_{args.split}_v2.csv"
    campos = ["split", "pipeline", "subconjunto", "metrica", "valor", "std", "n"]
    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)
    print(f"guardado: {csv_out.as_posix()}")

if __name__ == "__main__":
    main()
