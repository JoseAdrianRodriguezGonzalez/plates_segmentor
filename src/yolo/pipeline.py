import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

from common.datos import a_pixeles, asociar_caja_real, leer_yolo
from common.metricas import iou, lprr
from ocr.modelo import cargar_modelo_ocr, leer_placa

EXT_IMG = {".jpg", ".jpeg", ".png", ".bmp"}

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("entrada", nargs="?", default=None)
    p.add_argument("--evaluar_val", action="store_true")
    p.add_argument("--det_weights", default="outputs/yolo_det/train/weights/best.pt")
    p.add_argument("--ocr_weights", default="outputs/ocr/final/best.pt")
    p.add_argument("--conf", type=float, default=0.44)
    p.add_argument("--iou_nms", type=float, default=0.7)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--csv", default="data/plates/plates.csv")
    p.add_argument("--salida", default="outputs/pipeline")
    p.add_argument("--registro", default="outputs/registro.csv")
    return p.parse_args()

# detecta placas en imagen completa y lee cada recorte con el CRNN
def detectar_y_leer(det_modelo, ocr_modelo, img_path, device, imgsz, conf, iou_nms):
    res = det_modelo.predict(
        source=str(img_path),
        imgsz=imgsz,
        conf=conf,
        iou=iou_nms,
        verbose=False,
    )[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []
    cajas = list(zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()))
    cajas.sort(key=lambda x: x[1], reverse=True)
    salida = []
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        for caja, score in cajas:
            x1 = max(0, int(round(caja[0])))
            y1 = max(0, int(round(caja[1])))
            x2 = min(w, int(round(caja[2])))
            y2 = min(h, int(round(caja[3])))
            if x2 <= x1 or y2 <= y1:
                continue
            recorte = rgb.crop((x1, y1, x2, y2))
            texto = leer_placa(ocr_modelo, recorte, device)
            salida.append((caja[0], caja[1], caja[2], caja[3], float(score), texto))
    return salida

# dibuja cajas y textos y agrega las detecciones a outputs/registro.csv
def procesar_entrada(entrada, det_modelo, ocr_modelo, device, args):
    ruta = Path(entrada)
    if ruta.is_file():
        imagenes = [ruta]
    elif ruta.is_dir():
        imagenes = sorted(p for p in ruta.iterdir() if p.is_file() and p.suffix.lower() in EXT_IMG)
    else:
        raise FileNotFoundError(f"no existe {ruta}")

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    reg_path = Path(args.registro)
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    nuevo_reg = not reg_path.exists()

    filas_reg = []
    for img_path in imagenes:
        dets = detectar_y_leer(det_modelo, ocr_modelo, img_path, device, args.imgsz, args.conf, args.iou_nms)
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        dib = ImageDraw.Draw(rgb)
        fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for x1, y1, x2, y2, score, texto in dets:
            dib.rectangle([x1, y1, x2, y2], outline=(0, 220, 0), width=3)
            dib.text((x1 + 2, max(0, y1 - 14)), f"{texto} {score:.2f}", fill=(0, 220, 0))
            filas_reg.append({
                "fecha": fecha,
                "archivo": img_path.as_posix(),
                "texto": texto,
                "confianza": f"{score:.4f}",
            })
            print(f"{img_path.as_posix()} texto={texto} conf={score:.4f}")
        out_img = salida / f"{img_path.stem}_pred.png"
        rgb.save(out_img)

    with reg_path.open("a", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=["fecha", "archivo", "texto", "confianza"])
        if nuevo_reg:
            escritor.writeheader()
        escritor.writerows(filas_reg)

    print(f"imagenes procesadas: {len(imagenes)} detecciones registradas: {len(filas_reg)}")
    print(f"registro: {reg_path.as_posix()}")

# evaluacion extremo a extremo en un split con y sin placas repetidas
def evaluar_val(det_modelo, ocr_modelo, device, args, verbose=True, split="val"):
    por_auto = defaultdict(list)
    sin_texto = 0
    with Path(args.csv).open("r", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["split"] != split:
                continue
            car_img = fila["image_path"].strip()
            if not car_img:
                continue
            texto = fila["text"].strip()
            if not texto:
                sin_texto += 1
                continue
            n_filas = int(fila["rows"]) if fila["rows"].strip() else 1
            rep = fila.get("repeated", "False").strip().lower() in ("true", "1")
            por_auto[car_img].append((fila["annotation_path"].strip(), fila["lp_image_path"].strip(), texto, n_filas, rep))

    preds_all, reales_all = [], []
    preds_sin, reales_sin = [], []
    preds_det, reales_det = [], []
    no_detectadas = 0

    for car_img in sorted(por_auto):
        items = por_auto[car_img]
        car_txt = items[0][0]
        img_path = Path(car_img)
        with Image.open(img_path) as im:
            car_rgb = im.convert("RGB")
            w, h = car_rgb.size
        cajas_gt = [a_pixeles(c, w, h) for c in leer_yolo(car_txt)]

        anotadas = {}
        for _, lp_img, texto, n_filas, rep in items:
            idx_gt = asociar_caja_real(car_rgb, cajas_gt, lp_img)
            anotadas[idx_gt] = (texto, n_filas, rep)

        dets = detectar_y_leer(det_modelo, ocr_modelo, img_path, device, args.imgsz, args.conf, args.iou_nms)

        emparejado = {}
        for det in dets:
            mejor_iou = 0.0
            mejor_idx = -1
            for idx_gt, gt_box in enumerate(cajas_gt):
                if idx_gt in emparejado:
                    continue
                val = iou(det[:4], gt_box)
                if val > mejor_iou:
                    mejor_iou = val
                    mejor_idx = idx_gt
            if mejor_iou > 0.5:
                emparejado[mejor_idx] = det[5]

        for idx_gt, (gt_texto, _, rep) in anotadas.items():
            reales_all.append(gt_texto)
            if not rep:
                reales_sin.append(gt_texto)
            if idx_gt in emparejado:
                pred_texto = emparejado[idx_gt]
                preds_all.append(pred_texto)
                preds_det.append(pred_texto)
                reales_det.append(gt_texto)
                if not rep:
                    preds_sin.append(pred_texto)
            else:
                preds_all.append("")
                if not rep:
                    preds_sin.append("")
                no_detectadas += 1

    lprr_all = lprr(preds_all, reales_all)
    lprr_sin = lprr(preds_sin, reales_sin)
    lprr_det = lprr(preds_det, reales_det)
    if verbose:
        print(f"val_placas_evaluadas: {len(reales_all)} sin_repetidas: {len(reales_sin)} omitidas_sin_texto: {sin_texto}")
        print(f"conf_detector: {args.conf} nms_iou: {args.iou_nms} detectadas: {len(reales_det)} no_detectadas: {no_detectadas}")
        print(f"con_repetidas lprr_e2e={lprr_all:.4f} lprr_en_detectadas={lprr_det:.4f}")
        print(f"sin_repetidas lprr_e2e={lprr_sin:.4f}")
    return {
        "lprr_e2e": lprr_all,
        "lprr_e2e_sin_rep": lprr_sin,
        "lprr_det": lprr_det,
        "detectadas": len(reales_det),
        "no_detectadas": no_detectadas,
    }

def main():
    args = parsear_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det_modelo = YOLO(args.det_weights)
    ocr_modelo = cargar_modelo_ocr(args.ocr_weights, device)

    if args.evaluar_val:
        evaluar_val(det_modelo, ocr_modelo, device, args, verbose=True)
    elif args.entrada:
        procesar_entrada(args.entrada, det_modelo, ocr_modelo, device, args)
    else:
        print("indica una imagen/carpeta o usa --evaluar_val")

if __name__ == "__main__":
    main()
