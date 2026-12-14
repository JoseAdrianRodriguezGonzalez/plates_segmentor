import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

from classic.localizar import PARAMS, localizar_placas, recortar_candidato
from common.datos import a_pixeles, leer_yolo
from common.metricas import iou, precision_recall_f1

MODOS_ABLACION = ("blackhat", "sobel", "ambos", "ambos_tophat")

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--modo", default=None, choices=list(MODOS_ABLACION))
    p.add_argument("--ablacion", action="store_true")
    p.add_argument("--guardar_hojas", action="store_true")
    p.add_argument("--csv", default="data/plates/plates.csv")
    p.add_argument("--salida", default="outputs/classic")
    p.add_argument("--limite", type=int, default=0)
    return p.parse_args()

# lee imagen BGR tolerando acentos en rutas de Windows
def leer_bgr(ruta):
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)

# lee imagenes unicas de autos de un split con bandera repeated
def cargar_autos_split(csv_path, split, limite=0):
    assert split in ("train", "val", "test"), "split no valido"
    items = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["split"] != split:
                continue
            car_img = fila["image_path"].strip()
            if not car_img:
                continue
            rep = fila.get("repeated", "False").strip().lower() in ("true", "1")
            if car_img not in items:
                items[car_img] = [car_img, fila["annotation_path"].strip(), rep]
            else:
                items[car_img][2] = items[car_img][2] or rep
    lista = sorted(items.values(), key=lambda x: x[0])
    if limite > 0:
        lista = lista[:limite]
    return lista

# calcula recall top-k emparejando cada caja real una sola vez con IoU > 0.5
def recall_topk(preds_topk, reales_todas):
    tp = 0
    total = 0
    for preds_img, reales_img in zip(preds_topk, reales_todas):
        total += len(reales_img)
        usadas = set()
        for pred in preds_img:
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
    return tp / total if total > 0 else 0.0

def _a_celda(arr, ancho, alto):
    if arr.ndim == 2:
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    w, h = im.size
    escala = min(ancho / max(w, 1), alto / max(h, 1))
    nw = max(1, int(round(w * escala)))
    nh = max(1, int(round(h * escala)))
    return im.resize((nw, nh), Image.BILINEAR)

def guardar_etapas(ejemplos_etapas, destino):
    cols = ["original", "gris", "clahe", "bilateral", "mapa", "binaria", "morfologia", "candidatos"]
    cw, ch, cab = 200, 140, 22
    hoja = Image.new("RGB", (len(cols) * cw, len(ejemplos_etapas) * ch + cab), (255, 255, 255))
    dib = ImageDraw.Draw(hoja)
    for ci, titulo in enumerate(cols):
        dib.text((ci * cw + 6, 4), titulo, fill=(0, 0, 0))
    for ri, (nombre, etapas, cands, reales) in enumerate(ejemplos_etapas):
        oy = cab + ri * ch
        vis = etapas["bgr"].copy()
        esc = etapas["escala"]
        for x1, y1, x2, y2 in reales:
            cv2.rectangle(vis, (int(x1 * esc), int(y1 * esc)), (int(x2 * esc), int(y2 * esc)), (0, 220, 0), 2)
        for idx, c in enumerate(cands[:5]):
            x1, y1, x2, y2 = c["caja"]
            col = (0, 0, 240) if idx == 0 else (240, 120, 0)
            cv2.rectangle(vis, (int(x1 * esc), int(y1 * esc)), (int(x2 * esc), int(y2 * esc)), col, 2)
        imgs = [
            etapas["bgr"],
            etapas["gris"],
            etapas["clahe"],
            etapas["bilateral"],
            etapas["mapa"],
            etapas["binaria"],
            etapas["morfologia"],
            vis,
        ]
        for ci, arr in enumerate(imgs):
            celda = _a_celda(arr, cw - 8, ch - 20)
            px = ci * cw + (cw - celda.width) // 2
            py = oy + 16 + (ch - 18 - celda.height) // 2
            hoja.paste(celda, (px, py))
            dib.rectangle([ci * cw, oy, (ci + 1) * cw - 1, oy + ch - 1], outline=(210, 210, 210), width=1)
        dib.text((4, oy + 2), nombre, fill=(30, 30, 30))
    destino.parent.mkdir(parents=True, exist_ok=True)
    hoja.save(destino)

def guardar_rejilla(casos, destino, es_acierto=True, max_items=16, cols=4):
    lote = casos[:max_items]
    if not lote:
        return
    cw, ch, cab = 300, 220, 22
    n_rows = (len(lote) + cols - 1) // cols
    hoja = Image.new("RGB", (cols * cw, n_rows * ch), (255, 255, 255))
    dib = ImageDraw.Draw(hoja)
    color_pred = (220, 100, 0) if es_acierto else (0, 0, 230)
    for idx, (nombre, bgr, reales, cands, best_iou, persp) in enumerate(lote):
        r = idx // cols
        c = idx % cols
        ox, oy = c * cw, r * ch
        vis = bgr.copy()
        for x1, y1, x2, y2 in reales:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 3)
        for ci, cand in enumerate(cands[:5]):
            x1, y1, x2, y2 = cand["caja"]
            col = color_pred if ci == 0 else (200, 180, 0)
            grosor = 3 if ci == 0 else 1
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, grosor)
        celda = _a_celda(vis, cw - 8, ch - cab - 6)
        px = ox + (cw - celda.width) // 2
        py = oy + cab + (ch - cab - celda.height) // 2
        hoja.paste(celda, (px, py))
        tag = "P" if persp else "R"
        dib.text((ox + 6, oy + 4), f"{nombre} iou1={best_iou:.2f} {tag}", fill=(0, 0, 0))
        dib.rectangle([ox, oy, ox + cw - 1, oy + ch - 1], outline=(210, 210, 210), width=1)
    destino.parent.mkdir(parents=True, exist_ok=True)
    hoja.save(destino)

# evalua localizador clasico en train o val (con y sin repetidas)
def evaluar_clasico(split, modo, csv_path="data/plates/plates.csv", params=None, guardar_dir=None, limite=0, cache_imgs=None):
    lista = cargar_autos_split(csv_path, split, limite=limite)
    reales_todas = []
    preds_top1 = []
    preds_top5 = []
    repetidas = []
    aciertos_vis = []
    fallos_vis = []
    etapas_vis = []
    con_perspectiva = 0

    for idx, (car_img, car_txt, rep) in enumerate(lista):
        img_path = Path(car_img)
        if cache_imgs is not None and car_img in cache_imgs:
            bgr, reales_img = cache_imgs[car_img]
        else:
            bgr = leer_bgr(img_path)
            h, w = bgr.shape[:2]
            reales_img = [a_pixeles(c, w, h) for c in leer_yolo(car_txt)]
            if cache_imgs is not None:
                cache_imgs[car_img] = (bgr, reales_img)
        reales_todas.append(reales_img)
        repetidas.append(rep)

        necesita_etapas = guardar_dir is not None and len(etapas_vis) < 6 and idx % max(1, len(lista) // 6) == 0
        if necesita_etapas:
            cands, etapas = localizar_placas(bgr, params=params, modo=modo, devolver_etapas=True)
            etapas_vis.append((img_path.stem, etapas, cands, reales_img))
        else:
            cands = localizar_placas(bgr, params=params, modo=modo, devolver_etapas=False)

        top1 = [(*cands[0]["caja"], cands[0]["puntaje"])] if cands else []
        top5 = [(*c["caja"], c["puntaje"]) for c in cands[:5]]
        preds_top1.append(top1)
        preds_top5.append(top5)

        uso_persp = False
        if cands:
            _, uso_persp = recortar_candidato(bgr, cands[0], params=params)
            if uso_persp:
                con_perspectiva += 1

        if guardar_dir is not None:
            best_iou = max((iou(cands[0]["caja"], r) for r in reales_img), default=0.0) if cands else 0.0
            if best_iou > 0.5:
                if len(aciertos_vis) < 16:
                    aciertos_vis.append((img_path.stem, bgr, reales_img, cands, best_iou, uso_persp))
            else:
                if len(fallos_vis) < 16:
                    fallos_vis.append((img_path.stem, bgr, reales_img, cands, best_iou, uso_persp))

    prec, rec, f1 = precision_recall_f1(preds_top1, reales_todas)
    rec5 = recall_topk(preds_top5, reales_todas)

    idx_sin = [i for i, r in enumerate(repetidas) if not r]
    prec_s, rec_s, f1_s = precision_recall_f1([preds_top1[i] for i in idx_sin], [reales_todas[i] for i in idx_sin])
    rec5_s = recall_topk([preds_top5[i] for i in idx_sin], [reales_todas[i] for i in idx_sin])

    if guardar_dir is not None:
        out = Path(guardar_dir)
        guardar_etapas(etapas_vis, out / "etapas_intermedias.png")
        guardar_rejilla(aciertos_vis, out / "aciertos.png", es_acierto=True)
        guardar_rejilla(fallos_vis, out / "fallos.png", es_acierto=False)

    return {
        "split": split,
        "modo": modo,
        "imagenes": len(lista),
        "sin_repetidas": len(idx_sin),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "recall_top5": rec5,
        "precision_sin_rep": prec_s,
        "recall_sin_rep": rec_s,
        "f1_sin_rep": f1_s,
        "recall_top5_sin_rep": rec5_s,
        "perspectiva": con_perspectiva,
    }

def main():
    args = parsear_args()
    salida = Path(args.salida)
    if args.ablacion:
        filas = []
        cache = {}
        for modo in MODOS_ABLACION:
            res = evaluar_clasico(
                args.split,
                modo,
                csv_path=args.csv,
                guardar_dir=None,
                limite=args.limite,
                cache_imgs=cache,
            )
            filas.append(res)
            print(
                f"split={res['split']} modo={modo} precision={res['precision']:.4f} "
                f"recall={res['recall']:.4f} f1={res['f1']:.4f} recall_top5={res['recall_top5']:.4f} "
                f"perspectiva={res['perspectiva']}"
            )
        salida.mkdir(parents=True, exist_ok=True)
        csv_out = salida / f"ablacion_{args.split}.csv"
        campos = ["split", "modo", "imagenes", "precision", "recall", "f1", "recall_top5", "perspectiva"]
        with csv_out.open("w", encoding="utf-8", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
            escritor.writeheader()
            escritor.writerows(filas)
        print(f"guardado: {csv_out.as_posix()}")
        return

    modo = args.modo or PARAMS["modo"]
    guardar_dir = salida if args.guardar_hojas else None
    res = evaluar_clasico(args.split, modo, csv_path=args.csv, guardar_dir=guardar_dir, limite=args.limite)
    print(f"split={res['split']} modo={res['modo']} imagenes={res['imagenes']} sin_repetidas={res['sin_repetidas']}")
    print(f"con_repetidas precision={res['precision']:.4f} recall={res['recall']:.4f} f1={res['f1']:.4f} recall_top5={res['recall_top5']:.4f}")
    print(f"sin_repetidas precision={res['precision_sin_rep']:.4f} recall={res['recall_sin_rep']:.4f} f1={res['f1_sin_rep']:.4f} recall_top5={res['recall_top5_sin_rep']:.4f}")
    print(f"recortes_con_perspectiva: {res['perspectiva']}")
    if guardar_dir is not None:
        print(f"hojas_guardadas: {salida.as_posix()}")

if __name__ == "__main__":
    main()
