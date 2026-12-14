import argparse
import csv
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from classic.clasificar import cargar_caracteres_split, cargar_clasificador, predecir_caracteres, recortar_caja
from classic.evaluar import leer_bgr
from classic.localizar import localizar_placas, recortar_candidato
from classic.segmentar import segmentar_caracteres
from common.datos import ALFABETO, a_pixeles, leer_yolo
from common.metricas import lprr, precision_recall_f1
from ocr.evaluar import edicion_y_confusiones

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", default="outputs/classic/clasificador_caracteres.joblib")
    p.add_argument("--csv", default="data/plates/plates.csv")
    p.add_argument("--salida", default="outputs/classic")
    return p.parse_args()

# lee filas de un split con placa emparejada
def cargar_placas_split(csv_path, split="val"):
    assert split in ("train", "val", "test"), "split no valido"
    filas = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["split"] != split:
                continue
            if not fila["lp_image_path"].strip() or not fila["lp_annotation_path"].strip():
                continue
            rep = fila.get("repeated", "False").strip().lower() in ("true", "1")
            filas.append({
                "image_path": fila["image_path"].strip(),
                "annotation_path": fila["annotation_path"].strip(),
                "lp_image_path": fila["lp_image_path"].strip(),
                "lp_annotation_path": fila["lp_annotation_path"].strip(),
                "text": fila["text"].strip(),
                "rows": int(fila["rows"]) if fila["rows"].strip() else 1,
                "repeated": rep,
            })
    return filas

# calcula exactitud por caracter con distancia de edicion
def _exactitud_caracter(preds, reales):
    ed = 0
    chars = 0
    for p, r in zip(preds, reales):
        d, _ = edicion_y_confusiones(r, p)
        ed += d
        chars += len(r)
    return max(0.0, 1.0 - ed / max(chars, 1))

# guarda matriz de confusion en csv y png
def _guardar_matriz_confusion(y_true, y_pred, salida_dir):
    etiquetas = list(range(len(ALFABETO)))
    cm = confusion_matrix(y_true, y_pred, labels=etiquetas)
    csv_path = salida_dir / "matriz_confusion_val.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["real\\pred"] + list(ALFABETO))
        for i, ch in enumerate(ALFABETO):
            w.writerow([ch] + [int(v) for v in cm[i]])

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(etiquetas)
    ax.set_yticks(etiquetas)
    ax.set_xticklabels(list(ALFABETO), fontsize=8)
    ax.set_yticklabels(list(ALFABETO), fontsize=8)
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusion en val (cajas reales)")
    fig.tight_layout()
    fig.savefig(salida_dir / "matriz_confusion_val.png", dpi=150)
    plt.close(fig)
    return cm

# guarda hoja de contacto de aciertos o fallos con cajas de caracteres dibujadas
def _guardar_hoja_placas(casos, destino, es_acierto=True, max_items=24, cols=4):
    lote = casos[:max_items]
    if not lote:
        return
    cw, ch, cab = 280, 120, 30
    n_rows = (len(lote) + cols - 1) // cols
    hoja = Image.new("RGB", (cols * cw, n_rows * ch), (255, 255, 255))
    dib = ImageDraw.Draw(hoja)
    color_txt = (0, 130, 0) if es_acierto else (190, 0, 0)
    for idx, (nombre, bgr, cajas, real, pred) in enumerate(lote):
        r = idx // cols
        c = idx % cols
        ox, oy = c * cw, r * ch
        vis = bgr.copy()
        for x1, y1, x2, y2 in cajas:
            cv2.rectangle(vis, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), (0, 200, 0), 1)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        w, h = im.size
        esc = min((cw - 12) / max(w, 1), (ch - cab - 8) / max(h, 1))
        nw = max(1, int(round(w * esc)))
        nh = max(1, int(round(h * esc)))
        px = ox + (cw - nw) // 2
        py = oy + cab + (ch - cab - nh) // 2
        hoja.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
        dib.text((ox + 6, oy + 3), nombre, fill=(70, 70, 70))
        dib.text((ox + 6, oy + 15), f"R:{real} P:{pred}", fill=color_txt)
        dib.rectangle([ox, oy, ox + cw - 1, oy + ch - 1], outline=(210, 210, 210), width=1)
    destino.parent.mkdir(parents=True, exist_ok=True)
    hoja.save(destino)

# lee texto de un recorte de placa usando segmentacion y clasificador clasico
def leer_placa_clasico(bgr_placa, paquete):
    cajas = segmentar_caracteres(bgr_placa)
    recortes = [recortar_caja(bgr_placa, c) for c in cajas]
    _, texto = predecir_caracteres(paquete, recortes)
    return cajas, texto

def evaluar_lectura(modelo_path, csv_path="data/plates/plates.csv", salida="outputs/classic", split="val"):
    salida_dir = Path(salida)
    salida_dir.mkdir(parents=True, exist_ok=True)
    paquete = cargar_clasificador(modelo_path)
    filas = cargar_placas_split(csv_path, split=split)

    # 1. segmentacion y 3. lectura con recorte real
    seg_preds, seg_reales = [], []
    lect_preds, lect_reales = [], []
    reps_placa = []
    lect_aciertos, lect_fallos = [], []

    for fila in filas:
        bgr_lp = leer_bgr(fila["lp_image_path"])
        h, w = bgr_lp.shape[:2]
        gt_cajas = [a_pixeles(c, w, h) for c in leer_yolo(fila["lp_annotation_path"])]
        cajas_seg, texto_pred = leer_placa_clasico(bgr_lp, paquete)
        seg_preds.append(cajas_seg)
        seg_reales.append(gt_cajas)
        lect_preds.append(texto_pred)
        lect_reales.append(fila["text"])
        reps_placa.append(fila["repeated"])

        nombre = Path(fila["lp_image_path"]).stem
        caso = (nombre, bgr_lp, cajas_seg, fila["text"], texto_pred)
        if texto_pred == fila["text"]:
            lect_aciertos.append(caso)
        else:
            lect_fallos.append(caso)

    # 2. clasificacion con cajas reales
    feats_val, y_val, _, rep_chars = cargar_caracteres_split(csv_path, split=split)
    X_val = feats_val[paquete["modo"]]
    y_pred = paquete["modelo"].predict(X_val)
    _guardar_matriz_confusion(y_val, y_pred, salida_dir)

    # 4. extremo a extremo con el mejor candidato de localizar.py
    cache_e2e = {}
    e2e_preds = []
    e2e_aciertos, e2e_fallos = [], []
    for fila in filas:
        car_img = fila["image_path"]
        if car_img not in cache_e2e:
            bgr_car = leer_bgr(car_img)
            cands = localizar_placas(bgr_car)
            if cands:
                rec_placa, _ = recortar_candidato(bgr_car, cands[0])
                cajas_e2e, texto_e2e = leer_placa_clasico(rec_placa, paquete)
                cache_e2e[car_img] = (rec_placa, cajas_e2e, texto_e2e)
            else:
                cache_e2e[car_img] = (np.zeros((32, 96, 3), dtype=np.uint8), [], "")
        rec_placa, cajas_e2e, texto_e2e = cache_e2e[car_img]
        e2e_preds.append(texto_e2e)
        nombre = Path(fila["lp_image_path"]).stem
        caso = (nombre, rec_placa, cajas_e2e, fila["text"], texto_e2e)
        if texto_e2e == fila["text"]:
            e2e_aciertos.append(caso)
        else:
            e2e_fallos.append(caso)

    _guardar_hoja_placas(lect_aciertos, salida_dir / "lectura_aciertos.png", es_acierto=True)
    _guardar_hoja_placas(lect_fallos, salida_dir / "lectura_fallos.png", es_acierto=False)
    _guardar_hoja_placas(e2e_aciertos, salida_dir / "e2e_aciertos.png", es_acierto=True)
    _guardar_hoja_placas(e2e_fallos, salida_dir / "e2e_fallos.png", es_acierto=False)

    # resume con y sin repetidas
    resultados = []
    for nombre_sub, filtrar in (("con_repetidas", False), ("sin_repetidas", True)):
        idx_p = [i for i, r in enumerate(reps_placa) if not filtrar or not r]
        sp = [seg_preds[i] for i in idx_p]
        sr = [seg_reales[i] for i in idx_p]
        seg_p, seg_r, seg_f1 = precision_recall_f1(sp, sr)
        seg_exact = sum(1 for a, b in zip(sp, sr) if len(a) == len(b)) / max(len(idx_p), 1)

        mask_c = (~rep_chars) if filtrar else np.ones(len(y_val), dtype=bool)
        clf_acc = float(accuracy_score(y_val[mask_c], y_pred[mask_c]))
        clf_f1 = float(f1_score(y_val[mask_c], y_pred[mask_c], average="macro", zero_division=0))

        lp = [lect_preds[i] for i in idx_p]
        lr = [lect_reales[i] for i in idx_p]
        lect_lprr = lprr(lp, lr)
        lect_acc_c = _exactitud_caracter(lp, lr)

        ep = [e2e_preds[i] for i in idx_p]
        e2e_lprr = lprr(ep, lr)
        e2e_acc_c = _exactitud_caracter(ep, lr)

        res = {
            "subconjunto": nombre_sub,
            "placas": len(idx_p),
            "caracteres": int(mask_c.sum()),
            "seg_precision": seg_p,
            "seg_recall": seg_r,
            "seg_f1": seg_f1,
            "seg_num_correcto": seg_exact,
            "clf_exactitud": clf_acc,
            "clf_f1_macro": clf_f1,
            "lect_lprr": lect_lprr,
            "lect_acc_caracter": lect_acc_c,
            "e2e_lprr": e2e_lprr,
            "e2e_acc_caracter": e2e_acc_c,
        }
        resultados.append(res)
        print(
            f"{nombre_sub} placas={res['placas']} chars={res['caracteres']} "
            f"seg_P={seg_p:.4f} seg_R={seg_r:.4f} seg_num_ok={seg_exact:.4f} "
            f"clf_acc={clf_acc:.4f} clf_f1={clf_f1:.4f} "
            f"lect_lprr={lect_lprr:.4f} lect_acc_c={lect_acc_c:.4f} "
            f"e2e_lprr={e2e_lprr:.4f}"
        )

    csv_out = salida_dir / "metricas_lectura_val.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resultados[0].keys()))
        w.writeheader()
        w.writerows(resultados)
    print(f"modelo={paquete['clasificador']} modo={paquete['modo']} guardado={csv_out.as_posix()}")
    return resultados

def main():
    args = parsear_args()
    evaluar_lectura(args.modelo, csv_path=args.csv, salida=args.salida)

if __name__ == "__main__":
    main()
