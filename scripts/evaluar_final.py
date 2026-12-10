import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from ultralytics import YOLO

from classic.caracteristicas import extraer_caracteristicas
from classic.clasificar import cargar_clasificador, predecir_caracteres, recortar_caja
from classic.evaluar import leer_bgr, recall_topk
from classic.localizar import PARAMS, localizar_placas, recortar_candidato
from classic.reordenar import cargar_reordenador, reordenar_candidatos
from classic.segmentar import segmentar_caracteres
from common.datos import a_pixeles, asociar_caja_real, leer_yolo
from common.metricas import ap50, iou, lprr, precision_recall_f1
from ocr.evaluar import edicion_y_confusiones
from ocr.modelo import cargar_modelo_ocr, leer_placa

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
    p.add_argument("--classic_model", default="outputs/classic/clasificador_caracteres.joblib")
    p.add_argument("--reordenador", default="outputs/classic/reordenador.joblib")
    p.add_argument("--salida", default="outputs/final")
    return p.parse_args()

# carga autos unicos y placas anotadas de un split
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
    lista_autos = sorted(autos.values(), key=lambda x: x[0])
    return lista_autos, placas

def _exactitud_caracter(preds, reales):
    ed = 0
    chars = 0
    for p, r in zip(preds, reales):
        d, _ = edicion_y_confusiones(r, p)
        ed += d
        chars += len(r)
    return max(0.0, 1.0 - ed / max(chars, 1))

def _resumir_ocr_lista(preds, reales, filas_n):
    res = {
        "lprr_real": lprr(preds, reales),
        "acc_caracter": _exactitud_caracter(preds, reales),
    }
    for nf in (1, 2):
        idx = [i for i, f in enumerate(filas_n) if f == nf]
        res[f"lprr_filas{nf}"] = lprr([preds[i] for i in idx], [reales[i] for i in idx]) if idx else 0.0
    return res

def _media_std(vals):
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, s

# evalua YOLO11n (deteccion) y CRNN V2 (3 semillas: real y extremo a extremo)
def evaluar_yolo_crnn(lista_autos, placas, args):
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
        fijas = sorted([p for p in preds_img if p[4] >= CONF_YOLO], key=lambda x: x[4], reverse=True)
        dets_fijas_por_auto[car_img] = fijas

    preds_opt = [[p for p in ps if p[4] >= CONF_YOLO] for ps in preds_raw]
    idx_auto_sin = [i for i, r in enumerate(reps_auto) if not r]

    # prepara recortes reales y emparejamientos e2e de cajas por auto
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

    imgs_reales = []
    for pl in placas:
        with Image.open(pl["lp_image_path"]) as im:
            imgs_reales.append(im.convert("RGB"))
    reales_txt = [pl["text"] for pl in placas]
    filas_n = [pl["rows"] for pl in placas]
    reps_pl = [pl["repeated"] for pl in placas]
    idx_pl_sin = [i for i, r in enumerate(reps_pl) if not r]

    # evalua las 3 semillas V2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    por_semilla = {"con_repetidas": [], "sin_repetidas": []}
    for semilla in SEMILLAS_V2:
        peso = Path(args.ocr_exp_dir) / f"V2_s{semilla}" / "best.pt"
        if not peso.exists():
            raise FileNotFoundError(f"falta peso CRNN V2: {peso.as_posix()}")
        modelo = cargar_modelo_ocr(peso, device)

        preds_real = [leer_placa(modelo, im, device) for im in imgs_reales]
        preds_e2e_all, reales_e2e_all = [], []
        preds_e2e_sin, reales_e2e_sin = [], []
        for gt_texto, rep, rec in emparejamientos_e2e:
            pred_t = leer_placa(modelo, rec, device) if rec is not None else ""
            reales_e2e_all.append(gt_texto)
            preds_e2e_all.append(pred_t)
            if not rep:
                reales_e2e_sin.append(gt_texto)
                preds_e2e_sin.append(pred_t)

        r_all = _resumir_ocr_lista(preds_real, reales_txt, filas_n)
        r_all["lprr_e2e"] = lprr(preds_e2e_all, reales_e2e_all)
        por_semilla["con_repetidas"].append(r_all)

        r_sin = _resumir_ocr_lista(
            [preds_real[i] for i in idx_pl_sin],
            [reales_txt[i] for i in idx_pl_sin],
            [filas_n[i] for i in idx_pl_sin],
        )
        r_sin["lprr_e2e"] = lprr(preds_e2e_sin, reales_e2e_sin)
        por_semilla["sin_repetidas"].append(r_sin)

    filas_out = []
    for sub, idx_a, idx_p in (
        ("con_repetidas", list(range(len(lista_autos))), list(range(len(placas)))),
        ("sin_repetidas", idx_auto_sin, idx_pl_sin),
    ):
        ap = ap50([preds_raw[i] for i in idx_a], [reales_det[i] for i in idx_a])
        prec, rec, f1 = precision_recall_f1([preds_opt[i] for i in idx_a], [reales_det[i] for i in idx_a])
        for nom, val in (("det_ap50", ap), ("det_precision", prec), ("det_recall", rec), ("det_f1", f1)):
            filas_out.append({
                "split": args.split,
                "pipeline": "yolo_crnn",
                "subconjunto": sub,
                "metrica": nom,
                "valor": round(val, 4),
                "std": 0.0,
                "n": len(idx_a),
            })
        for clave, nom in (
            ("lprr_real", "ocr_lprr_real"),
            ("acc_caracter", "ocr_acc_caracter"),
            ("lprr_filas1", "ocr_lprr_filas1"),
            ("lprr_filas2", "ocr_lprr_filas2"),
            ("lprr_e2e", "e2e_lprr"),
        ):
            m, s = _media_std([r[clave] for r in por_semilla[sub]])
            filas_out.append({
                "split": args.split,
                "pipeline": "yolo_crnn",
                "subconjunto": sub,
                "metrica": nom,
                "valor": round(m, 4),
                "std": round(s, 4),
                "n": len(idx_p),
            })
    return filas_out

# evalua pipeline clasico completo (localizacion, segmentacion, clasificacion, lectura y e2e)
def evaluar_clasico_completo(lista_autos, placas, args):
    paquete = cargar_clasificador(args.classic_model)
    modo_feat = paquete["modo"]

    # 1. localizacion en autos
    reales_loc, preds_top1, preds_top5, reps_auto = [], [], [], []
    e2e_cache = {}
    for car_img, car_txt, rep in lista_autos:
        bgr = leer_bgr(car_img)
        h, w = bgr.shape[:2]
        reales_loc.append([a_pixeles(c, w, h) for c in leer_yolo(car_txt)])
        reps_auto.append(rep)
        cands = localizar_placas(bgr, params=PARAMS, modo=PARAMS["modo"])
        preds_top1.append([(*cands[0]["caja"], cands[0]["puntaje"])] if cands else [])
        preds_top5.append([(*c["caja"], c["puntaje"]) for c in cands[:5]])
        if cands:
            rec_placa, _ = recortar_candidato(bgr, cands[0])
            cajas_e2e = segmentar_caracteres(rec_placa)
            recortes_e2e = [recortar_caja(rec_placa, c) for c in cajas_e2e]
            _, texto_e2e = predecir_caracteres(paquete, recortes_e2e)
            e2e_cache[car_img] = texto_e2e
        else:
            e2e_cache[car_img] = ""

    # 2. segmentacion, clasificacion en cajas reales y lectura en recortes reales
    seg_preds, seg_reales = [], []
    lect_preds, lect_reales, e2e_preds, reps_pl = [], [], [], []
    x_chars, y_chars, rep_chars = [], [], []

    for pl in placas:
        bgr_lp = leer_bgr(pl["lp_image_path"])
        h, w = bgr_lp.shape[:2]
        cajas_gt_yolo = leer_yolo(pl["lp_annotation_path"])
        gt_px = [a_pixeles(c, w, h) for c in cajas_gt_yolo]

        cajas_seg = segmentar_caracteres(bgr_lp)
        recortes_seg = [recortar_caja(bgr_lp, c) for c in cajas_seg]
        _, texto_pred = predecir_caracteres(paquete, recortes_seg)

        seg_preds.append(cajas_seg)
        seg_reales.append(gt_px)
        lect_preds.append(texto_pred)
        lect_reales.append(pl["text"])
        e2e_preds.append(e2e_cache.get(pl["image_path"], ""))
        reps_pl.append(pl["repeated"])

        for caja in cajas_gt_yolo:
            rec = recortar_caja(bgr_lp, a_pixeles(caja, w, h))
            x_chars.append(extraer_caracteristicas(rec, modo=modo_feat))
            y_chars.append(caja[0])
            rep_chars.append(pl["repeated"])

    X_val = np.asarray(x_chars, dtype=np.float32)
    y_val = np.asarray(y_chars, dtype=np.int64)
    rep_c = np.asarray(rep_chars, dtype=bool)
    y_pred = paquete["modelo"].predict(X_val)

    idx_auto_sin = [i for i, r in enumerate(reps_auto) if not r]
    idx_pl_sin = [i for i, r in enumerate(reps_pl) if not r]

    filas_out = []
    for sub, idx_a, idx_p, filtrar_c in (
        ("con_repetidas", list(range(len(lista_autos))), list(range(len(placas))), False),
        ("sin_repetidas", idx_auto_sin, idx_pl_sin, True),
    ):
        lp_p, lp_r, lp_f1 = precision_recall_f1([preds_top1[i] for i in idx_a], [reales_loc[i] for i in idx_a])
        lp_r5 = recall_topk([preds_top5[i] for i in idx_a], [reales_loc[i] for i in idx_a])
        for nom, val in (
            ("det_precision", lp_p),
            ("det_recall", lp_r),
            ("det_f1", lp_f1),
            ("det_recall_top5", lp_r5),
        ):
            filas_out.append({
                "split": args.split,
                "pipeline": "clasico",
                "subconjunto": sub,
                "metrica": nom,
                "valor": round(val, 4),
                "std": 0.0,
                "n": len(idx_a),
            })

        sp = [seg_preds[i] for i in idx_p]
        sr = [seg_reales[i] for i in idx_p]
        seg_p, seg_r, seg_f1 = precision_recall_f1(sp, sr)
        seg_ok = sum(1 for a, b in zip(sp, sr) if len(a) == len(b)) / max(len(idx_p), 1)

        mask_c = (~rep_c) if filtrar_c else np.ones(len(y_val), dtype=bool)
        clf_acc = float(accuracy_score(y_val[mask_c], y_pred[mask_c]))
        clf_f1 = float(f1_score(y_val[mask_c], y_pred[mask_c], average="macro", zero_division=0))

        l_p = [lect_preds[i] for i in idx_p]
        l_r = [lect_reales[i] for i in idx_p]
        e_p = [e2e_preds[i] for i in idx_p]

        for nom, val, n_obs in (
            ("seg_precision", seg_p, len(idx_p)),
            ("seg_recall", seg_r, len(idx_p)),
            ("seg_f1", seg_f1, len(idx_p)),
            ("seg_num_correcto", seg_ok, len(idx_p)),
            ("clf_exactitud", clf_acc, int(mask_c.sum())),
            ("clf_f1_macro", clf_f1, int(mask_c.sum())),
            ("ocr_lprr_real", lprr(l_p, l_r), len(idx_p)),
            ("ocr_acc_caracter", _exactitud_caracter(l_p, l_r), len(idx_p)),
            ("e2e_lprr", lprr(e_p, l_r), len(idx_p)),
            ("e2e_acc_caracter", _exactitud_caracter(e_p, l_r), len(idx_p)),
        ):
            filas_out.append({
                "split": args.split,
                "pipeline": "clasico",
                "subconjunto": sub,
                "metrica": nom,
                "valor": round(val, 4),
                "std": 0.0,
                "n": n_obs,
            })
    return filas_out

# evalua pipeline clasico con reordenamiento de los 5 mejores candidatos
def evaluar_clasico_reordenado(lista_autos, placas, args):
    paquete = cargar_clasificador(args.classic_model)
    reord = cargar_reordenador(args.reordenador)
    top_k = reord.get("top_k", 5)

    reales_loc, preds_top1, preds_top3, preds_top5, reps_auto = [], [], [], [], []
    e2e_cache = {}
    for car_img, car_txt, rep in lista_autos:
        bgr = leer_bgr(car_img)
        h, w = bgr.shape[:2]
        reales_loc.append([a_pixeles(c, w, h) for c in leer_yolo(car_txt)])
        reps_auto.append(rep)
        cands = localizar_placas(bgr, params=PARAMS, modo=PARAMS["modo"])[:top_k]
        reord_cands = reordenar_candidatos(bgr, cands, paquete, reord, top_k=top_k)
        preds_top1.append([(*reord_cands[0]["caja"], reord_cands[0]["puntaje"])] if reord_cands else [])
        preds_top3.append([(*c["caja"], c["puntaje"]) for c in reord_cands[:3]])
        preds_top5.append([(*c["caja"], c["puntaje"]) for c in reord_cands[:5]])
        e2e_cache[car_img] = reord_cands[0]["texto"] if reord_cands else ""

    lect_reales = [pl["text"] for pl in placas]
    e2e_preds = [e2e_cache.get(pl["image_path"], "") for pl in placas]
    reps_pl = [pl["repeated"] for pl in placas]

    idx_auto_sin = [i for i, r in enumerate(reps_auto) if not r]
    idx_pl_sin = [i for i, r in enumerate(reps_pl) if not r]

    filas_out = []
    for sub, idx_a, idx_p in (
        ("con_repetidas", list(range(len(lista_autos))), list(range(len(placas)))),
        ("sin_repetidas", idx_auto_sin, idx_pl_sin),
    ):
        p1, r1, f1 = precision_recall_f1([preds_top1[i] for i in idx_a], [reales_loc[i] for i in idx_a])
        rec1 = recall_topk([preds_top1[i] for i in idx_a], [reales_loc[i] for i in idx_a])
        rec3 = recall_topk([preds_top3[i] for i in idx_a], [reales_loc[i] for i in idx_a])
        rec5 = recall_topk([preds_top5[i] for i in idx_a], [reales_loc[i] for i in idx_a])
        for nom, val in (
            ("det_precision", p1),
            ("det_recall", r1),
            ("det_f1", f1),
            ("det_recall_top1", rec1),
            ("det_recall_top3", rec3),
            ("det_recall_top5", rec5),
        ):
            filas_out.append({
                "split": args.split,
                "pipeline": "clasico_reordenado",
                "subconjunto": sub,
                "metrica": nom,
                "valor": round(val, 4),
                "std": 0.0,
                "n": len(idx_a),
            })

        l_r = [lect_reales[i] for i in idx_p]
        e_p = [e2e_preds[i] for i in idx_p]
        for nom, val in (
            ("e2e_lprr", lprr(e_p, l_r)),
            ("e2e_acc_caracter", _exactitud_caracter(e_p, l_r)),
        ):
            filas_out.append({
                "split": args.split,
                "pipeline": "clasico_reordenado",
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

    filas = []
    filas.extend(evaluar_yolo_crnn(lista_autos, placas, args))
    filas.extend(evaluar_clasico_completo(lista_autos, placas, args))
    filas.extend(evaluar_clasico_reordenado(lista_autos, placas, args))

    for f in filas:
        extra = f" std={f['std']:.4f}" if f["std"] > 0 else ""
        print(f"{f['pipeline']} {f['subconjunto']} {f['metrica']}={f['valor']:.4f}{extra} n={f['n']}")

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    csv_out = salida / f"metricas_{args.split}.csv"
    campos = ["split", "pipeline", "subconjunto", "metrica", "valor", "std", "n"]
    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)
    print(f"guardado: {csv_out.as_posix()}")

if __name__ == "__main__":
    main()
