import argparse
import csv
from collections import defaultdict
from pathlib import Path
import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from classic.caracteristicas import extraer_caracteristicas
from classic.clasificar import cargar_clasificador, construir_clasificador, predecir_caracteres, recortar_caja
from classic.evaluar import cargar_autos_split, leer_bgr, recall_topk
from classic.localizar import localizar_placas, recortar_candidato
from classic.segmentar import segmentar_caracteres
from common.datos import ALFABETO, a_pixeles, leer_yolo, separar_filas
from common.metricas import iou, lprr, precision_recall_f1

NOMBRES_ATRIBUTOS = (
    "puntaje_original",
    "num_caracteres",
    "consistencia_altura",
    "consistencia_alineacion",
    "confianza_media",
    "proporcion",
)

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/plates/plates.csv")
    p.add_argument("--clasificador", default="outputs/classic/clasificador_caracteres.joblib")
    p.add_argument("--salida", default="outputs/classic")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--evaluar_val", action="store_true")
    return p.parse_args()

# calcula confianza media y texto predicho desde matriz de caracteristicas ya extraida
def _confianza_y_texto_desde_X(modelo, X):
    if X is None or len(X) == 0:
        return 0.0, ""
    clases = [int(c) for c in modelo.predict(X)]
    texto = "".join(ALFABETO[c] for c in clases)
    if hasattr(modelo, "predict_proba"):
        confs = modelo.predict_proba(X).max(axis=1)
        return float(np.mean(confs)), texto
    if hasattr(modelo, "decision_function"):
        df = modelo.decision_function(X)
        if df.ndim == 1:
            sc = np.abs(df)
        else:
            t1 = np.max(df, axis=1)
            frac = np.clip(t1 - np.round(t1), -0.333, 0.333)
            sc = np.where(
                frac >= 0.0,
                (3.0 * frac) / np.maximum(1.0 - 3.0 * frac, 1e-4),
                (3.0 * frac) / np.maximum(1.0 + 3.0 * frac, 1e-4),
            )
        return float(np.mean(np.log1p(np.maximum(0.0, sc)))), texto
    return 0.5, texto

# calcula consistencia de altura y de alineacion vertical por filas
def _consistencias_cajas(cajas, alto_rec):
    n = len(cajas)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 0.5, 0.5
    alturas = np.array([c[3] - c[1] for c in cajas], dtype=np.float32)
    h_med = float(np.median(alturas))
    cons_h = max(0.0, 1.0 - float(np.std(alturas) / max(h_med, 1.0)))

    items = [
        (i, (c[0] + c[2]) / 2.0, (c[1] + c[3]) / 2.0, c[2] - c[0], c[3] - c[1])
        for i, c in enumerate(cajas)
    ]
    filas = separar_filas(items)
    stds = []
    for fila in filas:
        if len(fila) >= 2:
            ycs = np.array([it[2] / max(float(alto_rec), 1.0) for it in fila], dtype=np.float32)
            stds.append(float(np.std(ycs)))
        else:
            stds.append(0.0)
    cons_al = max(0.0, 1.0 - 4.0 * float(np.mean(stds)))
    return cons_h, cons_al

# construye vector de 6 atributos a partir de datos precalculados y modelo de caracteres
def _vector_atributos(puntaje_orig, proporcion, cajas, alto_rec, modelo_clf, X_chars):
    cons_h, cons_al = _consistencias_cajas(cajas, alto_rec)
    conf_media, texto = _confianza_y_texto_desde_X(modelo_clf, X_chars)
    vec = np.array(
        [
            float(puntaje_orig),
            float(len(cajas)),
            float(cons_h),
            float(cons_al),
            float(conf_media),
            float(proporcion),
        ],
        dtype=np.float32,
    )
    return vec, texto

# extrae los 6 atributos y el texto para un candidato de localizar_placas
def extraer_atributos_candidato(imagen_bgr, candidato, paquete_clf):
    rec, _ = recortar_candidato(imagen_bgr, candidato)
    cajas = segmentar_caracteres(rec)
    modo = paquete_clf["modo"]
    if cajas:
        X = np.asarray([extraer_caracteristicas(recortar_caja(rec, c), modo=modo) for c in cajas], dtype=np.float32)
    else:
        X = None
    x1, y1, x2, y2 = candidato["caja"]
    prop = (x2 - x1) / max(y2 - y1, 1.0)
    vec, texto = _vector_atributos(candidato["puntaje"], prop, cajas, rec.shape[0], paquete_clf["modelo"], X)
    return vec, texto, rec, cajas

# carga modelo reordenador guardado
def cargar_reordenador(ruta="outputs/classic/reordenador.joblib"):
    return joblib.load(ruta)

# reordena los top_k candidatos usando el modelo de regresion logistica
def reordenar_candidatos(imagen_bgr, candidatos, paquete_clf, paquete_reord, top_k=5):
    if not candidatos:
        return []
    k = min(top_k, len(candidatos))
    top = candidatos[:k]
    feats = []
    textos = []
    for cand in top:
        vec, texto, _, _ = extraer_atributos_candidato(imagen_bgr, cand, paquete_clf)
        feats.append(vec)
        textos.append(texto)
    X = np.asarray(feats, dtype=np.float32)
    probs = paquete_reord["modelo"].predict_proba(X)[:, 1]

    reordenados = []
    for cand, prob, texto in zip(top, probs, textos):
        nuevo = dict(cand)
        nuevo["puntaje_original"] = float(cand["puntaje"])
        nuevo["puntaje"] = float(prob)
        nuevo["texto"] = texto
        reordenados.append(nuevo)
    reordenados.sort(key=lambda c: c["puntaje"], reverse=True)
    return reordenados

# calcula P, R, F1 del top-1 y Recall@1, @3, @5
def _metricas_candidatos(cands_por_img, reales_por_img):
    top1 = [[(*cs[0]["caja"], cs[0]["puntaje"])] if cs else [] for cs in cands_por_img]
    top3 = [[(*c["caja"], c["puntaje"]) for c in cs[:3]] for cs in cands_por_img]
    top5 = [[(*c["caja"], c["puntaje"]) for c in cs[:5]] for cs in cands_por_img]
    p, r, f1 = precision_recall_f1(top1, reales_por_img)
    r1 = recall_topk(top1, reales_por_img)
    r3 = recall_topk(top3, reales_por_img)
    r5 = recall_topk(top5, reales_por_img)
    return {"precision": p, "recall": r, "f1": f1, "recall_1": r1, "recall_3": r3, "recall_5": r5}

# construye pipeline de regresion logistica con escalado
def _crear_modelo_reordenador(seed=42):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))

# entrena reordenador solo con train usando clasificadores fuera de pliegue agrupados por auto
def entrenar_reordenador(
    csv_path="data/plates/plates.csv",
    clasificador_path="outputs/classic/clasificador_caracteres.joblib",
    salida="outputs/classic",
    folds=5,
    seed=42,
    top_k=5,
):
    paq_base = cargar_clasificador(clasificador_path)
    clf_nombre = paq_base["clasificador"]
    modo_feat = paq_base["modo"]

    # lee exclusivamente filas de train
    autos_dict = {}
    placas_por_auto = defaultdict(list)
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["split"] != "train":
                continue
            car_img = fila["image_path"].strip()
            car_txt = fila["annotation_path"].strip()
            if not car_img:
                continue
            autos_dict[car_img] = car_txt
            lp_img = fila["lp_image_path"].strip()
            lp_txt = fila["lp_annotation_path"].strip()
            if lp_img and lp_txt:
                placas_por_auto[car_img].append((lp_img, lp_txt))

    autos = sorted(autos_dict.items(), key=lambda x: x[0])

    # precalcula caracteres reales de train por auto
    chars_por_auto = {}
    for car_img, _ in autos:
        xs, ys = [], []
        for lp_img, lp_txt in placas_por_auto.get(car_img, ()):
            bgr_lp = leer_bgr(lp_img)
            h, w = bgr_lp.shape[:2]
            for caja in leer_yolo(lp_txt):
                rec = recortar_caja(bgr_lp, a_pixeles(caja, w, h))
                xs.append(extraer_caracteristicas(rec, modo=modo_feat))
                ys.append(caja[0])
        if xs:
            chars_por_auto[car_img] = (np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64))

    # precalcula top_k candidatos y caracteristicas de sus caracteres segmentados
    datos_autos = []
    reales_train = []
    cands_antes_train = []
    for car_img, car_txt in autos:
        bgr = leer_bgr(car_img)
        h, w = bgr.shape[:2]
        gts = [a_pixeles(c, w, h) for c in leer_yolo(car_txt)]
        cands = localizar_placas(bgr)[:top_k]
        reales_train.append(gts)
        cands_antes_train.append(cands)

        info_cands = []
        for cand in cands:
            rec, _ = recortar_candidato(bgr, cand)
            cajas = segmentar_caracteres(rec)
            X_c = (
                np.asarray([extraer_caracteristicas(recortar_caja(rec, c), modo=modo_feat) for c in cajas], dtype=np.float32)
                if cajas
                else None
            )
            x1, y1, x2, y2 = cand["caja"]
            prop = (x2 - x1) / max(y2 - y1, 1.0)
            etiqueta = 1 if any(iou(cand["caja"], g) > 0.5 for g in gts) else 0
            info_cands.append({
                "cand": cand,
                "cajas": cajas,
                "alto_rec": rec.shape[0],
                "X_chars": X_c,
                "prop": prop,
                "y": etiqueta,
            })
        datos_autos.append((car_img, info_cands))

    # validacion cruzada agrupada por auto para atributos sin sesgo
    n_autos = len(datos_autos)
    gkf = GroupKFold(n_splits=min(folds, n_autos))
    indices_autos = np.arange(n_autos)
    grupos_autos = np.array([a[0] for a in datos_autos])
    pliegues = list(gkf.split(indices_autos, groups=grupos_autos))

    X_oof_por_auto = [[] for _ in range(n_autos)]
    y_oof_por_auto = [[] for _ in range(n_autos)]

    for idx_tr, idx_va in pliegues:
        xs_tr, ys_tr = [], []
        for i in idx_tr:
            car_img = datos_autos[i][0]
            if car_img in chars_por_auto:
                xc, yc = chars_por_auto[car_img]
                xs_tr.append(xc)
                ys_tr.append(yc)
        clf_pliegue = construir_clasificador(clf_nombre, seed=seed)
        clf_pliegue.fit(np.vstack(xs_tr), np.concatenate(ys_tr))

        for i in idx_va:
            _, info_cands = datos_autos[i]
            for ic in info_cands:
                vec, _ = _vector_atributos(
                    ic["cand"]["puntaje"],
                    ic["prop"],
                    ic["cajas"],
                    ic["alto_rec"],
                    clf_pliegue,
                    ic["X_chars"],
                )
                X_oof_por_auto[i].append(vec)
                y_oof_por_auto[i].append(ic["y"])

    # evalua el reordenador con los mismos pliegues agrupados por auto
    cands_despues_train = [[] for _ in range(n_autos)]
    for idx_tr, idx_va in pliegues:
        X_tr = np.asarray([v for i in idx_tr for v in X_oof_por_auto[i]], dtype=np.float32)
        y_tr = np.asarray([y for i in idx_tr for y in y_oof_por_auto[i]], dtype=np.int64)
        reord_pliegue = _crear_modelo_reordenador(seed=seed)
        reord_pliegue.fit(X_tr, y_tr)

        for i in idx_va:
            _, info_cands = datos_autos[i]
            if not info_cands:
                cands_despues_train[i] = []
                continue
            X_va = np.asarray(X_oof_por_auto[i], dtype=np.float32)
            probs = reord_pliegue.predict_proba(X_va)[:, 1]
            ordenados = []
            for ic, prob in zip(info_cands, probs):
                nuevo = dict(ic["cand"])
                nuevo["puntaje_original"] = float(ic["cand"]["puntaje"])
                nuevo["puntaje"] = float(prob)
                ordenados.append(nuevo)
            ordenados.sort(key=lambda c: c["puntaje"], reverse=True)
            cands_despues_train[i] = ordenados

    met_antes = _metricas_candidatos(cands_antes_train, reales_train)
    met_despues = _metricas_candidatos(cands_despues_train, reales_train)

    # ajusta modelo final en todo train (usando atributos sin sesgo)
    X_all = np.asarray([v for xs in X_oof_por_auto for v in xs], dtype=np.float32)
    y_all = np.asarray([y for ys in y_oof_por_auto for y in ys], dtype=np.int64)
    modelo_final = _crear_modelo_reordenador(seed=seed)
    modelo_final.fit(X_all, y_all)

    salida_dir = Path(salida)
    salida_dir.mkdir(parents=True, exist_ok=True)
    paquete = {
        "modelo": modelo_final,
        "atributos": NOMBRES_ATRIBUTOS,
        "top_k": top_k,
        "cv_train_antes": met_antes,
        "cv_train_despues": met_despues,
    }
    ruta_out = salida_dir / "reordenador.joblib"
    joblib.dump(paquete, ruta_out)

    print(
        f"train_cv_antes autos={n_autos} P={met_antes['precision']:.4f} R={met_antes['recall']:.4f} "
        f"F1={met_antes['f1']:.4f} R@1={met_antes['recall_1']:.4f} R@3={met_antes['recall_3']:.4f} R@5={met_antes['recall_5']:.4f}"
    )
    print(
        f"train_cv_despues autos={n_autos} P={met_despues['precision']:.4f} R={met_despues['recall']:.4f} "
        f"F1={met_despues['f1']:.4f} R@1={met_despues['recall_1']:.4f} R@3={met_despues['recall_3']:.4f} R@5={met_despues['recall_5']:.4f}"
    )
    print(f"guardado: {ruta_out.as_posix()}")
    return paquete

# guarda hoja con ejemplos donde el reordenamiento corrige o empeora el top-1
def _guardar_hoja_comparacion(casos, destino, max_items=8, cols=4):
    lote = casos[:max_items]
    if not lote:
        return
    cw, ch, cab = 320, 230, 32
    n_rows = (len(lote) + cols - 1) // cols
    hoja = Image.new("RGB", (cols * cw, n_rows * ch), (255, 255, 255))
    dib = ImageDraw.Draw(hoja)
    for idx, item in enumerate(lote):
        r = idx // cols
        c = idx % cols
        ox, oy = c * cw, r * ch
        vis = item["bgr"].copy()
        for x1, y1, x2, y2 in item["reales"]:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 210, 0), 3)
        if item["caja_antes"] is not None:
            x1, y1, x2, y2 = item["caja_antes"]
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 230), 2)
        if item["caja_despues"] is not None:
            x1, y1, x2, y2 = item["caja_despues"]
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (230, 120, 0), 3)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        w, h = im.size
        esc = min((cw - 8) / max(w, 1), (ch - cab - 6) / max(h, 1))
        nw = max(1, int(round(w * esc)))
        nh = max(1, int(round(h * esc)))
        px = ox + (cw - nw) // 2
        py = oy + cab + (ch - cab - nh) // 2
        hoja.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
        dib.text((ox + 6, oy + 3), f"{item['nombre']} antes={item['iou_antes']:.2f} desp={item['iou_despues']:.2f}", fill=(0, 0, 0))
        dib.text((ox + 6, oy + 16), f"R:{item['txt_real']} A:{item['txt_antes']} D:{item['txt_despues']}", fill=(40, 40, 40))
        dib.rectangle([ox, oy, ox + cw - 1, oy + ch - 1], outline=(210, 210, 210), width=1)
    destino.parent.mkdir(parents=True, exist_ok=True)
    hoja.save(destino)

# evalua una sola vez en val antes y despues del reordenamiento (con y sin repetidas)
def evaluar_reordenamiento_val(
    csv_path="data/plates/plates.csv",
    clasificador_path="outputs/classic/clasificador_caracteres.joblib",
    reordenador_path="outputs/classic/reordenador.joblib",
    salida="outputs/classic",
):
    paq_clf = cargar_clasificador(clasificador_path)
    paq_reord = cargar_reordenador(reordenador_path)
    top_k = paq_reord.get("top_k", 5)

    autos = cargar_autos_split(csv_path, "val")
    placas_val = []
    txt_real_por_auto = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["split"] != "val":
                continue
            lp_img = fila["lp_image_path"].strip()
            texto = fila["text"].strip()
            if lp_img and texto:
                rep = fila.get("repeated", "False").strip().lower() in ("true", "1")
                placas_val.append((fila["image_path"].strip(), texto, rep))
                txt_real_por_auto.setdefault(fila["image_path"].strip(), texto)

    reales_all = []
    antes_all = []
    despues_all = []
    reps_auto = []
    txt_antes_por_auto = {}
    txt_despues_por_auto = {}
    corrige = []
    empeora = []

    for car_img, car_txt, rep in autos:
        bgr = leer_bgr(car_img)
        h, w = bgr.shape[:2]
        gts = [a_pixeles(c, w, h) for c in leer_yolo(car_txt)]
        cands_orig = localizar_placas(bgr)[:top_k]
        cands_reord = reordenar_candidatos(bgr, cands_orig, paq_clf, paq_reord, top_k=top_k)

        reales_all.append(gts)
        antes_all.append(cands_orig)
        despues_all.append(cands_reord)
        reps_auto.append(rep)

        if cands_orig:
            rec0, _ = recortar_candidato(bgr, cands_orig[0])
            cajas0 = segmentar_caracteres(rec0)
            _, t_antes = predecir_caracteres(paq_clf, [recortar_caja(rec0, c) for c in cajas0])
        else:
            t_antes = ""
        t_despues = cands_reord[0]["texto"] if cands_reord else ""
        txt_antes_por_auto[car_img] = t_antes
        txt_despues_por_auto[car_img] = t_despues

        iou_a = max((iou(cands_orig[0]["caja"], g) for g in gts), default=0.0) if cands_orig else 0.0
        iou_d = max((iou(cands_reord[0]["caja"], g) for g in gts), default=0.0) if cands_reord else 0.0
        ok_a = iou_a > 0.5
        ok_d = iou_d > 0.5
        if (not ok_a and ok_d) or (ok_a and not ok_d):
            caso = {
                "nombre": Path(car_img).stem,
                "bgr": bgr,
                "reales": gts,
                "caja_antes": cands_orig[0]["caja"] if cands_orig else None,
                "caja_despues": cands_reord[0]["caja"] if cands_reord else None,
                "iou_antes": iou_a,
                "iou_despues": iou_d,
                "txt_real": txt_real_por_auto.get(car_img, ""),
                "txt_antes": t_antes,
                "txt_despues": t_despues,
            }
            if not ok_a and ok_d:
                corrige.append(caso)
            else:
                empeora.append(caso)

    salida_dir = Path(salida)
    _guardar_hoja_comparacion(corrige, salida_dir / "reordenar_corrige.png", max_items=8)
    _guardar_hoja_comparacion(empeora, salida_dir / "reordenar_empeora.png", max_items=8)

    filas_csv = []
    # incluye filas de train CV guardadas en el paquete
    for etapa, m in (("antes", paq_reord["cv_train_antes"]), ("despues", paq_reord["cv_train_despues"])):
        filas_csv.append({
            "split": "train_cv",
            "subconjunto": "todos",
            "etapa": etapa,
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f1": round(m["f1"], 4),
            "recall_1": round(m["recall_1"], 4),
            "recall_3": round(m["recall_3"], 4),
            "recall_5": round(m["recall_5"], 4),
            "lprr_e2e": "",
        })

    for sub, filtrar in (("con_repetidas", False), ("sin_repetidas", True)):
        idx_a = [i for i, r in enumerate(reps_auto) if not filtrar or not r]
        m_a = _metricas_candidatos([antes_all[i] for i in idx_a], [reales_all[i] for i in idx_a])
        m_d = _metricas_candidatos([despues_all[i] for i in idx_a], [reales_all[i] for i in idx_a])

        pl_sub = [(c, t) for c, t, r in placas_val if not filtrar or not r]
        reales_t = [t for _, t in pl_sub]
        lprr_a = lprr([txt_antes_por_auto.get(c, "") for c, _ in pl_sub], reales_t)
        lprr_d = lprr([txt_despues_por_auto.get(c, "") for c, _ in pl_sub], reales_t)

        for etapa, m, lp_val in (("antes", m_a, lprr_a), ("despues", m_d, lprr_d)):
            fila = {
                "split": "val",
                "subconjunto": sub,
                "etapa": etapa,
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
                "recall_1": round(m["recall_1"], 4),
                "recall_3": round(m["recall_3"], 4),
                "recall_5": round(m["recall_5"], 4),
                "lprr_e2e": round(lp_val, 4),
            }
            filas_csv.append(fila)
            print(
                f"val {sub} {etapa} P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
                f"R@1={m['recall_1']:.4f} R@3={m['recall_3']:.4f} R@5={m['recall_5']:.4f} lprr_e2e={lp_val:.4f}"
            )

    csv_out = salida_dir / "reordenar_metricas.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas_csv[0].keys()))
        w.writeheader()
        w.writerows(filas_csv)

    print(f"corrige={len(corrige)} empeora={len(empeora)} guardado={csv_out.as_posix()}")
    return filas_csv, len(corrige), len(empeora)

def main():
    args = parsear_args()
    entrenar_reordenador(
        csv_path=args.csv,
        clasificador_path=args.clasificador,
        salida=args.salida,
        folds=args.folds,
        seed=args.seed,
        top_k=args.top_k,
    )
    if args.evaluar_val:
        evaluar_reordenamiento_val(
            csv_path=args.csv,
            clasificador_path=args.clasificador,
            reordenador_path=Path(args.salida) / "reordenador.joblib",
            salida=args.salida,
        )

if __name__ == "__main__":
    main()
