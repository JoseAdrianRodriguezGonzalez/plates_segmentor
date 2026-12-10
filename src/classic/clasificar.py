import argparse
import csv
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from classic.caracteristicas import (
    MODOS_CARACTERISTICAS,
    extraer_caracteristicas,
    extraer_geometricas,
    extraer_hog,
    extraer_lbp,
    normalizar_caracter,
)
from classic.evaluar import leer_bgr
from common.datos import ALFABETO, a_pixeles, leer_yolo

CLASIFICADORES = ("svm", "rf", "knn", "mlp")

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/plates/plates.csv")
    p.add_argument("--salida", default="outputs/classic")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

# construye pipeline con escalado para cada clasificador
def construir_clasificador(nombre, seed=42):
    if nombre == "svm":
        clf = SVC(C=10.0, kernel="rbf", gamma="scale", random_state=seed)
    elif nombre == "rf":
        clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    elif nombre == "knn":
        clf = KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
    elif nombre == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=300,
            early_stopping=True,
            random_state=seed,
        )
    else:
        raise ValueError(f"clasificador no soportado: {nombre}")
    return make_pipeline(StandardScaler(), clf)

# recorta una caja (x1, y1, x2, y2) de una imagen
def recortar_caja(img, caja):
    h, w = img.shape[:2]
    x1 = max(0, int(round(caja[0])))
    y1 = max(0, int(round(caja[1])))
    x2 = min(w, max(x1 + 1, int(round(caja[2]))))
    y2 = min(h, max(y1 + 1, int(round(caja[3]))))
    return img[y1:y2, x1:x2]

# carga recortes reales de caracteres y grupos (texto de placa) de un split
def cargar_caracteres_split(csv_path, split):
    assert split in ("train", "val", "test"), "split no valido"
    x_hog, x_lbp, x_geo = [], [], []
    etiquetas = []
    grupos = []
    repetidas = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["split"] != split:
                continue
            lp_img = fila["lp_image_path"].strip()
            lp_txt = fila["lp_annotation_path"].strip()
            if not lp_img or not lp_txt:
                continue
            bgr = leer_bgr(lp_img)
            h, w = bgr.shape[:2]
            cajas = leer_yolo(lp_txt)
            grupo = fila["text"].strip() or lp_img
            rep = fila.get("repeated", "False").strip().lower() in ("true", "1")
            for caja in cajas:
                clase = caja[0]
                rec = recortar_caja(bgr, a_pixeles(caja, w, h))
                rh, rw = rec.shape[:2]
                norm = normalizar_caracter(rec)
                x_hog.append(extraer_hog(norm))
                x_lbp.append(extraer_lbp(norm))
                x_geo.append(extraer_geometricas(norm, tam_orig=(rw, rh)))
                etiquetas.append(clase)
                grupos.append(grupo)
                repetidas.append(rep)

    feats = {
        "hog": np.asarray(x_hog, dtype=np.float32),
        "lbp": np.asarray(x_lbp, dtype=np.float32),
        "geometricas": np.asarray(x_geo, dtype=np.float32),
    }
    feats["todas"] = np.hstack([feats["hog"], feats["lbp"], feats["geometricas"]]).astype(np.float32)
    return feats, np.asarray(etiquetas, dtype=np.int64), np.asarray(grupos), np.asarray(repetidas, dtype=bool)

# evalua un clasificador con validacion cruzada agrupada por texto de placa
def evaluar_cv_agrupada(X, y, grupos, nombre_clf, folds=5, seed=42):
    gkf = GroupKFold(n_splits=folds)
    accs = []
    f1s = []
    for idx_tr, idx_va in gkf.split(X, y, grupos):
        modelo = construir_clasificador(nombre_clf, seed=seed)
        modelo.fit(X[idx_tr], y[idx_tr])
        preds = modelo.predict(X[idx_va])
        accs.append(float(accuracy_score(y[idx_va], preds)))
        f1s.append(float(f1_score(y[idx_va], preds, average="macro", zero_division=0)))
    return {
        "acc_media": float(np.mean(accs)),
        "acc_std": float(np.std(accs, ddof=1)),
        "f1_media": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s, ddof=1)),
    }

# carga paquete guardado del clasificador
def cargar_clasificador(ruta="outputs/classic/clasificador_caracteres.joblib"):
    return joblib.load(ruta)

# predice clases y texto para una lista de recortes ordenados
def predecir_caracteres(paquete, recortes):
    if not recortes:
        return [], ""
    modo = paquete["modo"]
    X = np.asarray([extraer_caracteristicas(r, modo=modo) for r in recortes], dtype=np.float32)
    clases = [int(c) for c in paquete["modelo"].predict(X)]
    texto = "".join(ALFABETO[c] for c in clases)
    return clases, texto

def main():
    args = parsear_args()
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    feats, y, grupos, _ = cargar_caracteres_split(args.csv, split="train")
    print(f"train_caracteres={len(y)} clases={len(np.unique(y))} grupos={len(np.unique(grupos))}")
    for m in MODOS_CARACTERISTICAS:
        print(f"dim_{m}={feats[m].shape[1]}")

    # comparativa de clasificadores con las tres familias de caracteristicas
    filas_clf = []
    for clf_nombre in CLASIFICADORES:
        res = evaluar_cv_agrupada(feats["todas"], y, grupos, clf_nombre, folds=args.folds, seed=args.seed)
        fila = {"clasificador": clf_nombre, "modo": "todas", "dim": feats["todas"].shape[1], **res}
        filas_clf.append(fila)
        print(
            f"clf={clf_nombre} modo=todas acc={res['acc_media']:.4f}±{res['acc_std']:.4f} "
            f"f1_macro={res['f1_media']:.4f}±{res['f1_std']:.4f}"
        )

    mejor_clf = max(filas_clf, key=lambda r: (r["f1_media"], r["acc_media"]))["clasificador"]

    # ablacion de caracteristicas con el mejor clasificador
    filas_ab = []
    for modo in MODOS_CARACTERISTICAS:
        if modo == "todas":
            base = next(r for r in filas_clf if r["clasificador"] == mejor_clf)
            fila = dict(base)
        else:
            res = evaluar_cv_agrupada(feats[modo], y, grupos, mejor_clf, folds=args.folds, seed=args.seed)
            fila = {"clasificador": mejor_clf, "modo": modo, "dim": feats[modo].shape[1], **res}
        filas_ab.append(fila)
        print(
            f"ablacion clf={mejor_clf} modo={modo} dim={fila['dim']} "
            f"acc={fila['acc_media']:.4f}±{fila['acc_std']:.4f} "
            f"f1_macro={fila['f1_media']:.4f}±{fila['f1_std']:.4f}"
        )

    campos = ["clasificador", "modo", "dim", "acc_media", "acc_std", "f1_media", "f1_std"]
    csv_clf = salida / "clasificadores_cv.csv"
    with csv_clf.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas_clf)

    csv_ab = salida / "ablacion_caracteristicas.csv"
    with csv_ab.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas_ab)

    # entrena modelo final en todo train con el mejor clasificador y mejor modo de caracteristicas
    mejor_ab = max(filas_ab, key=lambda r: (r["f1_media"], r["acc_media"]))
    modo_final = mejor_ab["modo"]
    modelo_final = construir_clasificador(mejor_clf, seed=args.seed)
    modelo_final.fit(feats[modo_final], y)

    paquete = {
        "modelo": modelo_final,
        "clasificador": mejor_clf,
        "modo": modo_final,
        "alfabeto": ALFABETO,
        "cv_acc_media": mejor_ab["acc_media"],
        "cv_f1_media": mejor_ab["f1_media"],
    }
    ruta_modelo = salida / "clasificador_caracteres.joblib"
    joblib.dump(paquete, ruta_modelo)
    print(f"elegido clf={mejor_clf} modo={modo_final} cv_acc={mejor_ab['acc_media']:.4f} cv_f1={mejor_ab['f1_media']:.4f}")
    print(f"guardado: {ruta_modelo.as_posix()}")

if __name__ == "__main__":
    main()
