import csv
from pathlib import Path
import cv2
import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import classic.reordenar as mod_reord
from classic.reordenar import entrenar_reordenador, reordenar_candidatos
from demo.predictores import PREDICTORES, PredictorClasico, crear_predictor

class _ClfConstante:
    def predict(self, X):
        return np.zeros(len(X), dtype=np.int64)

    def predict_proba(self, X):
        probs = np.full((len(X), 36), 0.01, dtype=np.float32)
        probs[:, 0] = 0.65
        return probs

def _placa_sintetica(fondo_auto=60):
    img = np.full((400, 600, 3), fondo_auto, dtype=np.uint8)
    x1, y1, x2, y2 = 220, 230, 380, 275
    cv2.rectangle(img, (x1, y1), (x2, y2), (235, 235, 235), -1)
    for x in range(232, 370, 18):
        cv2.rectangle(img, (x, 240), (x + 8, 265), (20, 20, 20), -1)
    return img, (x1, y1, x2, y2)

def test_reordenar_candidatos_sube_el_mejor():
    img, caja_real = _placa_sintetica()
    cands = [
        {"caja": (20.0, 20.0, 160.0, 65.0), "puntaje": 0.90, "contorno": None},
        {"caja": tuple(float(v) for v in caja_real), "puntaje": 0.40, "contorno": None},
    ]
    paq_clf = {"modelo": _ClfConstante(), "modo": "hog", "clasificador": "knn"}

    # regresion logistica simple entrenada para premiar candidatos con varios caracteres
    X_demo = np.array([
        [0.9, 0.0, 0.0, 0.0, 0.0, 3.0],
        [0.8, 1.0, 0.5, 0.5, 0.2, 3.0],
        [0.4, 6.0, 0.9, 0.9, 0.8, 3.5],
        [0.5, 7.0, 0.9, 0.9, 0.9, 3.5],
    ], dtype=np.float32)
    y_demo = np.array([0, 0, 1, 1], dtype=np.int64)
    modelo_r = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
    modelo_r.fit(X_demo, y_demo)
    paq_reord = {"modelo": modelo_r, "top_k": 5}

    reord = reordenar_candidatos(img, cands, paq_clf, paq_reord, top_k=5)
    assert len(reord) == 2
    assert reord[0]["caja"] == tuple(float(v) for v in caja_real)
    assert reord[0]["puntaje_original"] == pytest.approx(0.40)
    assert reord[0]["puntaje"] > reord[1]["puntaje"]
    assert isinstance(reord[0]["texto"], str) and len(reord[0]["texto"]) >= 4

def test_entrenar_reordenador_no_usa_val_ni_test(tmp_path, monkeypatch):
    filas = []
    for i in range(4):
        img, (x1, y1, x2, y2) = _placa_sintetica(fondo_auto=50 + i * 5)
        car_img = tmp_path / f"train_car_{i}.jpg"
        car_txt = tmp_path / f"train_car_{i}.txt"
        lp_img = tmp_path / f"train_lp_{i}.jpg"
        lp_txt = tmp_path / f"train_lp_{i}.txt"

        cv2.imwrite(str(car_img), img)
        cv2.imwrite(str(lp_img), img[y1:y2, x1:x2])
        xc = ((x1 + x2) / 2.0) / 600.0
        yc = ((y1 + y2) / 2.0) / 400.0
        wn = (x2 - x1) / 600.0
        hn = (y2 - y1) / 400.0
        car_txt.write_text(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n", encoding="utf-8")
        lp_txt.write_text("0 0.25 0.50 0.12 0.55\n1 0.65 0.50 0.12 0.55\n", encoding="utf-8")
        filas.append({
            "split": "train",
            "image_path": car_img.as_posix(),
            "annotation_path": car_txt.as_posix(),
            "lp_image_path": lp_img.as_posix(),
            "lp_annotation_path": lp_txt.as_posix(),
            "text": "AB",
            "rows": "1",
            "repeated": "False",
        })

    # agrega filas de val y test con rutas inexistentes para garantizar que nunca se abran
    for sp in ("val", "test"):
        filas.append({
            "split": sp,
            "image_path": (tmp_path / f"prohibido_{sp}_car.jpg").as_posix(),
            "annotation_path": (tmp_path / f"prohibido_{sp}_car.txt").as_posix(),
            "lp_image_path": (tmp_path / f"prohibido_{sp}_lp.jpg").as_posix(),
            "lp_annotation_path": (tmp_path / f"prohibido_{sp}_lp.txt").as_posix(),
            "text": "ZZ",
            "rows": "1",
            "repeated": "False",
        })

    csv_path = tmp_path / "plates_tmp.csv"
    campos = ["split", "image_path", "annotation_path", "lp_image_path", "lp_annotation_path", "text", "rows", "repeated"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)

    clf_path = tmp_path / "clf_base.joblib"
    joblib.dump({"modelo": _ClfConstante(), "clasificador": "knn", "modo": "hog"}, clf_path)

    leidas = []
    orig_leer = mod_reord.leer_bgr
    def _espia_leer(ruta):
        leidas.append(Path(ruta).name)
        assert "val" not in Path(ruta).name and "test" not in Path(ruta).name
        return orig_leer(ruta)

    monkeypatch.setattr(mod_reord, "leer_bgr", _espia_leer)
    monkeypatch.setattr(mod_reord, "construir_clasificador", lambda nombre, seed=42: _ClfConstante())

    def _fit_noop(self, X, y):
        return self
    _ClfConstante.fit = _fit_noop

    # agrega un candidato negativo sintetico junto al positivo para que haya ambas clases
    orig_loc = mod_reord.localizar_placas
    def _loc_con_neg(bgr):
        cs = orig_loc(bgr)
        neg = {"caja": (10.0, 10.0, 90.0, 40.0), "puntaje": 0.1, "contorno": None}
        return cs + [neg]
    monkeypatch.setattr(mod_reord, "localizar_placas", _loc_con_neg)

    paq = entrenar_reordenador(
        csv_path=csv_path,
        clasificador_path=clf_path,
        salida=tmp_path,
        folds=2,
        seed=42,
        top_k=5,
    )
    assert (tmp_path / "reordenador.joblib").exists()
    assert len(leidas) > 0
    assert all("val" not in n and "test" not in n for n in leidas)
    assert "modelo" in paq

def test_predictor_clasico_reordenado_y_defecto(tmp_path):
    assert "clasico_reordenado" in PREDICTORES
    clf_path = tmp_path / "clf.joblib"
    joblib.dump({"modelo": _ClfConstante(), "modo": "hog"}, clf_path)

    pred_def = PredictorClasico(modelo_path=clf_path)
    assert pred_def.reordenar is False

    with pytest.raises(FileNotFoundError):
        PredictorClasico(modelo_path=clf_path, reordenar=True, reordenador_path=tmp_path / "no.joblib")

    X_demo = np.array([
        [0.9, 0.0, 0.0, 0.0, 0.0, 3.0],
        [0.4, 6.0, 0.9, 0.9, 0.8, 3.5],
    ], dtype=np.float32)
    y_demo = np.array([0, 1], dtype=np.int64)
    modelo_r = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
    modelo_r.fit(X_demo, y_demo)
    reord_path = tmp_path / "reord.joblib"
    joblib.dump({"modelo": modelo_r, "top_k": 5}, reord_path)

    pred_r = crear_predictor("clasico_reordenado", modelo_path=clf_path, reordenador_path=reord_path)
    assert pred_r.reordenar is True
    img, _ = _placa_sintetica()
    res = pred_r.predecir(img)
    assert len(res) == 1
    assert len(res[0][0]) == 4
    assert isinstance(res[0][1], str)
    assert isinstance(res[0][2], float)
