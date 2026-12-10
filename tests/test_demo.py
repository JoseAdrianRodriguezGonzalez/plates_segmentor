import csv
import importlib.util
import subprocess
import sys
from pathlib import Path
import cv2
import joblib
import numpy as np
import pytest

from classic.clasificar import cargar_caracteres_split
from classic.evaluar import cargar_autos_split
from classic.evaluar_lectura import cargar_placas_split
from demo.app import CAMPOS_REGISTRO, registrar_detecciones
from demo.predictores import PREDICTORES, PredictorClasico, PredictorYoloCrnn, crear_predictor
from ocr.datos import DatasetPlacas

class _ModeloConstante:
    def predict(self, X):
        return np.zeros(len(X), dtype=np.int64)

def test_predictores_registro_y_pesos_faltantes(tmp_path):
    assert "yolo_crnn" in PREDICTORES
    assert "clasico" in PREDICTORES
    with pytest.raises(ValueError):
        crear_predictor("no_existe")
    with pytest.raises(FileNotFoundError):
        PredictorYoloCrnn(det_weights=tmp_path / "det.pt", ocr_weights=tmp_path / "ocr.pt")
    with pytest.raises(FileNotFoundError):
        PredictorClasico(modelo_path=tmp_path / "clf.joblib")

def test_registrar_detecciones_csv(tmp_path):
    reg = tmp_path / "registro.csv"
    dets = [((10.0, 20.0, 100.0, 50.0), "AB123CD", 0.91234)]
    registrar_detecciones(reg, "data/raw/cars/images/a.jpg", "yolo_crnn", dets)
    registrar_detecciones(reg, "data/raw/cars/images/b.jpg", "clasico", dets)

    with reg.open("r", encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
        f.seek(0)
        cabecera = next(csv.reader(f))

    assert cabecera == CAMPOS_REGISTRO
    assert len(filas) == 2
    assert filas[0]["pipeline"] == "yolo_crnn"
    assert filas[0]["texto"] == "AB123CD"
    assert filas[0]["confianza"] == "0.9123"
    assert filas[1]["pipeline"] == "clasico"

def test_predictor_clasico_interfaz(tmp_path):
    ruta_modelo = tmp_path / "clf.joblib"
    joblib.dump({"modelo": _ModeloConstante(), "modo": "hog"}, ruta_modelo)
    pred = crear_predictor("clasico", modelo_path=ruta_modelo)

    img = np.full((400, 600, 3), 60, dtype=np.uint8)
    cv2.rectangle(img, (220, 230), (380, 275), (235, 235, 235), -1)
    for x in range(232, 370, 18):
        cv2.rectangle(img, (x, 240), (x + 8, 265), (20, 20, 20), -1)

    res = pred.predecir(img)
    assert len(res) == 1
    caja, texto, conf = res[0]
    assert len(caja) == 4
    assert isinstance(texto, str)
    assert isinstance(conf, float)

def test_evaluar_final_bloquea_test_sin_confirmar():
    script = Path("scripts/evaluar_final.py")
    proc = subprocess.run(
        [sys.executable, str(script), "--split", "test"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "--confirmar" in proc.stdout

def test_lectores_respetan_split_pedido(tmp_path):
    spec = importlib.util.spec_from_file_location("evaluar_final", Path("scripts/evaluar_final.py"))
    mod_final = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_final)

    filas = []
    esperados = {"train": ("A", 0), "val": ("B", 1), "test": ("C", 2)}
    for sp, (letra, clase) in esperados.items():
        car_img = tmp_path / f"car_{sp}.jpg"
        car_txt = tmp_path / f"car_{sp}.txt"
        lp_img = tmp_path / f"lp_{sp}.jpg"
        lp_txt = tmp_path / f"lp_{sp}.txt"
        cv2.imwrite(str(car_img), np.full((60, 120, 3), 180, dtype=np.uint8))
        cv2.imwrite(str(lp_img), np.full((32, 96, 3), 220, dtype=np.uint8))
        car_txt.write_text("0 0.5 0.5 0.5 0.4\n", encoding="utf-8")
        lp_txt.write_text(f"{clase} 0.5 0.5 0.2 0.6\n", encoding="utf-8")
        filas.append({
            "split": sp,
            "image_path": car_img.as_posix(),
            "annotation_path": car_txt.as_posix(),
            "lp_image_path": lp_img.as_posix(),
            "lp_annotation_path": lp_txt.as_posix(),
            "text": letra,
            "rows": "1",
            "repeated": "False",
        })

    csv_path = tmp_path / "plates_test_splits.csv"
    campos = ["split", "image_path", "annotation_path", "lp_image_path", "lp_annotation_path", "text", "rows", "repeated"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)

    for sp, (letra, clase) in esperados.items():
        autos_f, placas_f = mod_final.cargar_split(csv_path, sp)
        assert [Path(a[0]).name for a in autos_f] == [f"car_{sp}.jpg"]
        assert [p["text"] for p in placas_f] == [letra]

        autos_c = cargar_autos_split(csv_path, sp)
        assert [Path(a[0]).name for a in autos_c] == [f"car_{sp}.jpg"]

        placas_c = cargar_placas_split(csv_path, sp)
        assert [p["text"] for p in placas_c] == [letra]

        _, y_c, grupos_c, _ = cargar_caracteres_split(csv_path, sp)
        assert y_c.tolist() == [clase]
        assert grupos_c.tolist() == [letra]

        ds = DatasetPlacas(csv_path, split=sp, aumentar=False)
        assert [m[1] for m in ds.muestras] == [letra]
