import csv
import importlib.util
import subprocess
import sys
from pathlib import Path
import pytest

from demo.predictores import PREDICTORES, PredictorYoloCrnn

def test_evaluar_final_v2_bloquea_test_sin_confirmar():
    proc = subprocess.run(
        [sys.executable, "scripts/evaluar_final_v2.py", "--split", "test"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "--confirmar" in proc.stdout

def test_evaluar_final_v2_cargar_split_respeta_split(tmp_path):
    spec = importlib.util.spec_from_file_location("evaluar_final_v2", Path("scripts/evaluar_final_v2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    csv_path = tmp_path / "plates_tmp.csv"
    campos = ["split", "image_path", "annotation_path", "lp_image_path", "lp_annotation_path", "text", "rows", "repeated"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for sp, txt in (("train", "AAA"), ("val", "BBB"), ("test", "CCC")):
            w.writerow({
                "split": sp,
                "image_path": f"car_{sp}.jpg",
                "annotation_path": f"car_{sp}.txt",
                "lp_image_path": f"lp_{sp}.jpg",
                "lp_annotation_path": f"lp_{sp}.txt",
                "text": txt,
                "rows": "1",
                "repeated": "False",
            })

    for sp, txt in (("train", "AAA"), ("val", "BBB"), ("test", "CCC")):
        autos, placas = mod.cargar_split(csv_path, sp)
        assert [a[0] for a in autos] == [f"car_{sp}.jpg"]
        assert [p["text"] for p in placas] == [txt]

def test_predictor_yolo_crnn_v2_registrado_y_pesos_faltantes(tmp_path):
    assert "yolo_crnn_v2" in PREDICTORES
    with pytest.raises(FileNotFoundError):
        PredictorYoloCrnn(
            det_weights=tmp_path / "det.pt",
            usar_v2=True,
            ocr_v2_weights=(tmp_path / "s42.pt", tmp_path / "s43.pt", tmp_path / "s44.pt"),
        )
