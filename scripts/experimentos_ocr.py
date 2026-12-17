import argparse
import csv
import shutil
import statistics
from pathlib import Path
from types import SimpleNamespace
import torch
from ultralytics import YOLO

from ocr.entrenar import entrenar_ocr
from ocr.evaluar import evaluar_ocr
from ocr.modelo import cargar_modelo_ocr
from yolo.pipeline import evaluar_val

CSV_PLACAS = "data/plates/plates.csv"
DET_WEIGHTS = "outputs/yolo_det/train/weights/best.pt"
EXP_DIR = Path("outputs/ocr/exp")
SALIDA_CSV = Path("outputs/ocr/experimentos.csv")
SEMILLAS = (42, 43, 44)
UMBRAL_DOS_FILAS = 1.4
IOU_NMS = 0.7
IMGSZ = 640

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--conf_det", type=float, default=0.50)
    p.add_argument("--umbral_dos_filas", type=float, default=UMBRAL_DOS_FILAS)
    return p.parse_args()

def guardar_csv(filas):
    SALIDA_CSV.parent.mkdir(parents=True, exist_ok=True)
    campos = [
        "variante",
        "semilla",
        "lprr_real",
        "exactitud_caracter",
        "lprr_e2e",
        "lprr_filas1",
        "lprr_filas2",
        "lprr_real_sin_rep",
        "exactitud_caracter_sin_rep",
        "lprr_e2e_sin_rep",
        "lprr_filas1_sin_rep",
        "lprr_filas2_sin_rep",
    ]
    with SALIDA_CSV.open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(filas)

def correr_variante(nombre, cfg, det_modelo, device, conf_det, filas_csv):
    resultados = []
    for seed in SEMILLAS:
        salida_run = EXP_DIR / f"{nombre}_s{seed}"
        args_tr = SimpleNamespace(
            csv=CSV_PLACAS,
            salida=str(salida_run),
            epochs=200,
            patience=30,
            batch=64,
            lr=1e-3,
            seed=seed,
            workers=0,
            overfit=0,
            usar_auto=cfg["usar_auto"],
            prob_auto=0.7,
            umbral_dos_filas=cfg["umbral_dos_filas"],
            canales=cfg["canales"],
        )
        print(f"inicio {nombre} seed={seed} cfg={cfg}")
        best_path = entrenar_ocr(args_tr)

        res_ocr = evaluar_ocr(best_path, csv_path=CSV_PLACAS, salida=None, verbose=False)
        ocr_modelo = cargar_modelo_ocr(best_path, device)
        args_e2e = SimpleNamespace(
            csv=CSV_PLACAS,
            conf=conf_det,
            iou_nms=IOU_NMS,
            imgsz=IMGSZ,
        )
        res_e2e = evaluar_val(det_modelo, ocr_modelo, device, args_e2e, verbose=False)

        fila = {
            "variante": nombre,
            "semilla": seed,
            "lprr_real": f"{res_ocr['lprr_real']:.4f}",
            "exactitud_caracter": f"{res_ocr['exactitud_caracter']:.4f}",
            "lprr_e2e": f"{res_e2e['lprr_e2e']:.4f}",
            "lprr_filas1": f"{res_ocr['lprr_filas1']:.4f}",
            "lprr_filas2": f"{res_ocr['lprr_filas2']:.4f}",
            "lprr_real_sin_rep": f"{res_ocr['lprr_real_sin_rep']:.4f}",
            "exactitud_caracter_sin_rep": f"{res_ocr['exactitud_caracter_sin_rep']:.4f}",
            "lprr_e2e_sin_rep": f"{res_e2e['lprr_e2e_sin_rep']:.4f}",
            "lprr_filas1_sin_rep": f"{res_ocr['lprr_filas1_sin_rep']:.4f}",
            "lprr_filas2_sin_rep": f"{res_ocr['lprr_filas2_sin_rep']:.4f}",
        }
        filas_csv.append(fila)
        guardar_csv(filas_csv)
        resultados.append((seed, best_path, res_ocr, res_e2e))
        print(
            f"fin {nombre} seed={seed} lprr_real={res_ocr['lprr_real']:.4f} "
            f"sin_rep={res_ocr['lprr_real_sin_rep']:.4f} lprr_e2e={res_e2e['lprr_e2e']:.4f} "
            f"e2e_sin_rep={res_e2e['lprr_e2e_sin_rep']:.4f}"
        )
    return resultados

def _ms(vals):
    return statistics.mean(vals), statistics.stdev(vals)

def main():
    args = parsear_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det_modelo = YOLO(DET_WEIGHTS)
    filas_csv = []

    variantes = [
        ("V0", {"usar_auto": False, "umbral_dos_filas": None, "canales": 1}),
        ("V2", {"usar_auto": True, "umbral_dos_filas": args.umbral_dos_filas, "canales": 1}),
    ]
    por_var = {}
    for nombre, cfg in variantes:
        res = correr_variante(nombre, cfg, det_modelo, device, args.conf_det, filas_csv)
        por_var[nombre] = res

    print("resumen por variante (con y sin repetidas)")
    for nombre in ("V0", "V2"):
        res = por_var[nombre]
        for clave, src_idx in (
            ("lprr_real", 2),
            ("exactitud_caracter", 2),
            ("lprr_e2e", 3),
            ("lprr_filas1", 2),
            ("lprr_filas2", 2),
            ("lprr_real_sin_rep", 2),
            ("exactitud_caracter_sin_rep", 2),
            ("lprr_e2e_sin_rep", 3),
        ):
            m, s = _ms([r[src_idx][clave] for r in res])
            print(f"{nombre} {clave} mean={m:.4f} std={s:.4f}")

    # guardar mejor corrida de V2 en outputs/ocr/final/best.pt y su hoja de errores
    mejor_v2 = max(por_var["V2"], key=lambda r: (r[2]["lprr_real"], r[3]["lprr_e2e"]))
    final_dir = Path("outputs/ocr/final")
    final_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mejor_v2[1], final_dir / "best.pt")
    print(f"mejor_V2 seed={mejor_v2[0]} copiado a {(final_dir / 'best.pt').as_posix()}")
    evaluar_ocr(final_dir / "best.pt", csv_path=CSV_PLACAS, salida=final_dir, verbose=True)

if __name__ == "__main__":
    main()
