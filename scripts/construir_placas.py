import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from common.datos import (
    buscar_anotacion_lp,
    emparejar_autos_placas,
    leer_yolo,
    md5_archivo,
    ruta_relativa,
    separar_filas,
    texto_placa,
)

SPLITS_DIR = Path("data/splits")
LPS_DIR = Path("data/raw/lps")
SALIDA_CSV = Path("data/plates/plates.csv")
TOL_PX = 2
UMBRAL_MAE = 15.0
CORRECCIONES = {
    "BE4": "MAZH826",
    "BEd28": "CDMA053",
}

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--salida", default=str(SALIDA_CSV))
    return p.parse_args()

def main():
    args = parsear_args()
    salida_csv = Path(args.salida)
    archivos_split = [
        ("train", SPLITS_DIR / "train_images_cars.csv"),
        ("val", SPLITS_DIR / "validation_images_cars.csv"),
        ("test", SPLITS_DIR / "test_images_cars.csv"),
    ]
    autos = []
    for sp, ruta_csv in archivos_split:
        with ruta_csv.open("r", encoding="utf-8", newline="") as f:
            for fila in csv.DictReader(f):
                img_rel = ruta_relativa(fila["image_path"].strip())
                ann_rel = ruta_relativa(fila["annotation_path"].strip())
                autos.append((sp, img_rel, ann_rel))

    car_items = [(img_rel, ann_rel) for _, img_rel, ann_rel in autos]
    res = emparejar_autos_placas(car_items, LPS_DIR, tol_px=TOL_PX, umbral_mae=UMBRAL_MAE)

    placas_por_auto = defaultdict(list)
    for car_rel, box_idx, lp_rel, mae in res["emparejados"]:
        placas_por_auto[car_rel].append((box_idx, lp_rel, mae))

    # resolver anotacion, texto y filas de cada placa emparejada
    info_lp = {}
    sin_txt_lp = []
    for _, _, lp_rel, _ in res["emparejados"]:
        ann_lp = buscar_anotacion_lp(lp_rel, LPS_DIR)
        if ann_lp is None:
            sin_txt_lp.append(lp_rel)
            continue
        ann_lp_rel = ruta_relativa(ann_lp)
        cajas_lp = leer_yolo(ann_lp)
        stem = Path(lp_rel).stem
        texto = CORRECCIONES.get(stem, texto_placa(cajas_lp))
        n_filas = len(separar_filas(cajas_lp))
        info_lp[lp_rel] = (ann_lp_rel, texto, n_filas)

    # construir filas preliminares
    filas = []
    for sp, img_rel, ann_rel in autos:
        asociadas = sorted(placas_por_auto.get(img_rel, []))
        if asociadas:
            for _, lp_rel, _ in asociadas:
                if lp_rel not in info_lp:
                    continue
                lp_ann, texto, n_filas = info_lp[lp_rel]
                filas.append({
                    "split": sp,
                    "image_path": img_rel,
                    "annotation_path": ann_rel,
                    "lp_image_path": lp_rel,
                    "lp_annotation_path": lp_ann,
                    "text": texto,
                    "rows": n_filas,
                    "repeated": False,
                })
        else:
            filas.append({
                "split": sp,
                "image_path": img_rel,
                "annotation_path": ann_rel,
                "lp_image_path": "",
                "lp_annotation_path": "",
                "text": "",
                "rows": "",
                "repeated": False,
            })

    # detectar fugas entre particiones por texto o md5
    md5_car = {}
    md5_lp = {}
    splits_por_md5 = defaultdict(set)
    splits_por_text = defaultdict(set)

    for fila in filas:
        sp = fila["split"]
        ip = fila["image_path"]
        if ip not in md5_car:
            md5_car[ip] = md5_archivo(ip)
        splits_por_md5[md5_car[ip]].add(sp)
        lp = fila["lp_image_path"]
        if lp:
            if lp not in md5_lp:
                md5_lp[lp] = md5_archivo(lp)
            splits_por_md5[md5_lp[lp]].add(sp)
        txt = fila["text"]
        if txt:
            splits_por_text[txt].add(sp)

    rep_por_split = Counter()
    for fila in filas:
        sp = fila["split"]
        if sp in ("val", "test"):
            rep_md5 = len(splits_por_md5[md5_car[fila["image_path"]]]) > 1
            if fila["lp_image_path"] and len(splits_por_md5[md5_lp[fila["lp_image_path"]]]) > 1:
                rep_md5 = True
            rep_txt = bool(fila["text"]) and len(splits_por_text[fila["text"]]) > 1
            if rep_md5 or rep_txt:
                fila["repeated"] = True
                rep_por_split[sp] += 1

    salida_csv.parent.mkdir(parents=True, exist_ok=True)
    campos = [
        "split",
        "image_path",
        "annotation_path",
        "lp_image_path",
        "lp_annotation_path",
        "text",
        "rows",
        "repeated",
    ]
    with salida_csv.open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(filas)

    distinto_nombre = [
        (c, lp, mae)
        for c, _, lp, mae in res["emparejados"]
        if Path(c).stem != Path(lp).stem
    ]
    autos_split = Counter(sp for sp, _, _ in autos)
    placas_split = Counter(f["split"] for f in filas if f["lp_image_path"])

    print(f"guardado: {salida_csv.as_posix()} filas={len(filas)}")
    print(f"emparejamiento tol_px={TOL_PX} umbral_mae={UMBRAL_MAE}")
    print(f"emparejados: {len(res['emparejados'])}")
    print(f"cajas_auto_sin_pareja: {len(res['cajas_sin_pareja'])}")
    print(f"placas_sin_pareja: {len(res['placas_sin_pareja'])}")
    print(f"cajas_ambiguas: {len(res['ambiguos_cajas'])}")
    print(f"placas_ambiguas: {len(res['ambiguos_placas'])}")
    print(f"placas_sin_txt: {len(sin_txt_lp)}")
    print(f"emparejados_distinto_nombre: {len(distinto_nombre)}")
    for c, lp, mae in distinto_nombre:
        print(f"{c} {lp} mae={mae:.2f}")
    for sp in ("train", "val", "test"):
        print(f"split={sp} autos={autos_split[sp]} placas={placas_split[sp]} repeated={rep_por_split[sp]}")

if __name__ == "__main__":
    main()
