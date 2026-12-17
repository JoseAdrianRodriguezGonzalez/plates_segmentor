import csv
import shutil
from collections import Counter
from pathlib import Path
from PIL import Image

from common.datos import leer_yolo

CSV_PLACAS = Path("data/plates/plates.csv")
CARS_IMGS = Path("data/raw/cars/images")
SALIDA = Path("outputs/yolo_det")
TAG_ORIENTACION = 274

# construye nombre unico con pais, categoria y nombre de archivo
def nombre_unico(img_path):
    rel = Path(img_path).relative_to(CARS_IMGS)
    stem_unico = "__".join(rel.with_suffix("").parts)
    return stem_unico, rel.suffix.lower()

def main():
    filas_unicas = {}
    with CSV_PLACAS.open("r", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            car_img = fila["image_path"].strip()
            if not car_img:
                continue
            filas_unicas[car_img] = (fila["split"], car_img, fila["annotation_path"].strip())

    for sub in ("images", "labels"):
        destino_sub = SALIDA / sub
        if destino_sub.exists():
            shutil.rmtree(destino_sub)
        for sp in ("train", "val", "test"):
            (destino_sub / sp).mkdir(parents=True, exist_ok=True)

    por_split = Counter()
    usados = set()
    multi_orig = 0
    multi_copia = 0
    con_exif_orient = 0
    orient_no_normal = []

    for split, car_img, car_txt in sorted(filas_unicas.values()):
        src_img = Path(car_img)
        src_txt = Path(car_txt)
        stem_unico, ext = nombre_unico(src_img)
        assert stem_unico not in usados, f"nombre repetido {stem_unico}"
        usados.add(stem_unico)

        dst_img = SALIDA / "images" / split / f"{stem_unico}{ext}"
        dst_txt = SALIDA / "labels" / split / f"{stem_unico}.txt"
        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_txt, dst_txt)
        por_split[split] += 1

        with Image.open(src_img) as im:
            orient = im.getexif().get(TAG_ORIENTACION)
        if orient is not None:
            con_exif_orient += 1
            if orient != 1:
                orient_no_normal.append((car_img, orient))

        cajas_src = leer_yolo(src_txt)
        cajas_dst = leer_yolo(dst_txt)
        assert dst_txt.exists(), f"falta etiqueta para {dst_img}"
        assert len(cajas_src) == len(cajas_dst), f"diferencia de cajas en {car_img}"
        if len(cajas_src) >= 2:
            multi_orig += 1
            if len(cajas_dst) >= 2:
                multi_copia += 1

    for sp in ("train", "val", "test"):
        imgs = sorted((SALIDA / "images" / sp).glob("*.jpg"))
        lbls = sorted((SALIDA / "labels" / sp).glob("*.txt"))
        assert len(imgs) == len(lbls), f"desajuste en {sp}"
        for im_p in imgs:
            assert (SALIDA / "labels" / sp / f"{im_p.stem}.txt").exists()

    assert multi_orig == multi_copia, "se perdieron cajas multiples"

    yaml_path = SALIDA / "data.yaml"
    contenido = "\n".join([
        f"path: {SALIDA.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        "  0: placa",
        "",
    ])
    yaml_path.write_text(contenido, encoding="utf-8")

    print(f"data.yaml: {yaml_path.as_posix()}")
    for sp in ("train", "val", "test"):
        print(f"{sp}: {por_split[sp]}")
    print(f"imagenes con 2 o mas cajas conservadas: {multi_copia}/{multi_orig}")
    print(f"imagenes con etiqueta EXIF Orientation: {con_exif_orient}")
    print(f"imagenes con EXIF Orientation distinta de 1: {len(orient_no_normal)}")

if __name__ == "__main__":
    main()
