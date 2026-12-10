import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import median
import numpy as np
from PIL import Image

ALFABETO = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# lista de (clase, xc, yc, w, h)
def leer_yolo(ruta):
    cajas = []
    for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
        s = linea.strip()
        if not s:
            continue
        partes = s.split()
        clase = int(partes[0])
        xc, yc, w, h = (float(x) for x in partes[1:5])
        cajas.append((clase, xc, yc, w, h))
    return cajas

# caja normalizada a x1, y1, x2, y2 en pixeles
def a_pixeles(caja, ancho, alto):
    if len(caja) == 5:
        _, xc, yc, w, h = caja
    else:
        xc, yc, w, h = caja
    x1 = (xc - w / 2.0) * ancho
    y1 = (yc - h / 2.0) * alto
    x2 = (xc + w / 2.0) * ancho
    y2 = (yc + h / 2.0) * alto
    return x1, y1, x2, y2

# separa caracteres en filas: ordena por yc y corta si el salto supera 0.5 de la altura mediana
def separar_filas(cajas):
    if not cajas:
        return []
    h_med = median(c[4] for c in cajas)
    ordenadas = sorted(cajas, key=lambda c: c[2])
    filas = [[ordenadas[0]]]
    for caja in ordenadas[1:]:
        if caja[2] - filas[-1][-1][2] > 0.5 * h_med:
            filas.append([caja])
        else:
            filas[-1].append(caja)
    return filas

# fila superior primero, cada fila de izquierda a derecha
def texto_placa(cajas):
    filas = separar_filas(cajas)
    letras = []
    for fila in filas:
        for caja in sorted(fila, key=lambda c: c[1]):
            letras.append(ALFABETO[caja[0]])
    return "".join(letras)

# md5 hexadecimal de un archivo
def md5_archivo(ruta):
    h = hashlib.md5()
    with Path(ruta).open("rb") as f:
        for bloque in iter(lambda: f.read(65536), b""):
            h.update(bloque)
    return h.hexdigest()

# normaliza ruta relativa con / y sin ./ inicial
def ruta_relativa(ruta):
    s = Path(ruta).as_posix()
    if s.startswith("./"):
        return s[2:]
    return s

# asocia un recorte lp_path a su caja real cuando el auto tiene mas de una caja
def asociar_caja_real(car_rgb, cajas_px, lp_path):
    if len(cajas_px) == 1:
        return 0
    with Image.open(lp_path) as im:
        larr = np.asarray(im.convert("RGB"), dtype=np.int16)
    lh, lw = larr.shape[0], larr.shape[1]
    w, h = car_rgb.size
    mejor_idx = 0
    mejor_mae = float("inf")
    for idx, (x1, y1, x2, y2) in enumerate(cajas_px):
        rx1 = max(0, int(round(x1)))
        ry1 = max(0, int(round(y1)))
        rx2 = min(w, int(round(x2)))
        ry2 = min(h, int(round(y2)))
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        rec = car_rgb.crop((rx1, ry1, rx2, ry2)).resize((lw, lh), Image.BILINEAR)
        mae = float(np.abs(np.asarray(rec, dtype=np.int16) - larr).mean())
        if mae < mejor_mae:
            mejor_mae = mae
            mejor_idx = idx
    return mejor_idx

# busca el archivo txt de una placa en data/raw/lps/annotations considerando prefijos 0 y fr_
def buscar_anotacion_lp(lp_img_path, lps_dir):
    lps_dir = Path(lps_dir)
    rel = Path(lp_img_path).relative_to(lps_dir / "images")
    ann_dir = lps_dir / "annotations" / rel.parent
    stem = rel.stem
    for nombre in (f"{stem}.txt", f"0{stem}.txt", f"fr_{stem}.txt"):
        cand = ann_dir / nombre
        if cand.exists():
            return cand
    return None

# empareja cada caja de auto con su placa en lps_dir por tamano y diferencia media de pixeles
def emparejar_autos_placas(car_items, lps_dir, tol_px=2, umbral_mae=15.0):
    lps_dir = Path(lps_dir)
    lp_imgs = sorted((lps_dir / "images").rglob("*.jpg"))

    lps_por_ancho = defaultdict(list)
    todos_lps = []
    for p in lp_imgs:
        rel = ruta_relativa(p)
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.int16)
        h, w = arr.shape[0], arr.shape[1]
        lps_por_ancho[w].append((rel, w, h, arr))
        todos_lps.append(rel)

    cands_por_caja = {}
    cands_por_lp = defaultdict(list)
    todas_cajas = []

    for car_rel, ann_rel in car_items:
        cajas = leer_yolo(ann_rel)
        with Image.open(car_rel) as im:
            rgb = im.convert("RGB")
            ancho, alto = rgb.size
            for idx, caja in enumerate(cajas):
                clave = (car_rel, idx)
                todas_cajas.append(clave)
                x1, y1, x2, y2 = a_pixeles(caja, ancho, alto)
                rx1 = max(0, int(round(x1)))
                ry1 = max(0, int(round(y1)))
                rx2 = min(ancho, int(round(x2)))
                ry2 = min(alto, int(round(y2)))
                recorte = np.asarray(rgb.crop((rx1, ry1, rx2, ry2)), dtype=np.int16)
                ch, cw = recorte.shape[0], recorte.shape[1]
                encontrados = []
                for w_cand in range(cw - tol_px, cw + tol_px + 1):
                    for lp_rel, lw, lh, larr in lps_por_ancho.get(w_cand, ()):
                        if abs(ch - lh) > tol_px:
                            continue
                        if (cw, ch) != (lw, lh):
                            comp = np.asarray(
                                Image.fromarray(recorte.astype(np.uint8)).resize((lw, lh)),
                                dtype=np.int16,
                            )
                        else:
                            comp = recorte
                        mae = float(np.abs(comp - larr).mean())
                        if mae <= umbral_mae:
                            encontrados.append((lp_rel, mae))
                            cands_por_lp[lp_rel].append((clave, mae))
                encontrados.sort(key=lambda x: x[1])
                cands_por_caja[clave] = encontrados

    emparejados = []
    cajas_sin_pareja = []
    ambiguos_cajas = []
    lps_asignados = set()
    ambiguos_lps = set()

    for clave in todas_cajas:
        cands = cands_por_caja[clave]
        if not cands:
            cajas_sin_pareja.append(clave)
        elif len(cands) > 1:
            ambiguos_cajas.append((clave, cands))
            for lp_rel, _ in cands:
                ambiguos_lps.add(lp_rel)
        else:
            lp_rel, mae = cands[0]
            if len(cands_por_lp[lp_rel]) > 1:
                ambiguos_cajas.append((clave, cands))
                ambiguos_lps.add(lp_rel)
            else:
                emparejados.append((clave[0], clave[1], lp_rel, mae))
                lps_asignados.add(lp_rel)

    placas_sin_pareja = [n for n in todos_lps if n not in lps_asignados and n not in ambiguos_lps]
    return {
        "tol_px": tol_px,
        "umbral_mae": umbral_mae,
        "emparejados": emparejados,
        "cajas_sin_pareja": cajas_sin_pareja,
        "placas_sin_pareja": placas_sin_pareja,
        "ambiguos_cajas": ambiguos_cajas,
        "ambiguos_placas": sorted(ambiguos_lps),
    }
