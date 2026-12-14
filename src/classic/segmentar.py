from statistics import median
import cv2
import numpy as np

from common.datos import separar_filas
from common.metricas import iou

# parametros de segmentacion en un solo diccionario
PARAMS_SEG = {
    "alto_min_trabajo": 64,
    "ancho_max_trabajo": 320,
    "clahe_clip": 2.0,
    "clahe_grid": 4,
    "blur_k": 3,
    "adapt_bloques": (15, 25),
    "adapt_c": 6,
    "h_min_1f": 0.30,
    "h_min_2f": 0.20,
    "h_max": 0.90,
    "area_min": 0.005,
    "area_max": 0.16,
    "prop_min": 0.12,
    "prop_max": 1.15,
    "llenado_min": 0.16,
    "llenado_max": 0.92,
    "xc_min": 0.080,
    "xc_max": 0.97,
    "yc_min": 0.12,
    "yc_max": 0.88,
    "ratio_h_min": 0.75,
    "ratio_h_max": 1.30,
    "iou_supresion": 0.55,
    "prop_dos_filas": 1.8,
    "peso_inv": 1.00,
}

# mejora contraste de recorte de placa y genera binarizaciones Otsu y adaptativa en ambas polaridades
def binarizar_placa(imagen, params=None):
    cfg = PARAMS_SEG if params is None else params
    if imagen.ndim == 3:
        gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    else:
        gris = imagen.copy()

    clahe = cv2.createCLAHE(
        clipLimit=cfg["clahe_clip"],
        tileGridSize=(cfg["clahe_grid"], cfg["clahe_grid"]),
    ).apply(gris)
    k = cfg["blur_k"]
    suave = cv2.GaussianBlur(clahe, (k, k), 0) if k >= 3 else clahe

    _, otsu_inv = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, otsu_pos = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mascaras = [
        ("otsu_inv", otsu_inv, True),
        ("otsu_pos", otsu_pos, False),
    ]
    for bloque in cfg["adapt_bloques"]:
        b = bloque if bloque % 2 == 1 else bloque + 1
        ad_inv = cv2.adaptiveThreshold(
            suave, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, b, cfg["adapt_c"]
        )
        ad_pos = cv2.adaptiveThreshold(
            suave, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, b, -cfg["adapt_c"]
        )
        mascaras.append((f"adapt_{b}_inv", ad_inv, True))
        mascaras.append((f"adapt_{b}_pos", ad_pos, False))
    return clahe, mascaras

# filtra componentes por area, proporcion, altura, llenado, posicion y consistencia
def filtrar_componentes(componentes, ancho, alto, params=None):
    cfg = PARAMS_SEG if params is None else params
    area_img = float(max(ancho * alto, 1))
    es_dos_filas = (ancho / float(max(alto, 1))) < cfg["prop_dos_filas"]
    h_min = cfg["h_min_2f"] if es_dos_filas else cfg["h_min_1f"]

    validas = []
    for comp in componentes:
        x1, y1, x2, y2 = comp["caja"]
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        if w < 2.0 or h < 4.0:
            continue
        h_rel = h / float(alto)
        if h_rel < h_min or h_rel > cfg["h_max"]:
            continue
        area_cc = float(comp.get("area", w * h * 0.5))
        area_rel = area_cc / area_img
        if area_rel < cfg["area_min"] or area_rel > cfg["area_max"]:
            continue
        prop = w / h
        if prop < cfg["prop_min"] or prop > cfg["prop_max"]:
            continue
        llenado = area_cc / max(w * h, 1.0)
        if llenado < cfg["llenado_min"] or llenado > cfg["llenado_max"]:
            continue
        xc = (x1 + x2) / (2.0 * ancho)
        yc = (y1 + y2) / (2.0 * alto)
        if xc < cfg["xc_min"] or xc > cfg["xc_max"]:
            continue
        if yc < cfg["yc_min"] or yc > cfg["yc_max"]:
            continue
        if w > 0.35 * ancho:
            continue
        validas.append((float(x1), float(y1), float(x2), float(y2)))

    if not validas:
        return []

    # quita cajas contenidas dentro de otra mayor o muy solapadas
    validas.sort(key=lambda c: (c[2] - c[0]) * (c[3] - c[1]), reverse=True)
    limpias = []
    for cand in validas:
        cx1, cy1, cx2, cy2 = cand
        area_c = max(1.0, (cx2 - cx1) * (cy2 - cy1))
        descartar = False
        for prev in limpias:
            ix1 = max(cx1, prev[0])
            iy1 = max(cy1, prev[1])
            ix2 = min(cx2, prev[2])
            iy2 = min(cy2, prev[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / area_c > 0.70 or iou(cand, prev) > cfg["iou_supresion"]:
                descartar = True
                break
        if not descartar:
            limpias.append(cand)

    if len(limpias) >= 3:
        h_med = median(c[3] - c[1] for c in limpias)
        limpias = [
            c for c in limpias
            if cfg["ratio_h_min"] * h_med <= (c[3] - c[1]) <= cfg["ratio_h_max"] * h_med
        ]
    return limpias

# ordena cajas (x1, y1, x2, y2) por filas de arriba a abajo y de izquierda a derecha
def ordenar_caracteres(cajas):
    if not cajas:
        return []
    items = []
    for idx, (x1, y1, x2, y2) in enumerate(cajas):
        xc = (x1 + x2) / 2.0
        yc = (y1 + y2) / 2.0
        w = x2 - x1
        h = y2 - y1
        items.append((idx, xc, yc, w, h))
    filas = separar_filas(items)
    ordenadas = []
    for fila in filas:
        for item in sorted(fila, key=lambda c: c[1]):
            ordenadas.append(cajas[item[0]])
    return ordenadas

# extrae componentes conectados filtrados de una mascara binaria
def _componentes_de_mascara(mascara, params):
    h_img, w_img = mascara.shape
    num, _, stats, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    comps = []
    for i in range(1, num):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 6:
            continue
        comps.append({"caja": (x, y, x + w, y + h), "area": area})
    return filtrar_componentes(comps, w_img, h_img, params=params)

# puntua calidad de un conjunto de cajas candidatas de caracteres
def _puntuar_cajas(cajas, ancho, alto, es_inv, params):
    n = len(cajas)
    if n == 0:
        return -1.0
    if 4 <= n <= 9:
        s_n = 1.0 - abs(n - 6.8) * 0.06
    elif n == 3 or n == 10:
        s_n = 0.55
    else:
        s_n = max(0.05, 0.45 - abs(n - 7) * 0.08)

    alturas = np.array([c[3] - c[1] for c in cajas], dtype=np.float32)
    h_med = float(np.median(alturas))
    cv_h = float(np.std(alturas) / max(h_med, 1.0))
    s_h = max(0.0, 1.0 - 2.0 * cv_h)

    ycs = np.array([(c[1] + c[3]) / (2.0 * alto) for c in cajas], dtype=np.float32)
    es_dos_filas = (ancho / float(max(alto, 1))) < params["prop_dos_filas"]
    if es_dos_filas:
        s_y = 0.8
    else:
        s_y = max(0.0, 1.0 - 4.0 * float(np.std(ycs)))

    x_min = min(c[0] for c in cajas) / float(ancho)
    x_max = max(c[2] for c in cajas) / float(ancho)
    cobertura = min(1.0, (x_max - x_min) / 0.72)

    puntaje = 0.40 * s_n + 0.25 * s_h + 0.20 * s_y + 0.15 * cobertura
    if es_inv:
        puntaje *= params["peso_inv"]
    return float(puntaje)

# segmenta caracteres en un recorte de placa y devuelve cajas ordenadas (x1, y1, x2, y2)
def segmentar_caracteres(imagen, params=None, devolver_info=False):
    cfg = dict(PARAMS_SEG)
    if params:
        cfg.update(params)
    h_orig, w_orig = imagen.shape[:2]
    if h_orig < 4 or w_orig < 8:
        return ([], {}) if devolver_info else []

    escala = 1.0
    if h_orig < cfg["alto_min_trabajo"]:
        escala = cfg["alto_min_trabajo"] / float(h_orig)
    if w_orig * escala > cfg["ancho_max_trabajo"]:
        escala = cfg["ancho_max_trabajo"] / float(w_orig)

    if abs(escala - 1.0) > 1e-3:
        w_t = max(8, int(round(w_orig * escala)))
        h_t = max(4, int(round(h_orig * escala)))
        interp = cv2.INTER_CUBIC if escala > 1.0 else cv2.INTER_AREA
        img_t = cv2.resize(imagen, (w_t, h_t), interpolation=interp)
    else:
        img_t = imagen
        h_t, w_t = h_orig, w_orig

    clahe, mascaras = binarizar_placa(img_t, cfg)
    mejor_cajas = []
    mejor_score = -2.0
    mejor_nombre = ""
    mejor_mascara = None
    for nombre, masc, es_inv in mascaras:
        cajas = _componentes_de_mascara(masc, cfg)
        score = _puntuar_cajas(cajas, w_t, h_t, es_inv, cfg)
        if score > mejor_score:
            mejor_score = score
            mejor_cajas = cajas
            mejor_nombre = nombre
            mejor_mascara = masc

    cajas_orig = []
    for x1, y1, x2, y2 in mejor_cajas:
        ox1 = max(0.0, min(float(w_orig), x1 / escala))
        oy1 = max(0.0, min(float(h_orig), y1 / escala))
        ox2 = max(0.0, min(float(w_orig), x2 / escala))
        oy2 = max(0.0, min(float(h_orig), y2 / escala))
        if ox2 > ox1 + 1.0 and oy2 > oy1 + 1.0:
            cajas_orig.append((ox1, oy1, ox2, oy2))

    ordenadas = ordenar_caracteres(cajas_orig)
    if not devolver_info:
        return ordenadas
    return ordenadas, {
        "metodo": mejor_nombre,
        "puntaje": mejor_score,
        "mascara": mejor_mascara,
        "clahe": clahe,
    }
