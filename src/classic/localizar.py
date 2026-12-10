import cv2
import numpy as np

from classic.preprocesar import preprocesar
from common.metricas import iou

# parametros del pipeline clasico en un solo diccionario
PARAMS = {
    "ancho_trabajo": 800,
    "clahe_clip": 2.0,
    "clahe_grid": 8,
    "bilat_d": 7,
    "bilat_sigma_color": 50,
    "bilat_sigma_space": 50,
    "modo": "ambos_tophat",
    "morf_w": 17,
    "morf_h": 5,
    "blur_k": 5,
    "cierres": ((13, 3), (21, 5), (9, 7)),
    "apertura_k": (3, 3),
    "area_min": 0.0012,
    "area_max": 0.055,
    "prop_min": 0.85,
    "prop_max": 6.0,
    "rect_min": 0.35,
    "w_min_px": 24,
    "h_min_px": 10,
    "nms_iou": 0.45,
    "eps_poli": 0.04,
    "area_poli_min": 0.65,
    "peso_grad": 0.25,
    "peso_morf": 0.20,
    "peso_rect": 0.15,
    "peso_fondo": 0.15,
    "peso_std": 0.10,
    "peso_trans": 0.15,
    "peso_prop": 0.10,
    "peso_pos": 0.10,
    "factor_tophat": 0.85,
}

# normaliza arreglo flotante a uint8 [0, 255]
def _norm_u8(arr):
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - mn) * (255.0 / (mx - mn)), 0, 255).astype(np.uint8)

# construye mapas de caracteristicas segun el modo de ablacion
def calcular_ramas(suave, params, modo=None):
    modo = modo or params["modo"]
    k_morf = cv2.getStructuringElement(cv2.MORPH_RECT, (params["morf_w"], params["morf_h"]))
    blackhat = cv2.morphologyEx(suave, cv2.MORPH_BLACKHAT, k_morf)
    tophat = cv2.morphologyEx(suave, cv2.MORPH_TOPHAT, k_morf)
    sobel_base = _norm_u8(np.abs(cv2.Sobel(suave, cv2.CV_32F, 1, 0, ksize=3)))

    if modo == "blackhat":
        ramas = [(blackhat, False)]
    elif modo == "sobel":
        ramas = [(sobel_base, False)]
    elif modo == "ambos":
        bh_sobel = _norm_u8(np.abs(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)))
        ramas = [(bh_sobel, False)]
    elif modo == "ambos_tophat":
        bh_sobel = _norm_u8(np.abs(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)))
        th_sobel = _norm_u8(np.abs(cv2.Sobel(tophat, cv2.CV_32F, 1, 0, ksize=3)))
        ramas = [(bh_sobel, False), (th_sobel, True)]
    else:
        raise ValueError(f"modo no soportado: {modo}")

    return ramas, blackhat, tophat, sobel_base

# umbralizacion Otsu y morfologia de cierre
def binarizar_y_cerrar(mapa, params, kernel_cierre):
    k = params["blur_k"]
    suavizado = cv2.GaussianBlur(mapa, (k, k), 0)
    _, binaria = cv2.threshold(suavizado, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k_cierre = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_cierre)
    cerrada = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, k_cierre)
    k_ap = cv2.getStructuringElement(cv2.MORPH_RECT, params["apertura_k"])
    limpia = cv2.morphologyEx(cerrada, cv2.MORPH_OPEN, k_ap)
    limpia = cv2.dilate(limpia, k_ap, iterations=1)
    return binaria, limpia

# extrae y puntua candidatos de una mascara binaria
def _candidatos_de_mascara(mascara, mapa, sobel_x, clahe, escala, h_orig, w_orig, params, es_tophat=False):
    h_t, w_t = mascara.shape
    area_img = float(h_t * w_t)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidatos = []

    for cnt in contornos:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < params["w_min_px"] or bh < params["h_min_px"]:
            continue
        area_rect = float(bw * bh)
        area_rel = area_rect / area_img
        if area_rel < params["area_min"] or area_rel > params["area_max"]:
            continue
        prop = bw / float(bh)
        if prop < params["prop_min"] or prop > params["prop_max"]:
            continue
        area_cnt = float(cv2.contourArea(cnt))
        rect = area_cnt / area_rect
        if rect < params["rect_min"]:
            continue

        roi_grad = float(sobel_x[y : y + bh, x : x + bw].mean()) / 255.0
        roi_mapa = float(mapa[y : y + bh, x : x + bw].mean()) / 255.0
        roi_clahe = clahe[y : y + bh, x : x + bw]
        p15, p85 = np.percentile(roi_clahe, [15, 85])
        fondo_s = (1.0 - float(p15) / 255.0) if es_tophat else (float(p85) / 255.0)
        std_s = min(1.0, float(roi_clahe.std()) / 75.0)

        franja = roi_clahe[bh // 4 : max(bh // 4 + 1, 3 * bh // 4), :]
        if franja.size > 0 and franja.shape[1] > 4:
            perfil = franja.mean(axis=0)
            um = perfil.mean()
            cambios = int(np.sum((perfil[:-1] > um) != (perfil[1:] > um)))
            trans_s = 1.0 if 8 <= cambios <= 28 else max(0.0, 1.0 - abs(cambios - 16) / 24.0)
        else:
            trans_s = 0.0

        prop_s = 1.0 if (2.0 <= prop <= 5.2 or 1.0 <= prop <= 1.7) else 0.5
        yc = (y + bh / 2.0) / float(h_t)
        pos_s = max(0.0, 1.0 - abs(yc - 0.65) / 0.50)

        puntaje = (
            params["peso_grad"] * roi_grad
            + params["peso_morf"] * roi_mapa
            + params["peso_rect"] * rect
            + params["peso_fondo"] * fondo_s
            + params["peso_std"] * std_s
            + params["peso_trans"] * trans_s
            + params["peso_prop"] * prop_s
            + params["peso_pos"] * pos_s
        )
        if es_tophat:
            puntaje *= params["factor_tophat"]

        x1 = max(0.0, x / escala)
        y1 = max(0.0, y / escala)
        x2 = min(float(w_orig), (x + bw) / escala)
        y2 = min(float(h_orig), (y + bh) / escala)
        cnt_orig = np.round(cnt.astype(np.float32) / escala).astype(np.int32)
        candidatos.append({
            "caja": (x1, y1, x2, y2),
            "puntaje": float(puntaje),
            "contorno": cnt_orig,
            "proporcion": float(prop),
            "rectangularidad": float(rect),
        })
    return candidatos

# supresion de no maximos simple usando iou de common/metricas.py
def _nms_candidatos(candidatos, umbral_iou):
    ordenados = sorted(candidatos, key=lambda c: c["puntaje"], reverse=True)
    elegidos = []
    for cand in ordenados:
        if all(iou(cand["caja"], prev["caja"]) <= umbral_iou for prev in elegidos):
            elegidos.append(cand)
    return elegidos

# localiza candidatos de matricula ordenados por puntaje
def localizar_placas(imagen_bgr, params=None, modo=None, devolver_etapas=False):
    cfg = dict(PARAMS)
    if params:
        cfg.update(params)
    modo_uso = modo or cfg["modo"]

    h_orig, w_orig = imagen_bgr.shape[:2]
    escala = cfg["ancho_trabajo"] / float(w_orig)
    w_t = cfg["ancho_trabajo"]
    h_t = max(1, int(round(h_orig * escala)))
    bgr_t = cv2.resize(imagen_bgr, (w_t, h_t), interpolation=cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR)

    prep = preprocesar(bgr_t, cfg)
    ramas, blackhat, tophat, sobel_x = calcular_ramas(prep["bilateral"], cfg, modo=modo_uso)

    cands = []
    bin_vis = None
    masc_vis = None
    mapa_vis = ramas[0][0]
    for mapa, es_th in ramas:
        for kc in cfg["cierres"]:
            bin_m, masc_m = binarizar_y_cerrar(mapa, cfg, kc)
            if bin_vis is None:
                bin_vis = bin_m
            masc_vis = masc_m if masc_vis is None else cv2.max(masc_vis, masc_m)
            cands.extend(
                _candidatos_de_mascara(
                    masc_m, mapa, sobel_x, prep["clahe"], escala, h_orig, w_orig, cfg, es_tophat=es_th
                )
            )
    cands = _nms_candidatos(cands, cfg["nms_iou"])

    if not devolver_etapas:
        return cands

    etapas = {
        "bgr": bgr_t,
        "gris": prep["gris"],
        "clahe": prep["clahe"],
        "bilateral": prep["bilateral"],
        "blackhat": blackhat,
        "tophat": tophat,
        "mapa": mapa_vis,
        "binaria": bin_vis,
        "morfologia": masc_vis,
        "escala": escala,
    }
    return cands, etapas

# ordena 4 esquinas: superior-izq, superior-der, inferior-der, inferior-izq
def _ordenar_esquinas(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    suma = pts.sum(axis=1)
    dif = np.diff(pts, axis=1).reshape(-1)
    return np.array([
        pts[np.argmin(suma)],
        pts[np.argmin(dif)],
        pts[np.argmax(suma)],
        pts[np.argmax(dif)],
    ], dtype=np.float32)

# extrae 4 esquinas confiables de un contorno o devuelve None
def esquinas_confiables(contorno, caja, params=None):
    cfg = PARAMS if params is None else params
    if contorno is None or len(contorno) < 4:
        return None
    peri = cv2.arcLength(contorno, True)
    if peri <= 0:
        return None
    aprox = cv2.approxPolyDP(contorno, cfg["eps_poli"] * peri, True)
    if len(aprox) != 4 or not cv2.isContourConvex(aprox):
        return None
    x1, y1, x2, y2 = caja
    area_caja = max(1.0, (x2 - x1) * (y2 - y1))
    area_poli = abs(float(cv2.contourArea(aprox)))
    if area_poli / area_caja < cfg["area_poli_min"]:
        return None
    return _ordenar_esquinas(aprox)

# recorta candidato y aplica correccion de perspectiva solo si hay 4 esquinas confiables
def recortar_candidato(imagen_bgr, candidato, params=None):
    h, w = imagen_bgr.shape[:2]
    caja = candidato["caja"]
    esquinas = esquinas_confiables(candidato.get("contorno"), caja, params=params)
    if esquinas is not None:
        tl, tr, br, bl = esquinas
        ancho_dst = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
        alto_dst = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
        if ancho_dst >= 16 and alto_dst >= 8:
            dst = np.array([
                [0, 0],
                [ancho_dst - 1, 0],
                [ancho_dst - 1, alto_dst - 1],
                [0, alto_dst - 1],
            ], dtype=np.float32)
            matriz = cv2.getPerspectiveTransform(esquinas, dst)
            recorte = cv2.warpPerspective(imagen_bgr, matriz, (ancho_dst, alto_dst))
            return recorte, True

    x1 = max(0, int(round(caja[0])))
    y1 = max(0, int(round(caja[1])))
    x2 = min(w, max(x1 + 1, int(round(caja[2]))))
    y2 = min(h, max(y1 + 1, int(round(caja[3]))))
    return imagen_bgr[y1:y2, x1:x2].copy(), False
