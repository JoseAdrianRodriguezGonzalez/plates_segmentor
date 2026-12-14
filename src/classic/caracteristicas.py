import math
import cv2
import numpy as np

MODOS_CARACTERISTICAS = ("hog", "lbp", "geometricas", "todas")
TAM_CARACTER = (24, 32)

# construye tabla de mapeo de LBP de 8 vecinos a 59 patrones uniformes
def _crear_lut_lbp():
    lut = np.full(256, 58, dtype=np.uint8)
    idx = 0
    for val in range(256):
        bits = [(val >> b) & 1 for b in range(8)]
        trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if trans <= 2:
            lut[val] = idx
            idx += 1
    return lut

_LUT_LBP = _crear_lut_lbp()

# convierte a gris, conserva proporcion con relleno y normaliza contraste a tamano fijo
def normalizar_caracter(recorte, ancho=TAM_CARACTER[0], alto=TAM_CARACTER[1]):
    if recorte.ndim == 3:
        gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
    else:
        gris = recorte.copy()
    h, w = gris.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((alto, ancho), dtype=np.uint8)

    borde = np.concatenate([gris[0, :], gris[-1, :], gris[:, 0], gris[:, -1]])
    fondo = int(round(float(np.median(borde))))

    escala = min(ancho / float(w), alto / float(h))
    nw = max(1, min(ancho, int(round(w * escala))))
    nh = max(1, min(alto, int(round(h * escala))))
    interp = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_CUBIC
    redim = cv2.resize(gris, (nw, nh), interpolation=interp)

    lienzo = np.full((alto, ancho), fondo, dtype=np.uint8)
    ox = (ancho - nw) // 2
    oy = (alto - nh) // 2
    lienzo[oy : oy + nh, ox : ox + nw] = redim

    p2, p98 = np.percentile(lienzo, [2, 98])
    if p98 - p2 > 10.0:
        norm = np.clip((lienzo.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0.0, 255.0)
        return norm.astype(np.uint8)
    return lienzo

# extrae descriptor HOG (celdas 8x8, bloques 2x2, 9 bins, normalizacion L2-Hys)
def extraer_hog(gris_norm, tam_celda=8, bins=9):
    if gris_norm.shape != (TAM_CARACTER[1], TAM_CARACTER[0]):
        gris_norm = cv2.resize(gris_norm, TAM_CARACTER, interpolation=cv2.INTER_AREA)
    img = gris_norm.astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0) * (bins / 180.0)

    b0 = np.floor(ang).astype(np.int32) % bins
    b1 = (b0 + 1) % bins
    w1 = ang - np.floor(ang)
    w0 = 1.0 - w1

    h, w = img.shape
    cy, cx = h // tam_celda, w // tam_celda
    celdas = np.zeros((cy, cx, bins), dtype=np.float32)
    for r in range(cy):
        y0, y1 = r * tam_celda, (r + 1) * tam_celda
        for c in range(cx):
            x0, x1 = c * tam_celda, (c + 1) * tam_celda
            m = mag[y0:y1, x0:x1].ravel()
            np.add.at(celdas[r, c], b0[y0:y1, x0:x1].ravel(), m * w0[y0:y1, x0:x1].ravel())
            np.add.at(celdas[r, c], b1[y0:y1, x0:x1].ravel(), m * w1[y0:y1, x0:x1].ravel())

    bloques = []
    for r in range(cy - 1):
        for c in range(cx - 1):
            blk = celdas[r : r + 2, c : c + 2, :].ravel()
            blk = blk / math.sqrt(float(np.dot(blk, blk)) + 1e-6)
            blk = np.minimum(blk, 0.2)
            blk = blk / math.sqrt(float(np.dot(blk, blk)) + 1e-6)
            bloques.append(blk)
    return np.concatenate(bloques).astype(np.float32)

# extrae histograma LBP uniforme en rejilla espacial
def extraer_lbp(gris_norm, filas=2, cols=2):
    arr = gris_norm
    c = arr[1:-1, 1:-1]
    vecinos = (
        arr[0:-2, 0:-2],
        arr[0:-2, 1:-1],
        arr[0:-2, 2:],
        arr[1:-1, 2:],
        arr[2:, 2:],
        arr[2:, 1:-1],
        arr[2:, 0:-2],
        arr[1:-1, 0:-2],
    )
    codigo = np.zeros(c.shape, dtype=np.uint8)
    for bit, v in enumerate(vecinos):
        codigo |= ((v >= c).astype(np.uint8) << bit)
    uni = _LUT_LBP[codigo]

    h, w = uni.shape
    ys = np.linspace(0, h, filas + 1, dtype=int)
    xs = np.linspace(0, w, cols + 1, dtype=int)
    hists = []
    for r in range(filas):
        for col in range(cols):
            celda = uni[ys[r] : ys[r + 1], xs[col] : xs[col + 1]]
            hist = np.bincount(celda.ravel(), minlength=59).astype(np.float32)
            total = float(hist.sum())
            if total > 0.0:
                hist /= total
            hists.append(hist)
    return np.concatenate(hists).astype(np.float32)

# binariza caracter normalizado asegurando que el trazo quede en blanco
def _mascara_trazo(gris_norm):
    _, bin_inv = cv2.threshold(gris_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, bin_pos = cv2.threshold(gris_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    borde = np.concatenate([gris_norm[0, :], gris_norm[-1, :], gris_norm[:, 0], gris_norm[:, -1]])
    interior = gris_norm[4:-4, 4:-4] if gris_norm.shape[0] > 8 and gris_norm.shape[1] > 8 else gris_norm
    if float(interior.mean()) > float(borde.mean()) + 5.0:
        return bin_pos
    return bin_inv

# extrae caracteristicas geometricas y topologicas del caracter
def extraer_geometricas(gris_norm, tam_orig=None):
    h, w = gris_norm.shape[:2]
    if tam_orig is not None and tam_orig[1] > 0:
        prop = float(np.clip(tam_orig[0] / float(tam_orig[1]), 0.1, 2.5))
    else:
        prop = float(w) / float(max(h, 1))
    log_prop = math.log(prop)

    masc = _mascara_trazo(gris_norm)
    fg = (masc > 0).astype(np.float32)
    area_tot = float(h * w)
    densidad = float(fg.mean())

    contornos, jerarquia = cv2.findContours(masc, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    solidez = 0.0
    compacidad = 0.0
    llenado_bbox = 0.0
    hoyos = 0.0
    if contornos and jerarquia is not None:
        areas = [cv2.contourArea(c) for c in contornos]
        idx_max = int(np.argmax(areas))
        area_max = float(areas[idx_max])
        cnt = contornos[idx_max]
        _, _, bw, bh = cv2.boundingRect(cnt)
        llenado_bbox = area_max / float(max(bw * bh, 1))
        hull = cv2.convexHull(cnt)
        area_hull = float(cv2.contourArea(hull))
        solidez = area_max / area_hull if area_hull > 0.0 else 0.0
        peri = float(cv2.arcLength(cnt, True))
        compacidad = (4.0 * math.pi * area_max / (peri * peri)) if peri > 0.0 else 0.0
        for i, h_info in enumerate(jerarquia[0]):
            if h_info[3] >= 0 and areas[i] >= 4.0:
                hoyos += 1.0

    sim_h = 1.0 - float(np.abs(fg - fg[:, ::-1]).mean())
    sim_v = 1.0 - float(np.abs(fg - fg[::-1, :]).mean())

    m = cv2.moments(fg)
    hu = cv2.HuMoments(m).reshape(-1)
    hu_log = [float(-math.copysign(1.0, v) * math.log10(abs(v) + 1e-12)) if v != 0.0 else 0.0 for v in hu]

    ys = np.linspace(0, h, 5, dtype=int)
    xs = np.linspace(0, w, 4, dtype=int)
    zonas = []
    for r in range(4):
        for col in range(3):
            zonas.append(float(fg[ys[r] : ys[r + 1], xs[col] : xs[col + 1]].mean()))

    cruces = []
    for frac in (0.25, 0.50, 0.75):
        fila = fg[min(h - 1, int(round(frac * (h - 1)))), :] > 0.5
        col = fg[:, min(w - 1, int(round(frac * (w - 1))))] > 0.5
        cruces.append(float(np.sum(fila[:-1] != fila[1:])) / 6.0)
        cruces.append(float(np.sum(col[:-1] != col[1:])) / 6.0)

    vec = [
        prop,
        log_prop,
        densidad,
        llenado_bbox,
        solidez,
        compacidad,
        hoyos / 3.0,
        sim_h,
        sim_v,
        *hu_log,
        *zonas,
        *cruces,
    ]
    return np.asarray(vec, dtype=np.float32)

# extrae vector de caracteristicas segun modo: hog, lbp, geometricas o todas
def extraer_caracteristicas(recorte, modo="todas"):
    if modo not in MODOS_CARACTERISTICAS:
        raise ValueError(f"modo no soportado: {modo}")
    h_orig, w_orig = recorte.shape[:2]
    norm = normalizar_caracter(recorte)
    if modo == "hog":
        return extraer_hog(norm)
    if modo == "lbp":
        return extraer_lbp(norm)
    if modo == "geometricas":
        return extraer_geometricas(norm, tam_orig=(w_orig, h_orig))
    return np.concatenate([
        extraer_hog(norm),
        extraer_lbp(norm),
        extraer_geometricas(norm, tam_orig=(w_orig, h_orig)),
    ]).astype(np.float32)
