import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

from classic.localizar import PARAMS
from classic.preprocesar import preprocesar
from common.datos import a_pixeles, leer_yolo

CSV_PLACAS = Path("data/plates/plates.csv")
SALIDA = Path("outputs/classic/comparacion_bordes.png")

def _leer_bgr(ruta):
    return cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_COLOR)

def _norm_u8(arr):
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - mn) * (255.0 / (mx - mn)), 0, 255).astype(np.uint8)

def metodo_canny(suave):
    return cv2.Canny(suave, 80, 180)

def metodo_scharr(suave):
    gx = cv2.Scharr(suave, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(suave, cv2.CV_32F, 0, 1)
    return _norm_u8(np.hypot(gx, gy))

def metodo_laplaciano(suave):
    blur = cv2.GaussianBlur(suave, (5, 5), 0)
    lap = np.abs(cv2.Laplacian(blur, cv2.CV_32F, ksize=3))
    return _norm_u8(lap)

def metodo_hough(bgr, suave):
    vis = bgr.copy()
    bordes = cv2.Canny(suave, 80, 180)
    lineas = cv2.HoughLinesP(bordes, 1, np.pi / 180.0, threshold=50, minLineLength=30, maxLineGap=10)
    if lineas is not None:
        for x1, y1, x2, y2 in lineas.reshape(-1, 4)[:120]:
            cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 240), 2)
    return vis

def metodo_harris(bgr, suave):
    vis = bgr.copy()
    resp = cv2.cornerHarris(np.float32(suave), 2, 3, 0.04)
    resp = cv2.dilate(resp, None)
    umbral = 0.01 * float(resp.max())
    ys, xs = np.where(resp > umbral)
    for x, y in zip(xs[::2], ys[::2]):
        cv2.circle(vis, (int(x), int(y)), 2, (0, 0, 240), -1)
    return vis

def metodo_shi_tomasi(bgr, suave):
    vis = bgr.copy()
    esquinas = cv2.goodFeaturesToTrack(suave, maxCorners=100, qualityLevel=0.02, minDistance=10)
    if esquinas is not None:
        for x, y in esquinas.reshape(-1, 2):
            cv2.circle(vis, (int(x), int(y)), 3, (0, 220, 0), -1)
    return vis

def metodo_poligonal(bgr, suave):
    vis = bgr.copy()
    bordes = cv2.Canny(suave, 80, 180)
    bordes = cv2.dilate(bordes, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    contornos, _ = cv2.findContours(bordes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos = sorted(contornos, key=cv2.contourArea, reverse=True)[:40]
    for cnt in contornos:
        if cv2.contourArea(cnt) < 80:
            continue
        peri = cv2.arcLength(cnt, True)
        aprox = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        color = (0, 230, 0) if len(aprox) == 4 else (0, 210, 230)
        cv2.drawContours(vis, [aprox], -1, color, 2)
    return vis

def metodo_snakes(bgr, suave, caja_init, n_pts=80, pasos=80, alpha=0.15, beta=0.4, gamma=0.5):
    vis = bgr.copy()
    h, w = suave.shape
    gx = cv2.Sobel(suave, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(suave, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.GaussianBlur(np.hypot(gx, gy), (9, 9), 2.0)
    mag = mag / (float(mag.max()) + 1e-6)
    fx = cv2.Sobel(mag, cv2.CV_32F, 1, 0, ksize=3)
    fy = cv2.Sobel(mag, cv2.CV_32F, 0, 1, ksize=3)

    x1, y1, x2, y2 = caja_init
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    rx = max(12.0, (x2 - x1) * 0.68)
    ry = max(8.0, (y2 - y1) * 0.80)
    ang = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    xs = np.clip(cx + rx * np.cos(ang), 1, w - 2).astype(np.float32)
    ys = np.clip(cy + ry * np.sin(ang), 1, h - 2).astype(np.float32)
    pts_init = np.stack([xs, ys], axis=1).astype(np.int32)

    a = np.zeros((n_pts, n_pts), dtype=np.float32)
    for i in range(n_pts):
        a[i, i] = 2 * alpha + 6 * beta
        a[i, (i - 1) % n_pts] = -alpha - 4 * beta
        a[i, (i + 1) % n_pts] = -alpha - 4 * beta
        a[i, (i - 2) % n_pts] = beta
        a[i, (i + 2) % n_pts] = beta
    inv = np.linalg.inv(np.eye(n_pts, dtype=np.float32) + gamma * a)

    for _ in range(pasos):
        ix = np.clip(np.round(xs).astype(np.int32), 0, w - 1)
        iy = np.clip(np.round(ys).astype(np.int32), 0, h - 1)
        xs = np.clip(inv @ (xs + gamma * 4.0 * fx[iy, ix]), 1, w - 2)
        ys = np.clip(inv @ (ys + gamma * 4.0 * fy[iy, ix]), 1, h - 2)

    pts_fin = np.stack([xs, ys], axis=1).astype(np.int32)
    cv2.polylines(vis, [pts_init], True, (230, 210, 0), 1)
    cv2.polylines(vis, [pts_fin], True, (0, 0, 240), 2)
    return vis

# elige 6 imagenes variadas de train (4 de una fila y 2 de dos filas)
def seleccionar_seis_train(csv_path):
    f1 = []
    f2 = []
    vistos = set()
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["split"] != "train":
                continue
            car_img = fila["image_path"].strip()
            if not car_img or car_img in vistos:
                continue
            vistos.add(car_img)
            nf = int(fila["rows"]) if fila["rows"].strip() else 1
            item = (car_img, fila["annotation_path"].strip(), nf)
            if nf == 2:
                f2.append(item)
            elif nf == 1:
                f1.append(item)
    paso = max(1, len(f1) // 4)
    return [f1[i * paso] for i in range(4)] + f2[:2]

def _a_celda(arr, ancho, alto):
    if arr.ndim == 2:
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    w, h = im.size
    escala = min(ancho / max(w, 1), alto / max(h, 1))
    nw = max(1, int(round(w * escala)))
    nh = max(1, int(round(h * escala)))
    return im.resize((nw, nh), Image.BILINEAR)

def main():
    elegidas = seleccionar_seis_train(CSV_PLACAS)
    titulos = ["Original", "Canny", "Scharr", "Laplaciano", "Hough", "Harris", "Shi-Tomasi", "Poligonal", "Snakes"]
    cw, ch, cab = 210, 150, 24
    hoja = Image.new("RGB", (len(titulos) * cw, len(elegidas) * ch + cab), (255, 255, 255))
    dib = ImageDraw.Draw(hoja)
    for ci, t in enumerate(titulos):
        dib.text((ci * cw + 6, 5), t, fill=(0, 0, 0))

    for ri, (car_img, car_txt, nf) in enumerate(elegidas):
        img_path = Path(car_img)
        bgr = _leer_bgr(img_path)
        h_orig, w_orig = bgr.shape[:2]
        escala = 600.0 / float(w_orig)
        bgr_t = cv2.resize(bgr, (600, max(1, int(round(h_orig * escala)))), interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR)
        suave = preprocesar(bgr_t, PARAMS)["bilateral"]

        gt = a_pixeles(leer_yolo(car_txt)[0], w_orig, h_orig)
        caja_init = tuple(v * escala for v in gt)

        paneles = [
            bgr_t,
            metodo_canny(suave),
            metodo_scharr(suave),
            metodo_laplaciano(suave),
            metodo_hough(bgr_t, suave),
            metodo_harris(bgr_t, suave),
            metodo_shi_tomasi(bgr_t, suave),
            metodo_poligonal(bgr_t, suave),
            metodo_snakes(bgr_t, suave, caja_init),
        ]

        oy = cab + ri * ch
        for ci, arr in enumerate(paneles):
            celda = _a_celda(arr, cw - 8, ch - 20)
            px = ci * cw + (cw - celda.width) // 2
            py = oy + 16 + (ch - 18 - celda.height) // 2
            hoja.paste(celda, (px, py))
            dib.rectangle([ci * cw, oy, (ci + 1) * cw - 1, oy + ch - 1], outline=(210, 210, 210), width=1)
        dib.text((4, oy + 2), f"{img_path.stem} f={nf}", fill=(20, 20, 20))
        print(f"procesada: {car_img} filas={nf}")

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    hoja.save(SALIDA)
    print(f"guardado: {SALIDA.as_posix()}")

if __name__ == "__main__":
    main()
