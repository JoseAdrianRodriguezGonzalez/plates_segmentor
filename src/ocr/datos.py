import csv
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from common.datos import ALFABETO, a_pixeles, asociar_caja_real, leer_yolo

ALTO = 32
ANCHO = 160
RELLENO = 128
MARGEN_PRECARGA = 0.12
CHAR_A_IDX = {ch: i + 1 for i, ch in enumerate(ALFABETO)}

# convierte texto de placa a indices CTC (1..36)
def codificar_texto(texto):
    return [CHAR_A_IDX[ch] for ch in texto]

# perturba cada borde de la caja entre min_pct y max_pct del tamano (positivo hacia afuera)
def perturbar_caja(caja, ancho_img, alto_img, rng, min_pct=-0.05, max_pct=0.10):
    x1, y1, x2, y2 = caja
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    nx1 = x1 - rng.uniform(min_pct, max_pct) * w
    ny1 = y1 - rng.uniform(min_pct, max_pct) * h
    nx2 = x2 + rng.uniform(min_pct, max_pct) * w
    ny2 = y2 + rng.uniform(min_pct, max_pct) * h
    nx1 = max(0.0, min(float(ancho_img - 1), nx1))
    ny1 = max(0.0, min(float(alto_img - 1), ny1))
    nx2 = max(nx1 + 1.0, min(float(ancho_img), nx2))
    ny2 = max(ny1 + 1.0, min(float(alto_img), ny2))
    return nx1, ny1, nx2, ny2

# si ancho/alto < umbral, parte a la mitad en horizontal y pega superior a la izquierda de inferior
def unir_dos_filas(imagen, umbral_dos_filas=None):
    if umbral_dos_filas is None or umbral_dos_filas <= 0:
        return imagen
    w, h = imagen.size
    if h < 2 or (w / h) >= umbral_dos_filas:
        return imagen
    mitad = h // 2
    sup = imagen.crop((0, 0, w, mitad))
    inf = imagen.crop((0, mitad, w, h))
    nh = max(sup.height, inf.height)
    color = RELLENO if imagen.mode == "L" else (RELLENO, RELLENO, RELLENO)
    lienzo = Image.new(imagen.mode, (w * 2, nh), color)
    lienzo.paste(sup, (0, 0))
    lienzo.paste(inf, (w, 0))
    return lienzo

# gris o RGB, alto 32, ancho 160, conserva proporcion y rellena
def redimensionar_placa(imagen, alto=ALTO, ancho=ANCHO, canales=1, umbral_dos_filas=None):
    modo = "L" if canales == 1 else "RGB"
    im = imagen.convert(modo)
    im = unir_dos_filas(im, umbral_dos_filas=umbral_dos_filas)
    w, h = im.size
    escala = min(ancho / max(w, 1), alto / max(h, 1))
    nw = max(1, min(ancho, int(round(w * escala))))
    nh = max(1, min(alto, int(round(h * escala))))
    redim = im.resize((nw, nh), Image.BILINEAR)
    color = RELLENO if canales == 1 else (RELLENO, RELLENO, RELLENO)
    lienzo = Image.new(modo, (ancho, alto), color)
    oy = (alto - nh) // 2
    lienzo.paste(redim, (0, oy))
    return lienzo

# convierte imagen PIL de recorte a tensor float32 (C, H, W) en [-1, 1]
def imagen_a_tensor(imagen, alto=ALTO, ancho=ANCHO, canales=1, umbral_dos_filas=None):
    im = redimensionar_placa(imagen, alto=alto, ancho=ancho, canales=canales, umbral_dos_filas=umbral_dos_filas)
    arr = np.asarray(im, dtype=np.float32)
    arr = (arr / 255.0 - 0.5) / 0.5
    if canales == 1:
        return torch.from_numpy(arr).unsqueeze(0)
    return torch.from_numpy(arr.transpose(2, 0, 1))

# calcula coeficientes de transformacion perspectiva de PIL
def _coef_perspectiva(origen, destino):
    matriz = []
    for (x, y), (u, v) in zip(origen, destino):
        matriz.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matriz.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.asarray(matriz, dtype=np.float64)
    b = np.asarray([c for p in destino for c in p], dtype=np.float64)
    return np.linalg.solve(a, b).tolist()

# varia los bordes del recorte para imitar pequenas imprecisiones del detector
def _variar_bordes(im, rng):
    arr = np.asarray(im)
    h, w = arr.shape[:2]
    if h < 8 or w < 16:
        return im
    dx1 = int(round(rng.uniform(-0.08, 0.04) * w))
    dx2 = int(round(rng.uniform(-0.08, 0.04) * w))
    dy1 = int(round(rng.uniform(-0.10, 0.05) * h))
    dy2 = int(round(rng.uniform(-0.10, 0.05) * h))
    pad_l = max(0, -dx1)
    pad_r = max(0, -dx2)
    pad_t = max(0, -dy1)
    pad_b = max(0, -dy2)
    if pad_l or pad_r or pad_t or pad_b:
        pads = ((pad_t, pad_b), (pad_l, pad_r)) if arr.ndim == 2 else ((pad_t, pad_b), (pad_l, pad_r), (0, 0))
        arr = np.pad(arr, pads, mode="edge")
    nh, nw = arr.shape[:2]
    x1 = max(0, dx1)
    y1 = max(0, dy1)
    x2 = max(x1 + 4, nw - max(0, dx2))
    y2 = max(y1 + 4, nh - max(0, dy2))
    return Image.fromarray(arr[y1:y2, x1:x2], mode=im.mode)

# augmentations moderadas solo para train, sin volteos
def aumentar_placa(imagen, rng, canales=1, variar_bordes=True):
    modo = "L" if canales == 1 else "RGB"
    relleno = RELLENO if canales == 1 else (RELLENO, RELLENO, RELLENO)
    im = imagen.convert(modo)
    if variar_bordes and rng.random() < 0.7:
        im = _variar_bordes(im, rng)
    if rng.random() < 0.5:
        angulo = rng.uniform(-6.0, 6.0)
        im = im.rotate(angulo, resample=Image.BILINEAR, expand=False, fillcolor=relleno)
    if rng.random() < 0.4:
        w, h = im.size
        if w >= 12 and h >= 8:
            dx = 0.06 * w
            dy = 0.08 * h
            dest = [(0, 0), (w, 0), (w, h), (0, h)]
            orig = [
                (rng.uniform(-dx, dx), rng.uniform(-dy, dy)),
                (w + rng.uniform(-dx, dx), rng.uniform(-dy, dy)),
                (w + rng.uniform(-dx, dx), h + rng.uniform(-dy, dy)),
                (rng.uniform(-dx, dx), h + rng.uniform(-dy, dy)),
            ]
            try:
                coefs = _coef_perspectiva(dest, orig)
                im = im.transform((w, h), Image.PERSPECTIVE, coefs, resample=Image.BILINEAR, fillcolor=relleno)
            except np.linalg.LinAlgError:
                pass
    if rng.random() < 0.6:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.6:
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))
    if rng.random() < 0.3:
        arr = np.asarray(im, dtype=np.float32)
        sigma = rng.uniform(2.0, 8.0)
        ruido = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, sigma, size=arr.shape)
        arr = np.clip(arr + ruido, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, mode=modo)
    return im

# dataset de recortes de placa y texto desde data/plates/plates.csv
class DatasetPlacas(Dataset):
    def __init__(
        self,
        csv_path="data/plates/plates.csv",
        split="train",
        aumentar=False,
        limite=None,
        seed=42,
        canales=1,
        umbral_dos_filas=None,
        usar_auto=False,
        prob_auto=0.7,
        excluir_repetidas=False,
    ):
        self.aumentar = aumentar
        self.canales = canales
        self.umbral_dos_filas = umbral_dos_filas
        self.usar_auto = usar_auto
        self.prob_auto = prob_auto
        self.rng = random.Random(seed)
        self.modo = "L" if canales == 1 else "RGB"
        self.muestras = []
        self.cache_lp = []
        self.cache_auto = []

        filas_csv = []
        with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
            for fila in csv.DictReader(f):
                if fila["split"] != split:
                    continue
                rep = fila.get("repeated", "False").strip().lower() in ("true", "1")
                if excluir_repetidas and rep:
                    continue
                lp_img = fila["lp_image_path"].strip()
                texto = fila["text"].strip()
                if not lp_img or not texto:
                    continue
                n_filas = int(fila["rows"]) if fila["rows"].strip() else 1
                car_img = fila["image_path"].strip()
                car_txt = fila["annotation_path"].strip()
                filas_csv.append((lp_img, texto, n_filas, rep, car_img, car_txt))
        if limite is not None:
            filas_csv = filas_csv[:limite]

        for lp_img, texto, n_filas, rep, car_img, car_txt in filas_csv:
            self.muestras.append((lp_img, texto, n_filas, rep))
            with Image.open(lp_img) as im:
                self.cache_lp.append(im.convert(self.modo))

            if self.usar_auto and car_img and car_txt:
                with Image.open(car_img) as im_car:
                    car_rgb = im_car.convert("RGB")
                cw, ch = car_rgb.size
                cajas_gt = [a_pixeles(c, cw, ch) for c in leer_yolo(car_txt)]
                idx_gt = asociar_caja_real(car_rgb, cajas_gt, lp_img)
                x1, y1, x2, y2 = cajas_gt[idx_gt]
                pw = x2 - x1
                ph = y2 - y1
                mx1 = max(0, int(np.floor(x1 - MARGEN_PRECARGA * pw)))
                my1 = max(0, int(np.floor(y1 - MARGEN_PRECARGA * ph)))
                mx2 = min(cw, int(np.ceil(x2 + MARGEN_PRECARGA * pw)))
                my2 = min(ch, int(np.ceil(y2 + MARGEN_PRECARGA * ph)))
                parche = car_rgb.crop((mx1, my1, mx2, my2)).convert(self.modo)
                caja_rel = (x1 - mx1, y1 - my1, x2 - mx1, y2 - my1)
                self.cache_auto.append((parche, caja_rel))
            else:
                self.cache_auto.append(None)

    def __len__(self):
        return len(self.muestras)

    def __getitem__(self, idx):
        lp_img, texto, n_filas, _ = self.muestras[idx]
        desde_auto = False
        if self.aumentar and self.usar_auto and self.cache_auto[idx] is not None and self.rng.random() < self.prob_auto:
            parche, caja_rel = self.cache_auto[idx]
            pw, ph = parche.size
            x1, y1, x2, y2 = perturbar_caja(caja_rel, pw, ph, self.rng)
            rx1 = max(0, int(round(x1)))
            ry1 = max(0, int(round(y1)))
            rx2 = min(pw, max(rx1 + 1, int(round(x2))))
            ry2 = min(ph, max(ry1 + 1, int(round(y2))))
            img = parche.crop((rx1, ry1, rx2, ry2))
            desde_auto = True
        else:
            img = self.cache_lp[idx]

        if self.aumentar:
            img = aumentar_placa(img, self.rng, canales=self.canales, variar_bordes=not desde_auto)
        tensor = imagen_a_tensor(img, canales=self.canales, umbral_dos_filas=self.umbral_dos_filas)
        objetivo = torch.tensor(codificar_texto(texto), dtype=torch.long)
        return tensor, objetivo, texto, n_filas, lp_img

# agrupa un lote de muestras para CTCLoss
def colacionar(lote):
    imgs = torch.stack([x[0] for x in lote], dim=0)
    objetivos = torch.cat([x[1] for x in lote], dim=0)
    longitudes = torch.tensor([len(x[1]) for x in lote], dtype=torch.long)
    textos = [x[2] for x in lote]
    filas = [x[3] for x in lote]
    rutas = [x[4] for x in lote]
    return imgs, objetivos, longitudes, textos, filas, rutas
