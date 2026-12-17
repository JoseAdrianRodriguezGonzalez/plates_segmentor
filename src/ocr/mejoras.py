import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ocr.datos import imagen_a_tensor
from ocr.modelo import decodificar

# genera 5 vistas con pequenos desplazamientos y escalas (sin superar 1 paso CTC)
def variantes_tta(imagen):
    im = imagen.convert("RGB")
    arr = np.asarray(im)
    h, w = arr.shape[:2]
    vistas = [im]
    if h < 6 or w < 12:
        while len(vistas) < 5:
            vistas.append(im.copy())
        return vistas

    # (dx_izq, dy_sup, dx_der, dy_inf) en fraccion del tamano: positivo recorta, negativo rellena borde
    ajustes = (
        (0.025, 0.04, 0.025, 0.04),
        (-0.025, -0.04, -0.025, -0.04),
        (-0.020, -0.03, 0.020, 0.03),
        (0.020, 0.03, -0.020, -0.03),
    )
    for lx, ty, rx, by in ajustes:
        px_l = int(round(lx * w))
        px_r = int(round(rx * w))
        py_t = int(round(ty * h))
        py_b = int(round(by * h))
        pad_l = max(0, -px_l)
        pad_r = max(0, -px_r)
        pad_t = max(0, -py_t)
        pad_b = max(0, -py_b)
        tmp = arr
        if pad_l or pad_r or pad_t or pad_b:
            tmp = np.pad(tmp, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
        nh, nw = tmp.shape[:2]
        x1 = max(0, px_l)
        y1 = max(0, py_t)
        x2 = max(x1 + 4, nw - max(0, px_r))
        y2 = max(y1 + 4, nh - max(0, py_b))
        vistas.append(Image.fromarray(tmp[y1:y2, x1:x2], mode="RGB"))
    return vistas

# calcula confianza media de los caracteres decodificados a partir de log-probabilidades (T, C)
def confianza_media_ctc(log_probs):
    max_lp, indices = log_probs.max(dim=-1)
    probs = max_lp.exp().tolist()
    idxs = indices.tolist()
    picos = []
    anterior = -1
    pico_actual = 0.0
    for idx, pr in zip(idxs, probs):
        if idx != 0:
            if idx == anterior:
                if pr > pico_actual:
                    pico_actual = pr
            else:
                if anterior > 0:
                    picos.append(pico_actual)
                pico_actual = pr
        else:
            if anterior > 0:
                picos.append(pico_actual)
            pico_actual = 0.0
        anterior = idx
    if anterior > 0:
        picos.append(pico_actual)
    if not picos:
        return 0.0
    return float(sum(picos) / len(picos))

# promedia log-probabilidades sobre los modelos del ensamble para una lista de vistas de forma (V, T, C)
def log_probs_ensamble(modelos, vistas, device, umbral_dos_filas=None):
    lista_modelos = modelos if isinstance(modelos, (list, tuple)) else [modelos]
    canales = getattr(lista_modelos[0], "canales", 1)
    lote = torch.stack(
        [imagen_a_tensor(v, canales=canales, umbral_dos_filas=umbral_dos_filas) for v in vistas],
        dim=0,
    ).to(device)

    suma_lp = None
    with torch.no_grad():
        for modelo in lista_modelos:
            estaba_train = modelo.training
            modelo.eval()
            logits = modelo(lote)
            lp = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
            suma_lp = lp if suma_lp is None else (suma_lp + lp)
            if estaba_train:
                modelo.train()
    return suma_lp / float(len(lista_modelos))

# promedia log-probabilidades sobre modelos del ensamble para una sola imagen de forma (T, C)
def log_probs_combinadas(modelos, imagen, device, umbral_dos_filas=None):
    return log_probs_ensamble(modelos, [imagen], device, umbral_dos_filas=umbral_dos_filas)[0]

# decodifica 1 o 5 vistas TTA y promedia confianza por texto candidato (evita desalineacion temporal CTC)
def _leer_con_umbral(lista_modelos, imagen, device, usar_tta, umbral_dos_filas):
    vistas = variantes_tta(imagen) if usar_tta else [imagen]
    lps = log_probs_ensamble(lista_modelos, vistas, device, umbral_dos_filas=umbral_dos_filas)
    if len(vistas) == 1:
        texto = decodificar(lps[0])
        return texto, confianza_media_ctc(lps[0])

    puntajes = {}
    orden = []
    for v_idx in range(len(vistas)):
        txt = decodificar(lps[v_idx])
        conf = confianza_media_ctc(lps[v_idx])
        if txt not in puntajes:
            puntajes[txt] = 0.0
            orden.append(txt)
        puntajes[txt] += conf

    mejor_txt = max(orden, key=lambda t: (puntajes[t], 1 if t else 0))
    return mejor_txt, float(puntajes[mejor_txt] / float(len(vistas)))

# decodifica una placa con opciones de ensamble, TTA y doble lectura (con y sin union de filas)
def leer_placa_mejorada(modelos, imagen, device, usar_tta=False, doble_lectura=False, devolver_conf=False):
    lista_modelos = modelos if isinstance(modelos, (list, tuple)) else [modelos]
    umbral_base = getattr(lista_modelos[0], "umbral_dos_filas", None)

    if not doble_lectura:
        texto, conf = _leer_con_umbral(lista_modelos, imagen, device, usar_tta, umbral_base)
        if not devolver_conf:
            return texto
        return texto, conf

    # lee sin unir filas y forzando union de dos filas, elige mayor confianza media
    txt_1f, conf_1f = _leer_con_umbral(lista_modelos, imagen, device, usar_tta, None)
    txt_2f, conf_2f = _leer_con_umbral(lista_modelos, imagen, device, usar_tta, 1e9)

    if conf_2f > conf_1f and txt_2f:
        elegido, conf = txt_2f, conf_2f
    else:
        elegido, conf = txt_1f, conf_1f
    if not devolver_conf:
        return elegido
    return elegido, conf
