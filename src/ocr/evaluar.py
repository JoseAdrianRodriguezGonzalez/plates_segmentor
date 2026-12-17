import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import torch
from PIL import Image, ImageDraw

from common.metricas import lprr
from ocr.datos import DatasetPlacas
from ocr.modelo import cargar_modelo_ocr, leer_placa

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="outputs/ocr/final/best.pt")
    p.add_argument("--csv", default="data/plates/plates.csv")
    p.add_argument("--salida", default="outputs/ocr")
    return p.parse_args()

# distancia de edicion (Levenshtein) y lista de sustituciones (real, pred)
def edicion_y_confusiones(real, pred):
    n, m = len(real), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            costo = 0 if real[i - 1] == pred[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + costo)

    i, j = n, m
    sust = []
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            costo = 0 if real[i - 1] == pred[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + costo:
                if costo == 1:
                    sust.append((real[i - 1], pred[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return dp[n][m], sust

# guarda una hoja de contacto con todos los errores
def guardar_hoja_errores(errores, destino, cols=4):
    if not errores:
        return
    celda_w, celda_h = 260, 110
    cabecera = 30
    n_rows = (len(errores) + cols - 1) // cols
    hoja = Image.new("RGB", (cols * celda_w, n_rows * celda_h), (255, 255, 255))
    dib = ImageDraw.Draw(hoja)
    for idx, err in enumerate(errores):
        r = idx // cols
        c = idx % cols
        ox = c * celda_w
        oy = r * celda_h
        img_path = Path(err["lp_image_path"])
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        max_w = celda_w - 12
        max_h = celda_h - cabecera - 8
        escala = min(max_w / max(w, 1), max_h / max(h, 1))
        nw = max(1, int(round(w * escala)))
        nh = max(1, int(round(h * escala)))
        px = ox + (celda_w - nw) // 2
        py = oy + cabecera + (celda_h - cabecera - nh) // 2
        hoja.paste(rgb.resize((nw, nh), Image.BILINEAR), (px, py))
        dib.text((ox + 6, oy + 3), f"{img_path.stem} f={err['rows']}", fill=(80, 80, 80))
        dib.text((ox + 6, oy + 15), f"R:{err['real']} P:{err['pred']}", fill=(200, 0, 0))
        dib.rectangle([ox, oy, ox + celda_w - 1, oy + celda_h - 1], outline=(200, 200, 200), width=1)
    destino.parent.mkdir(parents=True, exist_ok=True)
    hoja.save(destino)

# calcula metricas de un subconjunto de registros (real, pred, n_filas, dist)
def _resumir(registros):
    preds = [r[1] for r in registros]
    reales = [r[0] for r in registros]
    ed = sum(r[3] for r in registros)
    chars = sum(len(r[0]) for r in registros)
    por_filas = defaultdict(lambda: {"preds": [], "reales": [], "ed": 0, "chars": 0})
    for real, pred, nf, dist in registros:
        por_filas[nf]["preds"].append(pred)
        por_filas[nf]["reales"].append(real)
        por_filas[nf]["ed"] += dist
        por_filas[nf]["chars"] += len(real)
    return {
        "n": len(registros),
        "lprr_real": lprr(preds, reales),
        "exactitud_caracter": max(0.0, 1.0 - ed / max(chars, 1)),
        "lprr_filas1": lprr(por_filas[1]["preds"], por_filas[1]["reales"]) if 1 in por_filas else 0.0,
        "lprr_filas2": lprr(por_filas[2]["preds"], por_filas[2]["reales"]) if 2 in por_filas else 0.0,
        "por_filas": por_filas,
    }

# evalua modelo OCR en un split con y sin placas repetidas
def evaluar_ocr(weights, csv_path="data/plates/plates.csv", salida=None, verbose=True, split="val"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = cargar_modelo_ocr(weights, device)

    ds_val = DatasetPlacas(csv_path, split=split, aumentar=False)
    todos = []
    sin_rep = []
    confusiones = Counter()
    errores = []

    for lp_img, real, n_filas, rep in ds_val.muestras:
        with Image.open(lp_img) as im:
            pred = leer_placa(modelo, im, device)
        dist, sust = edicion_y_confusiones(real, pred)
        for par in sust:
            confusiones[par] += 1
        reg = (real, pred, n_filas, dist)
        todos.append(reg)
        if not rep:
            sin_rep.append(reg)
        if pred != real:
            errores.append({
                "lp_image_path": lp_img,
                "rows": n_filas,
                "repeated": rep,
                "real": real,
                "pred": pred,
                "distancia": dist,
            })

    res_all = _resumir(todos)
    res_sin = _resumir(sin_rep)

    if salida is not None:
        salida_dir = Path(salida)
        salida_dir.mkdir(parents=True, exist_ok=True)
        err_csv = salida_dir / "errores.csv"
        with err_csv.open("w", encoding="utf-8", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=["lp_image_path", "rows", "repeated", "real", "pred", "distancia"])
            escritor.writeheader()
            escritor.writerows(errores)
        guardar_hoja_errores(errores, salida_dir / "errores_hoja.png")

    if verbose:
        print(f"val_placas_todas: {res_all['n']} canales={modelo.canales} umbral_dos_filas={modelo.umbral_dos_filas}")
        print(f"con_repetidas lprr={res_all['lprr_real']:.4f} exactitud_caracter={res_all['exactitud_caracter']:.4f} f1={res_all['lprr_filas1']:.4f} f2={res_all['lprr_filas2']:.4f}")
        print(f"sin_repetidas n={res_sin['n']} lprr={res_sin['lprr_real']:.4f} exactitud_caracter={res_sin['exactitud_caracter']:.4f} f1={res_sin['lprr_filas1']:.4f} f2={res_sin['lprr_filas2']:.4f}")
        print(f"errores: {len(errores)}")
        print("confusiones O/0 e I/1")
        for r, p in (("O", "0"), ("0", "O"), ("I", "1"), ("1", "I")):
            print(f"real={r} pred={p}: {confusiones[(r, p)]}")

    return {
        "lprr_real": res_all["lprr_real"],
        "exactitud_caracter": res_all["exactitud_caracter"],
        "lprr_filas1": res_all["lprr_filas1"],
        "lprr_filas2": res_all["lprr_filas2"],
        "n_todas": res_all["n"],
        "lprr_real_sin_rep": res_sin["lprr_real"],
        "exactitud_caracter_sin_rep": res_sin["exactitud_caracter"],
        "lprr_filas1_sin_rep": res_sin["lprr_filas1"],
        "lprr_filas2_sin_rep": res_sin["lprr_filas2"],
        "n_sin_rep": res_sin["n"],
        "errores": len(errores),
    }

def main():
    args = parsear_args()
    evaluar_ocr(args.weights, csv_path=args.csv, salida=args.salida, verbose=True)

if __name__ == "__main__":
    main()
