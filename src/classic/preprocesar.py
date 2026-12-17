import cv2

# conversion BGR a escala de grises
def a_gris(imagen_bgr):
    if imagen_bgr.ndim == 2:
        return imagen_bgr.copy()
    return cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY)

# ecualizacion adaptativa de contraste local
def aplicar_clahe(gris, clip_limit=2.0, grid=8):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    return clahe.apply(gris)

# filtro bilateral para reducir ruido conservando bordes
def aplicar_bilateral(gris, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(gris, d, sigma_color, sigma_space)

# ejecuta preprocesamiento completo: gris, CLAHE y bilateral
def preprocesar(imagen_bgr, params):
    gris = a_gris(imagen_bgr)
    clahe = aplicar_clahe(gris, params["clahe_clip"], params["clahe_grid"])
    bilateral = aplicar_bilateral(
        clahe,
        params["bilat_d"],
        params["bilat_sigma_color"],
        params["bilat_sigma_space"],
    )
    return {"gris": gris, "clahe": clahe, "bilateral": bilateral}
