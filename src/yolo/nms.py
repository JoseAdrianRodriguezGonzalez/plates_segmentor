from common.metricas import iou

# NMS propio con IoU: devuelve indices conservados en orden descendente de puntaje
def nms_propio(cajas, puntajes, umbral_iou):
    if len(cajas) != len(puntajes):
        raise ValueError("cajas y puntajes deben tener la misma longitud")
    if not cajas:
        return []
    orden = sorted(range(len(cajas)), key=lambda i: float(puntajes[i]), reverse=True)
    conservados = []
    while orden:
        actual = orden.pop(0)
        conservados.append(actual)
        caja_actual = cajas[actual]
        restantes = []
        for idx in orden:
            if iou(caja_actual, cajas[idx]) <= umbral_iou:
                restantes.append(idx)
        orden = restantes
    return conservados

# aplica NMS propio sobre lista de detecciones (x1, y1, x2, y2, conf)
def filtrar_detecciones_nms(detecciones, umbral_iou):
    if not detecciones:
        return []
    cajas = [d[:4] for d in detecciones]
    puntajes = [d[4] for d in detecciones]
    indices = nms_propio(cajas, puntajes, umbral_iou)
    return [detecciones[i] for i in indices]
