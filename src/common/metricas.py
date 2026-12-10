# cajas en x1, y1, x2, y2
def iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union

# empareja una caja con la mejor real libre si IoU > 0.5
def _mejor_real(caja, reales_img, usadas):
    mejor_iou = 0.0
    mejor_idx = -1
    for idx, real in enumerate(reales_img):
        if idx in usadas:
            continue
        val = iou(caja, real)
        if val > mejor_iou:
            mejor_iou = val
            mejor_idx = idx
    if mejor_iou > 0.5:
        return mejor_idx
    return -1

# acierto si IoU > 0.5, cada caja real se empareja una sola vez
# preds y reales: listas por imagen de cajas (x1, y1, x2, y2) o (x1, y1, x2, y2, conf)
def precision_recall_f1(preds, reales):
    if len(preds) != len(reales):
        raise ValueError("preds y reales deben tener el mismo numero de imagenes")
    tp = 0
    fp = 0
    total_reales = 0
    for preds_img, reales_img in zip(preds, reales):
        total_reales += len(reales_img)
        if preds_img and len(preds_img[0]) >= 5:
            ordenadas = sorted(preds_img, key=lambda p: p[4], reverse=True)
        else:
            ordenadas = preds_img
        usadas = set()
        for pred in ordenadas:
            caja = pred[:4]
            idx = _mejor_real(caja, reales_img, usadas)
            if idx >= 0:
                usadas.add(idx)
                tp += 1
            else:
                fp += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / total_reales if total_reales > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

# AP con IoU > 0.5, preds por imagen como (x1, y1, x2, y2, conf)
def ap50(preds, reales):
    if len(preds) != len(reales):
        raise ValueError("preds y reales deben tener el mismo numero de imagenes")
    total_reales = sum(len(r) for r in reales)
    if total_reales == 0:
        return 0.0
    todas = []
    for img_idx, preds_img in enumerate(preds):
        for pred in preds_img:
            todas.append((pred[4], img_idx, pred[:4]))
    if not todas:
        return 0.0
    todas.sort(key=lambda x: x[0], reverse=True)
    usadas = [set() for _ in reales]
    tp = 0
    fp = 0
    precisions = []
    recalls = []
    for _, img_idx, caja in todas:
        idx = _mejor_real(caja, reales[img_idx], usadas[img_idx])
        if idx >= 0:
            usadas[img_idx].add(idx)
            tp += 1
        else:
            fp += 1
        precisions.append(tp / (tp + fp))
        recalls.append(tp / total_reales)
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        if mpre[i] < mpre[i + 1]:
            mpre[i] = mpre[i + 1]
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap

# fraccion de placas con texto identico
def lprr(preds, reales):
    if len(preds) != len(reales):
        raise ValueError("preds y reales deben tener la misma longitud")
    if not reales:
        return 0.0
    aciertos = sum(1 for p, r in zip(preds, reales) if p == r)
    return aciertos / len(reales)
