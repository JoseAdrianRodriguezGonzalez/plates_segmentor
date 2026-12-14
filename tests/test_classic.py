import cv2
import numpy as np
import pytest

from classic.caracteristicas import extraer_caracteristicas
from classic.evaluar import recall_topk
from classic.localizar import PARAMS, esquinas_confiables, localizar_placas, recortar_candidato
from classic.preprocesar import preprocesar
from classic.segmentar import filtrar_componentes, ordenar_caracteres, segmentar_caracteres
from common.metricas import iou

def test_preprocesar_formas():
    bgr = np.full((120, 200, 3), 120, dtype=np.uint8)
    out = preprocesar(bgr, PARAMS)
    for clave in ("gris", "clahe", "bilateral"):
        assert out[clave].shape == (120, 200)
        assert out[clave].dtype == np.uint8

def test_localizar_placa_sintetica():
    img = np.full((400, 600, 3), 60, dtype=np.uint8)
    x1, y1, x2, y2 = 220, 230, 380, 275
    cv2.rectangle(img, (x1, y1), (x2, y2), (235, 235, 235), -1)
    for x in range(232, 370, 18):
        cv2.rectangle(img, (x, 240), (x + 8, 265), (20, 20, 20), -1)
    cands = localizar_placas(img)
    assert len(cands) >= 1
    mejor_iou = max(iou(c["caja"], (x1, y1, x2, y2)) for c in cands[:5])
    assert mejor_iou > 0.5

def test_recortar_candidato_perspectiva_y_fallback():
    img = np.full((200, 300, 3), 100, dtype=np.uint8)
    pts = np.array([[[50, 60]], [[210, 55]], [[215, 110]], [[45, 115]]], dtype=np.int32)
    cand_ok = {"caja": (45.0, 55.0, 215.0, 115.0), "contorno": pts}
    assert esquinas_confiables(pts, cand_ok["caja"]) is not None
    rec, uso_p = recortar_candidato(img, cand_ok)
    assert uso_p is True
    assert rec.shape[0] >= 40 and rec.shape[1] >= 120

    tri = np.array([[[50, 60]], [[210, 60]], [[130, 110]]], dtype=np.int32)
    cand_no = {"caja": (50.0, 60.0, 210.0, 110.0), "contorno": tri}
    assert esquinas_confiables(tri, cand_no["caja"]) is None
    rec2, uso_p2 = recortar_candidato(img, cand_no)
    assert uso_p2 is False
    assert rec2.shape == (50, 160, 3)

def test_recall_topk():
    reales = [[(0, 0, 10, 10)], [(0, 0, 10, 10)]]
    preds = [
        [(50, 50, 60, 60, 0.9), (0, 0, 10, 10, 0.5)],
        [(50, 50, 60, 60, 0.8)],
    ]
    assert recall_topk(preds, reales) == pytest.approx(0.5)

def test_ordenar_caracteres_una_y_dos_filas():
    una_fila = [(80, 10, 95, 40), (20, 11, 35, 41), (50, 9, 65, 39)]
    assert ordenar_caracteres(una_fila) == [(20, 11, 35, 41), (50, 9, 65, 39), (80, 10, 95, 40)]

    dos_filas = [
        (60, 52, 75, 82),
        (45, 10, 60, 40),
        (20, 50, 35, 80),
        (15, 12, 30, 42),
    ]
    assert ordenar_caracteres(dos_filas) == [
        (15, 12, 30, 42),
        (45, 10, 60, 40),
        (20, 50, 35, 80),
        (60, 52, 75, 82),
    ]

def test_filtrar_componentes():
    ancho, alto = 200, 50
    comps = [
        {"caja": (25, 10, 40, 40), "area": 220},
        {"caja": (50, 10, 65, 40), "area": 210},
        {"caja": (75, 10, 90, 40), "area": 230},
        {"caja": (100, 10, 115, 40), "area": 215},
        {"caja": (28, 15, 37, 35), "area": 90},
        {"caja": (2, 10, 14, 40), "area": 180},
        {"caja": (130, 20, 134, 24), "area": 10},
        {"caja": (140, 22, 180, 26), "area": 100},
        {"caja": (150, 18, 160, 34), "area": 90},
    ]
    filtradas = filtrar_componentes(comps, ancho, alto)
    assert len(filtradas) == 4
    assert ordenar_caracteres(filtradas)[0] == (25.0, 10.0, 40.0, 40.0)

def test_segmentar_placa_sintetica_ambas_polaridades():
    for fondo, trazo in ((235, 25), (25, 235)):
        placa = np.full((60, 240, 3), fondo, dtype=np.uint8)
        for i in range(6):
            x1 = 35 + i * 32
            cv2.rectangle(placa, (x1, 14), (x1 + 16, 46), (trazo, trazo, trazo), -1)
        cajas = segmentar_caracteres(placa)
        assert len(cajas) == 6
        xs = [c[0] for c in cajas]
        assert xs == sorted(xs)

def test_extraer_caracteristicas_modos():
    rec = np.full((30, 18, 3), 230, dtype=np.uint8)
    cv2.rectangle(rec, (4, 4), (14, 26), (20, 20, 20), 2)
    h = extraer_caracteristicas(rec, modo="hog")
    l = extraer_caracteristicas(rec, modo="lbp")
    g = extraer_caracteristicas(rec, modo="geometricas")
    t = extraer_caracteristicas(rec, modo="todas")
    assert h.dtype == np.float32 and l.dtype == np.float32 and g.dtype == np.float32
    assert len(t) == len(h) + len(l) + len(g)
    assert np.all(np.isfinite(t))
