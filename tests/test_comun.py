import pytest
from common.datos import a_pixeles, separar_filas, texto_placa
from common.metricas import ap50, iou, lprr, precision_recall_f1

def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1.0 / 3.0)
    assert iou((0, 0, 10, 10), (0, 0, 10, 20)) == pytest.approx(0.5)
    assert iou((5, 5, 5, 5), (0, 0, 10, 10)) == pytest.approx(0.0)

def test_a_pixeles():
    assert a_pixeles((0.5, 0.5, 0.2, 0.4), 100, 50) == pytest.approx((40.0, 15.0, 60.0, 35.0))
    assert a_pixeles((0, 0.5, 0.5, 0.2, 0.4), 100, 50) == pytest.approx((40.0, 15.0, 60.0, 35.0))

def test_precision_recall_f1():
    reales = [[(0, 0, 10, 10)], [(0, 0, 10, 10)]]
    preds = [[(0, 0, 10, 10), (1, 1, 10, 10)], [(0, 0, 10, 20)]]
    p, r, f1 = precision_recall_f1(preds, reales)
    assert p == pytest.approx(1.0 / 3.0)
    assert r == pytest.approx(0.5)
    assert f1 == pytest.approx(0.4)
    assert precision_recall_f1([[(0, 0, 10, 10)]], [[(0, 0, 10, 10)]]) == pytest.approx((1.0, 1.0, 1.0))
    assert precision_recall_f1([[]], [[(0, 0, 10, 10)]]) == pytest.approx((0.0, 0.0, 0.0))

def test_precision_recall_f1_confianza():
    reales = [[(0, 0, 10, 10), (4, 0, 14, 10)]]
    preds = [[(1, 0, 11, 10, 0.2), (0, 0, 10, 10, 0.9)]]
    assert precision_recall_f1(preds, reales) == pytest.approx((1.0, 1.0, 1.0))

def test_ap50():
    reales = [[(0, 0, 10, 10)], [(0, 0, 10, 10)]]
    preds = [
        [(0, 0, 10, 10, 0.9), (0, 0, 10, 10, 0.8)],
        [(0, 0, 10, 10, 0.7)],
    ]
    assert ap50(preds, reales) == pytest.approx(5.0 / 6.0)
    assert ap50([[(0, 0, 10, 10, 0.9)]], [[(0, 0, 10, 10)]]) == pytest.approx(1.0)
    assert ap50([[]], [[(0, 0, 10, 10)]]) == pytest.approx(0.0)

def test_lprr():
    assert lprr(["ABC123", "AB123", "XY99", "Z0"], ["ABC123", "AB124", "XY99", "ZO"]) == pytest.approx(0.5)
    assert lprr([], []) == pytest.approx(0.0)

def test_texto_placa_una_fila():
    cajas = [
        (33, 0.8, 0.48, 0.1, 0.6),
        (0, 0.2, 0.50, 0.1, 0.6),
        (1, 0.5, 0.55, 0.1, 0.6),
    ]
    assert len(separar_filas(cajas)) == 1
    assert texto_placa(cajas) == "AB7"

def test_texto_placa_dos_filas():
    cajas = [
        (35, 0.70, 0.76, 0.1, 0.30),
        (2, 0.60, 0.26, 0.1, 0.30),
        (27, 0.20, 0.74, 0.1, 0.30),
        (0, 0.30, 0.24, 0.1, 0.30),
        (26, 0.45, 0.75, 0.1, 0.30),
    ]
    filas = separar_filas(cajas)
    assert len(filas) == 2
    assert texto_placa(cajas) == "AC109"
