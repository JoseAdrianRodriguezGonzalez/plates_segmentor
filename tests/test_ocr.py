import random
import numpy as np
import pytest
import torch
from PIL import Image

from ocr.datos import (
    ALTO,
    ANCHO,
    RELLENO,
    imagen_a_tensor,
    perturbar_caja,
    redimensionar_placa,
    unir_dos_filas,
)
from ocr.modelo import CRNN, NUM_CLASES, cargar_modelo_ocr, decodificar, leer_placa

def _logits_de_indices(secuencias):
    t = len(secuencias[0])
    b = len(secuencias)
    logits = torch.full((t, b, NUM_CLASES), -10.0)
    for bi, seq in enumerate(secuencias):
        for ti, idx in enumerate(seq):
            logits[ti, bi, idx] = 10.0
    return logits

def test_decodificar_colapsa_y_conserva_con_blank():
    sec1 = [1, 1, 0, 1, 2, 2, 0, 36, 0, 36]
    sec2 = [0] * 10
    sec3 = [1, 26, 27, 36, 0, 0, 0, 0, 0, 0]
    logits = _logits_de_indices([sec1, sec2, sec3])
    assert decodificar(logits) == ["AAB99", "", "AZ09"]
    assert decodificar(logits[:, 0, :]) == "AAB99"

def test_redimensionar_placa_ancha():
    img = Image.new("RGB", (320, 32), (255, 255, 255))
    res = redimensionar_placa(img)
    assert res.mode == "L"
    assert res.size == (ANCHO, ALTO)
    arr = np.asarray(res)
    assert int(arr[0, 0]) == RELLENO
    assert int(arr[31, 159]) == RELLENO
    assert int(arr[16, 80]) == 255

def test_redimensionar_placa_cuadrada():
    img = Image.new("RGB", (40, 40), (0, 0, 0))
    res = redimensionar_placa(img)
    assert res.mode == "L"
    assert res.size == (ANCHO, ALTO)
    arr = np.asarray(res)
    assert int(arr[16, 10]) == 0
    assert int(arr[16, 100]) == RELLENO

def test_imagen_a_tensor():
    img = Image.new("L", (160, 32), 255)
    t = imagen_a_tensor(img)
    assert t.shape == (1, ALTO, ANCHO)
    assert t.dtype == torch.float32
    assert float(t.min()) == pytest.approx(1.0)
    assert float(t.max()) == pytest.approx(1.0)
    t3 = imagen_a_tensor(Image.new("RGB", (160, 32), (0, 255, 128)), canales=3)
    assert t3.shape == (3, ALTO, ANCHO)
    assert float(t3[0].mean()) == pytest.approx(-1.0)
    assert float(t3[1].mean()) == pytest.approx(1.0)

def test_unir_dos_filas():
    arr = np.zeros((40, 40), dtype=np.uint8)
    arr[:20, :] = 255
    img = Image.fromarray(arr, mode="L")
    unida = unir_dos_filas(img, umbral_dos_filas=1.4)
    assert unida.size == (80, 20)
    uarr = np.asarray(unida)
    assert int(uarr[10, 10]) == 255
    assert int(uarr[10, 60]) == 0
    ancha = Image.new("L", (100, 30), 200)
    assert unir_dos_filas(ancha, umbral_dos_filas=1.4).size == (100, 30)

def test_perturbar_caja():
    caja = (100.0, 50.0, 200.0, 90.0)
    rng = random.Random(42)
    for _ in range(100):
        x1, y1, x2, y2 = perturbar_caja(caja, 300, 200, rng, min_pct=-0.05, max_pct=0.10)
        assert 90.0 - 1e-6 <= x1 <= 105.0 + 1e-6
        assert 195.0 - 1e-6 <= x2 <= 210.0 + 1e-6
        assert 46.0 - 1e-6 <= y1 <= 52.0 + 1e-6
        assert 88.0 - 1e-6 <= y2 <= 94.0 + 1e-6
    borde = (0.0, 0.0, 50.0, 20.0)
    x1, y1, x2, y2 = perturbar_caja(borde, 50, 20, random.Random(7))
    assert 0.0 <= x1 < x2 <= 50.0
    assert 0.0 <= y1 < y2 <= 20.0

def test_checkpoint_config_y_leer_placa(tmp_path):
    ckpt = tmp_path / "modelo_rgb.pt"
    modelo = CRNN(canales=3, umbral_dos_filas=1.4)
    torch.save({
        "state_dict": modelo.state_dict(),
        "config": {"canales": 3, "umbral_dos_filas": 1.4},
    }, ckpt)
    cargado = cargar_modelo_ocr(ckpt, torch.device("cpu"))
    assert cargado.canales == 3
    assert cargado.umbral_dos_filas == 1.4
    texto = leer_placa(cargado, Image.new("RGB", (40, 40), (100, 150, 200)), torch.device("cpu"))
    assert isinstance(texto, str)
