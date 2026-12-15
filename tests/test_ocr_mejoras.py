import torch
import torch.nn as nn
from PIL import Image

from ocr.mejoras import confianza_media_ctc, leer_placa_mejorada, log_probs_combinadas, variantes_tta
from ocr.modelo import NUM_CLASES

class _ModeloFijo(nn.Module):
    def __init__(self, logits_fijos, canales=1, umbral_dos_filas=1.4):
        super().__init__()
        self.canales = canales
        self.umbral_dos_filas = umbral_dos_filas
        self.register_buffer("logits_fijos", logits_fijos)

    def forward(self, x):
        b = x.shape[0]
        return self.logits_fijos.unsqueeze(1).expand(-1, b, -1)

def test_variantes_tta_cinco_vistas_validas():
    im = Image.new("RGB", (120, 32), (200, 200, 200))
    vistas = variantes_tta(im)
    assert len(vistas) == 5
    for v in vistas:
        assert isinstance(v, Image.Image)
        assert v.size[0] >= 4 and v.size[1] >= 4

def test_ensamble_promedia_log_probs_antes_de_decodificar():
    # dos modelos con sesgo moderado a 'A' (idx 1) y uno con sesgo leve a 'B' (idx 2)
    l_a = torch.full((4, NUM_CLASES), -5.0)
    l_a[:, 0] = 5.0
    l_a[1, 0] = -2.0
    l_a[1, 1] = 4.0

    l_b = torch.full((4, NUM_CLASES), -5.0)
    l_b[:, 0] = 5.0
    l_b[1, 0] = -2.0
    l_b[1, 2] = 3.0
    l_b[1, 1] = 1.0

    m1 = _ModeloFijo(l_a)
    m2 = _ModeloFijo(l_a)
    m3 = _ModeloFijo(l_b)
    im = Image.new("RGB", (100, 30), (180, 180, 180))
    device = torch.device("cpu")

    lp = log_probs_combinadas([m1, m2, m3], im, device)
    assert lp.shape == (4, NUM_CLASES)
    texto, conf = leer_placa_mejorada([m1, m2, m3], im, device, usar_tta=False, devolver_conf=True)
    assert texto == "A"
    assert 0.0 < conf <= 1.0

def test_tta_y_doble_lectura_ejecutan_y_eligen_mayor_confianza():
    l_ok = torch.full((4, NUM_CLASES), -5.0)
    l_ok[:, 0] = 5.0
    l_ok[1, 0] = -3.0
    l_ok[1, 3] = 6.0

    m = _ModeloFijo(l_ok)
    im = Image.new("RGB", (90, 32), (160, 160, 160))
    device = torch.device("cpu")

    t_tta = leer_placa_mejorada([m], im, device, usar_tta=True, doble_lectura=False)
    t_doble, conf = leer_placa_mejorada([m], im, device, usar_tta=True, doble_lectura=True, devolver_conf=True)
    assert t_tta == "C"
    assert t_doble == "C"
    assert conf > 0.8

def test_confianza_media_ctc_vacio_es_cero():
    lp = torch.full((4, NUM_CLASES), -5.0)
    lp[:, 0] = 0.0
    assert confianza_media_ctc(lp) == 0.0
