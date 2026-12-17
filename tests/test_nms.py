import torch
from torchvision.ops import nms as tv_nms

from yolo.nms import filtrar_detecciones_nms, nms_propio

def test_nms_propio_coincide_con_torchvision():
    gen = torch.Generator().manual_seed(42)
    for umbral in (0.3, 0.5, 0.6, 0.7):
        for n in (1, 10, 40, 80):
            xy1 = torch.rand((n, 2), generator=gen) * 200.0
            wh = torch.rand((n, 2), generator=gen) * 80.0 + 5.0
            cajas = torch.cat([xy1, xy1 + wh], dim=1)
            puntajes = torch.rand((n,), generator=gen)

            esperado = tv_nms(cajas, puntajes, umbral).tolist()
            obtenido = nms_propio(cajas.tolist(), puntajes.tolist(), umbral)
            assert obtenido == esperado

def test_nms_propio_vacio_y_filtrar_detecciones():
    assert nms_propio([], [], 0.5) == []
    assert filtrar_detecciones_nms([], 0.5) == []
    dets = [
        (10.0, 10.0, 50.0, 50.0, 0.9),
        (12.0, 12.0, 50.0, 50.0, 0.8),
        (200.0, 200.0, 240.0, 240.0, 0.7),
    ]
    res = filtrar_detecciones_nms(dets, 0.5)
    assert len(res) == 2
    assert res[0][4] == 0.9
    assert res[1][4] == 0.7
