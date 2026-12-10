import torch
import torch.nn as nn

from common.datos import ALFABETO
from ocr.datos import imagen_a_tensor

NUM_CLASES = len(ALFABETO) + 1

# indice 0 es el blank de CTC, 1 a 36 siguen ALFABETO
class CRNN(nn.Module):
    def __init__(self, num_clases=NUM_CLASES, oculto=256, dropout=0.2, canales=1, umbral_dos_filas=None):
        super().__init__()
        self.canales = canales
        self.umbral_dos_filas = umbral_dos_filas
        # CNN que reduce el alto a 1 y deja 40 pasos de ancho para entrada 32x160
        self.cnn = nn.Sequential(
            nn.Conv2d(canales, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(512, 512, kernel_size=(2, 1), stride=1, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        # 2 capas BiLSTM de 256
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=oculto,
            num_layers=2,
            bidirectional=True,
            dropout=dropout,
        )
        # lineal a 37 clases
        self.fc = nn.Linear(oculto * 2, num_clases)

    def forward(self, x):
        feat = self.cnn(x)
        feat = feat.squeeze(2).permute(2, 0, 1)
        sec, _ = self.rnn(feat)
        return self.fc(sec)

# carga CRNN leyendo la configuracion guardada en el checkpoint si existe
def cargar_modelo_ocr(ruta, device):
    datos = torch.load(ruta, map_location=device, weights_only=True)
    if isinstance(datos, dict) and "state_dict" in datos:
        cfg = datos.get("config", {})
        canales = int(cfg.get("canales", 1))
        umbral = cfg.get("umbral_dos_filas", None)
        modelo = CRNN(canales=canales, umbral_dos_filas=umbral).to(device)
        modelo.load_state_dict(datos["state_dict"])
    else:
        modelo = CRNN().to(device)
        modelo.load_state_dict(datos)
    modelo.eval()
    return modelo

# decodificacion greedy: colapsa repetidos y quita blank
def decodificar(logits):
    if logits.ndim == 2:
        indices = logits.argmax(dim=-1).tolist()
        return _colapsar(indices)
    if logits.ndim == 3:
        indices = logits.argmax(dim=-1)
        batch = indices.shape[1]
        return [_colapsar(indices[:, b].tolist()) for b in range(batch)]
    raise ValueError("logits debe tener forma (T, C) o (T, B, C)")

def _colapsar(indices):
    salida = []
    anterior = -1
    for idx in indices:
        if idx != 0 and idx != anterior:
            salida.append(ALFABETO[idx - 1])
        anterior = idx
    return "".join(salida)

# interfaz unica: recibe imagen PIL del recorte, devuelve texto
def leer_placa(modelo, imagen, device):
    canales = getattr(modelo, "canales", 1)
    umbral = getattr(modelo, "umbral_dos_filas", None)
    x = imagen_a_tensor(imagen, canales=canales, umbral_dos_filas=umbral).unsqueeze(0).to(device)
    estaba_train = modelo.training
    modelo.eval()
    with torch.no_grad():
        logits = modelo(x)
    if estaba_train:
        modelo.train()
    return decodificar(logits)[0]
