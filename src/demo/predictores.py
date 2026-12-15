from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from classic.clasificar import cargar_clasificador, predecir_caracteres, recortar_caja
from classic.evaluar import leer_bgr
from classic.localizar import localizar_placas, recortar_candidato
from classic.reordenar import cargar_reordenador, reordenar_candidatos
from classic.segmentar import segmentar_caracteres
from ocr.mejoras import leer_placa_mejorada
from ocr.modelo import cargar_modelo_ocr, leer_placa

# convierte ruta, PIL o arreglo BGR en pareja (PIL RGB, numpy BGR)
def _cargar_rgb_y_bgr(imagen):
    if isinstance(imagen, (str, Path)):
        ruta = Path(imagen)
        if not ruta.exists():
            raise FileNotFoundError(f"no existe la imagen: {ruta.as_posix()}")
        bgr = leer_bgr(ruta)
        if bgr is None:
            raise ValueError(f"no se pudo leer la imagen: {ruta.as_posix()}")
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return rgb, bgr
    if isinstance(imagen, Image.Image):
        rgb = imagen.convert("RGB")
        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        return rgb, bgr
    if isinstance(imagen, np.ndarray):
        bgr = imagen.copy()
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return rgb, bgr
    raise TypeError("imagen debe ser ruta, PIL.Image o numpy.ndarray")

# interfaz comun para predictores de placas
class PredictorBase:
    nombre = ""

    # devuelve lista de (caja, texto, confianza) con caja=(x1, y1, x2, y2)
    def predecir(self, imagen):
        raise NotImplementedError

# pipeline YOLO11n + CRNN con umbral fijo elegido en val (con opcion v2: ensamble + TTA)
class PredictorYoloCrnn(PredictorBase):
    nombre = "yolo_crnn"

    def __init__(
        self,
        det_weights="outputs/yolo_det/train/weights/best.pt",
        ocr_weights="outputs/ocr/final/best.pt",
        conf=0.44,
        iou_nms=0.7,
        imgsz=640,
        usar_v2=False,
        ocr_v2_weights=(
            "outputs/ocr/exp/V2_s42/best.pt",
            "outputs/ocr/exp/V2_s43/best.pt",
            "outputs/ocr/exp/V2_s44/best.pt",
        ),
    ):
        self.det_path = Path(det_weights)
        self.usar_v2 = bool(usar_v2)
        if self.usar_v2:
            self.ocr_paths = [Path(p) for p in ocr_v2_weights]
            requeridos = [self.det_path] + self.ocr_paths
            etiqueta = "yolo_crnn_v2"
        else:
            self.ocr_path = Path(ocr_weights)
            self.ocr_paths = [self.ocr_path]
            requeridos = [self.det_path, self.ocr_path]
            etiqueta = "yolo_crnn"
        faltantes = [p.as_posix() for p in requeridos if not p.exists()]
        if faltantes:
            raise FileNotFoundError(f"faltan pesos para {etiqueta}: {', '.join(faltantes)}")
        self.conf = conf
        self.iou_nms = iou_nms
        self.imgsz = imgsz
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.det_modelo = YOLO(str(self.det_path))
        self.ocr_modelos = [cargar_modelo_ocr(p, self.device) for p in self.ocr_paths]
        self.ocr_modelo = self.ocr_modelos[0]

    def predecir(self, imagen):
        rgb, bgr = _cargar_rgb_y_bgr(imagen)
        res = self.det_modelo.predict(
            source=bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou_nms,
            verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        cajas = list(zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()))
        cajas.sort(key=lambda x: x[1], reverse=True)
        w, h = rgb.size
        salida = []
        for caja, score in cajas:
            x1 = max(0.0, float(caja[0]))
            y1 = max(0.0, float(caja[1]))
            x2 = min(float(w), float(caja[2]))
            y2 = min(float(h), float(caja[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            rec = rgb.crop((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))
            if self.usar_v2:
                texto = leer_placa_mejorada(self.ocr_modelos, rec, self.device, usar_tta=True, doble_lectura=False)
            else:
                texto = leer_placa(self.ocr_modelo, rec, self.device)
            salida.append(((x1, y1, x2, y2), texto, float(score)))
        return salida

# variante v2 de YOLO + CRNN: ensamble de 3 semillas V2 + TTA de 5 vistas
class PredictorYoloCrnnV2(PredictorYoloCrnn):
    nombre = "yolo_crnn_v2"

    def __init__(
        self,
        det_weights="outputs/yolo_det/train/weights/best.pt",
        ocr_v2_weights=(
            "outputs/ocr/exp/V2_s42/best.pt",
            "outputs/ocr/exp/V2_s43/best.pt",
            "outputs/ocr/exp/V2_s44/best.pt",
        ),
        conf=0.44,
        iou_nms=0.7,
        imgsz=640,
    ):
        super().__init__(
            det_weights=det_weights,
            conf=conf,
            iou_nms=iou_nms,
            imgsz=imgsz,
            usar_v2=True,
            ocr_v2_weights=ocr_v2_weights,
        )

# pipeline clasico: localizacion + segmentacion + clasificador de caracteres (con opcion de reordenado)
class PredictorClasico(PredictorBase):
    nombre = "clasico"

    def __init__(
        self,
        modelo_path="outputs/classic/clasificador_caracteres.joblib",
        reordenar=False,
        reordenador_path="outputs/classic/reordenador.joblib",
    ):
        self.modelo_path = Path(modelo_path)
        if not self.modelo_path.exists():
            raise FileNotFoundError(f"faltan pesos para clasico: {self.modelo_path.as_posix()}")
        self.reordenar = bool(reordenar)
        self.reordenador_path = Path(reordenador_path)
        self.reordenador = None
        if self.reordenar:
            if not self.reordenador_path.exists():
                raise FileNotFoundError(f"faltan pesos para clasico_reordenado: {self.reordenador_path.as_posix()}")
            self.reordenador = cargar_reordenador(self.reordenador_path)
        self.paquete = cargar_clasificador(self.modelo_path)

    def predecir(self, imagen):
        _, bgr = _cargar_rgb_y_bgr(imagen)
        cands = localizar_placas(bgr)
        if not cands:
            return []
        if self.reordenar:
            top_k = self.reordenador.get("top_k", 5)
            reord = reordenar_candidatos(bgr, cands, self.paquete, self.reordenador, top_k=top_k)
            mejor = reord[0]
            x1, y1, x2, y2 = mejor["caja"]
            return [((float(x1), float(y1), float(x2), float(y2)), mejor["texto"], float(mejor["puntaje"]))]
        mejor = cands[0]
        rec_placa, _ = recortar_candidato(bgr, mejor)
        cajas_car = segmentar_caracteres(rec_placa)
        recortes = [recortar_caja(rec_placa, c) for c in cajas_car]
        _, texto = predecir_caracteres(self.paquete, recortes)
        x1, y1, x2, y2 = mejor["caja"]
        return [((float(x1), float(y1), float(x2), float(y2)), texto, float(mejor["puntaje"]))]

# variante del pipeline clasico con reordenamiento de candidatos
class PredictorClasicoReordenado(PredictorClasico):
    nombre = "clasico_reordenado"

    def __init__(
        self,
        modelo_path="outputs/classic/clasificador_caracteres.joblib",
        reordenador_path="outputs/classic/reordenador.joblib",
    ):
        super().__init__(modelo_path=modelo_path, reordenar=True, reordenador_path=reordenador_path)

# registro de pipelines disponibles (para agregar faster_rcnn basta anadir una clase aqui)
PREDICTORES = {
    "yolo_crnn": PredictorYoloCrnn,
    "yolo_crnn_v2": PredictorYoloCrnnV2,
    "clasico": PredictorClasico,
    "clasico_reordenado": PredictorClasicoReordenado,
}

# crea un predictor por nombre
def crear_predictor(nombre, **kwargs):
    if nombre not in PREDICTORES:
        disponibles = ", ".join(PREDICTORES)
        raise ValueError(f"pipeline desconocido: {nombre}. disponibles: {disponibles}")
    return PREDICTORES[nombre](**kwargs)
