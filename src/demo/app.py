import argparse
import csv
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk
import cv2
from PIL import Image, ImageDraw, ImageTk

from classic.evaluar import leer_bgr
from demo.predictores import PREDICTORES, crear_predictor

CAMPOS_REGISTRO = ["fecha", "archivo", "pipeline", "texto", "confianza"]

# agrega detecciones a outputs/registro.csv
def registrar_detecciones(registro_path, archivo, pipeline, detecciones):
    reg = Path(registro_path)
    reg.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not reg.exists() or reg.stat().st_size == 0
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    filas = []
    for _, texto, conf in detecciones:
        filas.append({
            "fecha": fecha,
            "archivo": Path(archivo).as_posix(),
            "pipeline": pipeline,
            "texto": texto,
            "confianza": f"{conf:.4f}",
        })
    if not filas:
        return
    with reg.open("a", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=CAMPOS_REGISTRO)
        if nuevo:
            escritor.writeheader()
        escritor.writerows(filas)

# redimensiona imagen PIL conservando proporcion para encajar en un recuadro
def _ajustar_imagen(im, max_w, max_h):
    w, h = im.size
    escala = min(max_w / max(w, 1), max_h / max(h, 1))
    nw = max(1, int(round(w * escala)))
    nh = max(1, int(round(h * escala)))
    return im.resize((nw, nh), Image.BILINEAR)

# aplicacion tkinter para probar los pipelines sobre una imagen
class DemoApp:
    def __init__(self, root, registro_path="outputs/registro.csv"):
        self.root = root
        self.root.title("Demo de lectura de placas")
        self.registro_path = registro_path
        self.imagen_path = None
        self.imagen_rgb = None
        self.predictores = {}
        self._tk_img = None
        self._tk_rec = None
        self._vacio_img = ImageTk.PhotoImage(Image.new("RGB", (640, 420), (230, 230, 230)))
        self._vacio_rec = ImageTk.PhotoImage(Image.new("RGB", (260, 90), (230, 230, 230)))

        barra = ttk.Frame(root, padding=8)
        barra.pack(fill="x")

        ttk.Button(barra, text="Abrir imagen", command=self.abrir_imagen).pack(side="left", padx=4)
        ttk.Label(barra, text="Pipeline:").pack(side="left", padx=4)
        self.var_pipeline = tk.StringVar(value=next(iter(PREDICTORES)))
        self.combo = ttk.Combobox(
            barra,
            textvariable=self.var_pipeline,
            values=list(PREDICTORES.keys()),
            state="readonly",
            width=14,
        )
        self.combo.pack(side="left", padx=4)
        ttk.Button(barra, text="Procesar", command=self.procesar).pack(side="left", padx=4)

        self.var_estado = tk.StringVar(value="Abre una imagen para comenzar")
        ttk.Label(root, textvariable=self.var_estado, padding=(12, 4)).pack(anchor="w")

        cuerpo = ttk.Frame(root, padding=8)
        cuerpo.pack(fill="both", expand=True)

        self.lbl_imagen = tk.Label(cuerpo, image=self._vacio_img, width=640, height=420, bg="#e6e6e6")
        self.lbl_imagen.pack(side="left", padx=6, pady=4)

        panel = ttk.Frame(cuerpo, padding=8)
        panel.pack(side="left", fill="y", anchor="n")

        ttk.Label(panel, text="Recorte de placa").pack(anchor="w")
        self.lbl_recorte = tk.Label(panel, image=self._vacio_rec, width=260, height=90, bg="#e6e6e6")
        self.lbl_recorte.pack(pady=6)

        self.var_texto = tk.StringVar(value="Texto: sin resultado")
        self.var_conf = tk.StringVar(value="Confianza: 0.00")
        self.var_tiempo = tk.StringVar(value="Tiempo: 0 ms")
        self.var_pipe_info = tk.StringVar(value="Pipeline: ninguno")

        ttk.Label(panel, textvariable=self.var_texto, font=("Arial", 14, "bold")).pack(anchor="w", pady=4)
        ttk.Label(panel, textvariable=self.var_conf).pack(anchor="w", pady=2)
        ttk.Label(panel, textvariable=self.var_tiempo).pack(anchor="w", pady=2)
        ttk.Label(panel, textvariable=self.var_pipe_info).pack(anchor="w", pady=2)

    def _mostrar_principal(self, im_rgb):
        ajustada = _ajustar_imagen(im_rgb, 640, 420)
        self._tk_img = ImageTk.PhotoImage(ajustada)
        self.lbl_imagen.configure(image=self._tk_img, width=640, height=420)

    def _mostrar_recorte(self, rec_rgb):
        if rec_rgb is None:
            self._tk_rec = None
            self.lbl_recorte.configure(image=self._vacio_rec, width=260, height=90)
            return
        ajustada = _ajustar_imagen(rec_rgb, 260, 90)
        self._tk_rec = ImageTk.PhotoImage(ajustada)
        self.lbl_recorte.configure(image=self._tk_rec, width=260, height=90)

    def cargar_imagen(self, ruta):
        ruta_p = Path(ruta)
        bgr = leer_bgr(ruta_p)
        if bgr is None:
            self.var_estado.set(f"No se pudo leer la imagen: {ruta_p.name}")
            return False
        self.imagen_path = ruta_p
        self.imagen_rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self._mostrar_principal(self.imagen_rgb)
        self._mostrar_recorte(None)
        self.var_texto.set("Texto: sin resultado")
        self.var_conf.set("Confianza: 0.00")
        self.var_tiempo.set("Tiempo: 0 ms")
        self.var_pipe_info.set(f"Pipeline: {self.var_pipeline.get()}")
        self.var_estado.set(f"Imagen cargada: {ruta_p.name}")
        return True

    def abrir_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[("Imagenes", "*.jpg *.jpeg *.png *.bmp")],
        )
        if ruta:
            self.cargar_imagen(ruta)

    def _obtener_predictor(self, nombre):
        if nombre not in self.predictores:
            self.predictores[nombre] = crear_predictor(nombre)
        return self.predictores[nombre]

    def procesar(self):
        if self.imagen_rgb is None or self.imagen_path is None:
            self.var_estado.set("Primero abre una imagen")
            return
        nombre = self.var_pipeline.get()
        self.var_pipe_info.set(f"Pipeline: {nombre}")
        try:
            predictor = self._obtener_predictor(nombre)
        except FileNotFoundError as exc:
            self._mostrar_recorte(None)
            self.var_texto.set("Texto: sin resultado")
            self.var_conf.set("Confianza: 0.00")
            self.var_tiempo.set("Tiempo: 0 ms")
            self.var_estado.set(f"Error: {exc}")
            return

        t0 = time.perf_counter()
        detecciones = predictor.predecir(self.imagen_rgb)
        ms = (time.perf_counter() - t0) * 1000.0
        self.var_tiempo.set(f"Tiempo: {ms:.1f} ms")

        if not detecciones:
            self._mostrar_principal(self.imagen_rgb)
            self._mostrar_recorte(None)
            self.var_texto.set("Texto: sin placa")
            self.var_conf.set("Confianza: 0.00")
            self.var_estado.set(f"No se detecto ninguna placa con {nombre}")
            return

        vis = self.imagen_rgb.copy()
        dib = ImageDraw.Draw(vis)
        for caja, texto, conf in detecciones:
            x1, y1, x2, y2 = caja
            dib.rectangle([x1, y1, x2, y2], outline=(0, 220, 0), width=3)
            dib.text((x1 + 2, max(0, y1 - 14)), f"{texto} {conf:.2f}", fill=(0, 220, 0))
        self._mostrar_principal(vis)

        caja0, texto0, conf0 = detecciones[0]
        w, h = self.imagen_rgb.size
        rx1 = max(0, int(round(caja0[0])))
        ry1 = max(0, int(round(caja0[1])))
        rx2 = min(w, max(rx1 + 1, int(round(caja0[2]))))
        ry2 = min(h, max(ry1 + 1, int(round(caja0[3]))))
        self._mostrar_recorte(self.imagen_rgb.crop((rx1, ry1, rx2, ry2)))

        texto_vis = texto0 if texto0 else "(vacio)"
        self.var_texto.set(f"Texto: {texto_vis}")
        self.var_conf.set(f"Confianza: {conf0:.4f}")
        self.var_estado.set(f"Detecciones: {len(detecciones)} registradas en {self.registro_path}")
        registrar_detecciones(self.registro_path, self.imagen_path, nombre, detecciones)

def parsear_args():
    p = argparse.ArgumentParser()
    p.add_argument("--imagen", default=None)
    p.add_argument("--pipeline", default="yolo_crnn", choices=list(PREDICTORES.keys()))
    p.add_argument("--registro", default="outputs/registro.csv")
    return p.parse_args()

def main():
    args = parsear_args()
    root = tk.Tk()
    app = DemoApp(root, registro_path=args.registro)
    app.var_pipeline.set(args.pipeline)
    if args.imagen:
        if app.cargar_imagen(args.imagen):
            app.procesar()
    root.mainloop()

if __name__ == "__main__":
    main()
