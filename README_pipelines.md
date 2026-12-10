# Pipelines de lectura de placas (`common`, `yolo`, `ocr`, `classic`, `demo`)

Guia completa de instalacion, preparacion de datos y ejecucion desde cero sobre la base del repositorio sin modificar ningun archivo existente del lider ni `data/splits/`.

## 1. Instalacion desde cero

Requisitos: Python 3.12 y `uv` (opcionalmente GPU NVIDIA con CUDA para entrenar YOLO y CRNN).

Desde la raiz del proyecto:

```bash
uv sync --frozen
uv pip install -r requirements-extra.txt
```

## Entorno local

- `uv.lock` (definido por el lider) fija `torch` y `torchvision` desde el indice `cu126`.
- La GPU local `RTX 5060` (arquitectura `sm_120`) requiere `cu130` (o `cu128` superior).
- El entorno `.venv` local usa `torch 2.14.1+cu130` y `torchvision 0.29.1+cu130`, instalados solo dentro de `.venv` sin modificar `pyproject.toml` ni `uv.lock`.
- Por eso todos los comandos deben ejecutarse siempre con `uv run --no-sync`, nunca con `uv sync` sin banderas ni con `uv run` a secas (reemplazarian `torch` por `cu126` y quitarian los paquetes de `requirements-extra.txt`).
- Si hace falta sincronizar otros paquetes del lock en esta maquina sin pisar PyTorch ni los extras, usa:

```bash
uv sync --frozen --inexact --no-install-package torch --no-install-package torchvision
```

No edites `pyproject.toml` ni `uv.lock`. Ejecuta todos los comandos con `uv run --no-sync` y `PYTHONPATH=src`.

En PowerShell:

```powershell
$env:PYTHONPATH = "src"
```

En bash:

```bash
export PYTHONPATH=src
```

No ejecutes `main.py` (regeneraria `data/splits/`).

## 2. Descarga y colocacion de datos

1. Descarga el conjunto European License Plates (`ELP_dataset`) con las carpetas `cars` (imagenes y anotaciones de autos) y `lps` (recortes y anotaciones de caracteres).
2. Copia las carpetas dentro de `data/raw/` respetando exactamente estas rutas:
   - `data/raw/cars/images/...` y `data/raw/cars/annotations/...`
   - `data/raw/lps/images/...` y `data/raw/lps/annotations/...`
3. Verifica que existan los archivos de particion oficial `data/splits/{train,validation,test}_images.csv` (sin modificar).
4. Genera la tabla de emparejamiento auto-placa por pixeles y deteccion de fugas (`repeated`):

```bash
uv run --no-sync python scripts/construir_placas.py
```

Salida: `data/plates/plates.csv` con `split,image_path,annotation_path,lp_image_path,lp_annotation_path,text,rows,repeated`.

## 3. Pruebas unitarias

```bash
uv run --no-sync pytest -v
```

## 4. Pipeline YOLO11n + CRNN

### 4.1 Detector YOLO11n

Preparar estructura con nombres unicos (`pais__categoria__archivo`):

```bash
uv run --no-sync python src/yolo/preparar.py
```

Entrenar detector (`imgsz=640`, `epochs=100`, `patience=20`, `seed=42`):

```bash
uv run --no-sync python src/yolo/entrenar.py --batch 16 --epochs 100 --patience 20 --imgsz 640 --seed 42
```

Evaluar en `val` (elige umbral optimo `0.44` y guarda ejemplos y fallos en `outputs/yolo_det/ejemplos/`):

```bash
uv run --no-sync python src/yolo/evaluar.py
```

Recortar placas de una imagen o carpeta:

```bash
uv run --no-sync python src/yolo/recortar.py ruta/imagen_o_carpeta --conf 0.44
```

### 4.2 OCR con CRNN (V0 y V2, 3 semillas)

El reporte usa el promedio y desviacion de 3 semillas (`42`, `43`, `44`) de la variante `V2` (umbral de dos filas `1.4` ajustado solo en `train`).

Entrenar y evaluar `V0` y `V2` (genera `outputs/ocr/experimentos.csv` y copia la mejor corrida de `V2` a `outputs/ocr/final/best.pt`):

```bash
uv run --no-sync python scripts/experimentos_ocr.py --conf_det 0.44 --umbral_dos_filas 1.4
```

Evaluar el checkpoint final en `val`:

```bash
uv run --no-sync python src/ocr/evaluar.py
```

Ejecutar pipeline YOLO + CRNN en `val` o sobre una imagen/carpeta:

```bash
uv run --no-sync python src/yolo/pipeline.py --evaluar_val --conf 0.44
uv run --no-sync python src/yolo/pipeline.py ruta/imagen_o_carpeta --conf 0.44
```

## 5. Pipeline clasico

Comparativa de los 8 metodos de bordes, esquinas y contornos (issue #27) sobre 6 imagenes de `train`:

```bash
uv run --no-sync python src/classic/comparar_bordes.py
```

Ablacion de localizacion en `train` (`blackhat`, `sobel`, `ambos`, `ambos_tophat`):

```bash
uv run --no-sync python src/classic/evaluar.py --split train --ablacion
```

Evaluacion de localizacion en `val` (con y sin repetidas, guarda hojas en `outputs/classic/`):

```bash
uv run --no-sync python src/classic/evaluar.py --split val --guardar_hojas
```

Entrenamiento del clasificador de caracteres (36 clases, CV agrupada por texto de placa en `train`, ablacion `hog`, `lbp`, `geometricas` y `todas`, guarda `outputs/classic/clasificador_caracteres.joblib`):

```bash
uv run --no-sync python src/classic/clasificar.py
```

Evaluacion de segmentacion, clasificacion con cajas reales, lectura con recorte real y extremo a extremo en `val` (guarda matriz de confusion y hojas de aciertos/fallos en `outputs/classic/`):

```bash
uv run --no-sync python src/classic/evaluar_lectura.py
```

Entrenamiento sin sesgo (GroupKFold de 5 pliegues agrupado por auto en `train`) del reordenador de los 5 mejores candidatos de localizacion clasica (guarda `outputs/classic/reordenador.joblib`):

```bash
uv run --no-sync python src/classic/reordenar.py
```

Nota metodologica: la idea de reordenar los 5 mejores candidatos surgio al observar la brecha entre Recall@1 y Recall@5 en `val`. Todo el ajuste y la estimacion sin sesgo se realizaron unicamente en `train` con validacion cruzada agrupada por auto (donde F1 sube de `0.4281` a `0.5968`, en linea con el salto en `val` de `0.4434` a `0.5802`), lo que respalda que la mejora no es un efecto de `val`.

Para evaluar una sola vez en `val` (antes y despues, hojas de correcciones y empeoramientos en `outputs/classic/`):

```bash
uv run --no-sync python src/classic/reordenar.py --evaluar_val
```

## 6. Evaluacion final

Evalua los pipelines (`yolo_crnn` con promedio de las 3 semillas `V2`, `clasico` y `clasico_reordenado`) con los umbrales fijos ya elegidos en `val`, con y sin repetidas, y guarda `outputs/final/metricas_{split}.csv`:

```bash
uv run --no-sync python scripts/evaluar_final.py --split val
```

La evaluacion definitiva en `test` solo debe correrse una vez al cierre del proyecto pasando la confirmacion explicita:

```bash
uv run --no-sync python scripts/evaluar_final.py --split test --confirmar
```

## 7. Demo grafica (Tkinter)

Lanza la interfaz para abrir una imagen, elegir pipeline (`yolo_crnn`, `clasico` o `clasico_reordenado`), ver la caja detectada, el recorte de la placa, el texto predicho y el tiempo de ejecucion, y registrar el resultado en `outputs/registro.csv`:

```bash
uv run --no-sync python src/demo/app.py
```

Tambien admite precargar una imagen y pipeline desde linea de comandos:

```bash
uv run --no-sync python src/demo/app.py --imagen ruta/auto.jpg --pipeline yolo_crnn
```

Para integrar un detector adicional (por ejemplo `faster_rcnn`), implementa una subclase de `PredictorBase` en `src/demo/predictores.py` con `predecir(imagen)` devolviendo `(caja, texto, confianza)` y registrala en el diccionario `PREDICTORES`.
