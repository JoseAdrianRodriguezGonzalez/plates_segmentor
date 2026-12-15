# Pipelines de deteccion y lectura de placas

Guia de instalacion, preparacion de datos y ejecucion de los pipelines de deteccion, segmentacion y reconocimiento de matriculas (`common`, `yolo`, `ocr`, `classic` y `demo`).

## 1. Instalacion

Requisitos: Python 3.12 y `uv` (opcionalmente GPU NVIDIA con CUDA para entrenar YOLO y CRNN).

Desde la raiz del proyecto:

```bash
uv sync --frozen
uv pip install -r requirements-extra.txt
```

### Entorno local con GPU RTX 5060 (`sm_120`)

- `uv.lock` fija `torch` y `torchvision` desde el indice `cu126`.
- Las GPU con arquitectura `sm_120` (como RTX 5060) requieren `cu130` (o `cu128` superior).
- En esos equipos el entorno `.venv` usa `torch 2.14.1+cu130` y `torchvision 0.29.1+cu130` instalados dentro de `.venv` sin alterar `pyproject.toml` ni `uv.lock`.
- Por eso los comandos deben ejecutarse con `uv run --no-sync` (sin `uv sync` sin banderas ni `uv run` a secas, ya que reemplazarian `torch` por `cu126` y quitarian los paquetes de `requirements-extra.txt`).
- Para sincronizar otras dependencias del lock sin sobrescribir PyTorch ni los extras:

```bash
uv sync --frozen --inexact --no-install-package torch --no-install-package torchvision
```

Antes de ejecutar scripts, configura `PYTHONPATH=src`.

En PowerShell:

```powershell
$env:PYTHONPATH = "src"
```

En bash:

```bash
export PYTHONPATH=src
```

## 2. Datos y particiones

1. Descarga el conjunto European License Plates (`ELP_dataset`) con las carpetas `cars` (imagenes y anotaciones de vehiculos) y `lps` (recortes y anotaciones de caracteres).
2. Coloca las carpetas dentro de `data/raw/` con esta estructura:
   - `data/raw/cars/images/...` y `data/raw/cars/annotations/...`
   - `data/raw/lps/images/...` y `data/raw/lps/annotations/...`
3. Verifica que existan las particiones `data/splits/{train,validation,test}_images_cars.csv`.
4. Genera la tabla de emparejamiento vehiculo-placa por pixeles y deteccion de fugas (`repeated`):

```bash
uv run --no-sync python scripts/construir_placas.py
```

Salida: `data/plates/plates.csv` con columnas `split,image_path,annotation_path,lp_image_path,lp_annotation_path,text,rows,repeated`.

## 3. Pruebas unitarias

```bash
uv run --no-sync pytest -v
```

## 4. Pipeline YOLO11n + CRNN

### 4.1 Detector YOLO11n

Inspeccionar arquitectura (`backbone`, `neck` y `cabeza` en `outputs/yolo_det/arquitectura.txt`; copia de referencia en `docs/resultados/arquitectura.txt`):

```bash
uv run --no-sync python src/yolo/arquitectura.py
```

Preparar estructura con nombres unicos (`pais__categoria__archivo`):

```bash
uv run --no-sync python src/yolo/preparar.py
```

Entrenar detector (`imgsz=640`, `epochs=100`, `patience=20`, `seed=42`):

```bash
uv run --no-sync python src/yolo/entrenar.py --batch 16 --epochs 100 --patience 20 --imgsz 640 --seed 42
```

Augmentations efectivos registrados en `outputs/yolo_det/train/args.yaml`:
- Explicitos en `entrenar.py`: `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.3`, `degrees=10.0`, `translate=0.1`, `scale=0.3`, `fliplr=0.0`, `flipud=0.0`.
- Valores por defecto activos en Ultralytics: `mosaic=1.0` (`close_mosaic=10`) y `erasing=0.4` (`auto_augment=randaugment` aparece en `args.yaml` pero solo aplica a clasificacion; `shear`, `perspective`, `bgr`, `mixup`, `cutmix`, `copy_paste` y `multi_scale` quedaron en `0.0`).

Ablacion de NMS propio (`src/yolo/nms.py`) frente a Ultralytics en `val` (`iou` en `0.5`, `0.6`, `0.7`; copia de referencia en `docs/resultados/ablacion_nms_val.csv`):

```bash
uv run --no-sync python scripts/ablacion_nms.py
```

Evaluar en `val` (selecciona el umbral optimo `0.44` y guarda ejemplos y fallos en `outputs/yolo_det/ejemplos/`):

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

Comparativa de los 8 metodos de bordes, esquinas y contornos sobre 6 imagenes de `train`:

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

Evaluacion del reordenamiento en `val` (antes y despues, hojas de correcciones y empeoramientos en `outputs/classic/`):

```bash
uv run --no-sync python src/classic/reordenar.py --evaluar_val
```

## 6. Evaluacion final

Evalua los pipelines v1 (`yolo_crnn` con promedio de las 3 semillas `V2`, `clasico` y `clasico_reordenado`) con los umbrales fijos elegidos en `val`, con y sin repetidas, y guarda `outputs/final/metricas_{split}.csv`:

```bash
uv run --no-sync python scripts/evaluar_final.py --split val
```

Evalua el pipeline `yolo_crnn_v2` (ensamble de `V2_s42`, `V2_s43` y `V2_s44` + TTA de 5 vistas en `src/ocr/mejoras.py`, con el mismo detector YOLO11n y umbral `0.44`) y guarda `outputs/final/metricas_{split}_v2.csv`:

```bash
uv run --no-sync python scripts/evaluar_final_v2.py --split val
```

La evaluacion definitiva en `test` solo debe ejecutarse una vez al cierre del proyecto con confirmacion explicita:

```bash
uv run --no-sync python scripts/evaluar_final.py --split test --confirmar
uv run --no-sync python scripts/evaluar_final_v2.py --split test --confirmar
```

Las tablas de resultados verificables de `val` y `test` estan copiadas en `docs/resultados/`:
- `docs/resultados/metricas_val.csv` y `docs/resultados/metricas_test.csv` (pipelines v1: `yolo_crnn`, `clasico` y `clasico_reordenado`)
- `docs/resultados/metricas_val_v2.csv` y `docs/resultados/metricas_test_v2.csv` (pipeline `yolo_crnn_v2`)

## 7. Demo grafica (Tkinter)

### Pesos preentrenados (para correr la demo sin reentrenar)

Los pesos no estan versionados en el repositorio. Descarga los pesos desde Google Drive (`pesos_demo_entrega.zip`, que incluye las tres semillas de CRNN necesarias para el ensamble `yolo_crnn_v2`, o `pesos_v2_semillas.zip` si ya tienes los pesos base) y descomprimelos en la raiz del proyecto:

- Google Drive: https://drive.google.com/drive/u/1/folders/1-QUGsg5i6oKIBJFkhS2jSDO7BDFiUmHv

Deben quedar estas rutas exactas:
- `outputs/yolo_det/train/weights/best.pt` (detector YOLO11n)
- `outputs/ocr/final/best.pt` (CRNN V2 final, usada por `yolo_crnn`)
- `outputs/ocr/exp/V2_s42/best.pt` (semilla 42 de CRNN V2, requerida por el ensamble `yolo_crnn_v2`)
- `outputs/ocr/exp/V2_s43/best.pt` (semilla 43 de CRNN V2, requerida por el ensamble `yolo_crnn_v2`)
- `outputs/ocr/exp/V2_s44/best.pt` (semilla 44 de CRNN V2, requerida por el ensamble `yolo_crnn_v2`)
- `outputs/classic/clasificador_caracteres.joblib` (clasificador HOG + SVM)
- `outputs/classic/reordenador.joblib` (reordenador logistico de candidatos)

### Ejecucion de la demo

Lanza la interfaz para abrir una imagen, elegir pipeline (`yolo_crnn`, `yolo_crnn_v2`, `clasico` o `clasico_reordenado`), ver la caja detectada, el recorte de la placa, el texto predicho y el tiempo de ejecucion, y registrar el resultado en `outputs/registro.csv`:

```bash
uv run --no-sync python src/demo/app.py
```

Tambien admite precargar una imagen y pipeline desde linea de comandos:

```bash
uv run --no-sync python src/demo/app.py --imagen ruta/auto.jpg --pipeline yolo_crnn_v2
```

Para integrar otro detector, implementa una subclase de `PredictorBase` en `src/demo/predictores.py` con `predecir(imagen)` devolviendo `(caja, texto, confianza)` y registrala en `PREDICTORES`.
