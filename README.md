# Sistema de reconocimiento de placas vehiculares

## Integrantes
- **José Adrián Rodríguez González:** pipeline común de datos (metadatos y partición) y Faster R-CNN con Swin-T 
- **María Isabel Rocha Vargas:** pipeline de visión clásica (preprocesamiento, localización, segmentación y reconocimiento de caracteres).
- **Héctor Emilio Valdés Velázquez:** detector YOLO11, reconocimiento con CRNN, evaluación comparativa, interfaz de demostración y redacción de métodos y resultados correspondientes.

## Descripción del proyecto
Este proyecto estudia el reconocimiento automático de placas vehiculares en imágenes, comparando un enfoque clásico de visión por computadora con enfoques basados en aprendizaje profundo. El trabajo se organiza como un conjunto de módulos en Python que cubren la preparación de datos, el entrenamiento o ejecución de detectores, la segmentación y el reconocimiento de caracteres, y la evaluación de resultados. El repositorio contiene utilidades para construir metadatos, dividir el conjunto de datos y ejecutar las distintas líneas de trabajo.

## Objetivos
- Construir un flujo reproducible para procesar imágenes de placas y generar conjuntos de entrenamiento, validación y prueba.
- Implementar y evaluar una línea base con visión clásica para localizar la placa, segmentar caracteres y reconocerlos.
- Explorar detectores basados en redes neuronales (Faster R-CNN con Swin-T y, en el planteamiento del curso, YOLO11) como alternativa al método clásico.
- Comparar resultados y documentar la forma de ejecutar cada componente del proyecto.

## Estructura del repositorio (explicación de cada sección)
A continuación se describe de forma general qué contiene cada parte relevante del repositorio:

- `data/`: datos y artefactos generados. Incluye `data/raw/` (imágenes y anotaciones originales), `data/metadata/` (metadatos y anotaciones procesadas), `data/splits/` (archivos CSV de partición por conjunto), y `data/preprocessed/` (salidas del pipeline clásico: imágenes anotadas, recortes de placa, depuración y métricas).
- `src/preprocessing/`: scripts para extraer metadatos desde las carpetas del dataset y generar archivos CSV de apoyo (por ejemplo `extract_metadata.py` y `extract_annotation_metadata.py`).
- `src/splitting/`: utilidades para dividir el conjunto en entrenamiento, validación y prueba, y guardar los CSV correspondientes (`train_test.py`, `save_splits.py`).
- `src/features/`: línea base de visión clásica. Contiene el pipeline completo en módulos por etapa y el orquestador `main.py` (preprocesamiento, localización, segmentación y reconocimiento).
- `src/model/`: componentes de modelos. En el repositorio se incluye la implementación de **Faster R-CNN con backbone Swin-T** bajo `src/model/swin/` (configuración, dataset/dataloader, entrenamiento y evaluación).
- `src/analysis/` y `src/plotting/`: apoyo para análisis y visualización (según los módulos disponibles).
- `tests/`: pruebas automatizadas del proyecto.
- `pyproject.toml`: definición del proyecto y dependencias (gestionado con `uv`).
- `uv.lock`: archivo de bloqueo de dependencias.

## Requisitos
- Python **3.12** (ver `pyproject.toml`).
- Dependencias principales: OpenCV, NumPy, PyTorch/torchvision (con índice CUDA configurado en el proyecto), scikit-learn, entre otras.
- Para usar el pipeline clásico se necesita tener instalado OpenCV (`opencv-python`) en el entorno.

## Cómo ejecutar el proyecto

### Preparación general
1. Clona el repositorio y entra a la carpeta del proyecto.
2. Instala dependencias con tu gestor preferido. Si usas `uv`:
   ```bash
   uv sync
   ```
3. Asegúrate de colocar los datos en la estructura esperada dentro de `data/raw/` (ver la sección **Dataset**).

Las rutas y los CSV de partición suelen esperarse en `data/splits/` (por ejemplo `train_images_cars.csv`, `train_annotations_cars.csv`, etc.). Si aún no existen, primero genera metadatos y particiones con los scripts de `src/preprocessing/` y `src/splitting/`.

### Ejecución de la línea base con visión clásica

Como línea base se implementó un pipeline clásico de visión por computadora (sin redes neuronales) que localiza la matrícula, segmenta sus caracteres y los reconoce. El flujo general es:

```
Imagen → preprocesamiento → localización → segmentación → reconocimiento → texto de la matrícula
```

- **Localización:** escala de grises, CLAHE y filtro bilateral, seguidos de realce de bordes (Sobel en dirección horizontal), operaciones morfológicas/umbralización según el módulo de detección, selección de candidatos por contornos con filtros geométricos y refinamiento con corrección de perspectiva cuando aplica.
- **Segmentación de caracteres:** separación de caracteres a partir del recorte de la placa mediante procesamiento binario y componentes conectados, con apoyo de umbralización (por ejemplo Otsu y enfoques adaptativos según la implementación).
- **Reconocimiento:** descripción de cada carácter segmentado (por ejemplo con HOG) y clasificación con un modelo entrenado (SVM en la implementación actual del pipeline).

#### Módulos
Todo el código de esta línea base está en `src/features/`, con un archivo por etapa y `main.py` como punto de entrada:

```
src/features/
├── main.py            # Orquestador del pipeline
├── preprocessing.py   # Acondicionamiento de la imagen
├── detection.py       # Localización de la matrícula
├── segmentation.py    # Segmentación de caracteres
└── recognition.py     # Clasificación de caracteres
```

#### Ejecución
Desde la raíz del repositorio:

```bash
cd src/features
python main.py
```

`main.py` está pensado para ejecutarse sin argumentos adicionales en el flujo actual: recorre los conjuntos definidos en el código, procesa las imágenes y escribe salidas en `data/preprocessed/` (carpetas por partición, archivos de detección/predicción y métricas cuando aplica).

### Ejecución: detector YOLO11 y reconocimiento con CRNN
En el planteamiento del proyecto se contempla un enfoque basado en detección con **YOLO11** y reconocimiento de texto de placa con una arquitectura tipo **CRNN** (convolucional + recurrente + CTC u otro decodificador, según la implementación final). En este repositorio, la implementación concreta de ese flujo puede estar en desarrollo o integrada en scripts adicionales; si ya cuentas con los scripts o notebooks correspondientes, la ejecución típica sigue este patrón general:

1. Preparar datos y particiones en `data/splits/` (mismo criterio de datos que el resto del proyecto).
2. Entrenar o cargar los pesos del detector YOLO11 para localizar la placa (o la región de interés) en la imagen.
3. Recortar la región detectada y ejecutar el modelo **CRNN** para transcribir la secuencia de caracteres.
4. Evaluar con las métricas definidas por el equipo (precisión de detección y exactitud de lectura de placa).

Si vas a añadir o ejecutar estos módulos, se recomienda documentar aquí los comandos exactos (por ejemplo `python .../train_yolo11.py ...` y `python .../train_crnn.py ...`) una vez que los scripts estén versionados en `src/`.

### Ejecución: Faster R-CNN con Swin-T
El repositorio incluye una implementación de detección de placas basada en **Faster R-CNN** con backbone **Swin-T** y FPN, ubicada en `src/model/swin/`.

Componentes principales:
- `config.py`: hiperparámetros y configuración del modelo/entrenamiento.
- `dataloader.py` y `dataset.py`: carga de datos desde los CSV de `data/splits/`.
- `train.py`: entrenamiento.
- `evaluate.py`: evaluación (incluye uso de `torchmetrics` para mAP).
- `detector.py`: definición del modelo.

#### Entrenamiento
Desde la raíz del repositorio, puedes ejecutar el entrenamiento importando/ejecutando el flujo definido en `src/model/swin/train.py`. Por ejemplo, en una sesión de Python:

```bash
python -c "from src.model.swin.train import train; train('cars')"
```

Ajusta el argumento del dataset según los archivos disponibles en `data/splits/` (el código construye rutas como `train_images_<dataset>.csv`).

#### Evaluación en prueba
Para evaluar el mejor checkpoint guardado (por ejemplo `checkpoints/swin_faster_rcnn/best.pth`), usa el flujo de `evaluate.py`:

```bash
python -c "from src.model.swin.evaluate import evaluate_test; evaluate_test('cars')"
```

Los resultados de métricas (mAP, etc.) se imprimirán en consola según la implementación actual.

## Dataset
Este proyecto utiliza el conjunto de datos **ELP (English License Plates)**. Consulta el repositorio oficial para descripción, descarga y condiciones de uso:

- [ELP data set (GitHub)](https://github.com/Emirismail/ELP)

En este repositorio se espera organizar la información procesada bajo `data/` (metadatos en `data/metadata/`, particiones en `data/splits/` y salidas del pipeline clásico en `data/preprocessed/`), de acuerdo con los scripts incluidos en `src/preprocessing/` y `src/splitting/`.
