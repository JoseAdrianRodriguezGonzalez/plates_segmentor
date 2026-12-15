# AGENTS.md — plates_segmentor

> Fuente de verdad del repositorio. Léelo completo ANTES de cada issue.
> Si el prompt de un issue contradice este archivo, gana este archivo: señala el conflicto y pregunta. No improvises.

## 1. Proyecto

- **Nombre:** `plates_segmentor`
- **Objetivo final del pipeline:** imagen de un carro → preprocesar → detectar la matrícula → segmentar caracteres (izq→der) → reconocer la secuencia alfanumérica, guardando los artefactos visuales por split en `data/preprocessed/`.
- **Dataset:** ELP (matrículas europeas; placas rectangulares y más anchas que altas → los defaults se eligen para eso).
- **Stack:** Python + OpenCV (`cv2`) + NumPy. `scikit-image`/`scikit-learn` solo en Fase 4 (HOG/LBP/clasificador). Dependencia faltante → error explícito, nunca un fallback silencioso.

## 2. Reglas no negociables

1. **Entrypoint único: `python main.py`.** Sin argumentos, sin flags, sin subcomandos.
   PROHIBIDO: `argparse`, `click`, `typer`, leer `sys.argv`, `input()`, variables de entorno obligatorias y entrypoints alternativos (`run.py`, `cli.py`, notebooks como pipeline).
   Toda la configuración (rutas, parámetros, fases activas) vive en constantes al inicio de `main.py`.
2. **Cero módulos huérfanos.** Todo lo implementado en un issue queda conectado a `main.py` en ese mismo issue. Si no se ejecuta con `python main.py`, el issue NO está terminado.
3. **Alcance quirúrgico.** La lógica de visión vive SOLO en `src/features/`. El único archivo fuera que puedes tocar es `main.py`, y solo para conectar la fase nueva y guardar outputs. No refactorices, renombres ni "mejores" nada que no se pidió.
4. **DRY.** Una sola implementación por operación. Reutiliza lo existente (`to_grayscale`, `apply_clahe`, `crop_region`…). Si dos módulos necesitan la misma lógica, extráela a un helper compartido dentro de `src/features/`. Prohibido copiar-pegar bloques o duplicar validaciones.
5. **Cero data leakage** (§4). Es la regla más importante del proyecto.
6. **Código limpio.** Funciones pequeñas, puras cuando sea posible (array entra → array sale), type hints, docstring breve (Args/Returns/Raises). Comentarios solo donde el porqué no es obvio; nada de comentarios decorativos ni código muerto. Valida entrada `None`/vacía y gris vs BGR con `ValueError` claro.
7. **Push back.** Requisitos contradictorios o ambiguos → detente, explica el conflicto y propón la solución aburrida y obvia. Elegir en silencio es un bug.
8. **Evidencia antes de terminar** (§6). Frases como "debería funcionar", "esto ya está bien" o "asumo que…" están prohibidas.

## 3. Arquitectura: quién hace qué

```
main.py                      # orquestador: config + IO + llamadas a las fases. CERO lógica de visión.
src/features/
  preprocessing.py           # Fase 1 → preprocess_image()
  detection.py               # Fase 2 → detect_license_plate()
  segmentation.py            # Fase 3 → segment_characters()
  recognition.py             # Fase 4 → recognize_plate()
data/
  raw/  metadata/  splits/   # CSVs de split: definen qué imagen pertenece a qué split
  preprocessed/
    train_images/        train_annotations/
    validation_images/   validation_annotations/
    test_images/         test_annotations/
```

- `src/features/` no conoce rutas ni lee disco: recibe imágenes/arrays por parámetro y devuelve resultados. Todo IO ocurre en `main.py`.
- `main.py` solo llama a las funciones orquestadoras, en orden 1→2→3→4, y guarda los outputs (§4). Las fases aún no implementadas se omiten y se reportan como pendientes; prohibido inventar stubs que finjan resultados.
- Al terminar, `main.py` imprime un resumen por split: imágenes procesadas, placas detectadas, caracteres segmentados, textos reconocidos.

## 4. Datos y outputs — CERO data leakage

- Cada CSV de split referencia exclusivamente sus imágenes: `train` ↔ `train_images/` + `train_annotations/`, ídem `validation` y `test`. Jamás mezcles imágenes, outputs ni estadísticas entre splits.
- Procesa split por split. El output de una imagen se guarda SOLO en la carpeta de su split y conserva el nombre base original (trazabilidad CSV ↔ imagen ↔ output).
- Outputs obligatorios de `main.py` por cada imagen procesada:
  1. **Carro con placa localizada** (bbox dibujado) → `data/preprocessed/<split>_images/<nombre_base>.png`
  2. **Recorte(s) de placa** → `data/preprocessed/<split>_images/plates/<nombre_base>_plate<k>.png`
  3. **Resultados por imagen** (nombre, split, bbox, texto si Fase 4 existe) → CSV en `data/preprocessed/<split>_annotations/`
- El clasificador de Fase 4 se entrena SOLO con `train`; `validation`/`test` únicamente para evaluar/predecir. Ningún parámetro se calibra mirando `test`.
- No muevas, renombres ni regeneres archivos de otros splits. No crees carpetas de salida fuera de `data/preprocessed/`.

## 5. Mapa de issues → módulo → contrato de salida

| Fase | Módulo | Issues | Orquestadora (la que llama main) | Salida de la fase |
|---|---|---|---|---|
| 1. Preprocesamiento | `preprocessing.py` | #21 gris, #22 CLAHE, #23 bilateral + integración | `preprocess_image()` | gris `uint8` lista para detección |
| 2. Detección | `detection.py` | #24 Sobel X, #25 black-hat, #26 umbralización, #27 bordes/contornos, #28 candidato+recorte, #29 perspectiva + integración | `detect_license_plate()` | `bbox (x,y,w,h)` + coordenadas + `plate_crop`; `found=False` si no hay placa |
| 3. Segmentación | `segmentation.py` | #30 contraste, #31 binarización, #36 componentes conectados, filtrado geométrico, #32 orden+recortes + integración | `segment_characters()` | lista ordenada izq→der de `{bbox, crop, centroid, area}`; `[]` si no hay caracteres |
| 4. Reconocimiento | `recognition.py` | #33 HOG, #34 LBP, #35 geométricas, normalización, clasificador ML, reconstrucción + integración | `recognize_plate()` | `str` alfanumérico + detalles opcionales (predicciones/confianzas) |

- Issue de función suelta = implementarla Y usarla desde la orquestadora de su fase (la orquestadora no duplica lógica).
- Issue de integración = dejar la fase conectada y corriendo desde `main.py`.
- Los detalles de cada función (parámetros, validaciones) están en el prompt del issue; este archivo define el contrato entre fases y con `main`.

## 6. Workflow obligatorio por issue

1. **Descubrir skills:** usa `find-skills` para localizar skills relevantes antes de empezar. Si una skill no está instalada, aplica su regla igual (este archivo basta).
2. **Alinear requisitos:** usa `grill-with-docs` para contrastar el issue contra el repo/README y este archivo hasta tener una sola interpretación. Contradicción → push back (§2.7).
3. **Leer lo existente:** revisa `src/features/` y `main.py`; no reimplementes lo que ya existe.
4. **Implementar lo mínimo pedido**, con la solución aburrida y obvia. Comunicación estilo `caveman`: respuestas cortas, sin relleno ni justificaciones largas.
5. **Conectar en `main.py`** (solo wiring + guardado de outputs).
6. **Verificar con `verification-before-completion`:** ejecuta `python main.py` de verdad y muestra evidencia real: salida del comando, `ls` de las carpetas de output del split afectado y 1–2 resultados de ejemplo. Sin ejecución exitosa no hay "terminado".

**Definition of Done:**
- [ ] Lógica en `src/features/`, reutilizando lo existente (sin duplicación).
- [ ] Conectado a `main.py`; `python main.py` corre sin errores y sin argumentos.
- [ ] Outputs guardados en el split correcto (demostrado con `ls`, no afirmado).
- [ ] Reporte final: archivos tocados, qué se reutilizó, evidencia de ejecución, limitaciones reales.

## 7. Filosofía

- **Concise is Key:** el contexto es limitado. Buena skill/regla = conocimiento experto − lo que el agente ya sabe. Por eso este archivo no explica Python ni OpenCV: solo lo específico de este repo.
- **Anti-excusas:** "debe funcionar porque…" no es evidencia; se exige ejecución real antes de declarar nada terminado.
- **Cambios mínimos:** tocar solo lo pedido, preferir lo aburrido y obvio, y cuestionar requisitos contradictorios en vez de obedecerlos a ciegas.

# en §2, como regla 9:
9. **Prohibido eliminar archivos existentes sin autorización explícita del issue.**
   "Cumplir AGENTS.md" nunca justifica borrar código; se corrige en el sitio o se pregunta.

# en §4, corrige la ruta del output 1:
1. **Carro con placa localizada** (bbox dibujado) → `data/preprocessed/<split>_images/annotated/<nombre_base>.png`
   (los outputs jamás sobrescriben las imágenes de entrada; re-ejecutar main es idempotente)