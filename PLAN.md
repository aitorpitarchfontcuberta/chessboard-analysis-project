# Plan del proyecto

Requisitos completos en [context.md](context.md). Este documento fija **qué se hace ahora** y **qué queda para después**.

## Fase actual: clasificación de piezas (etapas 1 y 2)

La etapa 1 es imprescindible para la clasificación: sin particiones ni recortes no se puede entrenar la CNN.
También es lo que se pide para la **revisión intermedia** (particiones, primera CNN, curvas y errores).

### Etapa 1 — Preparación de datos → [NOTEBOOKS/01_preparacio_dades.ipynb](NOTEBOOKS/01_preparacio_dades.ipynb)

- [ ] Leer `_annotations.coco.json` y relacionar imágenes, categorías y anotaciones.
- [ ] Mapeo explícito de 12 clases a 0–11 (excluir `Chess-Pieces`, id 0). Etiqueta «peça» para el detector (se deja preparada).
- [ ] Exploración: desequilibrio de clases, tamaño de las cajas, piezas por imagen, ejemplos con cajas.
- [ ] Comprobar dimensiones reales de las imágenes (no fiarse del JSON).
- [x] Partición por grupos `Gxxx` **por orden del código**: G000–G072 train (14), G076–G083 val (3), G087–G099 test (3). Determinista, sin semilla.
- [x] Comprobaciones: grupos disjuntos, 12 clases en cada partición, sin duplicados (nombre original, MD5 y hash perceptual dHash).
- [x] Guardar el manifest en `RESULTATS/particions/manifest.csv` (fichero, nombre original, grupo, partición).
- [x] Tabla para el informe: grupos, nº imágenes, nº piezas y distribución de clases por partición (70,8 / 14,5 / 14,6 % de imágenes).
- Nota: test tiene algo más de piezas por imagen (23,8 frente a ~20,3) → posiblemente algo más difícil; tenerlo en cuenta al interpretar resultados.
- Código: `CODI/dades/` (lectura COCO, particiones, transformaciones de coordenadas), `CODI/utils/` (visualización).

### Etapa 2 — Clasificación → [NOTEBOOKS/02_classificacio_peces.ipynb](NOTEBOOKS/02_classificacio_peces.ipynb)

- [ ] Extraer recortes de la imagen **original**, después de partir, conservando la relación de aspecto (padding) → 64×64 o 96×96.
- [ ] CNN de 12 clases **entrenada desde cero** (PyTorch, CPU).
- [ ] Curvas de pérdida y accuracy en train/val.
- [ ] Al menos **una modificación justificada** frente a la configuración inicial (data augmentation, regularización, arquitectura o desequilibrio de clases), con comparación controlada.
- [ ] Elegir resolución (64 vs 96) y configuración con **validación**.
- [ ] Evaluación final en test: accuracy, macro-F1, matriz de confusión.
- [ ] Análisis de errores: confusiones de **tipo** vs de **color**, ejemplos.
- [ ] Guardar modelo, mapeo de etiquetas y preprocesado en `RESULTATS/models/` (lo reutilizará la etapa 5).
- Opcional: comparar con transfer learning.
- Código: `CODI/classificacio/` (dataset de recortes, modelo, entrenamiento, métricas).

## Fases posteriores (pendientes)

Se añadirán sus notebooks y carpetas de código cuando se empiecen.

### Etapa 3 — Localización y rectificación del tablero

Notebook previsto: `03_localitzacio_tauler.ipynb` · código: `CODI/tauler/`. Empezar después de ver filtrado, Fourier y transformaciones geométricas en clase.

- Fijar una muestra de 20 imágenes de validación (3 grupos, distintas densidades de piezas) **antes** de ajustar el método.
- Histogramas de color/intensidad para seleccionar regiones.
- Bordes + Hough, agrupación de líneas teniendo en cuenta la perspectiva, selección del cuadrilátero sin el marco.
- Homografía con 4 esquinas → vista 512×512 con cuadrícula 8×8 superpuesta.
- Perfiles de proyección y Fourier antes y después de rectificar.
- Configuración inicial vs una variante (color, filtrado o criterio de regularidad).
- Valoración visual correcto / parcial / incorrecto en 20 val + 20 test.

### Etapa 4 — Detección de piezas

Notebook previsto: `04_deteccio_peces.ipynb` · código: `CODI/deteccio/`.

- Detector de una sola clase «peça» con pesos preentrenados (p. ej. YOLO de Ultralytics, preentrenado en COCO; **no** un modelo entrenado con este dataset).
- Entrenar en **Google Colab con GPU** (el equipo no tiene GPU NVIDIA), con el mismo manifest de particiones.
- Elegir umbral de confianza y NMS con validación.
- P, R, F1 con IoU ≥ 0,5, emparejamiento uno a uno; opcional mAP@0.5.
- Analizar omisiones, duplicados y piezas capturadas fuera del tablero (= falsos positivos).
- Instalar entonces `ultralytics` (o la librería que se elija) y añadirla a `requirements.txt`.

### Etapa 5 — Integración

Notebook previsto: `05_integracio.ipynb` · código: `CODI/integracio/`.

- Punto de apoyo de cada detección y filtrado por el cuadrilátero; mismo detector con y sin filtrado (P, R, F1).
- Recortes del original y clasificación con la CNN de la etapa 2 (confianzas separadas).
- Asignación a casillas con la homografía; criterio para conflictos y fronteras.
- Matriz 8×8 (filas 0–7 de arriba abajo, columnas 0–7 de izquierda a derecha).
- Sistema completo: P, R, F1 con IoU ≥ 0,5 y tipo + color correctos; propagación de errores entre etapas.

### Cierre

- Informe por pareja (estructura en [context.md](context.md)) y preparación del oral.
