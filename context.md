# Contexto del proyecto: Análisis automático de un tablero de ajedrez

Asignatura: **Processament d'Imatge i Vídeo (PIV)** — Image and Video Processing Group, TSC, UPC.
Trabajo en **parejas**. Fuentes: [ENUNCIAT/Guio_projecte_tauler_escacs.pdf](ENUNCIAT/Guio_projecte_tauler_escacs.pdf) (guion oficial) y [ENUNCIAT/Projecte-escacs.pdf](ENUNCIAT/Projecte-escacs.pdf) (diapositivas).

## Objetivo

A partir de una **fotografía** de un tablero de ajedrez:

1. Localizar el tablero (cuadrilátero de la cuadrícula de juego, **sin** el marco con letras/números).
2. Detectar las piezas **en juego** (las que están sobre el tablero).
3. Reconocer cada pieza (tipo + color, 12 clases).
4. Generar una **representación 8 × 8** de las casillas.

Mezcla de **Deep Learning** (clasificador CNN, detector) y **procesado clásico** (bordes, Hough, histogramas, Fourier, homografía).
**Todas las decisiones deben justificarse con experimentos.** En la evaluación pesan más la comprensión, las decisiones justificadas y el análisis que los resultados.

## Pipeline: 5 etapas

| # | Etapa | Resultado esperado |
|---|-------|--------------------|
| 1 | Preparación de datos | Datos verificados y particiones reproducibles |
| 2 | Clasificación | CNN que reconoce piezas a partir de recortes (12 clases) |
| 3 | Localización del tablero | Cuadrilátero + vista rectificada (homografía) |
| 4 | Detección | Cajas de posibles piezas, una única clase «peça» |
| 5 | Integración | Filtrado espacial + clasificación con la CNN de la etapa 2 + matriz 8 × 8 |

Orden temporal sugerido: la clasificación (2) se puede hacer primero; la localización (3) tras ver filtrado, Fourier y transformaciones geométricas; detección e integración (4, 5) al final.

---

## Dataset

- Roboflow Universe, **versión 2**, formato **COCO JSON**: https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2
- Licencia **CC BY 4.0** → hay que citar fuente y licencia en el informe.
- Local: [DATASET/train/](DATASET/train/) con las imágenes y `_annotations.coco.json` (la carpeta `DATASET/` está en `.gitignore`).
- **2.077 imágenes, 43.142 cajas**, 12 clases efectivas.
- Nombres de fichero: `Gxxx_IMGnnn_jpg.rf.<hash>.jpg` → el prefijo `Gxxx` es el **grupo**.

### Categorías COCO

| id COCO | nombre | | id COCO | nombre |
|---|---|---|---|---|
| 0 | Chess-Pieces (**sin ejemplos, excluir**) | | | |
| 1 | black-bishop | | 7 | white-bishop |
| 2 | black-king | | 8 | white-king |
| 3 | black-knight | | 9 | white-knight |
| 4 | black-pawn | | 10 | white-pawn |
| 5 | black-queen | | 11 | white-queen |
| 6 | black-rook | | 12 | white-rook |

→ Hay que definir un **mapeo explícito** a etiquetas 0–11 para el clasificador (p. ej. `id_coco - 1`).

### Grupos (20 en total, ~100 imágenes cada uno)

G000 (103), G006 (120), G019 (108), G022 (108), G028 (107), G033 (103), G038 (108), G041 (102), G042 (95), G047 (108), G056 (104), G058 (101), G061 (103), G072 (101), G076 (100), G078 (103), G083 (99), G087 (101), G091 (103), G099 (100).

### Limitaciones de las anotaciones

- Solo están anotadas las piezas **sobre el tablero**. Las piezas capturadas (fuera) **no** lo están → una detección fuera sin correspondencia cuenta como **falso positivo**.
- **No hay**: máscaras de segmentación, esquinas del tablero, orientación ni posiciones de las 64 casillas.
- Por eso la detección se evalúa numéricamente, pero la reconstrucción 8 × 8 **solo visualmente**.

---

## Etapa 1 — Exploración y preparación

- Leer el JSON y relacionar imágenes, categorías y anotaciones por sus IDs.
- Dos versiones de las etiquetas (mismas imágenes y particiones):
  - **Clasificador**: 12 clases (tipo + color), etiquetas 0–11.
  - **Detector**: todas las cajas reasignadas a una única clase «peça».
- Mostrar ejemplos con cajas y clases; analizar desequilibrio de clases, tamaño de los objetos y nº de piezas por imagen.

### Particiones (obligatorio hacerlas nosotros)

La v2 trae todo en `train`, **no es una partición válida**.

- Unidad mínima de separación: el **grupo `Gxxx`**.
- **14 grupos train / 3 validación / 3 test** (≈ 70/15/15 en imágenes).
- Comprobar: grupos disjuntos, las **12 clases en cada partición**, sin duplicados evidentes entre particiones. Si hay que corregir, documentarlo **antes** de entrenar.
- Guardar un **manifest CSV/JSON** (imagen, grupo, partición) y usar la **misma** partición en todo el proyecto y para todos los modelos. Registrar la semilla.
- Extraer los recortes **después** de separar las imágenes.
- **Validación** → seleccionar modelos, resoluciones, augmentations, umbrales. **Test** → solo evaluación final, sin reajustar después.
- Para el informe: tabla con grupos asignados, nº de imágenes, nº de piezas y distribución de clases por partición.

### Resolución y coordenadas

Conservar las imágenes originales. Comprobar siempre las dimensiones reales (no fiarse del JSON ni suponer un tamaño único).

| Uso | Punto de partida orientativo |
|---|---|
| Localización del tablero | Ancho 512 o 640 px |
| Clasificación de recortes | Recortes **del original**, a 64×64 o 96×96 |
| Detección de piezas | Ancho 512–1024 |
| Tablero rectificado | 512 × 512 |

- Justificar la resolución con validación (tiempo, memoria, pérdida de detalle).
- Mantener la relación de aspecto, añadir márgenes (padding) si hace falta.
- **No** reducir primero la foto entera para luego extraer los recortes.
- COCO: caja = `[x, y, ancho, alto]` con origen arriba a la izquierda. Al redimensionar W×H → W′×H′:
  `sx = W′/W, sy = H′/H` → `[x′, y′, w′, h′] = [sx·x, sy·y, sx·w, sy·h]`; si hay márgenes `px, py`, sumarlos a `x′, y′`.
- Registrar todas las transformaciones para devolver las predicciones al sistema de referencia antes de evaluar.
- Las esquinas encontradas en una copia reducida se deben transformar antes de aplicar la geometría al original.
- Verificar visualmente cajas y puntos superpuestos tras cada cambio de coordenadas.

---

## Etapa 2 — Clasificación de piezas (CNN)

- **Entrada**: recorte con una pieza. **Salida**: vector de 12 probabilidades.
- Extraer recortes de las cajas anotadas, preservar la relación de aspecto, tamaño común.
- CNN de 12 clases **entrenada desde cero** (transfer learning solo como comparación adicional).
- Curvas de entrenamiento y validación.
- Comparar la configuración inicial con **al menos una modificación justificada**: data augmentation, regularización, arquitectura o tratamiento del desequilibrio.
- Evaluar el modelo elegido con **accuracy global, macro-F1 y matriz de confusión**. Mostrar errores representativos y distinguir confusiones de **tipo** vs de **color**.
- Guardar modelo, mapeo de etiquetas y preprocesado (para aplicarlo luego a recortes del detector).
- Nota: resultados sobre recortes anotados = clasificación, **no** detección.

## Etapa 3 — Localización y rectificación del tablero

Estimar automáticamente el cuadrilátero de la cuadrícula de juego (sin el marco).

- Explorar histogramas de color/intensidad para seleccionar regiones (un histograma global no localiza el tablero).
- Detectar bordes y segmentos con **Hough** (o equivalente). Proponer un criterio para agrupar líneas y elegir un cuadrilátero, teniendo en cuenta la convergencia por perspectiva.
- Estimar las 4 esquinas p0–p3 → correspondencia con un cuadrado → **homografía** (8 parámetros, 4 correspondencias × 2 ecuaciones):
  `u = (ax + by + c)/(gx + hy + 1)`, `v = (dx + ey + f)/(gx + hy + 1)`.
- Validar superponiendo una cuadrícula 8 × 8 regular sobre la vista rectificada.
- Analizar **perfiles de proyección** y **Transformada de Fourier** antes y después de rectificar; discutir efectos de perspectiva, piezas y patrones del fondo (¡el suelo también es un damero!). La periodicidad ayuda a comparar candidatos, pero por sí sola no demuestra que se ha encontrado el tablero.
- Comparar una configuración inicial con **una variante** (aportación del color, del filtrado o de un criterio de regularidad).
- La rectificación corrige el plano pero deforma o corta las piezas altas.

**Evaluación visual**: antes de ajustar el método, fijar una muestra de **20 imágenes de validación** (cubriendo los 3 grupos y distintas densidades de piezas). Mostrar el cuadrilátero sobre el original y la cuadrícula sobre la rectificada. Repetir al final con **20 imágenes de test**. Clasificar cada caso como **correcto / parcial / incorrecto** (inclusión de todo el tablero, exclusión del marco, alineación de la cuadrícula). Reportar los recuentos como valoración manual, no como exactitud geométrica.

## Etapa 4 — Detección de piezas

- Detector de **una sola clase «peça»** sobre imágenes completas → cajas + confianza (sin tipo ni color).
- Se pueden usar pesos preentrenados (indicar su procedencia). **Prohibido** usar un modelo ya entrenado con este mismo dataset.
- Documentar arquitectura, resolución de entrada, pesos iniciales, augmentations y configuración de entrenamiento.
- Seleccionar con validación el umbral de confianza y los parámetros de NMS.
- Evaluar **precisión, recall y F1 con IoU ≥ 0,5**, emparejamiento uno a uno (una anotación no puede justificar dos detecciones). Opcional: mAP@0.5.
- Mostrar omisiones, duplicados y detecciones de piezas capturadas (fuera = FP).
- Especificar si se agregan los recuentos globalmente o se promedia por clase; mismo protocolo en todas las comparaciones; predicciones y GT en el mismo sistema de coordenadas.

## Etapa 5 — Integración

1. **Filtrado espacial**: estimar un **punto de apoyo** de cada detección (base de la pieza, no el centro de la caja: el centro puede caer en otra casilla) y decidir si está dentro del cuadrilátero. Detectar sobre la imagen completa (una máscara del tablero cortaría las piezas altas). Comparar el **mismo detector** antes y después del filtrado (mismos pesos y umbrales) → cambio en P, R, F1.
2. **Recortes**: pasar las cajas conservadas a coordenadas del original y recortar con el procedimiento de la etapa 2 (usar la foto original, no la rectificada).
3. **Clasificación**: aplicar la CNN solo a los recortes conservados. Mantener separadas la confianza del detector y la puntuación del clasificador.
4. **Asignación a casillas**: transformar los puntos de apoyo con la homografía H y asignarlos a la cuadrícula 8 × 8. Definir cómo tratar conflictos, puntos cerca de las fronteras y errores de localización del tablero.
5. **Representación** de las 64 casillas (matriz o diagrama): filas 0–7 de arriba abajo, columnas 0–7 de izquierda a derecha, según la imagen rectificada. Indicar la pieza o casilla vacía. No hace falta la notación a1–h8.
   Abreviaturas de ejemplo de las diapositivas: T torre, R rey, P peón, B blanco, N negro (p. ej. `TB`, `PN`).

---

## Evaluación de componentes

| Componente | Evaluación |
|---|---|
| CNN sobre recortes anotados | Accuracy, macro-F1, matriz de confusión |
| Localización del tablero | Inspección visual + análisis de fallos |
| Detección genérica | P, R, F1 con IoU ≥ 0,5 |
| Filtrado espacial | Mismo detector antes/después de filtrar |
| CNN sobre detecciones | Accuracy y confusiones sobre detecciones emparejadas con una anotación |
| Sistema completo | P, R, F1 con IoU ≥ 0,5 **y tipo + color correctos** |
| Cuadrícula 8 × 8 | Validación visual (sin exactitud numérica) |

Fuentes de error a distinguir: **detección, filtrado, clasificación o casilla**.

## Seguimiento y entrega

**Revisión intermedia (sin entrega)** — llevar notebook/código y resultados para comentar:
- Partición por grupos, distribuciones y verificación de coordenadas.
- Primera CNN, curvas de aprendizaje y algunos errores.
- Estado de la localización del tablero.
- Decisiones de resolución, dificultades y plan para terminar.

**Evaluación final**: informe por pareja + prueba oral individual (ambos deben poder explicar todo el sistema, métricas y limitaciones).

### Estructura del informe final

1. Objetivo y sistema propuesto (esquema de componentes y relación entre las 5 etapas).
2. Datos y protocolo (fuente, grupos por partición, semilla, distribuciones, comprobaciones, tratamiento de piezas exteriores).
3. Preprocesado y resolución (tamaños por etapa, aspecto, márgenes, transformaciones de coordenadas).
4. Métodos (clasificador, localizador, detector, criterio de asignación espacial).
5. Experimentos y resultados (configuraciones comparadas, selección con validación, evaluación final en test).
6. Análisis de errores (éxitos y fallos, oclusiones, propagación de errores entre etapas).
7. Conclusiones y limitaciones.
8. Reproducibilidad y contribuciones (manifest, configuraciones, pesos iniciales, reparto del trabajo, citas de datos/código/modelos).

### Comparaciones obligatorias

| Componente | Evidencia requerida |
|---|---|
| Clasificación (etapa 2) | Config. inicial + 1 modificación justificada; accuracy, macro-F1, matriz de confusión |
| Localización | Config. inicial + 1 variante; cuadriláteros, rectificaciones, valoración visual |
| Detector genérico | P, R, F1 sin distinguir las 12 clases |
| Integración | Mismo detector sin y con filtrado; P, R, F1 |
| Clasificador sobre detecciones | Accuracy y confusiones sobre detecciones con correspondencia geométrica |
| Sistema completo | P, R, F1 con IoU ≥ 0,5 y tipo + color correctos |
| Reconstrucción | Ejemplos visuales de la cuadrícula final + explicación de conflictos y errores |

---

## Notas del entorno

- Entorno elegido: **Python 3.12 + Jupyter**, con un entorno virtual en `.venv/` y el kernel **Python (PIV escacs)**. Instalación y estructura en [README.md](README.md).
- Notebooks por etapa en `NOTEBOOKS/` (documentan el trabajo); código reutilizable en `CODI/` (subcarpetas por etapa, rutas en `CODI/config.py`). De momento solo etapas 1 y 2; el resto está en [PLAN.md](PLAN.md).
- Sin GPU NVIDIA (Intel UHD 630, i5-9400, 16 GB RAM): PyTorch en versión CPU. La CNN de recortes es viable en CPU; para entrenar el detector (etapa 4) se recomienda Google Colab con GPU.
