# Plan de desarrollo por fases

Requisitos completos del enunciado en [context.md](context.md). Normas de trabajo para Claude Code en [CLAUDE.md](CLAUDE.md).
Cada fase es una sesión de trabajo autocontenida: se empieza leyendo este plan, se trabaja solo en la fase indicada y se termina
cumpliendo **todos** sus criterios de aceptación, actualizando el informe y marcando las casillas.

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 0 | Entorno y verificación del dataset | Hecha |
| 1 | Etapa 1: completar preparación de datos | Hecha |
| 2A | Etapa 2: recortes + primera CNN + curvas | Hecha |
| 2B | Etapa 2: modificación justificada, evaluación en test, errores | Hecha |
| R | Preparar la revisión intermedia | Hecha |
| 3 | Etapa 3: localización y rectificación del tablero | Hecha (valoración visual confirmada) |
| 4 | Etapa 4: detector de piezas (Colab) | Hecha (recuento visual de capturadas confirmado) |
| 5 | Etapa 5: integración y matriz 8×8 | Hecha (reconstrucción 8×8 valorada solo visualmente) |
| 6 | Informe final y preparación del oral | Hecha (contribuciones con marcadores «Alumne 1/2» por sustituir) |

## Reglas comunes a todas las fases

- **Informe**: al cerrar cada fase, actualizar `INFORME/informe.md` (catalán, primera persona del plural, didáctico, citando
  notebook y sección de cada resultado) y regenerar `INFORME/informe.docx` con
  `.venv\Scripts\python -m CODI.informe.generar_informe`. Actualizar la tabla «Estat del projecte» y añadir preguntas al annex B.
- **Notebooks**: deben ejecutarse de principio a fin sin errores (*Restart & Run All*) y quedar guardados **con sus salidas**.
  El código reutilizable va en `CODI/`; el notebook lo llama y explica los resultados.
- **Test**: solo se usa en las secciones de evaluación final de cada etapa. Nada se ajusta después de mirar test.
- **Partición**: siempre leída de `RESULTATS/particions/manifest.csv`. Nunca se recalcula.
- **Cierre de fase**: marcar casillas aquí, actualizar la tabla de estado, y terminar con un resumen breve
  (qué se ha hecho, resultados clave, dudas abiertas, siguiente fase).

---

## Fase 0 — Entorno y verificación

- [x] Dataset v2 COCO descargado en `DATASET/train/` (2.077 imágenes, `_annotations.coco.json`).
- [x] Nombres del JSON = ficheros en disco = filas del manifest (comprobado).
- [x] Crear `.venv` con Python 3.12 e instalar `requirements.txt` (torch CPU según README). Resolver `WinError 1114` si aparece.
- [x] Registrar el kernel **Python (PIV escacs)** y comprobar `import torch, cv2, docx`.
- [x] Generar `INFORME/informe.docx` y comprobar que se abre.

**Aceptación**: `.venv\Scripts\python -c "import torch, torchvision, cv2, docx; print(torch.__version__)"` funciona y
`01_preparacio_dades.ipynb` se ejecuta entero sin errores.

*Hecho (2026-11-18)*: torch 2.14.1+cpu importa sin `WinError 1114` (no ha hecho falta copiar las DLL); el notebook 01
se ejecuta sin errores y el manifest regenerado es idéntico al existente (mismo MD5). Nota: ejecutar nbconvert con
`.venv\Scripts\jupyter-nbconvert.exe`; `.venv\Scripts\jupyter nbconvert` puede resolver el subcomando a otra
instalación de Python del PATH (el kernel sigue siendo el del `.venv`).

## Fase 1 — Etapa 1: completar la preparación de datos

Notebook `01_preparacio_dades.ipynb` · código `CODI/dades/`, `CODI/utils/`.

- [x] §2 Mapeo explícito `id COCO → 0–11` (`id - 1`, excluyendo `0 · Chess-Pieces`) y versión «peça» (clase única) para el
      detector. Definirlo **una sola vez** en `CODI/dades/etiquetes.py` (dict + nombres + abreviaturas TB/PN… de las diapositivas)
      y guardarlo también como `RESULTATS/particions/etiquetes.json`.
- [x] §3 Exploración: distribución de clases (absoluta y %), tamaño de las cajas (px y relativo a la imagen, por clase),
      relación de aspecto de las cajas, nº de piezas por imagen (histograma, por partición). Guardar figuras en `RESULTATS/figures/`.
- [x] §4 Ejemplos: 4–6 imágenes de grupos y particiones distintas con cajas y clases dibujadas (`CODI/utils/visualitzacio.py`).
- [x] §6 Verificación de coordenadas: dimensiones reales de **todas** las imágenes frente al JSON (y orientación EXIF);
      funciones en `CODI/dades/coordenades.py` para redimensionar con padding manteniendo aspecto y transformar cajas
      (ida y vuelta), con comprobación numérica (ida+vuelta = identidad) y visual (cajas sobre imagen reducida a 640 px).
- [x] Actualizar la tabla de estado del principio del notebook.
- [x] Informe: secciones 2.2, 2.3 y 3 (parte de coordenadas); preguntas nuevas en el annex B.

**Aceptación**: notebook ejecutado de principio a fin con salidas; `etiquetes.json` creado; figuras de exploración y ejemplos
guardadas e insertadas en el informe; test de ida y vuelta de coordenadas con error < 1e-6 px.

## Fase 2A — Etapa 2: recortes, primera CNN y curvas

Notebook `02_classificacio_peces.ipynb` (secciones 1–3) · código `CODI/classificacio/`.

- [x] Extracción de recortes desde la **imagen original** (nunca reducida), después de partir: caja ampliada con un pequeño
      margen, padding hasta cuadrado (preservar aspecto), redimensionado a 64 y a 96 px. Cachear en disco
      (`RESULTATS/retalls/` o similar, ignorado por git) para no releer las fotos de 3.000 px en cada época.
      La función de recorte debe poder aplicarse luego a cajas del detector (etapa 5).
- [x] `Dataset` de PyTorch que lee el manifest + `etiquetes.json`; normalización calculada solo con train.
- [x] CNN pequeña entrenada **desde cero** (p. ej. 3–4 bloques conv-BN-ReLU-pool + clasificador), viable en CPU.
      Semilla 42 en todo. Registrar tiempo por época.
- [x] Curvas de pérdida y accuracy (train y val) por época; guardar figura y el historial (CSV/JSON).
- [x] Primeros errores en validación: algunos ejemplos mal clasificados y matriz de confusión **de validación**.
- [x] Informe: sección 4.1 (recortes, arquitectura, entrenamiento), primeros resultados en 5 y preguntas en annex B.

**Aceptación**: entrenamiento reproducible desde el notebook; curvas y matriz de confusión de val guardadas; checkpoint del
mejor modelo en `RESULTATS/models/`. **No se toca test.**

*Hecho (2026-11-18)*: recortes con margen del 10 %, padding gris 114 e `INTER_AREA`, a 64 y 96 px, cacheados en
`RESULTATS/retalls/` (se regeneran en ~75 s). CNN de 4 bloques (16–128 filtros, 99.228 parámetros), Adam 1e-3, lote 128,
sin augmentation ni pesos de clase, early stopping (paciencia 5) por macro-F1 de val. Validación: 96 px → acc 0,9844,
macro-F1 0,9762 (época 15/20, 156 s/época); 64 px → acc 0,9887, macro-F1 0,9835 (época 11/16, 66 s/época).
Errores: 93 de 96 son de tipo, ninguno solo de color. Pendiente para 2B: la val oscila mucho entre épocas
(p. ej. 0,962 → 0,855 → 0,961), así que la diferencia 64 vs 96 no es concluyente con un solo entrenamiento.
Si se reejecuta el notebook 02, no reentrena si los modelos ya existen (`FORCAR_ENTRENAMENT = False`).

## Fase 2B — Etapa 2: modificación justificada y evaluación final

Notebook `02_classificacio_peces.ipynb` (secciones 4–7).

- [x] Al menos **una modificación justificada** frente a la configuración inicial, con comparación controlada (mismo
      split, misma semilla, mismas épocas): data augmentation, regularización y/o tratamiento del desequilibrio (pérdida
      ponderada o muestreo). Decidir con macro-F1 de **validación**.
- [x] Elegir resolución 64 vs 96 con validación (rendimiento, tiempo y memoria).
- [x] Evaluación final del modelo elegido en **test**: accuracy, macro-F1, F1 por clase, matriz de confusión.
- [x] Análisis de errores: separar confusiones de **tipo** y de **color**; mostrar ejemplos representativos.
- [x] Guardar modelo + mapeo de etiquetas + preprocesado (tamaño, margen, normalización) en `RESULTATS/models/`.
- [ ] Opcional: transfer learning como comparación adicional. (No hecho: no era necesario y no cabía en el tiempo de CPU.)
- [x] Informe: secciones 4.1, 5 y 6 (clasificación); preguntas en annex B.

*Hecho (2026-12-13)*: protocolo común para todas las ejecuciones: Adam 1e-3 con decrecimiento en coseno por lote,
15 épocas fijas, modelo final (sin early stopping), semillas 42 y 43, comparación apareada. Regla de decisión fijada
antes de ver resultados (notebook 02 §4.3): adoptar si mejora la macro-F1 de val en todas las semillas y la mejora media
supera la dispersión de la referencia. Estaban planeadas 3 semillas (≈ 5,5 h); se redujeron a 2 (214 min reales).
Val, macro-F1 media de las 2 semillas:
   - base_64 0,9879 (0,9863 / 0,9895)
   - lrconst_64 0,9634
   - aug_64 0,9798
   - aug_esborrat_64 0,9800
   - pesos_64 0,9864
   - base_96 0,9842 (133 s/época frente a 56 s)
Solo se adopta el coseno (+0,0287 / +0,0203 frente a lr constante; rango de las 5 últimas épocas 0,0035 frente a 0,0337).
Modelo final: `base_64` con semilla 42 (val 0,9863). **Test (una sola evaluación): accuracy 0,9842, macro-F1 0,9751**,
114 errores: 97,4 % de tipo, 3 con color. Las clases peores son negras (DN 0,935, CN 0,952). El 72,8 % de los errores
tienen una confianza < 0,7, frente al 1,2 % de los aciertos. Clasificador final en `RESULTATS/models/classificador_final/`
con `CODI/classificacio/classificador.py` (`ClassificadorPeces.classificar_caixes`), comprobado de extremo a extremo.
Dudas abiertas: ¿la augmentation mejoraría con más épocas? (no probado; cambiaría dos cosas a la vez).

## Fase R — Revisión intermedia

- [x] Añadir al informe una sección «Guia per a la revisió intermèdia» (qué enseñar y en qué orden, qué decisiones defender,
      dificultades y plan para terminar).
- [x] Revisar que notebooks 01 y 02 se ejecutan limpios.
- [x] Exploración preliminar de la etapa 3 (`03_localitzacio_tauler.ipynb`, `CODI/tauler/`) y sección 4.2 del informe
      marcada como preliminar.
- [x] Detalles cosméticos de la 2A: figura de márgenes con piezas de los dos colores y rejilla de errores sin títulos solapados.

*Hecho (2026-11-19)*: notebooks 01, 02 (con `FORCAR_ENTRENAMENT = False`, no reentrena) y 03 ejecutados sin errores;
manifest intacto (mismo MD5). Muestra de 20 val fijada (7 G076 / 7 G078 / 6 G083; 7 densidad baja, 7 media, 6 alta).
Exploración: Canny (σ = 1,5) + Hough con supresión de no-máximos + 2 familias por k-means + criterio de regularidad de
9 líneas + homografía. Funciona en casos limpios (V08, V18); falla por desplazamiento de una fila (marco/piezas),
salto a líneas de la mesa o la moqueta y cuadriláteros parciales. Sorpresa: la retroproyección de color descarta la
fusta y casi toda la moqueta (candidata a variante). La panorámica de las 20 val **no** es la valoración formal.

## Fase 3 — Etapa 3: localización y rectificación del tablero

Notebook `03_localitzacio_tauler.ipynb` · código `CODI/tauler/`. Empezar tras ver filtrado, Fourier y transformaciones geométricas.

- [x] Fijar **antes** de ajustar nada una muestra de 20 imágenes de validación (3 grupos, densidades distintas) y guardarla.
      (`RESULTATS/particions/mostra_tauler_val.csv`, hecho en la Fase R; no se cambia.)
- Exploración preliminar ya hecha en la Fase R (histogramas, Canny, Hough, primer cuadrilátero y homografía): partir de
  `CODI/tauler/localitzacio.py` como configuración inicial. (Decisión: se usa **sin tocar** ningún parámetro; ver abajo.)
- [x] Histogramas de color/intensidad para seleccionar regiones (histograma H-S aprendido en 70 imágenes de train).
- [x] Bordes + Hough, agrupación de líneas considerando la perspectiva, selección del cuadrilátero sin el marco.
- [x] Homografía con 4 esquinas → vista 512×512 con cuadrícula 8×8 superpuesta.
- [x] Perfiles de proyección y Fourier antes y después de rectificar.
- [x] Configuración inicial vs una variante (criterio de regularidad 2D: semejanza con un damero).
- [x] Valoración visual correcto/parcial/incorrecto en 20 val + 20 test (propuesta por Claude y confirmada por Aitor y Miquel: las 70 coinciden).
- [x] Localizador para la etapa 5 (`CODI/tauler/localitzador.py`) y esquinas de todas las val + test en
      `RESULTATS/tauler/cantonades_val_test.csv`.
- [x] Informe: 4.2, 5, 6.

*Hecho (2026-12-13)*: configuración inicial = `localitzacio.localitzar` sin cambios (1,06 s/imagen). Variante (una sola
idea, la selección final; `CODI/tauler/verificacio.py`): top-5 hipótesis 1D por familia × 9 desplazamientos de una casilla
(hasta 225 candidatos), puntuación = |Pearson| píxel a píxel entre la vista rectificada 128 px y un damero ±1; ≈ 2 s/imagen.
Descartadas con la muestra val: mediana por casilla (tolera desajustes de media casilla y deja entrar el marco) y
restricción de color (el anillo del marco tiene un 82 % de píxeles con color de tablero). Fourier: el índice de
periodicidad no distingue candidatos desplazados (fase); el elegido solo es el más periódico de sus 9 vecinos en 5/20.
Valoración visual (propuesta de Claude, confirmada por Aitor y Miquel en la columna `valoracio_confirmada` de
`RESULTATS/tauler/valoracio_visual_mostres.csv`): val inicial 4 correctos / 7 parciales / 9 incorrectos; val variante
19 / 0 / 1 (V14, 32 piezas); **test variante 18 / 1 / 1** (T19 desplazado una fila, T20 dos filas). Elegida la variante.
Umbral de confianza 0,30 (fijado solo con datos de val: cola baja B01–B10): marca 1 val y 4 test; no detecta V14/T19/T20.
Dudas abiertas (cerradas en las fases 5 y 6): valoración visual confirmada; señal adicional de fallo en la etapa 5
(avisos de peces fuera de la cuadrícula o movidas por conflictos, que salen en V14, T19 y T20).

## Fase 4 — Etapa 4: detección de piezas

Notebooks: `04_deteccio_colab.ipynb` (entrenamiento, se ejecuta en **Google Colab con GPU**) y `04_deteccio_peces.ipynb`
(evaluación en local) · código `CODI/deteccio/`.

- [x] Exportar los datos al formato YOLO desde el manifest oficial: `CODI/deteccio/exportar_yolo.py`.
      Una clase 0 «peca»; fotos (todas cuadradas, 3024 o 3072 px) reducidas a **1024 × 1024** sin padding; etiquetas
      normalizadas; transformación por imagen en `RESULTATS/deteccio/transformacions_yolo.json`; recuentos y
      comprobaciones en `RESULTATS/deteccio/resum_exportacio_yolo.json` (error de ida y vuelta ≤ 0,0023 px, 0 cajas
      recortadas); verificación visual en `RESULTATS/figures/deteccio_verificacio_exportacio_yolo.png`.
      `RESULTATS/deteccio/yolo_peces.zip` (train + val + data.yaml, ~616 MB; **test fuera del zip**, no se sube a git).
- [x] Notebook de Colab con instrucciones paso a paso: YOLO11s preentrenado en COCO (`yolo11s.pt`, release v8.4.0 de
      ultralytics/assets), Ultralytics 8.4.239 fijado, imgsz 1024, 50 épocas, patience 10, batch 16, seed 42,
      augmentations por defecto. Previsto con Drive y reanudación; como el montaje de Drive fallaba, se ejecutó en el
      disco local de Colab y los resultados se descargaron en un zip.
- [x] Entrenar en Colab (T4, 28,4 min; early stopping en la época 29, mejor época 19, mAP50-95 val 0,941; la fase
      sin mosaic desde la época 41 no llegó a ejecutarse). Resultados en `RESULTATS/deteccio/entrenament/`; notebook
      de Colab con salidas y §9 de conclusiones con las cifras reales.
- [x] Documentar arquitectura, resolución, pesos iniciales (SHA-256), augmentations y configuración
      (`04_deteccio_peces.ipynb` §1, informe 4.3).
- [x] Inferencia local en CPU (0,46 s/img) sobre val (NMS 0,3–0,8) y test (solo NMS elegida), conf ≥ 0,001, cajas
      devueltas al original y comprobadas (IoU mediana 0,963); cachés en `RESULTATS/deteccio/deteccions/`.
- [x] P, R, F1 con IoU ≥ 0,5, emparejamiento uno a uno voraz por confianza y recuentos globales
      (`CODI/deteccio/metriques.py`) + AP@0,5; comparación con Ultralytics (coinciden al mismo umbral).
- [x] Umbral de confianza y NMS elegidos con validación: NMS 0,6, umbral 0,37 (`RESULTATS/deteccio/detector_final.json`).
      Val P 0,9995 / R 0,9997 / F1 0,9996; test P 0,9993 / R 0,9999 / F1 0,9996.
- [x] Omisiones (3 peones ocluidos), duplicados (1), cajas mal localizadas (6) y piezas capturadas: el detector las
      ignora (1 FP fuera del tablero en val+test; 0 de 228 capturadas visibles detectadas en las muestras —
      recuento **confirmado** (228 visibles, 0 detectadas): `RESULTATS/deteccio/capturades_visibles_mostres.csv`).
- [x] Detecciones de val y test para la etapa 5: `RESULTATS/deteccio/deteccions_val_test.csv`.
- [x] Informe: 3.2, 4.3, 5.6, 5.7, 6.3, limitaciones, reproducibilidad, anexos A y B; docx regenerado.
- Para la Fase 5: decidir con validación si se aplica el filtro espacial (riesgo: eliminar piezas en juego cuando el
  cuadrilátero está desplazado, 10 en val y 39 en test).

## Fase 5 — Etapa 5: integración

Notebook `05_integracio.ipynb` · código `CODI/integracio/`.

- [x] Punto de apoyo por detección y filtrado por el cuadrilátero; mismo detector con y sin filtrado (P, R, F1).
  *Hecho (2026-12-15): punto (x + w/2, y + h − 0,30·w) elegido en val (distancia al centro de casilla 0,143 frente a 0,450
  del centro de la caja; 9 conflictos frente a 447). Filtro: margen 0,75 casillas, tableros fallados sin filtrar (val).
  Val sin/con filtro: F1 0,9996 / 0,9996 (0 cambios). Test: 0,9996 → 0,9987 (1 FP eliminado, 14 TP perdidos en 4
  tableros desplazados no marcados).*
- [x] Recortes del original con el procedimiento de la etapa 2 y clasificación (confianzas separadas).
  *Hecho: CNN sobre detecciones emparejadas: val acc 0,9901 / macro-F1 0,9849 (cajas anotadas 0,9912 / 0,9863);
  test 0,9841 / 0,9733 (anotadas 0,9842 / 0,9750). Umbral de duda p < 0,8 elegido en val.*
- [x] Asignación a casillas con la homografía; criterio para conflictos y fronteras.
  *Hecho: casilla natural + asignación húngara (solo a casillas vecinas) en conflictos; banda de frontera 0,1 casillas;
  avisos por tablero fallado, piezas en el margen y conflictos. Limitación vista después de test (no cambiada): el
  húngaro ignora la confianza del detector y un FP puede desplazar una pieza real.*
- [x] Matriz 8×8 (filas 0–7 de arriba abajo, columnas 0–7 de izquierda a derecha) con ejemplos visuales.
  *Hecho: matrices idénticas a la de referencia 88,1 % val / 73,7 % test; muestra fija: 17/20 val y 11/20 test
  probablemente correctas. `analitzar_tauler(ruta)` ≈ 1,2 s/imagen en CPU.*
- [x] Sistema completo: P, R, F1 con IoU ≥ 0,5 y tipo + color correctos; propagación de errores entre etapas.
  *Hecho: val P 0,9896 / R 0,9898 / F1 0,9897; test P 0,9835 / R 0,9820 / F1 0,9828. Test FN: 115 clasificación,
  14 filtrado, 1 detección.*
- [x] Informe: 4.4, 5, 6 y esquema del sistema en la sección 1. *Hecho: 4.4, 5.8, 5.9, 6.4, §1, §7, §8, anexos A y B;
  docx regenerado; notebook exportado a `INFORME/05_integracio.html`.*

## Fase 6 — Informe final y oral

- [x] Completar las 8 secciones del informe final, resumir los requadres didácticos, revisar coherencia de cifras.
  *Hecho: §1 con esquema del sistema; tabla de comparaciones obligatorias (§5.10); oclusiones (§6.5) y propagación de
  errores (§6.6); §7 reescrita (qué funciona, qué no, mejoras apoyadas por los resultados, limitaciones en tres grupos);
  §8 con versiones, semillas, manifest, SHA-256 de los pesos y reproducción por etapa (Colab sin Drive). Los 42
  requadres «Per entendre-ho» pasan al annex C; el estado y la guía de la revisión intermedia, al annex D.
  Coherencia: comprobación automática de las 2.971 cifras del informe contra las salidas de los notebooks y los
  ficheros de `RESULTATS/` y revisión manual de las no encontradas; corregidos los tiempos que cambian entre ejecuciones.
  Valoraciones visuales (etapas 3 y 4) confirmadas en notebooks e informe.*
- [x] Contribuciones de cada miembro, citas de datos, código y modelos.
  *Hecho: §8.5 con marcadores «Alumne 1» / «Alumne 2» por etapa (los sustituirán Aitor y Miquel); §8.6 con dataset
  (CC BY 4.0), Ultralytics YOLO11 (AGPL-3.0), COCO, PyTorch, OpenCV, NumPy, pandas, scikit-learn, SciPy, Matplotlib,
  Pillow, python-docx, Jupyter, artículos de los métodos y Claude (Anthropic) como herramienta de apoyo.*
- [x] Batería de preguntas del annex B revisada para el oral individual.
  *Hecho: annex B ordenado por etapas (B.1 visión de conjunto … B.6 integración), 107 preguntas, con las nuevas sobre
  resolución del detector, NMS, punto de apoyo, filtrado que empeora, húngaro y fuentes de error. Guía aparte de
  2–3 páginas: `INFORME/guia_oral.md` / `.docx`.*
- [x] Cierre: los 5 notebooks locales se ejecutan de principio a fin sin errores (sin reentrenar), exportados a HTML;
  README.md actualizado; `scipy` fijado en `requirements.txt`.
