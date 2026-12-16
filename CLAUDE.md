# CLAUDE.md — Proyecto PIV: análisis automático de un tablero de ajedrez

Proyecto de la asignatura PIV (UPC) hecho en pareja por **Aitor Pitarch y Miquel Navarro**. En la evaluación cuentan más
la comprensión, las decisiones justificadas con experimentos y el análisis que los resultados. Todo lo que hagas debe poder
ser explicado por ellos en una prueba oral individual.

## Antes de empezar cualquier tarea

1. Lee [PLAN.md](PLAN.md) y trabaja **solo en la fase que se te indique**. No adelantes trabajo de fases posteriores.
2. Consulta [context.md](context.md) para los requisitos del enunciado (los PDF originales están en `ENUNCIAT/`).
3. Revisa el estado real del notebook de la fase (qué secciones están hechas y qué sale al ejecutarlas).
4. Si una decisión no está clara en el enunciado ni en el plan y cambia el resultado (p. ej. un criterio de evaluación),
   pregunta antes de seguir. Para decisiones menores, elige lo razonable y documéntalo en el notebook y en el informe.

## Entorno (Windows, sin GPU NVIDIA)

- Python 3.12 en `.venv/`; ejecutar siempre con `.venv\Scripts\python`. Kernel Jupyter: **Python (PIV escacs)**.
- PyTorch para CPU (i5-9400, 16 GB RAM). Diseña los experimentos para que quepan en tiempos razonables en CPU
  (recortes cacheados, pocos minutos por época). El detector (fase 4) se entrena en Google Colab.
- Si añades una dependencia, fíjala con versión en `requirements.txt`.
- Para ejecutar un notebook entero y guardar sus salidas:
  `.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace NOTEBOOKS\<nombre>.ipynb`

## Estructura y convenciones

- `NOTEBOOKS/0N_*.ipynb`: un notebook por etapa. Explican y muestran; llaman al código de `CODI/`.
  Celdas markdown en **catalán**, didácticas: qué hacemos, por qué, qué observamos. Cada sección termina con conclusiones.
  Tabla de estado de secciones al principio de cada notebook, siempre actualizada.
- `CODI/`: código reutilizable, un subpaquete por etapa (`dades`, `classificacio`, `tauler`, `deteccio`, `integracio`,
  `utils`, `informe`). Nombres de funciones, variables y docstrings en **catalán**, como el código existente.
  Rutas y constantes en `CODI/config.py` (no hardcodear rutas en notebooks).
- `RESULTATS/particions/manifest.csv`: partición oficial. **Nunca se recalcula**; todo se lee de aquí.
- `RESULTATS/figures/`: figuras para el informe (PNG, 150 dpi, nombres descriptivos en catalán).
- `RESULTATS/models/`: pesos y configuraciones de modelos (no se suben a git).
- `PLAN.md` y `context.md` están en castellano.

## Reglas metodológicas (no negociables)

- **Test solo para la evaluación final** de cada etapa. Cualquier selección (modelo, resolución, umbral, augmentation)
  se hace con validación. Nunca ajustar nada después de mirar test.
- **Recortes siempre desde la imagen original**, después de partir y preservando la relación de aspecto (padding).
- Comprobar dimensiones reales de las imágenes; registrar toda transformación de coordenadas y deshacerla antes de evaluar.
- Semilla `config.LLAVOR` (42) para todo lo aleatorio.
- Cada comparación experimental debe ser controlada: cambiar una sola cosa respecto a la configuración base.
- No inventar números: todo valor del informe sale de una salida real de un notebook.
- `DATASET/` es de solo lectura: no modificar ni borrar ficheros del dataset.

## El informe (obligatorio en cada fase)

- Fuente: `INFORME/informe.md`. Word generado: `INFORME/informe.docx`. **Nunca editar el .docx a mano**; regenerarlo con
  `.venv\Scripts\python -m CODI.informe.generar_informe`.
- Idioma **catalán**, en **primera persona del plural** («hem extret», «hem decidit»), como si lo redactasen Aitor y Miquel.
- Tono **didáctico**: primero qué hemos hecho, después por qué, después qué observamos y qué implica. Cada concepto nuevo
  (homografía, IoU, macro-F1, batch norm…) se explica en un párrafo normal que empieza por el término en negrita («**Homografia.** …»), sin título «Per entendre-ho», sin recuadros ni franjas de color.
- Cada resultado cita su origen: `NOTEBOOKS/0N_….ipynb` §X.Y. Las figuras se insertan con `![peu](RESULTATS/figures/x.png)`.
- Sustituir las marcas `[Pendent · Fase N]` de la fase actual por el contenido real; no dejar marcas de fases ya cerradas.
- Actualizar la tabla «Estat del projecte» y añadir al annex B las preguntas que el profesor podría hacer sobre lo nuevo,
  con la respuesta que daríamos. Añadir al annex A los términos nuevos.
- Markdown admitido por el generador: ver la cabecera de `CODI/informe/generar_informe.py`
  (títulos #–####, listas de un nivel + subnivel con 3 espacios, tablas `|`, `>` explicaciones de concepto (se generan como párrafo normal), imágenes, ``` código, `[[SALT]]`).

## Al terminar una fase

1. Notebook ejecutado de principio a fin con salidas guardadas.
2. Informe actualizado y `informe.docx` regenerado sin errores.
   Exportar también a HTML los notebooks modificados (para consultarlos rápido con resultados):
   `.venv\Scripts\jupyter-nbconvert.exe --to html --output-dir INFORME NOTEBOOKS\<nombre>.ipynb`
3. Casillas de `PLAN.md` marcadas y tabla de estado actualizada.
4. Resumen final breve: qué se ha hecho, resultados clave (con cifras), decisiones tomadas, dudas abiertas y siguiente fase.
5. No hacer commits de git salvo que se pida explícitamente.
