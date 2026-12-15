# Anàlisi automàtica d'un tauler d'escacs — PIV (UPC)

A partir d'una foto d'una partida, el sistema localitza el tauler, detecta i classifica les peces i reconstrueix la
posició en una matriu 8 × 8. Té cinc etapes:

1. Preparació de les dades i partició per grups.
2. Classificador CNN de 12 classes sobre retalls.
3. Localització del tauler amb processat clàssic i homografia.
4. Detector YOLO11s d'una sola classe.
5. Integració: punt de suport, filtratge, classificació i assignació de caselles.

Resultat final a test: el sistema complet (detecció + classe) té **P 0,9835, R 0,9820 i F1 0,9828**.

- Informe final: [INFORME/informe.md](INFORME/informe.md), generat en Word a `INFORME/informe.docx`.
- Guia per a l'oral: [INFORME/guia_oral.md](INFORME/guia_oral.md).
- Requisits de l'enunciat: [context.md](context.md).
- Pla per fases: [PLAN.md](PLAN.md).
- Normes per a Claude Code: [CLAUDE.md](CLAUDE.md).

## Estructura

```
ENUNCIAT/      Enunciat i diapositives (PDF)
DATASET/       Dataset Roboflow v2 en COCO JSON (només lectura; no es puja a git)
NOTEBOOKS/     Un notebook per etapa: explicació, experiments i resultats (markdown en català)
  01_preparacio_dades.ipynb      Etapa 1: exploració, partició per grups (manifest), coordenades
  02_classificacio_peces.ipynb   Etapa 2: retalls, CNN base, modificacions controlades, test
  03_localitzacio_tauler.ipynb   Etapa 3: configuració inicial, variant (semblança amb un damer), test
  04_deteccio_colab.ipynb        Etapa 4: entrenament del detector a Google Colab (GPU)
  04_deteccio_peces.ipynb        Etapa 4: inferència en local, tria de llindar i NMS, test, capturades
  05_integracio.ipynb            Etapa 5: punt de suport, filtratge, CNN sobre deteccions, sistema, caselles
CODI/          Codi reutilitzable que importen els notebooks (noms i docstrings en català)
  config.py        Rutes, constants i llavor (LLAVOR = 42)
  dades/           Lectura COCO, etiquetes, particions, transformacions de coordenades
  classificacio/   Retalls, dataset, model, entrenament, experiments (CLI), mètriques, classificador final
  tauler/          Color, localització (Canny + Hough), variant, perfils i Fourier, mostres, valoració, localitzador
  deteccio/        Exportació YOLO, inferència i retorn a l'original, mètriques, anàlisi i figures
  integracio/      Punt de suport, filtratge, sistema, caselles (hongarès), integrar.py (analitzar_tauler)
  utils/           Visualització comuna
  informe/         Generador de Word a partir del Markdown
INFORME/       informe.md / informe.docx, guia_oral.md / guia_oral.docx, notebooks exportats en HTML
RESULTATS/
  particions/      manifest.csv (partició oficial, no es recalcula mai), etiquetes, mostres del tauler
  figures/         Figures de l'informe (PNG, 150 dpi)
  historials/      Historials d'entrenament de la CNN i experiments de la fase 2B
  models/          Pesos i configuració del classificador (no es pugen a git)
  retalls/         Memòria cau dels retalls de 64/96 px (no es puja a git; es regenera)
  tauler/          Cantonades de val i test, valoració visual confirmada
  deteccio/        Pesos i resums de l'entrenament a Colab, deteccions de val i test, recompte de capturades
  integracio/      Classificació de les deteccions, peces amb casella, resultats del sistema
```

Als notebooks, el codi s'importa així: `from CODI.dades import ...`

## Instal·lació (Windows, CPU)

```powershell
py -3.12 -m venv .venv      # o la ruta a python.exe de Python 3.12
.venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m ipykernel install --user --name piv-escacs --display-name "Python (PIV escacs)"
```

Si apareix l'error `WinError 1114` en importar torch, el runtime de Visual C++ del sistema és antic. Sense permisos
d'administrador, copieu les DLL del paquet `msvc-runtime` a la carpeta de torch (cal repetir-ho si es reinstal·la torch):

```powershell
Copy-Item .venv\*.dll, .venv\Scripts\*.dll .venv\Lib\site-packages\torch\lib\ -Force
```

Obriu els notebooks amb VS Code (kernel **Python (PIV escacs)**) o amb `.venv\Scripts\jupyter lab`. El dataset s'ha de
descarregar de Roboflow (versió 2, format COCO JSON) a `DATASET/`.

## Pesos que no són a git

Els pesos no es pugen al repositori (`.gitignore`). Cal tenir-los al seu lloc per executar les etapes 2, 4 i 5 sense
tornar a entrenar. Les empremtes SHA-256 són a la secció 8.3 de l'informe.

- `RESULTATS/models/classificador_final/model.pt`: CNN final. Es reentrena al notebook 02 amb `FORCAR_ENTRENAMENT = True`.
- `RESULTATS/deteccio/entrenament/best.pt`: detector ajustat a Colab.
- `yolo11s.pt`: pesos preentrenats a COCO. Ultralytics els descarrega sol.

## Com es reprodueix cada etapa

Cada notebook s'executa de principi a fi, i amb les sortides desades, amb:

```powershell
.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace NOTEBOOKS\<nom>.ipynb
```

Per defecte, el que és lent es llegeix de `RESULTATS/` i no es torna a calcular.

| Etapa | Notebook | Què reutilitza | Com tornar-ho a calcular |
|---|---|---|---|
| 1 · Dades | `01_preparacio_dades` | `RESULTATS/particions/manifest.csv` | No es recalcula mai |
| 2 · Classificació | `02_classificacio_peces` | Retalls, historials i models | `FORCAR_ENTRENAMENT = True`. Experiments 2B: `python -m CODI.classificacio.experiments base_64 lrconst_64 aug_64 aug_esborrat_64 pesos_64 base_96 --llavors 42 43` |
| 3 · Localització | `03_localitzacio_tauler` | `RESULTATS/tauler/cantonades_val_test.csv` | `FORCAR_LOCALITZACIO = True` (≈ 10–20 min) |
| 4 · Detecció | `04_deteccio_colab` (Colab) + `04_deteccio_peces` | `RESULTATS/deteccio/entrenament/`, `deteccions/` | Vegeu més avall; esborrar `RESULTATS/deteccio/deteccions/` per tornar a inferir |
| 5 · Integració | `05_integracio` | `RESULTATS/integracio/classificacio_deteccions.csv` | Esborrar-lo |

**Detector a Google Colab, sense Google Drive.** El notebook treballa al disc local de Colab, perquè Drive no muntava.

1. En local, `.venv\Scripts\python -m CODI.deteccio.exportar_yolo` crea `RESULTATS/deteccio/yolo_peces.zip`, amb train i val a 1024 px. Test no hi és.
2. A Colab (GPU T4), obriu `NOTEBOOKS/04_deteccio_colab.ipynb` i pugeu-hi el zip des del navegador.
3. Executeu el notebook: instal·la `ultralytics==8.4.239`, descarrega `yolo11s.pt` i n'apunta el SHA-256, i entrena amb llavor 42 (uns 28 min).
4. Descarregueu el zip de resultats i desempaqueteu-lo a `RESULTATS/deteccio/entrenament/`.

**Fer servir el sistema amb una foto nova:**

```python
from CODI.integracio.integrar import analitzar_tauler
matriu, figura = analitzar_tauler("ruta/a/la/foto.jpg")   # matriu 8 × 8 (abreviatures, «·» buida) i figura
# amb retornar_detall=True també retorna el detall: peces, caselles dubtoses i avisos
```

La primera crida triga uns 8 s, perquè carrega els models. Després triga ≈ 1,2 s per imatge en CPU.

## Informe, guia de l'oral i exportació HTML

```powershell
.venv\Scripts\python -m CODI.informe.generar_informe                                              # INFORME/informe.docx
.venv\Scripts\python -m CODI.informe.generar_informe INFORME/guia_oral.md INFORME/guia_oral.docx  # guia de l'oral
.venv\Scripts\jupyter-nbconvert.exe --to html --output-dir INFORME NOTEBOOKS\<nom>.ipynb
```

No editeu mai els `.docx` a mà: es regeneren des del Markdown.

## Recursos de càlcul

L'equip no té GPU NVIDIA. La CNN i tota l'avaluació s'executen a CPU (i5-9400, 16 GB). El detector s'ha entrenat a
Google Colab (T4), amb el mateix codi de `CODI/` i el mateix manifest.
