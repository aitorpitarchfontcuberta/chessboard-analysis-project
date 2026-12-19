# Anàlisi automàtica d'un tauler d'escacs

> **In English.** From a single photo of a chess game, this system locates the board with classical image processing
> (Canny, Hough and a homography), detects the pieces with a fine-tuned YOLO11s, classifies each one into 12 classes
> with a small CNN trained from scratch, and rebuilds the position as an 8 × 8 matrix. On the held-out test set the
> full system reaches F1 0.9828 (piece found and type + colour correct). Course project for Image and Video
> Processing (PIV), ETSETB · UPC; code and documentation are in Catalan.

Projecte de l'assignatura Processament d'Imatge i Vídeo (PIV) de l'ETSETB (UPC), curs 2026-2027. A partir d'una foto
d'una partida, el sistema localitza el tauler, detecta i classifica les peces i reconstrueix la posició en una matriu
8 × 8 (per a cada casella, buida o quina de les 12 peces hi ha).

![Foto d'entrada amb el tauler i les deteccions, vista rectificada i matriu 8 × 8 predita](exemples/resultat_G099_IMG059.jpg)

*Sortida de la demostració per a una foto de test: quadrilàter del tauler (blau) i deteccions amb la classe predita,
vista rectificada amb el punt de suport de cada peça, i matriu 8 × 8 (en taronja, les caselles dubtoses).*

## Resultats a test

Totes les decisions s'han pres amb validació; test s'ha avaluat una sola vegada per component (304 imatges, 7.237
peces, de 3 sessions de captura que no apareixen ni a entrenament ni a validació).

| Component | Mètrica | Test |
|---|---|---|
| Classificador CNN (retalls anotats) | Accuracy · macro-F1 | 0,9842 · 0,9751 |
| Localització del tauler (20 imatges valorades a ull) | Correctes · parcials · incorrectes | 18 · 1 · 1 |
| Detector YOLO11s (una classe, IoU ≥ 0,5) | P · R · F1 | 0,9993 · 0,9999 · 0,9996 |
| Detector amb filtratge espacial | P · R · F1 | 0,9994 · 0,9979 · 0,9987 |
| CNN sobre les deteccions | Accuracy · macro-F1 | 0,9841 · 0,9733 |
| **Sistema complet** (peça trobada i tipus + color correctes) | P · R · F1 | **0,9835 · 0,9820 · 0,9828** |
| Precisió per casella (respecte de la matriu construïda amb les anotacions) | Caselles correctes | 99,35 % (buides 99,96 %, ocupades 98,32 %) |
| Matrius 8 × 8 idèntiques a la de referència | Imatges | 73,7 % |

El dataset no anota les caselles: les dues últimes files comparen amb una matriu de referència feta amb les caixes i
classes anotades i el mateix tauler, i per això no veuen els errors de localització del tauler. L'anàlisi completa és
a l'[informe d'entrega](INFORME/informe_AitorPitarch_MiquelNavarro.pdf).

## Com funciona

1. **Dades.** Dataset COCO de 2.077 fotos; partició per grups de captura (14 / 3 / 3 grups) perquè les fotos gairebé
   idèntiques d'una mateixa sessió no quedin repartides entre entrenament i test.
2. **Classificació.** Retalls de 64 px de la foto original (marge del 10 %, completats fins a quadrat) i una CNN de
   99.228 paràmetres entrenada des de zero, amb taxa d'aprenentatge en cosinus.
3. **Localització del tauler.** Canny + Hough sobre una còpia de 640 px, sèries de 9 línies, tria del quadrilàter per
   semblança amb un damer ideal i homografia cap a una vista rectificada de 512 × 512 px.
4. **Detecció.** YOLO11s preentrenat a COCO i ajustat amb una sola classe («peça») a 1024 px, amb la NMS (0,6) i el
   llindar de confiança (0,37) triats amb validació.
5. **Integració.** Punt de suport a la base de cada caixa, portat a la vista rectificada; filtratge de les deteccions
   de fora del tauler; classificació de les conservades; assignació a caselles (algorisme hongarès per als
   conflictes) i marques de casella dubtosa.

## Estructura del repositori

```
CODI/            Codi reutilitzable (noms i docstrings en català)
  config.py        Rutes, constants i llavor (42)
  dades/           Lectura COCO, etiquetes, particions i transformacions de coordenades
  classificacio/   Retalls, CNN, entrenament, experiments i classificador final
  tauler/          Localització i rectificació del tauler
  deteccio/        Exportació YOLO, inferència, mètriques i anàlisi del detector
  integracio/      Punt de suport, filtratge, caselles, sistema complet i demostració (analitzar_tauler.py)
  utils/           Visualització comuna
  informe/         Generador de Word / PDF a partir de Markdown
NOTEBOOKS/       Un notebook per etapa, amb les explicacions, els experiments i les sortides desades
RESULTATS/
  particions/      Partició oficial (manifest.csv) i mostres fixades per a la valoració visual
  models/          Classificador final (model.pt + classificador.json: arquitectura, etiquetes, normalització)
  deteccio/        Entrenament del detector (best.pt i registres de Colab), configuració triada i deteccions
  tauler/          Cantonades de validació i test i valoració visual
  integracio/      Paràmetres finals de la integració i resultats del sistema
  historials/      Historials d'entrenament de la CNN
  figures/         Figures dels notebooks i de l'informe
INFORME/         Informe d'entrega (Markdown, Word i PDF) i notebooks exportats en HTML (INFORME/notebooks/)
PRESENTACIO/     Diapositives de la presentació
exemples/        Tres fotos de test per provar la demostració
ENUNCIAT/        Enunciat de l'assignatura
```

## Instal·lació (CPU)

Cal Python 3.12. Tot el projecte funciona en CPU; no cal GPU.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

Si `import torch` falla amb `WinError 1114`, el runtime de Visual C++ del sistema és antic. Sense permisos
d'administrador, copieu les DLL del paquet `msvc-runtime` a la carpeta de torch:
`Copy-Item .venv\*.dll, .venv\Scripts\*.dll .venv\Lib\site-packages\torch\lib\ -Force`.

**Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
```

**macOS** (les rodes de PyPI ja són de CPU)

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1
.venv/bin/python -m pip install -r requirements.txt
```

A Linux i macOS, substituïu `.venv\Scripts\python` per `.venv/bin/python` a les ordres d'aquest document.

## Demostració

Els pesos del detector i del classificador són al repositori, i la demostració no necessita el dataset:

```powershell
.venv\Scripts\python -m CODI.integracio.analitzar_tauler exemples\G099_IMG059.jpg --sortida G099_IMG059_analisi.png
```

Imprimeix la matriu 8 × 8 (`·` buida, `?` dubtosa, abreviatures com `TB` torre blanca o `PN` peó negre), els avisos
sobre la fiabilitat del resultat i desa la figura. Si no s'indica `--sortida`, la figura es desa com a
`<nom de la foto>_analisi.png` al directori actual. Hi ha tres fotos de prova a [`exemples/`](exemples/), amb 13, 22 i
32 peces. La primera execució triga uns segons a carregar els models; després, uns 1–1,5 s per foto en CPU.

Files i columnes segueixen la vista rectificada (la cantonada del tauler amb x + y més petita a la foto queda a dalt a
l'esquerra); el sistema no identifica el costat de les blanques. Des de Python:

```python
from CODI.integracio.integrar import analitzar_tauler
matriu, figura = analitzar_tauler("exemples/G099_IMG059.jpg")
```

## Dataset

Fem servir *New Dataset*, versió 2, de Roboflow Universe:
https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2 (llicència CC BY 4.0). No es distribueix amb
el repositori.

1. Obriu l'enllaç i trieu **Download Dataset** amb el format **COCO** (Roboflow pot demanar un compte gratuït).
2. Descomprimiu el zip a la carpeta `DATASET/` de l'arrel del projecte, de manera que quedi
   `DATASET/train/_annotations.coco.json` amb les 2.077 imatges a `DATASET/train/`.

Els noms de fitxer han de ser els de l'exportació de Roboflow: la partició oficial
(`RESULTATS/particions/manifest.csv`) s'hi refereix per nom.

## Reproduir cada etapa

Els notebooks són a `NOTEBOOKS/` i tenen les sortides desades, de manera que es poden llegir sense executar-los
(també exportats en HTML a [`INFORME/notebooks/`](INFORME/notebooks/); descarregueu-los i obriu-los al navegador).
Per executar-los cal el dataset. Registreu el nucli de Jupyter i obriu-los amb JupyterLab o VS Code:

```powershell
.venv\Scripts\python -m ipykernel install --user --name piv-escacs --display-name "Python (PIV escacs)"
.venv\Scripts\jupyter lab
```

Per executar-ne un de principi a fi desant-ne les sortides:
`.venv\Scripts\jupyter-nbconvert --to notebook --execute --inplace NOTEBOOKS\<nom>.ipynb`. Per defecte, el que és lent
es llegeix dels resultats desats a `RESULTATS/` i no es torna a calcular.

| Etapa | Notebook | Per tornar-ho a calcular |
|---|---|---|
| 1 · Dades | `01_preparacio_dades` | La partició (`manifest.csv`) no es recalcula mai |
| 2 · Classificació | `02_classificacio_peces` | `FORCAR_ENTRENAMENT = True` al notebook. Experiments controlats: `python -m CODI.classificacio.experiments base_64 lrconst_64 aug_64 aug_esborrat_64 pesos_64 base_96 --llavors 42 43` |
| 3 · Localització | `03_localitzacio_tauler` | `FORCAR_LOCALITZACIO = True` (≈ 10–20 min) |
| 4 · Detecció | `04_deteccio_colab` (Google Colab) i `04_deteccio_peces` (local) | Entrenament a Colab (vegeu més avall); esborrar `RESULTATS/deteccio/deteccions/` per tornar a inferir |
| 5 · Integració | `05_integracio` | Esborrar `RESULTATS/integracio/classificacio_deteccions.csv` |

**El detector es va entrenar a Google Colab** (GPU T4, uns 28 min), perquè no teníem GPU local:

1. En local, `python -m CODI.deteccio.exportar_yolo` crea `RESULTATS/deteccio/yolo_peces.zip` amb train i val a
   1024 px (test no s'hi inclou).
2. A Colab, obriu `NOTEBOOKS/04_deteccio_colab.ipynb` i pugeu-hi el zip. El notebook instal·la
   `ultralytics==8.4.239`, descarrega els pesos preentrenats `yolo11s.pt` i entrena amb llavor 42.
3. Descarregueu el zip de resultats i descomprimiu-lo a `RESULTATS/deteccio/entrenament/`.

## Documents

- [Informe d'entrega (PDF)](INFORME/informe_AitorPitarch_MiquelNavarro.pdf), també en
  [Word](INFORME/informe_AitorPitarch_MiquelNavarro.docx).
- [Diapositives de la presentació](PRESENTACIO/presentacio_PIV.pptx).
- Notebooks exportats en HTML, amb totes les sortides: [01 · dades](INFORME/notebooks/01_preparacio_dades.html),
  [02 · classificació](INFORME/notebooks/02_classificacio_peces.html),
  [03 · tauler](INFORME/notebooks/03_localitzacio_tauler.html),
  [04 · detector a Colab](INFORME/notebooks/04_deteccio_colab.html),
  [04 · detecció](INFORME/notebooks/04_deteccio_peces.html) i
  [05 · integració](INFORME/notebooks/05_integracio.html).

## Autors

Aitor Pitarch i Miquel Navarro, ETSETB · Universitat Politècnica de Catalunya.

Hem fet servir Claude (Anthropic), a través de Claude Code, com a eina de suport per escriure i revisar codi i
redactar esborranys; les decisions, l'avaluació i la interpretació dels resultats són nostres.

## Crèdits i llicències

- **El nostre codi** es distribueix amb la llicència MIT (vegeu [LICENSE](LICENSE)).
- **Detector.** Fem servir [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLO11, versió 8.4.239), que
  té llicència **AGPL-3.0**, i els seus pesos YOLO11s preentrenats a COCO. Els pesos ajustats
  (`RESULTATS/deteccio/entrenament/best.pt`) en són una obra derivada, i qualsevol ús o redistribució del detector i
  del codi que en depèn s'ha d'ajustar als termes de l'AGPL-3.0 d'Ultralytics.
- **Dataset.** *New Dataset* v2, Roboflow Universe (`test-t6dds/new-dataset-lv9sg`), llicència
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Les fotos d'[`exemples/`](exemples/) en provenen sense
  modificar (vegeu-ne l'atribució al README de la carpeta).
- **Biblioteques:** PyTorch, OpenCV, NumPy, pandas, scikit-learn, SciPy, Matplotlib, Pillow, python-docx i Jupyter.
- **Mètodes:** Canny (1986), transformada de Hough (Duda i Hart, 1972), algorisme hongarès (Kuhn, 1955).
- L'enunciat d'`ENUNCIAT/` és material de l'assignatura i no queda cobert per la llicència MIT.
