# Anàlisi automàtica d'un tauler d'escacs — PIV (UPC)

Requisits de l'enunciat resumits a [context.md](context.md). Pla de treball per fases a [PLAN.md](PLAN.md) i normes per a Claude Code a [CLAUDE.md](CLAUDE.md).

L'informe es redacta a `INFORME/informe.md` i es genera en Word amb `.venv\Scripts\python -m CODI.informe.generar_informe` (sortida: `INFORME/informe.docx`).

## Estructura

```
ENUNCIAT/      Enunciat i diapositives (PDF)
DATASET/       Dataset Roboflow v2 en COCO JSON (no es puja a git)
NOTEBOOKS/     Un notebook per etapa: documentació, experiments i resultats
  01_preparacio_dades.ipynb
  02_classificacio_peces.ipynb
CODI/          Codi Python reutilitzable que importen els notebooks
  config.py      Rutes i constants compartides
  dades/         Lectura COCO, particions, retalls, transformacions de coordenades
  classificacio/ CNN de 12 classes
  utils/         Visualització i utilitats comunes
  informe/       Generador del Word de l'informe a partir del Markdown
INFORME/       informe.md (font) i informe.docx (generat)
RESULTATS/
  particions/    Manifest de la partició (es puja a git)
  figures/       Figures per a l'informe
  historials/    Historials d'entrenament (CSV per època)
  models/        Pesos entrenats, configuració i normalització (no es pugen a git)
  retalls/       Memòria cau dels retalls 64/96 px (no es puja a git; es regenera des del notebook 02)
```

Als notebooks, el codi s'importa així: `from CODI.dades import ...`

## Instal·lació (Windows, CPU)

```powershell
py -3.12 -m venv .venv      # o la ruta a python.exe de Python 3.12
.venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m ipykernel install --user --name piv-escacs --display-name "Python (PIV escacs)"
```

**Error `WinError 1114` en importar torch:** el runtime de Visual C++ del sistema és antic. Sense permisos d'administrador,
copieu les DLL del paquet `msvc-runtime` a la carpeta de torch (cal repetir-ho si es reinstal·la torch):

```powershell
Copy-Item .venv\*.dll, .venv\Scripts\*.dll .venv\Lib\site-packages\torch\lib\ -Force
```

Obriu els notebooks amb VS Code (kernel **Python (PIV escacs)**) o amb `.venv\Scripts\jupyter lab`.

## Recursos de càlcul

L'equip no té GPU NVIDIA. La CNN de retalls (64–96 px) es pot entrenar a CPU; per al detector (etapa 4)
es recomana Google Colab amb GPU, fent servir el mateix codi de `CODI/` i el mateix manifest de particions.
