"""Rutes i constants compartides per tots els notebooks i mòduls."""
from pathlib import Path

ARREL = Path(__file__).resolve().parents[1]

DATASET = ARREL / "DATASET" / "train"
ANOTACIONS_COCO = DATASET / "_annotations.coco.json"

RESULTATS = ARREL / "RESULTATS"
PARTICIONS = RESULTATS / "particions"   # manifest CSV/JSON de la partició
MANIFEST = PARTICIONS / "manifest.csv"  # partició oficial: no es recalcula mai
ETIQUETES = PARTICIONS / "etiquetes.json"  # mapatge id COCO -> 0–11 i classe única «peça»
FIGURES = RESULTATS / "figures"         # figures per a l'informe
MODELS = RESULTATS / "models"           # pesos entrenats (no es pugen a git)

LLAVOR = 42

# Particions per grups Gxxx (enunciat: 14 / 3 / 3)
N_GRUPS = {"train": 14, "val": 3, "test": 3}

# Retalls per al classificador (etapa 2). La mida final (64 o 96) es tria amb validació.
RETALLS = RESULTATS / "retalls"         # memòria cau dels retalls (no es puja a git; es regenera)
HISTORIALS = RESULTATS / "historials"   # historials d'entrenament (CSV), sí que es pugen a git
MIDES_RETALL = (64, 96)
MIDA_RETALL = 96
MARGE_RETALL = 0.10                     # marge relatiu afegit a cada costat de la caixa abans de retallar

# Fase 2B: protocol estabilitzat i comparacions controlades (CODI/classificacio/experiments.py)
EXPERIMENTS_MODELS = MODELS / "experiments_2B"          # checkpoints finals i prediccions de val de cada execució
EXPERIMENTS_HISTORIALS = HISTORIALS / "experiments_2B"  # historial per època de cada execució
RESUM_EXPERIMENTS = HISTORIALS / "resum_experiments_2B.csv"  # una fila per execució (configuració × llavor)
LLAVORS_EXPERIMENTS = (LLAVOR, LLAVOR + 1, LLAVOR + 2)   # 42, 43, 44
CLASSIFICADOR_FINAL = MODELS / "classificador_final"    # model final + etiquetes + preprocessament (etapa 5)

# Fase 3: localització del tauler (CODI/tauler/)
TAULER = RESULTATS / "tauler"                                   # sortides de l'etapa 3 (CSV petits, es pugen a git)
VALORACIO_TAULER = TAULER / "valoracio_visual_mostres.csv"      # valoració visual correcte / parcial / incorrecte
CANTONADES_VAL_TEST = TAULER / "cantonades_val_test.csv"        # cantonades + homografia de totes les val i test
