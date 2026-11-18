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

# Mida orientativa dels retalls per al classificador (64 o 96, justificar amb validació)
MIDA_RETALL = 96
