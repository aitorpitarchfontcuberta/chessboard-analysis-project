"""Mètriques de classificació i classificació dels errors en tipus / color."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from CODI.dades import etiquetes as et

N_TIPUS = 6  # etiquetes 0–5 negres i 6–11 blanques, amb el mateix ordre de tipus


def accuracy(y, pred) -> float:
    return float(np.mean(np.asarray(y) == np.asarray(pred)))


def macro_f1(y, pred) -> float:
    """Mitjana de la F1 de les 12 classes, sense ponderar per freqüència."""
    return float(f1_score(y, pred, labels=list(range(et.N_CLASSES)), average="macro", zero_division=0))


def f1_per_classe(y, pred) -> pd.Series:
    f1 = f1_score(y, pred, labels=list(range(et.N_CLASSES)), average=None, zero_division=0)
    return pd.Series(f1, index=et.ABREVIATURES, name="F1")


def matriu_confusio(y, pred, normalitzar: bool = True) -> pd.DataFrame:
    """Files = classe real, columnes = classe predita. Normalitzada per files (cada fila suma 1 = recall)."""
    m = confusion_matrix(y, pred, labels=list(range(et.N_CLASSES))).astype(float)
    if normalitzar:
        m = m / m.sum(axis=1, keepdims=True).clip(min=1)
    return pd.DataFrame(m, index=et.ABREVIATURES, columns=et.ABREVIATURES)


def tipus_error(y, pred) -> np.ndarray:
    """Per a cada predicció: 'correcte', 'color' (mateix tipus, altre color: etiquetes a ±6),
    'tipus' (mateix color, altre tipus) o 'tipus i color'."""
    y, pred = np.asarray(y), np.asarray(pred)
    mateix_tipus = (y % N_TIPUS) == (pred % N_TIPUS)
    mateix_color = (y // N_TIPUS) == (pred // N_TIPUS)
    return np.select([y == pred, mateix_tipus, mateix_color], ["correcte", "color", "tipus"], "tipus i color")
