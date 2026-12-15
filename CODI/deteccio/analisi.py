"""Anàlisi de les deteccions respecte del tauler (etapa 4): dins o fora del quadrilàter de l'etapa 3.

Fem servir les cantonades i la homografia de `RESULTATS/tauler/cantonades_val_test.csv` (etapa 3), que porten un
punt de la foto ORIGINAL a la vista rectificada de 512 x 512 (cada casella fa 64 x 64 px).

Per decidir si una caixa és «dins» del tauler no fem servir el centre de la caixa sinó un **punt de suport**
aproximat: el punt mig del costat de baix, que és on la peça toca el tauler. Amb la perspectiva, el centre d'una peça
alta cau una o dues caselles més amunt que la seva base. (L'etapa 5 definirà el punt de suport definitiu; aquí només
el fem servir per comptar quantes deteccions cauen fora del tauler.)

Un punt és dins si, a la vista rectificada, cau dins del quadrat [−m, 512 + m] amb un marge m de mitja casella
(32 px): així tolerem que la base de les peces de la vora quedi just fora de la quadrícula i petits errors del
quadrilàter. Comprovem el criteri amb les anotacions (totes són peces en joc): quasi totes haurien de quedar dins.
"""
import cv2
import numpy as np
import pandas as pd

from CODI import config
from CODI.tauler.localitzador import MIDA_RECTIFICADA, carregar_cantonades, homografia_de_fila

MARGE_CASELLES = 0.5


def punt_suport(caixes) -> np.ndarray:
    """Punt mig del costat inferior de cada caixa COCO [x, y, w, h] (N x 2)."""
    c = np.asarray(caixes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack([c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3]])


def a_vista_rectificada(punts, H) -> np.ndarray:
    p = np.asarray(punts, dtype=np.float64).reshape(-1, 1, 2)
    if not len(p):
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def posicio_tauler(caixes: pd.DataFrame, cantonades: pd.DataFrame = None,
                   marge_caselles: float = MARGE_CASELLES) -> pd.DataFrame:
    """Afegeix a una taula de caixes (columnes fitxer, x, y, w, h) les coordenades (u, v) del punt de suport a la
    vista rectificada, si és dins del tauler (`dins`) i si la localització de l'etapa 3 estava marcada com a
    fallada (`tauler_fallat`)."""
    cantonades = carregar_cantonades() if cantonades is None else cantonades
    cant = cantonades.set_index("fitxer")
    sortida = caixes.copy()
    caixes_np = caixes[["x", "y", "w", "h"]].to_numpy(dtype=np.float64)
    uv = np.full((len(caixes), 2), np.nan)
    m = marge_caselles * MIDA_RECTIFICADA / 8
    for f, posicions in caixes.groupby("fitxer").indices.items():   # posicions, no etiquetes de l'índex
        uv[posicions] = a_vista_rectificada(punt_suport(caixes_np[posicions]), homografia_de_fila(cant.loc[f]))
    sortida["u"], sortida["v"] = uv[:, 0], uv[:, 1]
    sortida["dins"] = sortida.u.between(-m, MIDA_RECTIFICADA + m) & sortida.v.between(-m, MIDA_RECTIFICADA + m)
    sortida["tauler_fallat"] = sortida.fitxer.map(cant["fallada"]).astype(bool)
    return sortida


def iou_entre_anotacions(anotacions: pd.DataFrame) -> np.ndarray:
    """IoU de totes les parelles d'anotacions de la mateixa imatge (vector amb una entrada per parella).

    Serveix per triar la IoU de la NMS: si dues peces reals se solapen amb IoU > t, una NMS amb llindar t
    esborraria una de les dues deteccions correctes.
    """
    from CODI.deteccio.metriques import iou_matriu
    valors = []
    for _, g in anotacions.groupby("fitxer"):
        if len(g) < 2:
            continue
        iou = iou_matriu(g[["x", "y", "w", "h"]].to_numpy(), g[["x", "y", "w", "h"]].to_numpy())
        valors.append(iou[np.triu_indices(len(g), 1)])
    return np.concatenate(valors) if valors else np.zeros(0)
