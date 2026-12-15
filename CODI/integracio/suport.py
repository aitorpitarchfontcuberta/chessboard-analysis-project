"""Punt de suport de cada peça: on toca el tauler (etapa 5).

Per saber a quina casella és una peça no podem fer servir el centre de la caixa. La càmera mira el tauler des de dalt
i de biaix: una peça alta «s'aixeca» cap a la part de dalt de la foto, i el centre de la seva caixa cau damunt de la
casella del darrere (o dues més enllà). El que sí que és a la casella és la **base** de la peça.

La base d'una peça és un disc. Vist de biaix, el disc es veu com una el·lipse: el costat de baix de la caixa és el
punt **més proper** a la càmera d'aquesta el·lipse, no el seu centre. El centre del disc (el punt de contacte) queda
per sobre del costat de baix una distància igual al semieix vertical de l'el·lipse, r·sin(θ), on r és el radi de la
base i θ l'angle d'elevació de la càmera. Com que la base és la part més ampla de la peça, r ≈ w / 2, i per tant

    punt de suport = (x + w / 2,  y + h − f · w),    amb f ≈ sin(θ) / 2.

f = 0 és el punt mig del costat de baix (el que vam fer servir a l'etapa 4 per comptar què cau fora del tauler).
El valor de f el triem amb validació (notebook 05 §1): com que les peces es col·loquen al mig de les caselles, el
millor punt és el que, amb les caixes ANOTADES, queda més a prop del centre de la seva casella a la vista rectificada.
"""
import numpy as np
import pandas as pd

from CODI.deteccio.analisi import a_vista_rectificada
from CODI.tauler.localitzador import MIDA_RECTIFICADA, homografia_de_fila

MIDA_CASELLA = MIDA_RECTIFICADA / 8      # 64 px a la vista rectificada
FRACCIO_SUPORT = 0.30                    # triada amb validació (notebook 05 §1.2)


def punt_centre(caixes) -> np.ndarray:
    """Centre de cada caixa COCO [x, y, w, h] (N x 2). Només per comparar."""
    c = np.asarray(caixes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack([c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3] / 2])


def punt_suport(caixes, fraccio: float = FRACCIO_SUPORT) -> np.ndarray:
    """Punt de suport (x + w/2, y + h − fraccio·w) de cada caixa COCO, en píxels de la foto original (N x 2)."""
    c = np.asarray(caixes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack([c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3] - fraccio * c[:, 2]])


def punts_candidat(caixes, candidat) -> np.ndarray:
    """`candidat` = None (centre de la caixa) o la fracció f del punt de suport."""
    return punt_centre(caixes) if candidat is None else punt_suport(caixes, candidat)


def posicions_rectificades(caixes: pd.DataFrame, cantonades: pd.DataFrame, candidat=FRACCIO_SUPORT) -> np.ndarray:
    """(u, v) a la vista rectificada de 512 px del punt de cada caixa (columnes fitxer, x, y, w, h).
    Fem servir la homografia de l'etapa 3 de cada imatge (`cantonades_val_test.csv`)."""
    cant = cantonades.set_index("fitxer")
    c = caixes[["x", "y", "w", "h"]].to_numpy(dtype=np.float64)
    uv = np.full((len(caixes), 2), np.nan)
    for f, pos in caixes.groupby("fitxer").indices.items():   # posicions (no etiquetes de l'índex)
        uv[pos] = a_vista_rectificada(punts_candidat(c[pos], candidat), homografia_de_fila(cant.loc[f]))
    return uv


def casella_mes_propera(uv) -> np.ndarray:
    """(columna, fila) 0–7 de la casella més propera a cada punt (u, v). Dins del tauler és la casella que conté el
    punt; fora, la casella de la vora més propera."""
    return np.clip(np.floor(np.asarray(uv, dtype=np.float64) / MIDA_CASELLA), 0, 7).astype(int)


def desviacio_casella(uv) -> np.ndarray:
    """Desplaçament (du, dv) del punt respecte del centre de la seva casella, en caselles (−0,5 … 0,5 dins)."""
    uv = np.asarray(uv, dtype=np.float64)
    return uv / MIDA_CASELLA - (casella_mes_propera(uv) + 0.5)


def caselles_fora(uv) -> np.ndarray:
    """Quantes caselles queda el punt fora de la quadrícula (0 si és dins)."""
    q = np.asarray(uv, dtype=np.float64) / MIDA_CASELLA
    return np.maximum(np.maximum(-q, q - 8), 0).max(axis=1)


def avaluar_candidats(anotacions: pd.DataFrame, cantonades: pd.DataFrame, candidats: dict) -> pd.DataFrame:
    """Compara punts candidats amb les caixes ANOTADES (totes són peces en joc, cadascuna a una casella diferent).

    Per a cada candidat: desviació mitjana (biaix) i desviació absoluta mitjana respecte del centre de la casella,
    distància mitjana al centre, fracció de peces a més de 0,35 caselles del centre (a prop d'una frontera),
    peces amb el punt fora del tauler i **conflictes**: peces que cauen a una casella on ja n'hi ha una altra
    (en una partida real això és impossible, per tant cada conflicte és un error del punt o del tauler)."""
    files = []
    for nom, candidat in candidats.items():
        uv = posicions_rectificades(anotacions, cantonades, candidat)
        d = desviacio_casella(uv)
        cas = casella_mes_propera(uv)
        clau = pd.Series(cas[:, 1] * 8 + cas[:, 0], index=anotacions.index)
        conflictes = int(sum(len(g) - g.nunique() for _, g in clau.groupby(anotacions.fitxer)))
        files.append({"punt": nom, "biaix_u": d[:, 0].mean(), "biaix_v": d[:, 1].mean(),
                      "desv_abs_u": np.abs(d[:, 0]).mean(), "desv_abs_v": np.abs(d[:, 1]).mean(),
                      "dist_centre": np.hypot(d[:, 0], d[:, 1]).mean(),
                      "frac_lluny_centre": float((np.abs(d) > 0.35).any(axis=1).mean()),
                      "fora_tauler": int((caselles_fora(uv) > 0).sum()), "conflictes": conflictes})
    return pd.DataFrame(files).set_index("punt")
