"""Filtratge espacial: ens quedem amb les deteccions el punt de suport de les quals cau dins del tauler (etapa 5).

El detector treballa sobre la foto sencera (una màscara del tauler tallaria les peces altes, que sobresurten del
quadrilàter) i, per tant, també pot trobar peces que no són sobre el tauler: les capturades, al costat. El filtre
porta el punt de suport de cada detecció a la vista rectificada amb la homografia de l'etapa 3 i la conserva si cau
dins del quadrat [−m, 512 + m], on m és un marge en caselles (64 px per casella).

Dues decisions, totes dues triades amb validació (notebook 05 §2):
  * el marge m: tolera que el quadrilàter de l'etapa 3 estigui una mica desplaçat o que el punt de suport d'una peça
    de la vora quedi just fora de la quadrícula;
  * què fem quan l'etapa 3 ha marcat la localització com a fallada (`tauler_fallat`): «filtrar» igualment o
    «no_filtrar» (conservar totes les deteccions d'aquella imatge, perquè el quadrilàter no és fiable).
"""
import numpy as np
import pandas as pd

from CODI.deteccio import metriques as me
from CODI.integracio.suport import MIDA_CASELLA

MARGE_FILTRE = 0.75            # caselles; triat amb validació (notebook 05 §2.2)
POLITICA_FALLADA = "no_filtrar"  # tauler marcat com a fallada: no el fem servir per filtrar (notebook 05 §2.2)
POLITIQUES = ("filtrar", "no_filtrar")


def dins_tauler(uv, marge_caselles: float = MARGE_FILTRE) -> np.ndarray:
    """True si el punt (u, v) de la vista rectificada cau dins del tauler ampliat `marge_caselles` per cada costat."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    m = marge_caselles * MIDA_CASELLA
    return ((uv >= -m) & (uv <= 8 * MIDA_CASELLA + m)).all(axis=1)


def conservar(deteccions: pd.DataFrame, marge_caselles: float = MARGE_FILTRE,
              politica: str = POLITICA_FALLADA) -> np.ndarray:
    """Màscara de les deteccions que passen el filtre. `deteccions` ha de tenir u, v i tauler_fallat."""
    if politica not in POLITIQUES:
        raise ValueError(f"Política desconeguda: {politica}")
    dins = dins_tauler(deteccions[["u", "v"]].to_numpy(), marge_caselles)
    if politica == "no_filtrar":
        dins = dins | deteccions.tauler_fallat.to_numpy(dtype=bool)
    return dins


def comparar_filtres(det_emparellades: pd.DataFrame, n_anotacions: int, marges, llindars) -> pd.DataFrame:
    """P, R i F1 del MATEIX detector (mateixes deteccions i mateix emparellament) sense filtre i amb cada combinació
    de marge i política, per a cada llindar de confiança.

    Emparellem una sola vegada, abans de filtrar. Filtrar només treu deteccions: una anotació la parella de la qual
    s'ha filtrat passa a FN. (Si tornéssim a emparellar després de filtrar, una detecció de menys confiança podria
    ocupar aquella anotació; ho comprovem al notebook i no canvia res amb el llindar triat.)"""
    files = []
    for llindar in llindars:
        d = det_emparellades[det_emparellades.conf >= llindar]
        files.append({"llindar": llindar, "marge": np.nan, "politica": "sense filtre",
                      **me.recomptes(d, n_anotacions)})
        for marge in marges:
            for politica in POLITIQUES:
                r = me.recomptes(d[conservar(d, marge, politica)], n_anotacions)
                files.append({"llindar": llindar, "marge": marge, "politica": politica, **r})
    return pd.DataFrame(files)


def efecte_filtre(det_emparellades: pd.DataFrame, conservades: np.ndarray) -> dict:
    """Què treu el filtre: FP eliminats i TP perduts (amb les imatges on passa)."""
    tretes = det_emparellades[~np.asarray(conservades, dtype=bool)]
    return {"tretes": len(tretes), "FP_eliminats": int((~tretes.tp).sum()), "TP_perduts": int(tretes.tp.sum()),
            "imatges_TP_perduts": sorted(tretes[tretes.tp].fitxer.unique())}
