"""Figures per a la valoració visual (correcte / parcial / incorrecte) de les mostres de 20 imatges.

Per a cada imatge mostrem dues coses:
  - el quadrilàter sobre la foto original (retallada al voltant del tauler perquè es vegi el detall);
  - una vista rectificada ESTESA: el quadrilàter ocupa les 8 × 8 caselles centrals i deixem una casella de marge a
    cada costat. Així es veu si el que queda just a fora és el marc (correcte) o més caselles del tauler (falta una
    fila o columna), i si la quadrícula groga cau sobre les vores de les caselles.
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from CODI import config

CATEGORIES = ["correcte", "parcial", "incorrecte"]
COLORS_CATEGORIA = {"correcte": "tab:green", "parcial": "tab:orange", "incorrecte": "tab:red"}


def vista_estesa(original: np.ndarray, cantonades_orig: np.ndarray, costat_casella: int = 48, marge: int = 1):
    """Vista rectificada de (8 + 2·marge) caselles de costat; l'interior 8 × 8 correspon al quadrilàter."""
    a, b = marge * costat_casella, (8 + marge) * costat_casella
    desti = np.array([[a, a], [b, a], [b, b], [a, b]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(cantonades_orig.astype(np.float32), desti)
    mida = (8 + 2 * marge) * costat_casella
    return cv2.warpPerspective(original, H, (mida, mida), flags=cv2.INTER_AREA)


def dibuixar_quadricula_estesa(eix, costat_casella: int = 48, marge: int = 1, color="yellow", gruix=1.0):
    a = marge * costat_casella
    for k in range(9):
        v = a + k * costat_casella
        eix.plot([v, v], [a, a + 8 * costat_casella], color=color, lw=gruix)
        eix.plot([a, a + 8 * costat_casella], [v, v], color=color, lw=gruix)


def retall_tauler(original: np.ndarray, cantonades_orig: np.ndarray, marge_px: int = 250):
    """Retall de l'original al voltant del quadrilàter. Retorna (retall, desplaçament x, desplaçament y)."""
    x0, y0 = np.maximum(np.floor(cantonades_orig.min(axis=0)) - marge_px, 0).astype(int)
    x1, y1 = np.minimum(np.ceil(cantonades_orig.max(axis=0)) + marge_px,
                        [original.shape[1], original.shape[0]]).astype(int)
    return original[y0:y1, x0:x1], x0, y0


def figura_mostra(mostra: pd.DataFrame, carregar_original, cantonades: dict, titols: dict, tipus: str,
                  files: int = 4, columnes: int = 5, mida=(17, 15.5)):
    """Figura de files × columnes imatges. tipus = 'quadrilater' (original + quadrilàter) o 'rectificada' (vista
    estesa amb la quadrícula). `carregar_original(fila)` retorna la foto original RGB; `cantonades[id]` són les
    cantonades a l'original (o None) i `titols[id]` el text de cada subfigura."""
    fig, eixos = plt.subplots(files, columnes, figsize=mida)
    for eix, (_, f) in zip(eixos.flat, mostra.iterrows()):
        i = f["id_mostra"]
        eix.axis("off")
        eix.set_title(titols.get(i, i), fontsize=9)
        c = cantonades.get(i)
        original = carregar_original(f)
        if c is None:
            eix.imshow(original)
            eix.text(0.5, 0.5, "sense quadrilàter", transform=eix.transAxes, ha="center", color="red")
            continue
        if tipus == "quadrilater":
            retall, x0, y0 = retall_tauler(original, c)
            eix.imshow(retall)
            q = np.vstack([c, c[:1]]) - [x0, y0]
            eix.plot(q[:, 0], q[:, 1], color="red", lw=1.3)
            eix.scatter(*(c[0] - [x0, y0]), color="yellow", edgecolor="black", s=25, zorder=4)
        else:
            eix.imshow(vista_estesa(original, c))
            dibuixar_quadricula_estesa(eix)
    for eix in list(eixos.flat)[len(mostra):]:
        eix.axis("off")
    plt.tight_layout()
    return fig


def recomptes(valoracio: pd.DataFrame, columna: str = "valoracio") -> pd.DataFrame:
    """Taula de recomptes correcte / parcial / incorrecte per mostra i configuració."""
    t = pd.crosstab([valoracio["mostra"], valoracio["configuracio"]], valoracio[columna])
    for c in CATEGORIES:
        if c not in t.columns:
            t[c] = 0
    t = t[CATEGORIES]
    t["total"] = t.sum(axis=1)
    return t


def valoracio_vigent(valoracio: pd.DataFrame) -> pd.Series:
    """La valoració confirmada per Aitor i Miquel si existeix; si no, la proposta."""
    conf = valoracio.get("valoracio_confirmada")
    if conf is None:
        return valoracio["valoracio_proposta"]
    conf = conf.fillna("").astype(str).str.strip()
    return conf.where(conf != "", valoracio["valoracio_proposta"])


def carregar_valoracio(ruta=config.VALORACIO_TAULER) -> pd.DataFrame:
    return pd.read_csv(ruta, dtype={"valoracio_confirmada": "string", "comentari_confirmacio": "string"})
