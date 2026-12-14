"""Color del tauler après amb imatges de TRAIN (histograma de to i saturació) i retroprojecció.

A l'exploració (notebook 03 §3.1) l'histograma de referència sortia de la mateixa imatge. Aquí l'aprenem una sola
vegada amb imatges de train: per a cada imatge, la regió de referència és l'envolupant convexa dels punts de suport de
les peces anotades (segur que és dins del tauler). Després el podem aplicar a qualsevol imatge de validació o test
sense mirar-ne les anotacions.
"""
import cv2
import numpy as np
import pandas as pd

from CODI import config
from CODI.dades import coordenades as co
from CODI.tauler import localitzacio as lo

BINS_HS = (30, 32)            # to (0–180 a OpenCV) i saturació (0–256)
RANGS_HS = [0, 180, 0, 256]


def histograma_tauler_train(manifest: pd.DataFrame, anotacions: pd.DataFrame, n_per_grup: int = 5,
                            llavor: int = config.LLAVOR, excloure_peces: bool = True) -> tuple:
    """Histograma H-S normalitzat (suma 1) dels píxels de la regió del tauler de `n_per_grup` imatges de cada grup
    de TRAIN triades a l'atzar amb la llavor. Si `excloure_peces`, la regió és l'envolupant menys les caixes de les
    peces (només caselles). Retorna (histograma, llista de fitxers utilitzats)."""
    train = manifest[manifest["particio"] == "train"]
    triades = (train.groupby("grup", group_keys=False)
               .apply(lambda g: g.sample(n=min(n_per_grup, len(g)), random_state=llavor)))
    hist = np.zeros(BINS_HS, np.float64)
    for fitxer in triades["fitxer"]:
        _, red, t = lo.carregar_reduida(config.DATASET / fitxer)
        caixes = anotacions.loc[anotacions["fitxer"] == fitxer, ["x", "y", "w", "h"]].to_numpy()
        dins = lo.mascara_poligon(red.shape, lo.poligon_peces(caixes, t))
        if excloure_peces:   # traiem les caixes de les peces: les blanques són de fusta clara, com la taula
            for x, y, w, h in co.caixes_a_desti(caixes, t):
                dins[int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))] = False
        dins = dins.astype(np.uint8)
        hsv = cv2.cvtColor(red, cv2.COLOR_RGB2HSV)
        hist += cv2.calcHist([hsv], [0, 1], dins, list(BINS_HS), RANGS_HS)
    return hist / hist.sum(), triades["fitxer"].tolist()


def probabilitat_color(imatge_rgb: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """Retroprojecció: per a cada píxel, la freqüència del seu (H, S) dins de l'histograma del tauler, reescalada a
    0–1 respecte al màxim de l'histograma."""
    hsv = cv2.cvtColor(imatge_rgb, cv2.COLOR_RGB2HSV)
    h = (hsv[..., 0].astype(int) * BINS_HS[0]) // 180
    s = (hsv[..., 1].astype(int) * BINS_HS[1]) // 256
    return hist[h, s] / hist.max()


def mascara_color(imatge_rgb: np.ndarray, hist: np.ndarray, llindar: float = 0.02, sigma: float = 2.0) -> np.ndarray:
    """Píxels «amb color de tauler»: retroprojecció suavitzada per sobre d'un llindar (relatiu al màxim)."""
    p = cv2.GaussianBlur(probabilitat_color(imatge_rgb, hist).astype(np.float32), (0, 0), sigma)
    return p > llindar
