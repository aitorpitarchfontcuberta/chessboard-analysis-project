"""Extracció de retalls de peces des de la imatge ORIGINAL i memòria cau (cache) a disc.

Procediment per a cada caixa [x, y, w, h] (en píxels de l'original):
  1. Ampliem la caixa un marge relatiu `marge` per cada costat (0,10 = un 10 % de w a esquerra i dreta i
     un 10 % de h a dalt i a baix). Si la caixa ampliada surt de la foto, la part de fora s'omple de gris.
  2. Retallem aquesta regió de la foto original (mai d'una còpia reduïda).
  3. Completem el retall amb marges grisos fins a fer-lo quadrat i el reduïm a `mida` x `mida` amb
     INTER_AREA. Els passos 3 són exactament `coordenades.redimensionar_amb_padding`, de manera que es
     conserva la relació d'aspecte de la peça.

La funció `retallar` accepta qualsevol caixa, així que l'etapa 5 la reutilitzarà amb les caixes del detector.
"""
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from CODI import config
from CODI.dades import coordenades as co


def llegir_imatge_rgb(ruta: Path) -> np.ndarray:
    """Llegeix una foto a resolució completa en RGB (OpenCV la retorna en BGR)."""
    imatge = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if imatge is None:
        raise FileNotFoundError(ruta)
    return cv2.cvtColor(imatge, cv2.COLOR_BGR2RGB)


def regio_amb_marge(caixa, marge: float) -> tuple:
    """Caixa COCO [x, y, w, h] -> regió (x0, y0, x1, y1) en píxels enters, ampliada `marge` per cada costat.

    Arrodonim cap a fora (floor a l'esquerra/dalt, ceil a la dreta/baix) perquè la peça no perdi cap píxel.
    """
    x, y, w, h = map(float, caixa)
    return (math.floor(x - marge * w), math.floor(y - marge * h),
            math.ceil(x + w + marge * w), math.ceil(y + h + marge * h))


def retallar(imatge: np.ndarray, caixa, mida: int, marge: float = config.MARGE_RETALL,
             color_marge=co.COLOR_MARGE) -> np.ndarray:
    """Retall quadrat `mida` x `mida` d'una caixa qualsevol (anotada o predita) sobre la imatge ORIGINAL."""
    alcada, amplada = imatge.shape[:2]
    x0, y0, x1, y1 = regio_amb_marge(caixa, marge)
    # Part de la regió que cau dins la foto
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, amplada), min(y1, alcada)
    if cx1 <= cx0 or cy1 <= cy0:
        raise ValueError(f"La caixa {caixa} és fora de la imatge")
    regio = imatge[cy0:cy1, cx0:cx1]
    # Si la regió sortia de la foto, completem amb gris perquè la peça quedi on toca dins el retall
    if (cx0, cy0, cx1, cy1) != (x0, y0, x1, y1):
        regio = cv2.copyMakeBorder(regio, cy0 - y0, y1 - cy1, cx0 - x0, x1 - cx1,
                                   cv2.BORDER_CONSTANT, value=color_marge)
    retall, _ = co.redimensionar_amb_padding(regio, mida, mida, color_marge=color_marge)
    return retall


# ------------------------------------------------------------------ memòria cau a disc

def ruta_index(particio: str, carpeta: Path = config.RETALLS) -> Path:
    return Path(carpeta) / f"index_{particio}.csv"


def ruta_retalls(particio: str, mida: int, carpeta: Path = config.RETALLS) -> Path:
    return Path(carpeta) / f"{mida}px" / f"{particio}.npy"


def _retalls_imatge(ruta: Path, caixes: np.ndarray, mides, marge: float) -> dict:
    """Llegeix UNA foto i en retorna els retalls de totes les seves caixes a cada mida."""
    imatge = llegir_imatge_rgb(ruta)
    return {m: np.stack([retallar(imatge, c, m, marge) for c in caixes]) for m in mides}


def generar_retalls(anotacions: pd.DataFrame, mides=config.MIDES_RETALL, marge: float = config.MARGE_RETALL,
                    carpeta: Path = config.RETALLS, n_processos: int = 4) -> None:
    """Genera i desa els retalls de totes les caixes, separats per partició.

    `anotacions` ha de tenir les columnes ann_id, image_id, fitxer, grup, particio, etiqueta, abreviatura,
    x, y, w, h. Per a cada partició es desa:
      - index_<particio>.csv: una fila per retall (la fila k de l'índex és el retall k dels arrays);
      - <mida>px/<particio>.npy: array uint8 N x mida x mida x 3 (RGB).
    Cada foto es llegeix una sola vegada i se'n treuen tots els retalls a totes les mides.
    """
    from joblib import Parallel, delayed

    carpeta = Path(carpeta)
    for particio, a_part in anotacions.groupby("particio"):
        a_part = a_part.sort_values(["fitxer", "ann_id"]).reset_index(drop=True)
        per_imatge = [(f, g[["x", "y", "w", "h"]].to_numpy()) for f, g in a_part.groupby("fitxer", sort=True)]
        resultats = Parallel(n_jobs=n_processos)(
            delayed(_retalls_imatge)(config.DATASET / f, caixes, mides, marge) for f, caixes in per_imatge)
        for m in mides:
            ruta = ruta_retalls(particio, m, carpeta)
            ruta.parent.mkdir(parents=True, exist_ok=True)
            np.save(ruta, np.concatenate([r[m] for r in resultats]))
        columnes = ["ann_id", "image_id", "fitxer", "grup", "particio", "etiqueta", "abreviatura", "x", "y", "w", "h"]
        index = a_part[columnes].copy()
        index.insert(0, "idx", np.arange(len(index)))
        index["marge"] = marge
        index.to_csv(ruta_index(particio, carpeta), index=False)


def retalls_existeixen(mides=config.MIDES_RETALL, carpeta: Path = config.RETALLS) -> bool:
    return all(ruta_index(p, carpeta).exists() and all(ruta_retalls(p, m, carpeta).exists() for m in mides)
               for p in ["train", "val", "test"])


def carregar_retalls(particio: str, mida: int, carpeta: Path = config.RETALLS):
    """Retorna (array de retalls N x mida x mida x 3, índex). L'array es llegeix en memòria (mmap) sense copiar-lo."""
    index = pd.read_csv(ruta_index(particio, carpeta))
    retalls = np.load(ruta_retalls(particio, mida, carpeta), mmap_mode="r")
    if len(retalls) != len(index):
        raise ValueError(f"Índex ({len(index)}) i retalls ({len(retalls)}) de {particio} no coincideixen")
    return retalls, index


# ------------------------------------------------------------------ anàlisi del marge

def solapament_amb_altres(caixes: np.ndarray, marge: float) -> np.ndarray:
    """Per a cada caixa d'una imatge, fracció de la seva regió ampliada coberta per ALTRES caixes anotades.

    Mesura quanta «peça veïna» entra al retall en augmentar el marge (la unió de veïnes s'aproxima amb una
    màscara de píxels a resolució 1/4, suficient per a una estimació).
    """
    esc = 4
    resultat = np.zeros(len(caixes))
    for i, c in enumerate(caixes):
        x0, y0, x1, y1 = regio_amb_marge(c, marge)
        mascara = np.zeros(((y1 - y0) // esc + 1, (x1 - x0) // esc + 1), dtype=bool)
        for j, (x, y, w, h) in enumerate(caixes):
            if j == i:
                continue
            a0, b0 = max(x, x0), max(y, y0)
            a1, b1 = min(x + w, x1), min(y + h, y1)
            if a1 > a0 and b1 > b0:
                mascara[int((b0 - y0) // esc):int(math.ceil((b1 - y0) / esc)),
                        int((a0 - x0) // esc):int(math.ceil((a1 - x0) / esc))] = True
        resultat[i] = mascara.mean()
    return resultat
