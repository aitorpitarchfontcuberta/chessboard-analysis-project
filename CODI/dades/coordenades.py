"""Redimensionat amb marges (padding) i transformació de coordenades entre la imatge original i la reduïda.

Idea: per passar una imatge W x H a una mida de destí W' x H' sense deformar-la, l'escalem pel mateix factor
en els dos eixos (el que la fa cabre sencera) i omplim la resta amb marges. Si la imatge escalada fa nw x nh:

    sx = nw / W,  sy = nh / H              (gairebé iguals; difereixen només per l'arrodoniment a píxels)
    px = (W' - nw) // 2,  py = (H' - nh) // 2   (marge a l'esquerra i a dalt)

Una caixa COCO [x, y, w, h] de l'original passa a la imatge de destí com
    [sx·x + px,  sy·y + py,  sx·w,  sy·h]
i el camí de tornada (p. ex. per a les prediccions d'un model) és l'invers exacte:
    [(x' - px) / sx,  (y' - py) / sy,  w' / sx,  h' / sy]

Tota la informació necessària per anar i tornar es guarda en un objecte `Transformacio`, que cal conservar
al costat de la imatge reduïda («registrar les transformacions», com demana l'enunciat).
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

COLOR_MARGE = (114, 114, 114)  # gris neutre, el valor habitual dels detectors tipus YOLO
ETIQUETA_EXIF_ORIENTACIO = 0x0112  # 274: 1 = normal; 3, 6, 8 = cal girar 180°, 90° o 270°


def info_imatge(ruta: Path) -> dict:
    """Mida real (llegida del fitxer, no del JSON), mode de color i etiquetes EXIF d'una imatge.

    Només llegeix la capçalera del JPEG, de manera que és ràpid fins i tot per a fotos de 3.000 px.
    """
    with Image.open(ruta) as im:
        exif = im.getexif()
        return {
            "amplada_real": im.size[0], "alcada_real": im.size[1],
            "mode": im.mode, "format": im.format,
            "n_etiquetes_exif": len(exif),
            "orientacio_exif": exif.get(ETIQUETA_EXIF_ORIENTACIO),
        }


@dataclass(frozen=True)
class Transformacio:
    """Paràmetres d'un redimensionat amb marges, suficients per anar i tornar entre sistemes de coordenades."""
    amplada_orig: int
    alcada_orig: int
    amplada_dest: int
    alcada_dest: int
    sx: float     # factor d'escala horitzontal
    sy: float     # factor d'escala vertical
    px: int       # marge a l'esquerra (píxels de destí)
    py: int       # marge a dalt (píxels de destí)

    def a_diccionari(self) -> dict:
        return asdict(self)


def calcular_transformacio(amplada: int, alcada: int, amplada_dest: int, alcada_dest: int) -> Transformacio:
    """Calcula l'escala i els marges per encabir una imatge amplada x alcada dins amplada_dest x alcada_dest
    conservant la relació d'aspecte."""
    escala = min(amplada_dest / amplada, alcada_dest / alcada)
    nw = min(amplada_dest, max(1, round(amplada * escala)))
    nh = min(alcada_dest, max(1, round(alcada * escala)))
    return Transformacio(
        amplada_orig=int(amplada), alcada_orig=int(alcada),
        amplada_dest=int(amplada_dest), alcada_dest=int(alcada_dest),
        sx=float(nw / amplada), sy=float(nh / alcada),
        px=int((amplada_dest - nw) // 2), py=int((alcada_dest - nh) // 2),
    )


def redimensionar_amb_padding(imatge: np.ndarray, amplada_dest: int, alcada_dest: int = None,
                              color_marge=COLOR_MARGE):
    """Redimensiona una imatge (H x W x C o H x W) a amplada_dest x alcada_dest sense deformar-la.

    Si no es dona alcada_dest, el destí és quadrat. Retorna (imatge_dest, transformacio).
    Fem servir INTER_AREA perquè és el mètode recomanat per reduir: fa la mitjana dels píxels que cauen
    dins de cada píxel nou i evita l'aliasing.
    """
    alcada_dest = amplada_dest if alcada_dest is None else alcada_dest
    alcada, amplada = imatge.shape[:2]
    t = calcular_transformacio(amplada, alcada, amplada_dest, alcada_dest)
    nw, nh = round(t.sx * amplada), round(t.sy * alcada)
    interpolacio = cv2.INTER_AREA if (nw < amplada or nh < alcada) else cv2.INTER_LINEAR
    reduida = cv2.resize(imatge, (nw, nh), interpolation=interpolacio)
    forma = (alcada_dest, amplada_dest) + imatge.shape[2:]
    color = color_marge if imatge.ndim == 3 else color_marge[0]
    desti = np.empty(forma, dtype=imatge.dtype)
    desti[...] = color
    desti[t.py:t.py + nh, t.px:t.px + nw] = reduida
    return desti, t


def caixes_a_desti(caixes, t: Transformacio) -> np.ndarray:
    """Caixes COCO [x, y, w, h] (N x 4) de l'original -> coordenades de la imatge de destí."""
    c = np.asarray(caixes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack([c[:, 0] * t.sx + t.px, c[:, 1] * t.sy + t.py, c[:, 2] * t.sx, c[:, 3] * t.sy])


def caixes_a_original(caixes, t: Transformacio) -> np.ndarray:
    """Caixes COCO [x, y, w, h] (N x 4) de la imatge de destí -> coordenades de l'original (camí invers)."""
    c = np.asarray(caixes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack([(c[:, 0] - t.px) / t.sx, (c[:, 1] - t.py) / t.sy, c[:, 2] / t.sx, c[:, 3] / t.sy])


def punts_a_desti(punts, t: Transformacio) -> np.ndarray:
    """Punts (N x 2, columnes x, y) de l'original -> destí. Servirà per a les cantonades del tauler."""
    p = np.asarray(punts, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([p[:, 0] * t.sx + t.px, p[:, 1] * t.sy + t.py])


def punts_a_original(punts, t: Transformacio) -> np.ndarray:
    """Punts (N x 2) de la imatge de destí -> original (camí invers)."""
    p = np.asarray(punts, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([(p[:, 0] - t.px) / t.sx, (p[:, 1] - t.py) / t.sy])


def error_anada_tornada(caixes, t: Transformacio) -> float:
    """Error màxim (en píxels de l'original) d'aplicar la transformació i desfer-la. Hauria de ser ~1e-12."""
    c = np.asarray(caixes, dtype=np.float64).reshape(-1, 4)
    return float(np.abs(caixes_a_original(caixes_a_desti(c, t), t) - c).max()) if len(c) else 0.0
