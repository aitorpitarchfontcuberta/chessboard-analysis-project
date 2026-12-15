"""Inferència del detector YOLO11s en local (CPU) i pas de les caixes a coordenades de la foto ORIGINAL.

El detector s'ha entrenat a Colab amb les imatges exportades a 1024 x 1024 (`exportar_yolo.py`). Per predir fem
servir exactament les mateixes imatges exportades (mateixa reducció, mateixa qualitat JPEG) i, després, desfem la
transformació de cada imatge amb `transformacions_yolo.json`:

    caixa a l'original = [(x - px) / sx, (y - py) / sy, w / sx, h / sy]    (aquí px = py = 0)

Així les deteccions i les anotacions COCO queden al mateix sistema de coordenades abans d'avaluar.

Les prediccions es desen en memòria cau (CSV) amb un llindar de confiança molt baix (0,001, el mateix que fa servir
Ultralytics per validar): el llindar definitiu s'aplica després, i es pot triar sense tornar a executar la xarxa.
La IoU de la NMS, en canvi, s'aplica dins de la predicció; per això en desem un fitxer per a cada valor provat.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from CODI import config
from CODI.deteccio.exportar_yolo import carregar_transformacions, prediccions_a_original

CONF_MIN = 0.001   # llindar de confiança de la memòria cau (el definitiu es tria amb validació)
MAX_DET = 300      # màxim de deteccions per imatge (valor de validació d'Ultralytics; hi ha com a molt 32 peces)
COLUMNES = ["fitxer", "particio", "x", "y", "w", "h", "conf", "iou_nms"]


def carregar_detector(ruta: Path = config.DETECTOR_PESOS):
    from ultralytics import YOLO
    return YOLO(str(ruta))


def ruta_cache(particio: str, iou_nms: float) -> Path:
    return config.DETECCIONS / f"{particio}_nms{iou_nms:.2f}.csv"


def detectar(model, fitxers: list, particio: str, iou_nms: float, conf_min: float = CONF_MIN,
             mida: int = config.MIDA_DETECTOR, lot: int = 8, transformacions: dict = None) -> pd.DataFrame:
    """Prediu sobre les imatges exportades de `fitxers` (noms del manifest) i retorna les caixes a l'original."""
    transformacions = transformacions or carregar_transformacions()
    carpeta = config.YOLO_DADES / "images" / particio
    files = []
    for i in range(0, len(fitxers), lot):
        tros = fitxers[i:i + lot]
        rutes = [str(carpeta / f"{Path(f).stem}.jpg") for f in tros]
        resultats = model.predict(rutes, imgsz=mida, conf=conf_min, iou=iou_nms, max_det=MAX_DET,
                                  verbose=False, batch=lot)
        for f, r in zip(tros, resultats):
            t = transformacions[f]
            if r.orig_shape != (t.alcada_dest, t.amplada_dest):
                raise ValueError(f"{f}: la imatge exportada fa {r.orig_shape}, s'esperava {t.alcada_dest}")
            xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float64)
            conf = r.boxes.conf.cpu().numpy().astype(np.float64)
            orig = prediccions_a_original(xyxy, t)
            for (x, y, w, h), c in zip(orig, conf):
                files.append((f, particio, x, y, w, h, c, iou_nms))
    return pd.DataFrame(files, columns=COLUMNES)


def deteccions_en_cache(model, fitxers: list, particio: str, iou_nms: float, forcar: bool = False) -> pd.DataFrame:
    """Llegeix les deteccions de la memòria cau o les calcula i les desa (amb el temps per imatge)."""
    ruta = ruta_cache(particio, iou_nms)
    if ruta.exists() and not forcar:
        return pd.read_csv(ruta)
    config.DETECCIONS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    det = detectar(model, fitxers, particio, iou_nms)
    det.to_csv(ruta, index=False)
    segons = (time.time() - t0) / len(fitxers)
    with open(config.DETECCIONS / "temps_inferencia.csv", "a", encoding="utf-8") as f:
        f.write(f"{particio},{iou_nms:.2f},{len(fitxers)},{segons:.3f}\n")
    return det
