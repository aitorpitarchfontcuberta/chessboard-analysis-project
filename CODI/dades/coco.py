"""Lectura de les anotacions COCO del dataset de Roboflow."""
import json
from pathlib import Path

import pandas as pd


def carregar_coco(ruta_json: Path) -> dict:
    """Llegeix el fitxer COCO JSON i el retorna com a diccionari."""
    with open(ruta_json, encoding="utf-8") as f:
        return json.load(f)


def grup_de(nom_fitxer: str) -> str:
    """Retorna el grup Gxxx d'un nom de fitxer, p. ex. 'G000_IMG080_jpg.rf...jpg' -> 'G000'."""
    return nom_fitxer.split("_")[0]


def taula_imatges(coco: dict) -> pd.DataFrame:
    """Una fila per imatge: id, nom del fitxer, nom original, grup i mida declarada al JSON."""
    files = []
    for im in coco["images"]:
        files.append({
            "image_id": im["id"],
            "fitxer": im["file_name"],
            "nom_original": im.get("extra", {}).get("name", im["file_name"]),
            "grup": grup_de(im["file_name"]),
            "amplada_json": im["width"],
            "alcada_json": im["height"],
        })
    return pd.DataFrame(files).sort_values("fitxer").reset_index(drop=True)


def taula_anotacions(coco: dict) -> pd.DataFrame:
    """Una fila per caixa anotada: id d'imatge, categoria COCO i caixa [x, y, w, h]."""
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    files = []
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        files.append({
            "ann_id": a["id"],
            "image_id": a["image_id"],
            "categoria_coco": a["category_id"],
            "classe": categories[a["category_id"]],
            "x": x, "y": y, "w": w, "h": h,
        })
    return pd.DataFrame(files)
