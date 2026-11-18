"""Mapatge únic de les categories COCO a les etiquetes del classificador (0–11) i del detector («peça»).

Aquest fitxer és l'ÚNICA definició del mapatge al projecte. Tots els notebooks i models l'importen d'aquí
(o llegeixen la còpia desada a RESULTATS/particions/etiquetes.json), de manera que l'etiqueta 3 vol dir el
mateix a l'etapa 2, a l'etapa 4 i a l'etapa 5.

Criteri: etiqueta = id_coco - 1, excloent la categoria 0 «Chess-Pieces» (supercategoria de Roboflow sense
cap anotació). L'ordre resultant és el del JSON: primer les 6 negres i després les 6 blanques, i dins de
cada color l'ordre alfabètic anglès (bishop, king, knight, pawn, queen, rook).

Abreviatures: tipus + color en català, seguint l'exemple de les diapositives (TB = torre blanca,
PN = peó negre): R rei, D dama, T torre, A alfil, C cavall, P peó; B blanc, N negre.
"""
import json
from pathlib import Path

import pandas as pd

# Categoria COCO que no correspon a cap peça i que excloem
ID_COCO_EXCLOS = 0
NOM_COCO_EXCLOS = "Chess-Pieces"

# id COCO -> nom COCO (tal com apareix a _annotations.coco.json)
CATEGORIES_COCO = {
    1: "black-bishop", 2: "black-king", 3: "black-knight", 4: "black-pawn", 5: "black-queen", 6: "black-rook",
    7: "white-bishop", 8: "white-king", 9: "white-knight", 10: "white-pawn", 11: "white-queen", 12: "white-rook",
}

# Mapatge explícit id COCO -> etiqueta del classificador (0–11)
COCO_A_ETIQUETA = {id_coco: id_coco - 1 for id_coco in CATEGORIES_COCO}
ETIQUETA_A_COCO = {e: c for c, e in COCO_A_ETIQUETA.items()}
N_CLASSES = len(COCO_A_ETIQUETA)  # 12

# Traduccions de les parts del nom
_TIPUS = {"bishop": "alfil", "king": "rei", "knight": "cavall", "pawn": "peó", "queen": "dama", "rook": "torre"}
_LLETRA_TIPUS = {"alfil": "A", "rei": "R", "cavall": "C", "peó": "P", "dama": "D", "torre": "T"}
_COLOR = {"black": "negre", "white": "blanc"}
_LLETRA_COLOR = {"negre": "N", "blanc": "B"}
_FEMENI = {"dama", "torre"}  # per escriure «dama blanca», «torre negra»
_COLOR_FEMENI = {"negre": "negra", "blanc": "blanca"}


def _info_classe(nom_coco: str) -> dict:
    color_en, tipus_en = nom_coco.split("-")
    tipus, color = _TIPUS[tipus_en], _COLOR[color_en]
    color_concordat = _COLOR_FEMENI[color] if tipus in _FEMENI else color
    return {
        "nom": nom_coco,
        "nom_catala": f"{tipus} {color_concordat}",
        "tipus": tipus,
        "color": color,
        "abreviatura": _LLETRA_TIPUS[tipus] + _LLETRA_COLOR[color],
    }


# Llistes indexades per etiqueta 0–11
_INFO = [_info_classe(CATEGORIES_COCO[ETIQUETA_A_COCO[e]]) for e in range(N_CLASSES)]
NOMS_CLASSES = [i["nom"] for i in _INFO]
NOMS_CATALA = [i["nom_catala"] for i in _INFO]
TIPUS_CLASSE = [i["tipus"] for i in _INFO]
COLOR_CLASSE = [i["color"] for i in _INFO]
ABREVIATURES = [i["abreviatura"] for i in _INFO]

# Versió per al detector: totes les caixes a una sola classe
ETIQUETA_PECA = 0
NOM_PECA = "peça"


def comprovar_categories(coco: dict) -> None:
    """Comprova que les categories del JSON són exactament les que suposa aquest mapatge.

    Llança un error si falta alguna categoria, si un id té un altre nom o si hi ha anotacions de la
    categoria exclosa. Així, si algun dia es torna a descarregar el dataset amb un altre ordre, ens n'adonem.
    """
    al_json = {c["id"]: c["name"] for c in coco["categories"]}
    esperat = {ID_COCO_EXCLOS: NOM_COCO_EXCLOS, **CATEGORIES_COCO}
    if al_json != esperat:
        raise ValueError(f"Les categories del JSON no coincideixen amb el mapatge:\n{al_json}")
    n_exclosa = sum(a["category_id"] == ID_COCO_EXCLOS for a in coco["annotations"])
    if n_exclosa:
        raise ValueError(f"Hi ha {n_exclosa} anotacions de la categoria exclosa {NOM_COCO_EXCLOS}")


def taula_mapatge() -> pd.DataFrame:
    """Taula llegible del mapatge: una fila per classe."""
    return pd.DataFrame({
        "id_coco": [ETIQUETA_A_COCO[e] for e in range(N_CLASSES)],
        "nom_coco": NOMS_CLASSES,
        "etiqueta": list(range(N_CLASSES)),
        "nom_catala": NOMS_CATALA,
        "abreviatura": ABREVIATURES,
        "tipus": TIPUS_CLASSE,
        "color": COLOR_CLASSE,
        "etiqueta_peca": ETIQUETA_PECA,
    })


def afegir_etiquetes(anotacions: pd.DataFrame) -> pd.DataFrame:
    """Afegeix a la taula d'anotacions l'etiqueta 0–11, l'abreviatura, el tipus, el color i l'etiqueta «peça»."""
    a = anotacions.copy()
    if not a["categoria_coco"].isin(COCO_A_ETIQUETA.keys()).all():
        raise ValueError("Hi ha anotacions amb categories fora del mapatge")
    a["etiqueta"] = a["categoria_coco"].map(COCO_A_ETIQUETA).astype(int)
    a["abreviatura"] = a["etiqueta"].map(dict(enumerate(ABREVIATURES)))
    a["tipus"] = a["etiqueta"].map(dict(enumerate(TIPUS_CLASSE)))
    a["color"] = a["etiqueta"].map(dict(enumerate(COLOR_CLASSE)))
    a["etiqueta_peca"] = ETIQUETA_PECA
    return a


def a_diccionari() -> dict:
    """Representació serialitzable del mapatge (és el contingut d'etiquetes.json)."""
    return {
        "criteri": "etiqueta = id_coco - 1; s'exclou la categoria 0 'Chess-Pieces' (sense anotacions)",
        "categoria_exclosa": {"id_coco": ID_COCO_EXCLOS, "nom": NOM_COCO_EXCLOS},
        "classificador": {
            "n_classes": N_CLASSES,
            "classes": taula_mapatge().drop(columns="etiqueta_peca").to_dict(orient="records"),
        },
        "detector": {
            "n_classes": 1,
            "etiqueta": ETIQUETA_PECA,
            "nom": NOM_PECA,
            "criteri": "totes les caixes de les 12 classes es reassignen a la classe única",
        },
    }


def desar_json(ruta: Path) -> None:
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(a_diccionari(), f, ensure_ascii=False, indent=2)


def carregar_json(ruta: Path) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)
