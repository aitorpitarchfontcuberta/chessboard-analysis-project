"""Generació i comprovació de les particions train / val / test per grups Gxxx."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def particio_per_ordre(grups, n_train=14, n_val=3, n_test=3) -> dict:
    """Assigna els grups ordenats alfabèticament: els primers a train, després val i els últims a test.

    Retorna un diccionari {grup: particio}. És determinista: no depèn de cap llavor aleatòria.
    """
    grups = sorted(set(grups))
    if len(grups) != n_train + n_val + n_test:
        raise ValueError(f"Hi ha {len(grups)} grups, s'esperaven {n_train + n_val + n_test}")
    assignacio = {}
    for k, g in enumerate(grups):
        if k < n_train:
            assignacio[g] = "train"
        elif k < n_train + n_val:
            assignacio[g] = "val"
        else:
            assignacio[g] = "test"
    return assignacio


def comprovar_grups_disjunts(imatges: pd.DataFrame) -> bool:
    """Cada grup ha d'aparèixer en una sola partició."""
    particions_per_grup = imatges.groupby("grup")["particio"].nunique()
    return bool((particions_per_grup == 1).all())


def classes_per_particio(anotacions: pd.DataFrame) -> pd.DataFrame:
    """Taula de recomptes: una fila per classe i una columna per partició."""
    taula = pd.crosstab(anotacions["classe"], anotacions["particio"])
    return taula.reindex(columns=["train", "val", "test"], fill_value=0)


def md5_fitxer(ruta: Path) -> str:
    """Empremta exacta del fitxer: dos fitxers idèntics byte a byte tenen el mateix MD5."""
    return hashlib.md5(Path(ruta).read_bytes()).hexdigest()


def dhash(ruta: Path, mida: int = 8) -> np.ndarray:
    """Hash perceptual per diferències (dHash) de mida x mida bits.

    Es redueix la imatge a grisos de (mida+1) x mida píxels i es compara cada píxel amb el del costat.
    Dues fotos gairebé iguals (mateixa escena, petits canvis de compressió o mida) donen hashos
    amb poques diferències, encara que els fitxers no siguin idèntics.
    """
    im = Image.open(ruta)
    im.draft("L", (128, 128))  # descodificació JPEG reduïda: molt més ràpid que llegir 3072 x 3072
    im = im.convert("L").resize((mida + 1, mida), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def parelles_semblants(hashos: np.ndarray, particions: np.ndarray, llindar: int) -> list:
    """Parelles (i, j, distància) d'imatges de particions DIFERENTS amb distància de Hamming <= llindar."""
    dist = (hashos[:, None, :] != hashos[None, :, :]).sum(-1)
    i, j = np.triu_indices(len(hashos), 1)
    d = dist[i, j]
    seleccio = (particions[i] != particions[j]) & (d <= llindar)
    return sorted(zip(i[seleccio], j[seleccio], d[seleccio]), key=lambda t: t[2])
