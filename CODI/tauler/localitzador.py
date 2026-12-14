"""Localitzador final del tauler per a l'etapa 5 (configuració triada amb validació al notebook 03 §6).

`localitzar_tauler(ruta_imatge)` llegeix la foto ORIGINAL, la redueix a 640 px registrant la `Transformacio`, hi aplica
la configuració triada (la variant de `verificacio.py`), porta les cantonades a coordenades de l'original i hi calcula
la homografia. Retorna:

  - `cantonades`: 4 × 2 en píxels de la foto original, en ordre horari començant per la cantonada amb x + y més petita
    (p0 → (0, 0), p1 → (511, 0), p2 → (511, 511), p3 → (0, 511) a la vista rectificada);
  - `H`: homografia 3 × 3 que porta punts de l'ORIGINAL a la vista rectificada de 512 × 512;
  - `puntuacio`: semblança amb el damer del quadrilàter triat (0–1), que fem servir com a confiança;
  - `fallada`: True si la puntuació és inferior a `LLINDAR_CONFIANCA` (fixat amb validació, notebook 03 §6.3) o si
    no s'ha trobat cap quadrilàter. L'etapa 5 ha de tractar aquestes imatges amb precaució.
"""
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from CODI import config
from CODI.dades import coordenades as co
from CODI.tauler import localitzacio as lo
from CODI.tauler import verificacio as ve

CONFIGURACIO_FINAL = "variant: selecció per semblança amb el damer (verificacio.localitzar_variant)"
LLINDAR_CONFIANCA = 0.30   # notebook 03 §6.3: per sota, marquem la localització com a probable fallada greu
MIDA_RECTIFICADA = lo.MIDA_RECTIFICADA


@dataclass
class TaulerLocalitzat:
    fitxer: str
    cantonades: np.ndarray      # 4 × 2, píxels de l'original (None si no s'ha trobat)
    H: np.ndarray               # 3 × 3, original -> vista rectificada 512 × 512 (None si no s'ha trobat)
    puntuacio: float
    fallada: bool
    motiu: str
    amplada: int
    alcada: int

    def rectificar(self, imatge_original: np.ndarray, mida: int = MIDA_RECTIFICADA) -> np.ndarray:
        """Vista rectificada mida × mida de la foto original."""
        H = self.H if mida == MIDA_RECTIFICADA else lo.homografia(self.cantonades, mida)
        return lo.rectificar(imatge_original, H, mida)

    def a_casella(self, punts_originals: np.ndarray) -> np.ndarray:
        """(fila, columna) 0–7 de cada punt de l'original segons la vista rectificada; −1 si cau fora del tauler.
        (L'etapa 5 hi definirà el tractament de les fronteres i els conflictes.)"""
        p = cv2.perspectiveTransform(np.asarray(punts_originals, np.float64).reshape(-1, 1, 2), self.H).reshape(-1, 2)
        cas = np.floor(p / (MIDA_RECTIFICADA / 8)).astype(int)
        fora = (cas < 0).any(axis=1) | (cas > 7).any(axis=1)
        cas[fora] = -1
        return cas[:, ::-1]   # (fila, columna) = (v, u)


def localitzar_tauler(ruta_imatge, llindar: float = LLINDAR_CONFIANCA) -> TaulerLocalitzat:
    """Localitza el tauler a la foto `ruta_imatge` amb la configuració final i retorna el resultat en coordenades de
    l'ORIGINAL (vegeu la capçalera del mòdul)."""
    original, reduida, t = lo.carregar_reduida(ruta_imatge)
    v = ve.localitzar_variant(reduida)
    nom = getattr(ruta_imatge, "name", str(ruta_imatge))
    if v.cantonades is None:
        return TaulerLocalitzat(nom, None, None, 0.0, True, v.motiu_fallada or "sense quadrilàter",
                                t.amplada_orig, t.alcada_orig)
    cant = co.punts_a_original(v.cantonades, t)
    H = lo.homografia(cant)
    fallada = v.puntuacio < llindar
    motiu = f"semblança amb el damer {v.puntuacio:.3f} < {llindar:.2f}" if fallada else ""
    return TaulerLocalitzat(nom, cant, H, float(v.puntuacio), bool(fallada), motiu, t.amplada_orig, t.alcada_orig)


# ------------------------------------------------------------------ taula de resultats (CSV) per a l'etapa 5

def fila_resultat(r: TaulerLocalitzat) -> dict:
    fila = {"fitxer": r.fitxer, "amplada": r.amplada, "alcada": r.alcada}
    for k in range(4):
        fila[f"x{k}"] = np.nan if r.cantonades is None else float(r.cantonades[k, 0])
        fila[f"y{k}"] = np.nan if r.cantonades is None else float(r.cantonades[k, 1])
    Hn = None if r.H is None else r.H / r.H[2, 2]
    for a in range(3):
        for b in range(3):
            fila[f"h{a}{b}"] = np.nan if Hn is None else float(Hn[a, b])
    fila.update(puntuacio=r.puntuacio, fallada=r.fallada, motiu=r.motiu)
    return fila


def localitzar_conjunt(taula: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Aplica `localitzar_tauler` a totes les imatges de `taula` (columnes fitxer, nom_original, grup, particio).
    Retorna una fila per imatge amb les columnes de la taula i les de `fila_resultat`."""
    files = []
    for n, (_, f) in enumerate(taula.iterrows(), 1):
        r = localitzar_tauler(config.DATASET / f["fitxer"])
        files.append({"nom_original": f["nom_original"], "grup": f["grup"], "particio": f["particio"],
                      **fila_resultat(r)})
        if verbose and n % 50 == 0:
            print(f"  {n} / {len(taula)} imatges", flush=True)
    cols = ["fitxer", "nom_original", "grup", "particio"]
    df = pd.DataFrame(files)
    return df[cols + [c for c in df.columns if c not in cols]]


def cantonades_de_fila(fila) -> np.ndarray:
    return np.array([[fila[f"x{k}"], fila[f"y{k}"]] for k in range(4)], dtype=np.float64)


def homografia_de_fila(fila) -> np.ndarray:
    return np.array([[fila[f"h{a}{b}"] for b in range(3)] for a in range(3)], dtype=np.float64)


def carregar_cantonades(ruta=config.CANTONADES_VAL_TEST) -> pd.DataFrame:
    return pd.read_csv(ruta)
