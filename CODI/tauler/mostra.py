"""Mostra fixa de 20 imatges de validació per a la valoració visual de la localització del tauler.

L'enunciat demana fixar la mostra ABANS d'ajustar el mètode, cobrint els 3 grups de validació i densitats de
peces diferents. Criteri (determinista, llavor 42):

  1. Repartim les N imatges entre els grups proporcionalment a la seva mida (mètode del residu més gran).
  2. Dins de cada grup, ordenem les imatges pel nombre de peces anotades (desempat pel nom del fitxer) i les
     dividim en tants estrats contigus i de mida gairebé igual com imatges toquen al grup.
  3. De cada estrat triem una imatge a l'atzar amb la llavor fixa.

Així cada grup aporta imatges de tot el seu rang de densitats (des de finals de partida fins a taulers plens),
i no només les densitats més freqüents. La mostra es desa a RESULTATS/particions/mostra_tauler_val.csv i no
es torna a calcular: els notebooks la llegeixen d'aquest fitxer.
"""
import numpy as np
import pandas as pd

from CODI import config

RUTA_MOSTRA_VAL = config.PARTICIONS / "mostra_tauler_val.csv"
RUTA_MOSTRA_TEST = config.PARTICIONS / "mostra_tauler_test.csv"   # mateix criteri; només per a l'avaluació final


def repartiment_proporcional(mides: pd.Series, n: int) -> pd.Series:
    """Reparteix n elements entre grups proporcionalment a la seva mida (residu més gran)."""
    quota = mides / mides.sum() * n
    base = np.floor(quota).astype(int)
    falten = n - base.sum()
    ordre = (quota - base).sort_values(ascending=False, kind="stable").index[:falten]
    base[ordre] += 1
    return base


def categoria_densitat(n_peces: pd.Series, llindars) -> pd.Series:
    """Etiqueta baixa / mitjana / alta segons dos llindars (terços del nombre de peces de validació)."""
    return pd.cut(n_peces, bins=[-np.inf, llindars[0], llindars[1], np.inf],
                  labels=["baixa", "mitjana", "alta"]).astype(str)


def triar_mostra(peces_per_imatge: pd.DataFrame, n: int = 20, llavor: int = config.LLAVOR,
                 prefix: str = "V") -> pd.DataFrame:
    """Tria la mostra estratificada per grup i per densitat.

    `peces_per_imatge` té una fila per imatge de la partició amb les columnes fitxer, nom_original, grup i n_peces.
    Els terços de densitat es calculen amb les imatges que es passen (les de la mateixa partició). `prefix` és la
    lletra dels identificadors: V01… per a validació i T01… per a test.
    """
    rng = np.random.default_rng(llavor)
    df = peces_per_imatge.sort_values(["grup", "n_peces", "fitxer"]).reset_index(drop=True)
    quotes = repartiment_proporcional(df.groupby("grup").size(), n)
    llindars = df["n_peces"].quantile([1 / 3, 2 / 3]).to_numpy()
    files = []
    for grup, g in df.groupby("grup"):
        for k, estrat in enumerate(np.array_split(g.index.to_numpy(), quotes[grup])):
            fila = df.loc[rng.choice(estrat)].to_dict()
            fila.update(estrat=k + 1, n_estrats=int(quotes[grup]),
                        peces_min_estrat=int(df.loc[estrat, "n_peces"].min()),
                        peces_max_estrat=int(df.loc[estrat, "n_peces"].max()))
            files.append(fila)
    mostra = pd.DataFrame(files)
    mostra["densitat"] = categoria_densitat(mostra["n_peces"], llindars)
    mostra.insert(0, "id_mostra", [f"{prefix}{k:02d}" for k in range(1, len(mostra) + 1)])
    return mostra


def carregar_mostra(ruta=RUTA_MOSTRA_VAL) -> pd.DataFrame:
    return pd.read_csv(ruta)
