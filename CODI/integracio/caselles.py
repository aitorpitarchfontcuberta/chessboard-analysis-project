"""Assignació de les peces a les caselles i matriu 8 × 8 (etapa 5).

Convenció (enunciat): filles 0–7 de dalt a baix i columnes 0–7 d'esquerra a dreta **segons la vista rectificada**
de l'etapa 3 (la cantonada amb x + y més petita de la foto va a dalt a l'esquerra). No identifiquem el costat de les
blanques ni fem servir la notació a1–h8: el dataset no té l'orientació del tauler.

1. **Casella natural**: el punt de suport, portat a la vista rectificada (u, v), cau a la casella
   (fila, columna) = (⌊v / 64⌋, ⌊u / 64⌋). Si cau dins del marge del filtre (fora de la quadrícula però a menys de
   `MARGE_FILTRE` caselles), li toca la casella de la vora més propera.
2. **Conflictes** (dues peces a la mateixa casella, cosa impossible en una partida): resolem TOTES les peces de la
   imatge a la vegada amb una **assignació òptima** (algorisme hongarès, `scipy.optimize.linear_sum_assignment`):
   cada peça va a una casella diferent i la suma de les distàncies² entre cada punt de suport i el centre de la seva
   casella és mínima. Sense conflictes, el resultat és exactament la casella natural; amb un conflicte, es mou la
   peça que «costa» menys de moure, que és la que té el punt més a prop de la frontera. Només permetem moure una peça
   a una casella veïna de la natural (distància de Txebixov 1); si no n'hi ha cap de lliure, la peça queda sense
   casella. Les peces mogudes es marquen com a dubtoses.
3. **Fronteres**: un punt a prop d'una frontera interna pot ser de qualsevol de les dues caselles (error del punt de
   suport o del quadrilàter). Marquem com a dubtosa la casella si el punt és a menys de `BANDA_FRONTERA` caselles
   d'una línia de la quadrícula.
4. **Classificació poc segura**: marquem com a dubtosa la casella si la probabilitat del classificador és inferior a
   `LLINDAR_DUBTE_CLASSE`.
5. **Tauler marcat com a fallada a l'etapa 3**: es construeix la matriu igualment, però tota la matriu queda marcada
   com a poc fiable (avís).

Els dos llindars (3 i 4) es trien amb validació (notebook 05 §5).
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from CODI.integracio.suport import MIDA_CASELLA, casella_mes_propera

BUIDA = "·"
BANDA_FRONTERA = 0.10         # caselles; triada amb validació (notebook 05 §5.2)
LLINDAR_DUBTE_CLASSE = 0.80   # probabilitat del classificador; triada amb validació (notebook 05 §3.4)
COST_PROHIBIT = 1e6

_CENTRES = np.array([[c + 0.5, f + 0.5] for f in range(8) for c in range(8)])   # (u, v) en caselles; índex 8·f + c


def distancia_frontera(uv) -> np.ndarray:
    """Distància (en caselles) del punt a la línia interna de la quadrícula més propera (les 7 + 7 línies interiors)."""
    q = np.asarray(uv, dtype=np.float64).reshape(-1, 2) / MIDA_CASELLA
    linies = np.arange(1, 8)
    return np.abs(q[:, :, None] - linies[None, None, :]).min(axis=2).min(axis=1)


def assignar(uv) -> pd.DataFrame:
    """Assigna cada punt (u, v) d'UNA imatge a una casella diferent. Retorna fila, columna, fila_natural,
    columna_natural, moguda (per un conflicte) i sense_casella (no s'ha pogut col·locar)."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    n = len(uv)
    natural = casella_mes_propera(uv)                       # (columna, fila)
    sortida = pd.DataFrame({"fila": natural[:, 1], "columna": natural[:, 0], "fila_natural": natural[:, 1],
                            "columna_natural": natural[:, 0], "moguda": False, "sense_casella": False})
    if n == 0 or len(np.unique(natural[:, 1] * 8 + natural[:, 0])) == n:
        return sortida                                        # cap conflicte: la casella natural
    q = uv / MIDA_CASELLA
    cost = ((q[:, None, :] - _CENTRES[None, :, :]) ** 2).sum(axis=2)
    cheb = np.maximum(np.abs(natural[:, None, 0] - (_CENTRES[None, :, 0] - 0.5)),
                      np.abs(natural[:, None, 1] - (_CENTRES[None, :, 1] - 0.5)))
    cost[cheb > 1] = COST_PROHIBIT
    files, cols = linear_sum_assignment(cost)
    fila, columna = np.full(n, -1), np.full(n, -1)
    valid = cost[files, cols] < COST_PROHIBIT
    fila[files[valid]], columna[files[valid]] = cols[valid] // 8, cols[valid] % 8
    sortida["fila"], sortida["columna"] = fila, columna
    sortida["sense_casella"] = fila < 0
    sortida["moguda"] = (fila >= 0) & ((fila != natural[:, 1]) | (columna != natural[:, 0]))
    return sortida


def assignar_conjunt(peces: pd.DataFrame) -> pd.DataFrame:
    """`assignar` imatge per imatge sobre una taula amb columnes fitxer, u, v. Retorna les columnes afegides."""
    sortida = peces.copy()
    for col, v in [("fila", -1), ("columna", -1), ("fila_natural", -1), ("columna_natural", -1),
                   ("moguda", False), ("sense_casella", False)]:
        sortida[col] = v
    for _, pos in peces.groupby("fitxer").indices.items():
        a = assignar(peces[["u", "v"]].to_numpy()[pos])
        for col in a.columns:
            sortida.iloc[pos, sortida.columns.get_loc(col)] = a[col].to_numpy()
    sortida["dist_frontera"] = distancia_frontera(peces[["u", "v"]].to_numpy())
    return sortida


def marcar_dubtoses(peces: pd.DataFrame, banda_frontera: float = BANDA_FRONTERA,
                    llindar_classe: float = LLINDAR_DUBTE_CLASSE) -> pd.DataFrame:
    """Afegeix `dubtosa` i `motiu_dubte` (classe, frontera, conflicte) a una taula amb p_classe, dist_frontera i
    moguda."""
    sortida = peces.copy()
    motius = []
    for p, d, m in zip(peces.p_classe, peces.dist_frontera, peces.moguda):
        mm = [nom for nom, cond in [("classe", p < llindar_classe), ("frontera", d < banda_frontera),
                                    ("conflicte", bool(m))] if cond]
        motius.append("+".join(mm))
    sortida["motiu_dubte"] = motius
    sortida["dubtosa"] = sortida.motiu_dubte != ""
    return sortida


def construir_matriu(peces: pd.DataFrame, columna_etiqueta: str = "abreviatura_pred"):
    """Matriu 8 × 8 d'abreviatures («·» si és buida) i matriu booleana de caselles dubtoses, a partir de les peces
    d'UNA imatge (columnes fila, columna, sense_casella, l'abreviatura i, si hi és, dubtosa)."""
    matriu = np.full((8, 8), BUIDA, dtype=object)
    dubtoses = np.zeros((8, 8), dtype=bool)
    for _, p in peces[~peces.sense_casella.astype(bool)].iterrows():
        matriu[int(p.fila), int(p.columna)] = p[columna_etiqueta]
        dubtoses[int(p.fila), int(p.columna)] = bool(p.get("dubtosa", False))
    return matriu, dubtoses


def text_matriu(matriu: np.ndarray, dubtoses: np.ndarray = None) -> str:
    """Matriu en text, amb els índexs de fila i columna; les caselles dubtoses porten «?»."""
    linies = ["     " + "".join(f"{c:^5}" for c in range(8))]
    for f in range(8):
        cel = [matriu[f, c] + ("?" if dubtoses is not None and dubtoses[f, c] else "") for c in range(8)]
        linies.append(f"  {f}  " + "".join(f"{x:^5}" for x in cel))
    return "\n".join(linies)
