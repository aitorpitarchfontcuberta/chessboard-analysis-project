"""Variant de la localització: triar el quadrilàter verificant-lo a la vista rectificada (semblança amb un damer).

La configuració inicial (`localitzacio.localitzar`) decideix cada família de línies PER SEPARAT i en 1D: es queda
amb la sèrie de 9 línies més regular de cada família. Els errors típics a la mostra de validació eren triar una sèrie
desplaçada una línia (entra el marc o es perd una vora tapada per peces) o una sèrie de línies de fora del tauler.

La variant canvia NOMÉS el criteri de selecció final. Les vores, Hough, les famílies i les posicions 1D són exactament
les de la configuració inicial. Però en lloc de quedar-nos amb el millor candidat 1D de cada família:

  1. Generem candidats: les `k` millors hipòtesis 1D de cada família (k × k quadrilàters) i, per a cadascun, les
     versions desplaçades una casella en cada direcció (3 × 3 desplaçaments, calculats amb la mateixa homografia,
     de manera que el desplaçament respecta la perspectiva).
  2. Rectifiquem cada candidat a una vista petita de 8·C × 8·C píxels (C = 16) i mesurem la **semblança amb un damer
     ideal**: la correlació (de Pearson) píxel a píxel entre la imatge en gris rectificada i un patró de ±1 que alterna
     cada C píxels. En valor absolut, perquè no sabem si la casella de dalt a l'esquerra és clara o fosca (invariant a
     l'orientació).
  3. Triem el candidat amb la correlació més alta. Aquesta correlació és també la puntuació de confiança.

Per què la correlació píxel a píxel i no la mediana de cada casella: la mediana és robusta a les peces però també
«perdona» un desajust de fins a mitja casella, de manera que no distingeix la vora de la quadrícula de la línia del
marc, que és a una fracció de casella. La correlació píxel a píxel baixa en proporció al desajust. Les peces fan baixar
la correlació de tots els candidats d'una imatge més o menys igual, així que no canvien gaire quin és el millor.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from CODI.tauler import localitzacio as lo

C_VERIFICACIO = 16      # píxels per casella a la vista de verificació (8 × 16 = 128 px de costat)
K_HIPOTESIS = 5         # hipòtesis 1D per família
DESPLACAMENTS = (-1, 0, 1)


# ------------------------------------------------------------------ candidats 1D (les k millors sèries per família)

def hipotesis_reixa(posicions: np.ndarray, k: int = K_HIPOTESIS, rati=np.geomspace(0.6, 1.0 / 0.6, 31),
                    tolerancia: float = 0.15, costat_min_px: float = 120, pes_sobrants: float = 0.5) -> list:
    """Les `k` millors parelles (primera, última línia) d'una família segons el MATEIX criteri de regularitat 1D que
    `localitzacio.triar_reixa` (coincidències − 0,5 × sobrants; en cas d'empat, menys error). Per a cada parell (i, j)
    ens quedem la millor raó de perspectiva r. La primera hipòtesi coincideix amb la que tria la configuració inicial.
    """
    n = len(posicions)
    rati = np.asarray(rati)
    u = np.arange(9) / 8
    per_parell = []
    for i in range(n):
        for j in range(i + 1, n):
            if posicions[j] - posicions[i] < costat_min_px:
                continue
            dins = posicions[i:j + 1]
            # Posicions previstes per a totes les r alhora: (r, 9)
            prev = posicions[i] + (posicions[j] - posicions[i]) * u[None, :] / (u[None, :] + rati[:, None] * (1 - u[None, :]))
            espaiat = np.gradient(prev, axis=1)
            dist = np.abs(dins[None, None, :] - prev[:, :, None])           # (r, 9, línies dins)
            dmin, arg = dist.min(axis=2), dist.argmin(axis=2)
            ok = dmin < tolerancia * espaiat
            coinc = ok.sum(axis=1)
            usades = np.array([len(np.unique(arg[q][ok[q]])) for q in range(len(rati))])
            punt = coinc - pes_sobrants * (len(dins) - usades)
            err = np.array([(dmin[q][ok[q]] / espaiat[q][ok[q]]).mean() if coinc[q] else np.inf
                            for q in range(len(rati))])
            # Mateix ordre que triar_reixa: més puntuació; en cas d'empat, menys error; després, la primera r
            q = sorted(range(len(rati)), key=lambda q: (-punt[q], err[q]))[0]
            per_parell.append({"i": i, "j": j, "r": float(rati[q]), "coincidencies": int(coinc[q]),
                               "puntuacio": float(punt[q]), "error": float(err[q])})
    per_parell.sort(key=lambda h: (-h["puntuacio"], h["error"]))
    return per_parell[:k]


# ------------------------------------------------------------------ desplaçament i semblança amb el damer

QUADRAT_UNITAT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)


def desplacar_quadrilater(cantonades: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Desplaça el quadrilàter `dx` caselles en horitzontal i `dy` en vertical, mesurat a la vista rectificada.

    Portem el quadrilàter al quadrat unitat amb una homografia, hi movem les cantonades (dx/8, dy/8) i les tornem a la
    imatge amb la inversa. Així el desplaçament d'una casella té en compte la perspectiva (les caselles llunyanes són
    més petites a la imatge)."""
    H = cv2.getPerspectiveTransform(cantonades.astype(np.float32), QUADRAT_UNITAT.astype(np.float32))
    nou = (QUADRAT_UNITAT + np.array([dx, dy]) / 8).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(nou, np.linalg.inv(H)).reshape(-1, 2)


def patro_damer(c: int = C_VERIFICACIO) -> np.ndarray:
    """Damer ideal de 8 × 8 caselles de c × c píxels amb valors +1 / −1."""
    caselles = np.where(np.add.outer(np.arange(8), np.arange(8)) % 2 == 0, 1.0, -1.0)
    return np.kron(caselles, np.ones((c, c)))


_PATRO = patro_damer()


def semblanca_damer(gris: np.ndarray, cantonades: np.ndarray, c: int = C_VERIFICACIO) -> float:
    """|correlació| píxel a píxel entre la vista rectificada (8c × 8c) i un damer ideal. 0 = cap semblança, 1 = damer
    perfecte. Invariant a l'orientació (valor absolut) i a canvis globals de brillantor i contrast (correlació)."""
    desti = np.array([[0, 0], [8 * c, 0], [8 * c, 8 * c], [0, 8 * c]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(cantonades.astype(np.float32), desti)
    v = cv2.warpPerspective(gris, H, (8 * c, 8 * c), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
    patro = _PATRO if c == C_VERIFICACIO else patro_damer(c)
    v = v - v.mean()
    norma = np.sqrt((v ** 2).sum() * (patro ** 2).sum())
    if norma < 1e-9:
        return 0.0
    return float(abs((v * patro).sum()) / norma)


def semblanca_damer_medianes(gris: np.ndarray, cantonades: np.ndarray, c: int = C_VERIFICACIO,
                             marge: float = 0.2) -> float:
    """Alternativa que vam descartar (notebook 03 §5.3): mediana de cada casella (sense una vora del 20 %) i
    |correlació| de les 64 medianes amb el patró ±1. És més robusta a les peces, però també perdona desajustos de
    fins a mitja casella, de manera que no distingeix bé la vora de la quadrícula de la línia del marc."""
    desti = np.array([[0, 0], [8 * c, 0], [8 * c, 8 * c], [0, 8 * c]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(cantonades.astype(np.float32), desti)
    v = cv2.warpPerspective(gris, H, (8 * c, 8 * c), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
    a = int(round(marge * c))
    caselles = v.reshape(8, c, 8, c)[:, a:c - a, :, a:c - a].transpose(0, 2, 1, 3).reshape(8, 8, -1)
    m = np.median(caselles, axis=2)
    patro = np.where(np.add.outer(np.arange(8), np.arange(8)) % 2 == 0, 1.0, -1.0)
    m = m - m.mean()
    norma = np.sqrt((m ** 2).sum() * 64)
    return 0.0 if norma < 1e-9 else float(abs((m * patro).sum()) / norma)


# ------------------------------------------------------------------ cadena completa de la variant

@dataclass
class ResultatVariant:
    inicial: lo.ResultatLocalitzacio = None     # tots els passos de la configuració inicial (vores, Hough, famílies…)
    hipotesis: list = field(default_factory=list)  # per família: les k millors hipòtesis 1D
    candidats: list = field(default_factory=list)  # dicts amb cantonades, dx, dy, rang (h0, h1) i semblanca
    cantonades: np.ndarray = None               # 4 × 2, coordenades de la imatge reduïda (640 px)
    H: np.ndarray = None                        # homografia de la imatge reduïda al quadrat de 512 × 512
    puntuacio: float = 0.0                      # semblança amb el damer del candidat triat (confiança)
    triat: dict = None
    motiu_fallada: str = ""


def generar_candidats(res: lo.ResultatLocalitzacio, k: int = K_HIPOTESIS) -> tuple:
    """Quadrilàters candidats a partir de les línies fusionades de la configuració inicial: k × k combinacions
    d'hipòtesis 1D i 3 × 3 desplaçaments de cadascuna. Retorna (hipotesis, candidats)."""
    hip = [hipotesis_reixa(res.posicions[f], k) if len(res.posicions[f]) >= 2 else [] for f in (0, 1)]
    candidats = []
    for a0, h0 in enumerate(hip[0]):
        for a1, h1 in enumerate(hip[1]):
            vores = [(res.fusionades[0][h0["i"]], res.fusionades[0][h0["j"]]),
                     (res.fusionades[1][h1["i"]], res.fusionades[1][h1["j"]])]
            punts = [lo.interseccio(a, b) for a in vores[0] for b in vores[1]]
            if any(p is None for p in punts):
                continue
            base = lo.ordenar_cantonades(np.array(punts))
            if np.abs(base).max() > 10 * lo.MIDA_LOCALITZACIO:   # famílies gairebé paral·leles: interseccions absurdes
                continue
            for dx in DESPLACAMENTS:
                for dy in DESPLACAMENTS:
                    candidats.append({"cantonades": lo.ordenar_cantonades(desplacar_quadrilater(base, dx, dy)),
                                      "dx": dx, "dy": dy, "rang": (a0, a1)})
    return hip, candidats


def localitzar_variant(imatge: np.ndarray, k: int = K_HIPOTESIS, **kwargs_inicial) -> ResultatVariant:
    """Variant sobre una imatge reduïda (640 px): mateixos passos que la configuració inicial fins a les posicions 1D,
    i selecció del quadrilàter per semblança amb el damer a la vista rectificada."""
    out = ResultatVariant(inicial=lo.localitzar(imatge, **kwargs_inicial))
    r = out.inicial
    if len(r.posicions) < 2:
        out.motiu_fallada = r.motiu_fallada or "no hi ha dues famílies de línies"
        return out
    out.hipotesis, out.candidats = generar_candidats(r, k)
    if not out.candidats:
        out.motiu_fallada = "cap candidat"
        return out
    gris = cv2.cvtColor(imatge, cv2.COLOR_RGB2GRAY)
    for c in out.candidats:
        c["semblanca"] = semblanca_damer(gris, c["cantonades"])
    out.triat = max(out.candidats, key=lambda c: c["semblanca"])
    out.cantonades = out.triat["cantonades"]
    out.puntuacio = out.triat["semblanca"]
    out.H = lo.homografia(out.cantonades)
    return out
