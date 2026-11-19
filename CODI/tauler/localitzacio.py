"""Primer intent (preliminar) de localització del tauler amb processat clàssic.

Cadena de passos, tots sobre la còpia reduïda a 640 px (`coordenades.redimensionar_amb_padding`):

  1. Escala de grisos + suavitzat gaussià + detector de vores de Canny.
  2. Transformada de Hough estàndard: cada línia és un parell (rho, theta), amb
         x·cos(theta) + y·sin(theta) = rho.
  3. Agrupació per orientació en DUES famílies (k-means sobre (cos 2θ, sin 2θ), que tracta θ i θ + 180° com la
     mateixa orientació). Per la perspectiva, les línies d'una família no són paral·leles sinó que convergeixen
     cap a un punt de fuga, i per això dins una família θ varia uns quants graus.
  4. Dins de cada família: fusionem línies gairebé iguals i mesurem on talla cadascuna una línia transversal
     (la línia de l'altra família més propera al centre de massa de les vores). Això dona una posició 1D per línia.
  5. Criteri de regularitat: busquem 9 línies (les 9 vores de les 8 files o columnes) que encaixin amb 9 punts
     equiespaiats vistos en perspectiva. En 1D, una perspectiva és una homografia de la recta:
         f(u) = u / (u + r·(1 − u)),  u = k / 8,  k = 0..8,
     on r és la raó entre l'espaiat al començament i al final (r = 1, sense perspectiva). Les línies del marc
     (doble línia fina, vora del paper) no segueixen aquest espaiat i queden fora.
  6. Les 4 cantonades són les interseccions de la primera i l'última línia de cada família. La homografia porta
     aquest quadrilàter a un quadrat de 512 × 512 i hi superposem una quadrícula 8 × 8 per validar-ho.

És una exploració per a la revisió intermèdia: els paràmetres per defecte s'han provat només amb imatges de la
mostra de validació i no estan ajustats de manera sistemàtica (això és la fase 3).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from sklearn.cluster import KMeans

from CODI import config
from CODI.dades import coordenades as co

MIDA_LOCALITZACIO = 640
MIDA_RECTIFICADA = 512


# ------------------------------------------------------------------ lectura i reducció

def carregar_reduida(ruta, mida: int = MIDA_LOCALITZACIO):
    """Llegeix la foto ORIGINAL (RGB) i en fa una còpia mida × mida amb marges si cal.

    Retorna (original, reduida, transformacio). La `Transformacio` és el registre que permet portar les
    cantonades trobades a la còpia reduïda fins a l'original.
    """
    original = cv2.cvtColor(cv2.imread(str(ruta), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    reduida, t = co.redimensionar_amb_padding(original, mida)
    return original, reduida, t


def poligon_peces(caixes_orig: np.ndarray, t: co.Transformacio) -> np.ndarray:
    """Envolupant convexa dels punts de suport (centre de la base) de les caixes anotades, en coordenades reduïdes.

    Només serveix per a l'exploració d'histogrames: les anotacions no tenen cantonades del tauler, però els punts de
    suport de les peces són segur a dins del tauler.
    """
    c = co.caixes_a_desti(caixes_orig, t)
    base = np.column_stack([c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3]])
    return cv2.convexHull(base.astype(np.float32)).reshape(-1, 2)


def mascara_poligon(forma, poligon) -> np.ndarray:
    """Màscara booleana (alçada × amplada) de l'interior d'un polígon."""
    m = np.zeros(forma[:2], np.uint8)
    cv2.fillPoly(m, [np.round(poligon).astype(np.int32)], 1)
    return m.astype(bool)


# ------------------------------------------------------------------ vores i Hough

def vores_canny(imatge_rgb: np.ndarray, sigma: float = 1.5, llindar_baix: int = 50, llindar_alt: int = 150):
    """Gris -> suavitzat gaussià -> Canny. Retorna (gris_suavitzat, vores)."""
    gris = cv2.cvtColor(imatge_rgb, cv2.COLOR_RGB2GRAY)
    suau = cv2.GaussianBlur(gris, (0, 0), sigma) if sigma > 0 else gris
    return suau, cv2.Canny(suau, llindar_baix, llindar_alt)


def linies_hough(vores: np.ndarray, vots: int = 80, max_linies: int = 60, nms_rho: float = 8.0,
                 nms_theta_graus: float = 2.0) -> np.ndarray:
    """Transformada de Hough estàndard (resolució 1 px i 0,5°) amb supressió de no-màxims.

    OpenCV retorna les línies ordenades per vots, però una vora gruixuda o una doble línia (com la del marc)
    genera molts parells (rho, theta) gairebé iguals. Les recorrem per ordre de vots i descartem les que són a menys
    de `nms_rho` px i `nms_theta_graus` d'una línia ja acceptada. Retorna un array N × 2 de (rho, theta).
    """
    l = cv2.HoughLines(vores, 1, np.pi / 360, vots)
    if l is None:
        return np.empty((0, 2))
    acceptades = []
    for rho, th in l.reshape(-1, 2).astype(np.float64):
        if rho < 0:                       # representació única: rho >= 0, theta en [0, 2π)
            rho, th = -rho, th + np.pi
        repetida = False
        for r2, t2 in acceptades:
            dth = abs((th - t2 + np.pi) % (2 * np.pi) - np.pi)
            if abs(rho - r2) < nms_rho and np.degrees(dth) < nms_theta_graus:
                repetida = True
                break
        if not repetida:
            acceptades.append((rho, th))
            if len(acceptades) == max_linies:
                break
    return np.array(acceptades)


def agrupar_orientacions(linies: np.ndarray, llavor: int = config.LLAVOR) -> np.ndarray:
    """Etiqueta 0/1 de família per a cada línia. Fem k-means amb k = 2 sobre (cos 2θ, sin 2θ): doblar l'angle fa que
    θ = 1° i θ = 179° (dues línies gairebé iguals) quedin a prop."""
    th = linies[:, 1]
    x = np.column_stack([np.cos(2 * th), np.sin(2 * th)])
    return KMeans(n_clusters=2, n_init=10, random_state=llavor).fit_predict(x)


def angle_mitja(linies: np.ndarray) -> float:
    """Orientació mitjana (en radians, entre 0 i π) d'un conjunt de línies, amb la mitjana circular de 2θ."""
    th = linies[:, 1]
    return float(np.mod(np.arctan2(np.sin(2 * th).mean(), np.cos(2 * th).mean()) / 2, np.pi))


def separacio_families(linies: np.ndarray, etiquetes: np.ndarray) -> float:
    """Angle (graus, 0–90) entre les orientacions mitjanes de les dues famílies; 90° = perpendiculars."""
    d = abs(np.degrees(angle_mitja(linies[etiquetes == 0]) - angle_mitja(linies[etiquetes == 1]))) % 180
    return float(min(d, 180 - d))


# ------------------------------------------------------------------ geometria de rectes

def recta_homogenia(rho: float, theta: float) -> np.ndarray:
    """Recta (rho, theta) com a vector homogeni (a, b, c) amb a·x + b·y + c = 0."""
    return np.array([np.cos(theta), np.sin(theta), -rho])


def interseccio(l1, l2):
    """Punt d'intersecció de dues rectes (rho, theta). Retorna None si són (gairebé) paral·leles."""
    p = np.cross(recta_homogenia(*l1), recta_homogenia(*l2))
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]


def distancia_punt_recta(punt, linies: np.ndarray) -> np.ndarray:
    """Distància (px) d'un punt (x, y) a cada recta (rho, theta)."""
    return np.abs(punt[0] * np.cos(linies[:, 1]) + punt[1] * np.sin(linies[:, 1]) - linies[:, 0])


def posicions_sobre(linies: np.ndarray, transversal) -> np.ndarray:
    """Posició 1D (coordenada al llarg de la transversal) on cada línia talla la recta `transversal` (rho, theta)."""
    rho_t, th_t = transversal
    direccio = np.array([-np.sin(th_t), np.cos(th_t)])  # vector director de la transversal
    pos = []
    for l in linies:
        p = interseccio(l, transversal)
        pos.append(np.nan if p is None else float(p @ direccio))
    return np.array(pos)


def fusionar_linies(linies: np.ndarray, posicions: np.ndarray, tolerancia_px: float = 6.0):
    """Fusiona línies que tallen la transversal a menys de `tolerancia_px`. Ens quedem la primera de cada grup
    (la que té més vots, perquè les línies venen ordenades per vots). Retorna (linies, posicions) ordenades."""
    ordre = np.argsort(posicions, kind="stable")
    grups, actual = [], [ordre[0]]
    for k in ordre[1:]:
        if posicions[k] - posicions[actual[-1]] < tolerancia_px:
            actual.append(k)
        else:
            grups.append(actual); actual = [k]
    grups.append(actual)
    triades = [min(g) for g in grups]  # índex més petit = més vots
    return linies[triades], posicions[triades]


# ------------------------------------------------------------------ criteri de regularitat (9 línies)

def posicions_previstes(s0: float, s8: float, r: float) -> np.ndarray:
    """Posicions de les 9 línies de la quadrícula entre s0 i s8 amb una perspectiva 1D de raó r."""
    u = np.arange(9) / 8
    return s0 + (s8 - s0) * u / (u + r * (1 - u))


def triar_reixa(posicions: np.ndarray, rati=np.geomspace(0.6, 1.0 / 0.6, 31), tolerancia: float = 0.15,
                costat_min_px: float = 120, pes_sobrants: float = 0.5):
    """Busca la primera i l'última línia de la quadrícula dins d'una família.

    Per a cada parell de línies (i, j) com a vores candidates i cada raó de perspectiva r, prediu les 9 posicions i
    compta quantes tenen una línia detectada a menys de `tolerancia` × espaiat local (coincidències). Les línies que
    queden entre i i j però no coincideixen amb cap posició prevista són «sobrants»: dins d'una quadrícula de debò
    n'hi hauria d'haver poques. Puntuació = coincidències − pes_sobrants × sobrants; en cas d'empat, menys error.
    """
    n = len(posicions)
    millor = {"puntuacio": -np.inf, "coincidencies": 0, "error": np.inf}
    for i in range(n):
        for j in range(i + 1, n):
            if posicions[j] - posicions[i] < costat_min_px:
                continue
            dins = posicions[i:j + 1]
            for r in rati:
                prev = posicions_previstes(posicions[i], posicions[j], r)
                espaiat = np.gradient(prev)
                dist = np.abs(dins[None, :] - prev[:, None])           # 9 × línies dins
                ok = dist.min(axis=1) < tolerancia * espaiat
                usades = np.unique(dist.argmin(axis=1)[ok])
                c = int(ok.sum())
                sobrants = len(dins) - len(usades)
                puntuacio = c - pes_sobrants * sobrants
                e = float((dist.min(axis=1)[ok] / espaiat[ok]).mean())
                if puntuacio > millor["puntuacio"] or (puntuacio == millor["puntuacio"] and e < millor["error"]):
                    millor = {"i": i, "j": j, "r": float(r), "coincidencies": c, "sobrants": int(sobrants),
                              "puntuacio": float(puntuacio), "error": e, "previstes": prev}
    return millor


# ------------------------------------------------------------------ cantonades i homografia

def ordenar_cantonades(punts: np.ndarray) -> np.ndarray:
    """Ordena 4 punts en el sentit de les agulles del rellotge començant per la cantonada superior esquerra
    (la de x + y més petita). Així el quadrat de destí sempre té la mateixa correspondència."""
    p = np.asarray(punts, dtype=np.float64)
    centre = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0]))]  # ordre horari en coordenades imatge
    inici = int(np.argmin(p.sum(axis=1)))
    return np.roll(p, -inici, axis=0)


def quadrat_desti(mida: int = MIDA_RECTIFICADA) -> np.ndarray:
    return np.array([[0, 0], [mida - 1, 0], [mida - 1, mida - 1], [0, mida - 1]], dtype=np.float64)


def homografia(cantonades: np.ndarray, mida: int = MIDA_RECTIFICADA) -> np.ndarray:
    """Homografia 3 × 3 (8 paràmetres) que porta les 4 cantonades al quadrat mida × mida.

    Amb 4 correspondències tenim 8 equacions per a les 8 incògnites a–h de
        u = (a·x + b·y + c) / (g·x + h·y + 1),   v = (d·x + e·y + f) / (g·x + h·y + 1).
    """
    return cv2.getPerspectiveTransform(cantonades.astype(np.float32), quadrat_desti(mida).astype(np.float32))


def rectificar(imatge: np.ndarray, H: np.ndarray, mida: int = MIDA_RECTIFICADA) -> np.ndarray:
    """Vista rectificada mida × mida: per a cada píxel del destí es calcula d'on ve amb H⁻¹ (interpolació bilineal)."""
    return cv2.warpPerspective(imatge, H, (mida, mida), flags=cv2.INTER_LINEAR)


def escala_a_matriu(t: co.Transformacio) -> np.ndarray:
    """Matriu 3 × 3 que porta punts de l'original a la còpia reduïda (x' = sx·x + px, y' = sy·y + py).

    Si H porta la còpia reduïda al quadrat, H · S porta directament l'ORIGINAL al quadrat."""
    return np.array([[t.sx, 0, t.px], [0, t.sy, t.py], [0, 0, 1]], dtype=np.float64)


def dibuixar_quadricula(eix, mida: int = MIDA_RECTIFICADA, color="yellow", gruix=1.2):
    """Superposa una quadrícula 8 × 8 regular sobre una vista rectificada (eix de matplotlib)."""
    for k in range(9):
        v = k * (mida - 1) / 8
        eix.plot([v, v], [0, mida - 1], color=color, lw=gruix)
        eix.plot([0, mida - 1], [v, v], color=color, lw=gruix)


def segment_visible(linia, amplada: int, alcada: int):
    """Extrems del tram d'una recta (rho, theta) dins la imatge, per dibuixar-la."""
    rho, th = linia
    a, b = np.cos(th), np.sin(th)
    punts = []
    for x in (0, amplada - 1):
        if abs(b) > 1e-9:
            y = (rho - a * x) / b
            if 0 <= y <= alcada - 1:
                punts.append((x, y))
    for y in (0, alcada - 1):
        if abs(a) > 1e-9:
            x = (rho - b * y) / a
            if 0 <= x <= amplada - 1:
                punts.append((x, y))
    return np.array(punts[:2]) if len(punts) >= 2 else None


# ------------------------------------------------------------------ cadena completa

@dataclass
class ResultatLocalitzacio:
    """Tots els passos intermedis, per poder-los mostrar i explicar al notebook."""
    gris: np.ndarray = None
    vores: np.ndarray = None
    linies: np.ndarray = None                     # totes les línies de Hough (rho, theta)
    familia: np.ndarray = None                    # 0/1 per a cada línia
    separacio_graus: float = np.nan               # angle entre les orientacions mitjanes de les dues famílies
    fusionades: list = field(default_factory=list)  # per família: línies fusionades
    posicions: list = field(default_factory=list)   # per família: posició sobre la transversal
    reixa: list = field(default_factory=list)       # per família: resultat de triar_reixa
    transversal: list = field(default_factory=list) # per família: recta on es mesuren les posicions
    cantonades: np.ndarray = None                 # 4 × 2 en coordenades de la imatge reduïda
    H: np.ndarray = None
    motiu_fallada: str = ""


def localitzar(imatge: np.ndarray, sigma: float = 1.5, canny=(50, 150), vots: int = 80,
               min_coincidencies: int = 7) -> ResultatLocalitzacio:
    """Aplica la cadena de passos a una imatge reduïda. Si algun pas no dona prou informació, ho anota a
    `motiu_fallada` i retorna el que s'ha pogut calcular."""
    res = ResultatLocalitzacio()
    res.gris, res.vores = vores_canny(imatge, sigma, *canny)
    res.linies = linies_hough(res.vores, vots)
    if len(res.linies) < 4:
        res.motiu_fallada = "Hough no troba prou línies"
        return res
    ys, xs = np.nonzero(res.vores)
    centre_vores = np.array([xs.mean(), ys.mean()])
    res.familia = agrupar_orientacions(res.linies)
    res.separacio_graus = separacio_families(res.linies, res.familia)
    for f in (0, 1):
        propies, altres = res.linies[res.familia == f], res.linies[res.familia == 1 - f]
        # Transversal: la línia de l'altra família més propera al centre de massa de les vores (que cau sobre el
        # tauler). Si la transversal fos lluny del tauler, petites diferències d'angle entre deteccions de la
        # mateixa línia es convertirien en posicions molt separades.
        res.transversal.append(altres[np.argmin(distancia_punt_recta(centre_vores, altres))])
        pos = posicions_sobre(propies, res.transversal[-1])
        valides = np.isfinite(pos)
        lf, pf = fusionar_linies(propies[valides], pos[valides])
        res.fusionades.append(lf); res.posicions.append(pf)
        res.reixa.append(triar_reixa(pf) if len(pf) >= 2 else {"coincidencies": 0})
    coincid = [r["coincidencies"] for r in res.reixa]
    if min(coincid) < min_coincidencies:
        res.motiu_fallada = f"cap família no té 9 línies regulars clares (coincidències {coincid[0]} i {coincid[1]} de 9)"
        return res
    vores_f = [(res.fusionades[f][res.reixa[f]["i"]], res.fusionades[f][res.reixa[f]["j"]]) for f in (0, 1)]
    punts = [interseccio(a, b) for a in vores_f[0] for b in vores_f[1]]
    res.cantonades = ordenar_cantonades(np.array(punts))
    res.H = homografia(res.cantonades)
    return res
