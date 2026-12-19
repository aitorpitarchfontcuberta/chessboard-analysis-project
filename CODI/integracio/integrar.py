"""Integració de les quatre etapes i funció d'extrem a extrem `analitzar_tauler(ruta_imatge)` (etapa 5).

Cadena per a una foto:
  1. Etapa 3: `localitzar_tauler` → cantonades del tauler, homografia H (original → vista de 512 px) i marca de fallada.
  2. Etapa 4: detector YOLO11s sobre la foto SENCERA reduïda a 1024 px (com a l'entrenament) → caixes a l'original,
     amb el llindar de confiança i la IoU de la NMS triats a l'etapa 4 (`detector_final.json`).
  3. Punt de suport de cada caixa → vista rectificada (u, v) amb H → filtratge espacial.
  4. Etapa 2: retalls de la foto ORIGINAL de les caixes conservades → CNN → classe i probabilitat (separada de la
     confiança del detector).
  5. Assignació a caselles, caselles dubtoses i matriu 8 × 8.

Per avaluar val i test fem servir les deteccions i les classificacions desades en memòria cau (mateixos pesos, mateixos
llindars) i la mateixa funció `integrar_peces`; `analitzar_tauler` torna a executar totes les etapes des de zero.
"""
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from CODI import config
from CODI.dades import coordenades as co
from CODI.deteccio.analisi import a_vista_rectificada
from CODI.deteccio.exportar_yolo import prediccions_a_original
from CODI.integracio import caselles as ca
from CODI.integracio import filtratge as fi
from CODI.integracio import suport as su


@dataclass
class ParametresIntegracio:
    """Tots els paràmetres de la integració. Els de l'etapa 4 es llegeixen de `detector_final.json`; els de l'etapa 5
    s'han triat amb validació (notebook 05) i es desen a `sistema_final.json`."""
    llindar_detector: float = 0.37
    iou_nms: float = 0.6
    fraccio_suport: float = su.FRACCIO_SUPORT
    marge_filtre: float = fi.MARGE_FILTRE
    politica_fallada: str = fi.POLITICA_FALLADA
    banda_frontera: float = ca.BANDA_FRONTERA
    llindar_dubte_classe: float = ca.LLINDAR_DUBTE_CLASSE
    origen: dict = field(default_factory=dict)

    @classmethod
    def carregar(cls, ruta: Path = config.SISTEMA_FINAL) -> "ParametresIntegracio":
        if Path(ruta).exists():
            return cls(**json.loads(Path(ruta).read_text(encoding="utf-8")))
        det = json.loads(config.DETECTOR_FINAL.read_text(encoding="utf-8"))
        return cls(llindar_detector=det["llindar_confianca"], iou_nms=det["iou_nms"])

    def desar(self, ruta: Path = config.SISTEMA_FINAL) -> None:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        Path(ruta).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ passos comuns (memòria cau i extrem a extrem)

def posar_al_tauler(peces: pd.DataFrame, H: np.ndarray, fraccio: float) -> pd.DataFrame:
    """Afegeix els punts de suport a l'original (x_suport, y_suport) i a la vista rectificada (u, v) d'UNA imatge."""
    p = peces.copy()
    s = su.punt_suport(p[["x", "y", "w", "h"]].to_numpy(), fraccio)
    p["x_suport"], p["y_suport"] = s[:, 0], s[:, 1]
    uv = a_vista_rectificada(s, H) if len(p) else np.zeros((0, 2))
    p["u"], p["v"] = uv[:, 0], uv[:, 1]
    return p


def filtrar(peces: pd.DataFrame, par: ParametresIntegracio) -> pd.DataFrame:
    """Afegeix `dins` (el punt cau dins del tauler ampliat amb el marge) i `conservada` (passa el filtre)."""
    p = peces.copy()
    p["dins"] = fi.dins_tauler(p[["u", "v"]].to_numpy(), par.marge_filtre) if len(p) else np.zeros(0, bool)
    p["conservada"] = fi.conservar(p, par.marge_filtre, par.politica_fallada) if len(p) else np.zeros(0, bool)
    return p


def col_locar(conservades: pd.DataFrame, par: ParametresIntegracio) -> pd.DataFrame:
    """Caselles i marques de dubte de les peces conservades d'UNA imatge (cal p_classe). Les peces d'un tauler fallat
    que no hem filtrat i que cauen fora del tauler ampliat no es col·loquen (sense_casella)."""
    dins = conservades[conservades.dins.astype(bool)]
    fora = conservades[~conservades.dins.astype(bool)].copy()
    p = ca.assignar_conjunt(dins)
    if len(fora):   # només passa amb taulers fallats que no hem filtrat
        fora[["fila", "columna", "fila_natural", "columna_natural"]] = -1
        fora["moguda"], fora["sense_casella"] = False, True
        fora["dist_frontera"] = ca.distancia_frontera(fora[["u", "v"]].to_numpy())
        p = pd.concat([p, fora]).loc[conservades.index]
    return ca.marcar_dubtoses(p, par.banda_frontera, par.llindar_dubte_classe)


def avisos(peces: pd.DataFrame, tauler_fallat: bool, motiu_tauler: str = "") -> list:
    """Avisos sobre la fiabilitat de la matriu d'UNA imatge (no canvien cap resultat; són per a qui la llegeix)."""
    a = []
    if tauler_fallat:
        a.append(f"tauler marcat com a fallada a l'etapa 3 ({motiu_tauler}): la matriu no és fiable")
    n_fora = int((~peces.dins).sum()) if len(peces) else 0
    if n_fora:
        a.append(f"{n_fora} deteccions amb el punt de suport fora del tauler"
                 + (" (no filtrades: tauler fallat)" if tauler_fallat else " (filtrades)"))
    c = peces[peces.conservada] if len(peces) else peces
    n_vora = int((su.caselles_fora(c[["u", "v"]].to_numpy()) > 0).sum()) if len(c) else 0
    if n_vora and not tauler_fallat:
        a.append(f"{n_vora} peces amb el punt de suport dins del marge, fora de la quadrícula: "
                 "el quadrilàter pot estar desplaçat")
    n_mog = int(c.moguda.sum()) if "moguda" in c else 0
    if n_mog:
        a.append(f"{n_mog} peces mogudes de casella per conflictes")
    return a


# ------------------------------------------------------------------ extrem a extrem

@dataclass
class ResultatTauler:
    fitxer: str
    matriu: np.ndarray          # 8 × 8 d'abreviatures («·» buida)
    dubtoses: np.ndarray        # 8 × 8 booleana
    peces: pd.DataFrame         # una fila per detecció acceptada pel detector (conservades o no)
    tauler: object              # TaulerLocalitzat de l'etapa 3
    avisos: list
    temps: dict

    def text(self) -> str:
        return ca.text_matriu(self.matriu, self.dubtoses)


class SistemaEscacs:
    """Carrega una sola vegada el detector, el classificador i els paràmetres, i analitza fotos senceres."""

    def __init__(self, parametres: ParametresIntegracio = None):
        from CODI.classificacio.classificador import ClassificadorPeces
        from CODI.deteccio.inferencia import carregar_detector
        self.par = parametres or ParametresIntegracio.carregar()
        self.detector = carregar_detector()
        self.classificador = ClassificadorPeces.carregar()

    def detectar(self, imatge_bgr: np.ndarray) -> pd.DataFrame:
        """Detector sobre la foto sencera reduïda a 1024 px amb marges (el mateix redimensionat que a l'exportació,
        sense la compressió JPEG); caixes tornades a l'original."""
        reduida, t = co.redimensionar_amb_padding(imatge_bgr, config.MIDA_DETECTOR)
        r = self.detector.predict(reduida, imgsz=config.MIDA_DETECTOR, conf=self.par.llindar_detector,
                                  iou=self.par.iou_nms, max_det=300, verbose=False)[0]
        caixes = prediccions_a_original(r.boxes.xyxy.cpu().numpy().astype(np.float64), t)
        return pd.DataFrame({"x": caixes[:, 0], "y": caixes[:, 1], "w": caixes[:, 2], "h": caixes[:, 3],
                             "conf": r.boxes.conf.cpu().numpy().astype(np.float64)})

    def analitzar(self, ruta_imatge) -> ResultatTauler:
        from CODI.tauler.localitzador import localitzar_tauler
        ruta = Path(ruta_imatge)
        temps = {}
        t0 = time.time()
        tauler = localitzar_tauler(ruta)
        temps["tauler"] = time.time() - t0
        if tauler.H is None:
            raise RuntimeError(f"{ruta.name}: no s'ha trobat cap quadrilàter ({tauler.motiu})")
        t0 = time.time()
        bgr = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        peces = self.detectar(bgr)
        temps["deteccio"] = time.time() - t0
        peces["fitxer"] = ruta.name
        peces["tauler_fallat"] = tauler.fallada
        peces = filtrar(posar_al_tauler(peces, tauler.H, self.par.fraccio_suport), self.par)
        t0 = time.time()
        cons = peces[peces.conservada].copy()
        r = self.classificador.classificar_caixes(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                                  cons[["x", "y", "w", "h"]].to_numpy())
        cons["etiqueta_pred"], cons["abreviatura_pred"] = r.etiqueta.to_numpy(), r.abreviatura.to_numpy()
        cons["p_classe"] = r.confianca_classe.to_numpy(dtype=float)
        temps["classificacio"] = time.time() - t0
        cons = col_locar(cons, self.par)
        peces = peces.join(cons[[c for c in cons.columns if c not in peces.columns]])
        matriu, dubtoses = ca.construir_matriu(cons)
        return ResultatTauler(ruta.name, matriu, dubtoses, peces, tauler,
                              avisos(peces.fillna({"moguda": False}), tauler.fallada, tauler.motiu), temps)


_SISTEMA = None


def analitzar_tauler(ruta_imatge, mostrar: bool = True, ruta_figura: Path = None, retornar_detall: bool = False):
    """Foto d'un tauler → matriu 8 × 8 (abreviatures, «·» buida) + figura.

    Encadena les quatre etapes (tauler, detector, filtre i classificador, caselles). La primera crida carrega els
    models (uns segons); les següents els reutilitzen. Retorna (matriu, figura) o, amb `retornar_detall=True`,
    (matriu, figura, ResultatTauler)."""
    global _SISTEMA
    from CODI.integracio.figures import figura_resultat
    if _SISTEMA is None:
        _SISTEMA = SistemaEscacs()
    r = _SISTEMA.analitzar(ruta_imatge)
    fig = figura_resultat(r, ruta=ruta_figura, ruta_imatge=Path(ruta_imatge))
    if mostrar:
        print(r.fitxer)
        print(r.text())
        for a in r.avisos:
            print("Avís:", a)
    return (r.matriu, fig, r) if retornar_detall else (r.matriu, fig)


# ------------------------------------------------------------------ conjunts sencers (val, test) des de la memòria cau

def integrar_conjunt(deteccions: pd.DataFrame, cantonades: pd.DataFrame, par: ParametresIntegracio,
                     etiquetes_conegudes: bool = True) -> pd.DataFrame:
    """Aplica els passos 3–5 a totes les imatges d'una taula de deteccions acceptades i ja classificades (columnes
    fitxer, x, y, w, h, conf, etiqueta_pred, abreviatura_pred, p_classe). Amb `etiquetes_conegudes=False` (caixes
    anotades com a referència) cal la columna `abreviatura` i es fa servir p_classe = 1.
    Retorna una fila per detecció, amb el mateix índex que l'entrada."""
    from CODI.tauler.localitzador import homografia_de_fila
    cant = cantonades.set_index("fitxer")
    parts = []
    for f, d in deteccions.groupby("fitxer", sort=False):
        fila = cant.loc[f]
        d = d.copy()
        d["tauler_fallat"] = bool(fila.fallada)
        if not etiquetes_conegudes:
            d["abreviatura_pred"], d["p_classe"] = d.abreviatura, 1.0
        d = filtrar(posar_al_tauler(d, homografia_de_fila(fila), par.fraccio_suport), par)
        c = col_locar(d[d.conservada], par)
        parts.append(d.join(c[[k for k in c.columns if k not in d.columns]]))
    sortida = pd.concat(parts).loc[deteccions.index]
    sortida["moguda"] = sortida.moguda.fillna(False).astype(bool)
    sortida["sense_casella"] = sortida.sense_casella.fillna(False).astype(bool)
    sortida["dubtosa"] = sortida.dubtosa.fillna(False).astype(bool)
    return sortida


def matrius_conjunt(peces: pd.DataFrame, columna: str = "abreviatura_pred") -> dict:
    """{fitxer: (matriu, dubtoses)} amb les peces conservades de cada imatge."""
    return {f: ca.construir_matriu(p[p.conservada.astype(bool)], columna) for f, p in peces.groupby("fitxer")}


def comparar_matrius(predites: dict, referencia: dict) -> pd.DataFrame:
    """Compara, casella a casella, les matrius del sistema amb les de referència (caixes i classes ANOTADES, mateix
    tauler i mateixes regles). Una fila per imatge amb els recomptes de diferències per tipus."""
    files = []
    for f, (mr, _) in referencia.items():
        mp, dub = predites.get(f, (np.full((8, 8), ca.BUIDA, dtype=object), np.zeros((8, 8), bool)))
        buida_r, buida_p = mr == ca.BUIDA, mp == ca.BUIDA
        files.append({"fitxer": f, "caselles_iguals": int((mr == mp).sum()),
                      "peca_absent": int((~buida_r & buida_p).sum()),      # a la referència hi ha peça; al sistema no
                      "peca_sobrant": int((buida_r & ~buida_p).sum()),     # el sistema hi posa una peça que no hi és
                      "classe_diferent": int((~buida_r & ~buida_p & (mr != mp)).sum()),
                      "diferents_dubtoses": int(((mr != mp) & dub).sum()),
                      "dubtoses": int(dub.sum())})
    t = pd.DataFrame(files)
    t["identica"] = t.caselles_iguals == 64
    return t


def precisio_per_casella(predites: dict, referencia: dict) -> pd.Series:
    """Percentatge de caselles correctes sobre 64 × nombre d'imatges, comparant cada matriu del sistema amb la de
    referència (mateixa convenció que `comparar_matrius`). Separa les caselles buides i les ocupades segons la
    referència: una casella buida és correcta si el sistema també la deixa buida; una d'ocupada, si el sistema hi
    posa la mateixa peça (tipus + color)."""
    n = {"total": 0, "correctes": 0, "buides": 0, "buides_ok": 0, "ocupades": 0, "ocupades_ok": 0}
    for f, (mr, _) in referencia.items():
        mp = predites.get(f, (np.full((8, 8), ca.BUIDA, dtype=object), None))[0]
        buida = mr == ca.BUIDA
        igual = mr == mp
        n["total"] += 64
        n["correctes"] += int(igual.sum())
        n["buides"] += int(buida.sum())
        n["buides_ok"] += int((buida & igual).sum())
        n["ocupades"] += int((~buida).sum())
        n["ocupades_ok"] += int((~buida & igual).sum())
    return pd.Series({"imatges": len(referencia), "caselles": n["total"], "correctes": n["correctes"],
                      "precisio": n["correctes"] / n["total"],
                      "buides": n["buides"], "buides_correctes": n["buides_ok"],
                      "precisio_buides": n["buides_ok"] / n["buides"],
                      "ocupades": n["ocupades"], "ocupades_correctes": n["ocupades_ok"],
                      "precisio_ocupades": n["ocupades_ok"] / n["ocupades"],
                      "matrius_identiques": sum(bool((mr == predites[f][0]).all()) if f in predites else False
                                                for f, (mr, _) in referencia.items())})
