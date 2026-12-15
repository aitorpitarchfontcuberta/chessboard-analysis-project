"""Classificació de les deteccions amb la CNN de l'etapa 2 i avaluació del sistema complet (etapa 5).

Classificació: per a cada detecció acceptada (confiança del detector >= llindar de l'etapa 4) retallem la caixa de
la foto ORIGINAL amb el mateix procediment que a l'etapa 2 (`ClassificadorPeces.classificar_caixes`: marge del 10 %,
marges grisos fins a quadrat, 64 px) i la classifiquem. Desem dues puntuacions SEPARADES:
  * `conf`: confiança del detector («hi ha una peça»), de l'etapa 4;
  * `p_classe`: probabilitat de la classe predita segons la CNN («és aquesta peça»).
No les combinem: responen preguntes diferents i ens interessa saber quina de les dues falla.

Avaluació del sistema complet (mateix protocol que l'etapa 4: IoU >= 0,5, emparellament u a u voraç per confiança
del detector, recomptes agregats globalment):
  * emparellem geomètricament les deteccions CONSERVADES pel filtre amb les anotacions;
  * una detecció és TP del sistema si té parella **i** la classe predita (tipus + color) és la de l'anotació;
  * una detecció emparellada amb la classe equivocada compta com a FP (la peça que diem no hi és) **i** la seva
    anotació com a FN (la peça que hi és no l'hem trobada).
Ho comprovem també amb l'emparellament «per classe» (només s'emparellen deteccions i anotacions de la mateixa classe).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from CODI import config
from CODI.classificacio.retalls import llegir_imatge_rgb
from CODI.dades import etiquetes as et
from CODI.deteccio import metriques as me


# ------------------------------------------------------------------ classificació de les deteccions

def _classificar_imatge(clf, fitxer: str, caixes: np.ndarray) -> pd.DataFrame:
    r = clf.classificar_caixes(llegir_imatge_rgb(config.DATASET / fitxer), caixes)
    probs = np.stack(r.probabilitats.to_numpy()) if len(r) else np.zeros((0, et.N_CLASSES))
    segona = np.sort(probs, axis=1)[:, -2] if len(r) else np.zeros(0)
    return pd.DataFrame({"etiqueta_pred": r.etiqueta.to_numpy(), "abreviatura_pred": r.abreviatura.to_numpy(),
                         "p_classe": r.confianca_classe.to_numpy(), "p_segona": segona})


def classificar_deteccions(deteccions: pd.DataFrame, clf=None, n_processos: int = 4) -> pd.DataFrame:
    """Classifica les caixes (columnes fitxer, x, y, w, h) imatge per imatge. Cada foto es llegeix una sola vegada a
    resolució completa. Retorna la taula d'entrada amb etiqueta_pred, abreviatura_pred, p_classe i p_segona."""
    from joblib import Parallel, delayed
    from CODI.classificacio.classificador import ClassificadorPeces

    clf = clf or ClassificadorPeces.carregar()
    grups = list(deteccions.groupby("fitxer").indices.items())
    resultats = Parallel(n_jobs=n_processos, prefer="threads")(
        delayed(_classificar_imatge)(clf, f, deteccions[["x", "y", "w", "h"]].to_numpy()[pos]) for f, pos in grups)
    sortida = deteccions.copy()
    for col in ["etiqueta_pred", "abreviatura_pred", "p_classe", "p_segona"]:
        sortida[col] = None
    for (_, pos), r in zip(grups, resultats):
        for col in r.columns:
            sortida.iloc[pos, sortida.columns.get_loc(col)] = r[col].to_numpy()
    return sortida.astype({"etiqueta_pred": int, "p_classe": float, "p_segona": float})


def classificacions_en_cache(deteccions: pd.DataFrame, ruta: Path = config.CLASSIFICACIO_DETECCIONS,
                             forcar: bool = False) -> pd.DataFrame:
    """Llegeix la classificació de les deteccions de la memòria cau o la calcula i la desa."""
    if ruta.exists() and not forcar:
        cache = pd.read_csv(ruta)
        if len(cache) == len(deteccions) and np.allclose(cache[["x", "y", "w", "h"]], deteccions[["x", "y", "w", "h"]]):
            return cache
    ruta.parent.mkdir(parents=True, exist_ok=True)
    resultat = classificar_deteccions(deteccions)
    resultat.to_csv(ruta, index=False)
    return resultat


# ------------------------------------------------------------------ anotacions amb etiqueta

def anotacions_amb_etiqueta(anotacions: pd.DataFrame) -> pd.DataFrame:
    """Afegeix l'etiqueta 0–11, l'abreviatura, el tipus i el color a les anotacions COCO."""
    a = anotacions.copy()
    a["etiqueta"] = a.categoria_coco.map(et.COCO_A_ETIQUETA).astype(int)
    a["abreviatura"] = [et.ABREVIATURES[e] for e in a.etiqueta]
    return a


# ------------------------------------------------------------------ sistema complet

def avaluar_sistema(det: pd.DataFrame, anotacions: pd.DataFrame) -> tuple:
    """Emparella les deteccions (conservades) amb les anotacions i hi afegeix la correcció de la classe.

    Retorna (deteccions, anotacions, recomptes) amb:
      deteccions: tp_geo (té parella), etiqueta_gt, classe_ok, tp_sistema
      anotacions: trobada (té una detecció amb la classe correcta)
      recomptes: P, R, F1 del sistema (classe inclosa) i del detector sol (sense mirar la classe)."""
    d, g = me.emparellar(det, anotacions)
    d["tp_geo"] = d.tp
    d["etiqueta_gt"] = np.where(d.idx_gt >= 0, g.etiqueta.reindex(d.idx_gt).to_numpy(), -1).astype(int)
    d["classe_ok"] = d.tp_geo & (d.etiqueta_gt == d.etiqueta_pred)
    d["tp_sistema"] = d.classe_ok
    ok = d[d.tp_sistema]
    g["trobada"] = g.index.isin(ok.idx_gt)
    tp = int(d.tp_sistema.sum())
    recomptes = {"sistema": me.prf(tp, len(d) - tp, len(g) - tp),
                 "detector": me.prf(int(d.tp_geo.sum()), int((~d.tp_geo).sum()), int((~g.detectada).sum()))}
    return d, g, recomptes


def avaluar_sistema_per_classe(det: pd.DataFrame, anotacions: pd.DataFrame) -> dict:
    """Variant: emparellament voraç només entre deteccions i anotacions de la MATEIXA classe."""
    tp = 0
    for e in range(et.N_CLASSES):
        dd = det[det.etiqueta_pred == e]
        gg = anotacions[anotacions.etiqueta == e]
        if len(dd) and len(gg):
            d, _ = me.emparellar(dd, gg)
            tp += int(d.tp.sum())
    return me.prf(tp, len(det) - tp, len(anotacions) - tp)


def tipus_error_classe(etiqueta_gt: int, etiqueta_pred: int) -> str:
    """'tipus', 'color' o 'tipus+color' per a una classificació errònia."""
    etiqueta_gt, etiqueta_pred = int(etiqueta_gt), int(etiqueta_pred)
    tipus = et.TIPUS_CLASSE[etiqueta_gt] != et.TIPUS_CLASSE[etiqueta_pred]
    color = et.COLOR_CLASSE[etiqueta_gt] != et.COLOR_CLASSE[etiqueta_pred]
    return "tipus+color" if tipus and color else ("tipus" if tipus else "color")


def fonts_error(det_tots: pd.DataFrame, anotacions: pd.DataFrame, conservades: np.ndarray) -> dict:
    """Desglossa els errors del sistema per l'etapa que els provoca.

    `det_tots`: TOTES les deteccions acceptades pel llindar (abans del filtre), amb la classificació.
    `conservades`: màscara del filtre. Emparellem dues vegades: sense filtre (per saber què ha fet el filtre) i amb
    el filtre (el sistema). Per a cada anotació no trobada (FN del sistema):
      * detecció:     cap detecció acceptada no l'emparella, ni abans del filtre;
      * filtratge:    abans del filtre tenia parella, però el filtre l'ha tret;
      * classificació (tipus / color): té parella després del filtre, però la classe és equivocada.
    Per a cada FP del sistema: detecció (duplicat, mal localitzada, fons) o classificació."""
    d0, g0 = me.emparellar(det_tots, anotacions)
    d1, g1, rec = avaluar_sistema(det_tots[np.asarray(conservades, dtype=bool)], anotacions)
    fn = []
    for i in g1.index[~g1.trobada]:
        if not g0.loc[i, "detectada"]:
            fn.append("detecció")
        elif not g1.loc[i, "detectada"]:
            fn.append("filtratge")
        else:
            dd = d1[d1.idx_gt == i].iloc[0]
            fn.append("classificació (" + tipus_error_classe(int(dd.etiqueta_gt), int(dd.etiqueta_pred)) + ")")
    fp = []
    for _, dd in d1[~d1.tp_sistema].iterrows():
        fp.append(f"detecció ({dd.tipus})" if not dd.tp_geo else
                  "classificació (" + tipus_error_classe(int(dd.etiqueta_gt), int(dd.etiqueta_pred)) + ")")
    return {"recomptes": rec, "FN": pd.Series(fn, dtype=object).value_counts(),
            "FP": pd.Series(fp, dtype=object).value_counts(), "det": d1, "gt": g1, "det_sense_filtre": d0,
            "gt_sense_filtre": g0}
