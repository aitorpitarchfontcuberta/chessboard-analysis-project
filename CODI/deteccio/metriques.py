"""Mètriques pròpies del detector: P, R i F1 amb IoU >= 0,5 i emparellament u a u (etapa 4).

Protocol (el mateix per a totes les comparacions):
  * Deteccions i anotacions al MATEIX sistema de coordenades: la foto original, caixes COCO [x, y, w, h].
  * Emparellament per imatge, VORAÇ PER CONFIANÇA: recorrem les deteccions de més a menys confiança i cadascuna
    s'emporta l'anotació encara lliure amb què té més IoU, si aquesta IoU és >= 0,5. Una anotació ja emparellada
    no pot justificar una segona detecció (u a u): aquella segona detecció és un fals positiu (un «duplicat»).
  * TP = deteccions emparellades; FP = deteccions sense parella; FN = anotacions sense parella.
  * Recomptes AGREGATS GLOBALMENT: sumem TP, FP i FN de totes les imatges i després calculem
        P = TP / (TP + FP),   R = TP / (TP + FN),   F1 = 2·P·R / (P + R).
    No fem la mitjana per imatge ni per classe (només n'hi ha una).

Propietat útil: com que l'emparellament processa les deteccions per confiança decreixent, el que passa amb una
detecció només depèn de les que tenen més confiança. Per tant, aplicar un llindar de confiança c equival a quedar-se
amb el prefix de la llista ordenada: n'hi ha prou d'emparellar UNA vegada (amb el llindar més baix) per obtenir
TP, FP i FN a qualsevol llindar. La funció `comprovar_prefix` ho verifica numèricament.
"""
import numpy as np
import pandas as pd

LLINDAR_IOU = 0.5
IOU_MAL_LOCALITZADA = 0.1   # FP amb 0,1 <= IoU < 0,5 amb alguna anotació: caixa sobre una peça però mal ajustada


def iou_matriu(a, b) -> np.ndarray:
    """IoU entre totes les parelles de caixes COCO [x, y, w, h]: matriu (len(a) x len(b))."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ax0, ay0, ax1, ay1 = a[:, 0, None], a[:, 1, None], (a[:, 0] + a[:, 2])[:, None], (a[:, 1] + a[:, 3])[:, None]
    bx0, by0, bx1, by1 = b[None, :, 0], b[None, :, 1], (b[:, 0] + b[:, 2])[None], (b[:, 1] + b[:, 3])[None]
    inter = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None) * \
        np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    unio = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(unio > 0, inter / np.maximum(unio, 1e-12), 0.0)


def emparellar_imatge(det, conf, gt, llindar_iou: float = LLINDAR_IOU):
    """Emparellament voraç per confiança d'una imatge.

    Retorna (per_deteccio, per_anotacio):
      per_deteccio: dict d'arrays en l'ordre ORIGINAL de les deteccions: tp (bool), gt (índex o -1),
                    iou_gt (IoU amb l'anotació emparellada), iou_max (IoU màxima amb qualsevol anotació),
                    gt_max (anotació amb la IoU màxima)
      per_anotacio: dict d'arrays: detectada (bool), det (índex de la detecció o -1), conf_det, iou_det
    """
    det = np.asarray(det, dtype=np.float64).reshape(-1, 4)
    conf = np.asarray(conf, dtype=np.float64).reshape(-1)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
    n, m = len(det), len(gt)
    iou = iou_matriu(det, gt) if n and m else np.zeros((n, m))
    tp = np.zeros(n, bool)
    gt_de_det = np.full(n, -1)
    iou_gt = np.zeros(n)
    det_de_gt = np.full(m, -1)
    lliure = np.ones(m, bool)
    for i in np.argsort(-conf, kind="stable"):
        if not m:
            break
        candidates = np.where(lliure, iou[i], -1.0)
        j = int(candidates.argmax())
        if candidates[j] >= llindar_iou:
            tp[i], gt_de_det[i], iou_gt[i] = True, j, iou[i, j]
            det_de_gt[j] = i
            lliure[j] = False
    per_det = {"tp": tp, "gt": gt_de_det, "iou_gt": iou_gt,
               "iou_max": iou.max(1) if m else np.zeros(n), "gt_max": iou.argmax(1) if m else np.full(n, -1)}
    per_gt = {"detectada": det_de_gt >= 0, "det": det_de_gt,
              "conf_det": np.where(det_de_gt >= 0, conf[np.maximum(det_de_gt, 0)] if n else 0, np.nan),
              "iou_det": np.where(det_de_gt >= 0, iou[np.maximum(det_de_gt, 0), np.arange(m)] if n else 0, np.nan)}
    return per_det, per_gt


def emparellar(deteccions: pd.DataFrame, anotacions: pd.DataFrame, llindar_iou: float = LLINDAR_IOU,
               conf_min: float = 0.0):
    """Emparella totes les imatges. `deteccions` i `anotacions` tenen columnes fitxer, x, y, w, h
    (i `conf` les deteccions). Retorna còpies amb columnes afegides:

      deteccions: tp, idx_gt (índex de fila de l'anotació emparellada), iou_gt, iou_max, tipus
                  (tipus = 'TP', 'duplicat' (IoU >= 0,5 amb una anotació que ja tenia una detecció de més
                  confiança), 'mal_localitzada' (0,1 <= IoU màx. < 0,5) o 'fons' (IoU màx. < 0,1))
      anotacions: detectada, conf_det, iou_det
    """
    d = deteccions[deteccions.conf >= conf_min].copy()
    g = anotacions.copy()
    for col, v in [("tp", False), ("idx_gt", -1), ("iou_gt", 0.0), ("iou_max", 0.0)]:
        d[col] = v
    g["detectada"], g["conf_det"], g["iou_det"] = False, np.nan, np.nan
    grups_d = dict(tuple(d.groupby("fitxer")))
    for f, gg in g.groupby("fitxer"):
        dd = grups_d.get(f)
        if dd is None:
            continue
        pd_, pg = emparellar_imatge(dd[["x", "y", "w", "h"]].to_numpy(), dd.conf.to_numpy(),
                                    gg[["x", "y", "w", "h"]].to_numpy(), llindar_iou)
        d.loc[dd.index, "tp"] = pd_["tp"]
        d.loc[dd.index, "idx_gt"] = np.where(pd_["gt"] >= 0, gg.index.to_numpy()[np.maximum(pd_["gt"], 0)], -1)
        d.loc[dd.index, "iou_gt"] = pd_["iou_gt"]
        d.loc[dd.index, "iou_max"] = pd_["iou_max"]
        g.loc[gg.index, "detectada"] = pg["detectada"]
        g.loc[gg.index, "conf_det"] = pg["conf_det"]
        g.loc[gg.index, "iou_det"] = pg["iou_det"]
    d["tipus"] = np.select([d.tp, d.iou_max >= llindar_iou, d.iou_max >= IOU_MAL_LOCALITZADA],
                           ["TP", "duplicat", "mal_localitzada"], "fons")
    return d, g


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"TP": int(tp), "FP": int(fp), "FN": int(fn), "P": p, "R": r, "F1": f1}


def recomptes(det_emparellades: pd.DataFrame, n_anotacions: int, conf_min: float = 0.0) -> dict:
    """P, R, F1 agregats globalment amb les deteccions de confiança >= conf_min (vegeu la propietat del prefix)."""
    d = det_emparellades[det_emparellades.conf >= conf_min]
    tp = int(d.tp.sum())
    return prf(tp, len(d) - tp, n_anotacions - tp)


def corba_llindar(det_emparellades: pd.DataFrame, n_anotacions: int, llindars=None) -> pd.DataFrame:
    """P, R, F1 (i recomptes) per a cada llindar de confiança."""
    llindars = np.round(np.arange(0.01, 1.0, 0.01), 2) if llindars is None else llindars
    return pd.DataFrame([{"llindar": c, **recomptes(det_emparellades, n_anotacions, c)} for c in llindars])


def comprovar_prefix(deteccions, anotacions, det_emparellades, llindars=(0.1, 0.25, 0.5, 0.75, 0.9)) -> bool:
    """Comprova que emparellar de nou amb un llindar dona el mateix que tallar l'emparellament complet."""
    n = len(anotacions)
    for c in llindars:
        d_c, _ = emparellar(deteccions, anotacions, conf_min=c)
        if recomptes(d_c, n) != recomptes(det_emparellades, n, c):
            return False
    return True


def ap50(det_emparellades: pd.DataFrame, n_anotacions: int) -> float:
    """Average precision a IoU 0,5 amb les mateixes deteccions i el mateix emparellament.

    Ordenem totes les deteccions per confiança, calculem la precisió i el recall acumulats, fem l'envolupant
    (la precisió a cada recall és la màxima a recalls iguals o superiors) i en fem la mitjana a 101 valors de recall
    (0, 0,01, ..., 1), com COCO i Ultralytics.
    """
    d = det_emparellades.sort_values("conf", ascending=False, kind="stable")
    tpc = np.cumsum(d.tp.to_numpy())
    fpc = np.cumsum(~d.tp.to_numpy())
    recall = tpc / max(n_anotacions, 1)
    precisio = tpc / np.maximum(tpc + fpc, 1)
    # Sentinelles i envolupant: la precisió a cada punt és la màxima a partir d'aquell punt
    mpre = np.concatenate([[1.0], precisio, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    # Per a cada recall objectiu, la precisió de la primera detecció que l'assoleix (0 si no s'assoleix mai)
    x = np.linspace(0, 1, 101)
    return float(mpre[1 + np.searchsorted(recall, x, side="left")].mean())
