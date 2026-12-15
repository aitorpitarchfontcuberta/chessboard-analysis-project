"""Figures de l'etapa 4: corbes d'entrenament, deteccions sobre la foto original i retalls d'errors."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from CODI import config
from CODI.utils.visualitzacio import carregar_reduida, dibuixar_caixes

COLOR_GT = "red"
COLOR_DET = "lime"
COLOR_DET_BAIXA = "orange"
COLOR_TAULER = "deepskyblue"


def carregar_historial(ruta: Path = config.ENTRENAMENT_DETECTOR / "results.csv") -> pd.DataFrame:
    h = pd.read_csv(ruta)
    h.columns = h.columns.str.strip()
    return h


def figura_entrenament(historial: pd.DataFrame, millor: int, epoques_previstes: int, close_mosaic: int,
                       ruta: Path = None):
    """Pèrdues de train i val (caixa, classificació, DFL) i mètriques d'Ultralytics a val per època."""
    e = historial["epoch"]
    fig, eixos = plt.subplots(1, 4, figsize=(19, 4.2))
    for ax, nom, titol in zip(eixos[:3], ["box_loss", "cls_loss", "dfl_loss"],
                              ["Pèrdua de caixa (box)", "Pèrdua de classificació (cls)", "Pèrdua DFL"]):
        ax.plot(e, historial[f"train/{nom}"], "o-", ms=3, label="train")
        ax.plot(e, historial[f"val/{nom}"], "s-", ms=3, label="val")
        ax.set_title(titol, fontsize=10)
        ax.set_xlabel("època")
    ax = eixos[3]
    for col, et in [("metrics/precision(B)", "P"), ("metrics/recall(B)", "R"), ("metrics/mAP50(B)", "mAP50"),
                    ("metrics/mAP50-95(B)", "mAP50-95")]:
        ax.plot(e, historial[col], "o-", ms=3, label=et)
    ax.set_title("Mètriques d'Ultralytics a val", fontsize=10)
    ax.set_xlabel("època")
    ax.set_ylim(0.84, 1.005)
    inici_sense_mosaic = epoques_previstes - close_mosaic + 1
    for ax in eixos:
        ax.axvline(millor, color="green", ls="--", lw=1, label=f"millor època ({millor})")
        ax.axvline(e.max(), color="gray", ls=":", lw=1.2, label=f"aturada ({int(e.max())})")
        ax.set_xlim(0, epoques_previstes + 1)
        ax.axvspan(inici_sense_mosaic - 0.5, epoques_previstes + 0.5, color="gray", alpha=0.12,
                   label=f"sense mosaic ({inici_sense_mosaic}–{epoques_previstes}, no executat)")
        ax.grid(alpha=0.3)
    eixos[0].legend(fontsize=7)
    eixos[3].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    if ruta is not None:
        fig.savefig(ruta, dpi=150, bbox_inches="tight")
    return fig


def dibuixar_imatge(ax, fitxer: str, det: pd.DataFrame, gt: pd.DataFrame, llindar: float,
                    cantonades: np.ndarray = None, titol: str = "", mida_max: int = 1400, amb_conf: bool = True):
    """Foto original reduïda (eixos en píxels de l'original) amb les anotacions (vermell discontinu), les
    deteccions amb confiança >= llindar (verd), les de confiança més baixa (taronja) i el tauler (blau)."""
    im, (W, H) = carregar_reduida(config.DATASET / fitxer, mida_max)
    ax.imshow(im, extent=(0, W, H, 0))
    g = gt[gt.fitxer == fitxer]
    dibuixar_caixes(ax, g[["x", "y", "w", "h"]].to_numpy(), colors=[COLOR_GT] * len(g), gruix=1.6, estil="--")
    d = det[det.fitxer == fitxer]
    alta, baixa = d[d.conf >= llindar], d[d.conf < llindar]
    dibuixar_caixes(ax, alta[["x", "y", "w", "h"]].to_numpy(), colors=[COLOR_DET] * len(alta), gruix=1.0,
                    textos=[f"{c:.2f}" for c in alta.conf] if amb_conf else None, mida_text=5)
    dibuixar_caixes(ax, baixa[["x", "y", "w", "h"]].to_numpy(), colors=[COLOR_DET_BAIXA] * len(baixa), gruix=1.0,
                    textos=[f"{c:.3f}" for c in baixa.conf] if amb_conf else None, mida_text=5)
    if cantonades is not None:
        q = np.vstack([cantonades, cantonades[:1]])
        ax.plot(q[:, 0], q[:, 1], color=COLOR_TAULER, lw=1.2)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_title(titol, fontsize=9)
    ax.axis("off")


def retall(fitxer: str, caixa, context: float = 1.5, mida: int = 220):
    """Retall quadrat de la foto ORIGINAL al voltant d'una caixa (amb context) i la seva transformació."""
    x, y, w, h = caixa
    costat = max(w, h) * (1 + 2 * context)   # el costat més llarg de la caixa, més `context` vegades a cada banda
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(cx - costat / 2), int(cy - costat / 2)
    with Image.open(config.DATASET / fitxer) as im:
        r = im.crop((x0, y0, x0 + int(costat), y0 + int(costat))).convert("RGB")
    escala = mida / int(costat)
    return np.asarray(r.resize((mida, mida))), (x0, y0, escala)


def figura_retalls(casos: list, det: pd.DataFrame, gt: pd.DataFrame, columnes: int = 6, ruta: Path = None,
                   titol: str = ""):
    """Cada cas és un dict amb fitxer, caixa (on centrar el retall) i titol. Es dibuixen totes les anotacions
    (vermell discontinu) i deteccions (verd, amb la confiança) que cauen dins del retall."""
    files = int(np.ceil(len(casos) / columnes))
    fig, eixos = plt.subplots(files, columnes, figsize=(2.3 * columnes, 2.55 * files))
    eixos = np.atleast_1d(eixos).ravel()
    for ax, cas in zip(eixos, casos):
        im, (x0, y0, s) = retall(cas["fitxer"], cas["caixa"])
        ax.imshow(im)
        for taula, color, estil, amb_text in [(gt, COLOR_GT, "--", False), (det, COLOR_DET, "-", True)]:
            t = taula[taula.fitxer == cas["fitxer"]]
            c = t[["x", "y", "w", "h"]].to_numpy(dtype=float)
            c = np.column_stack([(c[:, 0] - x0) * s, (c[:, 1] - y0) * s, c[:, 2] * s, c[:, 3] * s])
            dibuixar_caixes(ax, c, colors=[color] * len(c), gruix=1.3, estil=estil, mida_text=6,
                            textos=[f"{v:.2f}" for v in t.conf] if amb_text else None)
        ax.set_xlim(0, im.shape[1])
        ax.set_ylim(im.shape[0], 0)
        ax.set_title(cas["titol"], fontsize=7)
        ax.axis("off")
    for ax in eixos[len(casos):]:
        ax.axis("off")
    if titol:
        fig.suptitle(titol, fontsize=10)
    fig.tight_layout()
    if ruta is not None:
        fig.savefig(ruta, dpi=150, bbox_inches="tight")
    return fig
