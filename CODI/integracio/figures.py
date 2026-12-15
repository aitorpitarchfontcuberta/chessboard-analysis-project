"""Figures de l'etapa 5: punt de suport, resultat d'una foto (original, vista rectificada i diagrama 8 × 8)."""
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from CODI import config
from CODI.classificacio.retalls import llegir_imatge_rgb
from CODI.integracio import suport as su
from CODI.integracio.caselles import BUIDA
from CODI.tauler import localitzacio as lo
from CODI.utils.visualitzacio import carregar_reduida, dibuixar_caixes

COLOR_TAULER = "deepskyblue"
COLOR_CONSERVADA = "lime"
COLOR_FILTRADA = "red"
COLOR_DUBTE = "orange"
COLORS_PUNTS = {"centre": "red", "base (f = 0)": "deepskyblue", "suport": "lime"}


def _quadrilater(ax, cantonades, **kw):
    q = np.vstack([cantonades, cantonades[:1]])
    ax.plot(q[:, 0], q[:, 1], color=COLOR_TAULER, lw=kw.get("lw", 1.2))


def figura_punts_suport(casos: list, anotacions, cantonades, fraccio: float = su.FRACCIO_SUPORT,
                        ruta: Path = None):
    """Per a cada imatge (dict amb fitxer, titol i opcionalment zona [x0, y0, x1, y1] de l'original): a dalt, la foto
    amb les caixes anotades i tres punts per caixa (centre, base i punt de suport); a baix, la vista rectificada amb la
    quadrícula i els mateixos punts portats amb H."""
    cant = cantonades.set_index("fitxer")
    fig, eixos = plt.subplots(2, len(casos), figsize=(4.2 * len(casos), 8.6))
    eixos = np.asarray(eixos).reshape(2, -1)
    for k, cas in enumerate(casos):
        f = cas["fitxer"]
        g = anotacions[anotacions.fitxer == f]
        c = g[["x", "y", "w", "h"]].to_numpy()
        punts = {"centre": su.punt_centre(c), "base (f = 0)": su.punt_suport(c, 0.0), "suport": su.punt_suport(c, fraccio)}
        im, (W, Hh) = carregar_reduida(config.DATASET / f, 1600)
        ax = eixos[0, k]
        ax.imshow(im, extent=(0, W, Hh, 0))
        dibuixar_caixes(ax, c, colors=["white"] * len(c), gruix=0.7)
        _quadrilater(ax, np.array([[cant.loc[f, f"x{i}"], cant.loc[f, f"y{i}"]] for i in range(4)]))
        for nom, p in punts.items():
            ax.scatter(p[:, 0], p[:, 1], s=9, color=COLORS_PUNTS[nom], label=nom, zorder=3, edgecolors="black",
                       linewidths=0.3)
        x0, y0, x1, y1 = cas.get("zona", (0, 0, W, Hh))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_title(cas["titol"], fontsize=9)
        ax.axis("off")
        H = np.array([[cant.loc[f, f"h{a}{b}"] for b in range(3)] for a in range(3)])
        ax = eixos[1, k]
        ax.imshow(lo.rectificar(llegir_imatge_rgb(config.DATASET / f), H))
        lo.dibuixar_quadricula(ax, color="yellow", gruix=0.8)
        for nom, p in punts.items():
            uv = su.a_vista_rectificada(p, H)
            ax.scatter(uv[:, 0], uv[:, 1], s=12, color=COLORS_PUNTS[nom], zorder=3, edgecolors="black",
                       linewidths=0.3)
        ax.set_xlim(-40, 552)
        ax.set_ylim(552, -40)
        ax.set_title("vista rectificada", fontsize=8)
        ax.axis("off")
    eixos[0, 0].legend(loc="lower left", fontsize=7, framealpha=0.85)
    fig.tight_layout()
    if ruta is not None:
        fig.savefig(ruta, dpi=150, bbox_inches="tight")
    return fig


def dibuixar_diagrama(ax, matriu: np.ndarray, dubtoses: np.ndarray = None, titol: str = ""):
    """Diagrama 8 × 8: caselles alternes clares/fosques, peces blanques en caixa blanca i negres en caixa negra;
    les caselles dubtoses, amb vora taronja. Fila 0 a dalt, columna 0 a l'esquerra (com la vista rectificada)."""
    for f in range(8):
        for c in range(8):
            ax.add_patch(patches.Rectangle((c, f), 1, 1, color="#ecd9b5" if (f + c) % 2 == 0 else "#b58863"))
            text = matriu[f, c]
            if text != BUIDA:
                blanca = text.endswith("B")
                ax.text(c + 0.5, f + 0.5, text, ha="center", va="center", fontsize=8.5, fontweight="bold",
                        color="black" if blanca else "white",
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="white" if blanca else "black",
                                  edgecolor="black", lw=0.5))
            if dubtoses is not None and dubtoses[f, c]:
                ax.add_patch(patches.Rectangle((c + 0.04, f + 0.04), 0.92, 0.92, fill=False, edgecolor=COLOR_DUBTE,
                                               lw=2.2))
    ax.set_xlim(0, 8)
    ax.set_ylim(8, 0)
    ax.set_xticks(np.arange(8) + 0.5, range(8), fontsize=7)
    ax.set_yticks(np.arange(8) + 0.5, range(8), fontsize=7)
    ax.tick_params(length=0)
    ax.set_aspect("equal")
    ax.set_title(titol, fontsize=9)


def dibuixar_resultat(eixos, fitxer: str, peces, cantonades, H, matriu, dubtoses, titol: str = "",
                      ruta_imatge: Path = None):
    """Tres panells: foto amb el tauler i les deteccions (verd conservades amb la classe predita, vermell filtrades,
    punt de suport), vista rectificada amb la quadrícula i els punts, i diagrama 8 × 8."""
    ruta_imatge = ruta_imatge or config.DATASET / fitxer
    im, (W, Hh) = carregar_reduida(ruta_imatge, 1400)
    ax = eixos[0]
    ax.imshow(im, extent=(0, W, Hh, 0))
    _quadrilater(ax, cantonades)
    cons = peces[peces.conservada.astype(bool)]
    fil = peces[~peces.conservada.astype(bool)]
    colors = [COLOR_DUBTE if d else COLOR_CONSERVADA for d in cons.get("dubtosa", [False] * len(cons))]
    dibuixar_caixes(ax, cons[["x", "y", "w", "h"]].to_numpy(), colors=colors, gruix=0.8, mida_text=4.5,
                    textos=list(cons.abreviatura_pred) if "abreviatura_pred" in cons else None)
    dibuixar_caixes(ax, fil[["x", "y", "w", "h"]].to_numpy(), colors=[COLOR_FILTRADA] * len(fil), gruix=1.0)
    ax.scatter(peces.x_suport, peces.y_suport, s=5, color="yellow", edgecolors="black", linewidths=0.3, zorder=3)
    ax.set_xlim(0, W)
    ax.set_ylim(Hh, 0)
    ax.set_title(titol, fontsize=9)
    ax.axis("off")
    ax = eixos[1]
    ax.imshow(lo.rectificar(llegir_imatge_rgb(ruta_imatge), H))
    lo.dibuixar_quadricula(ax, color="yellow", gruix=0.7)
    ax.scatter(cons.u, cons.v, s=10, color=colors, edgecolors="black", linewidths=0.4, zorder=3)
    ax.scatter(fil.u, fil.v, s=10, color=COLOR_FILTRADA, edgecolors="black", linewidths=0.4, zorder=3)
    ax.set_xlim(-40, 552)
    ax.set_ylim(552, -40)
    ax.set_title("vista rectificada i punts de suport", fontsize=8)
    ax.axis("off")
    dibuixar_diagrama(eixos[2], matriu, dubtoses, "matriu 8 × 8 (taronja: dubtosa)")


def figura_resultat(r, ruta: Path = None, ruta_imatge: Path = None):
    """Figura d'un `ResultatTauler` (la sortida d'`analitzar_tauler`)."""
    fig, eixos = plt.subplots(1, 3, figsize=(14, 4.9), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    titol = r.fitxer[:11] + (" · TAULER FALLAT" if r.tauler.fallada else "")
    dibuixar_resultat(eixos, r.fitxer, r.peces, r.tauler.cantonades, r.tauler.H, r.matriu, r.dubtoses, titol,
                      ruta_imatge=ruta_imatge)
    fig.tight_layout()
    if ruta is not None:
        fig.savefig(ruta, dpi=150, bbox_inches="tight")
    return fig


def figura_exemples(exemples: list, ruta: Path = None):
    """Una fila per exemple (dict amb fitxer, peces, cantonades, H, matriu, dubtoses, titol)."""
    fig, eixos = plt.subplots(len(exemples), 3, figsize=(14, 4.7 * len(exemples)),
                              gridspec_kw={"width_ratios": [1.15, 1, 1]})
    eixos = np.asarray(eixos).reshape(-1, 3)
    for e, fila in zip(exemples, eixos):
        dibuixar_resultat(fila, e["fitxer"], e["peces"], e["cantonades"], e["H"], e["matriu"], e["dubtoses"],
                          e["titol"])
    fig.tight_layout()
    if ruta is not None:
        fig.savefig(ruta, dpi=150, bbox_inches="tight")
    return fig


def figura_esquema(ruta: Path = None):
    """Esquema del sistema complet: etapes, el que passa d'una a l'altra i on es decideix cada cosa."""
    fig, ax = plt.subplots(figsize=(13, 6.0))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.0)
    ax.axis("off")

    def caixa(x, y, w, h, titol, text, color):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=color,
                                            edgecolor="#1f3a5f", lw=1.2))
        ax.text(x + w / 2, y + h - 0.2, titol, ha="center", va="top", fontsize=9.5, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.25 - 0.32 * (titol.count("\n") + 1), text, ha="center", va="top", fontsize=7.6, linespacing=1.35)

    def fletxa(x0, y0, x1, y1, text="", dx=0.0, dy=0.12):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#1f3a5f", lw=1.3))
        if text:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=7.2,
                    style="italic", color="#1f3a5f")

    caixa(0.1, 2.15, 1.8, 1.3, "Foto original", "3024 o 3072 px\n(mai reduïda per\nretallar)", "#f2f2f2")
    caixa(2.6, 3.65, 2.7, 1.8, "Etapa 3 · Tauler", "còpia de 640 px\nCanny + Hough + damer\n→ 4 cantonades i H\n(original → 512 px)\n+ marca de fallada",
          "#dbe9f6")
    caixa(2.6, 0.15, 2.7, 1.8, "Etapa 4 · Detector", "YOLO11s, còpia de 1024 px\nNMS 0,6 · conf ≥ 0,37\n→ caixes «peça» a\nl'original + confiança",
          "#dbe9f6")
    caixa(6.0, 2.0, 2.3, 1.75, "Punt de suport\ni filtratge", "(x + w/2, y + h − 0,3·w)\n→ (u, v) amb H\ndins del tauler ± 0,75\ncaselles?", "#fde9c9")
    caixa(9.0, 3.65, 2.3, 1.8, "Etapa 2 · CNN", "retall de l'ORIGINAL\n(marge 10 %, 64 px)\n→ 12 classes\n+ probabilitat", "#dbe9f6")
    caixa(9.0, 0.15, 2.3, 1.8, "Caselles", "(fila, col) = ⌊(v, u) / 64⌋\nconflictes: hongarès\ndubtes: p < 0,8,\nfrontera, conflicte", "#fde9c9")
    caixa(11.75, 2.0, 1.15, 1.75, "Matriu\n8 × 8", "«TB», «PN»…\n«·» buida\n+ figura", "#e2f0d9")
    fletxa(1.9, 3.1, 2.6, 4.4)
    fletxa(1.9, 2.5, 2.6, 1.2)
    fletxa(5.3, 4.4, 6.0, 3.5, "H, fallada", dx=0.2)
    fletxa(5.3, 1.2, 6.0, 2.2, "caixes, conf", dx=0.3, dy=-0.35)
    fletxa(8.3, 3.4, 9.0, 4.4, "caixes\nconservades", dx=-0.45, dy=0.05)
    fletxa(10.15, 3.65, 10.15, 1.95, "classe, p", dx=0.45, dy=-0.1)
    fletxa(8.3, 2.3, 9.0, 1.2, "(u, v)", dx=-0.3, dy=-0.25)
    fletxa(11.3, 1.2, 11.75, 2.3)
    ax.text(6.5, 5.85, "confiança del detector i probabilitat del classificador es mantenen separades",
            ha="center", fontsize=8, color="#555555")
    if ruta is not None:
        fig.savefig(ruta, dpi=150, bbox_inches="tight")
    return fig
