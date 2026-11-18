"""Funcions per dibuixar imatges amb les caixes anotades (o predites) i les seves classes."""
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Un color per TIPUS de peça (el color de la peça s'indica amb la lletra B/N de l'abreviatura)
COLORS_TIPUS = {
    "rei": "#e41a1c", "dama": "#ff7f00", "torre": "#4daf4a",
    "alfil": "#377eb8", "cavall": "#984ea3", "peó": "#f2d40c",
}


def carregar_reduida(ruta: Path, mida_max: int = 1024):
    """Llegeix una foto i en retorna una còpia reduïda (costat llarg <= ~mida_max) i la seva mida ORIGINAL.

    Només serveix per mostrar-la: amb `imshow(..., extent=(0, W, H, 0))` els eixos queden en píxels de
    l'original, i per tant les caixes COCO es dibuixen sense cap transformació.
    """
    im = Image.open(ruta)
    amplada, alcada = im.size
    im.draft("RGB", (mida_max, mida_max))  # descodificació JPEG reduïda (factor 1/2, 1/4 o 1/8): molt ràpida
    im = im.convert("RGB")
    im.thumbnail((mida_max, mida_max))
    return np.asarray(im), (amplada, alcada)


def dibuixar_caixes(eix, caixes, textos=None, colors=None, gruix=1.5, mida_text=6, estil="-"):
    """Dibuixa caixes COCO [x, y, w, h] sobre un eix de matplotlib (en les coordenades de l'eix)."""
    caixes = np.asarray(caixes, dtype=float).reshape(-1, 4)
    for k, (x, y, w, h) in enumerate(caixes):
        color = colors[k] if colors is not None else "cyan"
        eix.add_patch(patches.Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=gruix, linestyle=estil))
        if textos is not None:
            eix.text(x, y, textos[k], fontsize=mida_text, color="black", va="bottom", ha="left", clip_on=True,
                     bbox=dict(facecolor=color, edgecolor="none", pad=0.6, alpha=0.85))


def mostrar_anotacions(eix, ruta: Path, anotacions_imatge, titol: str = "", mida_max: int = 1024,
                       amb_text: bool = True):
    """Mostra una foto amb les seves caixes anotades i l'abreviatura de cada classe.

    `anotacions_imatge` és el subconjunt de la taula d'anotacions d'aquesta imatge, amb les columnes
    x, y, w, h, abreviatura i tipus.
    """
    imatge, (amplada, alcada) = carregar_reduida(ruta, mida_max)
    eix.imshow(imatge, extent=(0, amplada, alcada, 0))
    a = anotacions_imatge
    dibuixar_caixes(eix, a[["x", "y", "w", "h"]].to_numpy(),
                    textos=a["abreviatura"].tolist() if amb_text else None,
                    colors=[COLORS_TIPUS[t] for t in a["tipus"]])
    eix.set_xlim(0, amplada); eix.set_ylim(alcada, 0)
    eix.set_title(titol, fontsize=9); eix.axis("off")


def llegenda_tipus(fig, **kwargs):
    """Afegeix a la figura una llegenda amb el color de cada tipus de peça."""
    elements = [patches.Patch(edgecolor=c, facecolor="none", linewidth=2, label=t) for t, c in COLORS_TIPUS.items()]
    fig.legend(handles=elements, ncol=len(elements), frameon=False, **kwargs)
