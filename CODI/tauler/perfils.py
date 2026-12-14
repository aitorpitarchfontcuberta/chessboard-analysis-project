"""Perfils de projecció i transformada de Fourier, abans i després de rectificar.

Un **perfil de projecció** resumeix una imatge 2D en una corba 1D: per a cada columna (o fila) sumem una magnitud al
llarg de tota la columna. Si projectem la intensitat d'un damer perfectament alineat, cada columna té tantes caselles
clares com fosques i el perfil surt pla: la mitjana d'un damer no varia. Per això projectem el **mòdul del gradient**
perpendicular a les línies (|∂I/∂x| per a les columnes, |∂I/∂y| per a les files): cada línia de la quadrícula hi
deixa un pic.

A la vista rectificada de 512 px, les 9 línies verticals de la quadrícula són a x = 0, 64, …, 512: el perfil és
periòdic amb període 64 px, és a dir, amb una freqüència fonamental de 512 / 64 = 8 cicles per amplada, i harmònics
a 16, 24… cicles. Amb la **transformada de Fourier** (FFT) del perfil mesurem quanta energia hi ha en aquestes
freqüències. Abans de rectificar, la perspectiva fa que l'espaiat canviï al llarg del tauler i el gir fa que les línies
no siguin verticals: el pic de Fourier s'escampa.
"""
import cv2
import numpy as np


def perfil_gradient(gris: np.ndarray, eix: str = "columnes", mascara: np.ndarray = None) -> np.ndarray:
    """Perfil de projecció del gradient. eix = 'columnes' → suma de |∂I/∂x| per a cada columna (detecta línies
    verticals); 'files' → suma de |∂I/∂y| per a cada fila (línies horitzontals). La `mascara` opcional limita la
    suma a una regió."""
    g = gris.astype(np.float32)
    if eix == "columnes":
        d = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
        eix_suma = 0
    else:
        d = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        eix_suma = 1
    if mascara is not None:
        d = d * mascara
    return d.sum(axis=eix_suma)


def espectre(perfil: np.ndarray) -> tuple:
    """Mòdul de la FFT del perfil (sense la mitjana i amb una finestra de Hann per reduir les fuites espectrals).
    Retorna (freqüències en cicles per longitud del perfil, mòdul). La freqüència 8 vol dir 8 períodes al llarg del
    perfil."""
    p = perfil - perfil.mean()
    p = p * np.hanning(len(p))
    modul = np.abs(np.fft.rfft(p))
    return np.arange(len(modul)), modul


def index_periodicitat(rectificada_gris: np.ndarray, n_caselles: int = 8, harmonics=(1, 2, 3),
                       amplada_banda: int = 1) -> float:
    """Fracció de l'energia espectral (sense la component contínua) que cau en la freqüència de la quadrícula
    (n_caselles cicles) i els seus harmònics, mitjana dels perfils de columnes i de files de la vista rectificada.

    1 = tot el perfil és periòdic amb el període d'una casella; un valor baix = el perfil no té aquest període.
    Atenció: un quadrilàter desplaçat exactament una casella té el MATEIX període (canvia la fase, no el mòdul), i
    qualsevol altre damer de la mateixa mida aparent també: la periodicitat sola no prova que sigui el tauler."""
    valors = []
    for eix in ("columnes", "files"):
        _, m = espectre(perfil_gradient(rectificada_gris, eix))
        e = m[1:] ** 2
        f = np.arange(1, len(m))
        banda = np.zeros_like(e, dtype=bool)
        for h in harmonics:
            banda |= np.abs(f - h * n_caselles) <= amplada_banda
        valors.append(e[banda].sum() / e.sum())
    return float(np.mean(valors))


def pic_dominant(perfil: np.ndarray, amplada_banda: int = 1, freq_min: int = 2) -> tuple:
    """Freqüència (cicles per longitud del perfil) del pic més alt de l'espectre (a partir de `freq_min`, per no
    comptar les variacions molt lentes d'il·luminació) i fracció de l'energia (sense aquestes freqüències baixes)
    que hi ha a ± `amplada_banda`.
    Un perfil periòdic net té un pic dominant que concentra molta energia; un de perspectiva o soroll, no."""
    f, m = espectre(perfil)
    e = m ** 2
    e[:freq_min] = 0
    k = int(np.argmax(e))
    return int(f[k]), float(e[max(k - amplada_banda, 0):k + amplada_banda + 1].sum() / e.sum())
