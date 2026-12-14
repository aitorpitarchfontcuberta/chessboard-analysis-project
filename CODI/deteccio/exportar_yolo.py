"""Exportació del dataset al format YOLO per entrenar el detector d'una sola classe «peça» (etapa 4).

Què fa, a partir del manifest oficial (no es recalcula cap partició):
  1. Llegeix cada foto ORIGINAL (3024 o 3072 px, quadrades) i la redueix a MIDA x MIDA amb la mateixa funció
     de l'etapa 1 (`redimensionar_amb_padding`). Com que les fotos ja són quadrades, el marge (padding) surt 0;
     ho comprovem igualment, imatge per imatge.
  2. Reassigna totes les caixes COCO a la classe 0 «peca» i les escriu en format YOLO: una línia per caixa
     `0 cx cy w h`, amb el centre i la mida normalitzats per la mida de la imatge exportada (valors en [0, 1]).
  3. Desa la transformació de cada imatge (escala i marges) en un JSON, per tornar les prediccions del detector
     a coordenades de l'original abans d'avaluar.
  4. Comprova l'anada i tornada: etiqueta YOLO -> caixa a l'original, comparada amb la caixa COCO.
  5. Escriu data.yaml i comprimeix train + val a yolo_peces.zip (el que es puja a Drive per entrenar a Colab).
     Test s'exporta en local, però NO entra al zip: a Colab no s'ha de poder fer servir.

Format YOLO (per caixa COCO [x, y, w, h] ja passada a la imatge exportada de costat M):
    cx = (x + w/2) / M,  cy = (y + h/2) / M,  wn = w / M,  hn = h / M

Ús: .venv\\Scripts\\python -m CODI.deteccio.exportar_yolo
"""
import json
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from CODI import config
from CODI.dades.coco import carregar_coco, taula_anotacions, taula_imatges
from CODI.dades.coordenades import (Transformacio, caixes_a_desti, caixes_a_original, info_imatge,
                                    redimensionar_amb_padding)
from CODI.dades.etiquetes import ETIQUETA_PECA, comprovar_categories

NOM_CLASSE_YOLO = "peca"          # sense «ç» per evitar problemes de codificació a les eines de YOLO
PARTICIONS = ("train", "val", "test")
PARTICIONS_ZIP = ("train", "val")  # test es queda en local
QUALITAT_JPEG = 95
DECIMALS = 6                      # 1e-6 x 3072 px = 0,003 px d'error d'arrodoniment a l'original
RUTA_COLAB = "/content/yolo_peces"  # on el notebook de Colab descomprimeix el zip


# ---------------------------------------------------------------------------------------------------------
# Dades d'entrada
# ---------------------------------------------------------------------------------------------------------

def carregar_dades():
    """Manifest + caixes COCO de cada imatge (amb la partició del manifest). Retorna (imatges, anotacions)."""
    coco = carregar_coco(config.ANOTACIONS_COCO)
    comprovar_categories(coco)
    manifest = pd.read_csv(config.MANIFEST)
    imatges = taula_imatges(coco).merge(manifest[["fitxer", "particio"]], on="fitxer", how="inner")
    if len(imatges) != len(manifest):
        raise ValueError("El manifest i el JSON COCO no tenen les mateixes imatges")
    anotacions = taula_anotacions(coco).merge(imatges[["image_id", "fitxer", "particio"]], on="image_id")
    return imatges, anotacions


def mida_peces_per_resolucio(anotacions: pd.DataFrame, imatges: pd.DataFrame, mides=(512, 640, 800, 1024)):
    """Amplada i alçada de les caixes (px) si la foto es redueix a cada mida candidata.

    Serveix per justificar la resolució del detector: la caixa ha de tenir prou píxels perquè la xarxa
    la vegi i perquè un error d'1-2 px no faci caure la IoU per sota de 0,5.
    """
    a = anotacions.merge(imatges[["image_id", "amplada_json"]], on="image_id")
    files = []
    for m in mides:
        w = a["w"] / a["amplada_json"] * m
        h = a["h"] / a["amplada_json"] * m
        files.append({
            "mida": m,
            "amplada_mediana": round(float(w.median()), 1), "amplada_p5": round(float(w.quantile(0.05)), 1),
            "amplada_min": round(float(w.min()), 1), "alcada_mediana": round(float(h.median()), 1),
            "pct_amplada_<16px": round(float((w < 16).mean() * 100), 2),
            # IoU d'una caixa de mida mediana desplaçada 2 px en x i en y respecte de la correcta
            "iou_desplacament_2px": round(float(_iou_desplacada(w.median(), h.median(), 2.0)), 3),
        })
    return pd.DataFrame(files)


def _iou_desplacada(w: float, h: float, d: float) -> float:
    inter = max(w - d, 0) * max(h - d, 0)
    return inter / (2 * w * h - inter)


# ---------------------------------------------------------------------------------------------------------
# Conversió de caixes
# ---------------------------------------------------------------------------------------------------------

def coco_a_yolo(caixes_desti: np.ndarray, mida: int):
    """Caixes [x, y, w, h] en píxels de la imatge exportada -> (N x 4) [cx, cy, w, h] normalitzades.

    Primer retallem la caixa als límits de la imatge (una caixa no pot sortir de la foto) i després
    normalitzem. Retorna també quantes caixes s'han hagut de retallar.
    """
    c = np.asarray(caixes_desti, dtype=np.float64).reshape(-1, 4)
    x0 = np.clip(c[:, 0], 0, mida)
    y0 = np.clip(c[:, 1], 0, mida)
    x1 = np.clip(c[:, 0] + c[:, 2], 0, mida)
    y1 = np.clip(c[:, 1] + c[:, 3], 0, mida)
    retallades = int(np.sum((x0 != c[:, 0]) | (y0 != c[:, 1]) | (x1 != c[:, 0] + c[:, 2]) | (y1 != c[:, 1] + c[:, 3])))
    yolo = np.column_stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]) / mida
    return yolo, retallades


def yolo_a_coco(yolo: np.ndarray, mida: int) -> np.ndarray:
    """Camí invers: [cx, cy, w, h] normalitzades -> [x, y, w, h] en píxels de la imatge exportada."""
    y = np.asarray(yolo, dtype=np.float64).reshape(-1, 4) * mida
    return np.column_stack([y[:, 0] - y[:, 2] / 2, y[:, 1] - y[:, 3] / 2, y[:, 2], y[:, 3]])


def escriure_etiquetes(ruta: Path, yolo: np.ndarray) -> None:
    linies = [f"{ETIQUETA_PECA} " + " ".join(f"{v:.{DECIMALS}f}" for v in fila) for fila in yolo]
    ruta.write_text("\n".join(linies) + ("\n" if linies else ""), encoding="utf-8")


def llegir_etiquetes(ruta: Path) -> np.ndarray:
    """Llegeix un .txt YOLO i retorna (N x 4) [cx, cy, w, h]; comprova que totes siguin de la classe 0."""
    files = [l.split() for l in Path(ruta).read_text(encoding="utf-8").splitlines() if l.strip()]
    if any(int(f[0]) != ETIQUETA_PECA for f in files):
        raise ValueError(f"{ruta} té classes diferents de {ETIQUETA_PECA}")
    return np.array([[float(v) for v in f[1:]] for f in files], dtype=np.float64).reshape(-1, 4)


# ---------------------------------------------------------------------------------------------------------
# Transformacions (per tornar les prediccions a l'original)
# ---------------------------------------------------------------------------------------------------------

def carregar_transformacions(ruta: Path = config.TRANSFORMACIONS_YOLO) -> dict:
    """{fitxer original: Transformacio} tal com es van desar en exportar."""
    dades = json.loads(Path(ruta).read_text(encoding="utf-8"))
    return {f: Transformacio(**d["transformacio"]) for f, d in dades["imatges"].items()}


def prediccions_a_original(caixes_xyxy, t: Transformacio) -> np.ndarray:
    """Caixes predites [x0, y0, x1, y1] a la imatge exportada -> [x, y, w, h] COCO a la foto original."""
    c = np.asarray(caixes_xyxy, dtype=np.float64).reshape(-1, 4)
    return caixes_a_original(np.column_stack([c[:, 0], c[:, 1], c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]]), t)


# ---------------------------------------------------------------------------------------------------------
# Exportació
# ---------------------------------------------------------------------------------------------------------

def _exportar_imatge(fila, caixes_coco: np.ndarray, desti: Path, mida: int) -> dict:
    ruta_orig = config.DATASET / fila.fitxer
    info = info_imatge(ruta_orig)
    if info["orientacio_exif"] not in (None, 1):
        raise ValueError(f"{fila.fitxer}: orientació EXIF {info['orientacio_exif']} (caldria girar-la)")
    imatge = cv2.imread(str(ruta_orig), cv2.IMREAD_COLOR)
    if imatge.shape[:2] != (info["alcada_real"], info["amplada_real"]):
        raise ValueError(f"{fila.fitxer}: mida llegida {imatge.shape[:2]} diferent de la capçalera")
    reduida, t = redimensionar_amb_padding(imatge, mida)
    stem = Path(fila.fitxer).stem
    cv2.imwrite(str(desti / "images" / fila.particio / f"{stem}.jpg"), reduida,
                [cv2.IMWRITE_JPEG_QUALITY, QUALITAT_JPEG])
    yolo, retallades = coco_a_yolo(caixes_a_desti(caixes_coco, t), mida)
    ruta_txt = desti / "labels" / fila.particio / f"{stem}.txt"
    escriure_etiquetes(ruta_txt, yolo)

    # Anada i tornada: el que llegirà YOLO -> coordenades de l'original, comparat amb el COCO
    tornada = caixes_a_original(yolo_a_coco(llegir_etiquetes(ruta_txt), mida), t)
    error = float(np.abs(tornada - caixes_coco).max()) if len(caixes_coco) else 0.0
    return {"fitxer": fila.fitxer, "particio": fila.particio, "n_caixes": len(caixes_coco),
            "caixes_retallades": retallades, "error_anada_tornada_px": error,
            "amplada_orig": info["amplada_real"], "alcada_orig": info["alcada_real"],
            "marge_x": t.px, "marge_y": t.py, "transformacio": t.a_diccionari()}


def exportar(mida: int = config.MIDA_DETECTOR, desti: Path = config.YOLO_DADES, fils: int = 6) -> pd.DataFrame:
    """Exporta totes les imatges del manifest. Retorna una fila per imatge amb les comprovacions."""
    imatges, anotacions = carregar_dades()
    if desti.exists():
        shutil.rmtree(desti)
    for p in PARTICIONS:
        (desti / "images" / p).mkdir(parents=True)
        (desti / "labels" / p).mkdir(parents=True)
    caixes = {f: g[["x", "y", "w", "h"]].to_numpy(np.float64) for f, g in anotacions.groupby("fitxer")}
    with ThreadPoolExecutor(fils) as ex:  # OpenCV allibera el GIL en llegir, reduir i escriure JPEG
        files = list(ex.map(lambda f: _exportar_imatge(f, caixes.get(f.fitxer, np.zeros((0, 4))), desti, mida),
                            imatges.itertuples(index=False)))
    return pd.DataFrame(files)


def escriure_data_yaml(desti: Path = config.YOLO_DADES, ruta_arrel: str = RUTA_COLAB) -> Path:
    """data.yaml per a Ultralytics: només train i val (test no es fa servir a Colab)."""
    text = (
        "# Dataset de peces d'escacs, una sola classe (etapa 4). Generat per CODI/deteccio/exportar_yolo.py\n"
        "# 'path' és on el notebook de Colab descomprimeix el zip; test no s'inclou a propòsit.\n"
        f"path: {ruta_arrel}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        f"  {ETIQUETA_PECA}: {NOM_CLASSE_YOLO}\n"
    )
    ruta = desti / "data.yaml"
    ruta.write_text(text, encoding="utf-8")
    return ruta


def comprimir(desti: Path = config.YOLO_DADES, ruta_zip: Path = config.YOLO_ZIP) -> Path:
    """Comprimeix data.yaml + train + val dins d'una carpeta yolo_peces/ (sense recomprimir els JPEG)."""
    ruta_zip.unlink(missing_ok=True)
    with zipfile.ZipFile(ruta_zip, "w", compression=zipfile.ZIP_STORED) as z:
        z.write(desti / "data.yaml", "yolo_peces/data.yaml")
        for sub in ("images", "labels"):
            for p in PARTICIONS_ZIP:
                for f in sorted((desti / sub / p).iterdir()):
                    z.write(f, f"yolo_peces/{sub}/{p}/{f.name}")
    return ruta_zip


def desar_transformacions(taula: pd.DataFrame, mida: int, ruta: Path = config.TRANSFORMACIONS_YOLO) -> None:
    dades = {
        "descripcio": "Transformació original -> imatge exportada per al detector. Per tornar una caixa "
                      "[x, y, w, h] de la imatge exportada a l'original: [(x - px)/sx, (y - py)/sy, w/sx, h/sy] "
                      "(CODI/dades/coordenades.py, caixes_a_original).",
        "mida": mida,
        "imatges": {r.fitxer: {"particio": r.particio, "transformacio": r.transformacio}
                    for r in taula.itertuples(index=False)},
    }
    ruta.write_text(json.dumps(dades, indent=1, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------
# Verificació visual
# ---------------------------------------------------------------------------------------------------------

def triar_imatges_verificacio(taula: pd.DataFrame, llavor: int = config.LLAVOR) -> list:
    """Quatre imatges: la més plena i una a l'atzar de train, i una a l'atzar de val i de test."""
    rng = np.random.default_rng(llavor)
    tr = taula[taula.particio == "train"]
    triades = [tr.sort_values(["n_caixes", "fitxer"], ascending=[False, True]).fitxer.iloc[0]]
    for p in ("train", "val", "test"):
        candidats = sorted(set(taula[taula.particio == p].fitxer) - set(triades))
        triades.append(candidats[rng.integers(len(candidats))])
    return triades


def figura_verificacio(fitxers: list, taula: pd.DataFrame, mida: int = config.MIDA_DETECTOR,
                       desti: Path = config.YOLO_DADES, ruta_figura: Path = None):
    """A dalt: imatge exportada amb les etiquetes YOLO llegides del .txt (el que veurà el detector).
    A baix: foto original amb les mateixes etiquetes tornades a l'original (verd) sobre les caixes COCO
    (vermell discontinu). Si l'anada i tornada és correcta, les dues coincideixen."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    _, anotacions = carregar_dades()
    trans = {r.fitxer: Transformacio(**r.transformacio) for r in taula.itertuples(index=False)}
    fig, eixos = plt.subplots(2, len(fitxers), figsize=(4.2 * len(fitxers), 8.8))
    for k, f in enumerate(fitxers):
        fila = taula.set_index("fitxer").loc[f]
        stem = Path(f).stem
        exp = cv2.cvtColor(cv2.imread(str(desti / "images" / fila.particio / f"{stem}.jpg")), cv2.COLOR_BGR2RGB)
        yolo = llegir_etiquetes(desti / "labels" / fila.particio / f"{stem}.txt")
        px_exp = yolo_a_coco(yolo, mida)
        ax = eixos[0, k]
        ax.imshow(exp)
        for x, y, w, h in px_exp:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="lime", lw=1))
        ax.set_title(f"{fila.particio} · {f.split('_jpg')[0]}\nexportada {exp.shape[1]}×{exp.shape[0]} · "
                     f"{len(yolo)} caixes YOLO", fontsize=9)
        ax.axis("off")

        orig = cv2.cvtColor(cv2.imread(str(config.DATASET / f)), cv2.COLOR_BGR2RGB)
        ax = eixos[1, k]
        ax.imshow(orig)
        coco = anotacions[anotacions.fitxer == f][["x", "y", "w", "h"]].to_numpy()
        for x, y, w, h in coco:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="red", lw=2.2, ls="--"))
        for x, y, w, h in caixes_a_original(px_exp, trans[f]):
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="lime", lw=0.9))
        ax.set_xlabel(f"original {orig.shape[1]}×{orig.shape[0]} · error màx. anada i tornada "
                      f"{fila.error_anada_tornada_px:.4f} px", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Exportació YOLO: etiquetes sobre la imatge exportada (dalt) i tornades a l'original sobre "
                 "les caixes COCO (baix; verd = YOLO tornat, vermell discontinu = COCO)", fontsize=10)
    fig.tight_layout(h_pad=1.5)
    if ruta_figura is not None:
        fig.savefig(ruta_figura, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------------------------------------

def main(mida: int = config.MIDA_DETECTOR) -> dict:
    import matplotlib
    matplotlib.use("Agg")

    config.DETECCIO.mkdir(parents=True, exist_ok=True)
    imatges, anotacions = carregar_dades()
    mides = mida_peces_per_resolucio(anotacions, imatges)
    print("Mida de les caixes segons la resolució d'entrada:\n", mides.to_string(index=False))

    taula = exportar(mida)
    if (taula[["marge_x", "marge_y"]] != 0).any().any():
        print("Atenció: algunes imatges han necessitat padding")
    ruta_yaml = escriure_data_yaml()
    desar_transformacions(taula, mida)
    ruta_zip = comprimir()

    # Recomptes per partició: imatges, caixes exportades vs caixes COCO del manifest
    recompte = taula.groupby("particio").agg(imatges=("fitxer", "size"), caixes=("n_caixes", "sum"))
    coco_per_particio = anotacions.groupby("particio").size()
    fitxers_txt = {p: len(list((config.YOLO_DADES / "labels" / p).glob("*.txt"))) for p in PARTICIONS}
    linies_txt = {p: sum(len(llegir_etiquetes(f)) for f in (config.YOLO_DADES / "labels" / p).glob("*.txt"))
                  for p in PARTICIONS}
    for p in PARTICIONS:
        assert recompte.loc[p, "imatges"] == fitxers_txt[p], p
        assert recompte.loc[p, "caixes"] == coco_per_particio[p] == linies_txt[p], p

    fitxers_fig = triar_imatges_verificacio(taula)
    ruta_fig = config.FIGURES / "deteccio_verificacio_exportacio_yolo.png"
    figura_verificacio(fitxers_fig, taula, mida, ruta_figura=ruta_fig)

    with zipfile.ZipFile(ruta_zip) as z:
        noms_zip = z.namelist()
    resum = {
        "mida": mida,
        "qualitat_jpeg": QUALITAT_JPEG,
        "mides_originals": {f"{w}x{h}": int(n) for (w, h), n in
                            taula.groupby(["amplada_orig", "alcada_orig"]).size().items()},
        "imatges_amb_padding": int(((taula.marge_x != 0) | (taula.marge_y != 0)).sum()),
        "per_particio": {p: {"imatges": int(recompte.loc[p, "imatges"]), "caixes": int(recompte.loc[p, "caixes"]),
                             "al_zip": p in PARTICIONS_ZIP} for p in PARTICIONS},
        "caixes_retallades_als_limits": int(taula.caixes_retallades.sum()),
        "error_anada_tornada_max_px": float(taula.error_anada_tornada_px.max()),
        "mida_caixes_per_resolucio": mides.to_dict(orient="records"),
        "zip": {"fitxer": ruta_zip.name, "mida_MB": round(ruta_zip.stat().st_size / 2**20, 1),
                "n_imatges": sum(n.startswith("yolo_peces/images/") for n in noms_zip),
                "n_etiquetes": sum(n.startswith("yolo_peces/labels/") for n in noms_zip),
                "conte_test": any("/test/" in n for n in noms_zip)},
        "imatges_verificacio": fitxers_fig,
        "figura_verificacio": str(ruta_fig.relative_to(config.ARREL)).replace("\\", "/"),
        "data_yaml": ruta_yaml.read_text(encoding="utf-8"),
    }
    config.RESUM_EXPORTACIO_YOLO.write_text(json.dumps(resum, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in resum.items() if k not in ("mida_caixes_per_resolucio", "data_yaml")},
                     indent=1, ensure_ascii=False))
    return resum


if __name__ == "__main__":
    main()
