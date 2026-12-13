"""Experiments de la fase 2B: protocol estabilitzat i comparacions controlades del classificador.

S'executa des de la terminal (no des del notebook) perquè els entrenaments duren hores a CPU:

    .venv\\Scripts\\python -m CODI.classificacio.experiments base_64 aug_64 --llavors 42 43 44
    .venv\\Scripts\\python -m CODI.classificacio.experiments base_64 --mesurar      # temps d'una època

Per a cada execució (configuració × llavor) desa:
  - RESULTATS/historials/experiments_2B/<nom>_s<llavor>.csv   historial per època (train i val)
  - RESULTATS/models/experiments_2B/<nom>_s<llavor>.pt          pesos del model FINAL (última època)
  - RESULTATS/models/experiments_2B/<nom>_s<llavor>.json        configuració i resultats
  - RESULTATS/models/experiments_2B/<nom>_s<llavor>_val.npy     probabilitats de val del model final
i actualitza la taula resum RESULTATS/historials/resum_experiments_2B.csv en acabar cada execució.
Una execució que ja existeix no es repeteix (llevat de --forcar). El notebook 02 només llegeix aquests fitxers.

Protocol comú (configuració base estabilitzada): CNN de la fase 2A, Adam amb lr inicial 1e-3 i
decreixement en cosinus fins a 0, nombre d'èpoques fix, lot de 128, model final (sense parada anticipada).
Cada configuració canvia UNA sola cosa respecte a la base.
"""
import argparse
import copy
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from CODI import config
from CODI.classificacio import augmentacio as aug
from CODI.classificacio import dataset as dsm
from CODI.classificacio import entrenament as ent
from CODI.classificacio import metriques as mt
from CODI.classificacio import model as mdl
from CODI.dades import etiquetes as et

EPOQUES = 15  # fix per a totes les configuracions (decidit abans de comparar; veure notebook 02 §4.1)

BASE = {
    "mida": 64,
    "epoques": EPOQUES,
    "lr": 1e-3,
    "planificador": "cosinus",  # cosinus per lot, de lr fins a 0; "constant" = com a la fase 2A
    "mida_lot": 128,
    "canals": [16, 32, 64, 128],
    "dropout": 0.0,
    "augmentacio": None,       # None o diccionari de paràmetres d'AugmentacioLot
    "pesos_classes": False,    # True: entropia creuada amb pesos N / (12 · n_c) calculats amb train
    "seleccio": "model final (última època)",
}

# Cada configuració = BASE + UN canvi (el comentari diu quin)
CANVIS = {
    "base_64": {},                                                  # referència
    "lrconst_64": {"planificador": "constant"},                     # taxa constant (com a la 2A): justifica el cosinus
    "aug_64": {"augmentacio": {}},                                  # + augmentació (volteig, escala/translació, brillantor/contrast)
    "aug_esborrat_64": {"augmentacio": {"esborrat_p": 0.5}},        # + esborrat aleatori (respecte a aug_64)
    "pesos_64": {"pesos_classes": True},                            # + pèrdua ponderada
    "base_96": {"mida": 96},                                        # resolució 96 px
}

# Columnes de la taula resum
CLASSES_MINORITARIES = ["DN", "DB", "CN", "CB"]  # dames (les menys freqüents) i cavalls (les pitjors a la 2A)


def configuracio(nom: str) -> dict:
    if nom not in CANVIS:
        raise KeyError(f"Configuració desconeguda: {nom}. Disponibles: {list(CANVIS)}")
    c = copy.deepcopy(BASE)
    c.update(copy.deepcopy(CANVIS[nom]))
    c["nom"] = nom
    return c


def nom_execucio(nom: str, llavor: int) -> str:
    return f"{nom}_s{llavor}"


def rutes(nom: str, llavor: int) -> dict:
    n = nom_execucio(nom, llavor)
    return {"model": config.EXPERIMENTS_MODELS / f"{n}.pt", "json": config.EXPERIMENTS_MODELS / f"{n}.json",
            "val": config.EXPERIMENTS_MODELS / f"{n}_val.npy", "historial": config.EXPERIMENTS_HISTORIALS / f"{n}.csv"}


def _ruta_relativa(ruta: Path) -> str:
    """Ruta relativa a l'arrel del projecte (o absoluta si és fora, p. ex. en una prova a una carpeta temporal)."""
    try:
        return str(Path(ruta).relative_to(config.ARREL))
    except ValueError:
        return str(ruta)


def existeix(nom: str, llavor: int) -> bool:
    return all(r.exists() for r in rutes(nom, llavor).values())


def descriure_augmentacio(c: dict) -> str:
    if c["augmentacio"] is None:
        return "cap"
    p = aug.AugmentacioLot(**c["augmentacio"]).p
    parts = [f"volteig H p={p['volteig_horitzontal']}", f"escala ±{p['escala']}", f"translació ±{p['translacio']}",
             f"brillantor ±{p['brillantor']}", f"contrast ±{p['contrast']}"]
    if p["esborrat_p"] > 0:
        parts.append(f"esborrat p={p['esborrat_p']}")
    return ", ".join(parts)


def entrenar_execucio(nom: str, llavor: int, ruta_model: Path | None = None, epoques: int | None = None,
                      verbose: bool = True):
    """Entrena una configuració amb una llavor. Retorna (historial, model, ds_val, configuració, temps en s)."""
    c = configuracio(nom)
    if epoques is not None:
        c["epoques"] = epoques
    generador = ent.fixar_llavor(llavor)  # fixa pesos inicials i ordre dels lots
    generador_aug = torch.Generator().manual_seed(llavor + 1000)  # aleatorietat pròpia de l'augmentació
    norm = dsm.carregar_normalitzacio(c["mida"])
    ds_train = dsm.DatasetRetalls("train", c["mida"], norm)
    ds_val = dsm.DatasetRetalls("val", c["mida"], norm)
    model = mdl.CNNPeces(et.N_CLASSES, c["canals"], c["dropout"])
    pesos = ent.pesos_inversa_frequencia(ds_train.etiquetes, et.N_CLASSES) if c["pesos_classes"] else None
    augm = aug.AugmentacioLot(**c["augmentacio"]) if c["augmentacio"] is not None else None
    if verbose:
        print(f"== {nom_execucio(nom, llavor)} | {c['mida']} px | {c['epoques']} èpoques | "
              f"augmentació: {descriure_augmentacio(c)} | pesos de classe: {'sí' if pesos is not None else 'no'}",
              flush=True)
    t0 = time.time()
    hist = ent.entrenar_epoques_fixes(model, ds_train, ds_val, c["epoques"], c["lr"], c["mida_lot"], generador,
                                      ruta_model or rutes(nom, llavor)["model"], augmentacio=augm,
                                      generador_augmentacio=generador_aug, pesos_classes=pesos,
                                      planificador=c["planificador"], verbose=verbose)
    c["pesos_classes_valors"] = pesos.round(decimals=4).tolist() if pesos is not None else None
    return hist, model, ds_val, c, time.time() - t0


def fila_resum(c: dict, llavor: int, hist: pd.DataFrame, y_val, pred_val, temps_s: float) -> dict:
    f1 = mt.f1_per_classe(y_val, pred_val)
    ultimes = hist["macro_f1_val"].tail(3)
    fila = {"nom": c["nom"], "llavor": llavor, "mida": c["mida"], "epoques": c["epoques"],
            "planificador": c["planificador"], "augmentacio": descriure_augmentacio(c), "pesos_classes": bool(c["pesos_classes"]),
            "macro_f1_val": mt.macro_f1(y_val, pred_val), "accuracy_val": mt.accuracy(y_val, pred_val),
            "macro_f1_val_mitjana_3_ultimes": float(ultimes.mean()),
            "macro_f1_val_rang_3_ultimes": float(ultimes.max() - ultimes.min()),
            "perdua_val": float(hist["perdua_val"].iloc[-1])}
    for a in CLASSES_MINORITARIES:
        fila[f"f1_{a}"] = float(f1[a])
    fila.update({"f1_minima": float(f1.min()), "classe_f1_minima": f1.idxmin(),
                 "temps_epoca_s": round(float(hist["temps_total_s"].mean()), 1),
                 "temps_total_min": round(temps_s / 60, 1), "data": datetime.now().strftime("%Y-%m-%d %H:%M")})
    return fila


def actualitzar_resum(fila: dict) -> pd.DataFrame:
    """Afegeix (o substitueix) la fila d'una execució a la taula resum i la desa."""
    ruta = config.RESUM_EXPERIMENTS
    resum = pd.read_csv(ruta) if ruta.exists() else pd.DataFrame()
    if len(resum):
        resum = resum[~((resum["nom"] == fila["nom"]) & (resum["llavor"] == fila["llavor"]))]
    resum = pd.concat([resum, pd.DataFrame([fila])], ignore_index=True).sort_values(["nom", "llavor"])
    ruta.parent.mkdir(parents=True, exist_ok=True)
    resum.to_csv(ruta, index=False)
    return resum


def executar(nom: str, llavor: int, forcar: bool = False, verbose: bool = True) -> dict | None:
    """Entrena (si cal) una configuració amb una llavor i en desa tots els resultats."""
    r = rutes(nom, llavor)
    if existeix(nom, llavor) and not forcar:
        if verbose:
            print(f"{nom_execucio(nom, llavor)}: ja existeix, no es repeteix", flush=True)
        return None
    for ruta in r.values():
        ruta.parent.mkdir(parents=True, exist_ok=True)
    hist, model, ds_val, c, temps_s = entrenar_execucio(nom, llavor, verbose=verbose)
    hist.to_csv(r["historial"], index=False)
    y_val, pred_val, prob_val, _ = ent.predir_tensor(model, ds_val)
    np.save(r["val"], prob_val.astype(np.float32))
    fila = fila_resum(c, llavor, hist, y_val, pred_val, temps_s)
    c.update({"llavor": llavor, "arquitectura": "CNNPeces", "parametres": mdl.nombre_parametres(model),
              "resultat_val": {k: fila[k] for k in ["macro_f1_val", "accuracy_val", "macro_f1_val_mitjana_3_ultimes",
                                                    "perdua_val"]},
              "temps_total_min": fila["temps_total_min"],
              "fitxers": {k: _ruta_relativa(v) for k, v in r.items()}})
    # El JSON és l'últim fitxer que s'escriu: si existeix, la fila del resum també (represa segura si es talla)
    actualitzar_resum(fila)
    ent.desar_configuracio(r["json"], c)
    if verbose:
        print(f"-> {nom_execucio(nom, llavor)}: val macro-F1 {fila['macro_f1_val']:.4f} | acc {fila['accuracy_val']:.4f} "
              f"| {fila['temps_total_min']} min", flush=True)
    return fila


def mesurar_epoca(nom: str, llavor: int = config.LLAVOR) -> float:
    """Entrena UNA època d'una configuració (pesos a una carpeta temporal) i en retorna el temps en s."""
    with tempfile.TemporaryDirectory() as tmp:
        hist, *_ = entrenar_execucio(nom, llavor, ruta_model=Path(tmp) / "prova.pt", epoques=1)
    return float(hist["temps_total_s"].iloc[0])


def carregar_resum() -> pd.DataFrame:
    return pd.read_csv(config.RESUM_EXPERIMENTS)


def carregar_historial(nom: str, llavor: int) -> pd.DataFrame:
    return pd.read_csv(rutes(nom, llavor)["historial"])


def carregar_model(nom: str, llavor: int) -> tuple:
    """Retorna (model en mode avaluació, configuració) d'una execució desada."""
    r = rutes(nom, llavor)
    c = json.loads(r["json"].read_text(encoding="utf-8"))
    model = mdl.CNNPeces(et.N_CLASSES, c["canals"], c["dropout"])
    model.load_state_dict(torch.load(r["model"]))
    return model.eval(), c


def resum_per_configuracio(resum: pd.DataFrame) -> pd.DataFrame:
    """Mitjana ± desviació estàndard (entre llavors) de cada mètrica, per configuració."""
    metriques = ["macro_f1_val", "accuracy_val", "macro_f1_val_mitjana_3_ultimes"] + \
                [f"f1_{a}" for a in CLASSES_MINORITARIES] + ["f1_minima"]
    g = resum.groupby("nom")
    taula = pd.DataFrame({"llavors": g["llavor"].count(), "mida": g["mida"].first()})
    for m in metriques:
        taula[f"{m} (mitjana)"] = g[m].mean()
        taula[f"{m} (desv.)"] = g[m].std(ddof=1)
    taula["temps_epoca_s"] = g["temps_epoca_s"].mean()
    taula["temps_total_min (per llavor)"] = g["temps_total_min"].mean()
    return taula


def comparar(resum: pd.DataFrame, nom: str, referencia: str, metrica: str = "macro_f1_val") -> dict:
    """Comparació APARELLADA per llavor d'una configuració amb una referència (regla de decisió de la fase 2B).

    Amb la mateixa llavor, les dues execucions comencen amb els mateixos pesos i veuen els lots en el mateix ordre:
    la diferència per llavor només és deguda al canvi. Una modificació s'adopta si (1) millora la mètrica a TOTES
    les llavors i (2) la millora mitjana és més gran que la dispersió de la referència entre llavors (max − min),
    que fem servir com a mesura del soroll d'entrenament."""
    a = resum[resum["nom"] == nom].set_index("llavor")[metrica]
    b = resum[resum["nom"] == referencia].set_index("llavor")[metrica]
    llavors = sorted(set(a.index) & set(b.index))
    dif = (a.loc[llavors] - b.loc[llavors])
    soroll = float(b.loc[llavors].max() - b.loc[llavors].min())
    return {"configuracio": nom, "referencia": referencia, "llavors": llavors,
            **{f"dif_s{s}": float(dif.loc[s]) for s in llavors},
            "dif_mitjana": float(dif.mean()), "soroll_referencia": soroll,
            "millora_a_totes": bool((dif > 0).all()),
            "adoptar": bool((dif > 0).all() and dif.mean() > soroll)}


def estabilitat(nom: str, llavor: int, n: int = 5) -> dict:
    """Oscil·lació de la macro-F1 de validació a les últimes `n` èpoques d'una execució."""
    f1 = carregar_historial(nom, llavor)["macro_f1_val"].tail(n)
    salts = f1.diff().abs().dropna()
    return {"nom": nom, "llavor": llavor, f"rang_{n}_ultimes": float(f1.max() - f1.min()),
            f"desv_{n}_ultimes": float(f1.std(ddof=1)), "salt_maxim": float(salts.max()),
            f"minim_{n}_ultimes": float(f1.min())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configuracions", nargs="+", choices=list(CANVIS))
    parser.add_argument("--llavors", nargs="+", type=int, default=list(config.LLAVORS_EXPERIMENTS))
    parser.add_argument("--forcar", action="store_true", help="repeteix les execucions que ja existeixen")
    parser.add_argument("--mesurar", action="store_true", help="només mesura el temps d'una època")
    args = parser.parse_args()
    if args.mesurar:
        for nom in args.configuracions:
            print(f"{nom}: {mesurar_epoca(nom):.1f} s per època (train + val)", flush=True)
        return
    # Primer totes les configuracions amb la primera llavor, després la segona…: així els resultats parcials
    # ja permeten una primera comparació.
    for llavor in args.llavors:
        for nom in args.configuracions:
            executar(nom, llavor, forcar=args.forcar)


if __name__ == "__main__":
    main()
