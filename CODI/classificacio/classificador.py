"""Classificador final de peces (fase 2B) i funció de classificació per a l'etapa 5.

El classificador final es desa a `config.CLASSIFICADOR_FINAL` amb tot el que cal per aplicar-lo igual que a
l'entrenament, sense dependre dels notebooks:
  - model.pt          pesos de la CNN
  - classificador.json arquitectura, preprocessament (mida, marge, color del marge, interpolació, normalització),
                       mapatge d'etiquetes 0–11 (nom, abreviatura, tipus, color), origen (configuració i llavor)
                       i mètriques de validació i test.

Ús a l'etapa 5:
    clf = ClassificadorPeces.carregar()
    resultat = clf.classificar_caixes(imatge_original_rgb, caixes_coco)   # caixes [x, y, w, h] en px de l'original
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from CODI import config
from CODI.classificacio import dataset as dsm
from CODI.classificacio import model as mdl
from CODI.classificacio import retalls as rt
from CODI.dades import coordenades as co
from CODI.dades import etiquetes as et

FITXER_MODEL = "model.pt"
FITXER_CONFIGURACIO = "classificador.json"


def desar_classificador_final(ruta_pesos: Path, configuracio_execucio: dict, metriques: dict,
                              carpeta: Path = config.CLASSIFICADOR_FINAL) -> Path:
    """Copia els pesos de l'execució triada i escriu el JSON amb el preprocessament i les etiquetes."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ruta_pesos, carpeta / FITXER_MODEL)
    mida = int(configuracio_execucio["mida"])
    etiquetes = et.carregar_json(config.ETIQUETES)["classificador"]
    dades = {
        "arquitectura": {"classe": "CODI.classificacio.model.CNNPeces", "n_classes": et.N_CLASSES,
                         "canals": configuracio_execucio["canals"], "dropout": configuracio_execucio["dropout"]},
        "preprocessament": {
            "origen": "imatge original a resolució completa (mai una còpia reduïda)",
            "marge": config.MARGE_RETALL, "color_marge": list(co.COLOR_MARGE), "mida_retall": mida,
            "quadrat": "padding gris fins a quadrat (es conserva la relació d'aspecte)",
            "interpolacio": "INTER_AREA en reduir (INTER_LINEAR si cal ampliar)",
            "normalitzacio": dsm.carregar_normalitzacio(mida),
            "funcio": "CODI.classificacio.retalls.retallar",
        },
        "etiquetes": etiquetes,
        "origen": {"configuracio": configuracio_execucio["nom"], "llavor": configuracio_execucio["llavor"],
                   "entrenament": {k: configuracio_execucio[k] for k in
                                   ["epoques", "lr", "planificador", "mida_lot", "augmentacio", "pesos_classes",
                                    "seleccio"]},
                   "particio": str(config.MANIFEST.relative_to(config.ARREL))},
        "metriques": metriques,
    }
    (carpeta / FITXER_CONFIGURACIO).write_text(json.dumps(dades, ensure_ascii=False, indent=2), encoding="utf-8")
    return carpeta


class ClassificadorPeces:
    """CNN final + preprocessament. Classifica retalls ja fets o caixes sobre la foto original."""

    def __init__(self, model: torch.nn.Module, configuracio: dict):
        self.model = model.eval()
        self.configuracio = configuracio
        pre = configuracio["preprocessament"]
        self.mida, self.marge = pre["mida_retall"], pre["marge"]
        self.color_marge = tuple(pre["color_marge"])
        self.mitjana = torch.tensor(pre["normalitzacio"]["mitjana"], dtype=torch.float32).view(1, 3, 1, 1)
        self.desviacio = torch.tensor(pre["normalitzacio"]["desviacio"], dtype=torch.float32).view(1, 3, 1, 1)
        self.abreviatures = [c["abreviatura"] for c in configuracio["etiquetes"]["classes"]]

    @classmethod
    def carregar(cls, carpeta: Path = config.CLASSIFICADOR_FINAL) -> "ClassificadorPeces":
        carpeta = Path(carpeta)
        c = json.loads((carpeta / FITXER_CONFIGURACIO).read_text(encoding="utf-8"))
        a = c["arquitectura"]
        model = mdl.CNNPeces(a["n_classes"], a["canals"], a["dropout"])
        model.load_state_dict(torch.load(carpeta / FITXER_MODEL))
        return cls(model, c)

    @torch.no_grad()
    def probabilitats(self, retalls: np.ndarray, mida_lot: int = 512) -> np.ndarray:
        """Retalls RGB uint8 (N x mida x mida x 3) -> probabilitats N x 12."""
        if len(retalls) == 0:
            return np.zeros((0, len(self.abreviatures)), dtype=np.float32)
        if retalls.shape[1:3] != (self.mida, self.mida):
            raise ValueError(f"Els retalls han de fer {self.mida} x {self.mida} px; fan {retalls.shape[1:3]}")
        probs = []
        for i in range(0, len(retalls), mida_lot):
            x = torch.from_numpy(np.ascontiguousarray(retalls[i:i + mida_lot])).permute(0, 3, 1, 2).float() / 255.0
            x = ((x - self.mitjana) / self.desviacio).contiguous(memory_format=torch.channels_last)
            probs.append(torch.softmax(self.model(x), 1).numpy())
        return np.concatenate(probs)

    def retallar_caixes(self, imatge: np.ndarray, caixes) -> np.ndarray:
        """Retalls de les caixes [x, y, w, h] (px de la imatge ORIGINAL) amb el mateix procediment que a train."""
        return np.stack([rt.retallar(imatge, c, self.mida, self.marge, self.color_marge) for c in caixes]) \
            if len(caixes) else np.zeros((0, self.mida, self.mida, 3), dtype=np.uint8)

    def classificar_caixes(self, imatge: np.ndarray, caixes) -> pd.DataFrame:
        """Classifica les caixes d'una foto original RGB. Retorna una fila per caixa amb l'etiqueta 0–11,
        l'abreviatura, la confiança de la classe (probabilitat de la predita) i el vector de probabilitats.
        La confiança de la classe és independent de la confiança del detector (etapa 5 les manté separades)."""
        probs = self.probabilitats(self.retallar_caixes(imatge, caixes))
        etiqueta = probs.argmax(1) if len(probs) else np.zeros(0, dtype=int)
        return pd.DataFrame({"etiqueta": etiqueta,
                             "abreviatura": [self.abreviatures[e] for e in etiqueta],
                             "confianca_classe": probs[np.arange(len(probs)), etiqueta] if len(probs) else [],
                             "probabilitats": list(probs)})
