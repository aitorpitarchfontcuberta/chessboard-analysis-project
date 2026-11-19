"""Dataset de PyTorch per als retalls cachejats i normalització calculada només amb train."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from CODI import config
from CODI.classificacio import retalls as rt
from CODI.dades import etiquetes as et


def calcular_normalitzacio(retalls_train: np.ndarray, mida_bloc: int = 2048) -> dict:
    """Mitjana i desviació estàndard per canal (R, G, B), en escala 0–1, calculades amb els retalls de TRAIN.

    Es recorre l'array per blocs per no carregar-lo sencer en float (seria ~3 GB a 96 px).
    """
    n_pixels, suma, suma_quadrats = 0, np.zeros(3), np.zeros(3)
    for i in range(0, len(retalls_train), mida_bloc):
        bloc = np.asarray(retalls_train[i:i + mida_bloc], dtype=np.float64) / 255.0
        suma += bloc.sum(axis=(0, 1, 2))
        suma_quadrats += (bloc ** 2).sum(axis=(0, 1, 2))
        n_pixels += bloc.shape[0] * bloc.shape[1] * bloc.shape[2]
    mitjana = suma / n_pixels
    desviacio = np.sqrt(suma_quadrats / n_pixels - mitjana ** 2)
    return {"mitjana": mitjana.round(6).tolist(), "desviacio": desviacio.round(6).tolist(),
            "calculada_amb": "train", "n_retalls": int(len(retalls_train))}


def ruta_normalitzacio(mida: int) -> Path:
    return config.MODELS / f"normalitzacio_{mida}px.json"


def desar_normalitzacio(norm: dict, mida: int) -> Path:
    ruta = ruta_normalitzacio(mida)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(norm, indent=2), encoding="utf-8")
    return ruta


def carregar_normalitzacio(mida: int) -> dict:
    return json.loads(ruta_normalitzacio(mida).read_text(encoding="utf-8"))


class DatasetRetalls(Dataset):
    """Retalls d'una partició a una mida, normalitzats amb la mitjana i la desviació de train.

    Llegeix l'índex (etiqueta 0–11 de cada retall) i comprova que el nombre de classes coincideix amb
    `etiquetes.json`. Tot l'array es carrega en memòria com a uint8 (≈ 0,8 GB per a train a 96 px) per no
    llegir el disc a cada època; la conversió a float i la normalització es fan retall a retall.
    `transformacio` (opcional) és una funció tensor -> tensor que s'aplica abans de normalitzar
    (la farem servir per a l'augmentació a la fase 2B; a la configuració base és None).
    """

    def __init__(self, particio: str, mida: int, normalitzacio: dict, transformacio=None):
        retalls, self.index = rt.carregar_retalls(particio, mida)
        n_classes = et.carregar_json(config.ETIQUETES)["classificador"]["n_classes"]
        if self.index["etiqueta"].max() >= n_classes or self.index["etiqueta"].min() < 0:
            raise ValueError("Hi ha etiquetes fora del rang de etiquetes.json")
        self.particio, self.mida, self.n_classes = particio, mida, n_classes
        # np.array fa una còpia real a memòria (l'array del disc es llegeix amb mmap i és de només lectura)
        self.imatges = torch.from_numpy(np.array(retalls)).permute(0, 3, 1, 2)  # N x 3 x H x W, uint8
        self.etiquetes = torch.tensor(self.index["etiqueta"].to_numpy(), dtype=torch.long)  # còpia (pandas 3 dona arrays de només lectura)
        self.mitjana = torch.tensor(normalitzacio["mitjana"], dtype=torch.float32).view(3, 1, 1)
        self.desviacio = torch.tensor(normalitzacio["desviacio"], dtype=torch.float32).view(3, 1, 1)
        self.transformacio = transformacio

    def __len__(self):
        return len(self.etiquetes)

    def normalitzar(self, x_uint8: torch.Tensor) -> torch.Tensor:
        return (x_uint8.float() / 255.0 - self.mitjana) / self.desviacio

    def desnormalitzar(self, x: torch.Tensor) -> np.ndarray:
        """Tensor normalitzat (3 x H x W) -> imatge RGB H x W x 3 en 0–1, per mostrar-la."""
        return (x * self.desviacio + self.mitjana).clamp(0, 1).permute(1, 2, 0).numpy()

    def __getitem__(self, i):
        x = self.imatges[i]
        if self.transformacio is not None:
            x = self.transformacio(x)
        return self.normalitzar(x), self.etiquetes[i]
