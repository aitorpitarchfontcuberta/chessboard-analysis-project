"""Bucle d'entrenament amb validació a cada època, parada anticipada i desat del millor model (macro-F1 de val)."""
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from CODI import config
from CODI.classificacio import metriques as mt

N_FILS_CPU = 6  # fils de càlcul de PyTorch (mesurat: 6 fils és el més ràpid en aquest equip)
# Format de memòria «channels_last» (canals a l'última dimensió): a CPU, les convolucions d'oneDNN hi són
# ≈ 20 % més ràpides (mesurat: 0,65 -> 0,51 s per lot de 128 a 96 px); només canvien els arrodoniments.
FORMAT_MEMORIA = torch.channels_last


def _preparar(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous(memory_format=FORMAT_MEMORIA)


def fixar_llavor(llavor: int = config.LLAVOR) -> torch.Generator:
    """Fixa totes les fonts d'aleatorietat (Python, NumPy, PyTorch) i retorna un generador per al DataLoader."""
    random.seed(llavor)
    np.random.seed(llavor)
    torch.manual_seed(llavor)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(N_FILS_CPU)
    g = torch.Generator()
    g.manual_seed(llavor)
    return g


def carregadors(ds_train, ds_val, mida_lot: int, generador: torch.Generator):
    """DataLoaders: train es barreja a cada època (amb el generador fixat); val sempre en el mateix ordre."""
    dl_train = DataLoader(ds_train, batch_size=mida_lot, shuffle=True, generator=generador, num_workers=0)
    dl_val = DataLoader(ds_val, batch_size=256, shuffle=False, num_workers=0)
    return dl_train, dl_val


def _epoca_entrenament(model, carregador, funcio_perdua, optimitzador):
    """Una passada per train. Les mètriques de train es calculen amb les prediccions fetes DURANT l'època
    (amb el model canviant i la BatchNorm en mode entrenament), que és l'aproximació habitual."""
    model.to(memory_format=FORMAT_MEMORIA).train()
    perdua_total, ys, preds = 0.0, [], []
    for x, y in carregador:
        optimitzador.zero_grad()
        logits = model(_preparar(x))
        perdua = funcio_perdua(logits, y)
        perdua.backward()
        optimitzador.step()
        perdua_total += perdua.item() * len(y)
        ys.append(y.numpy()); preds.append(logits.argmax(1).numpy())
    ys, preds = np.concatenate(ys), np.concatenate(preds)
    return perdua_total / len(ys), mt.accuracy(ys, preds), mt.macro_f1(ys, preds)


@torch.no_grad()
def predir(model, carregador):
    """Retorna (etiquetes reals, prediccions, probabilitats N x 12, pèrdua mitjana) en mode avaluació."""
    model.to(memory_format=FORMAT_MEMORIA).eval()
    funcio_perdua = nn.CrossEntropyLoss(reduction="sum")
    perdua_total, ys, probs = 0.0, [], []
    for x, y in carregador:
        logits = model(_preparar(x))
        perdua_total += funcio_perdua(logits, y).item()
        ys.append(y.numpy()); probs.append(torch.softmax(logits, 1).numpy())
    ys, probs = np.concatenate(ys), np.concatenate(probs)
    return ys, probs.argmax(1), probs, perdua_total / len(ys)


def entrenar(model, dl_train, dl_val, epoques_max: int, paciencia: int, lr: float, ruta_model: Path,
             pesos_classes=None, verbose: bool = True) -> pd.DataFrame:
    """Entrena amb Adam i entropia creuada. Després de cada època avalua a validació; desa el model quan
    la macro-F1 de validació millora i s'atura si no millora durant `paciencia` èpoques seguides.
    Retorna l'historial (una fila per època)."""
    funcio_perdua = nn.CrossEntropyLoss(weight=pesos_classes)
    optimitzador = torch.optim.Adam(model.parameters(), lr=lr)
    historial, millor_f1, epoques_sense_millora = [], -1.0, 0
    ruta_model = Path(ruta_model)
    ruta_model.parent.mkdir(parents=True, exist_ok=True)
    for epoca in range(1, epoques_max + 1):
        t0 = time.time()
        p_tr, acc_tr, f1_tr = _epoca_entrenament(model, dl_train, funcio_perdua, optimitzador)
        t_train = time.time() - t0
        y_val, pred_val, _, p_val = predir(model, dl_val)
        acc_val, f1_val = mt.accuracy(y_val, pred_val), mt.macro_f1(y_val, pred_val)
        millora = f1_val > millor_f1
        if millora:
            millor_f1, epoques_sense_millora = f1_val, 0
            torch.save(model.state_dict(), ruta_model)
        else:
            epoques_sense_millora += 1
        historial.append({"epoca": epoca, "perdua_train": p_tr, "accuracy_train": acc_tr, "macro_f1_train": f1_tr,
                          "perdua_val": p_val, "accuracy_val": acc_val, "macro_f1_val": f1_val,
                          "temps_train_s": round(t_train, 1), "temps_total_s": round(time.time() - t0, 1),
                          "millor": millora})
        if verbose:
            print(f"època {epoca:2d} | pèrdua {p_tr:.4f} / {p_val:.4f} | acc {acc_tr:.4f} / {acc_val:.4f} | "
                  f"macro-F1 {f1_tr:.4f} / {f1_val:.4f} | {time.time() - t0:5.1f} s{'  * desat' if millora else ''}",
                  flush=True)
        if epoques_sense_millora >= paciencia:
            if verbose:
                print(f"Parada anticipada: {paciencia} èpoques sense millorar la macro-F1 de validació")
            break
    return pd.DataFrame(historial)


def desar_configuracio(ruta: Path, configuracio: dict) -> None:
    Path(ruta).write_text(json.dumps(configuracio, ensure_ascii=False, indent=2), encoding="utf-8")


def carregar_configuracio(ruta: Path) -> dict:
    return json.loads(Path(ruta).read_text(encoding="utf-8"))
