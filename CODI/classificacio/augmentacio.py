"""Augmentació de dades per lots (fase 2B), pensada per als errors que vam veure a la fase 2A.

Totes les transformacions s'apliquen a un LOT de retalls en float 0–1 (B x 3 x H x W), abans de normalitzar,
amb paràmetres aleatoris diferents per a cada retall però vectoritzades (sense bucles per retall): així
l'augmentació costa pocs mil·lisegons per lot i no alenteix l'entrenament a CPU.
Només s'apliquen a TRAIN; validació i test es veuen sempre sense transformar.

Transformacions (i per què):
  - volteig horitzontal (p = 0,5): una peça vista en mirall continua sent la mateixa peça; el cavall pot
    mirar a esquerra o a dreta. NO fem volteig vertical: una peça cap per avall no apareix mai a les fotos.
  - escala i translació petites: les caixes del detector (etapa 5) no seran exactes; la peça pot quedar una
    mica més gran, més petita o desplaçada dins el retall. La zona que queda fora s'omple amb el mateix gris
    (114) del padding.
  - brillantor i contrast moderats: canvis de llum entre sessions i peces negres sobre caselles fosques.
    No toquem el to (hue): el color de la peça forma part de la classe.
  - esborrat aleatori (random erasing, opcional): tapa un rectangle petit amb gris, com quan una peça veïna
    tapa part de la peça; obliga la xarxa a no dependre d'una sola part de la silueta.
"""
import math

import torch
import torch.nn.functional as F

GRIS = 114 / 255  # mateix gris que el padding dels retalls

# Paràmetres per defecte (decidits abans d'entrenar, per raons físiques, no ajustats amb validació)
PARAMETRES_DEFECTE = {
    "volteig_horitzontal": 0.5,     # probabilitat
    "escala": 0.10,                 # factor d'escala uniforme a [0,90, 1,10]
    "translacio": 0.06,             # desplaçament màxim, fracció del costat (≈ 4 px a 64 px)
    "brillantor": 0.20,             # factor multiplicatiu uniforme a [0,8, 1,2]
    "contrast": 0.20,               # factor de contrast uniforme a [0,8, 1,2]
    "esborrat_p": 0.0,              # probabilitat d'esborrat aleatori (0 = desactivat)
    "esborrat_area": (0.02, 0.12),  # fracció de l'àrea del retall que s'esborra
    "esborrat_aspecte": (0.3, 3.3), # relació d'aspecte del rectangle esborrat
}


def _uniforme(n: int, a: float, b: float, g: torch.Generator) -> torch.Tensor:
    return a + (b - a) * torch.rand(n, generator=g)


class AugmentacioLot:
    """Augmentació d'un lot de retalls float 0–1. Els paràmetres que no es donen prenen el valor per defecte."""

    def __init__(self, **parametres):
        desconeguts = set(parametres) - set(PARAMETRES_DEFECTE)
        if desconeguts:
            raise ValueError(f"Paràmetres d'augmentació desconeguts: {desconeguts}")
        self.p = {**PARAMETRES_DEFECTE, **parametres}

    def __repr__(self):
        return f"AugmentacioLot({self.p})"

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        p, B = self.p, x.shape[0]
        # 1. Volteig horitzontal
        if p["volteig_horitzontal"] > 0:
            girar = torch.rand(B, generator=g) < p["volteig_horitzontal"]
            x = torch.where(girar.view(B, 1, 1, 1), x.flip(-1), x)
        # 2. Escala i translació (transformació afí amb mostreig bilineal; fora del retall, gris)
        if p["escala"] > 0 or p["translacio"] > 0:
            s = _uniforme(B, 1 - p["escala"], 1 + p["escala"], g)
            # en coordenades normalitzades [-1, 1] el costat mesura 2: un desplaçament t del costat és 2t
            tx = _uniforme(B, -p["translacio"], p["translacio"], g) * 2
            ty = _uniforme(B, -p["translacio"], p["translacio"], g) * 2
            # affine_grid diu, per a cada píxel de SORTIDA, d'on s'agafa a l'ENTRADA: entrada = (sortida - t) / s
            theta = torch.zeros(B, 2, 3)
            theta[:, 0, 0], theta[:, 1, 1] = 1 / s, 1 / s
            theta[:, 0, 2], theta[:, 1, 2] = -tx / s, -ty / s
            malla = F.affine_grid(theta, list(x.shape), align_corners=False)
            x = F.grid_sample(x - GRIS, malla, mode="bilinear", padding_mode="zeros", align_corners=False) + GRIS
        # 3. Brillantor i contrast
        if p["brillantor"] > 0:
            x = x * _uniforme(B, 1 - p["brillantor"], 1 + p["brillantor"], g).view(B, 1, 1, 1)
        if p["contrast"] > 0:
            c = _uniforme(B, 1 - p["contrast"], 1 + p["contrast"], g).view(B, 1, 1, 1)
            mitjana = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - mitjana) * c + mitjana
        x = x.clamp(0, 1)
        # 4. Esborrat aleatori: un rectangle gris a una posició i mida aleatòries
        if p["esborrat_p"] > 0:
            H, W = x.shape[-2:]
            aplicar = torch.rand(B, generator=g) < p["esborrat_p"]
            area = _uniforme(B, *p["esborrat_area"], g)
            log_r = _uniforme(B, math.log(p["esborrat_aspecte"][0]), math.log(p["esborrat_aspecte"][1]), g)
            r = torch.exp(log_r)
            h = (torch.sqrt(area * r) * H).clamp(1, H)
            w = (torch.sqrt(area / r) * W).clamp(1, W)
            y0 = torch.rand(B, generator=g) * (H - h)
            x0 = torch.rand(B, generator=g) * (W - w)
            files = torch.arange(H).view(1, H, 1)
            columnes = torch.arange(W).view(1, 1, W)
            mascara = ((files >= y0.view(B, 1, 1)) & (files < (y0 + h).view(B, 1, 1)) &
                       (columnes >= x0.view(B, 1, 1)) & (columnes < (x0 + w).view(B, 1, 1)) &
                       aplicar.view(B, 1, 1))
            x = torch.where(mascara.unsqueeze(1), torch.full_like(x, GRIS), x)
        return x
