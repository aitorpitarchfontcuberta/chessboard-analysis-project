"""CNN petita per classificar retalls de peces en 12 classes, entrenada des de zero."""
import torch
from torch import nn


def bloc_conv(entrada: int, sortida: int) -> nn.Sequential:
    """Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2. Cada bloc divideix la mida espacial per 2.

    La convolució no porta biaix perquè la BatchNorm que la segueix ja n'aprèn un (seria redundant).
    """
    return nn.Sequential(
        nn.Conv2d(entrada, sortida, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(sortida),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CNNPeces(nn.Module):
    """4 blocs conv-BN-ReLU-pool + mitjana global (global average pooling) + capa lineal de 12 sortides.

    Amb retalls de 96 px: 96 -> 48 -> 24 -> 12 -> 6; amb 64 px: 64 -> 32 -> 16 -> 8 -> 4. Gràcies a la
    mitjana global, la mateixa arquitectura (i el mateix nombre de paràmetres) serveix per a les dues mides.
    La sortida són 12 «logits» (puntuacions sense normalitzar); softmax els converteix en probabilitats.
    """

    def __init__(self, n_classes: int = 12, canals=(16, 32, 64, 128), dropout: float = 0.0):
        super().__init__()
        capes, entrada = [], 3
        for c in canals:
            capes.append(bloc_conv(entrada, c))
            entrada = c
        self.extractor = nn.Sequential(*capes)
        self.classificador = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(entrada, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classificador(self.extractor(x))


def nombre_parametres(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
