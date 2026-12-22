# Adapted from `funcshape/layers/layerbase.py` in funcshape (https://github.com/jorgenriseth/funcshape) by Jørgen Riseth,
# which is licensed under the GNU General Public License v3.0 (https://github.com/jorgenriseth/funcshape/blob/main/LICENSE).
# Modified in 2026 for this project: removed SurfaceLayer; relative imports.

"""
Method: DLD (deep learning of diffeomorphisms; `dl` in the names).

The base class of the network layers.
"""

from torch.nn import Module
from abc import ABC, abstractmethod

from .derivatives import central_differences


class DeepShapeLayer(Module, ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def derivative(self, x, h=1e-4):
        pass

    @abstractmethod
    def project(self):
        pass

    def to(self, device):
        super().to(device)

    def set_require_grad(self, requires_grad):
        for p in self.parameters():
            p.requires_grad = requires_grad


class CurveLayer(DeepShapeLayer):
    def derivative(self, x, h=1e-4):
        return central_differences(self, x, h)
