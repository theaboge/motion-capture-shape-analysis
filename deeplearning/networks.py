# Adapted from `funcshape/networks.py` in funcshape (https://github.com/jorgenriseth/funcshape) by Jørgen Riseth,
# which is licensed under the GNU General Public License v3.0 (https://github.com/jorgenriseth/funcshape/blob/main/LICENSE).
# Modified in 2026 for this project: removed SurfaceReparametrizer; relative imports.

"""
Method: DLD (deep learning of diffeomorphisms; `dl` in the names).

The network: the layers composed into one reparametrization.
"""

from abc import ABC, abstractmethod

from torch import no_grad, ones_like
from torch.nn import Module, ModuleList

from .layerbase import DeepShapeLayer


class ShapeReparamBase(Module, ABC):
    def __init__(self, layerlist):
        super().__init__()
        self.layerlist = ModuleList(layerlist)
        for layer in layerlist:
            assert isinstance(
                layer, DeepShapeLayer
            ), "Layers must inherit DeepShapeLayer"

        self.project()

    def forward(self, x):
        for layer in self.layerlist:
            x = layer(x)
        return x

    @abstractmethod
    def derivative(self, x, h):
        pass

    def project(self, **kwargs):
        with no_grad():
            for module in self.modules():
                if isinstance(module, DeepShapeLayer):
                    module.project(**kwargs)

    def to(self, device):
        super().to(device)
        for module in self.modules():
            if isinstance(module, DeepShapeLayer):
                module.to(device)

        return self

    def attach(self):
        self._require_grad(True)

    def detach(self):
        self._require_grad(False)

    def _require_grad(self, requires_grad):
        for p in self.parameters():
            p.requires_grad = requires_grad


class CurveReparametrizer(ShapeReparamBase):
    def derivative(self, x, h):
        dc = ones_like(x)
        for layer in self.layerlist:
            dc = dc * layer.derivative(x, h)
            x = layer(x)
        return dc
