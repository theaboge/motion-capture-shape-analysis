# Adapted from `funcshape/layers/sineseries.py` in funcshape (https://github.com/jorgenriseth/funcshape) by Jørgen Riseth,
# which is licensed under the GNU General Public License v3.0 (https://github.com/jorgenriseth/funcshape/blob/main/LICENSE).
# Modified in 2026 for this project: renamed; relative imports.

"""
Method: DLD (deep learning of diffeomorphisms; `dl` in the names).

The sine series layer of the network, with the projection that keeps it a diffeomorphism.
"""

import torch
from numpy import pi

from .layerbase import CurveLayer


class SineSeries(CurveLayer):
    def __init__(self, N, init_scale=0.0, p=1):
        super().__init__()
        self.N = N
        self.nvec = torch.arange(1, N + 1, dtype=torch.float)
        self.weights = torch.nn.Parameter(
            init_scale * torch.randn(N, 1, requires_grad=True)
        )
        self.p = p
        self.project()

    def forward(self, x):
        return x + ((torch.sin(pi * self.nvec * x) / (pi * self.nvec)) @ self.weights)

    def derivative(self, x, h=None):
        return 1.0 + torch.cos(pi * self.nvec * x) @ self.weights

    def project(self, eps=1e-6):
        with torch.no_grad():
            norm = self.weights.norm(p=1)
            if norm > 1.0 - eps:
                self.weights *= (1 - eps) / norm

    def to(self, device):
        self.nvec = self.nvec.to(device)
        return self
