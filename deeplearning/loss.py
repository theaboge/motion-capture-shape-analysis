# Adapted from `funcshape/loss.py` in funcshape (https://github.com/jorgenriseth/funcshape) by Jørgen Riseth,
# which is licensed under the GNU General Public License v3.0 (https://github.com/jorgenriseth/funcshape/blob/main/LICENSE).
# Modified in 2026 for this project: removed SurfaceDistance, ComponentDistance, component_mse and ImageComponentDistance; relative imports.

"""
Method: DLD (deep learning of diffeomorphisms; `dl` in the names).

The loss: the L2 distance between q and the reparametrized r, at K points.
"""

from abc import ABC, abstractmethod

import torch

from .utils import col_linspace


class ShapeDistanceBase(ABC):
    @abstractmethod
    def create_point_collection(self, k):
        pass

    @abstractmethod
    def get_determinant(self, network):
        pass

    def __init__(self, q, r, k, h=1e-3):
        self.h = h
        self.X = self.create_point_collection(k)
        self.k = k ** (self.X.shape[-1])
        self.r = r
        self.Q = q(self.X, h=self.h)

    def loss_func(self, U, Y):
        return ((self.Q - torch.sqrt(U + 1e-8) * self.r(Y, self.h)) ** 2).sum() / self.k

    def get_last(self):
        return self.loss

    def to(self, device):
        self.X = self.X.to(device)
        self.Q = self.Q.to(device)
        return self

    def __call__(self, network):
        Y = network(self.X)
        U = self.get_determinant(network)

        # Check for invalid derivatives. Retry projection, or raise error.
        if U.min() < 0.0 or torch.isnan(U.min()):
            network.project()
            Y = network(self.X)
            U = self.get_determinant(network)
            if U.min() < 0.0 or torch.isnan(U.min()):
                raise ValueError(
                    f"ProjectionError: derivative minimum is {float(U.min())}"
                )

        loss = self.loss_func(U, Y)
        self.loss = float(loss)
        return loss


class CurveDistance(ShapeDistanceBase):
    def create_point_collection(self, k):
        return col_linspace(0, 1, k)

    def get_determinant(self, network):
        return network.derivative(self.X, self.h)
