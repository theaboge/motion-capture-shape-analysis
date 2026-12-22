# Adapted from `funcshape/utils.py` in funcshape (https://github.com/jorgenriseth/funcshape) by Jørgen Riseth,
# which is licensed under the GNU General Public License v3.0 (https://github.com/jorgenriseth/funcshape/blob/main/LICENSE).
# Modified in 2026 for this project: removed torch_square_grid.

"""
Method: DLD (deep learning of diffeomorphisms; `dl` in the names).

Small tensor helpers.
"""

import numpy as np
import torch


def numpy_nans(dim, *args, **kwargs):
    arr = np.empty(dim, *args, **kwargs)
    arr.fill(np.nan)
    return arr


def col_linspace(start, end, N):
    return torch.linspace(start, end, N).unsqueeze(-1)
