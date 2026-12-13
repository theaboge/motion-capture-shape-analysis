import numpy as np
import torch


def numpy_nans(dim, *args, **kwargs):
    arr = np.empty(dim, *args, **kwargs)
    arr.fill(np.nan)
    return arr


def col_linspace(start, end, N):
    return torch.linspace(start, end, N).unsqueeze(-1)
