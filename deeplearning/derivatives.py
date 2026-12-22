# Adapted from `funcshape/derivatives.py` in funcshape (https://github.com/jorgenriseth/funcshape) by Jørgen Riseth,
# which is licensed under the GNU General Public License v3.0 (https://github.com/jorgenriseth/funcshape/blob/main/LICENSE).
# Modified in 2026 for this project: removed the functions for surfaces (partial_differences, jacobian, batch_determinant, batch_trace) and the torch import.

"""
Method: DLD (deep learning of diffeomorphisms; `dl` in the names).

Central differences.
"""

def central_differences(f, x, h=1e-4, **kwargs):
    return (0.5 / h) * (f(x + h, **kwargs) - f(x - h, **kwargs))
