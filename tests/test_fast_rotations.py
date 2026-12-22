"""
Method: DP and DLD.

Tests that the compiled SRVT and reparametrization in shapes/fast_rotations.py give the same results as the Python versions in shapes/so3_math.py and shapes/curves.py. Run with `pytest tests` from the project root.
"""

import numpy as np
import pytest

from shapes import curves
from shapes.fast_rotations import srvt_vector, reparameterize_fast
from shapes.mocap_io import load_curve
from shapes.so3_math import SRVT, skew_to_vector
from dataset import paths_for


@pytest.fixture(scope="module", params=[1, 3, 24])
def curve(request):
    c = load_curve(request.param, *paths_for(request.param))
    return np.ascontiguousarray(c), np.linspace(0, 1, c.shape[1])


def test_srvt_matches_reference(curve):
    c, I = curve
    q_ref = skew_to_vector(SRVT(c, I))
    q = srvt_vector(c, I)
    assert q.shape == q_ref.shape
    # The compiled version repeats the Python operations in the same order, so the two agree to the last digit. This
    # matters for DL, whose optimization is sensitive to the rounding noise in the entries of joints that do not move.
    assert np.abs(q - q_ref).max() <= 1e-12


def test_reparameterize_matches_reference(curve):
    c, I = curve
    n = c.shape[1]
    # a smooth increasing map with phi(0)=0, phi(1)=1, sampled on the frame grid
    phi = I + 0.08 * np.sin(2 * np.pi * I) / (2 * np.pi) * 2
    phi[0], phi[-1] = 0.0, 1.0
    ref = curves.reparameterize_reference(phi, I, c)
    fast = reparameterize_fast(phi, I, c)
    assert fast.shape == ref.shape
    assert np.abs(fast - ref).max() <= 1e-10
    # the result is still a set of rotation matrices
    R = fast[:, n // 2]
    assert np.abs(np.einsum("jab,jcb->jac", R, R) - np.eye(3)).max() <= 1e-10


def test_identity_reparameterization_returns_the_curve(curve):
    c, I = curve
    assert np.abs(reparameterize_fast(I, I, c) - c).max() <= 1e-10
