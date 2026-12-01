r"""Rotation matrix of the Truss element for axes along any direction

The matrix given by ``Truss.update_rotation_matrix`` is checked to be finite,
orthonormal and right-handed, with the element axis as its first column,
for axes along the coordinate directions, along the global direction
`\{1, 1, 1\}^\top` and close to it, and along random directions; the
stiffness and mass matrices of an element along `\{1, 1, 1\}^\top` are
checked to be finite.

"""
import sys
sys.path.append('..')

import numpy as np
import pytest

from structfea.beamprop import BeamProp
from structfea import Truss, TrussData, TrussProbe, DOF, INT, DOUBLE


def _truss(axis):
    ncoords = np.array([[0.3, -0.2, 0.5], [0.3, -0.2, 0.5]], dtype=DOUBLE)
    ncoords[1] += axis
    truss = Truss(TrussProbe())
    truss.n1 = 1
    truss.n2 = 2
    truss.c1 = 0
    truss.c2 = DOF
    truss.update_rotation_matrix(ncoords.flatten())
    truss.update_probe_xe(ncoords.flatten())
    return truss, ncoords


def _T(truss):
    return np.array([[truss.r11, truss.r12, truss.r13],
                     [truss.r21, truss.r22, truss.r23],
                     [truss.r31, truss.r32, truss.r33]])


rng = np.random.default_rng(1)
AXES = ([(1, 0, 0), (0, 1, 0), (0, 0, -1), (1, 1, 1), (-2, -2, -2),
         (1, 1, 1 + 1e-12), (1, 1, 1 + 1e-9), (1, 1, 1.0000001),
         (1, 1, 1.001), (1, -1, 1), (3.5, 3.5, 3.5)]
        + [tuple(v) for v in rng.uniform(-1, 1, size=(10, 3))])


@pytest.mark.parametrize('axis', AXES)
def test_rotation_matrix_orthonormal(axis):
    """Finite, orthonormal and right-handed, first column along the axis"""
    axis = np.asarray(axis, dtype=float)
    truss, _ = _truss(axis)
    T = _T(truss)
    assert np.all(np.isfinite(T))
    assert np.allclose(T.T @ T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(T), 1., atol=1e-12)
    assert np.allclose(T[:, 0], axis/np.linalg.norm(axis), atol=1e-12)


def test_stiffness_and_mass_along_111():
    """Finite stiffness and mass matrices of an element along {1, 1, 1}"""
    data = TrussData()
    truss, _ = _truss(np.array([2., 2., 2.]))
    prop = BeamProp()
    prop.A = 3.e-4
    prop.E = 203.e9
    prop.G = 78.e9
    prop.intrho = 7.83e3*prop.A
    prop.intrhoy2 = 1.e-3
    prop.intrhoz2 = 2.e-3
    KC0r = np.zeros(data.KC0_SPARSE_SIZE, dtype=INT)
    KC0c = np.zeros(data.KC0_SPARSE_SIZE, dtype=INT)
    KC0v = np.zeros(data.KC0_SPARSE_SIZE, dtype=DOUBLE)
    truss.update_KC0(KC0r, KC0c, KC0v, prop)
    assert np.all(np.isfinite(KC0v))
    for mtype in (0, 1):
        Mr = np.zeros(data.M_SPARSE_SIZE, dtype=INT)
        Mc = np.zeros(data.M_SPARSE_SIZE, dtype=INT)
        Mv = np.zeros(data.M_SPARSE_SIZE, dtype=DOUBLE)
        truss.update_M(Mr, Mc, Mv, prop, mtype=mtype)
        assert np.all(np.isfinite(Mv))


if __name__ == '__main__':
    for axis in AXES:
        test_rotation_matrix_orthonormal(axis)
    test_stiffness_and_mass_along_111()
