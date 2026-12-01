r"""Natural frequency of an orthotropic plate on a distorted Quad4 mesh, with
the material axes given by ``matx``

The fundamental frequency of the plate, with the material direction ``matx``
at angles from -90 to 90 degrees and the lamination angle following it,
must equal that of ``thetadeg = 0`` to ``rtol = 1e-5``.

Notes
-----
The single ply is laid at ``-thetadeg`` from the material direction, and the
material direction makes the angle ``thetadeg`` with the global `X` axis, so
that the fibres are along `X` for every ``thetadeg``. The element rotates
the constitutive matrices of the property from the material direction to
its own axes, with ``m11, m12, m21, m22`` of ``update_rotation_matrix``;
this rotation is the inverse of the one of the lamination angle. The
constitutive matrices in the element axes, and with them the frequency, are
therefore those of ``thetadeg = 0``, up to the round-off of the two
rotations.
The mesh is distorted with the same random seed for every ``thetadeg``, so
that only the material direction changes.
"""
import sys
sys.path.append('..')

import numpy as np
from numpy import isclose
from scipy.sparse import coo_matrix

from structfea.shellprop_utils import laminated_plate
from structfea import Quad4, Quad4Data, Quad4Probe, INT, DOUBLE, DOF
from structfea.solver import natural_frequency


def test_nat_freq_plate(plot=False, mode=0):
    """Fundamental frequency for each material direction ``matx`` on a
    randomly distorted mesh of convex elements, compared with that of
    ``thetadeg = 0``; ``plot`` plots the mode ``mode``"""
    # NOTE keep thetadeg = 0 as first, to work as reference wmax_ref
    thetadegs = [0, -90, -60, -30, 30, 60, 90]
    for thetadeg in thetadegs:
        matx = (np.cos(np.deg2rad(thetadeg)), np.sin(np.deg2rad(thetadeg)), 0)
        print('matx', matx)
        data = Quad4Data()
        probe = Quad4Probe()
        nx = 9
        ny = 11

        a = 0.3
        b = 0.5
        h = 0.01 # m

        E1 = 200e9
        E2 = 50e9
        nu12 = 0.3
        G12 = 8e9
        rho = 7.83e3 # kg/m3

        xtmp = np.linspace(0, a, nx)
        ytmp = np.linspace(0, b, ny)

        dx = xtmp[1] - xtmp[0]
        dy = ytmp[1] - ytmp[0]

        xmesh, ymesh = np.meshgrid(xtmp, ytmp)
        ncoords = np.vstack((xmesh.T.flatten(), ymesh.T.flatten(), np.zeros_like(ymesh.T.flatten()))).T

        x = ncoords[:, 0]
        y = ncoords[:, 1]
        z = ncoords[:, 2]

        inner = np.logical_not(isclose(x, 0) | isclose(x, a) | isclose(y, 0) | isclose(y, b))
        # NOTE independent random fractions along x and y, up to 0.25 of the
        #      element size, which keep every element convex
        np.random.seed(20)
        rdmx = -1 + 2*np.random.rand(x[inner].shape[0])
        rdmy = -1 + 2*np.random.rand(y[inner].shape[0])
        x[inner] += dx*rdmx*0.25
        y[inner] += dy*rdmy*0.25
        # NOTE the coordinates passed to the elements, after the distortion
        ncoords_flatten = ncoords.flatten()

        nids = 1 + np.arange(ncoords.shape[0])
        nid_pos = dict(zip(nids, np.arange(len(nids))))
        nids_mesh = nids.reshape(nx, ny)
        n1s = nids_mesh[:-1, :-1].flatten()
        n2s = nids_mesh[1:, :-1].flatten()
        n3s = nids_mesh[1:, 1:].flatten()
        n4s = nids_mesh[:-1, 1:].flatten()

        num_elements = len(n1s)
        print('num_elements', num_elements)

        KC0r = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=INT)
        KC0c = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=INT)
        KC0v = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=DOUBLE)
        Mr = np.zeros(data.M_SPARSE_SIZE*num_elements, dtype=INT)
        Mc = np.zeros(data.M_SPARSE_SIZE*num_elements, dtype=INT)
        Mv = np.zeros(data.M_SPARSE_SIZE*num_elements, dtype=DOUBLE)
        N = DOF*nx*ny

        prop = laminated_plate(stack=[-thetadeg], laminaprop=(E1, E2, nu12,
            G12, G12, G12), plyt=h, rho=rho)

        quads = []
        init_k_KC0 = 0
        init_k_M = 0
        for n1, n2, n3, n4 in zip(n1s, n2s, n3s, n4s):
            pos1 = nid_pos[n1]
            pos2 = nid_pos[n2]
            pos3 = nid_pos[n3]
            pos4 = nid_pos[n4]
            r1 = ncoords[pos1]
            r2 = ncoords[pos2]
            r3 = ncoords[pos3]
            r4 = ncoords[pos4]
            # NOTE convex element: positive cross products at the four corners
            for ra, rb, rc in ((r4, r1, r2), (r1, r2, r3), (r2, r3, r4), (r3, r4, r1)):
                assert np.cross(rb - ra, rc - rb)[2] > 0
            quad = Quad4(probe)
            quad.n1 = n1
            quad.n2 = n2
            quad.n3 = n3
            quad.n4 = n4
            quad.c1 = DOF*nid_pos[n1]
            quad.c2 = DOF*nid_pos[n2]
            quad.c3 = DOF*nid_pos[n3]
            quad.c4 = DOF*nid_pos[n4]
            quad.init_k_KC0 = init_k_KC0
            quad.init_k_M = init_k_M
            quad.K6ROT = 100.
            quad.update_rotation_matrix(ncoords_flatten, matx[0], matx[1], matx[2])
            quad.update_probe_xe(ncoords_flatten)
            quad.update_KC0(KC0r, KC0c, KC0v, prop)
            quad.update_M(Mr, Mc, Mv, prop, mtype=2)
            quads.append(quad)
            init_k_KC0 += data.KC0_SPARSE_SIZE
            init_k_M += data.M_SPARSE_SIZE

        print('elements created')

        KC0 = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).tocsc()
        M = coo_matrix((Mv, (Mr, Mc)), shape=(N, N)).tocsc()

        print('sparse KC0 and M created')

        bk = np.zeros(N, dtype=bool)
        check = np.isclose(x, 0.) | np.isclose(x, a) | np.isclose(y, 0) | np.isclose(y, b)
        bk[0::DOF] = check
        bk[1::DOF] = check
        bk[2::DOF] = check

        bu = ~bk

        KC0uu = KC0[bu, :][:, bu]
        Muu = M[bu, :][:, bu]

        num_eigenvalues = 2

        print('eig solver begin')
        # solves Ax = lambda M x
        # we have Ax - lambda M x = 0, with lambda = omegan**2

        # NOTE structfea.solver.natural_frequency equilibrates the diagonal
        #      before calling the eigensolver and returns the circular
        #      frequencies already sorted
        omegan, eigvecsu = natural_frequency(KC0uu, Muu, num_eigvalues=num_eigenvalues, tol=1e-6)

        print('eig solver end')

        eigvecs = np.zeros((N, eigvecsu.shape[1]), dtype=float)
        eigvecs[bu, :] = eigvecsu

        u = np.zeros(N)
        u[bu] = eigvecsu[:, mode]

        if thetadeg == 0:
            wmn_ref = omegan[0]
        else:
            print('wmn_ref, wmn', wmn_ref, omegan[0])
            assert np.isclose(wmn_ref, omegan[0], rtol=1e-5)

    if plot:
        import matplotlib.pyplot as plt

        plt.clf()
        for n1, n2, n3, n4 in zip(n1s, n2s, n3s, n4s):
            pos1 = nid_pos[n1]
            pos2 = nid_pos[n2]
            pos3 = nid_pos[n3]
            pos4 = nid_pos[n4]
            r1 = ncoords[pos1]
            r2 = ncoords[pos2]
            r3 = ncoords[pos3]
            r4 = ncoords[pos4]
            plt.plot([r1[0], r2[0]], [r1[1], r2[1]], 'k-')
            plt.plot([r2[0], r3[0]], [r2[1], r3[1]], 'k-')
            plt.plot([r3[0], r4[0]], [r3[1], r4[1]], 'k-')
            plt.plot([r4[0], r1[0]], [r4[1], r1[1]], 'k-')
        plt.contourf(xmesh, ymesh, u[2::DOF].reshape(nx, ny).T)
        plt.show()

    assert np.isclose(wmn_ref, omegan[0], rtol=0.05)


if __name__ == '__main__':
    test_nat_freq_plate(plot=True, mode=0)

