r"""Static deflection of a single-ply orthotropic plate of Tria3R under a
point load, invariance under the material direction

Simply supported rectangular plate ``a = 3``, ``b = 7``, under a point load
at its centre. The material direction given to ``update_rotation_matrix``
is rotated by ``thetadeg`` and the ply angle by ``-thetadeg``, which leaves
the fibres along the same direction of the plate; the maximum deflection
must then be the one of ``thetadeg = 0`` for every angle, with
``rtol=1e-5``, and the internal forces must balance the external and
reaction forces.

Notes
-----
The single ply is laid at ``-thetadeg`` from the material direction, and the
material direction makes the angle ``thetadeg`` with the global `X` axis, so
that the fibres are along `X` for every ``thetadeg``. The element rotates
the constitutive matrices of the property from the material direction to
its own axes, with ``m11, m12, m21, m22`` of ``update_rotation_matrix``;
this rotation is the inverse of the one of the lamination angle. The
constitutive matrices in the element axes, and with them the deflection, are
therefore those of ``thetadeg = 0``, up to the round-off of the two
rotations.
"""
import sys
sys.path.append('..')

import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.sparse import coo_matrix

from structfea.shellprop_utils import laminated_plate
from structfea import Tria3R, Tria3RData, Tria3RProbe, INT, DOUBLE, DOF


def test_tria3r_static_point_load(plot=False, refinement=1):
    # NOTE keep thetadeg = 0 as first, to work as reference wmax_ref
    thetadegs = [0, -90, -60, -30, 30, 60, 90]
    for thetadeg in thetadegs:
        matx = (np.cos(np.deg2rad(thetadeg)), np.sin(np.deg2rad(thetadeg)), 0)
        print('matx', matx)

        data = Tria3RData()
        probe = Tria3RProbe()
        nx = 7*refinement
        ny = 11*refinement

        if (nx % 2) == 0:
            nx += 1
        if (ny % 2) == 0:
            ny += 1

        a = 3
        b = 7
        h = 0.005 # m

        E1 = 200e9
        E2 = 50e9
        nu12 = 0.3
        G12 = 8e9

        xtmp = np.linspace(0, a, nx)
        ytmp = np.linspace(0, b, ny)
        xmesh, ymesh = np.meshgrid(xtmp, ytmp)
        ncoords = np.vstack((xmesh.T.flatten(), ymesh.T.flatten(), np.zeros_like(ymesh.T.flatten()))).T
        x = ncoords[:, 0]
        y = ncoords[:, 1]
        z = ncoords[:, 2]
        ncoords_flatten = ncoords.flatten()

        nids = 1 + np.arange(ncoords.shape[0])
        nid_pos = dict(zip(nids, np.arange(len(nids))))
        nids_mesh = nids.reshape(nx, ny)
        n1s = nids_mesh[:-1, :-1].flatten()
        n2s = nids_mesh[1:, :-1].flatten()
        n3s = nids_mesh[1:, 1:].flatten()
        n4s = nids_mesh[:-1, 1:].flatten()

        num_elements = len(n1s)*2
        print('num_elements', num_elements)

        KC0r = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=INT)
        KC0c = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=INT)
        KC0v = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=DOUBLE)
        N = DOF*nx*ny

        prop = laminated_plate(stack=[-thetadeg], laminaprop=(E1, E2, nu12, G12, G12, G12), plyt=h)

        trias = []
        init_k_KC0 = 0
        for n1, n2, n3, n4 in zip(n1s, n2s, n3s, n4s):
            pos1 = nid_pos[n1]
            pos2 = nid_pos[n2]
            pos3 = nid_pos[n3]
            pos4 = nid_pos[n4]
            r1 = ncoords[pos1]
            r2 = ncoords[pos2]
            r3 = ncoords[pos3]
            r4 = ncoords[pos4]

            # first tria
            normal = np.cross(r2 - r1, r3 - r1)[2]
            assert normal > 0
            tria = Tria3R(probe)
            tria.n1 = n1
            tria.n2 = n2
            tria.n3 = n3
            tria.c1 = DOF*nid_pos[n1]
            tria.c2 = DOF*nid_pos[n2]
            tria.c3 = DOF*nid_pos[n3]
            tria.init_k_KC0 = init_k_KC0
            tria.update_rotation_matrix(ncoords_flatten, matx[0], matx[1], matx[2])
            tria.update_probe_xe(ncoords_flatten)
            tria.update_KC0(KC0r, KC0c, KC0v, prop)
            trias.append(tria)
            init_k_KC0 += data.KC0_SPARSE_SIZE

            # second tria
            normal = np.cross(r3 - r1, r4 - r1)[2]
            assert normal > 0
            tria = Tria3R(probe)
            tria.n1 = n1
            tria.n2 = n3
            tria.n3 = n4
            tria.c1 = DOF*nid_pos[n1]
            tria.c2 = DOF*nid_pos[n3]
            tria.c3 = DOF*nid_pos[n4]
            tria.init_k_KC0 = init_k_KC0
            tria.update_rotation_matrix(ncoords_flatten, matx[0], matx[1], matx[2])
            tria.update_probe_xe(ncoords_flatten)
            tria.update_KC0(KC0r, KC0c, KC0v, prop)
            trias.append(tria)
            init_k_KC0 += data.KC0_SPARSE_SIZE

        print('elements created')

        KC0 = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).tocsc()

        print('sparse KC0 created')

        # applying boundary conditions
        # simply supported
        bk = np.zeros(N, dtype=bool)
        edges = np.isclose(x, 0.) | np.isclose(x, a) | np.isclose(y, 0) | np.isclose(y, b)
        bk[2::DOF][edges] = True
        bk[0::DOF][edges] = True
        bk[1::DOF][edges] = True

        bu = ~bk

        # point load at center node
        fext = np.zeros(N)
        fmid = 1.
        middle = np.isclose(x, a/2) & np.isclose(y, b/2)
        fext[2::DOF][middle] = fmid

        KC0uu = KC0[bu, :][:, bu]
        assert fext[bu].sum() == fmid

        u = np.zeros(N)
        u[bu] = spsolve(KC0uu, fext[bu])

        w = u[2::DOF].reshape(nx, ny).T

        if thetadeg == 0:
            wmax_ref = w.max()
        else:
            print('wmax_ref, w.max()', wmax_ref, w.max())
            assert np.isclose(wmax_ref, w.max(), rtol=1e-5)

        fint = np.zeros(N)
        for tria in trias:
            tria.update_probe_xe(ncoords_flatten)
            tria.update_probe_ue(u)
            tria.update_fint(fint, prop)

        # NOTE adding reaction forces to external force vector
        Kku = KC0[bk, :][:, bu]
        fext[bk] = Kku @ u[bu]
        assert np.allclose(fint, fext)

    if plot:
        import matplotlib.pyplot as plt

        plt.gca().set_aspect('equal')
        levels = np.linspace(w.min(), w.max(), 300)
        plt.contourf(xmesh, ymesh, w, levels=levels)
        plt.colorbar()
        plt.show()


if __name__ == '__main__':
    test_tria3r_static_point_load(plot=True, refinement=1)
