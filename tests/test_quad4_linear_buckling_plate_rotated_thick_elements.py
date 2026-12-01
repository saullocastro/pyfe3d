r"""Linear buckling of a thick square plate modelled with Quad4, rotated in
space

The buckling load of a hard simply supported plate with `b/h = 10` and
elements with `h/\ell = 1.2`, rotated in space, is compared with the Navier
solution of the Mindlin plate within 2 %.
"""
import sys
sys.path.append('..')

import numpy as np
import pytest
from numpy import isclose
from scipy.sparse import coo_matrix

from structfea.shellprop_utils import isotropic_plate
from structfea import Quad4, Quad4Data, Quad4Probe, INT, DOUBLE, DOF
from structfea.solver import linear_buckling


@pytest.mark.slow
def test_linear_buckling_plate(plot=False, mode=0):
    r"""Square plate with b/h = 10 and elements with h/l = 1.2

    The plate is hard simply supported, `w = 0` and the rotation about the
    normal to each edge in the plane of the plate equal to zero; the
    buckling load of each orientation is compared with the Navier solution
    of the Mindlin plate, ``rtol = 0.02``.

    Measured against the Navier solution of the Mindlin plate, with the
    13 x 13 mesh: +0.91 % with the default, the MITC4 transverse shear with
    the slopes of `w` of KG at the two-by-two points, +1.49 % with the
    slopes at the centroid, ``shear_model = 0`` or ``centroid_slopes = 1``,
    see ``tests/test_quad4_geometric_hourglass.py``. The modified one-point
    shear rule of Hughes, Taylor and Kanoknukulchai (1977) for the thick
    elements, which :class:`structfea.Quad4` does not use, gives +11.2 %, and
    with a soft simple support the result is within 3 % of the Kirchhoff
    value.

    Notes
    -----
    With these boundary conditions the Navier solution of the Mindlin plate,

    .. math::

        N_{cr} = \frac{N_{cr,K}}{1 + D \alpha^2/A_{55}}, \qquad \alpha^2 =
        \left(\frac{m \pi}{a}\right)^2 + \left(\frac{\pi}{b}\right)^2

    with `N_{cr,K}` the Kirchhoff value, is the exact reference; it is 5.6 %
    below the Kirchhoff value here. The modified one-point shear rule of
    Hughes, Taylor and Kanoknukulchai (1977) for the thick elements is
    stiffer through its spurious twist stiffness, see
    ``tests/test_quad4_thick_twist.py``, and with a soft simple support the
    same spurious stiffness brings the result close to the Kirchhoff value.

    With ``K6ROT = 1e4`` the thick plate (``h = 0.05`` m) has a worse
    drilling-to-bending stiffness ratio, causing an ill-conditioned
    ``KC0uu`` (condition number about 1e14);
    :func:`structfea.solver.linear_buckling` equilibrates the diagonal,
    estimates the Cayley shift and verifies that no lower load multiplier
    was missed.

    References
    ----------
    Hughes, T. J. R., Taylor, R. L., and Kanoknukulchai, W., A simple and
    efficient finite element for plate bending, International Journal for
    Numerical Methods in Engineering, 11(10), 1977, pp. 1529-1543,
    https://doi.org/10.1002/nme.1620111005.

    """
    thetas = np.linspace(-np.pi, np.pi, 5)

    nx = 13
    ny = 13

    a = 0.5
    b = 0.5
    h = 0.05 # m

    E = 203.e9 # Pa
    nu = 0.33
    prop = isotropic_plate(E=E, nu=nu, thickness=h)
    print(prop.scf_k13)
    print(prop.scf_k23)

    Nxx = -1.

    data = Quad4Data()
    probe = Quad4Probe()

    xtmp = np.linspace(0, a, nx)
    ytmp = np.linspace(0, b, ny)
    xmesh, ymesh = np.meshgrid(xtmp, ytmp)
    ncoords_local = np.vstack((xmesh.T.flatten(), ymesh.T.flatten(), np.zeros_like(ymesh.T.flatten()))).T

    x_local = ncoords_local[:, 0]
    y_local = ncoords_local[:, 1]
    z_local = ncoords_local[:, 2]

    for pitch in thetas:
        for yaw in thetas:
            print('pitch, yaw', pitch, yaw)

            x = np.cos(yaw)*np.cos(pitch)*x_local - np.sin(yaw)*y_local + np.cos(yaw)*np.sin(pitch)*z_local
            y = np.sin(yaw)*np.cos(pitch)*x_local + np.cos(yaw)*y_local + np.sin(yaw)*np.sin(pitch)*z_local
            z = -np.sin(pitch)*x_local + np.cos(pitch)*z_local

            ncoords = np.vstack((x, y, z)).T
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
            KGr = np.zeros(data.KG_SPARSE_SIZE*num_elements, dtype=INT)
            KGc = np.zeros(data.KG_SPARSE_SIZE*num_elements, dtype=INT)
            KGv = np.zeros(data.KG_SPARSE_SIZE*num_elements, dtype=DOUBLE)
            N = DOF*nx*ny

            init_k_KC0 = 0

            quads = []
            init_k_KG = 0
            for n1, n2, n3, n4 in zip(n1s, n2s, n3s, n4s):
                pos1 = nid_pos[n1]
                pos2 = nid_pos[n2]
                pos3 = nid_pos[n3]
                pos4 = nid_pos[n4]

                quad = Quad4(probe)
                quad.n1 = n1
                quad.n2 = n2
                quad.n3 = n3
                quad.n4 = n4
                quad.c1 = DOF*nid_pos[n1]
                quad.c2 = DOF*nid_pos[n2]
                quad.c3 = DOF*nid_pos[n3]
                quad.c4 = DOF*nid_pos[n4]
                # NOTE K6ROT = 1e4, see the Notes of the docstring
                quad.K6ROT = 1e4
                quad.init_k_KC0 = init_k_KC0
                quad.init_k_KG = init_k_KG
                quad.update_rotation_matrix(ncoords_flatten)
                quad.update_probe_xe(ncoords_flatten)
                quad.update_KC0(KC0r, KC0c, KC0v, prop)
                quad.update_KG_given_stress(Nxx, 0, 0, KGr, KGc, KGv)
                quads.append(quad)
                init_k_KC0 += data.KC0_SPARSE_SIZE
                init_k_KG += data.KG_SPARSE_SIZE

            print('elements created')

            KC0 = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).tocsc()
            KG = coo_matrix((KGv, (KGr, KGc)), shape=(N, N)).tocsc()

            print('sparse KC0 and KG created')

            # applying simply supported boundary conditions
            bk = np.zeros(N, dtype=bool)
            check = isclose(x_local, 0.) | isclose(x_local, a) | isclose(y_local, 0) | isclose(y_local, b)
            bk[0::DOF] = check
            bk[1::DOF] = check
            bk[2::DOF] = check
            # NOTE hard simple support: rotation about the local x axis on
            #      the edges x = 0, a and about the local y axis on the edges
            #      y = 0, b; the rotations of the plate are multiples of 90
            #      degrees, such that each local axis is a global one
            ex = np.array([np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch),
                           -np.sin(pitch)])
            ey = np.array([-np.sin(yaw), np.cos(yaw), 0.])
            assert isclose(np.abs(ex).max(), 1.) and isclose(np.abs(ey).max(), 1.)
            bk[3 + np.argmax(np.abs(ex))::DOF] |= isclose(x_local, 0.) | isclose(x_local, a)
            bk[3 + np.argmax(np.abs(ey))::DOF] |= isclose(y_local, 0.) | isclose(y_local, b)

            bu = ~bk

            KC0uu = KC0[bu, :][:, bu]
            KGuu = KG[bu, :][:, bu]

            num_eig_lb = max(mode+1, 3)

            # NOTE lowest load multipliers, see the Notes of the docstring
            eigvals, eigvecsu = linear_buckling(KC0uu, KGuu, num_eigvalues=num_eig_lb, tol=1e-9)

            load_mult = eigvals[0]
            P_cr_calc = load_mult*Nxx*b
            print('linear buckling load_mult =', load_mult)
            print('linear buckling P_cr_calc =', P_cr_calc)

            kcmin = 1e6
            mmin = 0
            for m in range(1, 21):
                kc = (m*b/a + a/(m*b))**2
                if kc <= kcmin:
                    kcmin = kc
                    mmin = m
            sigma_cr = -kcmin*np.pi**2*E/(12*(1-nu**2))*h**2/b**2
            P_cr_kirchhoff = sigma_cr*h*b
            D = E*h**3/(12*(1 - nu**2))
            alpha2 = (mmin*np.pi/a)**2 + (np.pi/b)**2
            P_cr_theory = P_cr_kirchhoff/(1 + D*alpha2/prop.A55)
            print('Kirchhoff P_cr', P_cr_kirchhoff)
            print('Mindlin P_cr_theory', P_cr_theory)
            assert isclose(P_cr_theory, P_cr_calc, rtol=0.02)

    if plot:
        import matplotlib.pyplot as plt

        u = np.zeros(N)
        u[bu] = eigvecsu[:, mode]
        plt.clf()
        plt.contourf(xmesh, ymesh, u[2::DOF].reshape(nx, ny).T)
        plt.show()


if __name__ == '__main__':
    test_linear_buckling_plate(plot=True, mode=0)

