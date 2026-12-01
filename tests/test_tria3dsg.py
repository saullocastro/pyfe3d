r"""Verification of Tria3DSG, the discrete shear gap triangle

The element is described in :mod:`structfea.tria3dsg` and follows Bletzinger,
Bischoff and Ramm (2000). The tests below check the properties the DSG
field gives and contrast them throughout with the centroid-sampled shear
field of :class:`structfea.tria3r.Tria3R` with ``shear_model = 0``. The
default of Tria3R is this element's DSG field, ``shear_model =
1``, see ``tests/test_tria3r_shear_model_dsg.py``; every Tria3R built in
this module is given the centroid-sampled field and ``alpha_shear_locking =
0.7`` explicitly by :func:`legacy_tria3r`, unless a test sets
``alpha_shear_locking`` itself.

The tests check the element against exact states with closed-form energies
(rigid-body modes, constant transverse shear, Kirchhoff curvatures,
constant membrane strain, an imposed slope for the von Kármán terms, an
unsymmetric laminate), against Tria3R and Quad4, and against the thin-plate
references of Timoshenko and Woinowsky-Krieger (1959) and Leissa (1969).

Notes
-----
The discrete shear gap field is the one of Bletzinger, Bischoff and Ramm
[1]_.

The centroid-sampled shear field of Tria3R with ``shear_model = 0`` has its
transverse shear stiffnesses divided by `1 + \alpha \ell^2/h^2` against
the shear locking, which leaves it unable to reproduce a constant
transverse shear state and makes it converge to the wrong answer on bending
problems.

The unsymmetric laminate of
:func:`test_unsymmetric_laminate_couples_membrane_and_bending_exactly`,
``UNSYM_STACK``, ``UNSYM_PLYT`` and ``UNSYM_LAMINAPROP``, is the stacking of
cylinder Z22 and the material Geier1997 of Castro et al. [2]_, Tables 3 and
4, p. 307, with ``G23`` set equal to ``G12 = G13`` instead of 3.400 GPa.

References
----------
.. [1] Bletzinger, K.-U., Bischoff, M. and Ramm, E., A unified approach for
   shear-locking-free triangular and rectangular shell finite elements,
   Computers & Structures, 75(3), 321-334, 2000.
   https://doi.org/10.1016/S0045-7949(99)00140-6
.. [2] Castro, S. G. P., Mittelstedt, C., Monteiro, F. A. C., Arbelo, M. A.,
   Ziegmann, G. and Degenhardt, R., Linear buckling predictions of
   unstiffened laminated composite cylinders and cones under various loading
   and boundary conditions using semi-analytical models, Composite
   Structures, 118, 303-315, 2014.
   https://doi.org/10.1016/j.compstruct.2014.07.037

"""
import sys
sys.path.append('..')

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from structfea.shellprop_utils import isotropic_plate, laminated_plate
from structfea.solver import linear_buckling, natural_frequency
from structfea import (Tria3DSG, Tria3DSGData, Tria3DSGProbe,
                    Tria3R, Tria3RData, Tria3RProbe,
                    Quad4, Quad4Data, Quad4Probe,
                    Quad4R, Quad4RData, Quad4RProbe,
                    INT, DOUBLE, DOF)

E_ISO = 210.e9
NU_ISO = 0.3
def legacy_tria3r(el):
    r"""Give a Tria3R the centroid-sampled transverse shear

    ``shear_model = 0`` with ``alpha_shear_locking = 0.7``, which the
    contrasts of this module are about. Any other
    element is left alone.
    """
    if isinstance(el, Tria3R):
        el.shear_model = 0
        el.alpha_shear_locking = 0.7


# NOTE a deliberately irregular triangle, so that no result below can be an
#      accident of symmetry
IRREGULAR = np.array([[0.13, -0.07, 0.], [1.21, 0.31, 0.], [0.44, 0.93, 0.]])


def element_K(cls, Data, Probe, ncoords, h, drilling_model=0, alpha=None):
    r"""Single-element stiffness matrix in global coordinates

    ``alpha``, when given, sets ``alpha_shear_locking`` on elements that
    have it; left alone otherwise.
    """
    prop = isotropic_plate(thickness=h, E=E_ISO, nu=NU_ISO)
    nn = len(ncoords)
    flat = ncoords.flatten()
    data = Data()
    el = cls(Probe())
    legacy_tria3r(el)
    for k in range(nn):
        setattr(el, 'n%d' % (k + 1), k + 1)
        setattr(el, 'c%d' % (k + 1), DOF*k)
    el.init_k_KC0 = 0
    el.drilling_model = drilling_model
    if alpha is not None:
        el.alpha_shear_locking = alpha
    N = DOF*nn
    KC0r = np.zeros(data.KC0_SPARSE_SIZE, dtype=INT)
    KC0c = np.zeros(data.KC0_SPARSE_SIZE, dtype=INT)
    KC0v = np.zeros(data.KC0_SPARSE_SIZE, dtype=DOUBLE)
    el.update_rotation_matrix(flat, 0., 0., 1.)
    el.update_probe_xe(flat)
    el.update_area()
    el.update_KC0(KC0r, KC0c, KC0v, prop)
    K = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).toarray()
    return K, el, prop


def mesh_patch(n, L, triangles=True):
    r"""``n`` by ``n`` patch of side ``L``, each cell split into triangles"""
    xs = np.linspace(0., L, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    nid = np.arange((n + 1)**2).reshape(n + 1, n + 1)
    X = X.ravel()
    Y = Y.ravel()
    cells = []
    for i in range(n):
        for j in range(n):
            q = (nid[i, j], nid[i+1, j], nid[i+1, j+1], nid[i, j+1])
            if triangles:
                cells += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
            else:
                cells.append(q)
    return X, Y, cells


def assemble(cls, Data, Probe, X, Y, cells, h):
    prop = isotropic_plate(thickness=h, E=E_ISO, nu=NU_ISO)
    nn = len(X)
    flat = np.vstack((X, Y, np.zeros(nn))).T.flatten()
    data = Data()
    probe = Probe()
    N = DOF*nn
    ne = len(cells)
    KC0r = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=INT)
    KC0c = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=INT)
    KC0v = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=DOUBLE)
    init_k_KC0 = 0
    for e in cells:
        el = cls(probe)
        legacy_tria3r(el)
        for a in range(len(e)):
            setattr(el, 'n%d' % (a + 1), e[a] + 1)
            setattr(el, 'c%d' % (a + 1), DOF*e[a])
        el.init_k_KC0 = init_k_KC0
        el.update_rotation_matrix(flat, 0., 0., 1.)
        el.update_probe_xe(flat)
        el.update_area()
        el.update_KC0(KC0r, KC0c, KC0v, prop)
        init_k_KC0 += data.KC0_SPARSE_SIZE
    return coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).toarray(), N


def test_rigid_body_modes_are_exact():
    r"""All six rigid-body modes must carry no energy

    Checked to machine precision.

    Notes
    -----
    The discrete shear gap is built by integrating the rotations along the
    edges, which is itself an exact statement for a rigid motion, so this
    holds to machine precision rather than approximately.

    """
    K, el, prop = element_K(Tria3DSG, Tria3DSGData, Tria3DSGProbe,
                            IRREGULAR, 0.01)
    scale = np.abs(K).max()
    assert np.abs(K - K.T).max()/scale < 1e-14
    for a in range(3):
        ue = np.zeros(18)
        ue[a::DOF] = 1.
        energy = abs(ue.dot(K.dot(ue)))/scale
        print('translation %d energy/max|K| = %.3e' % (a, energy))
        assert energy < 1e-14
    for axis in range(3):
        ue = np.zeros(18)
        omega = np.zeros(3)
        omega[axis] = 1.
        for i in range(3):
            ue[DOF*i:DOF*i + 3] = np.cross(omega, IRREGULAR[i])
            ue[DOF*i + 3:DOF*i + 6] = omega
        energy = abs(ue.dot(K.dot(ue)))/scale
        print('rotation %d energy/max|K| = %.3e' % (axis, energy))
        assert energy < 1e-14


def test_rank_matches_tria3r_and_assembly_removes_the_spurious_modes():
    r"""Seven zero eigenvalues alone, six once assembled

    A single element has seven zero eigenvalues, of which one is spurious,
    and an assembled patch has six. Tria3R has the same count.

    Notes
    -----
    A three-node element has 18 degrees-of-freedom and only eleven
    independent constant strain measures, three membrane, three curvature,
    two transverse shear and three drilling, so a single element has seven
    zero eigenvalues of which one is spurious. Tria3R has the same count for
    the same reason.

    The drilling term is what makes the difference between eleven and nine:
    it is integrated with three points, since a single point supplies one
    constraint and leaves two `r_z` combinations free, which gives eight
    zero eigenvalues in an assembled patch instead of six.

    """
    for label, cls, Data, Probe in [('Tria3DSG', Tria3DSG, Tria3DSGData,
                                     Tria3DSGProbe),
                                    ('Tria3R', Tria3R, Tria3RData,
                                     Tria3RProbe)]:
        K, el, prop = element_K(cls, Data, Probe, IRREGULAR, 0.01)
        ev = np.linalg.eigvalsh(K)/np.abs(K).max()
        nzeros = int((np.abs(ev) < 1e-11).sum())
        print('%-9s single element zero eigenvalues: %d' % (label, nzeros))
        assert nzeros == 7, (label, nzeros)
        for n in (2, 3, 4):
            X, Y, cells = mesh_patch(n, 0.4)
            Kp, N = assemble(cls, Data, Probe, X, Y, cells, 0.01)
            evp = np.linalg.eigvalsh(Kp)/np.abs(Kp).max()
            nzp = int((np.abs(evp) < 1e-11).sum())
            print('%-9s patch n = %d, %d DOF, zero eigenvalues: %d'
                  % (label, n, N, nzp))
            assert nzp == 6, (label, n, nzp)


def test_constant_transverse_shear_state_is_exact():
    r"""The property Tria3R cannot deliver

    The strain energy of the state `w = cx`, every rotation at zero, against
    its closed form, the transverse shear energy. The DSG reproduces it
    exactly at any element size, while Tria3R is short by its stabilisation
    factor, which reaches `7 \times 10^{-9}` for the largest element below.

    Notes
    -----
    With `w = cx` and every rotation at zero the curvature vanishes and the
    transverse shear strain is the constant `c`, so the whole energy is
    `A_{55} c^2 A/2`, with `A` the element area.

    """
    for L, h in [(1.0, 0.01), (0.1, 0.01), (0.01, 0.01), (0.01, 0.1),
                 (100., 0.01)]:
        nc = np.array([[0., 0., 0.], [L, 0., 0.], [L, L, 0.]])
        got = {}
        for label, cls, Data, Probe in [('Tria3DSG', Tria3DSG, Tria3DSGData,
                                         Tria3DSGProbe),
                                        ('Tria3R', Tria3R, Tria3RData,
                                         Tria3RProbe)]:
            K, el, prop = element_K(cls, Data, Probe, nc, h)
            c = 1.e-4
            ue = np.zeros(18)
            ue[2::DOF] = c*nc[:, 0]
            got[label] = ((0.5*ue.dot(K.dot(ue)))
                          / (0.5*prop.A55*c**2*el.area))
        print('L = %-8g h = %-6g Tria3DSG %.15f   Tria3R %.6e'
              % (L, h, got['Tria3DSG'], got['Tria3R']))
        assert np.isclose(got['Tria3DSG'], 1., rtol=1e-12), (L, h)


def test_kirchhoff_states_produce_no_parasitic_shear():
    r"""The locking-free property, and the reason no parameter is needed

    The strain energy of the three constant-curvature states with the
    Kirchhoff rotations, against the closed-form bending energy, which the
    element energy equals to machine precision.

    Tria3R is 8 to 23 per cent above that on the same triangle, which is the
    parasitic shear its stabilisation is there to suppress.

    Notes
    -----
    With the rotations set to the Kirchhoff values `\boldsymbol{\phi} =
    \nabla w` the exact transverse shear strain is zero, and the energy is
    the bending energy `\boldsymbol{\kappa}^\top \boldsymbol{D}
    \boldsymbol{\kappa} A/2`, with `A` the element area.

    A displacement-based three-node triangle cannot represent the quadratic
    `w` in its interior and so develops parasitic shear, which is what locks
    it. The DSG operator uses only the nodal values and gives exactly zero
    shear, so the element energy equals the bending energy to machine
    precision.

    """
    kap = 1.e-3
    X, Y = IRREGULAR[:, 0], IRREGULAR[:, 1]
    states = {
        'kxx': (0.5*kap*X**2, 0.*X, -kap*X, np.array([kap, 0., 0.])),
        'kyy': (0.5*kap*Y**2, kap*Y, 0.*X, np.array([0., -kap, 0.])),
        'twist': (kap*X*Y, kap*X, -kap*Y, np.array([0., 0., -2.*kap])),
    }
    for label, cls, Data, Probe in [('Tria3DSG', Tria3DSG, Tria3DSGData,
                                     Tria3DSGProbe),
                                    ('Tria3R', Tria3R, Tria3RData,
                                     Tria3RProbe)]:
        K, el, prop = element_K(cls, Data, Probe, IRREGULAR, 0.01)
        D = np.array([[prop.D11, prop.D12, prop.D16],
                      [prop.D12, prop.D22, prop.D26],
                      [prop.D16, prop.D26, prop.D66]])
        for name, (wv, rxv, ryv, kvec) in states.items():
            ue = np.zeros(18)
            ue[2::DOF] = wv
            ue[3::DOF] = rxv
            ue[4::DOF] = ryv
            U = 0.5*ue.dot(K.dot(ue))
            exact = 0.5*kvec.dot(D.dot(kvec))*el.area
            print('%-9s %-6s U/exact = %.10f' % (label, name, U/exact))
            if label == 'Tria3DSG':
                assert np.isclose(U, exact, rtol=1e-11), (name, U/exact)
            else:
                # NOTE recorded so that the contrast is part of the record
                assert U/exact > 1.05, (name, U/exact)


def test_membrane_constant_strain_patch_test():
    r"""Constant in-plane strain must be exact, the triangle being a CST

    The strain energy of a constant membrane strain state against its closed
    form, with `r_z` set to `\theta_z`.

    Notes
    -----
    For the constant strains `\boldsymbol{\epsilon} = \{\epsilon_{xx},
    \epsilon_{yy}, \gamma_{xy}\}` the energy is `\boldsymbol{\epsilon}^\top
    \boldsymbol{A} \boldsymbol{\epsilon} A/2`, with `A` the element area,
    and the drilling rotation that satisfies the constraint is `r_z =
    \theta_z = (v_{,x} - u_{,y})/2`.

    The drilling constraint is part of the element, so the test field has to
    satisfy it: otherwise the Hughes and Brezzi term correctly charges
    energy for the mismatch, and the state is not a constant-strain one at
    all.

    """
    K, el, prop = element_K(Tria3DSG, Tria3DSGData, Tria3DSGProbe,
                            IRREGULAR, 0.01)
    X, Y = IRREGULAR[:, 0], IRREGULAR[:, 1]
    exx, eyy, gxy = 1.e-4, -0.5e-4, 0.3e-4
    ue = np.zeros(18)
    ue[0::DOF] = exx*X + gxy*Y
    ue[1::DOF] = eyy*Y
    # NOTE the drilling degree-of-freedom follows the in-plane rotation
    #      theta_z of the Notes
    ue[5::DOF] = -gxy/2.
    A = np.array([[prop.A11, prop.A12, prop.A16],
                  [prop.A12, prop.A22, prop.A26],
                  [prop.A16, prop.A26, prop.A66]])
    evec = np.array([exx, eyy, gxy])
    U = 0.5*ue.dot(K.dot(ue))
    exact = 0.5*evec.dot(A.dot(evec))*el.area
    print('membrane U/exact = %.12f' % (U/exact))
    assert np.isclose(U, exact, rtol=1e-11)


def test_node_numbering_invariance():
    r"""The symmetrised gap makes the element independent of node ordering

    The element matrix under the two cyclic relabellings of the nodes of an
    irregular triangle, against the one of the original numbering, for
    Tria3DSG and for Tria3R.

    Notes
    -----
    Bletzinger et al. build the shear gap by integrating the rotations away
    from one node, which makes the plain operator depend on which node that
    is. Measured on the irregular triangle below, the plain operator moves
    the element matrix by 14 and 17 per cent under the two cyclic
    relabellings, against 3e-16 for Tria3R, whose shear comes from a
    symmetric centroid evaluation. A mesh generator orders the nodes of a
    triangle as it pleases, so that is not acceptable.

    The element therefore averages the three operators, one per starting
    node. Each of them is separately exact for the rigid-body modes, for
    constant transverse shear and for the Kirchhoff curvature states, and
    all of those are linear in the operator, so the mean keeps them, which
    the other tests in this file check. What the averaging adds is the
    invariance measured here.

    """
    for label, cls, Data, Probe in [('Tria3DSG', Tria3DSG, Tria3DSGData,
                                     Tria3DSGProbe),
                                    ('Tria3R', Tria3R, Tria3RData,
                                     Tria3RProbe)]:
        ref, _, _ = element_K(cls, Data, Probe, IRREGULAR, 0.01)
        worst = 0.
        for shift in (1, 2):
            ncoords = np.roll(IRREGULAR, shift, axis=0)
            K, _, _ = element_K(cls, Data, Probe, ncoords, 0.01)
            # NOTE original node p sits at new index (p + shift) % 3
            perm = [(p + shift) % 3 for p in range(3)]
            idx = np.concatenate([np.arange(DOF) + DOF*p for p in perm])
            worst = max(worst, np.abs(K[np.ix_(idx, idx)] - ref).max()
                        / np.abs(ref).max())
        print('%-9s worst relative change over node orderings: %.3e'
              % (label, worst))
        assert worst < 1e-13, (label, worst)


def test_clockwise_node_ordering():
    r"""A clockwise triangle is the same element seen from the other side

    With two nodes swapped, the global matrices, the nonlinear internal
    forces and both mass matrices of an isotropic plate must be the ones of
    the counterclockwise ordering, after the degrees-of-freedom are
    permuted. The lumped mass matrix must also put a third of the element
    mass and of the rotary inertia on each node.

    Notes
    -----
    The cyclic relabellings of :func:`test_node_numbering_invariance` keep
    the orientation. Swapping two nodes reverses it, which flips the element
    normal, and with it the element frame, so the triangle is
    counterclockwise again in element coordinates but every in-plane and
    rotational degree-of-freedom is now mirrored. For an isotropic plate
    nothing physical depends on the side the element is seen from, so the
    matrices must be the ones of the counterclockwise ordering.

    """
    rho = 7830.
    prop = isotropic_plate(thickness=0.01, E=E_ISO, nu=NU_ISO, rho=rho)
    area = 0.5*abs(np.linalg.det(np.column_stack((IRREGULAR[:, :2],
                                                  np.ones(3)))))
    rng = np.random.default_rng(13)
    u_ref = 0.01*rng.standard_normal(DOF*NUM_NODES_TRI)
    n = DOF*NUM_NODES_TRI

    def matrices(order):
        el, _, data, _ = single_element(Tria3DSG, Tria3DSGData, Tria3DSGProbe,
                                        IRREGULAR[order], 0.01, prop=prop)
        el.init_k_M = 0
        el.update_area()
        assert np.isclose(el.area, area, rtol=1e-14), (order, el.area, area)
        idx = np.concatenate([np.arange(DOF) + DOF*p for p in order])
        u = u_ref[idx]
        out = {}
        out['KC0'] = element_matrix(el, data, prop, u, 'KC0')
        out['KG'] = element_matrix(el, data, prop, u, 'KG')
        out['KCNL'] = element_matrix(el, data, prop, u, 'KCNL')
        fint = np.zeros(n)
        el.update_fint(fint, prop, nonlinear=1)
        out['fint'] = fint
        for mtype in (0, 1):
            r = np.zeros(data.M_SPARSE_SIZE, dtype=INT)
            c = np.zeros(data.M_SPARSE_SIZE, dtype=INT)
            v = np.zeros(data.M_SPARSE_SIZE, dtype=DOUBLE)
            el.update_M(r, c, v, prop, mtype=mtype)
            assert np.isclose(el.area, area, rtol=1e-14)
            out['M%d' % mtype] = coo_matrix((v, (r, c)),
                                            shape=(n, n)).toarray()
        # NOTE back to the numbering of the counterclockwise ordering, where
        #      node order[k] of the reference sits at local index k
        inv = np.argsort(idx)
        for key, value in out.items():
            out[key] = value[inv] if value.ndim == 1 else value[np.ix_(inv,
                                                                       inv)]
        return out

    ccw = matrices([0, 1, 2])
    for order in ([0, 2, 1], [2, 1, 0]):
        cw = matrices(order)
        for key in ccw:
            err = np.abs(cw[key] - ccw[key]).max()/np.abs(ccw[key]).max()
            print('%-5s order %s relative difference %.3e' % (key, order, err))
            assert err < 1e-12, (key, order, err)

    mass = prop.intrho*area
    M1 = ccw['M1']
    # NOTE diagonal up to the round-off of the rotation to global coordinates
    assert np.abs(M1 - np.diag(np.diag(M1))).max() < 1e-14*np.abs(M1).max()
    for dof in range(3):
        assert np.allclose(np.diag(M1)[dof::DOF], mass/3, rtol=1e-14)
    for dof in range(3, 5):
        assert np.allclose(np.diag(M1)[dof::DOF], prop.intrhoz2*area/3,
                           rtol=1e-14)
    # NOTE same total mass for the consistent matrix
    for dof in range(3):
        assert np.isclose(ccw['M0'][dof::DOF, dof::DOF].sum(), mass,
                          rtol=1e-14)


def plate_point_load(cls, Data, Probe, n, h, triangles=True):
    r"""Central deflection of a simply supported square plate, point load

    Returned as the ratio to the thin-plate reference of Timoshenko and
    Woinowsky-Krieger (1959), Table 8, for `\nu = 0.3`.

    Notes
    -----
    The reference is `w = 0.01160 P a^2/D` for `\nu = 0.3`, Table 8 of
    Timoshenko and Woinowsky-Krieger [1]_.

    References
    ----------
    .. [1] Timoshenko, S. and Woinowsky-Krieger, S., Theory of Plates and
       Shells, 2nd ed., McGraw-Hill, 1959.

    """
    L = 1.0
    P = 1000.
    prop = isotropic_plate(thickness=h, E=E_ISO, nu=NU_ISO)
    X, Y, cells = mesh_patch(n, L, triangles)
    nn = len(X)
    flat = np.vstack((X, Y, np.zeros(nn))).T.flatten()
    data = Data()
    probe = Probe()
    N = DOF*nn
    ne = len(cells)
    KC0r = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=INT)
    KC0c = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=INT)
    KC0v = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=DOUBLE)
    init_k_KC0 = 0
    for e in cells:
        el = cls(probe)
        legacy_tria3r(el)
        for a in range(len(e)):
            setattr(el, 'n%d' % (a + 1), e[a] + 1)
            setattr(el, 'c%d' % (a + 1), DOF*e[a])
        el.init_k_KC0 = init_k_KC0
        el.update_rotation_matrix(flat, 0., 0., 1.)
        el.update_probe_xe(flat)
        el.update_area()
        el.update_KC0(KC0r, KC0c, KC0v, prop)
        init_k_KC0 += data.KC0_SPARSE_SIZE
    K = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).tocsc()
    edge = (np.isclose(X, 0.) | np.isclose(X, L) | np.isclose(Y, 0.)
            | np.isclose(Y, L))
    bk = np.zeros(N, dtype=bool)
    bk[0::DOF] = edge
    bk[1::DOF] = edge
    bk[2::DOF] = edge
    bu = ~bk
    f = np.zeros(N)
    mid = np.where(np.isclose(X, L/2) & np.isclose(Y, L/2))[0]
    f[DOF*mid + 2] = P/len(mid)
    u = np.zeros(N)
    u[bu] = spsolve(K[bu, :][:, bu], f[bu])
    Dpl = E_ISO*h**3/(12.*(1. - NU_ISO**2))
    return u[2::DOF].max()/(0.01160*P*L**2/Dpl)


@pytest.mark.slow
def test_converges_where_tria3r_converges_to_the_wrong_answer():
    r"""The point of the element, on a problem with an analytical value

    Simply supported square plate under a central point load, against the
    thin-plate reference of Timoshenko and Woinowsky-Krieger (1959),
    Table 8. Tria3DSG is stiff on coarse meshes, but it converges to the
    reference. Tria3R looks better on the coarsest mesh, and then settles
    about ten per cent away from the reference and stays there.

    Notes
    -----
    That Tria3DSG is stiff on coarse meshes is the expected behaviour of a
    constant-strain triangle on a problem with a singular shear field.
    Tria3R looks better on the coarsest mesh because its soft transverse
    shear happens to compensate.

    The reference is the thin-plate central deflection `w = 0.01160 P
    a^2/D` for `\nu = 0.3`, Table 8 of Timoshenko and Woinowsky-Krieger
    [1]_, computed in :func:`plate_point_load` for the side ``a = 1`` and
    the thickness ``h = 0.01``. The tolerances: within one per cent of the
    reference on the finest mesh for Tria3DSG, more than five per cent away
    for Tria3R.

    References
    ----------
    .. [1] Timoshenko, S. and Woinowsky-Krieger, S., Theory of Plates and
       Shells, 2nd ed., McGraw-Hill, 1959.

    """
    ratios = {'Tria3DSG': [], 'Tria3R': []}
    for n in (8, 16, 32, 48):
        d = plate_point_load(Tria3DSG, Tria3DSGData, Tria3DSGProbe, n, 0.01)
        t = plate_point_load(Tria3R, Tria3RData, Tria3RProbe, n, 0.01)
        ratios['Tria3DSG'].append(d)
        ratios['Tria3R'].append(t)
        print('n = %-4d Tria3DSG %.6f   Tria3R %.6f' % (n, d, t))
    dsg = ratios['Tria3DSG']
    t3r = ratios['Tria3R']
    # NOTE monotone approach to the reference from below, and within one per
    #      cent of it on the finest mesh
    for k in range(len(dsg) - 1):
        assert dsg[k + 1] > dsg[k]
    assert abs(dsg[-1] - 1.) < 0.01, dsg[-1]
    # NOTE whereas Tria3R settles away from it and the last two meshes agree
    #      with each other far better than either agrees with the reference
    assert abs(t3r[-1] - 1.) > 0.05, t3r[-1]
    assert abs(t3r[-1] - t3r[-2]) < 0.1*abs(t3r[-1] - 1.)


# NOTE node 1 at the origin and node 2 on the +x axis, with node 3 placed
#      so that the normal is +z, which makes the element coordinate system
#      of update_rotation_matrix() coincide with the global one and lets the
#      closed forms below be written directly in global coordinates. Node 3
#      is off centre so that nothing depends on symmetry
ALIGNED = np.array([[0., 0., 0.], [1.3, 0., 0.], [0.37, 0.81, 0.]])
NUM_NODES_TRI = 3


def single_element(cls, Data, Probe, ncoords, h, prop=None):
    r"""One element of ``cls``, ready to be given displacements"""
    if prop is None:
        prop = isotropic_plate(thickness=h, E=E_ISO, nu=NU_ISO)
    nn = len(ncoords)
    flat = ncoords.flatten()
    el = cls(Probe())
    legacy_tria3r(el)
    for k in range(nn):
        setattr(el, 'n%d' % (k + 1), k + 1)
        setattr(el, 'c%d' % (k + 1), DOF*k)
    el.init_k_KC0 = 0
    el.init_k_KCNL = 0
    el.init_k_KG = 0
    el.update_rotation_matrix(flat)
    el.update_probe_xe(flat)
    return el, prop, Data(), flat


def element_matrix(el, data, prop, u, which):
    r"""One element matrix, ``KC0``, ``KCNL`` or ``KG``, as a dense array"""
    size = getattr(data, '%s_SPARSE_SIZE' % which)
    n = DOF*NUM_NODES_TRI
    r = np.zeros(size, dtype=INT)
    c = np.zeros(size, dtype=INT)
    v = np.zeros(size, dtype=DOUBLE)
    el.update_probe_ue(u)
    if which == 'KC0':
        el.update_KC0(r, c, v, prop)
    elif which == 'KCNL':
        el.update_KCNL(r, c, v, prop)
    else:
        el.update_KG(r, c, v, prop)
    return coo_matrix((v, (r, c)), shape=(n, n)).toarray()


def shape_function_gradients(ncoords):
    r"""``area``, `\partial S_i/\partial x` and `\partial S_i/\partial y`"""
    x = ncoords[:, 0]
    y = ncoords[:, 1]
    detJ = (x[0]*(y[1] - y[2]) + x[1]*(y[2] - y[0])
            + x[2]*(y[0] - y[1]))
    S_x = np.array([y[1] - y[2], y[2] - y[0], y[0] - y[1]])/detJ
    S_y = np.array([x[2] - x[1], x[0] - x[2], x[1] - x[0]])/detJ
    return abs(detJ)/2., S_x, S_y


def test_nonlinear_internal_forces_of_an_imposed_slope():
    r"""The von Kármán terms, against virtual work on a state with a closed form

    The internal forces of ``update_fint`` for the linearised rigid rotation
    about the `y` axis, against the virtual work of the uniform membrane
    stress of its nonlinear strain on three elementary virtual fields, and
    against the exact nodal forces entry by entry.

    Notes
    -----
    That a rotation is charged any energy at all is the known price of the
    von Kármán kinematics, not a defect of the element.

    The field `w = c x`, `r_y = -c`, with everything else zero, is the
    linearised rigid rotation about the `y` axis. Every linear strain of the
    element vanishes for it: the curvatures because `r_y` is constant, and
    the discrete shear gap exactly, since
    `\Delta w_q = c(x_q - x_p) - c(x_q - x_p) = 0` edge by edge. So
    ``update_fint`` with ``nonlinear=0`` returns zero and everything left is
    the von Kármán contribution, which is what this test is after.

    The only nonlinear strain is `\epsilon_{NL} = \{c^2/2, 0, 0\}`, giving
    the uniform membrane stress `\boldsymbol{N} = \boldsymbol{A} \boldsymbol{\epsilon}_{NL}`, and the
    internal forces are checked by virtual work against three fields whose
    virtual strains are elementary:

    - `\delta u = a x` gives `\delta \epsilon_{xx} = a`, work `N_{xx} a A`
    - `\delta v = a y` gives `\delta \epsilon_{yy} = a`, work `N_{yy} a A`
    - `\delta w = b x` gives `\delta \epsilon_{xx} = w_{,x} \delta w_{,x} =
      c b`, work `N_{xx} c b A`

    The third one is the term that carries the factor `w_{,x}` and not
    `w_{,x}/2`, the classic place to get the von Kármán variation wrong.

    The exact nodal forces of the same uniform stress are
    `\boldsymbol{B}_m^\top \boldsymbol{N} A` for the in-plane rows and
    `w_{,x} \boldsymbol{G}^\top \boldsymbol{N} A` for the transverse one,
    with `\boldsymbol{B}_m` and `\boldsymbol{G}` built from the shape
    function gradients of :func:`shape_function_gradients`.

    """
    h = 0.02
    c = 0.03
    el, prop, data, flat = single_element(Tria3DSG, Tria3DSGData,
                                         Tria3DSGProbe, ALIGNED, h)
    area, S_x, S_y = shape_function_gradients(ALIGNED)
    n = DOF*NUM_NODES_TRI

    u = np.zeros(n)
    u[2::DOF] = c*ALIGNED[:, 0]
    u[4::DOF] = -c

    # NOTE isotropic, so the laminate matrix is the same in the element and
    #      in the material coordinate systems whatever the orientation
    Nxx = prop.A11*c**2/2.
    Nyy = prop.A12*c**2/2.

    linear = np.zeros(n)
    el.update_probe_ue(u)
    el.update_fint(linear, prop, nonlinear=0)
    scale = abs(prop.A11*c*area)
    print('linear fint of the rotation: %.3e, relative to %.3e'
          % (abs(linear).max(), scale))
    # NOTE a linearised rigid rotation is a zero energy state of KC0
    assert abs(linear).max()/scale < 1e-14

    fint = np.zeros(n)
    el.update_probe_ue(u)
    el.update_fint(fint, prop, nonlinear=1)

    a = 0.7
    b = 0.5
    cases = []
    du = np.zeros(n)
    du[0::DOF] = a*ALIGNED[:, 0]
    cases.append(('du = a x', du.copy(), Nxx*a*area))
    du[:] = 0.
    du[1::DOF] = a*ALIGNED[:, 1]
    cases.append(('dv = a y', du.copy(), Nyy*a*area))
    du[:] = 0.
    du[2::DOF] = b*ALIGNED[:, 0]
    cases.append(('dw = b x', du.copy(), Nxx*c*b*area))
    for label, du, expected in cases:
        got = fint @ du
        print('%-10s virtual work %.12e  exact %.12e  ratio %.14f'
              % (label, got, expected, got/expected))
        assert np.isclose(got, expected, rtol=1e-13), (label, got, expected)

    # NOTE the nonlinear membrane strain involves no rotation, so the
    #      rotations and the drilling take none of the internal force
    for d, name in ((3, 'rx'), (4, 'ry'), (5, 'rz')):
        assert abs(fint[d::DOF]).max()/scale < 1e-14, name
    # NOTE and a uniform stress state is self equilibrated
    for d in range(3):
        assert abs(fint[d::DOF].sum())/scale < 1e-14, d

    # NOTE the exact nodal forces, entry by entry, from the same uniform
    #      stress, given in the Notes
    expected = np.zeros(n)
    expected[0::DOF] = area*S_x*Nxx
    expected[1::DOF] = area*S_y*Nyy
    expected[2::DOF] = area*c*S_x*Nxx
    assert np.allclose(fint, expected, rtol=1e-13, atol=1e-13*scale)


def test_transverse_shear_stays_out_of_the_nonlinear_terms():
    r"""The discrete shear gap enters KC0 alone

    Scaling `A_{44}, A_{45}, A_{55}` must leave ``KCNL`` and ``KG``
    untouched while it changes ``KC0``.

    Notes
    -----
    First-order shear deformation theory gives the transverse shear strains
    no von Kármán terms. If the shear
    operator ever leaked into the nonlinear tangent, the element would stop
    being the exact Jacobian of its own internal forces, which
    ``tests/test_tangent_consistency.py`` would then catch only indirectly.

    """
    h = 0.02
    el, prop, data, flat = single_element(Tria3DSG, Tria3DSGData,
                                         Tria3DSGProbe, ALIGNED, h)
    rng = np.random.default_rng(19)
    u = 0.01*rng.standard_normal(DOF*NUM_NODES_TRI)

    before = {w: element_matrix(el, data, prop, u, w)
              for w in ('KC0', 'KCNL', 'KG')}
    prop.A44 *= 1000.
    prop.A45 *= 1000.
    prop.A55 *= 1000.
    after = {w: element_matrix(el, data, prop, u, w)
             for w in ('KC0', 'KCNL', 'KG')}

    for w in ('KCNL', 'KG'):
        change = abs(after[w] - before[w]).max()
        print('%-5s max change under Ats x 1000: %.3e  (norm %.3e)'
              % (w, change, abs(before[w]).max()))
        assert abs(before[w]).max() > 0.
        assert change == 0., w
    grew = abs(after['KC0'] - before['KC0']).max()/abs(before['KC0']).max()
    print('KC0   relative change under Ats x 1000: %.3f' % grew)
    assert grew > 1.


# NOTE an unsymmetric laminate, so that the B block carries weight. Every
#      other test in this file uses isotropic_plate, which makes B = 0 and
#      makes A and D invariant under a rotation of the material direction:
#      the two tests below cover the only part of this element that an
#      isotropic plate cannot exercise.
#      See test_material_direction_matches_tria3r.
#      Stacking and material of a laminated cylinder, sourced in the Notes
#      of the module docstring, with G23 set equal to G12 = G13
UNSYM_STACK = [+49, -49, +36, -36, 0, 0]
UNSYM_PLYT = 0.125e-3
UNSYM_LAMINAPROP = (123.55e9, 8.708e9, 0.319, 5.695e9, 5.695e9, 5.695e9)


def unsymmetric_prop():
    return laminated_plate(stack=UNSYM_STACK, plyt=UNSYM_PLYT,
                           laminaprop=UNSYM_LAMINAPROP,
                           shear_correction='constant')


def rotation_matrix(seed):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q) < 0.:
        q[:, 0] *= -1.
    return q


def material_rotation(cls, Probe, ncoords, xmat):
    r"""``m11, m12, m21, m22`` of one element for a material direction"""
    nn = len(ncoords)
    flat = np.asarray(ncoords, dtype=float).flatten()
    el = cls(Probe())
    legacy_tria3r(el)
    for k in range(nn):
        setattr(el, 'n%d' % (k + 1), k + 1)
        setattr(el, 'c%d' % (k + 1), DOF*k)
    el.update_rotation_matrix(flat, xmat[0], xmat[1], xmat[2])
    return np.array([el.m11, el.m12, el.m21, el.m22])


def test_material_direction_matches_tria3r():
    r"""The in-plane material rotation, against the reference elements

    :class:`structfea.quad4.Quad4` and :class:`structfea.tria3r.Tria3R` build
    ``m11, m12, m21, m22`` identically, line for line, and this element must
    agree with them: the same laminate and the same material direction have
    to give the same element-frame stiffness whichever element is used.

    Checked against Tria3R on an arbitrarily oriented element, on a triangle
    with the element `x` axis along an edge and on one with it along the
    diagonal of a cell, for material directions in the element plane, tilted
    out of it, parallel to the element normal and zero; ``m`` must also be a
    rotation matrix.

    Notes
    -----
    Three parts of the construction of
    :meth:`structfea.tria3dsg.Tria3DSG.update_rotation_matrix` are easy to get
    wrong:

    * the material direction must be projected onto the element plane and
      renormalised before the angle is taken, otherwise any component along
      the element normal shrinks the cosine and ``m`` stops being a rotation;
    * the sine is negative when the material direction has a positive
      component along the element `y` axis. The opposite convention mirrors
      every angle ply, which is invisible for an isotropic plate;
    * a material direction parallel to the element normal leaves no
      projection, and ``m`` must then stay at the identity. A caller that
      passes the normal of a flat mesh hits this, and for triangles it
      matters more than for quadrilaterals, because the two triangles of a
      diagonally split cell have element frames 45 degrees apart, so any
      fallback that depends on the element frame would orient the laminate
      differently in each of them.

    The element is arbitrarily oriented so that the element normal
    is along no global axis and the projection is not trivially satisfied.

    """
    Q = rotation_matrix(4)
    tri = IRREGULAR @ Q.T
    # NOTE the second triangle of a diagonally split cell, whose node 1 to
    #      node 2 edge, and therefore element x axis, runs along the diagonal
    diag = np.array([[0., 0., 0.], [1., 1., 0.], [0., 1., 0.]]) @ Q.T
    directions = {
        'in-plane, along the element x axis': Q @ np.array([1., 0., 0.]),
        'in-plane, +30 deg': Q @ np.array([np.cos(np.pi/6), np.sin(np.pi/6),
                                           0.]),
        'in-plane, -30 deg': Q @ np.array([np.cos(-np.pi/6),
                                           np.sin(-np.pi/6), 0.]),
        'tilted out of the element plane': Q @ np.array([0.8, 0.4, 0.6]),
        'parallel to the element normal': Q @ np.array([0., 0., 1.]),
        'the zero vector': np.zeros(3),
    }
    for label, xmat in directions.items():
        for nodes, which in ((tri, 'x along an edge'),
                             (diag, 'x along a diagonal')):
            ref = material_rotation(Tria3R, Tria3RProbe, nodes, xmat)
            got = material_rotation(Tria3DSG, Tria3DSGProbe, nodes, xmat)
            print('%-36s %-20s Tria3R %s  Tria3DSG %s'
                  % (label, which,
                     np.array2string(ref, precision=6, suppress_small=True),
                     np.array2string(got, precision=6, suppress_small=True)))
            assert np.allclose(got, ref, atol=1e-13), (label, which, ref, got)
            # NOTE and it must be a rotation matrix, which a missing
            #      projection breaks
            assert np.isclose(got[0]**2 + got[1]**2, 1., atol=1e-13), label
            assert np.isclose(got[0], got[3], atol=1e-13), label
            assert np.isclose(got[1], -got[2], atol=1e-13), label


def combined_state_energy(cls, Data, Probe, n, prop, matangle,
                          Lx=0.37, Ly=0.29):
    r"""Strain energy of a constant membrane *and* curvature state

    Returns the energy of the assembled patch for that state, the constant
    strains `\boldsymbol{\epsilon}`, the constant curvatures
    `\boldsymbol{\kappa}` and the patch area.

    Notes
    -----
    The field is

    .. math::
        u = \epsilon_{xx} x + \gamma_{xy} y/2, \quad
        v = \gamma_{xy} x/2 + \epsilon_{yy} y, \quad
        w = (c_1 x^2 + c_2 y^2)/2 + c_3 x y

    with `r_x = w_{,y}`, `r_y = -w_{,x}` and `r_z = 0`, which gives the
    constant strains `\boldsymbol{\epsilon}` and the constant curvatures
    `\boldsymbol{\kappa} = \{-c_1, -c_2, -2 c_3\}` and zero transverse shear.

    The zero shear is exact for the discrete shear gap even though `w` is
    quadratic and the element interpolates it linearly: the gap integrates a
    linear rotation field along a straight edge with the trapezoidal rule,
    which is exact for a linear integrand, and the result equals the exact
    difference of `w` between the two ends. That is the same property as
    :func:`test_kirchhoff_states_produce_no_parasitic_shear`.

    """
    exx, eyy, gxy = 3.1e-4, -1.7e-4, 2.3e-4
    c1, c2, c3 = 0.11, -0.07, 0.05
    num_nodes = 4 if 'Quad' in cls.__name__ else 3
    xs = np.linspace(0., Lx, n + 1)
    ys = np.linspace(0., Ly, n + 1)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    nid = np.arange((n + 1)**2).reshape(n + 1, n + 1)
    X = X.ravel()
    Y = Y.ravel()
    cells = []
    for i in range(n):
        for j in range(n):
            q = (nid[i, j], nid[i+1, j], nid[i+1, j+1], nid[i, j+1])
            if num_nodes == 4:
                cells.append(q)
            else:
                cells += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    nn = len(X)
    flat = np.vstack((X, Y, np.zeros(nn))).T.flatten()
    data = Data()
    probe = Probe()
    N = DOF*nn
    ne = len(cells)
    KC0r = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=INT)
    KC0c = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=INT)
    KC0v = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=DOUBLE)
    init_k_KC0 = 0
    for e in cells:
        el = cls(probe)
        legacy_tria3r(el)
        for a in range(len(e)):
            setattr(el, 'n%d' % (a + 1), e[a] + 1)
            setattr(el, 'c%d' % (a + 1), DOF*e[a])
        el.init_k_KC0 = init_k_KC0
        el.update_rotation_matrix(flat, np.cos(matangle), np.sin(matangle),
                                  0.)
        el.update_probe_xe(flat)
        el.update_area()
        el.update_KC0(KC0r, KC0c, KC0v, prop)
        init_k_KC0 += data.KC0_SPARSE_SIZE
    K = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).toarray()
    u = np.zeros(N)
    u[0::DOF] = exx*X + gxy*Y/2.
    u[1::DOF] = gxy*X/2. + eyy*Y
    u[2::DOF] = (c1*X**2 + c2*Y**2)/2. + c3*X*Y
    u[3::DOF] = c2*Y + c3*X
    u[4::DOF] = -(c1*X + c3*Y)
    e = np.array([exx, eyy, gxy])
    k = np.array([-c1, -c2, -2.*c3])
    return 0.5*u @ (K @ u), e, k, Lx*Ly


def test_unsymmetric_laminate_couples_membrane_and_bending_exactly():
    r"""The B block, against a closed form and against Quad4

    The strain energy of a state of constant membrane strain and constant
    curvature on an unsymmetric laminate, the one state whose energy has a
    membrane-bending coupling term. With the material direction along the
    element `x` axis it is checked against the closed form written straight
    from the laminate. At other material directions the element is
    checked against :class:`structfea.quad4.Quad4`, which reproduces the same
    state exactly.

    Notes
    -----
    At other material directions than the element `x` axis the laminate has
    to be rotated, and rather than repeat that rotation in the test the
    element is checked against Quad4.

    Both parts are sensitive to the material rotation checked in
    :func:`test_material_direction_matches_tria3r`: a defect there makes the
    energy wrong by a mesh-independent factor, while every isotropic test in
    this file stays exact.

    For a state of constant membrane strain and constant curvature, see
    :func:`combined_state_energy`, the strain energy is

    .. math::
        U = \frac{A}{2} \left( \boldsymbol{\epsilon}^\top \boldsymbol{A} \boldsymbol{\epsilon}
            + 2 \boldsymbol{\epsilon}^\top \boldsymbol{B} \boldsymbol{\kappa}
            + \boldsymbol{\kappa}^\top \boldsymbol{D} \boldsymbol{\kappa} \right)

    and the cross term is the only place `\boldsymbol{B}` appears, so this is the one
    state that tests it.

    """
    prop = unsymmetric_prop()
    A = np.array([[prop.A11, prop.A12, prop.A16],
                  [prop.A12, prop.A22, prop.A26],
                  [prop.A16, prop.A26, prop.A66]])
    B = np.array([[prop.B11, prop.B12, prop.B16],
                  [prop.B12, prop.B22, prop.B26],
                  [prop.B16, prop.B26, prop.B66]])
    D = np.array([[prop.D11, prop.D12, prop.D16],
                  [prop.D12, prop.D22, prop.D26],
                  [prop.D16, prop.D26, prop.D66]])
    assert abs(B).max() > 0., 'the laminate must be unsymmetric'

    for n in (1, 3):
        U, e, k, area = combined_state_energy(Tria3DSG, Tria3DSGData,
                                              Tria3DSGProbe, n, prop, 0.)
        memb = 0.5*area*(e @ A @ e)
        coup = area*(e @ B @ k)
        bend = 0.5*area*(k @ D @ k)
        exact = memb + coup + bend
        print('n = %d  energy %.12e  exact %.12e  ratio %.12f   '
              '(coupling is %.2f%% of the exact total)'
              % (n, U, exact, U/exact, 100*coup/exact))
        # NOTE the coupling has to be a real part of the total, or the test
        #      would pass with B ignored altogether
        assert abs(coup/exact) > 0.05
        assert np.isclose(U, exact, rtol=1e-12), (n, U, exact)

    for matangle in (np.radians(20.), np.radians(-35.)):
        for n in (1, 3):
            got, _, _, _ = combined_state_energy(
                Tria3DSG, Tria3DSGData, Tria3DSGProbe, n, prop, matangle)
            ref, _, _, _ = combined_state_energy(
                Quad4, Quad4Data, Quad4Probe, n, prop, matangle)
            print('material at %+6.1f deg, n = %d  Tria3DSG %.12e  '
                  'Quad4 %.12e  ratio %.12f'
                  % (np.degrees(matangle), n, got, ref, got/ref))
            assert np.isclose(got, ref, rtol=1e-12), (matangle, n, got, ref)


def triangulated_plate_buckling(cls, Data, Probe, n, h, second='diagonal',
                                rotate_prestress=True):
    r"""Uniaxial buckling load of a triangulated simply supported plate

    Each cell is split into ``(n1, n2, n3)`` and a second triangle whose node
    numbering is chosen by ``second``:

    * ``'diagonal'`` gives ``(n1, n3, n4)``, whose node 1 to node 2 edge, and
      therefore element `x` axis, runs along the cell diagonal;
    * ``'edge'`` gives ``(n3, n4, n1)``, a cyclic relabelling of the same
      triangle whose element `x` axis runs along a mesh edge instead.

    ``rotate_prestress`` selects how the uniaxial state `N_{xx}` along the
    global `x` axis is handed over: rotated into the element coordinate
    system, the correct way, or as `(N_{xx}, 0, 0)` unrotated.

    Notes
    -----
    The two numberings describe the same triangle, and for an element whose
    matrices do not depend on the node numbering they give the identical
    `\boldsymbol{K}_{C0}`. What differs is the element coordinate system,
    and therefore what ``update_KG_given_stress`` has to be given.

    The correct way is a tensor rotation: with `\boldsymbol{T}_{3\times 3}` the transformation matrix of the element, whose
    columns are the element axes, and `\boldsymbol{a} = \boldsymbol{T}_{3\times 3}^\top \{1, 0, 0\}`
    the loading direction in element coordinates, the state `N_{xx} \boldsymbol{a}
    \boldsymbol{a}^\top` has components

    .. math::
        N^e_{xx} = N_{xx} a_x^2, \quad
        N^e_{yy} = N_{xx} a_y^2, \quad
        N^e_{xy} = N_{xx} a_x a_y

    which reduces to `(N_{xx}, 0, 0)` when the element `x` axis is along the
    load.

    """
    L = 1.0
    prop = isotropic_plate(thickness=h, E=E_ISO, nu=NU_ISO)
    xs = np.linspace(0., L, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    nid = np.arange((n + 1)**2).reshape(n + 1, n + 1)
    X = X.ravel()
    Y = Y.ravel()
    cells = []
    for i in range(n):
        for j in range(n):
            q = (nid[i, j], nid[i+1, j], nid[i+1, j+1], nid[i, j+1])
            cells.append((q[0], q[1], q[2]))
            if second == 'diagonal':
                cells.append((q[0], q[2], q[3]))
            else:
                cells.append((q[2], q[3], q[0]))
    nn = len(X)
    flat = np.vstack((X, Y, np.zeros(nn))).T.flatten()
    data = Data()
    probe = Probe()
    N = DOF*nn
    ne = len(cells)
    KC0r = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=INT)
    KC0c = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=INT)
    KC0v = np.zeros(data.KC0_SPARSE_SIZE*ne, dtype=DOUBLE)
    KGr = np.zeros(data.KG_SPARSE_SIZE*ne, dtype=INT)
    KGc = np.zeros(data.KG_SPARSE_SIZE*ne, dtype=INT)
    KGv = np.zeros(data.KG_SPARSE_SIZE*ne, dtype=DOUBLE)
    Nxx = -1.
    init_k_KC0 = 0
    init_k_KG = 0
    for e in cells:
        el = cls(probe)
        legacy_tria3r(el)
        for a in range(3):
            setattr(el, 'n%d' % (a + 1), e[a] + 1)
            setattr(el, 'c%d' % (a + 1), DOF*e[a])
        el.init_k_KC0 = init_k_KC0
        el.init_k_KG = init_k_KG
        el.update_rotation_matrix(flat, 1., 0., 0.)
        el.update_probe_xe(flat)
        el.update_area()
        el.update_KC0(KC0r, KC0c, KC0v, prop)
        if rotate_prestress:
            Rt = np.array([[el.r11, el.r21, el.r31],
                           [el.r12, el.r22, el.r32],
                           [el.r13, el.r23, el.r33]])
            ax, ay, _ = Rt @ np.array([1., 0., 0.])
            el.update_KG_given_stress(Nxx*ax*ax, Nxx*ay*ay, Nxx*ax*ay,
                                      KGr, KGc, KGv)
        else:
            el.update_KG_given_stress(Nxx, 0., 0., KGr, KGc, KGv)
        init_k_KC0 += data.KC0_SPARSE_SIZE
        init_k_KG += data.KG_SPARSE_SIZE
    KC0 = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).tocsc()
    KG = coo_matrix((KGv, (KGr, KGc)), shape=(N, N)).tocsc()
    bk = np.zeros(N, dtype=bool)
    bk[2::DOF] = (np.isclose(X, 0.) | np.isclose(X, L) | np.isclose(Y, 0.)
                  | np.isclose(Y, L))
    bk[0::DOF] = np.isclose(X, L/2.) & (np.isclose(Y, 0.)
                                        | np.isclose(Y, L))
    bk[1::DOF] = np.isclose(Y, L/2.) & (np.isclose(X, 0.)
                                        | np.isclose(X, L))
    bk[5::DOF] = True
    bu = ~bk
    eigvals, _ = linear_buckling(KC0[bu, :][:, bu], KG[bu, :][:, bu],
                                num_eigvalues=1, tol=1e-9)
    Dpl = E_ISO*h**3/(12.*(1. - NU_ISO**2))
    exact = 4.*np.pi**2*Dpl/L**2
    return eigvals[0]*abs(Nxx)*L, exact, KC0[bu, :][:, bu]


@pytest.mark.slow
def test_buckling_load_does_not_depend_on_triangle_node_numbering():
    r"""A given stress state has to be rotated into the element frame

    The uniaxial buckling load of a triangulated simply supported plate,
    with the two node numberings of the second triangle of each cell of
    :func:`triangulated_plate_buckling` and with the prestress rotated into
    the element frame or not, for Tria3DSG and Tria3R. The two numberings
    must give the identical `\boldsymbol{K}_{C0}`; with the prestress
    rotated into each element frame the buckling load must be the same
    whichever way the triangles are numbered; the edge numbering needs no
    rotation; and passing the components unrotated to the diagonally
    numbered triangles must give a different answer.

    Notes
    -----
    :meth:`structfea.tria3dsg.Tria3DSG.update_KG_given_stress` takes the
    membrane stress resultants **in the element coordinate system**, as its
    docstring says. That is easy to overlook with triangles, because the
    element `x` axis runs from node 1 to node 2, so the second triangle of a
    diagonally split cell has its frame about 45 degrees away from the mesh
    direction while the first has it along the mesh. Handing the same
    ``(Nxx, 0, 0)`` to both then loads half the elements along the cell
    diagonal instead of along the intended axis.

    The consequence is a result that depends on how the mesh generator
    happened to number the nodes of each triangle, which is not acceptable:
    a cyclic relabelling of the second triangle leaves `\boldsymbol{K}_{C0}` untouched,
    as :func:`test_node_numbering_invariance` shows, and must therefore
    leave the buckling load untouched too.

    Measured on the cylinder Z22 of
    ``tests/test_quad4_linear_buckling_cylinder_displ.py``, where the cells
    are nearly square so the diagonal is at 44.3 degrees, the same mistake
    moves the buckling load of Tria3R by a factor of seven.

    """
    n = 12
    h = 0.01
    for cls, Data, Probe, name in ((Tria3DSG, Tria3DSGData, Tria3DSGProbe,
                                    'Tria3DSG'),
                                   (Tria3R, Tria3RData, Tria3RProbe,
                                    'Tria3R')):
        got = {}
        mats = {}
        for second in ('diagonal', 'edge'):
            for rotate in (True, False):
                Pcr, exact, K = triangulated_plate_buckling(
                    cls, Data, Probe, n, h, second=second,
                    rotate_prestress=rotate)
                got[(second, rotate)] = Pcr/exact
                mats[second] = K
        # NOTE the two numberings describe the same triangles, so the
        #      stiffness matrix must be identical
        dK = abs(mats['diagonal'] - mats['edge']).max()/abs(
            mats['diagonal']).max()
        print('%-9s KC0 under the relabelling: %.3e relative' % (name, dK))
        assert dK < 1e-12, (name, dK)

        print('%-9s rotated  : diagonal %.6f  edge %.6f' %
              (name, got[('diagonal', True)], got[('edge', True)]))
        print('%-9s as-is    : diagonal %.6f  edge %.6f' %
              (name, got[('diagonal', False)], got[('edge', False)]))
        # NOTE with the prestress rotated into each element frame the answer
        #      is the same whichever way the triangles are numbered
        assert np.isclose(got[('diagonal', True)], got[('edge', True)],
                          rtol=1e-10), (name, got)
        # NOTE and the edge numbering needs no rotation, its element x axis
        #      already being along the load, so the two agree there as well
        assert np.isclose(got[('edge', False)], got[('edge', True)],
                          rtol=1e-10), (name, got)
        # NOTE whereas passing the components unrotated to the diagonally
        #      numbered triangles gives a different answer, which is the
        #      mistake this test exists to catch
        assert not np.isclose(got[('diagonal', False)],
                              got[('diagonal', True)], rtol=1e-3), (name, got)



def test_optional_stabilisation_is_off_by_default_and_mild_when_on():
    r"""``alpha_shear_locking`` on top of the discrete shear gap

    The stabilisation is Eq. (26) of Castro, Donadon and Guimaraes (2019),
    following Bischoff and Bletzinger (2004). The test is run on the
    plate of tests/test_tria3r_natural_freq.py so that the geometry,
    material, mesh and analytical reference are the recorded ones.

    Two things are checked. First that the default is a strict no-op, to the
    bit. Second that on top of the DSG the parameter is mild, while on the
    centroid-sampled element it is load bearing. The fundamental frequency
    is compared with that of the simply supported Kirchhoff plate, Leissa
    (1969), Eq. (4.20), graded with the rules of MacNeal and Harder (1985),
    and the error of Tria3DSG without stabilisation with a value
    pre-determined by this test.

    The mesh restrains only the translations of the edges, a soft simple
    support. Without stabilisation the error of Tria3DSG is +2.75, +0.20,
    -0.61 and -0.96 % with 9x11, 17x21, 33x41 and 65x81 nodes, toward a
    limit near -1.2 % (the hard simple support of the Mindlin plate, with
    rotary inertia, gives -0.28 %), and that of Tria3R +96.1, +34.7, +10.0
    and +1.9 % on the same meshes. With 9x11, 17x21, 33x41, 65x81 and
    129x161 nodes, the errors are, in %,

    ==============  ======  ======  ======  ======  =======
    nodes           9x11    17x21   33x41   65x81   129x161
    ==============  ======  ======  ======  ======  =======
    Tria3DSG, soft  +2.747  +0.197  -0.612  -0.958  -1.092
    Quad4, soft     +0.291  -0.757  -1.049  -1.035  -1.115
    Quad4R, soft    +2.785  -0.144  -0.894  -1.082  -1.130
    Tria3DSG, hard  +3.215  +0.528  -0.083  -0.233  -0.271
    Quad4, hard     +1.333  +0.117  -0.183  -0.258  -0.277
    Quad4R, hard    +3.946  +0.763  -0.022  -0.218  -0.267
    ==============  ======  ======  ======  ======  =======

    the hard support also restraining the rotation about the edge.

    On the 9x11 mesh, measured, in %:

    ======  ========  =======
    alpha   Tria3DSG  Tria3R
    ======  ========  =======
    0       +2.75     +96.09
    0.07    +1.69     +38.08
    0.1     +1.27     +30.64
    0.7     -5.41     +0.60
    ======  ========  =======

    The value 0.07 checked below is the lower bound of the range of `\alpha`
    recommended by Castro et al. (2019), the value the attribute documentation
    recommends for a coarse mesh of a thin plate.

    Notes
    -----
    In both papers [1]_ [2]_ the factor `1/(1 + \alpha \ell^2/h^2)` is
    applied on top of a field whose operator already contains the cure of
    the locking, a discrete shear gap field in Castro et al. [1]_ and an
    assumed-strain or discrete shear gap field in Bischoff and Bletzinger
    [2]_, and the recommended `\alpha` is near 0.1. Tria3R applies the same
    factor to a centroid-sampled shear field, where it has to do the
    unlocking itself, which is why its default is 0.7.

    The reference is the fundamental frequency of the simply supported
    Kirchhoff plate, Leissa [3]_, Sec. 4.1, Eq. (4.20), p. 44, ``omega_11 =
    pi**2*(1/a**2 + 1/b**2)*sqrt(D/(rho*h))``, with ``m = n = 1``. The mesh
    restrains only the translations of
    the edges, a soft simple support of the Mindlin plate, which is more
    flexible than the Kirchhoff plate.

    The error of Tria3DSG on the 9x11 mesh is one of the mesh, and its limit
    one of the model, not of the formulation: the
    three elements converge to the same limits, about -1.1 % (soft) and
    -0.27 % (hard, close to the -0.28 % of the hard simple support of the
    Mindlin plate), and Leissa's Kirchhoff value is not
    the limit of either. Following the policy of the tests whose reference
    is reached only on fine meshes, the error of Tria3DSG without
    stabilisation on the 9x11 mesh is compared with the value pre-determined
    by this same test, +2.7470556272093605 %, i.e. the frequency with
    ``rtol = 1e-4`` for the round-off of the eigenvalue solver, and with
    grade B against Leissa as a bound.

    The accuracy on the 9x11 mesh is graded with the rules of MacNeal and
    Harder [4]_, p. 14: A for an error of at most 2 %, B 10 %, C 20 %, D
    50 %, F above 50 %.

    References
    ----------
    .. [1] Castro, S. G. P., Donadon, M. V. and Guimaraes, T. A. M., ES-PIM
       applied to buckling of variable angle tow laminates, Composite
       Structures, 209, 67-78, 2019.
       https://doi.org/10.1016/j.compstruct.2018.10.058
    .. [2] Bischoff, M. and Bletzinger, K.-U., Improving stability and
       accuracy of Reissner-Mindlin plate finite elements via algebraic
       subgrid scale stabilization, Computer Methods in Applied Mechanics
       and Engineering, 193(15-16), 1517-1528, 2004.
       https://doi.org/10.1016/j.cma.2003.12.036
    .. [3] Leissa, A. W., Vibration of Plates, NASA SP-160, 1969.
    .. [4] MacNeal, R. H. and Harder, R. L., A proposed standard set of
       problems to test finite element accuracy, Finite Elements in Analysis
       and Design, 1(1), 3-20, 1985.
       https://doi.org/10.1016/0168-874X(85)90003-4

    """
    nx, ny = 9, 11
    a, b = 0.3, 0.5
    E, nu, rho, h = 203.e9, 0.33, 7.83e3, 0.01

    # NOTE reference frequency of the simply supported plate, m = n = 1
    D = E*h**3/(12*(1 - nu**2))
    wmn = np.pi**2*(1/a**2 + 1/b**2)*np.sqrt(D/(rho*h))

    def assemble(cls, datacls, probecls, alpha):
        data = datacls()
        probe = probecls()
        xtmp = np.linspace(0, a, nx)
        ytmp = np.linspace(0, b, ny)
        xmesh, ymesh = np.meshgrid(xtmp, ytmp)
        ncoords = np.vstack((xmesh.T.flatten(), ymesh.T.flatten(),
                             np.zeros_like(ymesh.T.flatten()))).T
        x, y = ncoords[:, 0], ncoords[:, 1]
        ncoords_flatten = ncoords.flatten()

        nids = 1 + np.arange(ncoords.shape[0])
        nid_pos = dict(zip(nids, np.arange(len(nids))))
        nids_mesh = nids.reshape(nx, ny)
        n1s = nids_mesh[:-1, :-1].flatten()
        n2s = nids_mesh[1:, :-1].flatten()
        n3s = nids_mesh[1:, 1:].flatten()
        n4s = nids_mesh[:-1, 1:].flatten()

        num_elements = 2*len(n1s)
        KC0r = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=INT)
        KC0c = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=INT)
        KC0v = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=DOUBLE)
        Mr = np.zeros(data.M_SPARSE_SIZE*num_elements, dtype=INT)
        Mc = np.zeros(data.M_SPARSE_SIZE*num_elements, dtype=INT)
        Mv = np.zeros(data.M_SPARSE_SIZE*num_elements, dtype=DOUBLE)
        N = DOF*nx*ny

        prop = isotropic_plate(thickness=h, E=E, nu=nu, rho=rho)

        init_k_KC0 = 0
        init_k_M = 0
        for n1, n2, n3, n4 in zip(n1s, n2s, n3s, n4s):
            for (a1, a2, a3) in ((n1, n2, n3), (n1, n3, n4)):
                el = cls(probe)
                legacy_tria3r(el)
                el.n1, el.n2, el.n3 = a1, a2, a3
                el.c1 = DOF*nid_pos[a1]
                el.c2 = DOF*nid_pos[a2]
                el.c3 = DOF*nid_pos[a3]
                el.init_k_KC0 = init_k_KC0
                el.init_k_M = init_k_M
                if alpha is not None:
                    el.alpha_shear_locking = alpha
                el.update_rotation_matrix(ncoords_flatten)
                el.update_probe_xe(ncoords_flatten)
                el.update_KC0(KC0r, KC0c, KC0v, prop)
                el.update_M(Mr, Mc, Mv, prop, mtype=0)
                init_k_KC0 += data.KC0_SPARSE_SIZE
                init_k_M += data.M_SPARSE_SIZE

        KC0 = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).tocsc()
        M = coo_matrix((Mv, (Mr, Mc)), shape=(N, N)).tocsc()

        bk = np.zeros(N, dtype=bool)
        check = (np.isclose(x, 0.) | np.isclose(x, a)
                 | np.isclose(y, 0.) | np.isclose(y, b))
        bk[0::DOF] = check
        bk[1::DOF] = check
        bk[2::DOF] = check
        bu = ~bk
        return KC0, M, bu, KC0v

    def error(cls, datacls, probecls, alpha):
        KC0, M, bu, _ = assemble(cls, datacls, probecls, alpha)
        omegan, _ = natural_frequency(KC0[bu, :][:, bu], M[bu, :][:, bu],
                                      num_eigvalues=3, tol=1e-9)
        return 100*(omegan[0] - wmn)/wmn

    # NOTE the default has to be invisible: assembling with the attribute
    #      untouched and with it explicitly zero must give the same bits
    _, _, _, v_untouched = assemble(Tria3DSG, Tria3DSGData, Tria3DSGProbe, None)
    _, _, _, v_zero = assemble(Tria3DSG, Tria3DSGData, Tria3DSGProbe, 0.)
    assert np.array_equal(v_untouched, v_zero)

    sweep = (0., 0.07, 0.1, 0.7)
    e_dsg = {al: error(Tria3DSG, Tria3DSGData, Tria3DSGProbe, al)
             for al in sweep}
    e_r = {al: error(Tria3R, Tria3RData, Tria3RProbe, al)
           for al in sweep}
    print('alpha      Tria3DSG   Tria3R')
    for al in sweep:
        print('%5.2f    %+8.2f%% %+8.2f%%' % (al, e_dsg[al], e_r[al]))

    # NOTE the discrete shear gap is already accurate with no parameter,
    #      grade B of MacNeal and Harder, whereas the centroid-sampled
    #      element is nearly twice too stiff, grade F. This is the locking,
    #      and it is what alpha is curing in Tria3R
    assert abs(e_dsg[0.]) <= 10.
    # NOTE value pre-determined by this test, see the
    #      docstring, compared as a frequency with rtol 1e-4
    assert np.isclose(1 + e_dsg[0.]/100, 1 + 2.7470556272093605/100,
                      rtol=1e-4)
    assert e_r[0.] > 50.

    # NOTE at the literature value the stabilisation is a mild improvement
    #      on top of the DSG, and nowhere near enough on its own: Tria3R
    #      still gets grade D or worse
    assert abs(e_dsg[0.1]) < abs(e_dsg[0.])
    assert e_r[0.1] > 20.

    # NOTE while Tria3R's default, grade A on Tria3R, over-softens the DSG
    #      element below the reference by more than the 2 % of grade A, the
    #      two being different jobs for the same symbol
    assert e_dsg[0.7] < -2.
    assert abs(e_r[0.7]) <= 2.

    # NOTE 0.07 is the value the attribute documentation recommends for a
    #      coarse mesh of a thin plate, being the lower bound of the range
    #      of the Notes. It has to sit between alpha = 0 and 0.1 and to
    #      improve on alpha = 0, which is the whole basis of recommending
    #      it, and this is what pins the table in that docstring
    assert e_dsg[0.] > e_dsg[0.07] > e_dsg[0.1]
    assert abs(e_dsg[0.07]) < abs(e_dsg[0.])

    # NOTE and the price of it, which is why the default is still zero: the
    #      constant transverse shear state of
    #      test_constant_transverse_shear_state_is_exact is exact on this
    #      element, and any non-zero alpha degrades it by exactly
    #      factor/(1 + factor). Recorded here so that the cost quoted in
    #      the docstring cannot drift away from the code
    L, hh = 1.0, 0.01
    nc = np.array([[0., 0., 0.], [L, 0., 0.], [L, L, 0.]])
    ratios = {}
    for al in (0., 0.07):
        K, el, prop = element_K(Tria3DSG, Tria3DSGData, Tria3DSGProbe, nc,
                                hh, alpha=al)
        assert el.alpha_shear_locking == al
        c = 1.e-4
        ue = np.zeros(18)
        ue[2::DOF] = c*nc[:, 0]
        ratios[al] = ((0.5*ue.dot(K.dot(ue)))
                      / (0.5*prop.A55*c**2*el.area))
    factor = 0.07*(L*2**0.5)**2/hh**2
    print('constant shear energy ratio: alpha=0 %.15f  alpha=0.07 %.6e'
          % (ratios[0.], ratios[0.07]))
    print('predicted 1/(1 + factor), factor = %.1f: %.6e'
          % (factor, 1./(1. + factor)))
    assert np.isclose(ratios[0.], 1., rtol=1e-12)
    assert np.isclose(ratios[0.07], 1./(1. + factor), rtol=1e-10)

if __name__ == '__main__':
    test_rigid_body_modes_are_exact()
    test_rank_matches_tria3r_and_assembly_removes_the_spurious_modes()
    test_constant_transverse_shear_state_is_exact()
    test_kirchhoff_states_produce_no_parasitic_shear()
    test_membrane_constant_strain_patch_test()
    test_node_numbering_invariance()
    test_clockwise_node_ordering()
    test_converges_where_tria3r_converges_to_the_wrong_answer()
    test_nonlinear_internal_forces_of_an_imposed_slope()
    test_transverse_shear_stays_out_of_the_nonlinear_terms()
    test_material_direction_matches_tria3r()
    test_unsymmetric_laminate_couples_membrane_and_bending_exactly()
    test_buckling_load_does_not_depend_on_triangle_node_numbering()
    test_optional_stabilisation_is_off_by_default_and_mild_when_on()
