r"""Verification of the transverse shear stiffness and of how elements use it

The transverse shear stiffness `A_{ts} = [[A_{44}, A_{45}], [A_{45},
A_{55}]]` is a property of the laminate alone. Its equilibrium-based form is
computed by
:meth:`structfea.shellprop.ShellProp.calc_transverse_shear_stiffness` following
Rohwer (1988) and Vlachoutsis (1992).

These tests check that `A_{ts}` does not depend on the mesh and that the
elements reproduce a constant transverse shear state exactly at any element
size: the stiffness against analytical properties and against
an independent implementation of Rohwer (1988), Eq. (43), on the laminate
of cylinder Z22 of Castro et al. (2014); Quad4, Quad4R and Tria3R against
the exact energy of a constant transverse shear state and the exact tip
deflection of a strip in cylindrical bending.

Notes
-----
The transverse shear stiffness follows Rohwer [1]_ and Vlachoutsis [2]_.
There is no element size anywhere in that formula, so `A_{ts}` must not
depend on the mesh, and an element that uses it correctly must reproduce a
constant transverse shear state exactly at any element size.

The laminate ``LAMINAPROP``, ``STACK`` and ``PLYT`` is the stacking of
cylinder Z22, ``[+-49/+-36/0_2]``, and the material Geier1997 of [3]_,
Tables 3 and 4, p. 307, except ``G23``, which is set equal to ``G12 = G13 =
5.695 GPa`` instead of ``3.400 GPa``, such that ``G h`` is the transverse
shear stiffness without correction in
:func:`test_rohwer_differs_from_the_constant_factor_on_a_real_laminate`.

References
----------
.. [1] Rohwer, K., Improved transverse shear stiffness for layered finite
   elements, DFVLR-FB 88-32, 1988.
.. [2] Vlachoutsis, S., Shear correction factors for plates and shells,
   International Journal for Numerical Methods in Engineering, 33(7),
   1537-1552, 1992.
   https://doi.org/10.1002/nme.1620330712
.. [3] Castro, S. G. P., Mittelstedt, C., Monteiro, F. A. C., Arbelo, M. A.,
   Ziegmann, G. and Degenhardt, R., Linear buckling predictions of
   unstiffened laminated composite cylinders and cones under various
   loading and boundary conditions using semi-analytical models, Composite
   Structures, 118, 303-315, 2014.
   https://doi.org/10.1016/j.compstruct.2014.07.037

"""
import sys
sys.path.append('..')

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from structfea.shellprop_utils import isotropic_plate, laminated_plate
from structfea import (Quad4, Quad4Data, Quad4Probe, Quad4R, Quad4RData,
                    Quad4RProbe, Tria3R, Tria3RData, Tria3RProbe,
                    INT, DOUBLE, DOF)

from test_shellprop_transverse_shear import rohwer_stiffness

E_ISO = 210.e9
NU_ISO = 0.3
# NOTE laminate of cylinder Z22, with G23 set equal to G12 and G13, see the
#      module Notes
LAMINAPROP = (123.55e9, 8.708e9, 0.319, 5.695e9, 5.695e9, 5.695e9)
STACK = [49, -49, 36, -36, 0, 0]
PLYT = 0.125e-3


def test_homogeneous_plate_gives_five_sixths():
    r"""The equilibrium approach must give `k = 5/6` for a single ply

    Checked against the analytical factor of a homogeneous plate, the same
    at every thickness.

    Notes
    -----
    For a homogeneous plate the transverse shear stress of the equilibrium
    solution is the parabola `\tau(z) = 3Q/(2h)(1 - 4z^2/h^2)`, whose
    complementary energy gives `A_{55} = 5/6 G h` exactly. That is a pure
    number, so it must come out the same at every thickness.

    """
    for h in (1.e-3, 1.e-2, 0.1, 1.0):
        prop = isotropic_plate(thickness=h, E=E_ISO, nu=NU_ISO)
        G = E_ISO/(2.*(1. + NU_ISO))
        print('h = %-8g k13 = %.12f  k23 = %.12f  A55/(G*h) = %.12f'
              % (h, prop.scf_k13, prop.scf_k23, prop.A55/(G*h)))
        assert np.isclose(prop.scf_k13, 5./6., rtol=1e-12)
        assert np.isclose(prop.scf_k23, 5./6., rtol=1e-12)
        assert np.isclose(prop.A55, 5./6.*G*h, rtol=1e-12)
        assert np.isclose(prop.A44, 5./6.*G*h, rtol=1e-12)


def test_stiffness_is_invariant_to_ply_subdivision():
    r"""Splitting a ply into identical sub-plies is the same laminate

    `A_{44}` and `A_{55}` must not change, to round-off, when each ply is
    split into 2, 4 and 8 sub-plies.

    Notes
    -----
    The integrand of the complementary energy is a polynomial of degree 4 in
    `z` within each ply, so the 3-point Gauss-Legendre rule used per ply is
    exact and subdividing must change nothing. This is the check that the
    through-thickness integration is exact and not merely accurate.

    """
    base = laminated_plate(stack=[0, 45, -45, 90], plyt=0.25e-3,
                           laminaprop=LAMINAPROP)
    for n in (2, 4, 8):
        stack = []
        for angle in [0, 45, -45, 90]:
            stack += [angle]*n
        prop = laminated_plate(stack=stack, plyt=0.25e-3/n,
                               laminaprop=LAMINAPROP)
        print('n = %d  A44 %.10e  A55 %.10e' % (n, prop.A44, prop.A55))
        assert np.isclose(prop.A44, base.A44, rtol=1e-12)
        assert np.isclose(prop.A55, base.A55, rtol=1e-12)


def test_stiffness_is_invariant_to_the_offset():
    r"""Documented property of the equilibrium approach

    `A_{44}` and `A_{55}` must not change, to round-off, with the offset of
    the reference surface.

    Notes
    -----
    The tractions vanish at both faces whatever the reference surface is,
    so the recovered distribution, and hence `A_{ts}`, cannot depend on the
    offset.

    """
    base = laminated_plate(stack=[0, 45, -45, 90], plyt=0.25e-3,
                           laminaprop=LAMINAPROP)
    for offset in (1.e-4, 5.e-4, -3.e-4):
        prop = laminated_plate(stack=[0, 45, -45, 90], plyt=0.25e-3,
                               laminaprop=LAMINAPROP, offset=offset)
        assert np.isclose(prop.A44, base.A44, rtol=1e-12)
        assert np.isclose(prop.A55, base.A55, rtol=1e-12)


def legacy_tria3r(el):
    r"""Give a Tria3R the centroid-sampled transverse shear

    ``shear_model = 0`` with ``alpha_shear_locking = 0.7``. By default
    Tria3R takes the discrete shear gap field of Tria3DSG, ``shear_model =
    1``, see ``tests/test_tria3r_shear_model_dsg.py``. A Quad4 is given the
    one-point transverse shear, ``shear_model = 0``; its default is the
    MITC4 field, ``shear_model = 1``.
    """
    if isinstance(el, Tria3R):
        el.shear_model = 0
        el.alpha_shear_locking = 0.7
    elif isinstance(el, Quad4):
        el.shear_model = 0


def shear_energy(cls, Data, Probe, L, h, triangle=False, legacy=False):
    r"""Energy of `w = cx` with every rotation and in-plane DOF at zero

    Returned as the ratio of the computed energy to the exact energy `U` of
    this constant transverse shear state.

    Notes
    -----
    That is a state of constant transverse shear, `\gamma_{xz} = c` and
    `\gamma_{yz} = 0`, with zero curvature because the rotations are
    constant, and zero membrane strain, so the whole energy is

    .. math::
        U = \frac{1}{2} A_{55} c^2 A

    """
    prop = isotropic_plate(thickness=h, E=E_ISO, nu=NU_ISO)
    if triangle:
        ncoords = np.array([[0., 0., 0.], [L, 0., 0.], [L, L, 0.]])
    else:
        ncoords = np.array([[0., 0., 0.], [L, 0., 0.], [L, L, 0.],
                            [0., L, 0.]])
    nn = len(ncoords)
    flat = ncoords.flatten()
    data = Data()
    el = cls(Probe())
    if legacy:
        legacy_tria3r(el)
    for k in range(nn):
        setattr(el, 'n%d' % (k + 1), k + 1)
        setattr(el, 'c%d' % (k + 1), DOF*k)
    el.init_k_KC0 = 0
    N = DOF*nn
    KC0r = np.zeros(data.KC0_SPARSE_SIZE, dtype=INT)
    KC0c = np.zeros(data.KC0_SPARSE_SIZE, dtype=INT)
    KC0v = np.zeros(data.KC0_SPARSE_SIZE, dtype=DOUBLE)
    el.update_rotation_matrix(flat, 0., 0., 1.)
    el.update_probe_xe(flat)
    el.update_area()
    el.update_KC0(KC0r, KC0c, KC0v, prop)
    K = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).toarray()
    c = 1.e-4
    ue = np.zeros(N)
    ue[2::DOF] = c*ncoords[:, 0]
    return (0.5*ue.dot(K.dot(ue)))/(0.5*prop.A55*c**2*el.area)


SIZES = [(1.0, 0.01), (0.1, 0.01), (0.01, 0.01), (0.005, 0.01),
         (0.01, 0.1), (100., 0.01)]


def test_quads_reproduce_a_constant_transverse_shear_state():
    r"""Quad4 and Quad4R use `A_{ts}` with no element-size dependence

    The sizes span `h/\sqrt{A}` from `10^{-4}` to `10`, which crosses the
    ``prop.h/length >= 1`` switch of :mod:`structfea.quad4` that selects the
    quadrature of the transverse shear gradient term, so this also checks
    that the switch does not spoil the state on either side of it.

    Notes
    -----
    The reference is the exact energy `U = A_{55} c^2 A/2` of the constant
    transverse shear state of :func:`shear_energy`, which an element that
    uses `A_{ts}` without element-size dependence reproduces to round-off.

    """
    for label, cls, Data, Probe in [('Quad4', Quad4, Quad4Data, Quad4Probe),
                                    ('Quad4R', Quad4R, Quad4RData,
                                     Quad4RProbe)]:
        for L, h in SIZES:
            ratio = shear_energy(cls, Data, Probe, L, h)
            print('%-7s L = %-8g h = %-6g h/L = %-9.4g U/exact = %.15f'
                  % (label, L, h, h/L, ratio))
            assert np.isclose(ratio, 1., rtol=1e-12), (label, L, h, ratio)


def test_tria3r_scales_the_shear_stiffness_with_the_element_size():
    r"""Tria3R with ``shear_model = 0`` does not reproduce the state

    That is the centroid-sampled transverse shear, set explicitly here. The
    energy of a constant transverse shear state must come out too small by
    exactly the factor of its ``alpha_shear_locking`` stabilisation, the
    factor of Lyly, Stenberg
    and Vihinen (1993), called Stenberg's method by Bischoff and Bletzinger
    (2004), in the form of Castro et al. (2019).

    The default Tria3R, the discrete shear gap
    field of ``shear_model = 1`` with ``alpha_shear_locking = 0``,
    reproduces the state to round-off, ``rtol=1e-12`` as for the
    quadrilaterals, which is checked here as well.

    Notes
    -----
    The ``alpha_shear_locking`` stabilisation
    divides `A_{44}`, `A_{45}` and `A_{55}` by a factor of the longest edge
    `\ell` and the thickness `h`, so the energy of a constant transverse
    shear state comes out too small by exactly that factor. In the thin
    limit the transverse shear energy is asymptotically
    negligible, which is what justifies it there. It is not negligible when
    transverse shear carries load, which is measured for a cylinder in
    ``test_quad4_linear_buckling_cylinder_displ.py``. This test pins the
    factor down so that any change to the stabilisation is visible.

    The stiffness is divided by `1 + \alpha \ell^2/h^2`, with
    `\ell = L\sqrt{2}` for the right triangle with legs `L`, whose longest
    edge is the diagonal.

    It is a check of the specification of Tria3R, not of a published value:
    the form of the factor is Eq. (3.12) of Lyly, Stenberg and Vihinen [1]_,
    p. 347, where the shear energy coefficient `G\kappa t/2` becomes
    `G\kappa t^3/(2(t^2 + \alpha h_K^2))`, i.e. it is divided by `1 + \alpha h_K^2/t^2`, with `h_K` "the
    longest of the edges of the element" and `\alpha` "a fixed positive
    constant". Lyly et al. choose `\alpha = 0.1` (p. 349), while
    this test uses `\alpha = 0.7`.

    References
    ----------
    .. [1] Lyly, M., Stenberg, R. and Vihinen, T., A stable bilinear element
       for the Reissner-Mindlin plate model, Computer Methods in Applied
       Mechanics and Engineering, 110(3-4), 343-357, 1993.
       https://doi.org/10.1016/0045-7825(93)90214-I

    """
    alpha = 0.7
    for L, h in SIZES:
        ratio = shear_energy(Tria3R, Tria3RData, Tria3RProbe, L, h,
                             triangle=True, legacy=True)
        default = shear_energy(Tria3R, Tria3RData, Tria3RProbe, L, h,
                               triangle=True)
        assert np.isclose(default, 1., rtol=1e-12), (L, h, default)
        # NOTE the right triangle with legs L has its longest edge on the
        #      diagonal, so maxl = L*sqrt(2)
        maxl = L*2.**0.5
        expected = 1./(1. + alpha*maxl**2/h**2)
        print('Tria3R  L = %-8g h = %-6g U/exact = %.6e  1/(1+factor) = %.6e'
              % (L, h, ratio, expected))
        assert np.isclose(ratio, expected, rtol=1e-10), (L, h, ratio)


def test_rohwer_differs_from_the_constant_factor_on_a_real_laminate():
    r"""What the equilibrium approach buys over `k = 5/6`

    On the laminate of cylinder Z22 the equilibrium approach gives
    `A_{44}/\bar{A}_{44} = 0.726` and `A_{55}/\bar{A}_{55} = 0.721`, so
    it is noticeably more compliant than `5/6`, and it produces a non-zero
    `A_{45}` that neither the constant factor nor the Vlachoutsis factors can
    represent, both of them leaving `A_{45} = 0` because `\bar{A}_{45} = 0`
    for this stacking. Checked against Rohwer (1988), Eq. (43), and against
    the uncorrected stiffness `G h`.

    Notes
    -----
    No published value is known for this laminate, the reference is Eq. (43)
    of Rohwer [1]_ written out independently in
    :func:`test_shellprop_transverse_shear.rohwer_stiffness`. With
    `G_{12} = G_{13} = G_{23} = G`, see the module Notes, the stiffness
    without correction is `G h` and the constant factor gives `5/6` of it.

    References
    ----------
    .. [1] Rohwer, K., Improved transverse shear stiffness for layered finite
       elements, DFVLR-FB 88-32, 1988.

    """
    got = {}
    for mode in ('rohwer', 'vlachoutsis', 'constant', None):
        prop = laminated_plate(stack=STACK, plyt=PLYT,
                               laminaprop=LAMINAPROP, shear_correction=mode)
        got[mode] = (prop.A44, prop.A45, prop.A55)
        print('%-12s A44 %.6e  A45 %+.6e  A55 %.6e'
              % (mode, prop.A44, prop.A45, prop.A55))
    # NOTE G12 = G13 = G23 = G, constant strain stiffness G h, no correction
    G = LAMINAPROP[4]
    h = PLYT*len(STACK)
    assert np.allclose([got[None][0], got[None][2]], G*h, rtol=1e-14)
    assert abs(got[None][1]) < 1e-14*G*h
    Ats, top = rohwer_stiffness(STACK, [PLYT]*len(STACK),
                                [LAMINAPROP]*len(STACK))
    assert np.allclose(top, 0., atol=1e-12*G*h)
    assert np.allclose(got['rohwer'], (Ats[0, 0], Ats[0, 1], Ats[1, 1]),
                       rtol=1e-12, atol=1e-12*Ats.max())
    # NOTE noticeably more compliant than 5/6
    assert got['rohwer'][0]/(G*h) < 0.75
    assert got['rohwer'][2]/(G*h) < 0.75
    # NOTE only the equilibrium approach couples the two directions here
    assert abs(got['rohwer'][1]) > 1.e-4*got['rohwer'][0]
    assert got['vlachoutsis'][1] == 0.
    assert got['constant'][1] == 0.
    for i in (0, 2):
        assert np.isclose(got['constant'][i], 5./6.*got[None][i], rtol=1e-12)




def patch_stiffness(cls, Data, Probe, n, L, h, triangles=False,
                    legacy=False):
    r"""Assembled `\boldsymbol{K}_{C0}` of an `n` by `n` patch of side `L`"""
    prop = isotropic_plate(thickness=h, E=E_ISO, nu=NU_ISO)
    xs = np.linspace(0., L, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    nid = np.arange((n + 1)**2).reshape(n + 1, n + 1)
    X = X.ravel()
    Y = Y.ravel()
    nn = len(X)
    flat = np.vstack((X, Y, np.zeros(nn))).T.flatten()
    cells = []
    for i in range(n):
        for j in range(n):
            q = (nid[i, j], nid[i+1, j], nid[i+1, j+1], nid[i, j+1])
            if triangles:
                cells += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
            else:
                cells.append(q)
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
        if legacy:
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
    K = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).toarray()
    return K, X, Y, L/n


def shear_only_subspace(cls, Data, Probe, n, L, h, triangles=False,
                        legacy=False):
    r"""Smallest `u^\top K u/u^\top u` with only the interior `w` free

    Every rotation and in-plane degree-of-freedom is held at zero. Returns
    that smallest value and the element length.

    Notes
    -----
    With every rotation and in-plane degree-of-freedom held at zero the
    curvature `\kappa = \nabla \theta` vanishes identically, so this
    subspace carries no bending or membrane energy and is resisted by
    transverse shear alone.

    """
    K, X, Y, el_len = patch_stiffness(cls, Data, Probe, n, L, h, triangles,
                                      legacy)
    N = K.shape[0]
    free = np.zeros(N, dtype=bool)
    free[2::DOF] = True
    edge = (np.isclose(X, 0.) | np.isclose(X, L) | np.isclose(Y, 0.)
            | np.isclose(Y, L))
    free[2::DOF] &= ~edge
    Kw = K[np.ix_(free, free)]
    return np.linalg.eigvalsh(Kw).min(), el_len


def test_shear_only_subspace_is_the_mechanism_the_stabilisation_opens():
    r"""Where the price of ``alpha_shear_locking`` is actually paid

    The smallest stiffness of the subspace of :func:`shear_only_subspace`.
    Quad4 with ``shear_model = 0``, the one-point transverse shear, is the
    reference, and Tria3R with ``shear_model = 0``, the centroid-sampled
    shear set explicitly, is softer by exactly its stabilisation factor. The
    default Tria3R, the discrete shear gap field, carries no factor and is printed for
    comparison. Quad4R and the default Quad4 are checked against a stored
    ratio to the reference.

    Notes
    -----
    A Donnell-type geometric stiffness matrix works on
    `\partial w/\partial x`, which is precisely the subspace isolated by
    :func:`shear_only_subspace`, so an element that is soft there gives poor
    thin-shell buckling loads however well it does on plate bending. That is
    measured for a cylinder in
    ``test_quad4_linear_buckling_cylinder_displ.py``.

    Tria3R divides the stiffness by `1 + 0.7 \ell^2/h^2`, with `\ell` the diagonal
    of a square cell of the patch, its longest edge; ``rtol=0.2`` covers the
    difference between a quadrilateral and two triangles.

    Quad4R is stiffer than the reference by the factor 1.0131887, the same
    for the three thicknesses: its transverse shear, Belytschko and Leviathan (1994), adds the physical
    stabilisation of the nonconstant part of the assumed shear strains,
    which this subspace, with every rotation held at zero, activates in
    proportion to the one-point shear energy. The default Quad4, the
    assumed shear strains of the MITC4 element with two-by-two points,
    equals Quad4R on these squares, within 1e-12.

    """
    n = 8
    L = 0.1
    for h in (0.01, 0.002, 0.0005):
        ref, el_len = shear_only_subspace(Quad4, Quad4Data, Quad4Probe, n, L,
                                          h, legacy=True)
        q4, _ = shear_only_subspace(Quad4, Quad4Data, Quad4Probe, n, L, h)
        q4r, _ = shear_only_subspace(Quad4R, Quad4RData, Quad4RProbe, n, L,
                                     h)
        t3, _ = shear_only_subspace(Tria3R, Tria3RData, Tria3RProbe, n, L, h,
                                    triangles=True, legacy=True)
        t3d, _ = shear_only_subspace(Tria3R, Tria3RData, Tria3RProbe, n, L,
                                     h, triangles=True)
        print('default Tria3R/Quad4 %.4f' % (t3d/ref))
        # NOTE measured 1.0396 at the three thicknesses: no factor, only
        #      the difference between a quadrilateral and two triangles
        assert np.isclose(t3d/ref, 1., rtol=0.2), (h, t3d/ref)
        maxl = el_len*2.**0.5
        expected = 1./(1. + 0.7*maxl**2/h**2)
        print('l/h = %-7.4g Quad4 %.6e  Quad4R/Quad4 %.6f  '
              'Tria3R/Quad4 %.4e  1/(1+factor) %.4e'
              % (el_len/h, ref, q4r/ref, t3/ref, expected))
        # NOTE value pre-determined, rtol for the round-off
        #      of the eigenvalue solver
        assert np.isclose(q4r/ref, 1.013188709965525, rtol=1e-6)
        assert np.isclose(q4, q4r, rtol=1e-10)
        # NOTE and Tria3R is softened by its factor, to within the
        #      difference between a quadrilateral and two triangles
        assert np.isclose(t3/ref, expected, rtol=0.2), (h, t3/ref, expected)


def cylindrical_bending_strip(cls, Data, Probe, L, b, h, nx, ny,
                              triangles=False, alpha=None, legacy=False):
    r"""Tip deflection of a strip constrained to cylindrical bending

    `v = r_x = r_z = u = 0` at every node and a unit transverse force spread
    over the tip edge, which makes the problem exactly a Timoshenko beam of
    bending stiffness `D_{11} b` and shear stiffness `A_{55} b`.

    Returns the computed tip deflection and the two exact contributions, of
    bending and of shear, to the tip deflection `\delta` under a unit force.

    Notes
    -----
    The exact tip deflection of the Timoshenko beam is

    .. math::
        \delta = \frac{P L^3}{3 D_{11} b} + \frac{P L}{A_{55} b}

    """
    prop = isotropic_plate(thickness=h, E=E_ISO, nu=NU_ISO)
    xs = np.linspace(0., L, nx + 1)
    ys = np.linspace(0., b, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    nid = np.arange((nx + 1)*(ny + 1)).reshape(nx + 1, ny + 1)
    X = X.ravel()
    Y = Y.ravel()
    nn = len(X)
    flat = np.vstack((X, Y, np.zeros(nn))).T.flatten()
    cells = []
    for i in range(nx):
        for j in range(ny):
            q = (nid[i, j], nid[i+1, j], nid[i+1, j+1], nid[i, j+1])
            if triangles:
                cells += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
            else:
                cells.append(q)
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
        if legacy:
            legacy_tria3r(el)
        for a in range(len(e)):
            setattr(el, 'n%d' % (a + 1), e[a] + 1)
            setattr(el, 'c%d' % (a + 1), DOF*e[a])
        el.init_k_KC0 = init_k_KC0
        if alpha is not None:
            el.alpha_shear_locking = alpha
        el.update_rotation_matrix(flat, 0., 0., 1.)
        el.update_probe_xe(flat)
        el.update_area()
        el.update_KC0(KC0r, KC0c, KC0v, prop)
        init_k_KC0 += data.KC0_SPARSE_SIZE
    K = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).tocsc()
    bk = np.zeros(N, dtype=bool)
    root = np.isclose(X, 0.)
    for d in range(DOF):
        bk[d::DOF] |= root
    bk[0::DOF] = True
    bk[1::DOF] = True
    bk[3::DOF] = True
    bk[5::DOF] = True
    bu = ~bk
    f = np.zeros(N)
    tip = np.where(np.isclose(X, L))[0]
    f[DOF*tip + 2] = 1./len(tip)
    u = np.zeros(N)
    u[bu] = spsolve(K[bu, :][:, bu], f[bu])
    return (u[DOF*tip + 2].mean(), L**3/(3.*prop.D11*b), L/(prop.A55*b))


def test_the_stabilisation_error_is_a_discretisation_error():
    r"""Why the scheme is legitimate despite the factor being large

    This test measures the product `factor \times f_s` of the stabilisation
    factor and the shear fraction `f_s`, with `f_s` from the
    exact tip deflection of :func:`cylindrical_bending_strip`, over three
    decades of slenderness and shows it depends on `n` alone, falling as
    `1/n^2`.

    Notes
    -----
    The stabilisation inflates the shear part of a load-driven response by
    ``factor``, so the relative error is `factor \times f_s` with `f_s` the
    shear fraction.

    The product is only the softening of the physical shear. It is not the
    error of Tria3R with ``shear_model = 0``, whose centroid-sampled shear
    field still locks under the factor: on a simply supported square plate
    with `a/h = 1000` under a uniform pressure the error of its centre
    deflection stalls at -14 per cent from 32x32 to 128x128 squares cut in
    two, see the Notes of :mod:`structfea.tria3r`.

    For a strip of span `L` cut into `n` elements,
    `factor \sim \alpha (L/n)^2/h^2` while `f_s \sim c (h/L)^2`, so the
    thickness cancels and the product is `\alpha c/n^2`: the ratio of the
    products at `n = 8` and `n = 32` is 16. The approximation of `f_s` is
    exact only for `L \gg h`, hence the tolerances of 5 per cent.

    """
    h = 0.01
    alpha = 0.7
    products = {}
    for L_over_h in (5., 20., 100.):
        L = L_over_h*h
        for nx in (8, 32):
            b = L/nx
            _, eb, es = cylindrical_bending_strip(Quad4, Quad4Data,
                                                  Quad4Probe, L, b, h, nx, 1)
            fs = es/(eb + es)
            maxl = ((L/nx)**2 + b**2)**0.5
            factor = alpha*maxl**2/h**2
            products[(L_over_h, nx)] = factor*fs
            print('L/h = %-6g n = %-3d shear fraction %.4e  factor %.4g  '
                  'product %.5f' % (L_over_h, nx, fs, factor, factor*fs))
    for nx in (8, 32):
        vals = [products[(s, nx)] for s in (5., 20., 100.)]
        spread = (max(vals) - min(vals))/np.mean(vals)
        print('n = %-3d product spread over the three thicknesses: %.3f'
              % (nx, spread))
        # NOTE the same number whatever the thickness, to within the
        #      approximation f_s ~ c (h/L)**2 which is exact only for L >> h
        assert spread < 0.05, (nx, vals)
    ratio = np.mean([products[(s, 8)] for s in (5., 20., 100.)])/np.mean(
        [products[(s, 32)] for s in (5., 20., 100.)])
    print('product at n = 8 over product at n = 32: %.2f, expected 16' % ratio)
    assert np.isclose(ratio, 16., rtol=0.05)


def test_small_alpha_makes_tria3r_lock():
    r"""``alpha_shear_locking`` is doing the unlocking, not fine tuning

    Reducing `\alpha` towards the literature value, near `0.1`, makes
    Tria3R with ``shear_model = 0``, set explicitly here, lock. Measured
    here on the constrained strip, whose exact answer is elementary. The
    default Tria3R, the discrete shear gap field with `\alpha = 0`, is
    printed for comparison.

    Notes
    -----
    In Lyly et al. (1993), Bischoff and Bletzinger (2004) and Castro et al.
    (2019) the factor is applied on top of an assumed-strain or discrete
    shear gap field, whose operator already contains the cure of the shear
    locking, and `\alpha` is near `0.1`. Tria3R with ``shear_model = 0``
    has no such formulation, its transverse shear
    coming from a single point at the centroid, so reducing `\alpha`
    towards the literature value makes it lock.

    The exact answer is the Timoshenko beam tip deflection of
    :func:`cylindrical_bending_strip`. The default Tria3R, measured 0.999 of
    it, and Quad4 must be within 1 per cent of it.

    """
    h = 0.01
    L = 100.*h
    nx = 16
    b = L/nx
    ratios = []
    for alpha in (0.7, 0.1, 0.01):
        d, eb, es = cylindrical_bending_strip(Tria3R, Tria3RData,
                                             Tria3RProbe, L, b, h, nx, 1,
                                             triangles=True, alpha=alpha,
                                             legacy=True)
        ratios.append(d/(eb + es))
        print('alpha = %-6g Tria3R tip deflection / exact = %.6f'
              % (alpha, d/(eb + es)))
    dsg, eb, es = cylindrical_bending_strip(Tria3R, Tria3RData, Tria3RProbe,
                                            L, b, h, nx, 1, triangles=True)
    print('default Tria3R tip deflection / exact = %.6f' % (dsg/(eb + es)))
    quad, eb, es = cylindrical_bending_strip(Quad4, Quad4Data, Quad4Probe,
                                             L, b, h, nx, 1)
    print('Quad4 tip deflection / exact = %.6f' % (quad/(eb + es)))
    # NOTE monotonically stiffer as alpha falls, which is shear locking
    assert ratios[0] > ratios[1] > ratios[2]
    # NOTE the default Tria3R, measured 0.999, needs no stabilisation either
    assert abs(dsg/(eb + es) - 1.) < 0.01
    # NOTE and the quadrilateral, which needs no stabilisation, is close
    assert abs(quad/(eb + es) - 1.) < 0.01

if __name__ == '__main__':
    test_homogeneous_plate_gives_five_sixths()
    test_stiffness_is_invariant_to_ply_subdivision()
    test_stiffness_is_invariant_to_the_offset()
    test_quads_reproduce_a_constant_transverse_shear_state()
    test_tria3r_scales_the_shear_stiffness_with_the_element_size()
    test_rohwer_differs_from_the_constant_factor_on_a_real_laminate()
    test_shear_only_subspace_is_the_mechanism_the_stabilisation_opens()
    test_the_stabilisation_error_is_a_discretisation_error()
    test_small_alpha_makes_tria3r_lock()
